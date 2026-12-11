use std::cell::Cell;
#[cfg(all(feature = "akita", feature = "zk"))]
use std::sync::Arc;

use common::jolt_device::JoltDevice;
#[cfg(all(feature = "akita", feature = "zk"))]
use jolt_akita_verifier::{
    zk::{AkitaZkOpening, AkitaZkVerifierSetup, AkitaZkVerifierShape},
    AkitaCommitment, AkitaField, AkitaVerifierSetup,
};
use jolt_claims::protocols::jolt::{geometry::dimensions::JoltFormulaDimensions, JoltRelationId};
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_openings::{GroupCommitmentMetadata, GroupSetupMetadata, VerifierCommitmentScheme};
use jolt_transcript::{
    verifier_transcript, BytesMsg, ChallengeCodec, DigestHasher, Encoding, FieldTranscript,
    ShapeTranscript, Transcript, UniformBytes, VerifierState,
};
use jolt_zk::masking::{
    CommittedPadsView, FinishedMaskedSession, MaskedGroupOpening, MaskedMessages, MaskedReader,
    MaskedSession, OperandRule, PadLayout, PadPayload, ResidualRelation, RowsDomain, ValuesDomain,
    ZkError,
};
use serde::{Deserialize, Serialize};
use sha3::Digest;

use super::{
    groups::{GroupPlans, Groups},
    replay::{replay, Replay},
    JoltResidual, Opening,
};
use crate::{
    absorb_akita_commitments,
    config::{validate_proof_config, JoltProtocolConfig, JOLT_VERIFIER_CONFIG},
    proof::deserialize_argument,
    stages::{
        formula_dimensions_from_parts,
        pow::{check_pow, PowSite, StagePowNonces},
    },
    validate_inputs_from_parts,
    verifier::validate_program_profile,
    CheckedInputs, JoltStatement, JoltVerifierPreprocessing, ProgramPreprocessing,
    ProofTranscriptConfig, VerifierError, JOLT_SESSION,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkStatement<C> {
    pub protocol: JoltProtocolConfig,
    pub config: ProofTranscriptConfig,
    pub trace_length: usize,
    pub ram_k: usize,
    pub trace_commitment: C,
    pub fused_inc_commitment: C,
    pub untrusted_advice_commitment: Option<C>,
    #[cfg(feature = "field-inline")]
    pub field_inc_commitment: C,
}

/// The NARG contains the pad commitment, masked Akita opening and Whiteout tail.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaZkJoltProof<F, C> {
    pub statement: AkitaZkStatement<C>,
    pub nonces: StagePowNonces,
    pub masked_messages: MaskedMessages<F>,
    #[serde(deserialize_with = "deserialize_argument")]
    pub narg: Vec<u8>,
}

pub struct AkitaZkContext<
    'a,
    PCS: VerifierCommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
> {
    preprocessing: &'a JoltVerifierPreprocessing<PCS, VC>,
    statement: &'a AkitaZkStatement<PCS::Output>,
    trusted_advice: Option<&'a PCS::Output>,
    checked: CheckedInputs,
    dimensions: JoltFormulaDimensions,
    pub groups: GroupPlans,
}

#[derive(Clone)]
pub struct PadSchedule {
    pub layout: PadLayout,
    pub prefix_auxiliary: usize,
}

type VerifiedPrefix<F, P> = (P, ResidualRelation<F>, FinishedMaskedSession<PadPayload<F>>);
type Session<'m, F> = MaskedSession<'m, F, PadPayload<F>>;

pub struct ReplayedStages<'m, F: JoltField> {
    replay: Replay<F>,
    session: Session<'m, F>,
}

impl<'m, F: JoltField> ReplayedStages<'m, F> {
    pub fn into_parts(self) -> (JoltResidual<F>, Session<'m, F>) {
        (self.replay.residual, self.session)
    }
}

impl<'a, PCS, VC> AkitaZkContext<'a, PCS, VC>
where
    PCS: VerifierCommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
{
    pub fn new(
        preprocessing: &'a JoltVerifierPreprocessing<PCS, VC>,
        statement: &'a AkitaZkStatement<PCS::Output>,
        public_io: &JoltDevice,
        trusted_advice: Option<&'a PCS::Output>,
    ) -> Result<Self, VerifierError> {
        validate_proof_config(&JOLT_VERIFIER_CONFIG, statement.protocol)?;
        let config = statement.config;
        let mut checked = validate_inputs_from_parts(
            preprocessing,
            public_io,
            statement.trace_length,
            statement.ram_k,
            config.trace_polynomial_order,
            config.one_hot_config,
            trusted_advice.is_some(),
            statement.untrusted_advice_commitment.is_some(),
            false,
        )?;
        validate_program_profile(&preprocessing.program)?;
        checked.zk = true;
        let dimensions = formula_dimensions_from_parts(
            config.one_hot_config,
            crate::num::ilog2(checked.trace_length),
            preprocessing.program.bytecode_len(),
            checked.ram_K,
            JoltRelationId::HammingWeightClaimReduction,
        )?;
        let groups = GroupPlans::new(&checked, preprocessing, &config, &dimensions)?;
        groups.validate(preprocessing, statement, trusted_advice)?;
        Ok(Self {
            preprocessing,
            statement,
            trusted_advice,
            checked,
            dimensions,
            groups,
        })
    }

    pub fn statement(&self) -> JoltStatement<'_> {
        JoltStatement {
            checked: &self.checked,
            config: self.statement.config,
        }
    }

    pub fn absorb_commitments(&self, transcript: &mut impl Transcript) {
        let statement = self.statement;
        absorb_akita_commitments(
            &statement.trace_commitment,
            Some(&statement.fused_inc_commitment),
            statement.untrusted_advice_commitment.as_ref(),
            self.trusted_advice,
            #[cfg(feature = "field-inline")]
            Some(&statement.field_inc_commitment),
            self.preprocessing.program.committed().map(|committed| {
                (
                    &committed.bytecode_commitment,
                    &committed.program_image_commitment,
                )
            }),
            transcript,
        );
    }

    fn replay<C, T>(
        &self,
        nonces: &StagePowNonces,
        session: &mut MaskedSession<'_, PCS::Field, C>,
        transcript: &mut T,
    ) -> Result<Replay<PCS::Field>, VerifierError>
    where
        T: FieldTranscript<PCS::Field>,
    {
        replay(
            &self.checked,
            self.preprocessing,
            &self.statement.config,
            nonces,
            &self.dimensions,
            &mut session.channel(transcript),
        )
    }

    fn verify_claims<T>(
        &self,
        replay: &Replay<PCS::Field>,
        nonces: &StagePowNonces,
        transcript: &mut T,
    ) -> Result<Groups<PCS>, VerifierError>
    where
        T: FieldTranscript<PCS::Field>,
    {
        if self.groups.has_selectors() {
            check_pow(PowSite::Stage8, nonces, transcript)?;
        } else {
            nonces.require_absent(PowSite::Stage8)?;
        }
        self.opening_claims_from_replay(replay, transcript)
    }

    fn opening_claims_from_replay<T: FieldTranscript<PCS::Field>>(
        &self,
        replay: &Replay<PCS::Field>,
        transcript: &mut T,
    ) -> Result<Groups<PCS>, VerifierError> {
        self.groups.claims(
            &self.checked,
            self.preprocessing,
            self.statement,
            self.trusted_advice,
            replay,
            transcript,
        )
    }

    #[expect(
        clippy::expect_used,
        reason = "these serde structs contain only scalar fields and ranges"
    )]
    fn pad_schedule_key(&self) -> [u8; 32] {
        let mut hash = DigestHasher::new();
        hash.update(b"jolt/akita-zk-pad-schedule-key/v1");
        let d = self.dimensions;
        let dimensions = [
            d.trace.log_t(),
            d.ra_layout.instruction(),
            d.ra_layout.bytecode(),
            d.ra_layout.ram(),
            d.instruction_read_raf.log_t(),
            d.instruction_read_raf.instruction_address_bits(),
            d.instruction_read_raf.num_virtual_ra_polys(),
            d.instruction_ra_virtualization.log_t(),
            d.instruction_ra_virtualization.num_virtual_ra_polys(),
            d.instruction_ra_virtualization.num_committed_per_virtual(),
            d.instruction_ra_virtualization.num_committed_ra_polys(),
            d.bytecode_read_raf.log_t(),
            d.bytecode_read_raf.log_k(),
            d.bytecode_read_raf.num_committed_ra_polys(),
            d.ram_ra_virtualization.log_t(),
            d.ram_ra_virtualization.num_committed_ra_polys(),
        ];
        let checked = &self.checked;
        let program = &self.preprocessing.program;
        let encoding = bincode::config::standard();
        hash.update(
            bincode::serde::encode_to_vec(
                (
                    self.statement.protocol,
                    self.statement.config,
                    checked.trace_length,
                    checked.ram_K,
                    checked.untrusted_advice_commitment_present,
                    checked.trusted_advice_commitment_present,
                    checked.zk,
                    dimensions,
                    checked.public_io.panic,
                    &checked.public_io.memory_layout,
                    program.bytecode_len(),
                    program.program_image_len_words(),
                    checked.preprocessing_digest,
                ),
                encoding,
            )
            .expect("pad schedule shape encodes into a byte vector"),
        );
        match program {
            ProgramPreprocessing::Full(full) => {
                hash.update([0u8]);
                hash.update(
                    bincode::serde::encode_to_vec(full.bytecode.entry_bytecode_index(), encoding)
                        .expect("full program entry index contains only scalar fields"),
                );
            }
            ProgramPreprocessing::Committed(committed) => {
                hash.update([1u8]);
                hash.update(
                    bincode::serde::encode_to_vec(&committed.meta, encoding)
                        .expect("committed program metadata contains only scalar fields"),
                );
                for commitment in [
                    &committed.bytecode_commitment,
                    &committed.program_image_commitment,
                ] {
                    hash.update(BytesMsg(commitment.encode().as_ref()).encode());
                }
            }
        }
        hash.finalize().into()
    }

    pub fn pad_layout<M>(&self, shape: &M::Shape) -> Result<PadSchedule, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        M::Sponge: UniformBytes,
    {
        let key = self.pad_schedule_key();
        if let Some((layout, prefix_auxiliary)) = M::cached_pad_schedule(shape, key) {
            return Ok(PadSchedule {
                layout,
                prefix_auxiliary,
            });
        }
        let mut transcript = ShapeTranscript::<M::Sponge>::new();
        let nonces = StagePowNonces::new();
        let mut session = MaskedSession::new(CommittedPadsView::counting(), MaskedReader::zeros());
        let replay = self.replay(&nonces, &mut session, &mut transcript)?;
        let claims = self.verify_claims(&replay, &nonces, &mut transcript)?;
        let mut narg = verifier_transcript::<M::Sponge>(&JOLT_SESSION, &self.statement(), &[]);
        let mut domain = M::count_masked(shape, claims, &mut session.pads, &mut narg)?
            .with_operands(OperandRule::MaskedSlot);
        let prefix_auxiliary = domain.auxiliary_count();
        replay
            .residual
            .check_stages(&mut domain, session.pads.used(), |opening| {
                Some(opening.pad)
            })?;
        let schedule = PadSchedule {
            layout: domain.layout()?,
            prefix_auxiliary,
        };
        M::cache_pad_schedule(shape, key, &schedule.layout, schedule.prefix_auxiliary)?;
        Ok(schedule)
    }

    fn verifier_session<'m, M>(
        &self,
        shape: &M::Shape,
        schedule: &PadSchedule,
        tape: &'m MaskedMessages<PCS::Field>,
        transcript: &mut VerifierState<'_, M::Sponge>,
    ) -> Result<Session<'m, PCS::Field>, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    {
        self.absorb_commitments(transcript);
        let pads = M::receive_pads(shape, schedule.layout.clone(), transcript)?;
        Ok(MaskedSession::new(pads, MaskedReader::new(tape)))
    }

    pub fn replay_stages<'m, M>(
        &self,
        shape: &M::Shape,
        schedule: &PadSchedule,
        tape: &'m MaskedMessages<PCS::Field>,
        nonces: &StagePowNonces,
        transcript: &mut VerifierState<'_, M::Sponge>,
    ) -> Result<ReplayedStages<'m, PCS::Field>, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        for<'b> VerifierState<'b, M::Sponge>: FieldTranscript<PCS::Field>,
    {
        let mut session = self.verifier_session::<M>(shape, schedule, tape, transcript)?;
        let replay = self.replay(nonces, &mut session, transcript)?;
        Ok(ReplayedStages { replay, session })
    }

    pub fn prover_opening_claims(
        &self,
        stages: &ReplayedStages<'_, PCS::Field>,
        transcript: &mut impl FieldTranscript<PCS::Field>,
    ) -> Result<Groups<PCS>, VerifierError> {
        self.opening_claims_from_replay(&stages.replay, transcript)
    }

    pub fn residual_relation<M>(
        &self,
        shape: &M::Shape,
        schedule: &PadSchedule,
        tape: &MaskedMessages<PCS::Field>,
        nonces: &StagePowNonces,
        transcript: &mut VerifierState<'_, M::Sponge>,
    ) -> Result<VerifiedPrefix<PCS::Field, M::Prefix>, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        for<'b> VerifierState<'b, M::Sponge>: FieldTranscript<PCS::Field>,
    {
        self.residual_relation_observed::<M>(shape, schedule, tape, nonces, transcript, &mut |_| {})
    }

    fn residual_relation_observed<M>(
        &self,
        shape: &M::Shape,
        schedule: &PadSchedule,
        tape: &MaskedMessages<PCS::Field>,
        nonces: &StagePowNonces,
        transcript: &mut VerifierState<'_, M::Sponge>,
        observe: &mut impl FnMut(&'static str),
    ) -> Result<VerifiedPrefix<PCS::Field, M::Prefix>, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        for<'b> VerifierState<'b, M::Sponge>: FieldTranscript<PCS::Field>,
    {
        let ReplayedStages {
            replay,
            mut session,
        } = self.replay_stages::<M>(shape, schedule, tape, nonces, transcript)?;
        observe("stages_replay");
        let claims = self.verify_claims(&replay, nonces, transcript)?;
        observe("verify_claims");
        let prefix = M::verify_masked(shape, claims, &mut session.pads, transcript)?;
        observe("masked_prefix_akita");
        let (relation, session) = schedule.finish_relation::<PCS::Field, M>(
            &replay.residual,
            &prefix,
            session,
            transcript,
        )?;
        observe("finish_relation");
        Ok((prefix, relation, session))
    }
}

impl PadSchedule {
    pub fn finish_relation<F, M>(
        &self,
        residual: &JoltResidual<F>,
        prefix: &M::Prefix,
        mut session: Session<'_, F>,
        transcript: &mut VerifierState<'_, M::Sponge>,
    ) -> Result<(ResidualRelation<F>, FinishedMaskedSession<PadPayload<F>>), VerifierError>
    where
        F: JoltField,
        M: MaskedGroupOpening<F>,
        for<'b> VerifierState<'b, M::Sponge>: FieldTranscript<F>,
    {
        let (prefix_values, _) = session
            .channel(transcript)
            .receive_private(self.prefix_auxiliary)?;
        let suffix_len = self
            .layout
            .auxiliary
            .len()
            .checked_sub(self.prefix_auxiliary)
            .ok_or(ZkError::InvalidLayout {
                reason: "Akita ZK prefix exceeds the auxiliary block",
            })?;
        let (suffix_values, slots) = session.channel(transcript).receive_private(suffix_len)?;
        let session = session.finish()?;
        let mut relation = ResidualRelation::new(self.layout.clone(), 1);
        M::append_prefix_rows(prefix, &prefix_values, &mut relation)?;
        let mut rows = RowsDomain::new(&mut relation, &suffix_values, slots)?
            .with_operands(OperandRule::MaskedSlot);
        residual.check_stages(&mut rows, self.layout.auxiliary.start, Opening::affine)?;
        rows.finish()?;
        Ok((relation, session))
    }
}

/// Replays the pad schedule using shape commitments and the program memory layout.
pub fn pad_layout_from_preprocessing<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    statement: &AkitaZkStatement<PCS::Output>,
    trusted_advice: Option<&PCS::Output>,
    shape: &M::Shape,
) -> Result<PadSchedule, VerifierError>
where
    PCS: VerifierCommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
    M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    M::Sponge: UniformBytes,
{
    let io = JoltDevice {
        memory_layout: preprocessing.program.memory_layout().clone(),
        ..JoltDevice::default()
    };
    AkitaZkContext::new(preprocessing, statement, &io, trusted_advice)?.pad_layout::<M>(shape)
}

#[cfg(all(feature = "akita", feature = "zk"))]
pub fn prepare_verifier<PCS, VC>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    setup: &AkitaZkVerifierSetup,
    config: ProofTranscriptConfig,
    trace_length: usize,
    ram_k: usize,
    advice: (bool, bool),
) -> Result<PadSchedule, VerifierError>
where
    PCS: VerifierCommitmentScheme<
        Field = AkitaField,
        Output = AkitaCommitment,
        VerifierSetup = AkitaVerifierSetup,
    >,
    VC: VectorCommitment<Field = AkitaField>,
{
    let program = &preprocessing.program;
    let dimensions = formula_dimensions_from_parts(
        config.one_hot_config,
        crate::num::ilog2(trace_length),
        program.bytecode_len(),
        ram_k,
        JoltRelationId::HammingWeightClaimReduction,
    )?;
    let plans = GroupPlans::from_shape(
        &config,
        &dimensions,
        program.memory_layout(),
        advice,
        program
            .committed()
            .map(|_| (program.bytecode_len(), program.program_image_len_words())),
    )?;
    let shape = setup.prepare_shape(&plans.shape())?;
    let schedule = count_pad_schedule(
        preprocessing,
        &plans,
        config,
        trace_length,
        ram_k,
        advice,
        &shape,
    )?;
    shape.prepare_tail(&schedule.layout)?;
    Ok(schedule)
}

#[cfg(all(feature = "akita", feature = "zk"))]
#[doc(hidden)]
pub fn count_pad_schedule<PCS, VC>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    plans: &GroupPlans,
    config: ProofTranscriptConfig,
    trace_length: usize,
    ram_k: usize,
    advice: (bool, bool),
    shape: &Arc<AkitaZkVerifierShape>,
) -> Result<PadSchedule, VerifierError>
where
    PCS: VerifierCommitmentScheme<
        Field = AkitaField,
        Output = AkitaCommitment,
        VerifierSetup = AkitaVerifierSetup,
    >,
    VC: VectorCommitment<Field = AkitaField>,
{
    let untrusted = plans
        .untrusted_advice
        .as_ref()
        .map(|plan| shape.counting_commitment(0, plan.layout_digest()))
        .transpose()?;
    let trusted = plans
        .trusted_advice
        .as_ref()
        .map(|plan| shape.counting_commitment(usize::from(advice.0), plan.layout_digest()))
        .transpose()?;
    let group_count = plans.shape().precommitted.len();
    let fused_inc = group_count.checked_sub(1).ok_or(ZkError::InvalidLayout {
        reason: "missing fused increment group",
    })?;
    let statement = AkitaZkStatement {
        protocol: JOLT_VERIFIER_CONFIG,
        config,
        trace_length,
        ram_k,
        trace_commitment: shape.counting_commitment(group_count, plans.trace.layout_digest())?,
        fused_inc_commitment: shape
            .counting_commitment(fused_inc, plans.fused_inc.layout_digest())?,
        #[cfg(feature = "field-inline")]
        field_inc_commitment: shape.counting_commitment(
            usize::from(advice.0) + usize::from(advice.1),
            plans.field_inc.layout_digest(),
        )?,
        untrusted_advice_commitment: untrusted,
    };
    pad_layout_from_preprocessing::<_, _, AkitaZkOpening>(
        preprocessing,
        &statement,
        trusted.as_ref(),
        shape,
    )
}

impl PadSchedule {
    pub fn auxiliary_values<F: JoltField>(
        &self,
        residual: &JoltResidual<F>,
        pads: &[F],
    ) -> Result<Vec<F>, VerifierError> {
        let base_slots = self.layout.auxiliary.start;
        if pads.len() < base_slots {
            return Err(ZkError::InvalidLayout {
                reason: "Whiteout pads do not cover the Jolt messages",
            }
            .into());
        }
        let mut values = ValuesDomain::with_operands(OperandRule::MaskedSlot);
        let missing_pad = Cell::new(false);
        let result = residual.check_stages(&mut values, base_slots, |opening| {
            if let Some(&pad) = pads.get(opening.pad.0) {
                opening.masked - pad
            } else {
                missing_pad.set(true);
                opening.masked
            }
        });
        if missing_pad.get() {
            return Err(ZkError::InvalidLayout {
                reason: "Whiteout opening refers to a missing pad",
            }
            .into());
        }
        result?;
        Ok(values.auxiliary)
    }
}

pub fn verify_akita_zk<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    setup: &M::Setup,
    proof: &AkitaZkJoltProof<PCS::Field, PCS::Output>,
    public_io: &JoltDevice,
    trusted_advice: Option<&PCS::Output>,
) -> Result<(), VerifierError>
where
    PCS: VerifierCommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
    M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    M::Sponge: UniformBytes,
    for<'a> VerifierState<'a, M::Sponge>: FieldTranscript<PCS::Field>,
{
    verify_akita_zk_observed::<PCS, VC, M>(
        preprocessing,
        setup,
        proof,
        public_io,
        trusted_advice,
        |_| {},
    )
}

/// Reports completed verification phases to a profiler.
pub fn verify_akita_zk_observed<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    setup: &M::Setup,
    proof: &AkitaZkJoltProof<PCS::Field, PCS::Output>,
    public_io: &JoltDevice,
    trusted_advice: Option<&PCS::Output>,
    mut observe: impl FnMut(&'static str),
) -> Result<(), VerifierError>
where
    PCS: VerifierCommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
    M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    M::Sponge: UniformBytes,
    for<'a> VerifierState<'a, M::Sponge>: FieldTranscript<PCS::Field>,
{
    let context = AkitaZkContext::new(preprocessing, &proof.statement, public_io, trusted_advice)?;
    let shape = M::shape(setup, &context.groups.shape())?;
    let schedule = context.pad_layout::<M>(&shape)?;
    observe("shape_and_pad_layout");
    let mut transcript =
        verifier_transcript::<M::Sponge>(&JOLT_SESSION, &context.statement(), &proof.narg);
    let (prefix, relation, session) = context.residual_relation_observed::<M>(
        &shape,
        &schedule,
        &proof.masked_messages,
        &proof.nonces,
        &mut transcript,
        &mut observe,
    )?;
    M::verify_tail(&shape, &prefix, &relation, &session, &mut transcript)?;
    transcript.check_eof()?;
    observe("akita_zk_tail");
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use jolt_akita::{
        zk::{AkitaZkFinalGroup, AkitaZkOpening, AkitaZkSetup},
        AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme,
    };
    use jolt_crypto::NoVectorCommitment;
    use jolt_program::preprocess::compute_min_ram_k;
    use jolt_prover::ProverConfig;

    use super::*;
    use crate::{config::MIN_PADDED_TRACE_LENGTH, verifier::tests::test_program};

    #[test]
    #[expect(
        clippy::unwrap_used,
        reason = "construct a valid Whiteout verifier fixture"
    )]
    fn akita_zk_pad_schedule_cache_misses_on_statement_changes() {
        type Opening = AkitaZkOpening;
        let mut program = test_program();
        program.ram.min_bytecode_address = common::constants::RAM_START_ADDRESS;
        program.ram.bytecode_words = vec![0];
        let memory = program.memory_layout.clone();
        let trace_length = MIN_PADDED_TRACE_LENGTH;
        let ram_k = compute_min_ram_k(
            program.ram.min_bytecode_address,
            program.ram.bytecode_words.len(),
            &memory,
        )
        .unwrap();
        let prover_config =
            ProverConfig::from_padded_dimensions::<AkitaField>(trace_length, ram_k, trace_length)
                .unwrap();
        let config = ProofTranscriptConfig {
            rw_config: prover_config.rw_config,
            one_hot_config: prover_config.one_hot_config,
            trace_polynomial_order: prover_config.trace_polynomial_order,
        };
        let dimensions = formula_dimensions_from_parts(
            config.one_hot_config,
            crate::num::ilog2(trace_length),
            program.bytecode.code_size,
            ram_k,
            JoltRelationId::HammingWeightClaimReduction,
        )
        .unwrap();
        let plans =
            GroupPlans::from_shape(&config, &dimensions, &memory, (false, false), None).unwrap();
        let groups = plans.shape();
        let mode = serde_json::from_value(serde_json::json!({
            "cut_level": 2,
            "response_digits": 7,
            "rej1_alpha": 24,
            "residual_ring_dimension": 256,
        }))
        .unwrap();
        let setup = AkitaZkSetup::new_on_demand(AkitaZkFinalGroup::OneHotK16, mode).unwrap();
        let prover_shape = setup.prepare_shape(&groups).unwrap();
        let shape = prover_shape.verifier_shape();
        let total_precommitted = groups.precommitted.len();
        let statement = AkitaZkStatement {
            protocol: JOLT_VERIFIER_CONFIG,
            config,
            trace_length,
            ram_k,
            trace_commitment: shape
                .counting_commitment(total_precommitted, plans.trace.layout_digest())
                .unwrap(),
            fused_inc_commitment: shape
                .counting_commitment(
                    total_precommitted.saturating_sub(1),
                    plans.fused_inc.layout_digest(),
                )
                .unwrap(),
            untrusted_advice_commitment: None,
            #[cfg(feature = "field-inline")]
            field_inc_commitment: shape
                .counting_commitment(0, plans.field_inc.layout_digest())
                .unwrap(),
        };
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::default());
        let (_, pcs_setup) = prover_shape
            .witness_setup(schedules, plans.trace.layout_digest())
            .unwrap();
        let preprocessing =
            JoltVerifierPreprocessing::<AkitaScheme, NoVectorCommitment<AkitaField>>::new(
                ProgramPreprocessing::Full(Arc::new(program)),
                pcs_setup,
                None,
            )
            .unwrap();
        let io = JoltDevice {
            memory_layout: memory,
            ..JoltDevice::default()
        };
        let mut context = AkitaZkContext::new(&preprocessing, &statement, &io, None).unwrap();
        let key = context.pad_schedule_key();
        assert!(Opening::cached_pad_schedule(shape, key).is_none());
        let schedule = context.pad_layout::<Opening>(shape).unwrap();
        assert_eq!(
            Opening::cached_pad_schedule(shape, key),
            Some((schedule.layout, schedule.prefix_auxiliary)),
        );

        let check_miss = |key| assert!(Opening::cached_pad_schedule(shape, key).is_none());
        let original = context.checked.clone();
        let edits: [fn(&mut CheckedInputs); 7] = [
            |c| c.trace_length <<= 1,
            |c| c.ram_K <<= 1,
            |c| c.untrusted_advice_commitment_present = true,
            |c| c.trusted_advice_commitment_present = true,
            |c| c.zk = false,
            |c| c.public_io.panic = true,
            |c| c.public_io.memory_layout.max_input_size ^= 1,
        ];
        for edit in edits {
            edit(&mut context.checked);
            check_miss(context.pad_schedule_key());
            context.checked = original.clone();
        }

        let mut changed_statement = statement.clone();
        changed_statement.config.rw_config.ram_rw_phase1_num_rounds = u8::MAX;
        context.statement = &changed_statement;
        check_miss(context.pad_schedule_key());
        assert!(context.pad_layout::<Opening>(shape).is_err());
        context.statement = &statement;

        let mut cloned_preprocessing = preprocessing.clone();
        if let ProgramPreprocessing::Full(full) = &mut cloned_preprocessing.program {
            *full = Arc::new((**full).clone());
        }
        context.preprocessing = &cloned_preprocessing;
        assert_eq!(context.pad_schedule_key(), key);
        assert!(Opening::cached_pad_schedule(shape, context.pad_schedule_key()).is_some());

        let mut changed_preprocessing = preprocessing.clone();
        if let ProgramPreprocessing::Full(full) = &mut changed_preprocessing.program {
            Arc::make_mut(full).bytecode.code_size <<= 1;
        }
        context.preprocessing = &changed_preprocessing;
        check_miss(context.pad_schedule_key());
    }
}
