use std::cell::Cell;

use common::jolt_device::JoltDevice;
use jolt_claims::protocols::jolt::{geometry::dimensions::JoltFormulaDimensions, JoltRelationId};
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_openings::{CommitmentScheme, GroupCommitmentMetadata, GroupSetupMetadata};
use jolt_transcript::{
    verifier_transcript, ChallengeCodec, Encoding, FieldTranscript, ShapeTranscript, Transcript,
    UniformBytes, VerifierState,
};
use jolt_zk::masking::{
    CommittedPadsView, FinishedMaskedSession, MaskedGroupOpening, MaskedMessages, MaskedReader,
    MaskedSession, OperandRule, PadLayout, PadPayload, ResidualRelation, RowsDomain, ValuesDomain,
    ZkError,
};
use serde::{Deserialize, Serialize};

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
    CheckedInputs, JoltStatement, JoltVerifierPreprocessing, ProofTranscriptConfig, VerifierError,
    JOLT_SESSION,
};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WhiteoutStatement<C> {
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
pub struct WhiteoutProof<F, C> {
    pub statement: WhiteoutStatement<C>,
    pub nonces: StagePowNonces,
    pub masked_messages: MaskedMessages<F>,
    #[serde(deserialize_with = "deserialize_argument")]
    pub narg: Vec<u8>,
}

pub struct WhiteoutContext<'a, PCS: CommitmentScheme, VC: VectorCommitment<Field = PCS::Field>> {
    preprocessing: &'a JoltVerifierPreprocessing<PCS, VC>,
    statement: &'a WhiteoutStatement<PCS::Output>,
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

impl<'a, PCS, VC> WhiteoutContext<'a, PCS, VC>
where
    PCS: CommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
{
    pub fn new(
        preprocessing: &'a JoltVerifierPreprocessing<PCS, VC>,
        statement: &'a WhiteoutStatement<PCS::Output>,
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
        self.groups.claims(
            &self.checked,
            self.preprocessing,
            self.statement,
            self.trusted_advice,
            replay,
            transcript,
        )
    }

    pub fn pad_layout<M>(&self, shape: &M::Shape) -> Result<PadSchedule, VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        M::Sponge: UniformBytes,
    {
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
        Ok(PadSchedule {
            layout: domain.layout()?,
            prefix_auxiliary,
        })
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

    /// The prover uses the verifier's replay to recover the same masked claims and rows.
    pub fn replay_stages<M>(
        &self,
        shape: &M::Shape,
        schedule: &PadSchedule,
        tape: &MaskedMessages<PCS::Field>,
        nonces: &StagePowNonces,
        narg: &[u8],
        prover: &mut impl FieldTranscript<PCS::Field>,
    ) -> Result<(Groups<PCS>, JoltResidual<PCS::Field>), VerifierError>
    where
        M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
        for<'b> VerifierState<'b, M::Sponge>: FieldTranscript<PCS::Field>,
    {
        let mut transcript =
            verifier_transcript::<M::Sponge>(&JOLT_SESSION, &self.statement(), narg);
        let mut session = self.verifier_session::<M>(shape, schedule, tape, &mut transcript)?;
        let replay = self.replay(nonces, &mut session, &mut transcript)?;
        let claims = self.groups.claims(
            &self.checked,
            self.preprocessing,
            self.statement,
            self.trusted_advice,
            &replay,
            prover,
        )?;
        Ok((claims, replay.residual))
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
        let mut session = self.verifier_session::<M>(shape, schedule, tape, transcript)?;
        let replay = self.replay(nonces, &mut session, transcript)?;
        let claims = self.verify_claims(&replay, nonces, transcript)?;
        let prefix = M::verify_masked(shape, claims, &mut session.pads, transcript)?;
        let (prefix_values, _) = session
            .channel(transcript)
            .receive_private(schedule.prefix_auxiliary)?;
        let suffix_len = schedule
            .layout
            .auxiliary
            .len()
            .checked_sub(schedule.prefix_auxiliary)
            .ok_or(ZkError::InvalidLayout {
                reason: "Whiteout prefix exceeds the auxiliary block",
            })?;
        let (suffix_values, slots) = session.channel(transcript).receive_private(suffix_len)?;
        let session = session.finish()?;
        let mut relation = ResidualRelation::new(schedule.layout.clone(), 1);
        M::append_prefix_rows(&prefix, &prefix_values, &mut relation)?;
        let mut rows = RowsDomain::new(&mut relation, &suffix_values, slots)?
            .with_operands(OperandRule::MaskedSlot);
        replay.residual.check_stages(
            &mut rows,
            schedule.layout.auxiliary.start,
            Opening::affine,
        )?;
        rows.finish()?;
        Ok((prefix, relation, session))
    }
}

/// Replays the pad schedule using shape commitments and the program memory layout.
pub fn pad_layout_from_preprocessing<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    statement: &WhiteoutStatement<PCS::Output>,
    trusted_advice: Option<&PCS::Output>,
    shape: &M::Shape,
) -> Result<PadSchedule, VerifierError>
where
    PCS: CommitmentScheme,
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
    WhiteoutContext::new(preprocessing, statement, &io, trusted_advice)?.pad_layout::<M>(shape)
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

pub fn verify_whiteout<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    setup: &M::Setup,
    proof: &WhiteoutProof<PCS::Field, PCS::Output>,
    public_io: &JoltDevice,
    trusted_advice: Option<&PCS::Output>,
) -> Result<(), VerifierError>
where
    PCS: CommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
    M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    M::Sponge: UniformBytes,
    for<'a> VerifierState<'a, M::Sponge>: FieldTranscript<PCS::Field>,
{
    verify_whiteout_observed::<PCS, VC, M>(
        preprocessing,
        setup,
        proof,
        public_io,
        trusted_advice,
        |_| {},
    )
}

/// Reports completed verification phases to a profiler.
pub fn verify_whiteout_observed<PCS, VC, M>(
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    setup: &M::Setup,
    proof: &WhiteoutProof<PCS::Field, PCS::Output>,
    public_io: &JoltDevice,
    trusted_advice: Option<&PCS::Output>,
    mut observe: impl FnMut(&'static str),
) -> Result<(), VerifierError>
where
    PCS: CommitmentScheme,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: GroupCommitmentMetadata + Clone + Encoding,
    PCS::Field: ChallengeCodec,
    VC: VectorCommitment<Field = PCS::Field>,
    M: MaskedGroupOpening<PCS::Field, GroupCommitment = PCS::Output>,
    M::Sponge: UniformBytes,
    for<'a> VerifierState<'a, M::Sponge>: FieldTranscript<PCS::Field>,
{
    let context = WhiteoutContext::new(preprocessing, &proof.statement, public_io, trusted_advice)?;
    let shape = M::shape(setup, &context.groups.shape())?;
    let schedule = context.pad_layout::<M>(&shape)?;
    observe("shape_and_pad_layout");
    let mut transcript =
        verifier_transcript::<M::Sponge>(&JOLT_SESSION, &context.statement(), &proof.narg);
    let (prefix, relation, session) = context.residual_relation::<M>(
        &shape,
        &schedule,
        &proof.masked_messages,
        &proof.nonces,
        &mut transcript,
    )?;
    observe("stages_and_masked_prefix");
    M::verify_tail(&shape, &prefix, &relation, &session, &mut transcript)?;
    transcript.check_eof()?;
    observe("whiteout_tail");
    Ok(())
}
