use std::collections::BTreeMap;

use common::jolt_device::MemoryLayout;

#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::{
    geometry::claim_reductions::increments::field_rd_inc_reduced, lattice::FieldIncLayout,
};
use jolt_claims::protocols::jolt::{
    geometry::{
        bytecode::fused_inc_read_raf_opening,
        committed_openings::final_opening_id,
        dimensions::{CommitmentMatrixShape, JoltFormulaDimensions},
        ram::val_check_advice_opening,
    },
    lattice::{
        increments::FusedIncLayout,
        packing::{
            advice_packing_plan, committed_program_packing_plan, PrecommittedPackingPlan,
            PrefixPackedObjectPlan,
        },
        strategy::{OneHotTraceLayoutPlan, ONE_HOT_TRACE_LAYOUT},
        OneHotTraceShape,
    },
    JoltAdviceKind, JoltCommittedPolynomial, JoltRelationId, TracePolynomialOrder,
};
use jolt_crypto::{Commitment, VectorCommitment};
use jolt_field::JoltField;
use jolt_openings::{
    EvaluationClaim, GroupCommitmentMetadata, GroupSetupMetadata, VerifierCommitmentScheme,
};
use jolt_poly::Point;
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{DenseSource, MaskedGroupClaim, MaskedOpeningShape, PrecommittedShape};

use super::{replay::Replay, AkitaZkStatement, Opening};
use crate::stages::stage8::{
    akita::{
        has_selectors, one_hot_trace_claim, validate_group_commitment_metadata,
        validate_one_hot_trace_metadata,
    },
    precommitted_final_openings,
};
use crate::{CheckedInputs, JoltVerifierPreprocessing, ProofTranscriptConfig, VerifierError};

pub(super) type Groups<P> =
    Vec<MaskedGroupClaim<<P as VerifierCommitmentScheme>::Field, <P as Commitment>::Output>>;

pub struct GroupPlans {
    pub untrusted_advice: Option<PrefixPackedObjectPlan>,
    pub trusted_advice: Option<PrefixPackedObjectPlan>,
    pub program: Option<PrecommittedPackingPlan>,
    pub trace: OneHotTraceLayoutPlan,
    pub fused_inc: FusedIncLayout,
    #[cfg(feature = "field-inline")]
    pub field_inc: FieldIncLayout,
    chunk_bits: usize,
}

pub(super) fn batch_failed(error: impl ToString) -> VerifierError {
    VerifierError::FinalOpeningBatchFailed {
        reason: error.to_string(),
    }
}

impl GroupPlans {
    pub fn new<PCS, VC>(
        checked: &CheckedInputs,
        preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
        config: &ProofTranscriptConfig,
        dimensions: &JoltFormulaDimensions,
    ) -> Result<Self, VerifierError>
    where
        PCS: VerifierCommitmentScheme,
        VC: VectorCommitment<Field = PCS::Field>,
    {
        let program = preprocessing
            .program
            .committed()
            .map(|_| preprocessing.program.program_image_len_words());
        Self::from_shape(
            config,
            dimensions,
            &checked.public_io.memory_layout,
            (
                checked.untrusted_advice_commitment_present,
                checked.trusted_advice_commitment_present,
            ),
            program.map(|image_words| (preprocessing.program.bytecode_len(), image_words)),
        )
    }

    pub fn from_shape(
        config: &ProofTranscriptConfig,
        dimensions: &JoltFormulaDimensions,
        memory: &MemoryLayout,
        advice_presence: (bool, bool),
        program_dimensions: Option<(usize, usize)>,
    ) -> Result<Self, VerifierError> {
        if config.trace_polynomial_order != TracePolynomialOrder::CycleMajor {
            return Err(batch_failed(
                "Whiteout requires cycle-major trace polynomials",
            ));
        }
        let advice = |kind, size, present: bool| {
            present
                .then(|| {
                    let bytes = usize::try_from(size).map_err(batch_failed)?;
                    let word_vars =
                        CommitmentMatrixShape::advice_from_max_bytes(bytes).total_vars();
                    advice_packing_plan(kind, word_vars).map_err(batch_failed)
                })
                .transpose()
        };
        let untrusted_advice = advice(
            JoltAdviceKind::Untrusted,
            memory.max_untrusted_advice_size,
            advice_presence.0,
        )?;
        let trusted_advice = advice(
            JoltAdviceKind::Trusted,
            memory.max_trusted_advice_size,
            advice_presence.1,
        )?;
        let program = program_dimensions
            .map(|(bytecode_len, image_words)| {
                committed_program_packing_plan(
                    bytecode_len,
                    image_words,
                    config.trace_polynomial_order,
                )
            })
            .transpose()
            .map_err(batch_failed)?;
        let log_t = dimensions.trace.log_t();
        let chunk_bits = config.one_hot_config.committed_chunk_bits();
        let trace = ONE_HOT_TRACE_LAYOUT
            .plan(&OneHotTraceShape {
                ra_layout: dimensions.ra_layout,
                log_t,
                log_k_chunk: chunk_bits,
            })
            .map_err(batch_failed)?;
        Ok(Self {
            untrusted_advice,
            trusted_advice,
            program,
            trace,
            fused_inc: FusedIncLayout::new(log_t),
            #[cfg(feature = "field-inline")]
            field_inc: FieldIncLayout::new(log_t),
            chunk_bits,
        })
    }

    fn packing_plans(&self) -> impl Iterator<Item = &PrefixPackedObjectPlan> {
        self.untrusted_advice
            .iter()
            .chain(&self.trusted_advice)
            .chain(
                self.program
                    .iter()
                    .flat_map(|plan| [&plan.bytecode, &plan.program_image]),
            )
    }

    pub fn has_selectors(&self) -> bool {
        has_selectors(self.packing_plans())
    }

    pub fn shape(&self) -> MaskedOpeningShape {
        let bounded = |num_vars| PrecommittedShape {
            num_vars,
            source: DenseSource::Bounded,
        };
        let packed = |plan: &PrefixPackedObjectPlan| bounded(plan.packing().packed_num_vars());
        let mut precommitted: Vec<_> = self
            .untrusted_advice
            .iter()
            .chain(&self.trusted_advice)
            .map(packed)
            .collect();
        #[cfg(feature = "field-inline")]
        precommitted.push(PrecommittedShape {
            num_vars: self.field_inc.num_vars(),
            source: DenseSource::FullField,
        });
        precommitted.extend(
            self.program
                .iter()
                .flat_map(|plans| [&plans.bytecode, &plans.program_image])
                .map(packed),
        );
        precommitted.push(bounded(self.fused_inc.num_vars()));
        MaskedOpeningShape {
            precommitted,
            num_vars: self.trace.num_vars(),
            num_polys: self.trace.ids().len(),
        }
    }

    pub(super) fn validate<PCS, VC>(
        &self,
        preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
        proof: &AkitaZkStatement<PCS::Output>,
        trusted_advice: Option<&PCS::Output>,
    ) -> Result<(), VerifierError>
    where
        PCS: VerifierCommitmentScheme,
        PCS::VerifierSetup: GroupSetupMetadata,
        PCS::Output: GroupCommitmentMetadata,
        VC: VectorCommitment<Field = PCS::Field>,
    {
        let one_hot_k = u32::try_from(self.chunk_bits)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .ok_or_else(|| batch_failed("invalid Whiteout one-hot chunk width"))?;
        validate_one_hot_trace_metadata(
            &proof.trace_commitment,
            &preprocessing.pcs_setup,
            self.trace.layout_digest(),
            self.trace.num_vars(),
            self.trace.ids().len(),
            one_hot_k,
        )?;
        validate_group_commitment_metadata(
            &proof.fused_inc_commitment,
            self.fused_inc.layout_digest(),
            self.fused_inc.num_vars(),
        )?;
        #[cfg(feature = "field-inline")]
        validate_group_commitment_metadata(
            &proof.field_inc_commitment,
            self.field_inc.layout_digest(),
            self.field_inc.num_vars(),
        )?;
        for (plan, commitment) in [
            (
                self.untrusted_advice.as_ref(),
                proof.untrusted_advice_commitment.as_ref(),
            ),
            (self.trusted_advice.as_ref(), trusted_advice),
            (
                self.program.as_ref().map(|plans| &plans.bytecode),
                preprocessing
                    .program
                    .committed()
                    .map(|program| &program.bytecode_commitment),
            ),
            (
                self.program.as_ref().map(|plans| &plans.program_image),
                preprocessing
                    .program
                    .committed()
                    .map(|program| &program.program_image_commitment),
            ),
        ] {
            match (plan, commitment) {
                (Some(plan), Some(commitment)) => validate_group_commitment_metadata(
                    commitment,
                    plan.layout_digest(),
                    plan.packing().packed_num_vars(),
                )?,
                (None, None) => {}
                _ => {
                    return Err(batch_failed(
                        "Whiteout statement and commitment presence differ",
                    ))
                }
            }
        }
        Ok(())
    }

    pub(super) fn claims<PCS, VC, T>(
        &self,
        checked: &CheckedInputs,
        preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
        proof: &AkitaZkStatement<PCS::Output>,
        trusted_advice: Option<&PCS::Output>,
        replay: &Replay<PCS::Field>,
        transcript: &mut T,
    ) -> Result<Groups<PCS>, VerifierError>
    where
        PCS: VerifierCommitmentScheme,
        PCS::Output: Clone,
        VC: VectorCommitment<Field = PCS::Field>,
        T: FieldTranscript<PCS::Field>,
    {
        let mut groups = Vec::new();
        for (kind, plan, commitment) in [
            (
                JoltAdviceKind::Untrusted,
                self.untrusted_advice.as_ref(),
                proof.untrusted_advice_commitment.as_ref(),
            ),
            (
                JoltAdviceKind::Trusted,
                self.trusted_advice.as_ref(),
                trusted_advice,
            ),
        ] {
            if let (Some(plan), Some(commitment)) = (plan, commitment) {
                let id = val_check_advice_opening(kind).into();
                let block = replay
                    .ram_init
                    .advice_block(kind)
                    .ok_or(VerifierError::MissingOpeningClaim { id })?;
                groups.push(packed_claim(
                    plan,
                    commitment,
                    &block.opening_point,
                    replay.residual.opening(id)?,
                    transcript,
                )?);
            }
        }
        #[cfg(feature = "field-inline")]
        groups.push(MaskedGroupClaim {
            commitment: proof.field_inc_commitment.clone(),
            point: self
                .field_inc
                .opening_point(replay.stage6b.field_registers_inc_opening_point())
                .map_err(batch_failed)?,
            evaluations: vec![replay
                .residual
                .opening(field_rd_inc_reduced().into())?
                .affine()],
        });
        if let (Some(plans), Some(program)) =
            (self.program.as_ref(), preprocessing.program.committed())
        {
            let openings = precommitted_final_openings(
                &checked.precommitted,
                &replay.stage7,
                &replay.stage6b,
                None,
            )?;
            for (polynomial, plan, commitment) in [
                (
                    JoltCommittedPolynomial::ProgramBytecode,
                    &plans.bytecode,
                    &program.bytecode_commitment,
                ),
                (
                    JoltCommittedPolynomial::ProgramImageInit,
                    &plans.program_image,
                    &program.program_image_commitment,
                ),
            ] {
                let id = final_opening_id(polynomial).into();
                let opening = openings
                    .iter()
                    .find(|opening| opening.polynomial == polynomial)
                    .ok_or(VerifierError::MissingOpeningClaim { id })?;
                groups.push(packed_claim(
                    plan,
                    commitment,
                    &opening.point,
                    replay.residual.opening(id)?,
                    transcript,
                )?);
            }
        }
        groups.push(MaskedGroupClaim {
            commitment: proof.fused_inc_commitment.clone(),
            point: self
                .fused_inc
                .opening_point(replay.stage6b.fused_inc_opening_point())
                .map_err(batch_failed)?,
            evaluations: vec![replay
                .residual
                .opening(fused_inc_read_raf_opening().into())?
                .affine()],
        });

        let point = replay
            .stage7
            .hamming_weight_opening_point()
            .ok_or_else(|| VerifierError::StageClaimPublicInputFailed {
                stage: JoltRelationId::HammingWeightClaimReduction,
                reason: "missing Whiteout trace opening point".into(),
            })?;
        let mut leaves = BTreeMap::new();
        let mut evaluations = Vec::new();
        for &polynomial in self.trace.ids() {
            let opening = replay
                .residual
                .opening(final_opening_id(polynomial).into())?;
            let _previous = leaves.insert(
                polynomial,
                EvaluationClaim::new(Point::high_to_low(point.to_vec()), opening.masked),
            );
            evaluations.push(opening.affine());
        }
        let trace = one_hot_trace_claim(
            &self.trace,
            self.chunk_bits,
            &leaves,
            &proof.trace_commitment,
        )?;
        groups.push(MaskedGroupClaim {
            commitment: trace.commitment,
            point: trace.point,
            evaluations,
        });
        Ok(groups)
    }
}

fn packed_claim<F, C, T>(
    plan: &PrefixPackedObjectPlan,
    commitment: &C,
    point: &[F],
    opening: Opening<F>,
    transcript: &mut T,
) -> Result<MaskedGroupClaim<F, C>, VerifierError>
where
    F: JoltField,
    C: Clone,
    T: FieldTranscript<F>,
{
    let leaves = plan
        .packing()
        .ids()
        .iter()
        .map(|&id| {
            (
                id,
                EvaluationClaim::new(Point::high_to_low(point.to_vec()), opening.masked),
            )
        })
        .collect();
    let semantic = plan.packed_claims(&leaves).map_err(batch_failed)?;
    let physical = plan
        .packing()
        .reduce_claims(&semantic, transcript)
        .map_err(batch_failed)?;
    let (selector, _) = physical
        .point
        .as_slice()
        .split_at_checked(plan.packing().selector_num_vars())
        .ok_or_else(|| batch_failed("invalid Whiteout selector point"))?;
    let scale = plan
        .packing()
        .reduce_evaluations(selector, &[F::one()])
        .map_err(batch_failed)?;
    Ok(MaskedGroupClaim {
        commitment: commitment.clone(),
        point: physical.point.as_slice().to_vec(),
        evaluations: vec![opening.affine().scale(scale)],
    })
}
