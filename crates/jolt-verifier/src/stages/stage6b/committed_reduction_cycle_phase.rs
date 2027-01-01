//! The stage 6b committed-program claim-reduction cycle phases.
//!
//! In committed-program mode the advice, program-image, and bytecode
//! polynomials are reduced over the shared precommitted schedule. Each reduction's
//! cycle phase runs here (stage 6b); when the polynomial still has active
//! address-phase rounds it stages an intermediate opening consumed by stage 7,
//! otherwise it completes here, opening the committed polynomial under a
//! final output weight.
//!
//! Each relation OVERRIDES [`ConcreteSumcheck::expected_output`] to evaluate the
//! scale at the produced opening point via the layout's
//! `cycle_phase_*_at_opening_point` helpers. Soundness: when the reduction
//! completes here, stage 8 opens the commitment at that same point, so the
//! final check binds the claim to the committed polynomial. In every layout
//! that finishes in the cycle phase the point follows the commitment layout's
//! variable order; `PrecommittedClaimReduction::new` rejects a cycle-final
//! layout where it would not.
//! The output expression is bypassed (not the `derive_output_term` path) because the
//! produced opening id is dynamic in `has_address_phase`; the override computes
//! exactly the formula value, so the clear path and BlindFold stay in sync.

#[cfg(all(feature = "akita", feature = "field-inline"))]
use jolt_claims::protocols::composed::geometry::committed_bytecode::FieldRegisterLaneInputs;
use jolt_claims::protocols::jolt::geometry::claim_reductions::advice::ram_val_check_advice_opening;
#[cfg(not(all(feature = "akita", feature = "field-inline")))]
use jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::lane_weights;
use jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::BytecodeLaneWeightInputs;
use jolt_claims::protocols::jolt::relations;
pub use jolt_claims::protocols::jolt::relations::claim_reductions::advice::{
    TrustedAdviceCyclePhaseInputClaims, TrustedAdviceCyclePhaseOutputClaims,
    UntrustedAdviceCyclePhaseInputClaims, UntrustedAdviceCyclePhaseOutputClaims,
};
use jolt_claims::protocols::jolt::relations::claim_reductions::bytecode::{
    BytecodeReductionAddressPhaseOutputClaims, BytecodeReductionIntermediateClaims,
    CyclePhase as BytecodeCyclePhase,
};
pub use jolt_claims::protocols::jolt::relations::claim_reductions::bytecode::{
    BytecodeReductionCyclePhaseChallenges, BytecodeReductionCyclePhaseInputClaims,
    BytecodeReductionCyclePhaseOutputClaims,
};
pub use jolt_claims::protocols::jolt::relations::claim_reductions::program_image::{
    ProgramImageReductionCyclePhaseInputClaims, ProgramImageReductionCyclePhaseOutputClaims,
};
#[cfg(all(feature = "akita", feature = "zk"))]
use jolt_claims::protocols::jolt::JoltDerivedId;
use jolt_claims::protocols::jolt::{
    AdviceClaimReductionLayout, BytecodeClaimReductionLayout, JoltAdviceKind, JoltRelationId,
    PrecommittedReductionLayout, ProgramImageClaimReductionLayout,
};
use jolt_claims::{NoChallenges, SymbolicSumcheck};
use jolt_field::JoltField;

use super::outputs::BytecodeReductionWeights;
#[cfg(all(feature = "akita", feature = "zk"))]
use crate::stages::relations::ComposedOpeningId;
use crate::stages::relations::ConcreteSumcheck;
use crate::stages::stage4::RamValCheckInitialEvaluation;
use crate::VerifierError;

/// Wire the consumed RAM value-check trusted-advice opening *value* off the RAM
/// value-check initial evaluation. Clear-only. Errors if the RAM value-check
/// produced no trusted-advice contribution (the reduction runs only when it did).
pub fn trusted_advice_cycle_phase_input_values_from_upstream<F: JoltField>(
    ram_val_check_init: &RamValCheckInitialEvaluation<F>,
) -> Result<TrustedAdviceCyclePhaseInputClaims<F>, VerifierError> {
    let trusted = ram_val_check_init
        .advice_contribution(JoltAdviceKind::Trusted)
        .map(|contribution| contribution.opening_value)
        .ok_or(VerifierError::MissingOpeningClaim {
            id: ram_val_check_advice_opening(JoltAdviceKind::Trusted).into(),
        })?;
    Ok(TrustedAdviceCyclePhaseInputClaims { trusted })
}

/// Wire the consumed RAM value-check untrusted-advice opening *value*. Clear-only.
pub fn untrusted_advice_cycle_phase_input_values_from_upstream<F: JoltField>(
    ram_val_check_init: &RamValCheckInitialEvaluation<F>,
) -> Result<UntrustedAdviceCyclePhaseInputClaims<F>, VerifierError> {
    let untrusted = ram_val_check_init
        .advice_contribution(JoltAdviceKind::Untrusted)
        .map(|contribution| contribution.opening_value)
        .ok_or(VerifierError::MissingOpeningClaim {
            id: ram_val_check_advice_opening(JoltAdviceKind::Untrusted).into(),
        })?;
    Ok(UntrustedAdviceCyclePhaseInputClaims { untrusted })
}

/// Wire the staged RAM value-check advice RAM-address *point* off the RAM
/// value-check initial evaluation — the clear-only reference the advice
/// `FinalScale` terms read. `None` when the RAM value-check produced no
/// contribution of this kind.
pub fn advice_reference_point_from_upstream<F: JoltField>(
    ram_val_check_init: &RamValCheckInitialEvaluation<F>,
    kind: JoltAdviceKind,
) -> Option<Vec<F>> {
    ram_val_check_init
        .advice_contribution(kind)
        .map(|contribution| contribution.opening_point.clone())
}

fn advice_public_failed(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimPublicInputFailed {
        stage: JoltRelationId::AdviceClaimReductionCyclePhase,
        reason: reason.to_string(),
    }
}

#[derive(Clone)]
pub struct TrustedAdviceCyclePhase<F: JoltField> {
    symbolic: relations::claim_reductions::advice::TrustedCyclePhase,
    layout: AdviceClaimReductionLayout,
    /// The RAM address point of the staged advice opening from RAM value-check;
    /// the `FinalScale` public compares the produced opening point against it.
    /// `None` in ZK, where `expected_output` (its only reader) never runs.
    reference_opening_point: Option<Vec<F>>,
}

impl<F: JoltField> TrustedAdviceCyclePhase<F> {
    pub fn new(
        layout: &AdviceClaimReductionLayout,
        reference_opening_point: Option<Vec<F>>,
    ) -> Self {
        Self {
            symbolic: relations::claim_reductions::advice::TrustedCyclePhase::new(
                layout.dimensions(),
            ),
            layout: layout.clone(),
            reference_opening_point,
        }
    }

    pub fn layout(&self) -> &AdviceClaimReductionLayout {
        &self.layout
    }

    /// The staged RAM value-check advice point the kernel's eq table binds
    /// against (`None` in ZK, where no clear kernel runs).
    pub fn reference_opening_point(&self) -> Option<&[F]> {
        self.reference_opening_point.as_deref()
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for TrustedAdviceCyclePhase<F> {
    type Symbolic = relations::claim_reductions::advice::TrustedCyclePhase;

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    /// Precommitted cycle-phase reductions are bound on the offset-0 prefix of
    /// the batch challenge vector, not the front-loaded suffix.
    fn instance_point_offset(&self, _batch_num_vars: usize) -> Result<usize, VerifierError> {
        Ok(0)
    }

    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        _input_points: &TrustedAdviceCyclePhaseInputClaims<Vec<F>>,
    ) -> Result<TrustedAdviceCyclePhaseOutputClaims<Vec<F>>, VerifierError> {
        let opening_point = self
            .layout
            .cycle_phase_opening_point(sumcheck_point)
            .map_err(advice_public_failed)?;
        Ok(TrustedAdviceCyclePhaseOutputClaims {
            trusted: opening_point,
        })
    }

    fn expected_output(
        &self,
        _input_points: &TrustedAdviceCyclePhaseInputClaims<Vec<F>>,
        output_values: &TrustedAdviceCyclePhaseOutputClaims<F>,
        output_points: &TrustedAdviceCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let value = output_values.trusted;
        if self.layout.dimensions().has_address_phase() {
            Ok(value)
        } else {
            let reference_opening_point =
                self.reference_opening_point.as_ref().ok_or_else(|| {
                    advice_public_failed("advice reference opening point unavailable")
                })?;
            let scale = self
                .layout
                .cycle_phase_scale_at_opening_point(
                    reference_opening_point,
                    output_points.trusted(),
                )
                .map_err(advice_public_failed)?;
            Ok(scale * value)
        }
    }
}

#[derive(Clone)]
pub struct UntrustedAdviceCyclePhase<F: JoltField> {
    symbolic: relations::claim_reductions::advice::UntrustedCyclePhase,
    layout: AdviceClaimReductionLayout,
    /// The RAM address point of the staged advice opening from RAM value-check;
    /// the `FinalScale` public compares the produced opening point against it.
    /// `None` in ZK, where `expected_output` (its only reader) never runs.
    reference_opening_point: Option<Vec<F>>,
}

impl<F: JoltField> UntrustedAdviceCyclePhase<F> {
    pub fn new(
        layout: &AdviceClaimReductionLayout,
        reference_opening_point: Option<Vec<F>>,
    ) -> Self {
        Self {
            symbolic: relations::claim_reductions::advice::UntrustedCyclePhase::new(
                layout.dimensions(),
            ),
            layout: layout.clone(),
            reference_opening_point,
        }
    }

    pub fn layout(&self) -> &AdviceClaimReductionLayout {
        &self.layout
    }

    /// The staged RAM value-check advice point the kernel's eq table binds
    /// against (`None` in ZK, where no clear kernel runs).
    pub fn reference_opening_point(&self) -> Option<&[F]> {
        self.reference_opening_point.as_deref()
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for UntrustedAdviceCyclePhase<F> {
    type Symbolic = relations::claim_reductions::advice::UntrustedCyclePhase;

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    fn instance_point_offset(&self, _batch_num_vars: usize) -> Result<usize, VerifierError> {
        Ok(0)
    }

    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        _input_points: &UntrustedAdviceCyclePhaseInputClaims<Vec<F>>,
    ) -> Result<UntrustedAdviceCyclePhaseOutputClaims<Vec<F>>, VerifierError> {
        let opening_point = self
            .layout
            .cycle_phase_opening_point(sumcheck_point)
            .map_err(advice_public_failed)?;
        Ok(UntrustedAdviceCyclePhaseOutputClaims {
            untrusted: opening_point,
        })
    }

    fn expected_output(
        &self,
        _input_points: &UntrustedAdviceCyclePhaseInputClaims<Vec<F>>,
        output_values: &UntrustedAdviceCyclePhaseOutputClaims<F>,
        output_points: &UntrustedAdviceCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        let value = output_values.untrusted;
        if self.layout.dimensions().has_address_phase() {
            Ok(value)
        } else {
            let reference_opening_point =
                self.reference_opening_point.as_ref().ok_or_else(|| {
                    advice_public_failed("advice reference opening point unavailable")
                })?;
            let scale = self
                .layout
                .cycle_phase_scale_at_opening_point(
                    reference_opening_point,
                    output_points.untrusted(),
                )
                .map_err(advice_public_failed)?;
            Ok(scale * value)
        }
    }
}

/// Wire the consumed RAM value-check program-image contribution *value*.
/// Clear-only.
pub fn program_image_reduction_cycle_phase_input_values_from_upstream<F: JoltField>(
    ram_val_check_init: &RamValCheckInitialEvaluation<F>,
) -> Result<ProgramImageReductionCyclePhaseInputClaims<F>, VerifierError> {
    let (_, value) = ram_val_check_init
        .program_image_contribution
        .as_ref()
        .ok_or_else(|| {
            program_image_public_failed("missing RAM value-check program-image contribution")
        })?;
    Ok(ProgramImageReductionCyclePhaseInputClaims {
        contribution: *value,
    })
}

#[derive(Clone)]
pub struct ProgramImageReductionCyclePhase<F: JoltField> {
    symbolic: relations::claim_reductions::program_image::CyclePhase,
    layout: ProgramImageClaimReductionLayout,
    /// The RAM address component of the `RamVal` opening from RAM read-write
    /// checking; the `FinalScale` public compares the produced opening point
    /// against it.
    r_addr_rw: Vec<F>,
}

impl<F: JoltField> ProgramImageReductionCyclePhase<F> {
    pub fn new(layout: &ProgramImageClaimReductionLayout, r_addr_rw: Vec<F>) -> Self {
        Self {
            symbolic: relations::claim_reductions::program_image::CyclePhase::new(
                layout.dimensions(),
            ),
            layout: layout.clone(),
            r_addr_rw,
        }
    }

    pub fn layout(&self) -> &ProgramImageClaimReductionLayout {
        &self.layout
    }

    /// The RAM address component of the stage-2 `RamVal` opening the kernel's
    /// shifted eq slice binds against.
    pub fn r_addr_rw(&self) -> &[F] {
        &self.r_addr_rw
    }
}

fn program_image_public_failed(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimPublicInputFailed {
        stage: JoltRelationId::ProgramImageClaimReductionCyclePhase,
        reason: reason.to_string(),
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for ProgramImageReductionCyclePhase<F> {
    type Symbolic = relations::claim_reductions::program_image::CyclePhase;

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    /// Precommitted cycle-phase reductions are bound on the offset-0 prefix of
    /// the batch challenge vector, not the front-loaded suffix.
    fn instance_point_offset(&self, _batch_num_vars: usize) -> Result<usize, VerifierError> {
        Ok(0)
    }

    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        _input_points: &ProgramImageReductionCyclePhaseInputClaims<Vec<F>>,
    ) -> Result<ProgramImageReductionCyclePhaseOutputClaims<Vec<F>>, VerifierError> {
        let opening_point = self
            .layout
            .cycle_phase_opening_point(sumcheck_point)
            .map_err(program_image_public_failed)?;
        Ok(ProgramImageReductionCyclePhaseOutputClaims {
            program_image: opening_point,
        })
    }

    #[cfg(all(feature = "akita", feature = "zk"))]
    fn masked_opening_ids(&self) -> Result<Vec<ComposedOpeningId>, VerifierError> {
        use jolt_claims::protocols::jolt::geometry::claim_reductions::program_image;
        let id = if self.layout.dimensions().has_address_phase() {
            program_image::cycle_phase_program_image_opening()
        } else {
            program_image::final_program_image_opening()
        };
        Ok(vec![id.into()])
    }

    #[cfg(all(feature = "akita", feature = "zk"))]
    fn derive_output_term(
        &self,
        id: &JoltDerivedId,
        _inputs: &ProgramImageReductionCyclePhaseInputClaims<Vec<F>>,
        points: &ProgramImageReductionCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        use jolt_claims::protocols::jolt::ProgramImageClaimReductionPublic;
        if *id
            != JoltDerivedId::ProgramImageClaimReduction(
                ProgramImageClaimReductionPublic::FinalScale,
            )
        {
            return Err(VerifierError::MissingStageClaimDerived { id: (*id).into() });
        }
        self.final_scale(points)
    }

    fn expected_output(
        &self,
        _input_points: &ProgramImageReductionCyclePhaseInputClaims<Vec<F>>,
        output_values: &ProgramImageReductionCyclePhaseOutputClaims<F>,
        output_points: &ProgramImageReductionCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        if self.layout.dimensions().has_address_phase() {
            Ok(output_values.program_image)
        } else {
            Ok(self.final_scale(output_points)? * output_values.program_image)
        }
    }
}

impl<F: JoltField> ProgramImageReductionCyclePhase<F> {
    fn final_scale(
        &self,
        points: &ProgramImageReductionCyclePhaseOutputClaims<Vec<F>>,
    ) -> Result<F, VerifierError> {
        self.layout
            .cycle_phase_scale_at_opening_point(&self.r_addr_rw, points.program_image())
            .map_err(program_image_public_failed)
    }
}

#[derive(Clone)]
pub struct BytecodeReductionCyclePhase<F: JoltField> {
    symbolic: BytecodeCyclePhase,
    layout: BytecodeClaimReductionLayout,
    weights: BytecodeReductionWeights<F>,
}

impl<F: JoltField> BytecodeReductionCyclePhase<F> {
    pub fn new(
        layout: &BytecodeClaimReductionLayout,
        weights: BytecodeReductionWeights<F>,
    ) -> Self {
        Self {
            symbolic: BytecodeCyclePhase::new(layout.dimensions()),
            layout: layout.clone(),
            weights,
        }
    }

    /// The public bytecode claim-reduction weights this member was built
    /// with. Pub: the prove-side recipe reads them back off the
    /// `build_from_parts` batch (they also feed the bytecode reduction kernel
    /// and ride the clear carrier), so the weight fold is single-sourced.
    /// Stage 7's bytecode address phase reads them off the stage-6b clear output
    /// rather than recomputing them.
    pub fn weights(&self) -> &BytecodeReductionWeights<F> {
        &self.weights
    }

    pub fn layout(&self) -> &BytecodeClaimReductionLayout {
        &self.layout
    }
}

/// Fold the stage-6a bytecode read-RAF address opening and the per-stage gamma
/// vectors into the public [`BytecodeReductionWeights`] (the full `r_bc`
/// point and the gamma-folded lane weights) consumed by the bytecode
/// claim-reduction cycle and address phases.
pub fn bytecode_reduction_weights<F: JoltField>(
    layout: &BytecodeClaimReductionLayout,
    lane_inputs: BytecodeLaneWeightInputs<'_, F>,
    #[cfg(all(feature = "akita", feature = "field-inline"))] field: FieldRegisterLaneInputs<'_, F>,
    bytecode_r_address: &[F],
) -> Result<BytecodeReductionWeights<F>, VerifierError> {
    let address_point = layout
        .address_point(bytecode_r_address)
        .map_err(bytecode_public_failed)?;
    #[cfg(all(feature = "akita", feature = "field-inline"))]
    let lane_weights = field
        .lane_weights(lane_inputs)
        .map_err(bytecode_public_failed)?;
    #[cfg(not(all(feature = "akita", feature = "field-inline")))]
    let lane_weights = lane_weights(lane_inputs).map_err(bytecode_public_failed)?;
    Ok(BytecodeReductionWeights {
        r_bc: address_point,
        lane_weights,
    })
}

fn bytecode_public_failed(reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimPublicInputFailed {
        stage: JoltRelationId::BytecodeClaimReductionCyclePhase,
        reason: reason.to_string(),
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for BytecodeReductionCyclePhase<F> {
    type Symbolic = BytecodeCyclePhase;

    fn symbolic(&self) -> &Self::Symbolic {
        &self.symbolic
    }

    /// Precommitted cycle-phase reductions are bound on the offset-0 prefix of
    /// the batch challenge vector, not the front-loaded suffix.
    fn instance_point_offset(&self, _batch_num_vars: usize) -> Result<usize, VerifierError> {
        Ok(0)
    }

    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        _input_points: &BytecodeReductionCyclePhaseInputClaims<Vec<F>>,
    ) -> Result<BytecodeReductionCyclePhaseOutputClaims<Vec<F>>, VerifierError> {
        let opening_point = self
            .layout
            .cycle_phase_opening_point(sumcheck_point)
            .map_err(bytecode_public_failed)?;

        Ok(if self.layout.dimensions().has_address_phase() {
            BytecodeReductionCyclePhaseOutputClaims::Intermediate(
                BytecodeReductionIntermediateClaims {
                    intermediate: opening_point,
                },
            )
        } else {
            BytecodeReductionCyclePhaseOutputClaims::Final(
                BytecodeReductionAddressPhaseOutputClaims {
                    bytecode: opening_point,
                },
            )
        })
    }

    #[cfg(all(feature = "akita", feature = "zk"))]
    fn derive_output_term(
        &self,
        id: &JoltDerivedId,
        _inputs: &BytecodeReductionCyclePhaseInputClaims<Vec<F>>,
        points: &BytecodeReductionCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &BytecodeReductionCyclePhaseChallenges<F>,
    ) -> Result<F, VerifierError> {
        use jolt_claims::protocols::jolt::BytecodeClaimReductionPublic;
        if *id != JoltDerivedId::BytecodeClaimReduction(BytecodeClaimReductionPublic::OutputWeight)
        {
            return Err(VerifierError::MissingStageClaimDerived { id: (*id).into() });
        }
        self.final_weight(points)
    }

    fn expected_output(
        &self,
        _input_points: &BytecodeReductionCyclePhaseInputClaims<Vec<F>>,
        output_values: &BytecodeReductionCyclePhaseOutputClaims<F>,
        output_points: &BytecodeReductionCyclePhaseOutputClaims<Vec<F>>,
        _challenges: &BytecodeReductionCyclePhaseChallenges<F>,
    ) -> Result<F, VerifierError> {
        if self.layout.dimensions().has_address_phase() {
            return output_values
                .intermediate()
                .copied()
                .ok_or_else(|| bytecode_public_failed("expected bytecode intermediate"));
        }
        let value = output_values
            .bytecode()
            .copied()
            .ok_or_else(|| bytecode_public_failed("expected final bytecode claim"))?;
        Ok(value * self.final_weight(output_points)?)
    }
}

impl<F: JoltField> BytecodeReductionCyclePhase<F> {
    fn final_weight(
        &self,
        points: &BytecodeReductionCyclePhaseOutputClaims<Vec<F>>,
    ) -> Result<F, VerifierError> {
        let point = points
            .bytecode()
            .ok_or_else(|| bytecode_public_failed("expected final bytecode point"))?;
        self.layout
            .cycle_phase_final_output_weight_at_opening_point(self.weights.as_inputs(), point)
            .map_err(bytecode_public_failed)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "contract assertions fail loudly")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::claim_reductions::bytecode::{
        cycle_phase_output_openings, COMMITTED_BYTECODE_LANE_CAPACITY,
    };
    use jolt_claims::protocols::jolt::geometry::committed_openings::final_opening_id;
    use jolt_claims::protocols::jolt::{
        JoltCommittedPolynomial, PrecommittedClaimReduction, TracePolynomialOrder,
    };
    use jolt_claims::OutputClaims;
    use jolt_field::{Fr, Ring};

    use super::*;

    #[test]
    fn cycle_only_bytecode_final_opening_contract() {
        let reference = PrecommittedClaimReduction::scheduling_reference(20, &[10], 4);
        let layout = BytecodeClaimReductionLayout::balanced(
            TracePolynomialOrder::CycleMajor,
            16,
            reference,
            2,
        )
        .unwrap();
        assert!(!layout.dimensions().has_address_phase());
        let weights = BytecodeReductionWeights {
            r_bc: vec![Fr::from_u64(3)],
            lane_weights: vec![Fr::from_u64(7); COMMITTED_BYTECODE_LANE_CAPACITY],
        };
        let relation = BytecodeReductionCyclePhase::new(&layout, weights.clone());
        let challenges = BytecodeReductionCyclePhaseChallenges {
            eta: Fr::from_u64(11),
        };
        let points = relation
            .derive_opening_points(
                &vec![Fr::from_u64(5); layout.dimensions().cycle_phase_total_rounds()],
                &Default::default(),
            )
            .unwrap();
        assert!(matches!(
            points,
            BytecodeReductionCyclePhaseOutputClaims::Final(_)
        ));
        let value = Fr::from_u64(13);
        let values = BytecodeReductionCyclePhaseOutputClaims::Final(
            BytecodeReductionAddressPhaseOutputClaims { bytecode: value },
        );
        let ids = values.canonical_order();
        assert_eq!(ids, cycle_phase_output_openings(layout.dimensions()));
        assert_eq!(
            ids,
            vec![final_opening_id(JoltCommittedPolynomial::ProgramBytecode)]
        );
        let weight = layout
            .cycle_phase_final_output_weight_at_opening_point(
                weights.as_inputs(),
                points.bytecode().unwrap(),
            )
            .unwrap();
        assert_eq!(
            relation
                .expected_output(&Default::default(), &values, &points, &challenges)
                .unwrap(),
            value * weight
        );
        assert!(relation
            .expected_output(
                &Default::default(),
                &BytecodeReductionCyclePhaseOutputClaims::Intermediate(
                    BytecodeReductionIntermediateClaims {
                        intermediate: value
                    },
                ),
                &points,
                &challenges,
            )
            .is_err());
    }
}
