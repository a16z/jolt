use jolt_claim_expr::impl_flat_output_expression;
use jolt_field::Ring;
use serde::{Deserialize, Serialize};

use crate::protocols::jolt::geometry::claim_reductions::precommitted::TWO_PHASE_DEGREE_BOUND;
use crate::protocols::jolt::geometry::claim_reductions::program_image::{
    cycle_phase_program_image_opening, final_output_expr, ram_val_check_contribution_opening,
};
use crate::protocols::jolt::{
    JoltChallengeId, JoltDerivedId, JoltExpr, JoltFactoredExpr, JoltOpeningId, JoltRelationId,
    PrecommittedReductionDimensions,
};
use crate::{opening, InputClaims, OutputClaims, SymbolicSumcheck};

/// The produced `ProgramImageInit` opening (intermediate or final).
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, OutputClaims)]
#[serde(bound(
    serialize = "C: serde::Serialize",
    deserialize = "C: serde::Deserialize<'de>"
))]
#[relation(ProgramImageClaimReductionCyclePhase)]
pub struct ProgramImageReductionCyclePhaseOutputClaims<C> {
    #[opening(committed = ProgramImageInit)]
    pub program_image: C,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
pub struct ProgramImageReductionCyclePhaseInputClaims<C> {
    #[opening(ProgramImageInitContributionRw, from = RamValCheck)]
    pub contribution: C,
}

/// Cycle phase of the program-image reduction: binds the staged
/// `ProgramImageInitContributionRw` scalar to either the cycle-phase
/// intermediate opening (when an address phase follows) or directly to the
/// final committed `ProgramImageInit` opening scaled by `FinalScale`.
#[derive(Clone)]
pub struct CyclePhase {
    shape: PrecommittedReductionDimensions,
}

impl SymbolicSumcheck for CyclePhase {
    type RelationId = JoltRelationId;
    type OpeningId = JoltOpeningId;
    type DerivedId = JoltDerivedId;
    type ChallengeId = JoltChallengeId;
    type Shape = PrecommittedReductionDimensions;
    type Challenges<F> = crate::NoChallenges<F>;
    type Inputs<C> = ProgramImageReductionCyclePhaseInputClaims<C>;
    type Outputs<C> = ProgramImageReductionCyclePhaseOutputClaims<C>;

    fn new(shape: PrecommittedReductionDimensions) -> Self {
        Self { shape }
    }

    fn id() -> JoltRelationId {
        JoltRelationId::ProgramImageClaimReductionCyclePhase
    }

    fn rounds(&self) -> usize {
        self.shape.cycle_phase_total_rounds()
    }

    fn degree(&self) -> usize {
        TWO_PHASE_DEGREE_BOUND
    }

    fn round_degree(&self, round: usize) -> usize {
        self.shape.cycle_round_degree(round)
    }

    fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
        opening(ram_val_check_contribution_opening())
    }

    impl_flat_output_expression!();

    fn factored_output_expression<F: Ring>(&self) -> JoltFactoredExpr<F> {
        let output = if self.shape.has_address_phase() {
            opening(cycle_phase_program_image_opening())
        } else {
            final_output_expr()
        };
        output.into()
    }
}
