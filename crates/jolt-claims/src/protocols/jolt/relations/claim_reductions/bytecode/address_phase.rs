use jolt_claim_expr::impl_flat_output_expression;
use jolt_field::Ring;
use serde::{Deserialize, Serialize};

use crate::protocols::jolt::geometry::claim_reductions::bytecode::{
    cycle_phase_intermediate_opening, final_output_expr,
};
use crate::protocols::jolt::geometry::claim_reductions::precommitted::TWO_PHASE_DEGREE_BOUND;
use crate::protocols::jolt::{
    JoltChallengeId, JoltDerivedId, JoltExpr, JoltFactoredExpr, JoltOpeningId, JoltRelationId,
    PrecommittedReductionDimensions,
};
use crate::{opening, InputClaims, OutputClaims, SymbolicSumcheck};

/// Final committed-bytecode claims at the reduction's opening point.
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, OutputClaims)]
#[serde(bound(
    serialize = "C: serde::Serialize",
    deserialize = "C: serde::Deserialize<'de>"
))]
#[relation(BytecodeClaimReduction)]
pub struct BytecodeReductionAddressPhaseOutputClaims<C> {
    #[opening(committed = ProgramBytecode)]
    pub bytecode: C,
}

/// Consumed intermediate opening from the stage-6b bytecode cycle phase.
#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
pub struct BytecodeReductionAddressPhaseInputClaims<C> {
    #[opening(BytecodeClaimReductionIntermediate, from = BytecodeClaimReductionCyclePhase)]
    pub cycle_phase_intermediate: C,
}

/// Address phase of the committed-bytecode reduction: reduces the cycle-phase
/// intermediate opening to weighted committed-bytecode claims.
#[derive(Clone)]
pub struct AddressPhase {
    shape: PrecommittedReductionDimensions,
}

impl SymbolicSumcheck for AddressPhase {
    type RelationId = JoltRelationId;
    type OpeningId = JoltOpeningId;
    type DerivedId = JoltDerivedId;
    type ChallengeId = JoltChallengeId;
    type Shape = PrecommittedReductionDimensions;
    type Challenges<F> = crate::NoChallenges<F>;
    type Inputs<C> = BytecodeReductionAddressPhaseInputClaims<C>;
    type Outputs<C> = BytecodeReductionAddressPhaseOutputClaims<C>;

    fn new(shape: PrecommittedReductionDimensions) -> Self {
        Self { shape }
    }

    fn id() -> JoltRelationId {
        JoltRelationId::BytecodeClaimReduction
    }

    fn rounds(&self) -> usize {
        self.shape.address_phase_total_rounds()
    }

    fn degree(&self) -> usize {
        TWO_PHASE_DEGREE_BOUND
    }

    fn round_degree(&self, round: usize) -> usize {
        self.shape.address_round_degree(round)
    }

    fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
        opening(cycle_phase_intermediate_opening())
    }

    impl_flat_output_expression!();

    fn factored_output_expression<F: Ring>(&self) -> JoltFactoredExpr<F> {
        final_output_expr().into()
    }
}
