use jolt_field::{JoltField, Ring};
use serde::{Deserialize, Serialize};

use super::BytecodeReductionAddressPhaseOutputClaims;
use crate::protocols::jolt::geometry::claim_reductions::bytecode::{
    bytecode_val_stage_opening, cycle_phase_intermediate_opening, final_output_expr,
    COMMITTED_BYTECODE_VALUES,
};
use crate::protocols::jolt::geometry::claim_reductions::precommitted::TWO_PHASE_DEGREE_BOUND;
use crate::protocols::jolt::{
    BytecodeClaimReductionChallenge, JoltChallengeId, JoltDerivedId, JoltExpr, JoltOpeningId,
    JoltRelationId, PrecommittedReductionDimensions,
};
use crate::{
    challenge, opening, InputClaims, MapCells, MissingOpeningValue, OutputClaims,
    SumcheckChallenges, SymbolicSumcheck,
};

#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "C: serde::Serialize",
    deserialize = "C: serde::Deserialize<'de>"
))]
pub enum BytecodeReductionCyclePhaseOutputClaims<C> {
    Intermediate(BytecodeReductionIntermediateClaims<C>),
    Final(BytecodeReductionAddressPhaseOutputClaims<C>),
}

#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, OutputClaims)]
#[serde(bound(
    serialize = "C: serde::Serialize",
    deserialize = "C: serde::Deserialize<'de>"
))]
#[relation(BytecodeClaimReductionCyclePhase)]
pub struct BytecodeReductionIntermediateClaims<C> {
    #[opening(BytecodeClaimReductionIntermediate)]
    pub intermediate: C,
}

impl<C> BytecodeReductionCyclePhaseOutputClaims<C> {
    pub fn intermediate(&self) -> Option<&C> {
        match self {
            Self::Intermediate(claim) => Some(&claim.intermediate),
            Self::Final(_) => None,
        }
    }
    pub fn bytecode(&self) -> Option<&C> {
        match self {
            Self::Final(claim) => Some(&claim.bytecode),
            Self::Intermediate(_) => None,
        }
    }
}

// OutputClaims derives support structs; the enum delegates each exclusive state
// to its derived carrier so opening identities and order still have one owner.
impl<F: JoltField> OutputClaims<F> for BytecodeReductionCyclePhaseOutputClaims<F> {
    fn canonical_order(&self) -> Vec<JoltOpeningId> {
        match self {
            Self::Intermediate(c) => c.canonical_order(),
            Self::Final(c) => c.canonical_order(),
        }
    }
    fn resolve_output(&self, id: &JoltOpeningId) -> Option<F> {
        match self {
            Self::Intermediate(c) => c.resolve_output(id),
            Self::Final(c) => c.resolve_output(id),
        }
    }
    fn from_opening_values(
        mut resolve: impl FnMut(&JoltOpeningId) -> Option<F>,
    ) -> Result<Self, MissingOpeningValue<JoltOpeningId>> {
        if let Some(intermediate) = resolve(&cycle_phase_intermediate_opening()) {
            Ok(Self::Intermediate(BytecodeReductionIntermediateClaims {
                intermediate,
            }))
        } else {
            BytecodeReductionAddressPhaseOutputClaims::from_opening_values(resolve).map(Self::Final)
        }
    }
}

impl<A, B> MapCells<A, B> for BytecodeReductionCyclePhaseOutputClaims<A> {
    type Mapped = BytecodeReductionCyclePhaseOutputClaims<B>;

    fn try_map_cells<E>(
        &self,
        f: &mut impl FnMut(&JoltOpeningId, &A) -> Result<B, E>,
    ) -> Result<Self::Mapped, E> {
        Ok(match self {
            Self::Intermediate(claims) => Self::Mapped::Intermediate(claims.try_map_cells(f)?),
            Self::Final(claims) => Self::Mapped::Final(claims.try_map_cells(f)?),
        })
    }
}

/// The consumed staged `BytecodeValClaim` openings from the bytecode read-RAF
/// address phase.
#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
pub struct BytecodeReductionCyclePhaseInputClaims<C> {
    #[opening(BytecodeValClaim, from = BytecodeReadRaf)]
    pub val_stages: Vec<C>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, SumcheckChallenges)]
#[cfg_attr(feature = "allocative", derive(::allocative::Allocative))]
pub struct BytecodeReductionCyclePhaseChallenges<F> {
    #[challenge(BytecodeClaimReductionChallenge::Eta)]
    pub eta: F,
}

/// Cycle phase of the committed-bytecode reduction: batches the staged
/// `BytecodeValClaim(i)` openings by powers of `eta` and reduces them to either
/// the cycle-phase intermediate opening (when an address phase follows) or the
/// committed `ProgramBytecode` opening weighted by `OutputWeight`.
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
    type Challenges<F> = BytecodeReductionCyclePhaseChallenges<F>;
    type Inputs<C> = BytecodeReductionCyclePhaseInputClaims<C>;
    type Outputs<C> = BytecodeReductionCyclePhaseOutputClaims<C>;

    fn new(shape: PrecommittedReductionDimensions) -> Self {
        Self { shape }
    }

    fn id() -> JoltRelationId {
        JoltRelationId::BytecodeClaimReductionCyclePhase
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
        let eta = challenge(BytecodeClaimReductionChallenge::Eta);
        let mut input = JoltExpr::zero();
        for stage in 0..COMMITTED_BYTECODE_VALUES {
            input = input + eta.clone().pow(stage) * opening(bytecode_val_stage_opening(stage));
        }
        input
    }

    fn output_expression<F: Ring>(&self) -> JoltExpr<F> {
        if self.shape.has_address_phase() {
            opening(cycle_phase_intermediate_opening())
        } else {
            final_output_expr()
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::{
        BytecodeReductionAddressPhaseOutputClaims, BytecodeReductionCyclePhaseOutputClaims,
        BytecodeReductionIntermediateClaims,
    };
    use crate::protocols::jolt::geometry::claim_reductions::bytecode::cycle_phase_intermediate_opening;
    use crate::protocols::jolt::{JoltCommittedPolynomial, JoltOpeningId, JoltRelationId};
    use crate::{MapCells, OutputClaims};
    use jolt_field::{Fr, Ring};

    #[test]
    fn cycle_phase_map_cells_preserves_variant_opening_id_and_errors() {
        let intermediate = BytecodeReductionCyclePhaseOutputClaims::Intermediate(
            BytecodeReductionIntermediateClaims {
                intermediate: Fr::from_u64(5),
            },
        );
        let mut visited = Vec::new();
        let mapped = intermediate
            .try_map_cells(&mut |id, _| {
                visited.push(*id);
                Ok::<u64, ()>(55)
            })
            .unwrap();
        assert_eq!(visited, vec![cycle_phase_intermediate_opening()]);
        assert_eq!(visited, intermediate.canonical_order());
        assert_eq!(
            mapped,
            BytecodeReductionCyclePhaseOutputClaims::Intermediate(
                BytecodeReductionIntermediateClaims { intermediate: 55 }
            )
        );

        let final_claims = BytecodeReductionCyclePhaseOutputClaims::Final(
            BytecodeReductionAddressPhaseOutputClaims {
                bytecode: Fr::from_u64(9),
            },
        );
        let mut final_visited = Vec::new();
        let mapped_final = final_claims
            .try_map_cells(&mut |id, _| {
                final_visited.push(*id);
                Ok::<u64, ()>(99)
            })
            .unwrap();
        assert_eq!(
            final_visited,
            vec![JoltOpeningId::committed(
                JoltCommittedPolynomial::ProgramBytecode,
                JoltRelationId::BytecodeClaimReduction,
            )]
        );
        assert_eq!(final_visited, final_claims.canonical_order());
        assert_eq!(
            mapped_final,
            BytecodeReductionCyclePhaseOutputClaims::Final(
                BytecodeReductionAddressPhaseOutputClaims { bytecode: 99 }
            )
        );

        let mut calls = 0usize;
        let err = final_claims.try_map_cells(&mut |_, _| {
            calls += 1;
            Err::<u64, &'static str>("boom")
        });
        assert_eq!(err, Err("boom"));
        assert_eq!(calls, 1);
    }
}
