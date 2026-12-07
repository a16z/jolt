//! The Twist claim-reduction identities: the value reduction (γ-fold to
//! the Spartan point) and the increment reduction (per-source pairs folded by
//! a drawn challenge under Eq-pair publics).

use jolt_field::Ring;

use crate::{challenge, derived, opening, Expr, FactoredExpr};

/// Id supplier for the value claim-reduction shape: three upstream openings
/// folded by `gamma`, reduced to three openings at the shared reduction point,
/// weighted by the `EqSpartan` public.
pub trait ValueReductionIds {
    type OpeningId: Copy;
    type DerivedId: Copy;
    type ChallengeId: Copy;

    /// Consumed upstream openings, in `gamma` power order (γ⁰, γ¹, γ²).
    fn consumed() -> [Self::OpeningId; 3];
    /// Produced reduced openings, paired index-for-index with
    /// [`consumed`](Self::consumed).
    fn reduced() -> [Self::OpeningId; 3];

    fn gamma() -> Self::ChallengeId;
    fn eq_spartan() -> Self::DerivedId;
}

/// Per-round degree bound of the value claim-reduction relation
/// (`EqSpartan · reduced`). Rounds source: the protocol's trace dimensions
/// (`log_t()`).
pub const VALUE_REDUCTION_DEGREE: usize = 2;

/// `c₀ + γ·c₁ + γ²·c₂` over the consumed openings.
pub fn value_reduction_input<F: Ring, S: ValueReductionIds>(
) -> Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    let gamma: Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> = challenge(S::gamma());
    let [c0, c1, c2] = S::consumed();
    opening(c0) + gamma.clone() * opening(c1) + gamma.clone().pow(2) * opening(c2)
}

/// `EqSpartan · (r₀ + γ·r₁ + γ²·r₂)`, expanded.
pub fn value_reduction_output<F: Ring, S: ValueReductionIds>(
) -> Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    value_reduction_output_factored::<F, S>().expand()
}

pub(crate) fn value_reduction_output_factored<F: Ring, S: ValueReductionIds>(
) -> FactoredExpr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    let gamma: Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> = challenge(S::gamma());
    let eq_spartan = derived(S::eq_spartan());
    let [r0, r1, r2] = S::reduced();
    FactoredExpr::product(vec![
        eq_spartan,
        opening(r0) + gamma.clone() * opening(r1) + gamma.pow(2) * opening(r2),
    ])
}

/// One increment-reduction source group: two semantic openings of the same
/// committed polynomial (read/write then val flavored), the Eq publics pairing
/// this reduction's cycle with each source's cycle, and the single reduced
/// opening they fold into.
pub struct IncrementReductionGroup<O, P> {
    /// Consumed openings, in `gamma` power order within the group
    /// (read/write at γ⁰, val at γ¹, relative to the group offset).
    pub consumed: [O; 2],
    /// Eq publics paired index-for-index with [`consumed`](Self::consumed).
    pub eq_publics: [P; 2],
    pub reduced: O,
}

/// Id supplier for the increment claim-reduction shape: `groups()` source
/// groups, group `g` riding the γ^(2g) offset.
pub trait IncrementReductionIds {
    type OpeningId: Copy;
    type DerivedId: Copy;
    type ChallengeId: Copy;

    /// The source groups in `gamma` offset order.
    fn groups() -> Vec<IncrementReductionGroup<Self::OpeningId, Self::DerivedId>>;

    fn gamma() -> Self::ChallengeId;
}

/// Per-round degree bound of the increment claim-reduction relation
/// (`Eq · reduced`). Rounds source: the protocol's trace dimensions
/// (`log_t()`).
pub const INCREMENT_REDUCTION_DEGREE: usize = 2;

/// `Σ_g γ^(2g) · (consumed_rw + γ·consumed_val)` over the source groups.
pub fn increment_reduction_input<F: Ring, S: IncrementReductionIds>(
) -> Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    let gamma: Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> = challenge(S::gamma());
    let mut expr = Expr::zero();
    for (group_index, group) in S::groups().into_iter().enumerate() {
        let [read_write, val] = group.consumed;
        #[expect(
            clippy::arithmetic_side_effects,
            reason = "group counts are tiny constants (at most two per protocol family)"
        )]
        let offset = 2 * group_index;
        expr = expr
            + gamma.clone().pow(offset) * opening(read_write)
            + gamma.clone().pow(offset + 1) * opening(val);
    }
    expr
}

/// `Σ_g γ^(2g) · (Eq_rw + γ·Eq_val) · reduced_g`, expanded.
pub fn increment_reduction_output<F: Ring, S: IncrementReductionIds>(
) -> Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    increment_reduction_output_factored::<F, S>().expand()
}

pub(crate) fn increment_reduction_output_factored<F: Ring, S: IncrementReductionIds>(
) -> FactoredExpr<F, S::OpeningId, S::DerivedId, S::ChallengeId> {
    let gamma: Expr<F, S::OpeningId, S::DerivedId, S::ChallengeId> = challenge(S::gamma());
    let mut expr = FactoredExpr::zero();
    for (group_index, group) in S::groups().into_iter().enumerate() {
        let [eq_read_write, eq_val] = group.eq_publics;
        let coefficient = derived(eq_read_write) + gamma.clone() * derived(eq_val);
        #[expect(
            clippy::arithmetic_side_effects,
            reason = "group counts are tiny constants (at most two per protocol family)"
        )]
        let offset = 2 * group_index;
        expr = expr
            + FactoredExpr::product(vec![
                gamma.clone().pow(offset) * coefficient,
                opening(group.reduced),
            ]);
    }
    expr
}

/// Binds the value claim-reduction identity to one memory instance from
/// a compact id mapping table. Expands to two impls on `$relation` (which must
/// be `struct $relation { shape: $dimensions }`): the
/// [`ValueReductionIds`] supplier and
/// [`SymbolicSumcheck`](crate::SymbolicSumcheck) delegating expressions and
/// degree to this shape, with rounds = `shape.log_t()` (the shape's rounds
/// source).
macro_rules! instantiate_value_reduction {
    (
        relation = $relation:ident,
        id = $id:expr,
        ids = ($relation_id:ty, $opening_id:ty, $derived_id:ty, $challenge_id:ty),
        dimensions = $dimensions:ty,
        challenges = $challenges:ident,
        inputs = $inputs:ident,
        outputs = $outputs:ident,
        consumed = $consumed:expr,
        reduced = $reduced:expr,
        gamma = $gamma:expr,
        eq_spartan = $eq_spartan:expr,
    ) => {
        impl $crate::twist::claim_reductions::ValueReductionIds for $relation {
            type OpeningId = $opening_id;
            type DerivedId = $derived_id;
            type ChallengeId = $challenge_id;

            fn consumed() -> [$opening_id; 3] {
                $consumed
            }
            fn reduced() -> [$opening_id; 3] {
                $reduced
            }
            fn gamma() -> $challenge_id {
                $gamma.into()
            }
            fn eq_spartan() -> $derived_id {
                $eq_spartan.into()
            }
        }

        impl $crate::SymbolicSumcheck for $relation {
            type RelationId = $relation_id;
            type OpeningId = $opening_id;
            type DerivedId = $derived_id;
            type ChallengeId = $challenge_id;
            type Shape = $dimensions;
            type Challenges<F> = $challenges<F>;
            type Inputs<C> = $inputs<C>;
            type Outputs<C> = $outputs<C>;

            fn new(shape: $dimensions) -> Self {
                Self { shape }
            }
            fn id() -> $relation_id {
                $id
            }
            fn rounds(&self) -> usize {
                self.shape.log_t()
            }
            fn degree(&self) -> usize {
                $crate::twist::claim_reductions::VALUE_REDUCTION_DEGREE
            }
            fn input_expression<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::Expr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::value_reduction_input::<F, Self>()
            }
            fn output_expression<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::Expr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::value_reduction_output::<F, Self>()
            }

            fn output_factored<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::FactoredExpr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::value_reduction_output_factored::<F, Self>()
            }
        }
    };
}
pub(crate) use instantiate_value_reduction;

/// Binds the increment claim-reduction identity to one memory instance
/// from a compact source-group table. Same expansion contract as
/// [`instantiate_value_reduction`]; `groups` is the
/// [`IncrementReductionGroup`] vector in γ offset order, with rounds =
/// `shape.log_t()` (the shape's rounds source).
macro_rules! instantiate_increment_reduction {
    (
        relation = $relation:ident,
        id = $id:expr,
        ids = ($relation_id:ty, $opening_id:ty, $derived_id:ty, $challenge_id:ty),
        dimensions = $dimensions:ty,
        challenges = $challenges:ident,
        inputs = $inputs:ident,
        outputs = $outputs:ident,
        groups = $groups:expr,
        gamma = $gamma:expr,
    ) => {
        impl $crate::twist::claim_reductions::IncrementReductionIds for $relation {
            type OpeningId = $opening_id;
            type DerivedId = $derived_id;
            type ChallengeId = $challenge_id;

            fn groups() -> Vec<
                $crate::twist::claim_reductions::IncrementReductionGroup<$opening_id, $derived_id>,
            > {
                $groups
            }
            fn gamma() -> $challenge_id {
                $gamma.into()
            }
        }

        impl $crate::SymbolicSumcheck for $relation {
            type RelationId = $relation_id;
            type OpeningId = $opening_id;
            type DerivedId = $derived_id;
            type ChallengeId = $challenge_id;
            type Shape = $dimensions;
            type Challenges<F> = $challenges<F>;
            type Inputs<C> = $inputs<C>;
            type Outputs<C> = $outputs<C>;

            fn new(shape: $dimensions) -> Self {
                Self { shape }
            }
            fn id() -> $relation_id {
                $id
            }
            fn rounds(&self) -> usize {
                self.shape.log_t()
            }
            fn degree(&self) -> usize {
                $crate::twist::claim_reductions::INCREMENT_REDUCTION_DEGREE
            }
            fn input_expression<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::Expr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::increment_reduction_input::<F, Self>()
            }
            fn output_expression<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::Expr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::increment_reduction_output::<F, Self>()
            }

            fn output_factored<F: ::jolt_field::Ring>(
                &self,
            ) -> $crate::FactoredExpr<F, $opening_id, $derived_id, $challenge_id> {
                $crate::twist::claim_reductions::increment_reduction_output_factored::<F, Self>()
            }
        }
    };
}
pub(crate) use instantiate_increment_reduction;
