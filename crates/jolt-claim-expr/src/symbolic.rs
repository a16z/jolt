use std::collections::BTreeSet;

use jolt_algebra::Ring;

use crate::{Expr, FactoredExpr, Source, SumcheckDomain};

/// Pure symbolic description of one sumcheck relation: its id, sumcheck spec, and
/// input/output algebra over the relation's id types. The expression methods are
/// generic over the field `F`, so the implementing object is field-independent (it
/// holds only its [`Shape`](Self::Shape)) and emits expressions for any field on
/// demand. See `specs/symbolic-sumcheck.md`.
pub trait SymbolicSumcheck {
    type RelationId;
    type OpeningId;
    type DerivedId;
    type ChallengeId;

    /// The construction input that fully determines this relation's structure (its
    /// expressions and sumcheck spec). Field-independent for every relation.
    type Shape;

    /// The relation's drawn Fiat-Shamir challenges, parameterized by the field
    /// (challenges carry no opening point). A relation with no challenges uses
    /// `jolt_claims::NoChallenges`.
    type Challenges<F>;

    /// The relation's consumed-claim struct, generic over the opening *cell*,
    /// instantiated at `F` (the serialized wire value) or `Vec<F>` (the derived
    /// opening point). A symbolic-only relation uses `jolt_claims::NoInputs`.
    type Inputs<C>;
    /// The relation's produced-claim struct, generic over the opening *cell*
    /// (`F` value | `Vec<F>` point). A symbolic-only relation uses
    /// `jolt_claims::NoOutputs`.
    type Outputs<C>;

    fn new(shape: Self::Shape) -> Self;

    /// The relation this sumcheck belongs to. A type-level constant; NOT a unique
    /// key — several sumchecks can share one relation id (address/cycle-phase
    /// splits, the full/committed bytecode modes, the Spartan uni-skip/remainder
    /// pairs).
    fn id() -> Self::RelationId;

    /// The domain this sumcheck runs over. Defaults to the Boolean hypercube;
    /// only the univariate-skip relations override it (centered-integer domain).
    /// A fixed constant per relation, independent of the [`Shape`](Self::Shape);
    /// it takes `&self` only so it reads like its `rounds`/`degree` siblings at
    /// the (instance) call sites.
    fn domain(&self) -> SumcheckDomain {
        SumcheckDomain::BooleanHypercube
    }

    /// The sumcheck round count, derived from [`Shape`](Self::Shape).
    fn rounds(&self) -> usize;

    /// The largest round degree bound, derived from [`Shape`](Self::Shape).
    fn degree(&self) -> usize;

    /// The degree bound for this relation's own round `round` in `0..rounds()`.
    /// Derive the bound from verifier-approved statement data. It must be at
    /// most [`degree`](Self::degree) and cover the honest round polynomial
    /// for every assignment of the earlier challenges. A concrete batch
    /// member must opt in to these bounds through its `round_degrees` method.
    fn round_degree(&self, _round: usize) -> usize {
        self.degree()
    }

    fn input_expression<F: Ring>(
        &self,
    ) -> Expr<F, Self::OpeningId, Self::DerivedId, Self::ChallengeId>;
    fn output_expression<F: Ring>(
        &self,
    ) -> Expr<F, Self::OpeningId, Self::DerivedId, Self::ChallengeId>;

    /// The output polynomial in factored form for lowering.
    fn factored_output_expression<F: Ring>(
        &self,
    ) -> FactoredExpr<F, Self::OpeningId, Self::DerivedId, Self::ChallengeId> {
        self.output_expression().into()
    }

    /// Evaluate the declared output expression, resolving every source in flat terms.
    fn try_evaluate_output<F: Ring, E>(
        &self,
        opening: impl FnMut(&Self::OpeningId) -> Result<F, E>,
        challenge: impl FnMut(&Self::ChallengeId) -> Result<F, E>,
        derived: impl FnMut(&Self::DerivedId) -> Result<F, E>,
    ) -> Result<F, E> {
        self.output_expression()
            .try_evaluate(opening, challenge, derived)
    }

    /// The opening ids referenced by the output polynomial. Concrete
    /// relations adjust this set for staged and aliased wire openings.
    fn expected_output_openings<F: Ring>(&self) -> BTreeSet<Self::OpeningId>
    where
        Self::OpeningId: Ord,
    {
        referenced_openings([self.output_expression::<F>()])
    }
}

/// The distinct opening ids referenced by `expressions`.
pub fn referenced_openings<F, O: Ord, D, C>(
    expressions: impl IntoIterator<Item = Expr<F, O, D, C>>,
) -> BTreeSet<O> {
    let mut openings = BTreeSet::new();
    for expression in expressions {
        for term in expression.terms {
            for factor in term.factors {
                if let Source::Opening(id) = factor {
                    let _ = openings.insert(id);
                }
            }
        }
    }
    openings
}

/// Supplies the flat output interface for a relation defined in factored form.
#[macro_export]
macro_rules! impl_flat_output_expression {
    (flat_only) => {
        fn output_expression<F: $crate::__Ring>(
            &self,
        ) -> $crate::Expr<F, Self::OpeningId, Self::DerivedId, Self::ChallengeId> {
            self.factored_output_expression().expand()
        }

        fn try_evaluate_output<F: $crate::__Ring, E>(
            &self,
            opening: impl FnMut(&Self::OpeningId) -> Result<F, E>,
            challenge: impl FnMut(&Self::ChallengeId) -> Result<F, E>,
            derived: impl FnMut(&Self::DerivedId) -> Result<F, E>,
        ) -> Result<F, E> {
            self.factored_output_expression()
                .try_evaluate(opening, challenge, derived)
        }
    };

    () => {
        $crate::impl_flat_output_expression!(flat_only);

        fn expected_output_openings<F: $crate::__Ring>(
            &self,
        ) -> ::std::collections::BTreeSet<Self::OpeningId>
        where
            Self::OpeningId: Ord,
        {
            self.factored_output_expression::<F>()
                .sources()
                .filter_map(|source| match source {
                    $crate::Source::Opening(id) => Some(*id),
                    _ => None,
                })
                .collect()
        }
    };
}
