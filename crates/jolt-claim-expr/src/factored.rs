//! Claim formulas in factored form: `Σ_t coefficient_t · ∏_j factor_{t,j}`.
//!
//! A product of sums such as `τ · Az · Bz` can be evaluated or lowered
//! factor by factor, avoiding one monomial per pair of summands.

use std::convert::Infallible;
use std::ops::Add;

use jolt_algebra::Ring;

use crate::{Expr, Source, Term};

/// One product: `coefficient · ∏ factors`. Each factor is an [`Expr`]; the
/// masked lowering requires every factor to be affine in its openings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredTerm<F, O, P = (), C = usize> {
    pub coefficient: F,
    pub factors: Vec<Expr<F, O, P, C>>,
}

impl<F: Ring, O, P, C> FactoredTerm<F, O, P, C> {
    fn is_structurally_zero(&self) -> bool {
        self.coefficient.is_zero() || self.factors.iter().any(Expr::is_zero)
    }
}

/// A sum of [`FactoredTerm`]s.
///
/// Direct evaluation ([`Self::evaluate`] / [`Self::try_evaluate`]) matches
/// [`Self::expand`] in value and in rejecting missing sources whenever `F` is a
/// commutative ring (such as Jolt's scalar fields) and each resolver maps every
/// source id consistently to the same value or failure across repeated lookups.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredExpr<F, O, P = (), C = usize> {
    pub terms: Vec<FactoredTerm<F, O, P, C>>,
}

impl<F, O, P, C> FactoredExpr<F, O, P, C> {
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }
}

impl<F: Ring, O, P, C> FactoredExpr<F, O, P, C> {
    /// The single term `∏ factors`.
    pub fn product(factors: Vec<Expr<F, O, P, C>>) -> Self {
        Self {
            terms: vec![FactoredTerm {
                coefficient: F::one(),
                factors,
            }],
        }
    }

    /// Multiplies every term's coefficient by `scale`.
    pub fn scale(mut self, scale: F) -> Self {
        for term in &mut self.terms {
            term.coefficient *= scale;
        }
        self
    }

    /// Visits the sources of every product that contributes terms to [`Self::expand`].
    pub fn sources(&self) -> impl Iterator<Item = &Source<O, P, C>> {
        self.terms
            .iter()
            .filter(|term| !term.is_structurally_zero())
            .flat_map(|term| &term.factors)
            .flat_map(|factor| &factor.terms)
            .flat_map(|term| &term.factors)
    }

    pub(crate) fn into_factors(self) -> impl Iterator<Item = Expr<F, O, P, C>> {
        self.terms
            .into_iter()
            .filter(|term| !term.is_structurally_zero())
            .flat_map(|term| term.factors)
    }

    /// Evaluates each surviving term and factor directly. See [`FactoredExpr`]
    /// for the equivalence contract with [`Self::expand`].
    pub fn evaluate<OpeningValue, ChallengeValue, DerivedValue>(
        &self,
        mut resolve_opening: OpeningValue,
        mut resolve_challenge: ChallengeValue,
        mut resolve_derived: DerivedValue,
    ) -> F
    where
        OpeningValue: FnMut(&O) -> F,
        ChallengeValue: FnMut(&C) -> F,
        DerivedValue: FnMut(&P) -> F,
    {
        let result: Result<F, Infallible> = self.try_evaluate(
            |id| Ok(resolve_opening(id)),
            |id| Ok(resolve_challenge(id)),
            |id| Ok(resolve_derived(id)),
        );
        match result {
            Ok(value) => value,
            Err(never) => match never {},
        }
    }

    /// Resolves each factor directly, without repeating calls for each monomial
    /// that [`Self::expand`] would produce. A zero coefficient or an empty
    /// factor eliminates the whole product, as in [`Self::expand`].
    ///
    /// Terms and their factors are evaluated in declaration order, returning the
    /// first resolver error encountered in that order. When multiple sources
    /// fail across different factors, the reported error can differ from
    /// expanded monomial order, though the required source set and rejection of
    /// incomplete assignments match under the [`FactoredExpr`] equivalence
    /// contract.
    pub fn try_evaluate<OpeningValue, ChallengeValue, DerivedValue, Error>(
        &self,
        mut resolve_opening: OpeningValue,
        mut resolve_challenge: ChallengeValue,
        mut resolve_derived: DerivedValue,
    ) -> Result<F, Error>
    where
        OpeningValue: FnMut(&O) -> Result<F, Error>,
        ChallengeValue: FnMut(&C) -> Result<F, Error>,
        DerivedValue: FnMut(&P) -> Result<F, Error>,
    {
        let mut result: Option<F> = None;
        let eval_factor = |factor: &Expr<F, O, P, C>,
                           resolve_opening: &mut OpeningValue,
                           resolve_challenge: &mut ChallengeValue,
                           resolve_derived: &mut DerivedValue|
         -> Result<F, Error> {
            // Fast path unit-coefficient single-source factors (such as
            // those produced by `From<Expr>`) to avoid multiplying by 1
            // and adding to 0 in hot prover kernels.
            if let [inner] = factor.terms.as_slice() {
                if inner.coefficient.is_one() {
                    match inner.factors.as_slice() {
                        [Source::Opening(id)] => return resolve_opening(id),
                        [Source::Challenge(id)] => return resolve_challenge(id),
                        [Source::Derived(id)] => return resolve_derived(id),
                        _ => {}
                    }
                }
            }
            factor.try_evaluate(resolve_opening, resolve_challenge, resolve_derived)
        };
        for term in &self.terms {
            if term.is_structurally_zero() {
                continue;
            }
            let mut factors = term.factors.iter();
            let mut value = if term.coefficient.is_one() {
                match factors.next() {
                    Some(first) => eval_factor(
                        first,
                        &mut resolve_opening,
                        &mut resolve_challenge,
                        &mut resolve_derived,
                    )?,
                    None => term.coefficient,
                }
            } else {
                term.coefficient
            };
            for factor in factors {
                value *= eval_factor(
                    factor,
                    &mut resolve_opening,
                    &mut resolve_challenge,
                    &mut resolve_derived,
                )?;
            }
            match &mut result {
                Some(acc) => *acc += value,
                None => result = Some(value),
            }
        }
        Ok(result.unwrap_or_else(F::zero))
    }

    /// Rewrites every id, factor by factor.
    pub fn map_sources<O2, P2, C2>(
        self,
        mut map: impl FnMut(Source<O, P, C>) -> Source<O2, P2, C2>,
    ) -> FactoredExpr<F, O2, P2, C2> {
        FactoredExpr {
            terms: self
                .terms
                .into_iter()
                .map(|term| FactoredTerm {
                    coefficient: term.coefficient,
                    factors: term
                        .factors
                        .into_iter()
                        .map(|factor| Expr {
                            terms: factor
                                .terms
                                .into_iter()
                                .map(|inner| Term {
                                    coefficient: inner.coefficient,
                                    factors: inner.factors.into_iter().map(&mut map).collect(),
                                })
                                .collect(),
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl<F: Ring, O: Copy, P: Copy, C: Copy> FactoredExpr<F, O, P, C> {
    /// The flat monomial form: each term multiplied out.
    ///
    /// See [`FactoredExpr`] for the equivalence contract with direct evaluation
    /// ([`Self::evaluate`] / [`Self::try_evaluate`]).
    pub fn expand(self) -> Expr<F, O, P, C> {
        self.terms.into_iter().fold(Expr::zero(), |sum, term| {
            sum + term
                .factors
                .into_iter()
                .fold(Expr::constant(term.coefficient), |product, factor| {
                    product * factor
                })
        })
    }
}

/// Every monomial as a term whose factors are its single sources.
///
/// Conversion stores each monomial's coefficient on the outer [`FactoredTerm`].
/// [`FactoredExpr::sources`], [`FactoredExpr::try_evaluate`], and
/// [`FactoredExpr::expand`] treat zero-coefficient outer terms as structurally
/// dead and skip them. Consequently, scanning or evaluating either the
/// converted `FactoredExpr` or its [`expand`](FactoredExpr::expand)ed form
/// omits sources that appeared only in a manually constructed zero-coefficient
/// [`Term`], whereas calling flat [`Expr::try_evaluate`] or
/// `referenced_openings` on the original `Expr` still requires those sources.
impl<F: Ring, O, P, C> From<Expr<F, O, P, C>> for FactoredExpr<F, O, P, C> {
    fn from(expr: Expr<F, O, P, C>) -> Self {
        Self {
            terms: expr
                .terms
                .into_iter()
                .map(|term| FactoredTerm {
                    coefficient: term.coefficient,
                    factors: term
                        .factors
                        .into_iter()
                        .map(|source| Expr {
                            terms: vec![Term::source(source)],
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

impl<F, O, P, C> Add for FactoredExpr<F, O, P, C> {
    type Output = Self;

    fn add(mut self, mut rhs: Self) -> Self::Output {
        self.terms.append(&mut rhs.terms);
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{challenge, derived, opening};
    use jolt_algebra::{Fr, One, Zero};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Opening {
        A,
        B,
        C,
    }

    type E = Expr<Fr, Opening, u8, u8>;

    fn opening_value(id: &Opening) -> Fr {
        Fr::from_u64(match id {
            Opening::A => 3,
            Opening::B => 5,
            Opening::C => 7,
        })
    }

    #[test]
    fn evaluates_multi_term_products_of_sums() {
        let left: E = opening(Opening::A) + challenge(0u8) * opening(Opening::B);
        let right: E = opening(Opening::C) + derived(1u8);
        let factored = FactoredExpr::product(vec![derived(2u8), left, right])
            .scale(Fr::from_u64(2))
            + FactoredExpr::from(opening(Opening::B) * opening(Opening::C));
        let opening = |id: &Opening| Ok::<_, Opening>(opening_value(id));
        let challenge = |_: &u8| Ok(Fr::from_u64(11));
        let derived = |_: &u8| Ok(Fr::from_u64(13));
        let expanded = factored.clone().expand();
        let expected = Fr::from_u64(2 * 13 * (3 + 11 * 5) * (7 + 13) + 5 * 7);
        assert_eq!(
            factored.try_evaluate(opening, challenge, derived),
            Ok(expected)
        );
        assert_eq!(
            expanded.try_evaluate(opening, challenge, derived),
            Ok(expected)
        );
        assert_eq!(
            factored.evaluate(opening_value, |_| Fr::from_u64(11), |_| Fr::from_u64(13)),
            expected
        );
    }

    #[test]
    fn evaluates_empty_products_and_structural_zeros() {
        let constant = Fr::from_u64(2);
        let zero = FactoredExpr::<Fr, Opening, u8, u8>::zero();
        let zero_coefficient = FactoredExpr::product(vec![opening(Opening::A)]).scale(Fr::zero());
        let empty_factor = FactoredExpr::product(vec![opening(Opening::B), Expr::zero()]);
        let empty_product = FactoredExpr::product(Vec::new()).scale(constant);
        let factored = zero.clone() + zero_coefficient + empty_factor + empty_product;
        let opening = |id: &Opening| Err(*id);
        let public = |_: &u8| Ok(Fr::one());
        assert_eq!(zero.try_evaluate(opening, public, public), Ok(Fr::zero()));
        assert_eq!(factored.try_evaluate(opening, public, public), Ok(constant));
        assert_eq!(factored.sources().count(), 0);
        assert_eq!(
            factored.expand().try_evaluate(opening, public, public),
            Ok(constant)
        );
    }

    #[test]
    fn propagates_missing_openings_even_after_a_factor_evaluates_to_zero() {
        let factored = FactoredExpr::<Fr, Opening, u8, u8>::product(vec![
            opening(Opening::A),
            opening(Opening::B) + opening(Opening::C),
        ]);
        let opening = |id: &Opening| match id {
            Opening::A => Ok(Fr::zero()),
            Opening::B => Err(Opening::B),
            Opening::C => Ok(Fr::one()),
        };
        let public = |_: &u8| Ok(Fr::one());
        assert_eq!(
            factored.try_evaluate(opening, public, public),
            Err(Opening::B)
        );
        assert_eq!(
            factored.expand().try_evaluate(opening, public, public),
            Err(Opening::B)
        );
    }

    #[test]
    fn reports_first_missing_source_in_factor_order() {
        let factored = FactoredExpr::<Fr, Opening, u8, u8>::product(vec![
            opening(Opening::A) + opening(Opening::B),
            opening(Opening::C),
        ]);
        let opening = |id: &Opening| match id {
            Opening::A => Ok(Fr::one()),
            Opening::B => Err(Opening::B),
            Opening::C => Err(Opening::C),
        };
        let public = |_: &u8| Ok(Fr::one());
        assert_eq!(
            factored.try_evaluate(opening, public, public),
            Err(Opening::B)
        );
        assert!(factored
            .expand()
            .try_evaluate(opening, public, public)
            .is_err());
    }

    #[test]
    fn monomial_conversion_keeps_one_source_per_factor() {
        let expr: E = opening(Opening::A) * opening(Opening::B) * challenge(0u8) + derived(1u8);
        let factored = FactoredExpr::from(expr.clone());
        assert_eq!(factored.terms.len(), 2);
        assert!(factored
            .terms
            .iter()
            .flat_map(|term| &term.factors)
            .all(|factor| factor.terms.len() == 1 && factor.terms[0].factors.len() == 1));
        assert_eq!(factored.expand(), expr);

        let zero_monomial: E = Expr {
            terms: vec![Term {
                coefficient: Fr::zero(),
                factors: vec![Source::Opening(Opening::A)],
            }],
        };
        let converted = FactoredExpr::from(zero_monomial.clone());
        let missing_a = |id: &Opening| Err(*id);
        let public = |_: &u8| Ok(Fr::one());
        assert_eq!(
            zero_monomial.try_evaluate(missing_a, public, public),
            Err(Opening::A)
        );
        assert_eq!(
            converted.try_evaluate(missing_a, public, public),
            Ok(Fr::zero())
        );
        assert_eq!(converted.sources().count(), 0);
        assert_eq!(
            converted.expand().try_evaluate(missing_a, public, public),
            Ok(Fr::zero())
        );
    }

    #[test]
    fn evaluates_unit_singleton_and_constant_fast_paths_identically_to_expand() {
        let cases: Vec<FactoredExpr<Fr, Opening, u8, u8>> = vec![
            FactoredExpr::product(vec![]),
            FactoredExpr::product(vec![]).scale(Fr::from_u64(5)),
            FactoredExpr::from(derived(1u8) * opening(Opening::A)),
            FactoredExpr::from(challenge(2u8) * opening(Opening::B) * derived(3u8)),
            FactoredExpr::product(vec![
                Expr::constant(Fr::from_u64(4)) * opening(Opening::A),
                opening(Opening::B) * opening(Opening::C),
            ])
            .scale(Fr::from_u64(7)),
            FactoredExpr::from(opening(Opening::A))
                + FactoredExpr::product(vec![])
                + FactoredExpr::from(opening(Opening::B) * challenge(2u8)),
        ];
        for expr in cases {
            let direct = expr.evaluate(
                opening_value,
                |c| Fr::from_u64(*c as u64 + 11),
                |d| Fr::from_u64(*d as u64 + 17),
            );
            let expanded = expr.expand().evaluate(
                opening_value,
                |c| Fr::from_u64(*c as u64 + 11),
                |d| Fr::from_u64(*d as u64 + 17),
            );
            assert_eq!(direct, expanded);
        }
    }
}
