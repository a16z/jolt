use jolt_algebra::Ring;
use serde::{Deserialize, Serialize};

/// An atomic value used inside a symbolic claim expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Source<O, P = (), C = usize> {
    /// Polynomial opening supplied by the prover and checked by the verifier.
    Opening(O),
    /// Transcript-derived scalar, including verifier-computed Eq/Lt values over
    /// Fiat-Shamir challenge points that are consumed as stage challenges.
    Challenge(C),
    /// Deterministic verifier-computed scalar: public IO, preprocessing, boundary
    /// data, or fixed coefficients computed from already-known points.
    Derived(P),
}

/// One product term: `coefficient * product(factors)`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Term<F, O, P = (), C = usize> {
    pub coefficient: F,
    pub factors: Vec<Source<O, P, C>>,
}

impl<F, O, P, C> Term<F, O, P, C> {
    pub fn constant(coefficient: F) -> Self {
        Self {
            coefficient,
            factors: Vec::new(),
        }
    }
}

impl<F: Ring, O, P, C> Term<F, O, P, C> {
    pub fn source(source: Source<O, P, C>) -> Self {
        Self {
            coefficient: F::one(),
            factors: vec![source],
        }
    }
}

/// A symbolic sum-of-products expression.
/// Products and powers require `Copy` identifiers so factor lists can copy
/// complete values without cloning individual enum variants.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expr<F, O, P = (), C = usize> {
    pub terms: Vec<Term<F, O, P, C>>,
}

impl<F, O, P, C> Expr<F, O, P, C> {
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    /// Visit referenced opening ids in term and factor order, including repeats.
    /// This lets callers inspect the openings without rebuilding the expression.
    pub fn openings(&self) -> impl Iterator<Item = &O> {
        self.terms
            .iter()
            .flat_map(|term| &term.factors)
            .filter_map(|factor| match factor {
                Source::Opening(id) => Some(id),
                Source::Challenge(_) | Source::Derived(_) => None,
            })
    }
}

impl<F: Ring, O, P, C> Expr<F, O, P, C> {
    pub fn one() -> Self {
        Self {
            terms: vec![Term::constant(F::one())],
        }
    }

    pub fn constant(value: F) -> Self {
        if value.is_zero() {
            Self::zero()
        } else {
            Self {
                terms: vec![Term::constant(value)],
            }
        }
    }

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
        let mut result = F::zero();
        for term in &self.terms {
            let mut value = term.coefficient;
            for factor in &term.factors {
                value *= match factor {
                    Source::Opening(id) => resolve_opening(id),
                    Source::Challenge(id) => resolve_challenge(id),
                    Source::Derived(id) => resolve_derived(id),
                };
            }
            result += value;
        }
        result
    }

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
        let mut result = F::zero();
        for term in &self.terms {
            let mut value = term.coefficient;
            for factor in &term.factors {
                value *= match factor {
                    Source::Opening(id) => resolve_opening(id)?,
                    Source::Challenge(id) => resolve_challenge(id)?,
                    Source::Derived(id) => resolve_derived(id)?,
                };
            }
            result += value;
        }
        Ok(result)
    }
}

impl<F: Ring, O: Copy, P: Copy, C: Copy> Expr<F, O, P, C> {
    pub fn pow(self, mut exponent: usize) -> Self {
        // A single source (a challenge, typically) raised to a power is one
        // term with the factor repeated: build it directly instead of
        // squaring symbolic products, which copies O(n log n) factors.
        if let [term] = self.terms.as_slice() {
            if let [source] = term.factors.as_slice() {
                if exponent == 0 {
                    return Self::one();
                }
                let mut coefficient = F::one();
                for _ in 0..exponent {
                    coefficient *= term.coefficient;
                }
                return Self {
                    terms: vec![Term {
                        coefficient,
                        factors: vec![*source; exponent],
                    }],
                };
            }
        }
        let mut result = Self::one();
        let mut base = self;

        while exponent > 0 {
            if exponent % 2 == 1 {
                result = result * base.clone();
            }
            exponent /= 2;
            if exponent > 0 {
                base = base.clone() * base;
            }
        }

        result
    }
}

/// Refer to a polynomial opening by id when building a claim expression.
pub fn opening<F: Ring, O, P, C>(id: impl Into<O>) -> Expr<F, O, P, C> {
    Expr {
        terms: vec![Term::source(Source::Opening(id.into()))],
    }
}

/// Refer to a transcript challenge by id when building a claim expression.
pub fn challenge<F: Ring, O, P, C>(id: impl Into<C>) -> Expr<F, O, P, C> {
    Expr {
        terms: vec![Term::source(Source::Challenge(id.into()))],
    }
}

/// Refer to a deterministic scalar by id when building a claim expression.
pub fn derived<F: Ring, O, P, C>(id: impl Into<P>) -> Expr<F, O, P, C> {
    Expr {
        terms: vec![Term::source(Source::Derived(id.into()))],
    }
}

pub fn constant<F: Ring, O, P, C>(value: F) -> Expr<F, O, P, C> {
    Expr::constant(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_algebra::{Fr, Ring};

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Opening {
        A,
        B,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Derived {
        Offset,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    enum Challenge {
        Alpha,
    }

    #[test]
    fn expression_evaluates_with_resolvers() {
        let expr: Expr<Fr, Opening> =
            constant(Fr::from_u64(2)) * opening(Opening::A) * opening(Opening::B)
                + challenge(1usize) * opening(Opening::A)
                - constant(Fr::from_u64(5));

        let value = expr.evaluate(
            |opening| match opening {
                Opening::A => Fr::from_u64(3),
                Opening::B => Fr::from_u64(7),
            },
            |index| match *index {
                1 => Fr::from_u64(11),
                _ => Fr::from_u64(0),
            },
            |()| Fr::from_u64(0),
        );

        assert_eq!(value, Fr::from_u64(70));
    }

    #[test]
    fn expression_evaluates_derived_sources() {
        let expr: Expr<Fr, Opening, Derived> =
            opening(Opening::A) * derived(Derived::Offset) + constant(Fr::from_u64(4));

        let value = expr.evaluate(
            |opening| match opening {
                Opening::A => Fr::from_u64(3),
                Opening::B => Fr::from_u64(0),
            },
            |_| Fr::from_u64(0),
            |derived| match derived {
                Derived::Offset => Fr::from_u64(9),
            },
        );

        assert_eq!(value, Fr::from_u64(31));
    }

    #[test]
    fn expression_powers_are_structural_products() {
        let gamma: Expr<Fr, Opening, Derived, Challenge> = challenge(Challenge::Alpha);
        let expr = gamma.pow(3) * opening(Opening::A);

        assert_eq!(
            expr.evaluate(
                |_| Fr::from_u64(5),
                |_| Fr::from_u64(7),
                |_| Fr::from_u64(0)
            ),
            Fr::from_u64(1715)
        );
    }

    #[test]
    fn products_list_left_factors_before_right() {
        let lhs: Expr<Fr, Opening, Derived, Challenge> =
            derived(Derived::Offset) + constant(Fr::from_u64(2)) * opening(Opening::A);
        let rhs = opening(Opening::B) * challenge(Challenge::Alpha) + opening(Opening::A);
        let expr = lhs * rhs;

        let term = |coefficient: u64, factors: Vec<Source<Opening, Derived, Challenge>>| Term {
            coefficient: Fr::from_u64(coefficient),
            factors,
        };
        let (a, b) = (Source::Opening(Opening::A), Source::Opening(Opening::B));
        let (offset, alpha) = (
            Source::Derived(Derived::Offset),
            Source::Challenge(Challenge::Alpha),
        );
        assert_eq!(
            expr.terms,
            vec![
                term(1, vec![offset, b, alpha]),
                term(1, vec![offset, a]),
                term(2, vec![a, b, alpha]),
                term(2, vec![a, a]),
            ]
        );
    }

    #[test]
    fn openings_preserve_order_and_repeats() {
        let expr: Expr<Fr, Opening, Derived, Challenge> =
            opening(Opening::B) * challenge(Challenge::Alpha) * opening(Opening::A)
                + derived(Derived::Offset) * opening(Opening::B);

        assert!(expr
            .openings()
            .copied()
            .eq([Opening::B, Opening::A, Opening::B]));
    }

    #[test]
    fn expression_zero_power_is_one() {
        let expr: Expr<Fr, Opening, Derived, Challenge> = Expr::zero().pow(0);

        assert_eq!(
            expr.evaluate(
                |_| Fr::from_u64(0),
                |_| Fr::from_u64(0),
                |_| Fr::from_u64(0)
            ),
            Fr::from_u64(1)
        );
    }
}
