use crate::{MultilinearEvaluation, PolyField};
use jolt_field::Field;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

pub mod alloc;
mod build;
mod cached;
mod scalar;
pub use scalar::{
    boolean_bits_msb, boolean_index_msb, boolean_point_msb, eq_index, eq_index_msb, try_eq_mle,
};

/// Equality polynomial $\widetilde{eq}(x, r) = \prod_{i=1}^{n}(r_i x_i + (1-r_i)(1-x_i))$.
///
/// Given a fixed point $r \in \mathbb{F}^n$, the equality polynomial evaluates to 1
/// when $x = r$ on the Boolean hypercube and 0 at all other Boolean points. Its
/// multilinear extension interpolates these values over all of $\mathbb{F}^n$.
///
/// This polynomial is fundamental to sumcheck-based protocols where it selects
/// a single evaluation from a multilinear polynomial:
/// $$f(r) = \sum_{x \in \{0,1\}^n} f(x) \cdot \widetilde{eq}(x, r)$$
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: DeserializeOwned"))]
pub struct EqPolynomial<F: Field> {
    point: Vec<F>,
}

impl<F: Field> EqPolynomial<F> {
    pub fn new(point: Vec<F>) -> Self {
        Self { point }
    }

    pub fn num_vars(&self) -> usize {
        self.point.len()
    }

    /// Materializes all $2^n$ Boolean evaluations in index order, with the
    /// first coordinate as the most significant bit, in $O(2^n)$ time and space.
    #[tracing::instrument(skip_all, name = "EqPolynomial::evaluations")]
    pub fn evaluations(&self) -> Vec<F> {
        Self::evals(&self.point, None)
    }

    /// Evaluates $\widetilde{eq}(p, r)$ at a single point without materializing the full table.
    ///
    /// Computes the product $\prod_{i} (r_i \cdot p_i + (1 - r_i)(1 - p_i))$ directly.
    ///
    /// Time: $O(n)$. Space: $O(1)$.
    #[inline]
    pub fn evaluate(&self, point: &[F]) -> F {
        assert_eq!(
            self.point.len(),
            point.len(),
            "eq polynomial dimension mismatch"
        );
        self.point
            .iter()
            .zip(point.iter())
            .fold(F::one(), |acc, (&r_i, &p_i)| {
                acc * (r_i * p_i + (F::one() - r_i) * (F::one() - p_i))
            })
    }
}

impl<F: PolyField> MultilinearEvaluation<F> for EqPolynomial<F> {
    fn num_vars(&self) -> usize {
        self.point.len()
    }

    fn len(&self) -> usize {
        1 << self.point.len()
    }

    fn evaluate(&self, point: &[F]) -> F {
        EqPolynomial::evaluate(self, point)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Prime128Offset6A23801F as Fp128;
    use jolt_field::{Field, Ring};
    use num_traits::{One, Zero};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    #[test]
    fn suffix_sums_match_dense_boolean_tables() {
        let mut rng = ChaCha20Rng::seed_from_u64(849);
        for bits in 0..9 {
            for kind in 0..3 {
                let point: Vec<Fp128> = (0..bits)
                    .map(|_| match kind {
                        0 => Fp128::zero(),
                        1 => Fp128::one(),
                        _ => Fp128::random(&mut rng),
                    })
                    .collect();
                let table: Vec<Fp128> = EqPolynomial::evals(&point, None);
                for index in 0..table.len() {
                    assert_eq!(
                        EqPolynomial::suffix_sum(&point, index),
                        table[index..].iter().copied().sum::<Fp128>()
                    );
                }
                assert_eq!(EqPolynomial::suffix_sum(&point, table.len()), Fp128::zero());
            }
        }
    }

    fn index_to_bits(idx: usize, n: usize) -> Vec<Fp128> {
        (0..n)
            .map(|i| {
                if (idx >> (n - 1 - i)) & 1 == 1 {
                    Fp128::one()
                } else {
                    Fp128::zero()
                }
            })
            .collect()
    }

    #[test]
    fn sum_over_hypercube_is_one() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let n = 4;
        let point: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let eq = EqPolynomial::new(point);
        let table = eq.evaluations();
        let sum: Fp128 = table.iter().copied().sum();
        assert_eq!(sum, Fp128::one());
    }

    #[test]
    fn evaluations_matches_evaluate_pointwise() {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        let n = 5;
        let point: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let eq = EqPolynomial::new(point);
        let table = eq.evaluations();

        for (idx, &entry) in table.iter().enumerate() {
            let bits = index_to_bits(idx, n);
            assert_eq!(entry, eq.evaluate(&bits));
        }
    }

    #[test]
    fn evaluate_cross_verification_random_point() {
        let mut rng = ChaCha20Rng::seed_from_u64(302);
        let n = 6;
        let r: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let eq = EqPolynomial::new(r);
        let table = eq.evaluations();

        let p: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let direct = eq.evaluate(&p);

        let eq_p = EqPolynomial::new(p);
        let table_p = eq_p.evaluations();
        let via_tables: Fp128 = table.iter().zip(table_p.iter()).map(|(&a, &b)| a * b).sum();
        assert_eq!(direct, via_tables);
    }

    #[test]
    fn eq_at_boolean_point_is_one() {
        for n in 1..=5 {
            for idx in 0..(1 << n) {
                let bits = index_to_bits(idx, n);
                let eq = EqPolynomial::new(bits.clone());
                assert_eq!(
                    eq.evaluate(&bits),
                    Fp128::one(),
                    "eq(b, b) != 1 for n={n}, idx={idx}"
                );
            }
        }
    }

    #[test]
    fn eq_at_distinct_boolean_points_is_zero() {
        let n = 3;
        for i in 0..(1 << n) {
            for j in 0..(1 << n) {
                if i == j {
                    continue;
                }
                let bi = index_to_bits(i, n);
                let bj = index_to_bits(j, n);
                let eq = EqPolynomial::new(bi);
                assert!(
                    eq.evaluate(&bj).is_zero(),
                    "eq(b_i, b_j) != 0 for i={i}, j={j}"
                );
            }
        }
    }

    #[test]
    fn evals_parallel_matches_serial() {
        let mut rng = ChaCha20Rng::seed_from_u64(401);
        for n in [5, 10, 12] {
            let r: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
            let serial = EqPolynomial::<Fp128>::evals_serial(&r, None);
            let parallel = EqPolynomial::<Fp128>::evals_parallel(&r, None);
            assert_eq!(serial, parallel, "serial vs parallel mismatch for n={n}");
        }
    }

    #[test]
    fn evals_cached_msb_prefix_consistency() {
        let mut rng = ChaCha20Rng::seed_from_u64(402);
        for n in 2..=10 {
            let r: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
            let cached = EqPolynomial::<Fp128>::evals_cached_msb(&r, None);
            assert_eq!(cached.len(), n + 1);
            assert_eq!(cached[0], vec![Fp128::one()]);
            for i in 0..=n {
                assert_eq!(cached[i].len(), 1 << i);
                let direct = EqPolynomial::<Fp128>::evals_serial(&r[..i], None);
                assert_eq!(cached[i], direct, "cached[{i}] mismatch for n={n}");
            }
        }
    }

    #[test]
    fn mle_static_matches_instance_evaluate() {
        let mut rng = ChaCha20Rng::seed_from_u64(404);
        let n = 5;
        let x: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let y: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();

        let via_instance = EqPolynomial::new(x.clone()).evaluate(&y);
        let via_static = EqPolynomial::<Fp128>::mle(&x, &y);
        assert_eq!(via_instance, via_static);
    }

    #[test]
    fn large_evaluations_match_boolean_indices() {
        let mut rng = ChaCha20Rng::seed_from_u64(500);
        let n = 17;
        let point: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let table = EqPolynomial::new(point.clone()).evaluations();
        assert_eq!(table.len(), 1 << n);
        assert_eq!(table.iter().copied().sum::<Fp128>(), Fp128::one());

        for (idx, &entry) in table.iter().enumerate() {
            assert_eq!(
                entry,
                eq_index(&point, idx as u128),
                "mismatch at index {idx}"
            );
        }
    }

    #[test]
    fn evals_with_scaling() {
        let mut rng = ChaCha20Rng::seed_from_u64(406);
        let n = 4;
        let r: Vec<Fp128> = (0..n).map(|_| Fp128::random(&mut rng)).collect();
        let scale = Fp128::from_u64(7);

        let unscaled = EqPolynomial::<Fp128>::evals_serial(&r, None);
        let scaled = EqPolynomial::<Fp128>::evals_serial(&r, Some(scale));

        for (u, s) in unscaled.iter().zip(scaled.iter()) {
            assert_eq!(*u * scale, *s);
        }
    }
}

#[cfg(test)]
mod endianness_tests;

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "tests assert valid nonzero tags and allocations"
)]
mod allocation_tests;

#[cfg(test)]
mod failure_policy;
#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "policy contract tests assert errors and successful allocations"
)]
mod policy_tests;
