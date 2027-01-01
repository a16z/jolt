//! Equality-plus-one polynomial for shift sumcheck.
//!
//! The MLE `eq+1(x, y)` evaluates to 1 when `y = x + 1` (as integers in
//! `[0, 2^l − 2]`) and 0 otherwise. There is no wrap-around: when `x` is all
//! ones (the maximum), the polynomial outputs 0 for every `y`.
//!
//! This is used in the Spartan shift sumcheck to relate polynomial evaluations
//! at consecutive cycles.
//!
//! Both `x` and `y` are in **big-endian** bit ordering (`point[0]` = MSB).

use crate::{EqPolynomial, PolyField};

/// MLE evaluating to 1 iff `y = x + 1` (no wrap at `2^l − 1`).
///
/// Stores a fixed point `x` in big-endian order. Call [`evaluate`](Self::evaluate)
/// to compute `eq+1(x, y)` at any `y`.
pub struct EqPlusOnePolynomial<F: PolyField> {
    point: Vec<F>,
}

impl<F: PolyField> EqPlusOnePolynomial<F> {
    pub fn new(point: Vec<F>) -> Self {
        Self { point }
    }

    /// Evaluates `eq+1(x, y)` at a single point `y` (big-endian).
    ///
    /// The identity decomposes by suffix length `k` of consecutive 1-bits in `x`:
    /// - The bottom `k` bits of `x` are 1 and the corresponding bits of `y` are 0.
    /// - Bit `k` flips: `x[k] = 0`, `y[k] = 1`.
    /// - All higher bits match.
    pub fn evaluate(&self, y: &[F]) -> F {
        let l = self.point.len();
        let x = &self.point;
        assert_eq!(y.len(), l, "point length mismatch");
        let one = F::one();

        (0..l)
            .map(|k| {
                let lower_bits: F = (0..k)
                    .map(|i| x[l - 1 - i] * (one - y[l - 1 - i]))
                    .product();
                let flip = (one - x[l - 1 - k]) * y[l - 1 - k];
                let higher_bits: F = ((k + 1)..l)
                    .map(|i| {
                        x[l - 1 - i] * y[l - 1 - i] + (one - x[l - 1 - i]) * (one - y[l - 1 - i])
                    })
                    .product();
                lower_bits * flip * higher_bits
            })
            .sum()
    }

    /// Computes full evaluation tables `(eq_evals, eq_plus_one_evals)` over the
    /// Boolean hypercube, where:
    ///
    /// - `eq_evals[j] = eq(r, j)`
    /// - `eq_plus_one_evals[j] = eq+1(r, j)`
    ///
    /// Both tables are indexed in big-endian order: `j = 0` corresponds to
    /// the all-zeros vertex.
    ///
    /// For Boolean `j > 0`, only `j - 1` has successor `j`. Multilinearity
    /// in `r` therefore gives `eq+1(r, j) = eq(r, j - 1)` at every point.
    /// No vertex has successor zero.
    pub fn evals(r: &[F], scaling_factor: Option<F>) -> (Vec<F>, Vec<F>) {
        jolt_utils::math::assert_shiftable_dim(r.len());
        let eq = EqPolynomial::evals(r, scaling_factor);
        let mut successor = Vec::with_capacity(eq.len());
        successor.push(F::zero());
        successor.extend_from_slice(&eq[..eq.len() - 1]);
        (eq, successor)
    }
}

/// Prefix-suffix decomposition of `eq+1` for sumcheck optimization.
///
/// Decomposes `eq+1((r_hi, r_lo), (y_hi, y_lo))` into two rank-1 terms:
///
/// ```text
///   prefix_0(y_lo) · suffix_0(y_hi) + prefix_1(y_lo) · suffix_1(y_hi)
/// ```
///
/// where `r = (r_hi, r_lo)` is split at the midpoint. This enables the first
/// half of the shift sumcheck to operate on √N-sized buffers rather than N.
///
/// See <https://eprint.iacr.org/2025/611.pdf> (Appendix A).
pub struct EqPlusOnePrefixSuffix<F: PolyField> {
    /// Evals of `eq+1(r_lo, j)` for `j ∈ {0,1}^{n/2}`.
    pub prefix_0: Vec<F>,
    /// Evals of `eq(r_hi, j)` for `j ∈ {0,1}^{n/2}`.
    pub suffix_0: Vec<F>,
    /// `is_max(r_lo) · is_min(j)` — nonzero only at `j = 0`.
    pub prefix_1: Vec<F>,
    /// Evals of `eq+1(r_hi, j)` for `j ∈ {0,1}^{n/2}`.
    pub suffix_1: Vec<F>,
}

impl<F: PolyField> EqPlusOnePrefixSuffix<F> {
    /// Variables of `r_hi`, the suffix half of a `num_vars`-variable point;
    /// `r_lo`, the prefix half, takes the rest.
    pub const fn suffix_vars(num_vars: usize) -> usize {
        num_vars / 2
    }

    /// Creates the decomposition from a big-endian point `r`.
    ///
    /// Splits at [`Self::suffix_vars`]: the first half is `r_hi`, the second is `r_lo`.
    pub fn new(r: &[F]) -> Self {
        jolt_utils::math::assert_shiftable_dim(r.len());
        let mid = Self::suffix_vars(r.len());
        let (r_hi, r_lo) = r.split_at(mid);

        let ones: Vec<F> = vec![F::one(); r_lo.len()];
        let is_max_eval = EqPolynomial::<F>::mle(&ones, r_lo);

        let mut prefix_1 = F::zeroed_vec(1 << r_lo.len());
        prefix_1[0] = is_max_eval;

        let (suffix_0, suffix_1) = EqPlusOnePolynomial::evals(r_hi, None);

        Self {
            prefix_0: EqPlusOnePolynomial::evals(r_lo, None).1,
            suffix_0,
            prefix_1,
            suffix_1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::{Field, Prime128Offset6A23801F as Fp128, Ring};
    use num_traits::{One, Zero};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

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
    fn successor_at_boolean_points() {
        let l = 3;
        for x_int in 0..(1 << l) {
            let x_bits = index_to_bits(x_int, l);
            let eq_plus_one = EqPlusOnePolynomial::new(x_bits);

            for y_int in 0..(1 << l) {
                let y_bits = index_to_bits(y_int, l);
                let val = eq_plus_one.evaluate(&y_bits);
                if x_int < (1 << l) - 1 && y_int == x_int + 1 {
                    assert_eq!(val, Fp128::one(), "eq+1({x_int}, {y_int}) should be 1");
                } else {
                    assert!(val.is_zero(), "eq+1({x_int}, {y_int}) should be 0");
                }
            }
        }
    }

    #[test]
    fn evals_table_matches_pointwise() {
        let mut rng = ChaCha20Rng::seed_from_u64(42);
        let l = 4;
        let r: Vec<Fp128> = (0..l).map(|_| Fp128::random(&mut rng)).collect();

        let (eq_evals, eq_plus_one_evals) = EqPlusOnePolynomial::evals(&r, None);

        let eq_poly = EqPolynomial::new(r.clone());
        let eq_plus_one_poly = EqPlusOnePolynomial::new(r);

        for idx in 0..(1 << l) {
            let bits = index_to_bits(idx, l);
            assert_eq!(
                eq_evals[idx],
                eq_poly.evaluate(&bits),
                "eq mismatch at {idx}"
            );
            assert_eq!(
                eq_plus_one_evals[idx],
                eq_plus_one_poly.evaluate(&bits),
                "eq+1 mismatch at {idx}"
            );
        }
    }

    #[test]
    fn evals_with_scaling() {
        let mut rng = ChaCha20Rng::seed_from_u64(99);
        let l = 3;
        let r: Vec<Fp128> = (0..l).map(|_| Fp128::random(&mut rng)).collect();
        let scale = Fp128::from_u64(5);

        let (eq_unscaled, successor) = EqPlusOnePolynomial::evals(&r, None);
        let (eq_scaled, scaled_successor) = EqPlusOnePolynomial::evals(&r, Some(scale));

        for (u, s) in eq_unscaled
            .iter()
            .chain(&successor)
            .zip(eq_scaled.iter().chain(&scaled_successor))
        {
            assert_eq!(*u * scale, *s);
        }
    }

    #[test]
    fn prefix_suffix_multiple_random_points() {
        let mut rng = ChaCha20Rng::seed_from_u64(456);
        for l in [4, 6, 8] {
            let r: Vec<Fp128> = (0..l).map(|_| Fp128::random(&mut rng)).collect();
            let direct = EqPlusOnePolynomial::new(r.clone());
            let ps = EqPlusOnePrefixSuffix::new(&r);

            for _ in 0..5 {
                let y: Vec<Fp128> = (0..l).map(|_| Fp128::random(&mut rng)).collect();
                let (y_hi, y_lo) = y.split_at(l / 2);

                let p0 = crate::Polynomial::new(ps.prefix_0.clone()).evaluate(y_lo);
                let s0 = crate::Polynomial::new(ps.suffix_0.clone()).evaluate(y_hi);
                let p1 = crate::Polynomial::new(ps.prefix_1.clone()).evaluate(y_lo);
                let s1 = crate::Polynomial::new(ps.suffix_1.clone()).evaluate(y_hi);

                assert_eq!(
                    p0 * s0 + p1 * s1,
                    direct.evaluate(&y),
                    "decomposition mismatch for l={l}"
                );
            }
        }
    }

    #[test]
    #[should_panic(expected = "exceeds usize shift width")]
    fn evals_rejects_shift_overflowing_dimension() {
        let r = vec![Fp128::one(); usize::BITS as usize];
        let _ = EqPlusOnePolynomial::evals(&r, None);
    }

    #[test]
    fn eq_plus_one_sum_over_hypercube() {
        // For random r, sum_y eq+1(r, y) should equal 1 - eq(r, max).
        // Because eq+1 maps x → x+1 for x in [0, 2^l-2], so it covers
        // all y in [1, 2^l-1], missing y=0 and hitting y=(2^l-1) only if
        // x=(2^l-2). The sum should be 1 - Π r_i (the missing all-ones term).
        let mut rng = ChaCha20Rng::seed_from_u64(789);
        let l = 5;
        let r: Vec<Fp128> = (0..l).map(|_| Fp128::random(&mut rng)).collect();

        let (_, eq_plus_one_evals) = EqPlusOnePolynomial::evals(&r, None);
        let sum: Fp128 = eq_plus_one_evals.iter().copied().sum();

        let r_product: Fp128 = r.iter().copied().product();
        let expected = Fp128::one() - r_product;
        assert_eq!(sum, expected);
    }
}
