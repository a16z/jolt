//! Low-to-high Gruen rounds for reductions of a gamma-weighted sum of columns.
//! The inner equality tables weight Q rounds and the outer tables weight
//! the separate columns recovered when the low coordinates have been bound.

use jolt_field::{Accumulator, JoltField};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;

use super::support::{bind_chunk, eq_round_error, scan_chunks, RoundChallenges};
use crate::{KernelError, MaybeAllocative, SumcheckKernelError};

/// Variables of `tau_hi`, the suffix half of the `log_t`-variable point;
/// `tau_lo`, the prefix half, takes the rest.
#[doc(hidden)]
pub const fn suffix_vars(log_t: usize) -> usize {
    log_t / 2
}

/// The kernel in this module is the only production caller. It passes
/// `gamma_sq` as `gamma` squared and `eq_prefix` as the equality table of
/// `r_prefix`. A scanner may read either of a pair, and none checks one's
/// values against the other's.
#[doc(hidden)]
pub trait ClaimReductionScanner<F: JoltField, const N: usize>:
    Send + MaybeAllocative + 'static
{
    /// One entry per low index, summing the batched columns over the high indices.
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>>;

    /// One row of values in output claim order per high index after binding the low indices.
    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; N]>, SumcheckKernelError<F>>;
}

impl<F: JoltField, S: ClaimReductionScanner<F, N>, const N: usize> ClaimReductionKernel<F, S, N> {
    pub(super) fn new(
        log_t: usize,
        tau: &[F],
        gamma: F,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
        if log_t == 0 {
            return Err(KernelError::Unsupported {
                reason: "optimized claim reduction requires at least one cycle round",
            });
        }
        if tau.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "claim-reduction tau point has the wrong variable count",
            });
        }
        let cycles = 1usize
            .checked_shl(log_t as u32)
            .ok_or(KernelError::InvalidGeometry {
                reason: "cycle domain overflows usize".into(),
            })?;
        let scanner = scanner(cycles)?;
        let gamma_sq = gamma * gamma;

        let eq = GruenSplitEqPolynomial::new(tau, BindingOrder::LowToHigh);
        let q = scanner.build_q(eq.e_out_current(), gamma, gamma_sq)?;
        if q.len() != cycles >> suffix_vars(log_t) {
            return Err(KernelError::InvariantViolation {
                reason: "wrong claim reduction Q length",
            });
        }
        let mut power = F::one();
        let coefficients = std::array::from_fn(|_| {
            let current = power;
            power *= gamma;
            current
        });
        Ok(Self {
            coefficients,
            eq,
            phase: Phase::Prefix { q, scanner },
            challenges: RoundChallenges::new(log_t),
        })
    }

    pub(super) fn bound_values(&self) -> Result<[F; N], SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let Phase::Dense(rows) = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "claim reduction must finish in the dense phase",
            });
        };
        Ok(rows[0])
    }

    pub(super) fn bound_eq(&self) -> Result<F, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        Ok(self.eq.current_scalar())
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F, S, const N: usize> {
    Prefix { q: Vec<F>, scanner: S },
    Dense(Vec<[F; N]>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct ClaimReductionKernel<F: JoltField, S, const N: usize> {
    coefficients: [F; N],
    eq: GruenSplitEqPolynomial<F>,
    phase: Phase<F, S, N>,
    challenges: RoundChallenges<F>,
}

#[inline]
fn bind_row<F: JoltField, const N: usize>(lo: [F; N], hi: [F; N], r: F) -> [F; N] {
    std::array::from_fn(|i| r.mul_add(hi[i] - lo[i], lo[i]))
}

fn weighted_differences<F: JoltField, const N: usize>(
    rows: &mut [[F; N]],
    weights: &[F],
    bind: Option<F>,
) -> [F; N] {
    let Some(r) = bind else {
        let mut sums = [F::Accumulator::default(); N];
        for ([lo, hi], &weight) in rows.as_chunks::<2>().0.iter().zip(weights) {
            for j in 0..N {
                sums[j].fmadd(weight, hi[j] - lo[j]);
            }
        }
        return sums.map(Accumulator::reduce);
    };
    scan_chunks(
        &mut rows[..4 * weights.len()],
        512,
        weights.len() >= 512,
        true,
        |start, chunk| {
            let mut sums = [F::Accumulator::default(); N];
            let weights = &weights[start / 4..];
            bind_chunk(
                chunk,
                |a, b| bind_row(a, b, r),
                |i, lo, hi| {
                    let weight = weights[i];
                    for j in 0..N {
                        sums[j].fmadd(weight, hi[j] - lo[j]);
                    }
                },
            );
            sums.map(Accumulator::reduce)
        },
        || [F::zero(); N],
        |a, b| std::array::from_fn(|i| a[i] + b[i]),
    )
}

impl<F: JoltField, S: ClaimReductionScanner<F, N>, const N: usize> ClaimReductionKernel<F, S, N> {
    /// Returns a pending value-table bind unless the scanner already applied
    /// the challenge while regenerating the dense columns.
    fn advance(&mut self, r: F) -> Result<Option<F>, SumcheckKernelError<F>> {
        self.eq
            .round_mut()
            .ok_or_else(|| eq_round_error(self.challenges.bound()))?
            .bind(r);
        self.challenges.push(r);
        if let Phase::Prefix { scanner, .. } = &self.phase {
            if self.eq.remaining_rounds() == suffix_vars(self.challenges.total()) {
                let point: Vec<F> = self.challenges.as_slice().iter().rev().copied().collect();
                let weights = EqPolynomial::<F>::evals(&point, None);
                let folds = scanner.fold(&point, &weights)?;
                if folds.len() != 1usize << self.eq.remaining_rounds() {
                    return Err(SumcheckKernelError::InvariantViolation {
                        reason: "wrong claim reduction fold length",
                    });
                }
                self.phase = Phase::Dense(folds);
                return Ok(None);
            }
        }
        Ok(Some(r))
    }
}

impl<F: JoltField, S: ClaimReductionScanner<F, N>, const N: usize>
    ProveRounds<F, SumcheckKernelError<F>> for ClaimReductionKernel<F, S, N>
{
    fn num_rounds(&self) -> usize {
        self.challenges.total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let bind = match bind {
            Some(r) => self.advance(r)?,
            None => None,
        };
        let t = self
            .eq
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .coordinate();
        let difference = match &mut self.phase {
            Phase::Prefix { q, .. } => {
                weighted_differences(q.as_chunks_mut::<1>().0, self.eq.e_in_current(), bind)[0]
            }
            Phase::Dense(rows) => {
                let differences = weighted_differences(rows, self.eq.e_out_current(), bind);
                let mut sum = differences[0];
                for (power, difference) in self.coefficients.into_iter().zip(differences).skip(1) {
                    sum += power * difference;
                }
                sum
            }
        };
        // For g(x) = eq(t,x) * V(x), the hint g(0)+g(1) is V(t).
        // Thus V(x) = hint + (x-t)*d, including when an eq endpoint is zero.
        let d = self.eq.current_scalar() * difference;
        let a = (F::one() - t) * (previous_claim - t * d);
        let c = (t + t - F::one()) * d;
        Ok(UnivariatePoly::new(vec![a, previous_claim - a - a - c, c]))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if let Some(r) = self.advance(bind)? {
            let Phase::Dense(rows) = &mut self.phase else {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "claim reduction must finish in the dense phase",
                });
            };
            rows[0] = bind_row(rows[0], rows[1], r);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::weighted_differences;
    use jolt_field::{Fr, Ring};

    #[test]
    fn differences_match_serial_across_weight_threshold() {
        for count in [256, 512, 1024] {
            let weights: Vec<_> = (1..=count).map(|x| Fr::from_u64(x * x + 1)).collect();
            for bind in [None, Some(Fr::from_u64(7))] {
                let len = count * if bind.is_some() { 4 } else { 2 };
                let mut rows: Vec<_> = (0..len)
                    .map(|x| [x, x * x, x * x * x].map(Fr::from_u64))
                    .collect();
                let expected = match bind {
                    None => rows.clone(),
                    Some(r) => rows
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[a, b]| std::array::from_fn(|j| a[j] + r * (b[j] - a[j])))
                        .collect(),
                };
                let mut sums = [Fr::from_u64(0); 3];
                for ([lo, hi], &weight) in expected.as_chunks::<2>().0.iter().zip(&weights) {
                    for j in 0..3 {
                        sums[j] += weight * (hi[j] - lo[j]);
                    }
                }
                assert_eq!(weighted_differences(&mut rows, &weights, bind), sums);
                assert_eq!(&rows[..expected.len()], expected.as_slice());
            }
        }
    }

    #[test]
    fn fused_bind_compacts_multiple_chunks_in_order() {
        let row = |x: u64| [x, 2 * x, x * x].map(Fr::from_u64);
        let mut rows: Vec<_> = (0..4096).map(row).collect();
        let weights: Vec<_> = (1..=1024).map(Fr::from_u64).collect();
        let sums = weighted_differences(&mut rows, &weights, Some(Fr::from_u64(7)));
        // Bound row j is [2j + 7, 4j + 14, 4j^2 + 28j + 7], so pair i differs
        // by [2, 4, 16i + 32] and carries weight i + 1.
        assert_eq!(
            sums,
            [1_049_600, 2_099_200, 5_743_411_200].map(Fr::from_u64)
        );
        for (j, &bound) in rows[..2048].iter().enumerate() {
            let j = j as u64;
            assert_eq!(
                bound,
                [2 * j + 7, 4 * j + 14, 4 * j * j + 28 * j + 7].map(Fr::from_u64)
            );
        }
    }
}
