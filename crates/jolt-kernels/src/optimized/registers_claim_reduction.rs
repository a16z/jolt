//! Registers claim reduction (stage 3), using the prefix–suffix decomposition
//! of ePrint 2025/611, Appendix A. The scanner builds Q by summing over high
//! indices. Once the low bits are bound it folds the raw register values
//! again, this time over the low indices, to recover three separate columns.
//!
//! The low-to-high Gruen split coincides with this decomposition. Its outer
//! table supplies the scanner's suffix weights. The inner tables weight the
//! Q rounds, then the outer tables weight the three-column rounds. Both
//! phases share the running equality scalar.

use jolt_claims::protocols::jolt::{
    JoltDerivedId, JoltPolynomialId, RegistersClaimReductionPublic,
};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage3::registers_claim_reduction::{
    RegistersClaimReduction, RegistersClaimReductionOutputClaims,
};
use jolt_witness::__private::TraceRow;
use jolt_witness::witnesses::WitnessEnv;
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::support::{
    eq_round_error, fmadd_u64_split, pin_derived_term, pool_workers, BundleStore, RoundChallenges,
};
use crate::{
    KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

/// Per-cycle `[rd write value, rs1 value, rs2 value]`, kept as raw `u64`s so
/// the eq folds run on small-scalar fused multiply-adds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RegisterValuesRow([u64; 3]);

impl WitnessBundle for RegisterValuesRow {
    fn from_row(
        row: &TraceRow,
        _next: Option<&TraceRow>,
        _env: &WitnessEnv<'_>,
    ) -> Result<Self, WitnessError> {
        Ok(Self([
            row.rd_write_value(),
            row.rs1_value(),
            row.rs2_value(),
        ]))
    }

    fn annotated_ids() -> Vec<JoltPolynomialId> {
        Vec::new()
    }
}

pub struct OptimizedRegistersClaimReduction;

/// Prefix entries per Q-build block.
const BLOCK: usize = 32;

/// Variables of `tau_hi`, the suffix half of the `log_t`-variable point;
/// `tau_lo`, the prefix half, takes the rest.
#[doc(hidden)]
pub const fn suffix_vars(log_t: usize) -> usize {
    log_t / 2
}

#[cfg(all(feature = "metal", target_os = "macos"))]
type PreparedClaimReduction<F> =
    Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) struct ClaimReductionFolds<F> {
    tau: Vec<F>,
    folds: Vec<[F; 3]>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F> ClaimReductionFolds<F> {
    pub(crate) fn from_parts(tau: Vec<F>, folds: Vec<[F; 3]>) -> Self {
        Self { tau, folds }
    }

    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&[F], &[[F; 3]]) {
        (&self.tau, &self.folds)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) type RegistersDenseFoldFn<F> =
    Box<dyn Fn(&[F]) -> Result<Option<[Vec<F>; 3]>, SumcheckKernelError<F>> + Send>;

impl OptimizedRegistersClaimReduction {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) const fn dense_transition_round(log_t: usize) -> usize {
        log_t - suffix_vars(log_t)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn folds_later<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        tau: &[F],
    ) -> Result<
        impl FnOnce() -> Result<ClaimReductionFolds<F>, KernelError<F>> + Send + 'static,
        KernelError<F>,
    > {
        let values = BundleStore::<RegisterValuesRow>::resolve(witness, 1usize << tau.len())?;
        let tau = tau.to_vec();
        Ok(move || {
            let log_t = tau.len();
            let cycles = 1usize << log_t;
            let access = values.access();
            let prefix_cycles = access.constant_suffix_start(cycles)?;
            let (tau_hi, tau_lo) = tau.split_at(suffix_vars(log_t));
            let prefix_vars = tau_lo.len();
            let width = 1usize << prefix_vars;
            const FOLD_TILE: usize = 128;
            let weights: Vec<[F; 2]> = EqPolynomial::<F>::evals(tau_hi, None)
                .into_iter()
                .take(prefix_cycles.div_ceil(width))
                .map(|weight| [weight, weight.mul_pow_2(32)])
                .collect();

            let tile_len = width
                .div_ceil(pool_workers())
                .next_power_of_two()
                .min(FOLD_TILE);
            let mut folds = vec![[F::zero(); 3]; width];
            let fold_tile = |(tile, output): (usize, &mut [[F; 3]])| -> Result<(), WitnessError> {
                let first = tile * tile_len;
                let mut sums = vec![[F::SmallScalarAccumulator::default(); 3]; output.len()];
                for (x_hi, &[weight, shifted]) in weights.iter().enumerate() {
                    let first_cycle = (x_hi << prefix_vars) + first;
                    let live = prefix_cycles.saturating_sub(first_cycle);
                    for (x_lo, sum) in sums.iter_mut().take(live).enumerate() {
                        let row = access.row(first_cycle + x_lo)?.0;
                        for (accumulator, value) in sum.iter_mut().zip(row) {
                            fmadd_u64_split(accumulator, weight, shifted, value);
                        }
                    }
                }
                for (output, sum) in output.iter_mut().zip(sums) {
                    *output = sum.map(Accumulator::reduce);
                }
                Ok(())
            };
            #[cfg(feature = "parallel")]
            folds
                .par_chunks_mut(tile_len)
                .enumerate()
                .try_for_each(fold_tile)?;
            #[cfg(not(feature = "parallel"))]
            folds
                .chunks_mut(tile_len)
                .enumerate()
                .try_for_each(fold_tile)?;
            Ok(ClaimReductionFolds { tau, folds })
        })
    }

    /// `early` supplies the [`Self::folds_later`] sums, used for Q when they
    /// were taken at this relation's tau. `dense_fold` supplies the three
    /// dense columns at the bound prefix. The witness covers whichever is
    /// missing.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn prepare_later_with_dense_fold<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, RegistersClaimReduction<F>>,
        early: impl FnOnce() -> Result<Option<ClaimReductionFolds<F>>, KernelError<F>> + Send + 'static,
        dense_fold: Option<RegistersDenseFoldFn<F>>,
    ) -> Result<impl FnOnce() -> PreparedClaimReduction<F> + Send + 'static, KernelError<F>> {
        let (tau, cycles) = Self::domain(inputs)?;
        let tau = tau.to_vec();
        let cpu = CpuRegistersScanner::new(witness, cycles)?;
        let gamma = inputs.challenges.gamma;
        Ok(move || {
            let suffix_folds = early()?
                .filter(|early| early.tau == tau)
                .map(|early| early.folds);
            Self::kernel(
                &tau,
                gamma,
                PrefoldedRegistersScanner {
                    cpu,
                    suffix_folds,
                    dense_fold,
                },
            )
        })
    }

    /// Peak table bytes, excluding transient allocations in polynomial evaluation
    /// and parallel collection. Q and the split equality state survive until
    /// the scanner returns the three folded columns.
    pub fn peak_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        let hi = suffix_vars(log_t);
        let lo = log_t - hi;
        let p = 1usize.checked_shl(u32::try_from(lo).ok()?)?;
        let s = 1usize.checked_shl(u32::try_from(hi).ok()?)?;
        let blocks = pool_workers().min(p.div_ceil(BLOCK));
        let scratch = blocks
            .checked_mul(BLOCK.min(p))?
            .checked_mul(3 * size_of::<F::SmallScalarAccumulator>())?;
        // Reversed challenges, prefix weights, shifted weights and fold rows.
        let transition = lo
            .checked_add(p.checked_mul(2)?)?
            .checked_add(s.checked_mul(3)?)?
            .checked_mul(size_of::<F>())?;
        GruenSplitEqPolynomial::<F>::low_to_high_bytes(log_t)?
            .checked_add(p.checked_add(log_t)?.checked_mul(size_of::<F>())?)?
            .checked_add(scratch.max(transition))
    }
}

impl<F: JoltField> PrepareKernel<F, RegistersClaimReduction<F>>
    for OptimizedRegistersClaimReduction
{
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        Self::with_scanner(inputs, |cycles| CpuRegistersScanner::new(witness, cycles))
    }
}

/// The kernel in this module is the only production caller. It passes
/// `gamma_sq` as `gamma` squared and `eq_prefix` as the equality table of
/// `r_prefix`. A scanner may read either of a pair, and none checks one's
/// values against the other's.
#[doc(hidden)]
pub trait RegistersScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// One entry per low index, summing the batched columns over the high indices.
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>>;

    /// One [rd, rs1, rs2] triple per high index after binding the low indices.
    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 3]>, SumcheckKernelError<F>>;
}

#[doc(hidden)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct CpuRegistersScanner {
    values: BundleStore<RegisterValuesRow>,
    cycles: usize,
    prefix_cycles: usize,
}

impl CpuRegistersScanner {
    pub fn new<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Self, KernelError<F>> {
        if !cycles.is_power_of_two() {
            return Err(KernelError::InvariantViolation {
                reason: "registers cycle domain must be a power of two",
            });
        }
        let values = BundleStore::<RegisterValuesRow>::resolve(witness, cycles)?;
        let access = values.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        Ok(Self {
            values,
            cycles,
            prefix_cycles,
        })
    }
}

impl CpuRegistersScanner {
    /// `suffix_folds`, when supplied, holds per low index the three columns'
    /// `eq_suffix`-weighted sums over the cycles before the constant suffix,
    /// and replaces the scan of the register values.
    fn q_table<F: JoltField>(
        &self,
        eq_suffix: &[F],
        gamma: F,
        gamma_sq: F,
        suffix_folds: Option<&[[F; 3]]>,
    ) -> Result<Vec<F>, KernelError<F>> {
        let access = self.values.access();
        let prefix_cycles = self.prefix_cycles;
        let cycles = self.cycles;
        if !eq_suffix.len().is_power_of_two() || eq_suffix.len() > cycles {
            return Err(KernelError::InvariantViolation {
                reason: "invalid registers suffix length",
            });
        }
        let width = cycles / eq_suffix.len();
        let prefix_vars = width.ilog2() as usize;
        let tail = access
            .row(prefix_cycles.min(cycles - 1))?
            .0
            .map(F::from_u64);

        let live_high = prefix_cycles.div_ceil(width);
        let partial = prefix_cycles % width;
        let tail_weight: F = eq_suffix[live_high..].iter().copied().sum();
        let partial_weight = eq_suffix
            .get(prefix_cycles / width)
            .copied()
            .unwrap_or(F::zero());
        let tail_value = tail[0] + gamma * tail[1] + gamma_sq * tail[2];
        let tail_term = |x_lo: usize| {
            let weight = tail_weight
                + if partial != 0 && x_lo >= partial {
                    partial_weight
                } else {
                    F::zero()
                };
            weight * tail_value
        };
        if let Some(folds) = suffix_folds {
            return Ok(folds
                .iter()
                .enumerate()
                .map(|(x_lo, fold)| {
                    fold[0] + gamma * fold[1] + gamma_sq * fold[2] + tail_term(x_lo)
                })
                .collect());
        }

        let build_q_block =
            |(block_index, q_block): (usize, &mut [F])| -> Result<(), WitnessError> {
                let mut folds = vec![[F::SmallScalarAccumulator::default(); 3]; q_block.len()];
                for (x_hi, &eq_hi) in eq_suffix.iter().take(live_high).enumerate() {
                    let eq_hi_shifted = eq_hi.mul_pow_2(32);
                    let base = x_hi << prefix_vars;
                    let live = prefix_cycles.saturating_sub(base + block_index * BLOCK);
                    for (i, fold) in folds.iter_mut().take(live).enumerate() {
                        let x_lo = block_index * BLOCK + i;
                        let row = access.row(base + x_lo)?.0;
                        fmadd_u64_split(&mut fold[0], eq_hi, eq_hi_shifted, row[0]);
                        fmadd_u64_split(&mut fold[1], eq_hi, eq_hi_shifted, row[1]);
                        fmadd_u64_split(&mut fold[2], eq_hi, eq_hi_shifted, row[2]);
                    }
                }
                for (i, (q, fold)) in q_block.iter_mut().zip(folds).enumerate() {
                    *q = fold[0].reduce()
                        + gamma * fold[1].reduce()
                        + gamma_sq * fold[2].reduce()
                        + tail_term(block_index * BLOCK + i);
                }
                Ok(())
            };
        let mut q = vec![F::zero(); 1 << prefix_vars];
        #[cfg(feature = "parallel")]
        q.par_chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(build_q_block)?;
        #[cfg(not(feature = "parallel"))]
        q.chunks_mut(BLOCK)
            .enumerate()
            .try_for_each(build_q_block)?;

        Ok(q)
    }
}

impl<F: JoltField> RegistersScanner<F> for CpuRegistersScanner {
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>> {
        self.q_table(eq_suffix, gamma, gamma_sq, None)
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 3]>, SumcheckKernelError<F>> {
        if !eq_prefix.len().is_power_of_two()
            || eq_prefix.len() > self.cycles
            || eq_prefix.len().ilog2() as usize != r_prefix.len()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid registers prefix length",
            });
        }
        self.fold_rows(r_prefix, eq_prefix).map_err(|_| {
            SumcheckError::MissingEvaluationSource {
                kind: "register values row",
            }
            .into()
        })
    }
}

impl CpuRegistersScanner {
    fn fold_rows<F: JoltField>(
        &self,
        r_prefix: &[F],
        eq_prefix: &[F],
    ) -> Result<Vec<[F; 3]>, WitnessError> {
        let eq_prefix_shifted: Vec<F> = eq_prefix.iter().map(|eq| eq.mul_pow_2(32)).collect();
        let chunk = eq_prefix.len();
        let remaining = self.cycles / chunk;
        let access = self.values.access();
        let tail = access
            .row(self.prefix_cycles.min(self.cycles - 1))?
            .0
            .map(F::from_u64);
        let boundary_mass = EqPolynomial::<F>::suffix_sum(r_prefix, self.prefix_cycles % chunk);

        let fold_chunk = |chunk_index: usize| -> Result<[F; 3], WitnessError> {
            let base = chunk_index * chunk;
            let live = self.prefix_cycles.saturating_sub(base).min(chunk);
            if live == 0 {
                return Ok(tail);
            }
            let mut fold = [F::SmallScalarAccumulator::default(); 3];
            for (offset, (&eq, &eq_shifted)) in eq_prefix[..live]
                .iter()
                .zip(&eq_prefix_shifted[..live])
                .enumerate()
            {
                let row = access.row(base + offset)?;
                fmadd_u64_split(&mut fold[0], eq, eq_shifted, row.0[0]);
                fmadd_u64_split(&mut fold[1], eq, eq_shifted, row.0[1]);
                fmadd_u64_split(&mut fold[2], eq, eq_shifted, row.0[2]);
            }
            let mut values = fold.map(F::SmallScalarAccumulator::reduce);
            if live < chunk {
                for (value, tail) in values.iter_mut().zip(tail) {
                    *value += boundary_mass * tail;
                }
            }
            Ok(values)
        };
        #[cfg(feature = "parallel")]
        let folds: Vec<[F; 3]> = (0..remaining)
            .into_par_iter()
            .map(fold_chunk)
            .collect::<Result<_, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let folds: Vec<[F; 3]> = (0..remaining).map(fold_chunk).collect::<Result<_, _>>()?;

        Ok(folds)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefoldedRegistersScanner<F: JoltField> {
    cpu: CpuRegistersScanner,
    suffix_folds: Option<Vec<[F; 3]>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    dense_fold: Option<RegistersDenseFoldFn<F>>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> RegistersScanner<F> for PrefoldedRegistersScanner<F> {
    fn build_q(&self, eq_suffix: &[F], gamma: F, gamma_sq: F) -> Result<Vec<F>, KernelError<F>> {
        self.cpu
            .q_table(eq_suffix, gamma, gamma_sq, self.suffix_folds.as_deref())
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 3]>, SumcheckKernelError<F>> {
        if let Some(dense_fold) = &self.dense_fold {
            if let Some([rd, rs1, rs2]) = dense_fold(r_prefix)? {
                return Ok(rd
                    .into_iter()
                    .zip(rs1)
                    .zip(rs2)
                    .map(|((rd, rs1), rs2)| [rd, rs1, rs2])
                    .collect());
            }
        }
        self.cpu.fold(r_prefix, eq_prefix)
    }
}

impl OptimizedRegistersClaimReduction {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: RegistersScanner<F>>(
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        let (tau, cycles) = Self::domain(&inputs)?;
        Self::kernel(tau, inputs.challenges.gamma, scanner(cycles)?)
    }

    /// The relation's tau and the size of its cycle domain.
    fn domain<'a, F: JoltField>(
        inputs: &ProverInputs<'a, F, RegistersClaimReduction<F>>,
    ) -> Result<(&'a [F], usize), KernelError<F>> {
        let relation = inputs.relation;
        let log_t = relation.rounds();
        if log_t == 0 {
            return Err(KernelError::Unsupported {
                reason: "optimized registers claim reduction requires at least one cycle round",
            });
        }
        let tau: &[F] = relation.product_uniskip_tau_low();
        if tau.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "registers claim-reduction tau point has the wrong variable count",
            });
        }
        let cycles = 1usize
            .checked_shl(log_t as u32)
            .ok_or(KernelError::InvalidGeometry {
                reason: "registers cycle domain overflows usize".into(),
            })?;
        Ok((tau, cycles))
    }

    /// `tau` and `scanner` cover one [`Self::domain`]-checked cycle domain.
    fn kernel<F: JoltField, S: RegistersScanner<F>>(
        tau: &[F],
        gamma: F,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        let log_t = tau.len();
        let gamma_sq = gamma * gamma;

        let eq = GruenSplitEqPolynomial::new(tau, BindingOrder::LowToHigh);
        let q = scanner.build_q(eq.e_out_current(), gamma, gamma_sq)?;
        if q.len() != 1usize << (log_t - suffix_vars(log_t)) {
            return Err(KernelError::InvariantViolation {
                reason: "wrong registers Q length",
            });
        }
        Ok(Box::new(ClaimReductionKernel {
            gamma,
            gamma_sq,
            eq,
            phase: Phase::Prefix { q, scanner },
            challenges: RoundChallenges::new(log_t),
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F, S> {
    Prefix { q: Vec<F>, scanner: S },
    Dense(Vec<[F; 3]>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ClaimReductionKernel<F: JoltField, S> {
    gamma: F,
    gamma_sq: F,
    eq: GruenSplitEqPolynomial<F>,
    phase: Phase<F, S>,
    challenges: RoundChallenges<F>,
}

#[inline]
fn bind_row<F: JoltField, const N: usize>(lo: [F; N], hi: [F; N], r: F) -> [F; N] {
    std::array::from_fn(|i| r.mul_add(hi[i] - lo[i], lo[i]))
}

fn bind_and_sum<F: JoltField, const N: usize>(rows: &mut [[F; N]], weights: &[F], r: F) -> [F; N] {
    let mut sums = [F::Accumulator::default(); N];
    for (i, &weight) in weights.iter().enumerate() {
        let [a, b, c, d] = rows.as_chunks::<4>().0[i];
        let lo = bind_row(a, b, r);
        let hi = bind_row(c, d, r);
        rows[2 * i] = lo;
        rows[2 * i + 1] = hi;
        for j in 0..N {
            sums[j].fmadd(weight, hi[j] - lo[j]);
        }
    }
    sums.map(Accumulator::reduce)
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
    #[cfg(feature = "parallel")]
    if weights.len() >= 512 {
        // The kernel passes `GruenSplitEqPolynomial` tables, whose lengths
        // are powers of two, so the chunks below divide `weights`.
        const PAIRS: usize = 128;
        let live = &mut rows[..4 * weights.len()];
        let sums = live
            .par_chunks_exact_mut(4 * PAIRS)
            .zip_eq(weights.par_chunks_exact(PAIRS))
            .map(|(chunk, weights)| bind_and_sum(chunk, weights, r))
            .reduce(
                || [F::zero(); N],
                |a, b| std::array::from_fn(|i| a[i] + b[i]),
            );
        // Each chunk wrote its bound rows into its first half. Compact in
        // ascending order so a destination never overwrites an unread chunk.
        for start in (4 * PAIRS..live.len()).step_by(4 * PAIRS) {
            live.copy_within(start..start + 2 * PAIRS, start / 2);
        }
        return sums;
    }
    bind_and_sum(rows, weights, r)
}

impl<F: JoltField, S: RegistersScanner<F>> ClaimReductionKernel<F, S> {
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
                        reason: "wrong register fold length",
                    });
                }
                self.phase = Phase::Dense(folds);
                return Ok(None);
            }
        }
        Ok(Some(r))
    }
}

impl<F: JoltField, S: RegistersScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ClaimReductionKernel<F, S>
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
                let [rd, rs1, rs2] = weighted_differences(rows, self.eq.e_out_current(), bind);
                rd + self.gamma * rs1 + self.gamma_sq * rs2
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

impl<F: JoltField, S: RegistersScanner<F>> SumcheckKernel<F> for ClaimReductionKernel<F, S> {
    type Relation = RegistersClaimReduction<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersClaimReductionOutputClaims<F>, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let Phase::Dense(rows) = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "claim reduction must finish in the dense phase",
            });
        };
        let [rd_write_value, rs1_value, rs2_value] = rows[0];
        Ok(RegistersClaimReductionOutputClaims {
            rd_write_value,
            rs1_value,
            rs2_value,
        })
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let id = JoltDerivedId::from(RegistersClaimReductionPublic::EqSpartan);
        pin_derived_term(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            self.eq.current_scalar(),
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_field::{Fr, Ring};
    use jolt_poly::Polynomial;
    use jolt_verifier::stages::stage3::registers_claim_reduction::{
        RegistersClaimReduction, RegistersClaimReductionChallenges,
        RegistersClaimReductionInputClaims,
    };
    use jolt_witness::JoltWitnessOracle;

    use super::super::registers_read_write::test_support::{
        assert_kernel_parity, assert_nontrivial, challenge_sequence, structured_fixture,
        TraceFixture,
    };
    use super::{weighted_differences, OptimizedRegistersClaimReduction};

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

    fn run_parity(fixture: TraceFixture, log_t: usize, seed: u64) {
        fixture.with_plane(log_t, |backend| {
            let tau = challenge_sequence(log_t, seed ^ 0x7E7E);
            let relation =
                RegistersClaimReduction::<Fr>::new(TraceDimensions::new(log_t), tau.clone());
            let evaluate = |polynomial: JoltVirtualPolynomial| {
                let table = JoltWitnessOracle::<Fr>::oracle_table(
                    backend,
                    JoltPolynomialId::Virtual(polynomial),
                )
                .unwrap();
                Polynomial::new(table).evaluate(&tau)
            };
            let gamma = Fr::from_u64(0x0DDB_A11C_0FFE_E123);
            let claims = RegistersClaimReductionInputClaims {
                rd_write_value: evaluate(JoltVirtualPolynomial::RdWriteValue),
                rs1_value: evaluate(JoltVirtualPolynomial::Rs1Value),
                rs2_value: evaluate(JoltVirtualPolynomial::Rs2Value),
            };
            let input_claim =
                claims.rd_write_value + gamma * claims.rs1_value + gamma * gamma * claims.rs2_value;
            assert_nontrivial(input_claim);
            let round_challenges = challenge_sequence(log_t, seed);
            assert_kernel_parity(
                &OptimizedRegistersClaimReduction,
                backend,
                &relation,
                &claims,
                &RegistersClaimReductionInputClaims::default(),
                &RegistersClaimReductionChallenges { gamma },
                input_claim,
                &round_challenges,
            );
        });
    }

    #[test]
    fn parity_structured_odd_log_t() {
        run_parity(structured_fixture(8), 3, 101);
    }

    #[test]
    fn parity_structured_even_log_t() {
        run_parity(structured_fixture(16), 4, 103);
    }

    #[test]
    fn parity_minimal_single_round() {
        // log_t = 1: the P·Q phase covers the single round and the dense
        // phase materializes inside `finish_rounds`.
        let mut fixture = TraceFixture::new();
        fixture.op(Some(6), Some(2), Some(3));
        fixture.op(None, Some(6), Some(6));
        run_parity(fixture, 1, 107);
    }

    #[test]
    fn parity_padded_trace() {
        let mut fixture = TraceFixture::new();
        fixture.op(Some(8), Some(1), None);
        fixture.op(Some(9), Some(8), Some(8));
        fixture.op(None, Some(9), Some(8));
        run_parity(fixture, 2, 109);
    }
    #[test]
    fn padding_at_prefix_and_fold_boundaries_matches_reference() {
        for prefix in [1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64] {
            run_parity(structured_fixture(prefix), 6, 113 + prefix as u64);
        }
    }
}
