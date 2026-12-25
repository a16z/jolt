//! The optimized Spartan shift (stage 3) kernel.
//!
//! Byte-parity contract: identical round polynomials and output claims to the
//! reference kernel (`reference/spartan_shift.rs`), which binds seven dense
//! `T`-sized tables (two `eq+1` tables plus the five PC/flag columns) every
//! round.
//!
//! Uses the prefix-suffix decomposition from eprint 2025/611, Appendix A:
//!
//! - **`eq+1` prefix–suffix decomposition** for the first half of the rounds:
//!   `eq+1(r, (y_hi, y_lo)) = P_0(y_lo)·S_0(y_hi) + P_1(y_lo)·S_1(y_hi)`
//!   ([`EqPlusOnePrefixSuffix`]), so each of the two summand terms becomes
//!   two rank-1 `P·Q` pairs with
//!   `Q_b(y_lo) = Σ_{y_hi} S_b(y_hi) · v(y_hi ‖ y_lo)` — four √T-sized pairs
//!   per round instead of seven T-sized tables. Suffix-summing commutes with
//!   prefix partial evaluation, so every `P·Q` round polynomial equals the
//!   dense summand's exactly.
//! - **Value fusion in Q**: the outer term's four columns enter linearly, so
//!   they are γ-combined into one scalar per cycle
//!   (`upc + γ·pc + γ²·is_virtual + γ³·is_first`) during the Q build; the
//!   product term's `γ⁴·(1 − is_noop)` folds into its Q the same way.
//! - **Phase-2 regeneration**: once the prefix is bound, the five columns are
//!   folded by `eq(r_prefix)` straight from the raw trace values into
//!   `2^(remaining)`-sized tables, and each `eq+1` table is its suffix pair
//!   recombined with the bound-prefix evaluations
//!   (`P_0(r_prefix)·S_0[j] + P_1(r_prefix)·S_1[j]`) — the exact partial
//!   binds of the dense tables, recomputed instead of carried.
//! - **Raw `u64` trace values with small-scalar deferred-reduction
//!   accumulation** (u32-split `fmadd_u64`) for the phase-2 PC folds, and
//!   ring-accumulator `fmadd` for the field-by-field `Q` products.

#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::{Mutex, PoisonError};

use jolt_claims::protocols::jolt::{JoltDerivedId, SpartanShiftPublic};
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{EqPlusOnePrefixSuffix, EqPolynomial, UnivariatePoly};
use jolt_riscv::{CircuitFlags, InstructionFlags};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage3::spartan_shift::{SpartanShift, SpartanShiftOutputClaims};
use jolt_witness::witnesses::{InstructionFlag, OpFlag, Pc, UnexpandedPc};
use jolt_witness::{JoltWitnessPlane, WitnessBundle, WitnessError};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::support::{
    fmadd_u64_split, gamma_powers_array, pin_derived_term, pool_workers, BundleStore,
    RoundChallenges,
};
use crate::{
    KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel,
    SumcheckKernelError,
};

/// Per-cycle shift columns as native small scalars: the two PCs plus the
/// three flags the summand references (all at cycle `j`, unshifted — the
/// shift lives in the `eq+1` factors).
#[derive(Clone, Copy, Debug, PartialEq, WitnessBundle)]
struct SpartanShiftRow {
    #[opening(UnexpandedPC)]
    unexpanded_pc: UnexpandedPc,
    #[opening(PC)]
    pc: Pc,
    #[opening(OpFlags(CircuitFlags::VirtualInstruction))]
    is_virtual: OpFlag,
    #[opening(OpFlags(CircuitFlags::IsFirstInSequence))]
    is_first_in_sequence: OpFlag,
    #[opening(InstructionFlags(InstructionFlags::IsNoop))]
    is_noop: InstructionFlag,
}

pub struct OptimizedSpartanShift;

#[cfg(all(feature = "metal", target_os = "macos"))]
type PreparedShift<F> =
    Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>>;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) struct ShiftFolds<F> {
    r_outer: Vec<F>,
    outer: Vec<[F; 8]>,
    noops: Option<Vec<usize>>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F> ShiftFolds<F> {
    pub(crate) const NOOP_LIMIT: usize = 1 << 16;

    pub(crate) fn from_parts(
        r_outer: Vec<F>,
        outer: Vec<[F; 8]>,
        noops: Option<Vec<usize>>,
    ) -> Self {
        Self {
            r_outer,
            outer,
            noops,
        }
    }

    #[cfg(test)]
    pub(crate) fn parts(&self) -> (&[F], &[[F; 8]], Option<&[usize]>) {
        (&self.r_outer, &self.outer, self.noops.as_deref())
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> ShiftFolds<F> {
    fn fused(
        &self,
        gamma_powers: &[F; 5],
        suffix_rows: &[[F; 4]],
        prefix_cycles: usize,
        prefix_vars: usize,
    ) -> Vec<[F; 4]> {
        let width = 1usize << prefix_vars;
        let (full, partial) = (prefix_cycles / width, prefix_cycles % width);
        let full_blocks: [F; 2] = core::array::from_fn(|b| {
            suffix_rows[..full.min(suffix_rows.len())]
                .iter()
                .map(|r| r[2 + b])
                .sum()
        });
        let partial_block = suffix_rows.get(full).copied().unwrap_or([F::zero(); 4]);
        let mut noops = vec![[F::zero(); 2]; width];
        for &cycle in self.noops.iter().flatten() {
            if let Some(suffix) = suffix_rows.get(cycle >> prefix_vars) {
                let sums = &mut noops[cycle & (width - 1)];
                sums[0] += suffix[2];
                sums[1] += suffix[3];
            }
        }
        self.outer
            .iter()
            .zip(noops)
            .enumerate()
            .map(|(x_lo, (outer, noops))| {
                let prod = |b: usize| {
                    full_blocks[b]
                        + if x_lo < partial {
                            partial_block[2 + b]
                        } else {
                            F::zero()
                        }
                        - noops[b]
                };
                let fuse = |b: usize| {
                    outer[b]
                        + gamma_powers[1] * outer[2 + b]
                        + gamma_powers[2] * outer[4 + b]
                        + gamma_powers[3] * outer[6 + b]
                };
                [fuse(0), fuse(1), prod(0), prod(1)]
            })
            .collect()
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) type ShiftDenseFoldFn<F> =
    Box<dyn FnOnce(&[F]) -> Result<Option<[Vec<F>; 5]>, SumcheckKernelError<F>> + Send>;

/// Prefix entries per Q-build block.
const BLOCK: usize = 32;

impl OptimizedSpartanShift {
    /// Peak bytes of the kernel over `2^log_t` cycles, or `None` past
    /// `usize::MAX`, with `P` prefix and `S` suffix entries
    /// ([`EqPlusOnePrefixSuffix::suffix_vars`]). Preparation holds two
    /// decompositions (`4P + 4S`), `4S` suffix entries and `4P` Q entries,
    /// first alongside the Q blocks and then beside the `6P` prefix rows.
    /// The dense transition holds `6P` prefix capacity, `4S` suffix entries,
    /// up to `2P` prefix equality weights, `5S` folds and `7S` dense entries.
    /// Excludes temporaries in polynomial builders and parallel collects.
    pub fn peak_bytes<F: JoltField>(log_t: usize) -> Option<usize> {
        let suffix_vars = EqPlusOnePrefixSuffix::<F>::suffix_vars(log_t);
        let (p, s) = (1usize << (log_t - suffix_vars), 1usize << suffix_vars);
        let blocks = pool_workers().min(p.div_ceil(BLOCK));
        let block_bytes = 2 * size_of::<F::Accumulator>() + 2 * size_of::<F>();
        let scratch = blocks.checked_mul(BLOCK.min(p))?.checked_mul(block_bytes)?;
        let bytes = |p_tables: usize, s_tables: usize| {
            p.checked_mul(p_tables)?
                .checked_add(s.checked_mul(s_tables)?)?
                .checked_mul(size_of::<F>())
        };
        Some(
            bytes(14, 8)?
                .max(bytes(8, 16)?)
                .max(bytes(8, 8)?.checked_add(scratch)?),
        )
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl OptimizedSpartanShift {
    pub(crate) fn folds_later<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        r_outer: &[F],
    ) -> Result<
        impl FnOnce() -> Result<ShiftFolds<F>, KernelError<F>> + Send + 'static,
        KernelError<F>,
    > {
        let cycles = 1usize << r_outer.len();
        let rows = BundleStore::<SpartanShiftRow>::resolve(witness, cycles)?;
        let r_outer = r_outer.to_vec();
        Ok(move || -> Result<ShiftFolds<F>, KernelError<F>> {
            let access = rows.access();
            let prefix_cycles = access.constant_suffix_start(cycles)?;
            let outer_eq = EqPlusOnePrefixSuffix::new(&r_outer);
            let prefix_vars = outer_eq.prefix_0.len().trailing_zeros() as usize;
            let width = 1usize << prefix_vars;
            let live_high = prefix_cycles.div_ceil(width);
            const FOLD_TILE: usize = 128;
            let weights: Vec<[F; 4]> = (0..live_high)
                .map(|x_hi| {
                    let s0 = outer_eq.suffix_0[x_hi];
                    let s1 = outer_eq.suffix_1[x_hi];
                    [s0, s0.mul_pow_2(32), s1, s1.mul_pow_2(32)]
                })
                .collect();
            let tile_len = width
                .div_ceil(pool_workers())
                .next_power_of_two()
                .min(FOLD_TILE);
            let mut outer = vec![[F::zero(); 8]; width];
            let fold_tile = |(tile, output): (usize, &mut [[F; 8]])| -> Result<_, WitnessError> {
                let first = tile * tile_len;
                let mut pc_sums = vec![[F::SmallScalarAccumulator::default(); 4]; output.len()];
                let mut flag_sums = vec![[F::zero(); 4]; output.len()];
                let mut tile_noops: Option<Vec<usize>> = Some(Vec::new());
                for (x_hi, &[s0, s0_shifted, s1, s1_shifted]) in weights.iter().enumerate() {
                    let first_cycle = (x_hi << prefix_vars) + first;
                    let live = prefix_cycles.saturating_sub(first_cycle);
                    for (x_lo, (pcs, flags)) in pc_sums
                        .iter_mut()
                        .zip(&mut flag_sums)
                        .take(live)
                        .enumerate()
                    {
                        let cycle = first_cycle + x_lo;
                        let row = access.row(cycle)?;
                        fmadd_u64_split(&mut pcs[0], s0, s0_shifted, row.unexpanded_pc.0);
                        fmadd_u64_split(&mut pcs[1], s1, s1_shifted, row.unexpanded_pc.0);
                        fmadd_u64_split(&mut pcs[2], s0, s0_shifted, row.pc.0);
                        fmadd_u64_split(&mut pcs[3], s1, s1_shifted, row.pc.0);
                        if row.is_virtual.0 {
                            flags[0] += s0;
                            flags[1] += s1;
                        }
                        if row.is_first_in_sequence.0 {
                            flags[2] += s0;
                            flags[3] += s1;
                        }
                        if row.is_noop.0 {
                            if let Some(list) = &mut tile_noops {
                                list.push(cycle);
                                if list.len() > ShiftFolds::<F>::NOOP_LIMIT {
                                    tile_noops = None;
                                }
                            }
                        }
                    }
                }
                for ((out, pcs), flags) in output.iter_mut().zip(pc_sums).zip(flag_sums) {
                    let [p0, p1, p2, p3] = pcs.map(Accumulator::reduce);
                    *out = [p0, p1, p2, p3, flags[0], flags[1], flags[2], flags[3]];
                }
                Ok(tile_noops)
            };
            #[cfg(feature = "parallel")]
            let tile_noops_list = outer
                .par_chunks_mut(tile_len)
                .enumerate()
                .map(fold_tile)
                .collect::<Result<Vec<_>, WitnessError>>()?;
            #[cfg(not(feature = "parallel"))]
            let tile_noops_list = outer
                .chunks_mut(tile_len)
                .enumerate()
                .map(fold_tile)
                .collect::<Result<Vec<_>, WitnessError>>()?;
            let mut noops: Option<Vec<usize>> = Some(Vec::new());
            for tile in tile_noops_list {
                noops = noops.zip(tile).and_then(|(mut acc, part)| {
                    acc.extend(part);
                    (acc.len() <= ShiftFolds::<F>::NOOP_LIMIT).then_some(acc)
                });
            }
            Ok(ShiftFolds {
                r_outer,
                outer,
                noops,
            })
        })
    }

    pub(crate) fn prepare_later_with_dense_fold<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        inputs: &ProverInputs<'_, F, SpartanShift<F>>,
        early: impl FnOnce() -> Result<Option<ShiftFolds<F>>, KernelError<F>> + Send + 'static,
        dense_fold: Option<ShiftDenseFoldFn<F>>,
    ) -> Result<impl FnOnce() -> PreparedShift<F> + Send + 'static, KernelError<F>> {
        let (log_t, cycles) = Self::domain(inputs.relation)?;
        let r_outer = inputs.relation.product_uniskip_tau_low().to_vec();
        let r_product = inputs.relation.product_remainder_opening_point().to_vec();
        let cpu = CpuShiftScanner::new(witness, cycles)?;
        let gamma = inputs.challenges.gamma;
        Ok(move || {
            let early = early()?.filter(|e| e.r_outer == r_outer && e.noops.is_some());
            Self::kernel(
                log_t,
                &r_outer,
                &r_product,
                gamma,
                PrefoldedShiftScanner {
                    cpu,
                    early: Mutex::new(early),
                    dense_fold: Mutex::new(dense_fold),
                },
            )
        })
    }
}

impl<F: JoltField> PrepareKernel<F, SpartanShift<F>> for OptimizedSpartanShift {
    fn prepare(
        &self,
        _session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, SpartanShift<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>> {
        Self::with_scanner(inputs, |cycles| CpuShiftScanner::new(witness, cycles))
    }
}

#[doc(hidden)]
pub trait ShiftScanner<F: JoltField>: Send + MaybeAllocative + 'static {
    /// One row of outer and product Q pairs per low index.
    fn build_q(
        &self,
        suffix_rows: &[[F; 4]],
        gamma_powers: [F; 5],
    ) -> Result<Vec<[F; 4]>, KernelError<F>>;

    /// One `[unexpanded PC, PC, virtual, first, noop]` row per high index.
    /// The kernel supplies the equality table of `r_prefix` in `eq_prefix`.
    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 5]>, SumcheckKernelError<F>>;
}

#[doc(hidden)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct CpuShiftScanner {
    rows: BundleStore<SpartanShiftRow>,
    cycles: usize,
    prefix_cycles: usize,
}

impl CpuShiftScanner {
    pub fn new<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Self, KernelError<F>> {
        if !cycles.is_power_of_two() {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan shift cycle domain must be a power of two",
            });
        }
        let rows = BundleStore::<SpartanShiftRow>::resolve(witness, cycles)?;
        let access = rows.access();
        let prefix_cycles = access.constant_suffix_start(cycles)?;
        Ok(Self {
            rows,
            cycles,
            prefix_cycles,
        })
    }
}

impl<F: JoltField> ShiftScanner<F> for CpuShiftScanner {
    fn build_q(
        &self,
        suffix_rows: &[[F; 4]],
        gamma_powers: [F; 5],
    ) -> Result<Vec<[F; 4]>, KernelError<F>> {
        self.q_rows(
            suffix_rows,
            gamma_powers,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            None,
        )
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 5]>, SumcheckKernelError<F>> {
        if !eq_prefix.len().is_power_of_two()
            || eq_prefix.len() > self.cycles
            || eq_prefix.len().ilog2() as usize != r_prefix.len()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid Spartan shift prefix length",
            });
        }
        self.fold_rows(r_prefix, eq_prefix).map_err(|_| {
            SumcheckError::MissingEvaluationSource {
                kind: "spartan shift row",
            }
            .into()
        })
    }
}

impl CpuShiftScanner {
    /// The Q rows, scanned from the trace or fused from `early` folds.
    fn q_rows<F: JoltField>(
        &self,
        suffix_rows: &[[F; 4]],
        gamma_powers: [F; 5],
        #[cfg(all(feature = "metal", target_os = "macos"))] early: Option<ShiftFolds<F>>,
    ) -> Result<Vec<[F; 4]>, KernelError<F>> {
        if !suffix_rows.len().is_power_of_two() || suffix_rows.len() > self.cycles {
            return Err(KernelError::InvariantViolation {
                reason: "invalid Spartan shift suffix length",
            });
        }
        let access = self.rows.access();
        let prefix_cycles = self.prefix_cycles;
        let tail = access.row(prefix_cycles.min(self.cycles - 1))?;
        let width = self.cycles / suffix_rows.len();
        let prefix_vars = width.ilog2() as usize;
        let live_high = prefix_cycles.div_ceil(width);
        let partial = prefix_cycles % width;
        let tail_outer = F::from_u64(tail.unexpanded_pc.0)
            + gamma_powers[1] * F::from_u64(tail.pc.0)
            + if tail.is_virtual.0 {
                gamma_powers[2]
            } else {
                F::zero()
            }
            + if tail.is_first_in_sequence.0 {
                gamma_powers[3]
            } else {
                F::zero()
            };

        // A live prefix cuts each strided Q column at one of two high indices.
        let tail_weights: [F; 4] =
            core::array::from_fn(|i| suffix_rows[live_high..].iter().map(|row| row[i]).sum());
        let partial_weights = suffix_rows
            .get(prefix_cycles / width)
            .copied()
            .unwrap_or([F::zero(); 4]);
        let build_q_block =
            |(block_index, q_block): (usize, &mut [[F; 4]])| -> Result<(), WitnessError> {
                let mut outer_folds = vec![[F::Accumulator::default(); 2]; q_block.len()];
                let mut product_folds = vec![[F::zero(); 2]; q_block.len()];
                for (x_hi, suffix) in suffix_rows.iter().take(live_high).enumerate() {
                    let base = x_hi << prefix_vars;
                    let live = prefix_cycles.saturating_sub(base + block_index * BLOCK);
                    for (i, (outer_fold, product_fold)) in outer_folds
                        .iter_mut()
                        .zip(product_folds.iter_mut())
                        .take(live)
                        .enumerate()
                    {
                        let x_lo = block_index * BLOCK + i;
                        let row = access.row(base + x_lo)?;
                        let mut v = F::from_u64(row.unexpanded_pc.0)
                            + gamma_powers[1] * F::from_u64(row.pc.0);
                        if row.is_virtual.0 {
                            v += gamma_powers[2];
                        }
                        if row.is_first_in_sequence.0 {
                            v += gamma_powers[3];
                        }
                        outer_fold[0].fmadd(v, suffix[0]);
                        outer_fold[1].fmadd(v, suffix[1]);
                        if !row.is_noop.0 {
                            product_fold[0] += suffix[2];
                            product_fold[1] += suffix[3];
                        }
                    }
                }
                for (i, (q, (outer_fold, product_fold))) in q_block
                    .iter_mut()
                    .zip(outer_folds.into_iter().zip(product_folds))
                    .enumerate()
                {
                    let x_lo = block_index * BLOCK + i;
                    let weights: [F; 4] = core::array::from_fn(|i| {
                        tail_weights[i]
                            + if partial != 0 && x_lo >= partial {
                                partial_weights[i]
                            } else {
                                F::zero()
                            }
                    });
                    q[0] = outer_fold[0].reduce() + weights[0] * tail_outer;
                    q[1] = outer_fold[1].reduce() + weights[1] * tail_outer;
                    q[2] = gamma_powers[4]
                        * (product_fold[0]
                            + if tail.is_noop.0 {
                                F::zero()
                            } else {
                                weights[2]
                            });
                    q[3] = gamma_powers[4]
                        * (product_fold[1]
                            + if tail.is_noop.0 {
                                F::zero()
                            } else {
                                weights[3]
                            });
                }
                Ok(())
            };
        let mut q_rows = vec![[F::zero(); 4]; 1 << prefix_vars];
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(early) = early {
            let folds = early.fused(&gamma_powers, suffix_rows, prefix_cycles, prefix_vars);
            for (x_lo, (q, fold)) in q_rows.iter_mut().zip(folds).enumerate() {
                let weights: [F; 4] = core::array::from_fn(|i| {
                    tail_weights[i]
                        + if partial != 0 && x_lo >= partial {
                            partial_weights[i]
                        } else {
                            F::zero()
                        }
                });
                let prod_tail = |w: F| if tail.is_noop.0 { F::zero() } else { w };
                q[0] = fold[0] + weights[0] * tail_outer;
                q[1] = fold[1] + weights[1] * tail_outer;
                q[2] = gamma_powers[4] * (fold[2] + prod_tail(weights[2]));
                q[3] = gamma_powers[4] * (fold[3] + prod_tail(weights[3]));
            }
        } else {
            #[cfg(feature = "parallel")]
            q_rows
                .par_chunks_mut(BLOCK)
                .enumerate()
                .try_for_each(build_q_block)?;
            #[cfg(not(feature = "parallel"))]
            q_rows
                .chunks_mut(BLOCK)
                .enumerate()
                .try_for_each(build_q_block)?;
        }
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        {
            #[cfg(feature = "parallel")]
            q_rows
                .par_chunks_mut(BLOCK)
                .enumerate()
                .try_for_each(build_q_block)?;
            #[cfg(not(feature = "parallel"))]
            q_rows
                .chunks_mut(BLOCK)
                .enumerate()
                .try_for_each(build_q_block)?;
        }

        Ok(q_rows)
    }

    fn fold_rows<F: JoltField>(
        &self,
        r_prefix: &[F],
        eq_prefix: &[F],
    ) -> Result<Vec<[F; 5]>, WitnessError> {
        let eq_prefix_shifted: Vec<F> = eq_prefix.iter().map(|eq| eq.mul_pow_2(32)).collect();
        let chunk = eq_prefix.len();
        let remaining = self.cycles / chunk;
        let access = self.rows.access();
        let tail_row = access.row(self.prefix_cycles.min(self.cycles - 1))?;
        let tail = [
            F::from_u64(tail_row.unexpanded_pc.0),
            F::from_u64(tail_row.pc.0),
            F::from_u64(u64::from(tail_row.is_virtual.0)),
            F::from_u64(u64::from(tail_row.is_first_in_sequence.0)),
            F::from_u64(u64::from(tail_row.is_noop.0)),
        ];
        let boundary_mass = EqPolynomial::<F>::suffix_sum(r_prefix, self.prefix_cycles % chunk);

        let fold_chunk = |chunk_index: usize| -> Result<[F; 5], WitnessError> {
            let base = chunk_index * chunk;
            let live = self.prefix_cycles.saturating_sub(base).min(chunk);
            if live == 0 {
                return Ok(tail);
            }
            let mut pc_folds = [F::SmallScalarAccumulator::default(); 2];
            let mut flag_folds = [F::zero(); 3];
            for (offset, (&eq, &eq_shifted)) in eq_prefix[..live]
                .iter()
                .zip(&eq_prefix_shifted[..live])
                .enumerate()
            {
                let row = access.row(base + offset)?;
                fmadd_u64_split(&mut pc_folds[0], eq, eq_shifted, row.unexpanded_pc.0);
                fmadd_u64_split(&mut pc_folds[1], eq, eq_shifted, row.pc.0);
                if row.is_virtual.0 {
                    flag_folds[0] += eq;
                }
                if row.is_first_in_sequence.0 {
                    flag_folds[1] += eq;
                }
                if row.is_noop.0 {
                    flag_folds[2] += eq;
                }
            }
            let mut values = [
                pc_folds[0].reduce(),
                pc_folds[1].reduce(),
                flag_folds[0],
                flag_folds[1],
                flag_folds[2],
            ];
            if live < chunk {
                for (value, tail) in values.iter_mut().zip(tail) {
                    *value += boundary_mass * tail;
                }
            }
            Ok(values)
        };
        #[cfg(feature = "parallel")]
        let folds: Vec<[F; 5]> = (0..remaining)
            .into_par_iter()
            .map(fold_chunk)
            .collect::<Result<_, _>>()?;
        #[cfg(not(feature = "parallel"))]
        let folds: Vec<[F; 5]> = (0..remaining).map(fold_chunk).collect::<Result<_, _>>()?;

        Ok(folds)
    }
}

/// The CPU scanner behind stage 3's Metal prefolds: Q rows fused from early
/// folds and a device dense fold, each used once and each falling back to the
/// trace scan.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct PrefoldedShiftScanner<F: JoltField> {
    cpu: CpuShiftScanner,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    early: Mutex<Option<ShiftFolds<F>>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    dense_fold: Mutex<Option<ShiftDenseFoldFn<F>>>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl<F: JoltField> ShiftScanner<F> for PrefoldedShiftScanner<F> {
    fn build_q(
        &self,
        suffix_rows: &[[F; 4]],
        gamma_powers: [F; 5],
    ) -> Result<Vec<[F; 4]>, KernelError<F>> {
        let early = self
            .early
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        self.cpu.q_rows(suffix_rows, gamma_powers, early)
    }

    fn fold(&self, r_prefix: &[F], eq_prefix: &[F]) -> Result<Vec<[F; 5]>, SumcheckKernelError<F>> {
        let dense_fold = self
            .dense_fold
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(fold) = dense_fold {
            if let Some([unexpanded_pc, pc, is_virtual, is_first_in_sequence, is_noop]) =
                fold(r_prefix)?
            {
                return Ok(unexpanded_pc
                    .into_iter()
                    .zip(pc)
                    .zip(is_virtual)
                    .zip(is_first_in_sequence)
                    .zip(is_noop)
                    .map(|((((unexpanded_pc, pc), is_virtual), first), is_noop)| {
                        [unexpanded_pc, pc, is_virtual, first, is_noop]
                    })
                    .collect());
            }
        }
        self.cpu.fold(r_prefix, eq_prefix)
    }
}

impl OptimizedSpartanShift {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: ShiftScanner<F>>(
        inputs: ProverInputs<'_, F, SpartanShift<F>>,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>> {
        let relation = inputs.relation;
        let (log_t, cycles) = Self::domain(relation)?;
        Self::kernel(
            log_t,
            relation.product_uniskip_tau_low(),
            relation.product_remainder_opening_point(),
            inputs.challenges.gamma,
            scanner(cycles)?,
        )
    }

    /// The relation's round count and the size of its cycle domain.
    fn domain<F: JoltField>(relation: &SpartanShift<F>) -> Result<(usize, usize), KernelError<F>> {
        let log_t = relation.rounds();
        if log_t == 0 {
            return Err(KernelError::Unsupported {
                reason: "optimized Spartan shift requires at least one cycle round",
            });
        }
        let r_outer: &[F] = relation.product_uniskip_tau_low();
        let r_product: &[F] = relation.product_remainder_opening_point();
        if r_outer.len() != log_t || r_product.len() != log_t {
            return Err(KernelError::InvariantViolation {
                reason: "Spartan shift eq+1 point has the wrong variable count",
            });
        }
        let cycles = 1usize
            .checked_shl(log_t as u32)
            .ok_or(KernelError::InvalidGeometry {
                reason: "Spartan shift cycle domain overflows usize".into(),
            })?;
        Ok((log_t, cycles))
    }

    /// `r_outer`, `r_product` and `scanner` cover one [`Self::domain`]-checked
    /// cycle domain.
    fn kernel<F: JoltField, S: ShiftScanner<F>>(
        log_t: usize,
        r_outer: &[F],
        r_product: &[F],
        gamma: F,
        scanner: S,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>> {
        let gamma_powers: [F; 5] = gamma_powers_array(gamma);

        #[cfg(feature = "parallel")]
        let (outer, product) = rayon::join(
            || EqPlusOnePrefixSuffix::new(r_outer),
            || EqPlusOnePrefixSuffix::new(r_product),
        );
        #[cfg(not(feature = "parallel"))]
        let (outer, product) = (
            EqPlusOnePrefixSuffix::new(r_outer),
            EqPlusOnePrefixSuffix::new(r_product),
        );
        let suffix: Vec<[F; 4]> = (0..outer.suffix_0.len())
            .map(|i| {
                [
                    outer.suffix_0[i],
                    outer.suffix_1[i],
                    product.suffix_0[i],
                    product.suffix_1[i],
                ]
            })
            .collect();
        let q = scanner.build_q(&suffix, gamma_powers)?;
        if q.len() != outer.prefix_0.len() {
            return Err(KernelError::InvariantViolation {
                reason: "wrong Spartan shift Q length",
            });
        }
        let carry = [outer.prefix_1[0], product.prefix_1[0]];
        let rows = outer
            .prefix_0
            .into_iter()
            .zip(product.prefix_0)
            .zip(q)
            .map(|((outer, product), values)| Row {
                outer,
                product,
                values,
            })
            .collect();
        Ok(Box::new(ShiftKernel {
            log_t,
            gamma_powers,
            phase: Phase::PrefixSuffix {
                rows,
                carry,
                suffix,
                scanner,
            },
            challenges: RoundChallenges::new(log_t),
        }))
    }
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Row<F, const N: usize> {
    outer: F,
    product: F,
    values: [F; N],
}

impl<F: JoltField, const N: usize> Row<F, N> {
    #[inline]
    fn bind(self, high: Self, r: F) -> Self {
        Self {
            outer: r.mul_add(high.outer - self.outer, self.outer),
            product: r.mul_add(high.product - self.product, self.product),
            values: std::array::from_fn(|i| {
                r.mul_add(high.values[i] - self.values[i], self.values[i])
            }),
        }
    }

    /// The constant and quadratic coefficients of a product of two lines
    /// are `p(0)q(0)` and `Δp·Δq`. Fuse a pending bind with that dot product.
    fn coefficients<const K: usize>(
        rows: &mut Vec<Self>,
        bind: Option<F>,
        terms: impl Fn(&Self) -> [(F, F); K] + Sync,
    ) -> [[F; 2]; K] {
        let chunk_sums = |chunk: &mut [Self]| {
            let mut sums = [[F::Accumulator::default(); 2]; K];
            let mut add = |lo: &Self, hi: &Self| {
                for (sum, ((p, q), (u, v))) in
                    sums.iter_mut().zip(terms(lo).into_iter().zip(terms(hi)))
                {
                    sum[0].fmadd(p, q);
                    sum[1].fmadd(u - p, v - q);
                }
            };
            if let Some(r) = bind {
                for i in 0..chunk.len() / 4 {
                    let [a, b, c, d] = chunk.as_chunks::<4>().0[i];
                    let lo = a.bind(b, r);
                    let hi = c.bind(d, r);
                    add(&lo, &hi);
                    chunk[2 * i] = lo;
                    chunk[2 * i + 1] = hi;
                }
            } else {
                for [lo, hi] in chunk.as_chunks::<2>().0 {
                    add(lo, hi);
                }
            }
            sums.map(|sum| sum.map(Accumulator::reduce))
        };
        #[cfg(feature = "parallel")]
        let sums = if rows.len() >= 512 {
            const CHUNK: usize = 128;
            let sums = rows.par_chunks_exact_mut(CHUNK).map(chunk_sums).reduce(
                || [[F::zero(); 2]; K],
                |a, b| std::array::from_fn(|j| [a[j][0] + b[j][0], a[j][1] + b[j][1]]),
            );
            if bind.is_some() {
                // Each power-of-two chunk holds bound rows in its first half.
                for start in (CHUNK..rows.len()).step_by(CHUNK) {
                    rows.copy_within(start..start + CHUNK / 2, start / 2);
                }
            }
            sums
        } else {
            chunk_sums(rows)
        };
        #[cfg(not(feature = "parallel"))]
        let sums = chunk_sums(rows);
        if bind.is_some() {
            rows.truncate(rows.len() / 2);
        }
        sums
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Phase<F, S> {
    PrefixSuffix {
        rows: Vec<Row<F, 4>>,
        // P₁ is supported only at index zero even after partial binding.
        carry: [F; 2],
        suffix: Vec<[F; 4]>,
        scanner: S,
    },
    Dense(Vec<Row<F, 5>>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ShiftKernel<F: JoltField, S> {
    log_t: usize,
    gamma_powers: [F; 5],
    phase: Phase<F, S>,
    challenges: RoundChallenges<F>,
}

impl<F: JoltField, S: ShiftScanner<F>> ShiftKernel<F, S> {
    fn advance(&mut self, r: F) -> Result<Option<F>, SumcheckKernelError<F>> {
        self.challenges.push(r);
        let Phase::PrefixSuffix {
            rows,
            carry,
            suffix,
            scanner,
        } = &mut self.phase
        else {
            return Ok(Some(r));
        };
        for p in carry.iter_mut() {
            *p *= F::one() - r;
        }
        if rows.len() != 2 {
            return Ok(Some(r));
        }
        let prefix = rows[0].bind(rows[1], r);
        let r_prefix: Vec<F> = self.challenges.as_slice().iter().rev().copied().collect();
        let eq_prefix = EqPolynomial::<F>::evals(&r_prefix, None);
        let folds = scanner.fold(&r_prefix, &eq_prefix)?;
        if folds.len() != suffix.len() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "wrong Spartan shift fold length",
            });
        }
        let recombine = |(&[s0, s1, t0, t1], &values): (&[F; 4], &[F; 5])| Row {
            outer: prefix.outer.mul_add(s0, carry[0] * s1),
            product: prefix.product.mul_add(t0, carry[1] * t1),
            values,
        };
        #[cfg(feature = "parallel")]
        let rows = suffix
            .par_iter()
            .zip_eq(&folds)
            .with_min_len(128)
            .map(recombine)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let rows = suffix.iter().zip(&folds).map(recombine).collect();
        self.phase = Phase::Dense(rows);
        Ok(None)
    }

    fn final_row(&self) -> Result<&Row<F, 5>, SumcheckKernelError<F>> {
        self.challenges.require_complete()?;
        let Phase::Dense(rows) = &self.phase else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "Spartan shift must finish in the dense phase",
            });
        };
        Ok(&rows[0])
    }
}

impl<F: JoltField, S: ShiftScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ShiftKernel<F, S>
{
    fn num_rounds(&self) -> usize {
        self.log_t
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let bind = match bind {
            Some(r) => self.advance(r)?,
            None => None,
        };
        let [a, c] = match &mut self.phase {
            Phase::PrefixSuffix { rows, carry, .. } => {
                let [outer, product] = Row::coefficients(rows, bind, |row| {
                    [(row.outer, row.values[0]), (row.product, row.values[2])]
                });
                let mut a = outer[0] + product[0];
                let mut c = outer[1] + product[1];
                for (p, j) in carry.iter().zip([1, 3]) {
                    let q = rows[0].values[j];
                    a += *p * q;
                    c += *p * (q - rows[1].values[j]);
                }
                [a, c]
            }
            Phase::Dense(rows) => {
                let sums = Row::coefficients(rows, bind, |row| {
                    let [upc, pc, virt, first, noop] = row.values;
                    [
                        (row.outer, upc),
                        (row.outer, pc),
                        (row.outer, virt),
                        (row.outer, first),
                        (row.product, F::one() - noop),
                    ]
                });
                let mut total = sums[0];
                for (power, sum) in self.gamma_powers.iter().zip(sums).skip(1) {
                    total[0] += *power * sum[0];
                    total[1] += *power * sum[1];
                }
                total
            }
        };
        Ok(UnivariatePoly::new(vec![a, previous_claim - a - a - c, c]))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if let Some(r) = self.advance(bind)? {
            let Phase::Dense(rows) = &mut self.phase else {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "Spartan shift must finish in the dense phase",
                });
            };
            rows[0] = rows[0].bind(rows[1], r);
            rows.truncate(1);
        }
        Ok(())
    }
}

impl<F: JoltField, S: ShiftScanner<F>> SumcheckKernel<F> for ShiftKernel<F, S> {
    type Relation = SpartanShift<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SpartanShiftOutputClaims<F>, SumcheckKernelError<F>> {
        let [unexpanded_pc, pc, is_virtual, is_first_in_sequence, is_noop] =
            self.final_row()?.values;
        Ok(SpartanShiftOutputClaims {
            unexpanded_pc,
            pc,
            is_virtual,
            is_first_in_sequence,
            is_noop,
        })
    }

    /// Pin the regenerated `eq+1` tables to the verifier's scalar path: their
    /// fully bound values must equal `derive_output_term` at the bound point.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        let row = self.final_row()?;
        for (public, got) in [
            (SpartanShiftPublic::EqPlusOneOuter, row.outer),
            (SpartanShiftPublic::EqPlusOneProduct, row.product),
        ] {
            pin_derived_term(
                relation,
                JoltDerivedId::from(public),
                input_points,
                output_points,
                challenges,
                got,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::{JoltOneHotConfig, JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_field::{Fr, Ring};
    use jolt_poly::EqPlusOnePolynomial;
    use jolt_program::execution::{JoltProgram, TraceData, TraceOutput};
    use jolt_program::preprocess::{
        BytecodePreprocessing, JoltProgramPreprocessing, RAMPreprocessing,
    };
    use jolt_riscv::{
        CircuitFlags, InstructionFlags, JoltInstructionKind, JoltInstructionRow,
        NormalizedOperands, RV64IMAC_JOLT,
    };
    use jolt_riscv::{JoltTraceRow as TraceRow, RamAccess, RegisterState};
    use jolt_verifier::stages::stage3::spartan_shift::{
        SpartanShift, SpartanShiftChallenges, SpartanShiftInputClaims,
    };
    use jolt_witness::{
        JoltVmWitnessConfig, JoltVmWitnessInputs, JoltWitnessOracle, JoltWitnessPlane, TraceBackend,
    };

    use super::super::registers_read_write::test_support::{
        assert_kernel_parity, assert_nontrivial, challenge_sequence,
    };
    use super::OptimizedSpartanShift;
    use crate::PrepareKernel;

    fn instruction(
        address: usize,
        virtual_sequence_remaining: Option<u16>,
        first: bool,
    ) -> JoltInstructionRow {
        JoltInstructionRow {
            instruction_kind: JoltInstructionKind::ADDI,
            address,
            operands: NormalizedOperands {
                rd: Some(1),
                rs1: Some(2),
                rs2: None,
                imm: 3,
            },
            virtual_sequence_remaining,
            is_first_in_sequence: first,
            is_compressed: false,
        }
    }

    fn with_shift_plane<R>(
        log_t: usize,
        real_rows: usize,
        f: impl FnOnce(&TraceBackend) -> R,
    ) -> R {
        let plain_a = instruction(0x8000_0000, None, false);
        let virtual_first = instruction(0x8000_0004, Some(1), true);
        let virtual_last = instruction(0x8000_0004, Some(0), false);
        let plain_b = instruction(0x8000_0008, None, false);
        let noop = JoltInstructionRow {
            instruction_kind: JoltInstructionKind::NoOp,
            ..plain_a
        };
        let bytecode = vec![plain_a, virtual_first, virtual_last, plain_b];

        let script = [plain_a, virtual_first, virtual_last, noop, plain_b, plain_a];

        use std::sync::Arc;
        let preprocessing = Arc::new(JoltProgramPreprocessing {
            bytecode: BytecodePreprocessing::preprocess(
                bytecode,
                plain_a.address as u64,
                RV64IMAC_JOLT,
            )
            .unwrap(),
            ram: RAMPreprocessing::default(),
            memory_layout: Default::default(),
            max_padded_trace_length: 1 << log_t,
        });
        let rows: Vec<TraceRow> = script
            .iter()
            .cycle()
            .take(real_rows)
            .map(|&instruction| {
                TraceRow::new(
                    instruction,
                    RegisterState::default(),
                    RamAccess::NoOp,
                    preprocessing
                        .bytecode
                        .get_pc(&instruction)
                        .unwrap()
                        .try_into()
                        .unwrap(),
                )
                .unwrap()
            })
            .collect();
        let program = Arc::new(JoltProgram::default());
        let config = JoltVmWitnessConfig::new(
            log_t,
            64,
            JoltOneHotConfig {
                log_k_chunk: 4,
                lookups_ra_virtual_log_k_chunk: 16,
            },
        );
        let inputs = JoltVmWitnessInputs::new(
            &program,
            &preprocessing,
            TraceOutput::new(TraceData::new(rows), Default::default(), None, None),
        );
        let backend = TraceBackend::new(config, inputs);
        f(&backend)
    }

    fn run_parity(log_t: usize, seed: u64, prefix: Option<usize>) {
        run_parity_with(&OptimizedSpartanShift, log_t, seed, prefix);
    }

    fn run_parity_with(
        slot: &dyn PrepareKernel<Fr, SpartanShift<Fr>>,
        log_t: usize,
        seed: u64,
        prefix: Option<usize>,
    ) {
        let real_rows = prefix.unwrap_or(if log_t == 1 {
            2
        } else {
            ((1 << log_t) - 1).min(6)
        });
        with_shift_plane(log_t, real_rows, |backend| {
            let r_outer = challenge_sequence(log_t, seed ^ 0x07E5);
            let r_product = challenge_sequence(log_t, seed ^ 0xFACE);
            let gamma = Fr::from_u64(0x5EED_0F0F_1234_5678);
            let relation = SpartanShift::<Fr>::new(
                TraceDimensions::new(log_t),
                r_outer.clone(),
                r_product.clone(),
            );

            let table = |polynomial: JoltVirtualPolynomial| -> Vec<Fr> {
                JoltWitnessOracle::<Fr>::oracle_table(
                    backend,
                    JoltPolynomialId::Virtual(polynomial),
                )
                .unwrap()
            };
            let unexpanded_pc = table(JoltVirtualPolynomial::UnexpandedPC);
            let pc = table(JoltVirtualPolynomial::PC);
            let is_virtual = table(JoltVirtualPolynomial::OpFlags(
                CircuitFlags::VirtualInstruction,
            ));
            let is_first = table(JoltVirtualPolynomial::OpFlags(
                CircuitFlags::IsFirstInSequence,
            ));
            let is_noop = table(JoltVirtualPolynomial::InstructionFlags(
                InstructionFlags::IsNoop,
            ));

            let eq1_outer = EqPlusOnePolynomial::evals(&r_outer, None).1;
            let eq1_product = EqPlusOnePolynomial::evals(&r_product, None).1;
            let gamma_2 = gamma * gamma;
            let gamma_3 = gamma_2 * gamma;
            let gamma_4 = gamma_3 * gamma;
            let input_claim: Fr = (0..1usize << log_t)
                .map(|j| {
                    eq1_outer[j]
                        * (unexpanded_pc[j]
                            + gamma * pc[j]
                            + gamma_2 * is_virtual[j]
                            + gamma_3 * is_first[j])
                        + gamma_4 * eq1_product[j] * (Fr::from_u64(1) - is_noop[j])
                })
                .sum();
            if real_rows > 1 {
                assert_nontrivial(input_claim);
            }

            let round_challenges = challenge_sequence(log_t, seed);
            assert_kernel_parity(
                slot,
                backend as &dyn JoltWitnessPlane<Fr>,
                &relation,
                &SpartanShiftInputClaims::default(),
                &SpartanShiftInputClaims::<Vec<Fr>>::default(),
                &SpartanShiftChallenges { gamma },
                input_claim,
                &round_challenges,
            );
        });
    }

    #[test]
    fn parity_even_log_t() {
        run_parity(4, 211, None);
    }

    #[test]
    fn parity_odd_log_t() {
        run_parity(3, 223, None);
    }

    #[test]
    fn parity_deep_phase2() {
        run_parity(5, 227, None);
    }

    #[test]
    fn parity_minimal_single_round() {
        run_parity(1, 229, None);
    }
    #[test]
    fn padding_at_prefix_and_fold_boundaries_matches_reference() {
        for prefix in [0, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64] {
            run_parity(6, 233 + prefix as u64, Some(prefix));
        }
    }

    /// The seam the Metal backend prepares through, fed from the host: Q rows
    /// fused from early folds and a dense fold handed back by column.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    mod prefolded {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        use jolt_field::Fr;
        use jolt_poly::EqPolynomial;
        use jolt_verifier::stages::relations::ConcreteSumcheck;
        use jolt_verifier::stages::stage3::spartan_shift::SpartanShift;
        use jolt_witness::JoltWitnessPlane;

        use super::super::{
            CpuShiftScanner, OptimizedSpartanShift, ShiftDenseFoldFn, ShiftScanner,
        };
        use super::run_parity_with;
        use crate::{KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

        #[derive(Default)]
        struct Prefolded {
            dense_folded: Arc<AtomicBool>,
        }

        impl PrepareKernel<Fr, SpartanShift<Fr>> for Prefolded {
            fn prepare(
                &self,
                _session: &mut ProofSession,
                witness: &dyn JoltWitnessPlane<Fr>,
                inputs: ProverInputs<'_, Fr, SpartanShift<Fr>>,
            ) -> Result<Box<dyn SumcheckKernel<Fr, Relation = SpartanShift<Fr>>>, KernelError<Fr>>
            {
                let relation = inputs.relation;
                let early = OptimizedSpartanShift::folds_later(
                    witness,
                    relation.product_uniskip_tau_low(),
                )?()?;
                assert!(early.parts().2.is_some(), "the fixture's no-op list fits");
                let scanner = CpuShiftScanner::new(witness, 1 << relation.rounds())?;
                let dense_folded = Arc::clone(&self.dense_folded);
                let dense_fold: ShiftDenseFoldFn<Fr> = Box::new(move |r_prefix| {
                    let folds = scanner.fold(r_prefix, &EqPolynomial::evals(r_prefix, None))?;
                    dense_folded.store(true, Ordering::Relaxed);
                    Ok(Some(std::array::from_fn(|column| {
                        folds.iter().map(|fold| fold[column]).collect()
                    })))
                });
                OptimizedSpartanShift::prepare_later_with_dense_fold(
                    witness,
                    &inputs,
                    move || Ok(Some(early)),
                    Some(dense_fold),
                )?()
            }
        }

        #[test]
        fn host_prefolds_match_reference() {
            for (log_t, prefix) in [
                (1, None),
                (5, None),
                (6, Some(0)),
                (6, Some(17)),
                (6, Some(64)),
            ] {
                let slot = Prefolded::default();
                run_parity_with(&slot, log_t, 239 + log_t as u64, prefix);
                assert!(slot.dense_folded.load(Ordering::Relaxed));
            }
        }
    }
}
