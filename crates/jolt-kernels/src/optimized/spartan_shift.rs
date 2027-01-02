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
    bind_chunk, fmadd_u64_split, gamma_powers_array, pin_derived_term, pool_workers, scan_chunks,
    BundleStore, RoundChallenges,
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

        Ok(q_rows)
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

impl OptimizedSpartanShift {
    #[doc(hidden)]
    pub fn with_scanner<F: JoltField, S: ShiftScanner<F>>(
        inputs: ProverInputs<'_, F, SpartanShift<F>>,
        scanner: impl FnOnce(usize) -> Result<S, KernelError<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>> {
        let relation = inputs.relation;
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
        let scanner = scanner(cycles)?;
        let gamma_powers: [F; 5] = gamma_powers_array(inputs.challenges.gamma);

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
                bind_chunk(chunk, |a, b| a.bind(b, r), |_, lo, hi| add(lo, hi));
            } else {
                for [lo, hi] in chunk.as_chunks::<2>().0 {
                    add(lo, hi);
                }
            }
            sums.map(|sum| sum.map(Accumulator::reduce))
        };
        let parallel = rows.len() >= 512;
        let sums = scan_chunks(
            rows,
            128,
            parallel,
            bind.is_some(),
            |_, chunk| chunk_sums(chunk),
            || [[F::zero(); 2]; K],
            |a, b| std::array::from_fn(|j| [a[j][0] + b[j][0], a[j][1] + b[j][1]]),
        );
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
    use super::{OptimizedSpartanShift, Row};

    #[test]
    fn coefficients_match_serial_across_row_threshold() {
        for len in [256, 512, 1024] {
            for bind in [None, Some(Fr::from_u64(13))] {
                let mut rows: Vec<_> = (0..len)
                    .map(|x| Row {
                        outer: Fr::from_u64(x * x + 3),
                        product: Fr::from_u64(5 * x + 1),
                        values: [x * x * x, x * x + x].map(Fr::from_u64),
                    })
                    .collect();
                let expected = match bind {
                    None => rows.clone(),
                    Some(r) => rows
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|[lo, hi]| lo.bind(*hi, r))
                        .collect(),
                };
                let mut sums = [[Fr::from_u64(0); 2]; 2];
                for [lo, hi] in expected.as_chunks::<2>().0 {
                    sums[0][0] += lo.outer * lo.values[0];
                    sums[0][1] += (hi.outer - lo.outer) * (hi.values[0] - lo.values[0]);
                    sums[1][0] += lo.product * lo.values[1];
                    sums[1][1] += (hi.product - lo.product) * (hi.values[1] - lo.values[1]);
                }
                let actual = Row::coefficients(&mut rows, bind, |row| {
                    [(row.outer, row.values[0]), (row.product, row.values[1])]
                });
                assert_eq!(actual, sums);
                assert_eq!(rows.len(), expected.len());
                for (row, reference) in rows.iter().zip(expected) {
                    assert_eq!(row.outer, reference.outer);
                    assert_eq!(row.product, reference.product);
                    assert_eq!(row.values, reference.values);
                }
            }
        }
    }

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
                &OptimizedSpartanShift,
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
}
