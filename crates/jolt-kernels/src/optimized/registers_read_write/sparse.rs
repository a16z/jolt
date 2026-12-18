use jolt_field::{Accumulator, JoltField};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::rows::CollectRegisterEntries;
use super::RegisterGroup;
use crate::optimized::prefix_product::PrefixColumn;
use crate::optimized::support::{bound_pair, map_indices, mul_0_optimized, pool_workers};

/// Values a coefficient LUT may hold: it squares only while the square fits.
const MAX_LUT_VALUES: usize = 1 << 16;

/// Read LUT seed values, one per `ra` code: `[0, γ, γ², γ + γ²]`.
const READ_SEED_VALUES: usize = 4;

/// Write LUT seed values, one per `wa` code: `[0, 1]`.
const WRITE_SEED_VALUES: usize = 2;

/// Values of a LUT seeded with `seed` values after `binds` binds.
const fn lut_len(seed: usize, binds: u32) -> usize {
    seed.pow(1 << binds)
}

// Square-root bound: squaring the saturated length 2^16 overflows a 32-bit usize.
const fn lut_saturated(values: usize) -> bool {
    values > MAX_LUT_VALUES.isqrt()
}

// `CycleState::peak_bytes` prices this schedule: the third bind still squares
// both LUTs in place, and the fourth replaces the indexed generation.
const _: () = assert!(
    !lut_saturated(lut_len(READ_SEED_VALUES, 2))
        && !lut_saturated(lut_len(WRITE_SEED_VALUES, 2))
        && (lut_saturated(lut_len(READ_SEED_VALUES, 3))
            || lut_saturated(lut_len(WRITE_SEED_VALUES, 3)))
);

/// Bound one-hot coefficient values indexed by `u16`. Each bind squares the
/// table: `(a ≪ bits) | b` maps to `b + r·(a − b)`.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct CoeffLut<F> {
    /// Power-of-two table with zero fixed at index 0.
    pub(super) values: Vec<F>,
}

impl<F: JoltField> CoeffLut<F> {
    pub(super) fn new(values: Vec<F>) -> Self {
        debug_assert!(values.len().is_power_of_two());
        debug_assert_eq!(values[0], F::zero());
        Self { values }
    }

    fn bits(&self) -> u32 {
        self.values.len().trailing_zeros()
    }

    pub(super) fn saturated(&self) -> bool {
        lut_saturated(self.values.len())
    }

    pub(super) fn bind(&mut self, r: F) {
        debug_assert!(!self.saturated());
        let n = self.values.len();
        let old = &self.values;
        let square = |index: usize| {
            let a = old[index / n];
            let b = old[index % n];
            b + r * (a - b)
        };
        #[cfg(feature = "parallel")]
        let next: Vec<F> = (0..n * n).into_par_iter().map(square).collect();
        #[cfg(not(feature = "parallel"))]
        let next: Vec<F> = (0..n * n).map(square).collect();
        self.values = next;
    }
}

#[inline(always)]
fn mul_01_optimized<F: JoltField>(left: F, right: F) -> F {
    if left.is_zero() || right.is_zero() {
        F::zero()
    } else if left.is_one() {
        right
    } else if right.is_one() {
        left
    } else {
        left * right
    }
}

pub(super) trait OneHotCoeff<F: JoltField>: Copy + Send + Sync + 'static {
    /// Bind a vertically adjacent pair with `r`; a missing side is an
    /// implicit zero coefficient.
    fn bind(even: Option<Self>, odd: Option<Self>, r: F, lut: &CoeffLut<F>) -> Self;

    /// The pair's `[value at t = 0, slope]` sumcheck evaluations.
    fn eval_pair(even: Option<Self>, odd: Option<Self>, lut: &CoeffLut<F>) -> [F; 2];

    fn value(self, lut: &CoeffLut<F>) -> F;
}

impl<F: JoltField> OneHotCoeff<F> for F {
    #[inline]
    fn bind(even: Option<Self>, odd: Option<Self>, r: F, _lut: &CoeffLut<F>) -> Self {
        match (even, odd) {
            (Some(even), Some(odd)) => even + mul_0_optimized(r, odd - even),
            (Some(even), None) => mul_01_optimized(F::one() - r, even),
            (None, Some(odd)) => mul_01_optimized(r, odd),
            (None, None) => unreachable!("merge visits only represented cells"),
        }
    }

    #[inline]
    fn eval_pair(even: Option<Self>, odd: Option<Self>, _lut: &CoeffLut<F>) -> [F; 2] {
        match (even, odd) {
            (Some(even), Some(odd)) => [even, odd - even],
            (Some(even), None) => [even, -even],
            (None, Some(odd)) => [F::zero(), odd],
            (None, None) => unreachable!("merge visits only represented cells"),
        }
    }

    #[inline]
    fn value(self, _lut: &CoeffLut<F>) -> F {
        self
    }
}

/// Newtype avoids overlap with the blanket field-value implementation.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct LutIndex(pub(super) u16);

impl<F: JoltField> OneHotCoeff<F> for LutIndex {
    #[inline]
    fn bind(even: Option<Self>, odd: Option<Self>, _r: F, lut: &CoeffLut<F>) -> Self {
        let bits = lut.bits();
        debug_assert!(bits <= 8, "coefficient LUT bound past u16 saturation");
        match (even, odd) {
            (Some(even), Some(odd)) => Self((odd.0 << bits) | even.0),
            (Some(even), None) => even,
            (None, Some(odd)) => Self(odd.0 << bits),
            (None, None) => unreachable!("merge visits only represented cells"),
        }
    }

    #[inline]
    fn eval_pair(even: Option<Self>, odd: Option<Self>, lut: &CoeffLut<F>) -> [F; 2] {
        match (even, odd) {
            (Some(even), Some(odd)) => {
                let even = lut.values[even.0 as usize];
                [even, lut.values[odd.0 as usize] - even]
            }
            (Some(even), None) => {
                let even = lut.values[even.0 as usize];
                [even, -even]
            }
            (None, Some(odd)) => [F::zero(), lut.values[odd.0 as usize]],
            (None, None) => unreachable!("merge visits only represented cells"),
        }
    }

    #[inline]
    fn value(self, lut: &CoeffLut<F>) -> F {
        lut.values[self.0 as usize]
    }
}

pub(crate) mod layout;
pub(crate) mod ops;
mod stream;

use layout::{
    load_indexed, merge_bind, split_pair_group, Cell, IndexedMeta, MatrixEntry, SparseEntry,
};
pub(super) use layout::{SeedEntry, MAX_ENTRIES_PER_CYCLE};
use ops::{
    bind_indexed_in_place_soa, bind_indexed_to_direct, bind_seed_entries_fused,
    bind_sparse_entries_in_place, block_count, sparse_quadratic, sparse_quadratic_fused,
    sparse_quadratic_soa, FUSED_SCRATCH_LEN, IN_PLACE_SCRATCH_LEN,
};
pub(super) use stream::StreamedCycleState;
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum CyclePhase<F: JoltField> {
    Seed {
        entries: Vec<SeedEntry>,
        ra_lut: CoeffLut<F>,
        wa_lut: CoeffLut<F>,
        rd_inc: Vec<i128>,
    },
    SeedBound {
        entries: Vec<SeedEntry>,
        seed_ra_lut: CoeffLut<F>,
        seed_wa_lut: CoeffLut<F>,
        ra_lut: CoeffLut<F>,
        wa_lut: CoeffLut<F>,
        #[cfg_attr(feature = "allocative", allocative(skip))]
        r1: F,
        rd_inc: Vec<i128>,
    },
    Indexed {
        vals: Vec<F>,
        #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
        metas: Vec<IndexedMeta>,
        ra_lut: CoeffLut<F>,
        wa_lut: CoeffLut<F>,
        inc: PrefixColumn<F>,
    },
    Direct {
        entries: Vec<SparseEntry<F, F>>,
        inc: PrefixColumn<F>,
    },
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct CycleState<F: JoltField>(CyclePhase<F>);

#[inline]
fn raw_bound_inc<F: JoltField>(raw: &[i128], r1: F, y: usize) -> F {
    bound_pair(|j| F::from_i128(raw.get(j).copied().unwrap_or(0)), r1, y)
}

impl<F: JoltField> CycleState<F> {
    pub(super) fn new(entries: Vec<SeedEntry>, gamma: F, mut rd_inc: Vec<i128>) -> Self {
        let [ra_lut, wa_lut] = Self::seed_luts(gamma);
        let prefix = rd_inc
            .iter()
            .rposition(|&inc| inc != 0)
            .map_or(0, |i| i + 1);
        rd_inc.truncate(prefix);
        rd_inc.shrink_to_fit();
        Self(CyclePhase::Seed {
            entries,
            ra_lut,
            wa_lut,
            rd_inc,
        })
    }

    pub(super) fn from_groups(groups: Vec<RegisterGroup<F>>, gamma: F) -> (Self, Vec<[F; 2]>) {
        let mut values = Vec::with_capacity(groups.len());
        let mut operands = Vec::new();
        let mut entries = Vec::new();
        for (row, group) in groups.into_iter().enumerate() {
            values.push(group.inc);
            for (col, cell) in group.registers.into_iter().enumerate() {
                let Some(cell) = cell else {
                    operands.push([F::zero(); 2]);
                    continue;
                };
                operands.push([cell.rs1, cell.rs2]);
                entries.push(SparseEntry {
                    row,
                    col: col as u8,
                    prev_val: cell.before,
                    next_val: cell.after,
                    val: cell.value,
                    ra: gamma * (cell.rs1 + gamma * cell.rs2),
                    wa: cell.wa,
                });
            }
        }
        let inc = PrefixColumn {
            values,
            tail: [F::zero(); 2],
        };
        (Self(CyclePhase::Direct { entries, inc }), operands)
    }

    /// The level-0 `[ra, wa]` coefficient tables, one value per seed code.
    fn seed_luts(gamma: F) -> [CoeffLut<F>; 2] {
        let gamma_sq = gamma * gamma;
        let read: [F; READ_SEED_VALUES] = [F::zero(), gamma, gamma_sq, gamma + gamma_sq];
        let write: [F; WRITE_SEED_VALUES] = [F::zero(), F::one()];
        [CoeffLut::new(read.to_vec()), CoeffLut::new(write.to_vec())]
    }

    /// Peak bytes of the cycle-first state over the `cycles` cycles before
    /// the trace's constant suffix that the collect retains, or `None` past
    /// `usize::MAX`: the most any phase holds at once, with every entry
    /// generation at [`MAX_ENTRIES_PER_CYCLE`] entries per cycle (`R`; binding
    /// only merges rows):
    ///
    /// - preparation: the `R` seed entries and raw increments, with the
    ///   parallel collect's chunk bookkeeping, then the truncated copy of the
    ///   increments `new` may allocate beside them;
    /// - round 1: the seed state and each pool worker's merge scratch (the
    ///   first bind's LUT clones hold less);
    /// - the second bind: the indexed generation (`R` values and packed
    ///   metadata) filled beside the seed state through per-block scratch,
    ///   then the LUT squaring and the `⌈cycles / 4⌉` bound increments. The
    ///   seeds, queued for a background drop after the fill, count to its end;
    /// - the third bind: the indexed generation compacted in place through
    ///   per-block scratch, then the LUT squaring and the increment bind;
    /// - the fourth bind: the direct generation (`R` entries) beside the
    ///   indexed one, the saturated LUTs and the increments;
    /// - later binds: the direct generation compacted in place beside the
    ///   increments.
    ///
    /// A LUT squaring holds each new table beside the one it replaces, and a
    /// block pass its bounds, counts and slices plus scratch for one block
    /// per pool worker. The increments keep at most the second bind's
    /// `⌈cycles / 4⌉` entries. Binding keeps that capacity until shrinking;
    /// reserve another half of it for a possible shrink copy, including
    /// the later direct-generation binds. The
    /// collapse to the `K`-entry address tables and the address rounds hold
    /// less than the fourth bind.
    pub(super) fn peak_bytes(cycles: usize) -> Option<usize> {
        let sum = |terms: &[usize]| {
            terms
                .iter()
                .try_fold(0usize, |total, &term| total.checked_add(term))
        };
        let field = |count: usize| count.checked_mul(size_of::<F>());
        let read = |binds: u32| lut_len(READ_SEED_VALUES, binds);
        let write = |binds: u32| lut_len(WRITE_SEED_VALUES, binds);
        let lut = |binds: u32| field(read(binds) + write(binds));
        // The read LUT squares first, then the write LUT.
        let squaring =
            |binds: u32| field(read(binds + 1) + write(binds) + read(binds).max(write(binds + 1)));
        let entries = cycles.checked_mul(MAX_ENTRIES_PER_CYCLE)?;
        let increments = field(cycles.div_ceil(4))?;
        let increment_copy = field(cycles.div_ceil(4).div_ceil(2))?;
        let blocks = block_count(entries);
        let block_pass = |task_scratch: usize| {
            let bookkeeping = 2 * size_of::<usize>() + 2 * size_of::<&mut [F]>();
            sum(&[
                blocks.checked_add(1)?.checked_mul(bookkeeping)?,
                pool_workers().min(blocks).checked_mul(task_scratch)?,
            ])
        };
        let raw_increments = cycles.checked_mul(size_of::<i128>())?;
        let seeds = sum(&[entries.checked_mul(size_of::<SeedEntry>())?, raw_increments])?;
        let indexed = entries.checked_mul(size_of::<F>() + size_of::<IndexedMeta>())?;
        let direct = entries.checked_mul(size_of::<SparseEntry<F, F>>())?;
        let fused = 2 * FUSED_SCRATCH_LEN * size_of::<SparseEntry<F, LutIndex>>();
        let soa_scratch = IN_PLACE_SCRATCH_LEN * (size_of::<F>() + size_of::<IndexedMeta>());
        let direct_scratch = IN_PLACE_SCRATCH_LEN * size_of::<SparseEntry<F, F>>();
        [
            sum(&[
                seeds,
                CollectRegisterEntries::chunk_bytes(cycles)?.max(raw_increments),
            ]),
            sum(&[seeds, lut(0)?, lut(1)?, pool_workers().checked_mul(fused)?]),
            sum(&[
                seeds,
                indexed,
                lut(0)?,
                sum(&[lut(1)?, block_pass(fused)?])?
                    .max(squaring(1)?)
                    .max(sum(&[lut(2)?, increments])?),
            ]),
            sum(&[
                indexed,
                sum(&[lut(2)?, increments, block_pass(soa_scratch)?])?
                    .max(sum(&[squaring(2)?, increments])?)
                    .max(sum(&[lut(3)?, increments, increment_copy])?),
            ]),
            sum(&[indexed, direct, lut(3)?, increments, block_pass(0)?]),
            sum(&[
                direct,
                increments,
                increment_copy,
                block_pass(direct_scratch)?,
            ]),
        ]
        .into_iter()
        .try_fold(0usize, |peak, phase| Some(peak.max(phase?)))
    }

    pub(super) fn unused_lut() -> CoeffLut<F> {
        CoeffLut { values: Vec::new() }
    }

    pub(super) fn quadratic(&self, e_in: &[F], e_out: &[F]) -> [F; 2] {
        match &self.0 {
            CyclePhase::Seed {
                entries,
                ra_lut,
                wa_lut,
                rd_inc,
            } => sparse_quadratic(entries, ra_lut, wa_lut, e_in, e_out, |z| {
                let inc_0 = F::from_i128(rd_inc.get(2 * z).copied().unwrap_or(0));
                [
                    inc_0,
                    F::from_i128(rd_inc.get(2 * z + 1).copied().unwrap_or(0)) - inc_0,
                ]
            }),
            CyclePhase::SeedBound {
                entries,
                seed_ra_lut,
                seed_wa_lut,
                ra_lut,
                wa_lut,
                r1,
                rd_inc,
            } => sparse_quadratic_fused(
                entries,
                seed_ra_lut,
                seed_wa_lut,
                ra_lut,
                wa_lut,
                *r1,
                e_in,
                e_out,
                |z| {
                    let inc_0 = raw_bound_inc(rd_inc, *r1, 2 * z);
                    [inc_0, raw_bound_inc(rd_inc, *r1, 2 * z + 1) - inc_0]
                },
            ),
            CyclePhase::Indexed {
                vals,
                metas,
                ra_lut,
                wa_lut,
                inc,
            } => sparse_quadratic_soa(vals, metas, ra_lut, wa_lut, e_in, e_out, |z| {
                let inc_0 = inc.value(2 * z);
                [inc_0, inc.value(2 * z + 1) - inc_0]
            }),
            CyclePhase::Direct { entries, inc } => {
                let unused = Self::unused_lut();
                sparse_quadratic(entries, &unused, &unused, e_in, e_out, |z| {
                    let inc_0 = inc.value(2 * z);
                    [inc_0, inc.value(2 * z + 1) - inc_0]
                })
            }
        }
    }

    pub(super) fn q_at_one(&self, e_in: &[F], e_out: &[F]) -> F {
        match &self.0 {
            CyclePhase::Seed {
                entries,
                ra_lut,
                wa_lut,
                rd_inc,
            } => sparse_at_one(
                entries.iter().copied(),
                ra_lut,
                wa_lut,
                e_in,
                e_out,
                |row| F::from_i128(rd_inc.get(row).copied().unwrap_or(0)),
            ),
            CyclePhase::SeedBound {
                entries,
                seed_ra_lut,
                seed_wa_lut,
                ra_lut,
                wa_lut,
                r1,
                rd_inc,
            } => {
                let mut scratch = ops::fused_scratch();
                let mut sum = F::zero();
                for group in entries.chunk_by(|a, b| a.row() / 4 == b.row() / 4) {
                    ops::fused_intermediates(group, seed_ra_lut, seed_wa_lut, *r1, &mut scratch);
                    sum += sparse_at_one(
                        scratch.1.iter().copied(),
                        ra_lut,
                        wa_lut,
                        e_in,
                        e_out,
                        |row| raw_bound_inc(rd_inc, *r1, row),
                    );
                }
                sum
            }
            CyclePhase::Indexed {
                vals,
                metas,
                ra_lut,
                wa_lut,
                inc,
            } => sparse_at_one(
                (0..metas.len()).map(|i| load_indexed((vals, metas), i)),
                ra_lut,
                wa_lut,
                e_in,
                e_out,
                |row| inc.value(row),
            ),
            CyclePhase::Direct { entries, inc } => {
                let unused = Self::unused_lut();
                sparse_at_one(
                    entries.iter().copied(),
                    &unused,
                    &unused,
                    e_in,
                    e_out,
                    |row| inc.value(row),
                )
            }
        }
    }

    /// Bind once; return whether a full entry generation was replaced.
    pub(super) fn bind(&mut self, r: F) -> bool {
        match &mut self.0 {
            CyclePhase::Indexed {
                vals,
                metas,
                ra_lut,
                wa_lut,
                inc,
            } if !ra_lut.saturated() && !wa_lut.saturated() => {
                bind_indexed_in_place_soa(vals, metas, ra_lut, wa_lut, r);
                ra_lut.bind(r);
                wa_lut.bind(r);
                let _ = inc.bind(r);
                return false;
            }
            CyclePhase::Direct { entries, inc } => {
                let unused = Self::unused_lut();
                bind_sparse_entries_in_place(entries, |even, odd| {
                    SparseEntry::<F, F>::bind(even, odd, r, &unused, &unused)
                });
                let _ = inc.bind(r);
                return false;
            }
            _ => {}
        }
        let state = std::mem::replace(
            &mut self.0,
            CyclePhase::Direct {
                entries: Vec::new(),
                inc: PrefixColumn {
                    values: Vec::new(),
                    tail: [F::zero(); 2],
                },
            },
        );
        let (next, freed_generation) = match state {
            CyclePhase::Seed {
                entries,
                ra_lut,
                wa_lut,
                rd_inc,
            } => {
                let mut bound_ra = CoeffLut::new(ra_lut.values.clone());
                let mut bound_wa = CoeffLut::new(wa_lut.values.clone());
                bound_ra.bind(r);
                bound_wa.bind(r);
                (
                    CyclePhase::SeedBound {
                        entries,
                        seed_ra_lut: ra_lut,
                        seed_wa_lut: wa_lut,
                        ra_lut: bound_ra,
                        wa_lut: bound_wa,
                        r1: r,
                        rd_inc,
                    },
                    false,
                )
            }
            CyclePhase::SeedBound {
                entries,
                seed_ra_lut,
                seed_wa_lut,
                mut ra_lut,
                mut wa_lut,
                r1,
                rd_inc,
            } => {
                let (vals, metas) = bind_seed_entries_fused(
                    &entries,
                    &seed_ra_lut,
                    &seed_wa_lut,
                    &ra_lut,
                    &wa_lut,
                    r1,
                    r,
                );
                crate::mem::drop_in_background_thread(entries);
                ra_lut.bind(r);
                wa_lut.bind(r);
                (
                    CyclePhase::Indexed {
                        vals,
                        metas,
                        ra_lut,
                        wa_lut,
                        inc: PrefixColumn {
                            values: map_indices(rd_inc.len().div_ceil(4), |y| {
                                bound_pair(|j| raw_bound_inc(&rd_inc, r1, j), r, y)
                            }),
                            tail: [F::zero(); 2],
                        },
                    },
                    true,
                )
            }
            // Dereference during the bind before the LUT index overflows.
            CyclePhase::Indexed {
                vals,
                metas,
                ra_lut,
                wa_lut,
                mut inc,
            } => (
                CyclePhase::Direct {
                    entries: bind_indexed_to_direct(&vals, &metas, &ra_lut, &wa_lut, r),
                    inc: {
                        let _ = inc.bind(r);
                        inc
                    },
                },
                true,
            ),
            CyclePhase::Direct { .. } => unreachable!("direct entries bind in place above"),
        };
        self.0 = next;
        freed_generation
    }

    /// Scatter the final cycle row into dense `(ra, wa, val)` arrays.
    pub(super) fn take_dense(&mut self, k: usize) -> (Vec<F>, Vec<F>, Vec<F>, F) {
        let phase = std::mem::replace(
            &mut self.0,
            CyclePhase::Direct {
                entries: Vec::new(),
                inc: PrefixColumn {
                    values: Vec::new(),
                    tail: [F::zero(); 2],
                },
            },
        );
        let mut ra = vec![F::zero(); k];
        let mut wa = vec![F::zero(); k];
        let mut val = vec![F::zero(); k];
        let inc = match phase {
            CyclePhase::Seed { .. } => {
                unreachable!("prepare requires log_t ≥ 1, so a cycle bind precedes the collapse")
            }
            CyclePhase::SeedBound {
                entries,
                seed_ra_lut,
                seed_wa_lut,
                ra_lut,
                wa_lut,
                r1,
                rd_inc,
            } => {
                let (evens, odds) = split_pair_group(&entries);
                merge_bind(
                    evens,
                    odds,
                    &|even, odd| SeedEntry::bind(even, odd, r1, &seed_ra_lut, &seed_wa_lut),
                    |entry| {
                        debug_assert_eq!(entry.row, 0);
                        ra[entry.col as usize] = entry.ra.value(&ra_lut);
                        wa[entry.col as usize] = entry.wa.value(&wa_lut);
                        val[entry.col as usize] = entry.val;
                    },
                );
                raw_bound_inc(&rd_inc, r1, 0)
            }
            CyclePhase::Indexed {
                vals,
                metas,
                ra_lut,
                wa_lut,
                inc,
            } => {
                for (value, meta) in vals.into_iter().zip(metas) {
                    debug_assert_eq!(meta.row(), 0);
                    ra[meta.col as usize] = LutIndex(meta.ra).value(&ra_lut);
                    wa[meta.col as usize] = LutIndex(meta.wa).value(&wa_lut);
                    val[meta.col as usize] = value;
                }
                inc.value(0)
            }
            CyclePhase::Direct { entries, inc } => {
                for entry in entries {
                    debug_assert_eq!(entry.row, 0);
                    ra[entry.col as usize] = entry.ra;
                    wa[entry.col as usize] = entry.wa;
                    val[entry.col as usize] = entry.val;
                }
                inc.value(0)
            }
        };
        (ra, wa, val, inc)
    }
}

fn sparse_at_one<F: JoltField, E: MatrixEntry<F>>(
    entries: impl IntoIterator<Item = E>,
    ra_lut: &CoeffLut<F>,
    wa_lut: &CoeffLut<F>,
    e_in: &[F],
    e_out: &[F],
    inc_at: impl Fn(usize) -> F,
) -> F {
    let in_bits = e_in.len().trailing_zeros() as usize;
    let mask = e_in.len() - 1;
    let mut sum = F::Accumulator::default();
    for entry in entries {
        if entry.row().is_multiple_of(2) {
            continue;
        }
        let pair = entry.row() / 2;
        let weight = e_out[pair >> in_bits] * e_in[pair & mask];
        let mut lanes = [F::Accumulator::default(), F::Accumulator::default()];
        E::accumulate_pair_evals(
            Some(&entry),
            None,
            [inc_at(entry.row()), F::zero()],
            &mut lanes,
            ra_lut,
            wa_lut,
        );
        sum.fmadd(weight, lanes[0].reduce());
    }
    sum.reduce()
}
