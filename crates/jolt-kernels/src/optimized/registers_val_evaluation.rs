//! The optimized registers value-evaluation (stage 5) kernel.
//!
//! Byte-parity contract: identical round polynomials and output claims to the
//! reference kernel (`reference/registers_val_evaluation.rs`), which folds the
//! `(2^7 × T)` one-hot `rd_wa` grid into a dense cycle table at prepare time
//! and binds three dense `T`-sized tables per round.
//!
//! Carries forward the former registers value-evaluation optimizations:
//!
//! - **Lazy one-hot `wa`** (legacy `RaPolynomial`, first-round form): round 0
//!   serves `wa(j) = eq(r_address)[rd_j]` straight from the per-cycle hot
//!   indices and the K-sized eq table — the `K × T` grid is never
//!   materialized, and the reference's prepare-time `address_fold` over it is
//!   gone. Only the explicit prefix is materialized at the first bind.
//! - **Rows-until-first-bind increments**: round 0 reads `RdInc` from typed
//!   rows; the first bind retains an explicit prefix and a constant suffix.
//! - **Split LT** ([`SplitLt`], legacy `LtPolynomial`): `LT(j, r_cycle)` is
//!   served from three ~√T tables instead of a dense `T`-sized one.
//! - **Eval-at-{0,2,3} sampling** with the engine hint supplying s(1)
//!   (legacy samples {1,2,∞}; both interpolate the same cubic exactly).
//! - **Deferred-reduction accumulation** of the triple products.
//!
//! The per-cycle `rd` indices are reclaimed from the proof session when the
//! stage-4 optimized kernel parked them, avoiding a second trace walk.

#[cfg(all(feature = "parallel", feature = "akita"))]
use std::any::{Any, TypeId};
use std::mem::{self, MaybeUninit};

use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_claims::protocols::jolt::geometry::registers::rd_inc_val_evaluation;
use jolt_claims::protocols::jolt::{JoltDerivedId, RegistersValEvaluationPublic};
use jolt_field::{Accumulator, JoltField};
#[cfg(all(feature = "parallel", feature = "akita"))]
use jolt_field::{Prime128Offset6A23801F as AkitaField, WithAccumulator};
#[cfg(feature = "field-inline")]
use jolt_poly::bind_prefix_in_place;
use jolt_poly::{EqPolynomial, UnivariatePoly};
#[cfg(all(feature = "parallel", feature = "akita"))]
use jolt_riscv::JoltTraceRow as TraceRow;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputPoints,
};
use jolt_verifier::stages::stage5::registers_val_evaluation::{
    RegistersValEvaluation, RegistersValEvaluationOutputClaims,
};
use jolt_witness::witnesses::{RdInc, ToField};
use jolt_witness::{JoltWitnessPlane, WitnessBundle};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::registers_read_write::{RegisterCycleRow, RegisterDestinations, SharedRdIndices};
#[cfg(feature = "parallel")]
use super::support::triple_product_round_evals;
use super::support::{
    accumulate_triple_product, collect_rows, drop_on_dedicated_thread, fallible_collect_bytes,
    map_reduce_chunks, pin_derived_term, scan_chunk_size, BundleAccess, BundleStore, RoundOrder,
    SplitLt,
};
use super::value_scan::{ValueScanner, ValueTail};
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

mod streaming;

pub use streaming::StreamingRegistersValEvaluation;

/// The write-address column: hot indices plus the address eq table until the first
/// bind, an explicit bound prefix with an implicit zero suffix afterwards. The `K × T` grid never exists. Shared with
/// the field-register value-evaluation kernel, whose write column has the same
/// lazy-fold shape at the field-register address width.
#[cfg(feature = "field-inline")]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) enum WaState<F: JoltField> {
    Indices {
        rd: Vec<Option<u8>>,
        eq_address: Vec<F>,
    },
    Bound(Vec<F>),
}

#[cfg(feature = "field-inline")]
impl<F: JoltField> WaState<F> {
    pub(crate) fn new(mut rd: Vec<Option<u8>>, eq_address: Vec<F>) -> Self {
        let prefix = rd.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
        rd.truncate(prefix);
        rd.shrink_to_fit();
        Self::Indices { rd, eq_address }
    }

    pub(crate) fn prefix_len(&self) -> usize {
        match self {
            Self::Indices { rd, .. } => rd.len(),
            Self::Bound(values) => values.len(),
        }
    }

    #[inline]
    pub(crate) fn pair(&self, y: usize) -> (F, F) {
        match self {
            Self::Indices { rd, eq_address } => {
                let value = |j: usize| {
                    rd.get(j)
                        .copied()
                        .flatten()
                        .map_or(F::zero(), |k| eq_address[k as usize])
                };
                (value(2 * y), value(2 * y + 1))
            }
            Self::Bound(values) => (
                values.get(2 * y).copied().unwrap_or(F::zero()),
                values.get(2 * y + 1).copied().unwrap_or(F::zero()),
            ),
        }
    }

    pub(crate) fn bind(&mut self, r: F) {
        match self {
            Self::Indices { rd, eq_address } => {
                let none = eq_address.len();
                let side = none + 1;
                let value = |address: usize| eq_address.get(address).copied().unwrap_or(F::zero());
                let bound: Vec<F> = (0..side * side)
                    .map(|pair| {
                        let lo = value(pair / side);
                        lo + r * (value(pair % side) - lo)
                    })
                    .collect();
                let address = |j: usize| rd.get(j).copied().flatten().map_or(none, usize::from);
                let half = rd.len().div_ceil(2);
                let bind_pair = |y: usize| bound[address(2 * y) * side + address(2 * y + 1)];
                #[cfg(feature = "parallel")]
                let dense: Vec<F> = (0..half).into_par_iter().map(bind_pair).collect();
                #[cfg(not(feature = "parallel"))]
                let dense: Vec<F> = (0..half).map(bind_pair).collect();
                *self = Self::Bound(dense);
            }
            Self::Bound(values) => {
                let _ = bind_prefix_in_place(values, r, F::zero());
            }
        }
    }

    pub(crate) fn final_value(&self) -> F {
        match self {
            Self::Bound(values) => {
                debug_assert!(values.len() <= 1);
                values.first().copied().unwrap_or(F::zero())
            }
            Self::Indices { .. } => unreachable!("bound at least once before extraction"),
        }
    }
}

pub struct OptimizedRegistersValEvaluation;

impl OptimizedRegistersValEvaluation {
    /// Reservation over `2^log_t >= 2^8` cycles whose first `prefix_cycles`
    /// precede the constant suffix, or `None` past `usize::MAX`: the first
    /// bind's fallible collect of increment–address pairs at its allowance,
    /// beside the moved `rd` indices, the address eq table, the bound table
    /// over pairs of an address or none that the collect reads, and the LT
    /// tables at their largest. The collect allowance also covers later dense
    /// buffers and the compact Akita tables. Not counted: the increment row
    /// store, the row collect `prepare` falls back to when stage 4 parked no
    /// indices, the `lt_lo` evaluation triples and the compact round's 40 KiB
    /// bucket block per Rayon worker.
    pub fn peak_bytes<F: JoltField>(log_t: usize, prefix_cycles: usize) -> Option<usize> {
        let addresses = 1usize << REGISTER_ADDRESS_BITS;
        [
            prefix_cycles.checked_mul(size_of::<Option<u8>>())?,
            addresses * size_of::<F>(),
            (addresses + 1).pow(2) * size_of::<F>(),
            SplitLt::<F>::peak_bytes(log_t)?,
            fallible_collect_bytes::<RegPair<F>>(prefix_cycles.div_ceil(2))?,
        ]
        .into_iter()
        .try_fold(0usize, usize::checked_add)
    }
}

fn evaluation_point<'a, F: JoltField>(
    inputs: &ProverInputs<'a, F, RegistersValEvaluation<F>>,
) -> Result<(&'a [F], &'a [F]), KernelError<F>> {
    let log_t = inputs.relation.trace_dimensions().log_t();
    if log_t == 0 {
        return Err(KernelError::Unsupported {
            reason: "optimized registers val-evaluation requires at least one cycle round",
        });
    }
    if log_t >= usize::BITS as usize {
        return Err(KernelError::InvariantViolation {
            reason: "register cycle domain overflows",
        });
    }
    let registers_val_point: &'a [F] = &inputs.points.registers_val;
    if registers_val_point.len() != REGISTER_ADDRESS_BITS + log_t {
        return Err(KernelError::InvariantViolation {
            reason: "registers value-evaluation input point has the wrong variable count",
        });
    }
    Ok(registers_val_point.split_at(REGISTER_ADDRESS_BITS))
}

fn cycle_count<F: JoltField>(
    witness: &dyn JoltWitnessPlane<F>,
    log_t: usize,
) -> Result<usize, KernelError<F>> {
    let cycles = 1usize << log_t;

    let rows = witness
        .shape(rd_inc_val_evaluation().polynomial_id())?
        .rows();
    if rows != cycles {
        return Err(KernelError::TableSizeMismatch {
            table: format!("{:?}", rd_inc_val_evaluation()),
            expected: cycles,
            got: rows,
        });
    }
    Ok(cycles)
}

impl<F: JoltField> PrepareKernel<F, RegistersValEvaluation<F>> for OptimizedRegistersValEvaluation {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersValEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersValEvaluation<F>>>, KernelError<F>>
    {
        let (r_address, r_cycle) = evaluation_point(&inputs)?;
        let log_t = r_cycle.len();
        let cycles = cycle_count(witness, log_t)?;
        let store: BundleStore<RdIncRow> = BundleStore::resolve(witness, cycles)?;
        let prefix_len = store.access().constant_suffix_start(cycles)?;
        let tail = if prefix_len < cycles {
            store.access().row(prefix_len)?.rd_inc.to_field::<F>()
        } else {
            F::zero()
        };

        // Reclaim the rd hot indices the stage-4 kernel parked; collect them
        // from the row source otherwise (reference-only stage 4, tests).
        let mut rd = if let Some(device) = session.take::<Box<dyn RegisterDestinations<F>>>() {
            device.download(cycles)?
        } else {
            match session.take::<SharedRdIndices>() {
                Some(SharedRdIndices {
                    indices,
                    cycles: rows,
                }) if rows == cycles => indices,
                _ => collect_rows::<RegisterCycleRow>(witness, cycles)?
                    .iter()
                    .map(|row| row.rd.map(|(k, ..)| k))
                    .collect(),
            }
        };
        let rd_prefix = rd.iter().rposition(Option::is_some).map_or(0, |i| i + 1);
        rd.truncate(rd_prefix);
        if rd.capacity().saturating_sub(rd_prefix) > (1 << 20) {
            rd.shrink_to_fit();
        }

        let eq_address = EqPolynomial::<F>::evals(r_address, None);
        let lt = SplitLt::new(r_cycle);
        let state = EvalState::UnboundRows {
            store,
            prefix_len,
            tail,
            rd,
            eq_address,
        };

        Ok(Box::new(ValEvaluationKernel {
            rounds: RoundOrder::new(log_t),
            state,
            lt,
        }))
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
const ROUND0_COMPACT_MIN_LEN: usize = 1 << 16;

const PARALLEL_ROUND_THRESHOLD: usize = 4096;

const OFF_THREAD_RELEASE_LEN: usize = 1 << 16;

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn add_wide3_into_wide4(acc: &mut [u64; 4], term: [u64; 3]) {
    let (s0, c0) = acc[0].overflowing_add(term[0]);
    let s1 = acc[1] as u128 + term[1] as u128 + c0 as u128;
    let s2 = acc[2] as u128 + term[2] as u128 + (s1 >> 64);
    acc[0] = s0;
    acc[1] = s1 as u64;
    acc[2] = s2 as u64;
    acc[3] = acc[3].wrapping_add((s2 >> 64) as u64);
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn as_akita_slice<F: JoltField>(s: &[F]) -> Option<&[AkitaField]> {
    if TypeId::of::<F>() == TypeId::of::<AkitaField>() {
        // SAFETY: `F` and `AkitaField` are identical (`TypeId` equality).
        Some(unsafe { std::slice::from_raw_parts(s.as_ptr().cast::<AkitaField>(), s.len()) })
    } else {
        None
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn expect_akita_slice<F: JoltField>(s: &[F]) -> &[AkitaField] {
    let Some(out) = as_akita_slice(s) else {
        unreachable!("compact path is only constructed for AkitaField")
    };
    out
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn expect_to_akita<F: JoltField>(v: F) -> AkitaField {
    let Some(&out) = (&v as &dyn Any).downcast_ref::<AkitaField>() else {
        unreachable!("compact path is only constructed for AkitaField")
    };
    out
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn expect_from_akita_evals<F: JoltField>(v: [AkitaField; 3]) -> [F; 3] {
    let Some(&out) = (&v as &dyn Any).downcast_ref::<[F; 3]>() else {
        unreachable!("compact path is only constructed for AkitaField")
    };
    out
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn add_signed_wide3(acc: &mut [u64; 4], term: [u64; 3], neg: bool) {
    if !neg {
        add_wide3_into_wide4(acc, term);
    } else {
        let (d0, b0) = acc[0].overflowing_sub(term[0]);
        let (d1, b1a) = acc[1].overflowing_sub(term[1]);
        let (d1, b1b) = d1.overflowing_sub(b0 as u64);
        let b1 = (b1a as u64) + (b1b as u64);
        let (d2, b2a) = acc[2].overflowing_sub(term[2]);
        let (d2, b2b) = d2.overflowing_sub(b1);
        let b2 = (b2a as u64) + (b2b as u64);
        acc[0] = d0;
        acc[1] = d1;
        acc[2] = d2;
        acc[3] = acc[3].wrapping_sub(b2);
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn reduce_signed_wide4(acc: [u64; 4]) -> AkitaField {
    use jolt_field::Zero as _;
    if (acc[0] | acc[1] | acc[2] | acc[3]) == 0 {
        return AkitaField::zero();
    }
    if (acc[3] as i64) < 0 {
        let (n0, c0) = (!acc[0]).overflowing_add(1);
        let (n1, c1) = (!acc[1]).overflowing_add(c0 as u64);
        let (n2, c2) = (!acc[2]).overflowing_add(c1 as u64);
        let n3 = (!acc[3]).wrapping_add(c2 as u64);
        -AkitaField::solinas_reduce(&[n0, n1, n2, n3])
    } else if acc[3] == 0 {
        AkitaField::solinas_reduce(&acc[..3])
    } else {
        AkitaField::solinas_reduce(&acc)
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
struct RegBucketBlockR0 {
    s: [[i128; 4]; 128],
    w: [[[u64; 4]; 8]; 128],
}

#[cfg(all(feature = "parallel", feature = "akita"))]
impl RegBucketBlockR0 {
    fn zeroed() -> Box<Self> {
        // SAFETY: `RegBucketBlockR0` contains only integer arrays (`i128` and
        // `u64`), for which the all-zero bit pattern is valid. Allocating
        // zeroed directly on the heap avoids materializing a 40 KiB array on a
        // Rayon worker stack while keeping `RegBucketBlockR0`'s layout intact.
        unsafe { Box::<Self>::new_zeroed().assume_init() }
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn eval_bucket_weighted_pair(w: [[u64; 4]; 4], is_r1: bool) -> [AkitaField; 3] {
    use jolt_field::Zero as _;
    let s00 = reduce_signed_wide4(w[0]);
    let s01 = reduce_signed_wide4(w[1]);
    let s10 = reduce_signed_wide4(w[2]);
    let s11 = reduce_signed_wide4(w[3]);
    let s0_2 = (s01 + s01) - s00;
    let s1_2 = (s11 + s11) - s10;
    let s0_3 = s0_2 + (s01 - s00);
    let s1_3 = s1_2 + (s11 - s10);
    if !is_r1 {
        let two_s1_2 = s1_2 + s1_2;
        let four_s0_3 = (s0_3 + s0_3) + (s0_3 + s0_3);
        let two_s1_3 = s1_3 + s1_3;
        let six_s1_3 = two_s1_3 + two_s1_3 + two_s1_3;
        [s00, s0_2 - two_s1_2, four_s0_3 - six_s1_3]
    } else {
        let two_s0_2 = s0_2 + s0_2;
        let four_s1_2 = (s1_2 + s1_2) + (s1_2 + s1_2);
        let two_s0_3 = s0_3 + s0_3;
        let six_s0_3 = two_s0_3 + two_s0_3 + two_s0_3;
        let four_s1_3 = (s1_3 + s1_3) + (s1_3 + s1_3);
        let nine_s1_3 = four_s1_3 + four_s1_3 + s1_3;
        [
            AkitaField::zero(),
            four_s1_2 - two_s0_2,
            nine_s1_3 - six_s0_3,
        ]
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn mul_i128_akita(value: AkitaField, n: i128) -> AkitaField {
    use jolt_field::Zero as _;
    if n == 0 {
        return AkitaField::zero();
    }
    let mag = n.unsigned_abs();
    let res = if mag == 1 {
        value
    } else if let Ok(m) = u64::try_from(mag) {
        AkitaField::solinas_reduce(&value.mul_wide_u64(m))
    } else {
        AkitaField::solinas_reduce(&value.mul_wide_u128(mag))
    };
    if n < 0 {
        -res
    } else {
        res
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn rd_inc_from_row(row: &TraceRow) -> i128 {
    if row.rd_index().is_some() {
        row.rd_write_value() as i128 - row.rd_pre_value() as i128
    } else {
        0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RegPair<F> {
    inc: F,
    wa: F,
}

/// Akita-only compact increment buffer: stores `quads * 4` u64 magnitudes
/// packed 4-per-`RegPair<F>` slot inside `buf`'s spare capacity (zero-padded
/// past `prefix_len`) so round 2 overwrites each quad in place without a
/// second allocation.
#[cfg(all(feature = "parallel", feature = "akita"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CompactInc<F> {
    buf: Vec<RegPair<F>>,
    quads: usize,
    neg: Vec<u64>,
}

#[cfg(all(feature = "parallel", feature = "akita"))]
impl<F: JoltField> CompactInc<F> {
    #[inline(always)]
    fn mag_slice(&self) -> &[u64] {
        // SAFETY: `CompactInc` is only constructed for `AkitaField`, where
        // `size_of::<RegPair<AkitaField>>() == 32`, `align_of >= align_of::<u64>()`,
        // and round 0 initialized all `self.quads * 4` `u64` entries at `buf.as_ptr()`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<u64>(), self.quads * 4) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct RdIncRow {
    rd_inc: RdInc,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum EvalState<F: JoltField> {
    #[cfg(all(feature = "parallel", feature = "akita"))]
    CompactReady {
        inc: CompactInc<F>,
        rd: Vec<u8>,
        eq_address: Vec<F>,
    },
    #[cfg(all(feature = "parallel", feature = "akita"))]
    CompactBound1 {
        inc: CompactInc<F>,
        rd: Vec<u8>,
        eq_address: Vec<F>,
        r0: F,
    },
    UnboundRows {
        store: BundleStore<RdIncRow>,
        prefix_len: usize,
        tail: F,
        rd: Vec<Option<u8>>,
        eq_address: Vec<F>,
    },
    Dense {
        pairs: Vec<RegPair<F>>,
        scratch: Vec<RegPair<F>>,
        inc_tail: F,
    },
    Failed,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct ValEvaluationKernel<F: JoltField> {
    rounds: RoundOrder,
    state: EvalState<F>,
    lt: SplitLt<F>,
}

fn row_unavailable<F: JoltField>() -> SumcheckError<F> {
    SumcheckError::MissingEvaluationSource {
        kind: "registers increment trace rows",
    }
}

/// Fewest pairs per `lt_hi` entry for split-LT block accumulation.
const SPLIT_SUM_BLOCK_PAIRS: usize = 8;

/// Target minimum elements per Rayon task in dense/compact split-LT rounds so
/// shrinking `lt_lo` (R4..R9) does not spawn thousands of tiny tasks.
#[cfg(feature = "parallel")]
const MIN_TASK_ELEMS: usize = 4096;

/// Per-pair `lt_lo` values `[lo(0), lo(2), lo(1) - lo(0)]` for `{0, 2, ∞}`
/// cubic evaluation (where `lt_hi` cancels out of the leading `∞` term).
#[inline]
fn build_lo_evals_02inf<F: JoltField>(lt_lo: &[F]) -> Vec<[F; 3]> {
    lt_lo
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[lo, hi]| {
            let step = *hi - *lo;
            [*lo, *hi + step, step]
        })
        .collect()
}

/// Converts cubic `[s(0), s(2), s(∞)]` plus `previous_claim = s(0) + s(1)`
/// into `[s(0), s(2), s(3)]` using `s(3) = 3(s(2) - s(1)) + s(0) + 6·s(∞)`.
#[inline(always)]
fn evals_02inf_to_023<F: JoltField>(previous_claim: F, [s0, s2, sinf]: [F; 3]) -> [F; 3] {
    let s1 = previous_claim - s0;
    let diff = s2 - s1;
    let three_diff = diff + diff + diff;
    let two_inf = sinf + sinf;
    let six_inf = two_inf + two_inf + two_inf;
    [s0, s2, three_diff + s0 + six_inf]
}

/// Evaluates `inc(X) · wa(X)` at `{0, 2, ∞}` with full single- and pair-zero
/// fast paths, accumulating into 2 `lt_hi`-sum slots and 3 `lt_lo`-weighted
/// slots (`lt_hi` vanishes from the `∞` term).
#[inline(always)]
fn accumulate_block_pair_02inf<F: JoltField>(
    sums: &mut [F::SumAccumulator; 2],
    weighted: &mut [F::Accumulator; 3],
    (inc_0, inc_1): (F, F),
    (wa_0, wa_1): (F, F),
    lo: &[F; 3],
) {
    let z_i0 = inc_0.is_zero();
    let z_w0 = wa_0.is_zero();
    if z_i0 && z_w0 {
        let p1 = inc_1 * wa_1;
        let p1_2 = p1 + p1;
        let p2 = p1_2 + p1_2;
        sums[1].add(p2);
        weighted[1].fmadd(p2, lo[1]);
        weighted[2].fmadd(p1, lo[2]);
        return;
    }
    let z_i1 = inc_1.is_zero();
    let z_w1 = wa_1.is_zero();
    if z_i1 && z_w1 {
        let p0 = inc_0 * wa_0;
        sums[0].add(p0);
        sums[1].add(p0);
        weighted[0].fmadd(p0, lo[0]);
        weighted[1].fmadd(p0, lo[1]);
        weighted[2].fmadd(p0, lo[2]);
        return;
    }
    if z_i0 {
        let wa_m = wa_1 - wa_0;
        let p2 = (inc_1 + inc_1) * (wa_1 + wa_m);
        let pinf = inc_1 * wa_m;
        sums[1].add(p2);
        weighted[1].fmadd(p2, lo[1]);
        weighted[2].fmadd(pinf, lo[2]);
        return;
    }
    if z_w0 {
        let inc_m = inc_1 - inc_0;
        let p2 = (inc_1 + inc_m) * (wa_1 + wa_1);
        let pinf = inc_m * wa_1;
        sums[1].add(p2);
        weighted[1].fmadd(p2, lo[1]);
        weighted[2].fmadd(pinf, lo[2]);
        return;
    }
    if z_i1 {
        let p0 = inc_0 * wa_0;
        let pinf = inc_0 * (wa_0 - wa_1);
        let p2 = pinf + pinf - p0;
        sums[0].add(p0);
        sums[1].add(p2);
        weighted[0].fmadd(p0, lo[0]);
        weighted[1].fmadd(p2, lo[1]);
        weighted[2].fmadd(pinf, lo[2]);
        return;
    }
    if z_w1 {
        let p0 = inc_0 * wa_0;
        let pinf = (inc_0 - inc_1) * wa_0;
        let p2 = pinf + pinf - p0;
        sums[0].add(p0);
        sums[1].add(p2);
        weighted[0].fmadd(p0, lo[0]);
        weighted[1].fmadd(p2, lo[1]);
        weighted[2].fmadd(pinf, lo[2]);
        return;
    }
    let inc_m = inc_1 - inc_0;
    let wa_m = wa_1 - wa_0;
    let p0 = inc_0 * wa_0;
    let p2 = (inc_1 + inc_m) * (wa_1 + wa_m);
    let pinf = inc_m * wa_m;
    sums[0].add(p0);
    sums[1].add(p2);
    weighted[0].fmadd(p0, lo[0]);
    weighted[1].fmadd(p2, lo[1]);
    weighted[2].fmadd(pinf, lo[2]);
}

#[inline(always)]
fn add_evals<F: JoltField>(a: [F; 3], b: [F; 3]) -> [F; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[cfg(all(feature = "parallel", feature = "akita"))]
enum CompactPrecomputeError<F: JoltField> {
    WideIncrement,
    Sumcheck(SumcheckError<F>),
}

#[cfg(all(feature = "parallel", feature = "akita"))]
type CompactRound0<F> = (CompactInc<F>, Vec<u8>, [F; 3]);

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn store_compact_mag<F: JoltField>(
    slot: &mut MaybeUninit<u64>,
    inc: i128,
    neg_word: &mut u64,
    bit: usize,
) -> Result<u64, CompactPrecomputeError<F>> {
    if inc == 0 {
        *slot = MaybeUninit::new(0);
        return Ok(0);
    }
    let m = u64::try_from(inc.unsigned_abs()).map_err(|_| CompactPrecomputeError::WideIncrement)?;
    *slot = MaybeUninit::new(m);
    if inc < 0 {
        *neg_word |= 1u64 << bit;
    }
    Ok(m)
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn accumulate_r0_akita_pair(
    buckets: &mut RegBucketBlockR0,
    touched: &mut u128,
    (r0, inc0, m0): (Option<u8>, i128, u64),
    (r1, inc1, m1): (Option<u8>, i128, u64),
    (lo0, lo1): (AkitaField, AkitaField),
) {
    if m0 != 0 {
        let neg0 = inc0 < 0;
        let p00 = lo0.mul_wide_u64(m0);
        let p01 = lo1.mul_wide_u64(m0);
        if let Some(k0) = r0 {
            let k = k0 as usize;
            *touched |= 1u128 << k;
            buckets.s[k][0] += inc0;
            add_signed_wide3(&mut buckets.w[k][0], p00, neg0);
            add_signed_wide3(&mut buckets.w[k][1], p01, neg0);
        }
        if let Some(k1) = r1 {
            let k = k1 as usize;
            *touched |= 1u128 << k;
            buckets.s[k][2] += inc0;
            add_signed_wide3(&mut buckets.w[k][4], p00, neg0);
            add_signed_wide3(&mut buckets.w[k][5], p01, neg0);
        }
    }
    if m1 != 0 {
        let neg1 = inc1 < 0;
        let p10 = lo0.mul_wide_u64(m1);
        let p11 = lo1.mul_wide_u64(m1);
        if let Some(k0) = r0 {
            let k = k0 as usize;
            *touched |= 1u128 << k;
            buckets.s[k][1] += inc1;
            add_signed_wide3(&mut buckets.w[k][2], p10, neg1);
            add_signed_wide3(&mut buckets.w[k][3], p11, neg1);
        }
        if let Some(k1) = r1 {
            let k = k1 as usize;
            *touched |= 1u128 << k;
            buckets.s[k][3] += inc1;
            add_signed_wide3(&mut buckets.w[k][6], p10, neg1);
            add_signed_wide3(&mut buckets.w[k][7], p11, neg1);
        }
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn finalize_r0_akita_buckets(
    buckets: &mut RegBucketBlockR0,
    mut touched: u128,
    eq_akita: &[AkitaField],
    lt_hi_val: AkitaField,
    eq_hi_val: AkitaField,
) -> [AkitaField; 3] {
    use jolt_field::Zero as _;
    let mut sum_evals = [AkitaField::zero(); 3];
    let mut w_evals = [AkitaField::zero(); 3];
    while touched != 0 {
        let k = touched.trailing_zeros() as usize;
        touched &= touched - 1;
        let s = buckets.s[k];
        buckets.s[k] = [0; 4];
        let w = buckets.w[k];
        buckets.w[k] = [[0; 4]; 8];
        let eq_k = eq_akita[k];
        if eq_k.is_zero() {
            continue;
        }
        let s0 = s[0];
        let s2 = (s[0] - 2 * s[1]) + (4 * s[3] - 2 * s[2]);
        let s3 = (4 * s[0] - 6 * s[1]) + (9 * s[3] - 6 * s[2]);
        sum_evals[0] += mul_i128_akita(eq_k, s0);
        sum_evals[1] += mul_i128_akita(eq_k, s2);
        sum_evals[2] += mul_i128_akita(eq_k, s3);

        let wr0 = eval_bucket_weighted_pair([w[0], w[1], w[2], w[3]], false);
        let wr1 = eval_bucket_weighted_pair([w[4], w[5], w[6], w[7]], true);
        for t in 0..3 {
            w_evals[t] += eq_k * (wr0[t] + wr1[t]);
        }
    }
    std::array::from_fn(|t| lt_hi_val * sum_evals[t] + eq_hi_val * w_evals[t])
}

#[cfg(all(feature = "parallel", feature = "akita"))]
fn precompute_round0_compact<F: JoltField>(
    store: &BundleStore<RdIncRow>,
    prefix_len: usize,
    rd: &[Option<u8>],
    eq_address: &[F],
    (lt_lo, lt_hi, eq_hi): (&[F], &[F], &[F]),
) -> Result<Option<CompactRound0<F>>, SumcheckError<F>> {
    use jolt_field::Zero as _;
    let lo_len = lt_lo.len();
    if eq_address.len() > 128
        || lo_len > (1 << 17)
        || mem::size_of::<RegPair<F>>() != 4 * mem::size_of::<u64>()
        || mem::align_of::<RegPair<F>>() < mem::align_of::<u64>()
        || mem::needs_drop::<F>()
    {
        return Ok(None);
    }
    let (Some(eq_akita), Some(lt_lo_akita), Some(lt_hi_akita), Some(eq_hi_akita)) = (
        as_akita_slice(eq_address),
        as_akita_slice(lt_lo),
        as_akita_slice(lt_hi),
        as_akita_slice(eq_hi),
    ) else {
        return Ok(None);
    };

    let neg_words_per_block = lo_len / 64;
    let access = store.access();
    let physical = match store {
        BundleStore::Owned(rows) => Some(rows.trace().proof_rows()),
        BundleStore::Retained(_) => None,
    };

    let quads = prefix_len.max(rd.len()).div_ceil(4);
    // An odd prefix's last increment pairs with cycle `prefix_len`: its
    // increment is the zero tail, but its `rd` still weights the pair.
    let r0_len = if !prefix_len.is_multiple_of(2) && rd.len() > prefix_len {
        prefix_len + 1
    } else {
        prefix_len
    };
    let mut buf: Vec<RegPair<F>> = Vec::with_capacity(quads);
    let neg_words = (quads * 4).div_ceil(64);
    let r0_neg_words = r0_len.div_ceil(64);
    let mut neg = vec![0u64; neg_words];

    let none_u8 = u8::try_from(eq_address.len()).unwrap_or(128);
    let rd_from_physical = physical.is_some() && rd.len() <= prefix_len;
    let mut rd_compact = Vec::with_capacity(quads * 4);

    // SAFETY: checked `size_of::<RegPair<F>>() == 32`, `align_of >= align_of::<u64>()`,
    // `!needs_drop::<F>()`, and `buf.capacity() >= quads`, so `quads * 4` `u64` slots fit.
    let full = unsafe {
        std::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u64>>(), quads * 4)
    };
    for slot in &mut full[r0_len..] {
        *slot = MaybeUninit::new(0);
    }
    let mag_uninit = &mut full[..r0_len];

    #[inline(always)]
    fn run_r0_akita_block<F: JoltField>(
        buckets: &mut RegBucketBlockR0,
        mag_block: &mut [MaybeUninit<u64>],
        neg_block: &mut [u64],
        lt_lo_akita: &[AkitaField],
        eq_akita: &[AkitaField],
        (lt_hi_val, eq_hi_val): (AkitaField, AkitaField),
        mut read_cycle: impl FnMut(usize) -> Result<(Option<u8>, i128), CompactPrecomputeError<F>>,
    ) -> Result<[AkitaField; 3], CompactPrecomputeError<F>> {
        let block_len = mag_block.len();
        let mut touched = 0u128;
        for (w, neg_slot) in neg_block.iter_mut().enumerate() {
            let word_end = block_len.min((w + 1) * 64);
            let mut neg_word = 0u64;
            for p in (w * 32)..word_end.div_ceil(2) {
                let local0 = 2 * p;
                let local1 = local0 + 1;
                let bit0 = local0 & 63;
                let (r0, inc0) = read_cycle(local0)?;
                let m0 = store_compact_mag(&mut mag_block[local0], inc0, &mut neg_word, bit0)?;
                let (r1, inc1, m1) = if local1 < word_end {
                    let (r1, inc1) = read_cycle(local1)?;
                    let m1 =
                        store_compact_mag(&mut mag_block[local1], inc1, &mut neg_word, bit0 + 1)?;
                    (r1, inc1, m1)
                } else {
                    (None, 0, 0)
                };
                if (m0 | m1) != 0 && (r0.is_some() || r1.is_some()) {
                    accumulate_r0_akita_pair(
                        buckets,
                        &mut touched,
                        (r0, inc0, m0),
                        (r1, inc1, m1),
                        (lt_lo_akita[local0], lt_lo_akita[local1]),
                    );
                }
            }
            *neg_slot = neg_word;
        }
        Ok(finalize_r0_akita_buckets(
            buckets, touched, eq_akita, lt_hi_val, eq_hi_val,
        ))
    }

    let rd_uninit_opt: Option<&mut [MaybeUninit<u8>]> =
        rd_from_physical.then(|| &mut rd_compact.spare_capacity_mut()[..prefix_len]);
    let neg_r0 = &mut neg[..r0_neg_words];
    let evals_akita = if let (Some(rows), Some(rd_uninit)) = (physical, rd_uninit_opt) {
        let rows_len = rows.len();
        mag_uninit
            .par_chunks_mut(lo_len)
            .zip(neg_r0.par_chunks_mut(neg_words_per_block))
            .zip(rd_uninit.par_chunks_mut(lo_len))
            .enumerate()
            .map_init(
                RegBucketBlockR0::zeroed,
                |buckets, (hi, ((mag_block, neg_block), rd_block))| {
                    let base = hi * lo_len;
                    run_r0_akita_block::<F>(
                        buckets,
                        mag_block,
                        neg_block,
                        lt_lo_akita,
                        eq_akita,
                        (lt_hi_akita[hi], eq_hi_akita[hi]),
                        |local| {
                            let c = base + local;
                            let (r, inc) = if c < rows_len {
                                let row = &rows[c];
                                (row.rd_index(), rd_inc_from_row(row))
                            } else {
                                (None, 0)
                            };
                            rd_block[local] = MaybeUninit::new(r.unwrap_or(none_u8));
                            Ok((r, inc))
                        },
                    )
                },
            )
            .try_reduce(|| [AkitaField::zero(); 3], |a, b| Ok(add_evals(a, b)))
    } else {
        mag_uninit
            .par_chunks_mut(lo_len)
            .zip(neg_r0.par_chunks_mut(neg_words_per_block))
            .enumerate()
            .map_init(
                RegBucketBlockR0::zeroed,
                |buckets, (hi, (mag_block, neg_block))| {
                    let base = hi * lo_len;
                    run_r0_akita_block::<F>(
                        buckets,
                        mag_block,
                        neg_block,
                        lt_lo_akita,
                        eq_akita,
                        (lt_hi_akita[hi], eq_hi_akita[hi]),
                        |local| {
                            let c = base + local;
                            let inc = if let Some(rows) = physical {
                                rows.get(c).map_or(0, rd_inc_from_row)
                            } else {
                                access.row(c).map(|row| row.rd_inc.0).map_err(|_| {
                                    CompactPrecomputeError::Sumcheck(row_unavailable())
                                })?
                            };
                            Ok((rd.get(c).copied().flatten(), inc))
                        },
                    )
                },
            )
            .try_reduce(|| [AkitaField::zero(); 3], |a, b| Ok(add_evals(a, b)))
    };

    let evals_akita = match evals_akita {
        Ok(evals) => evals,
        Err(CompactPrecomputeError::WideIncrement) => return Ok(None),
        Err(CompactPrecomputeError::Sumcheck(err)) => return Err(err),
    };
    if rd_from_physical {
        // SAFETY: every slot in `0..prefix_len` was initialized across the disjoint blocks.
        unsafe { rd_compact.set_len(prefix_len) };
    } else {
        rd_compact.extend(rd.iter().map(|opt| opt.unwrap_or(none_u8)));
    }
    rd_compact.resize(quads * 4, none_u8);
    let inc = CompactInc { buf, quads, neg };
    Ok(Some((
        inc,
        rd_compact,
        expect_from_akita_evals(evals_akita),
    )))
}

#[inline]
fn run_split_chunks<F: JoltField>(
    uninit: &mut [MaybeUninit<RegPair<F>>],
    lo_len: usize,
    run_block: impl Fn(usize, &mut [MaybeUninit<RegPair<F>>]) -> [F; 3] + Sync,
) -> [F; 3] {
    #[cfg(feature = "parallel")]
    if uninit.len() >= PARALLEL_ROUND_THRESHOLD {
        let blocks_per_task = (MIN_TASK_ELEMS / lo_len).max(1);
        return uninit
            .par_chunks_mut(blocks_per_task * lo_len)
            .enumerate()
            .map(|(task_idx, task_chunk)| {
                let hi_base = task_idx * blocks_per_task;
                let mut acc = [F::zero(); 3];
                for (local_hi, block) in task_chunk.chunks_mut(lo_len).enumerate() {
                    acc = add_evals(acc, run_block(hi_base + local_hi, block));
                }
                acc
            })
            .reduce(|| [F::zero(); 3], add_evals);
    }
    uninit
        .chunks_mut(lo_len)
        .enumerate()
        .fold([F::zero(); 3], |acc, (hi, chunk)| {
            add_evals(acc, run_block(hi, chunk))
        })
}

fn alloc_dense_buffer<F: JoltField>(
    mut existing: Vec<RegPair<F>>,
    bound_len: usize,
) -> Vec<RegPair<F>> {
    existing.clear();
    if existing.capacity() < bound_len {
        existing.reserve_exact(bound_len);
    }
    existing
}

fn fused_bind_and_message_from<F: JoltField>(
    mut dst: Vec<RegPair<F>>,
    bound_len: usize,
    inc_tail: F,
    previous_claim: F,
    lt: &SplitLt<F>,
    bind_entry: impl Fn(usize) -> RegPair<F> + Sync,
) -> (Vec<RegPair<F>>, [F; 3]) {
    let split = lt
        .split()
        .filter(|(lt_lo, ..)| lt_lo.len() >= 2 * SPLIT_SUM_BLOCK_PAIRS);

    let uninit = &mut dst.spare_capacity_mut()[..bound_len];
    let evals = if let Some((lt_lo, lt_hi, eq_hi)) = split {
        let lo_evals = build_lo_evals_02inf(lt_lo);
        let lo_len = lt_lo.len();
        let evals_02inf = run_split_chunks(uninit, lo_len, |hi, chunk| {
            let base = hi * lo_len;
            let len = chunk.len();
            let full_pairs = len / 2;
            let mut sums = [F::SumAccumulator::default(); 2];
            let mut weighted = [F::Accumulator::default(); 3];
            for (p, lo) in (0..full_pairs).zip(&lo_evals) {
                let j0 = base + 2 * p;
                let (b0, b1) = (bind_entry(j0), bind_entry(j0 + 1));
                chunk[2 * p] = MaybeUninit::new(b0);
                chunk[2 * p + 1] = MaybeUninit::new(b1);
                if (!b0.wa.is_zero() || !b1.wa.is_zero())
                    && (!b0.inc.is_zero() || !b1.inc.is_zero())
                {
                    accumulate_block_pair_02inf(
                        &mut sums,
                        &mut weighted,
                        (b0.inc, b1.inc),
                        (b0.wa, b1.wa),
                        lo,
                    );
                }
            }
            if len % 2 == 1 {
                let p = full_pairs;
                let b0 = bind_entry(base + 2 * p);
                chunk[2 * p] = MaybeUninit::new(b0);
                if !b0.wa.is_zero() && (!b0.inc.is_zero() || !inc_tail.is_zero()) {
                    accumulate_block_pair_02inf(
                        &mut sums,
                        &mut weighted,
                        (b0.inc, inc_tail),
                        (b0.wa, F::zero()),
                        &lo_evals[p],
                    );
                }
            }
            [
                lt_hi[hi] * sums[0].reduce() + eq_hi[hi] * weighted[0].reduce(),
                lt_hi[hi] * sums[1].reduce() + eq_hi[hi] * weighted[1].reduce(),
                eq_hi[hi] * weighted[2].reduce(),
            ]
        });
        evals_02inf_to_023(previous_claim, evals_02inf)
    } else {
        let full_pairs = bound_len / 2;
        let mut acc = [F::Accumulator::default(); 3];
        for p in 0..full_pairs {
            let (b0, b1) = (bind_entry(2 * p), bind_entry(2 * p + 1));
            uninit[2 * p] = MaybeUninit::new(b0);
            uninit[2 * p + 1] = MaybeUninit::new(b1);
            if (!b0.wa.is_zero() || !b1.wa.is_zero()) && (!b0.inc.is_zero() || !b1.inc.is_zero()) {
                accumulate_triple_product(&mut acc, (b0.inc, b1.inc), (b0.wa, b1.wa), lt.pair(p));
            }
        }
        if bound_len % 2 == 1 {
            let b0 = bind_entry(2 * full_pairs);
            uninit[2 * full_pairs] = MaybeUninit::new(b0);
            if !b0.wa.is_zero() && (!b0.inc.is_zero() || !inc_tail.is_zero()) {
                accumulate_triple_product(
                    &mut acc,
                    (b0.inc, inc_tail),
                    (b0.wa, F::zero()),
                    lt.pair(full_pairs),
                );
            }
        }
        acc.map(F::Accumulator::reduce)
    };
    // SAFETY: every slot in `0..bound_len` was written above across disjoint chunks.
    unsafe { dst.set_len(bound_len) };
    (dst, evals)
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn bind_pair_akita(
    m0: u64,
    neg0: bool,
    m1: u64,
    neg1: bool,
    coeffs: [AkitaField; 4],
) -> AkitaField {
    use jolt_field::Zero as _;
    if (m0 | m1) == 0 {
        return AkitaField::zero();
    }
    let f0 = if neg0 { coeffs[1] } else { coeffs[0] };
    let f1 = if neg1 { coeffs[3] } else { coeffs[2] };
    if m0 == 0 {
        return if m1 == 1 {
            f1
        } else {
            AkitaField::solinas_reduce(&f1.mul_wide_u64(m1))
        };
    }
    if m1 == 0 {
        return if m0 == 1 {
            f0
        } else {
            AkitaField::solinas_reduce(&f0.mul_wide_u64(m0))
        };
    }
    let p0 = f0.mul_wide_u64(m0);
    let mut acc = [p0[0], p0[1], p0[2], 0];
    add_wide3_into_wide4(&mut acc, f1.mul_wide_u64(m1));
    if acc[3] == 0 {
        AkitaField::solinas_reduce(&acc[..3])
    } else {
        AkitaField::solinas_reduce(&acc)
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
#[inline(always)]
fn bind_quad_akita(
    ms: [u64; 4],
    neg_bits: u64,
    pw: &[AkitaField; 4],
    nw: &[AkitaField; 4],
) -> AkitaField {
    use jolt_field::Zero as _;
    if (ms[0] | ms[1] | ms[2] | ms[3]) == 0 {
        return AkitaField::zero();
    }
    let mut acc = [0u64; 4];
    for k in 0..4 {
        let m = ms[k];
        if m != 0 {
            let w = if ((neg_bits >> k) & 1) != 0 {
                nw[k]
            } else {
                pw[k]
            };
            add_wide3_into_wide4(&mut acc, w.mul_wide_u64(m));
        }
    }
    if acc[3] == 0 {
        AkitaField::solinas_reduce(&acc[..3])
    } else {
        AkitaField::solinas_reduce(&acc)
    }
}

#[cfg(all(feature = "parallel", feature = "akita"))]
fn lazy_round1_from_compact<F: JoltField>(
    inc: &CompactInc<F>,
    rd: &[u8],
    eq_address: &[F],
    challenge: F,
    previous_claim: F,
    lt: &SplitLt<F>,
) -> [F; 3] {
    use jolt_field::{One as _, Zero as _};
    let Some((lt_lo, lt_hi, eq_hi)) = lt.split() else {
        unreachable!("compact round 1 always has split LT with lo_len >= 32")
    };
    let (lt_lo, lt_hi, eq_hi) = (
        expect_akita_slice(lt_lo),
        expect_akita_slice(lt_hi),
        expect_akita_slice(eq_hi),
    );
    let r = expect_to_akita(challenge);
    let one_minus_r = AkitaField::one() - r;
    let coeffs = [one_minus_r, -one_minus_r, r, -r];
    let eq_a = expect_akita_slice(eq_address);
    let none = eq_a.len();
    let mut eq_c0: Vec<AkitaField> = eq_a.iter().map(|&v| v * one_minus_r).collect();
    eq_c0.push(AkitaField::zero());
    let mut eq_c1: Vec<AkitaField> = eq_a.iter().map(|&v| v * r).collect();
    eq_c1.push(AkitaField::zero());

    let mag_slice = inc.mag_slice();
    let neg_slice = inc.neg.as_slice();
    let bound_len = inc.quads * 2;
    let lo_len = lt_lo.len();
    let blocks = bound_len.div_ceil(lo_len);
    let lo_evals = build_lo_evals_02inf(lt_lo);

    let run_block = |hi: usize| -> [AkitaField; 3] {
        let base = hi * lo_len;
        let len = (bound_len - base).min(lo_len);
        debug_assert!(len.is_multiple_of(2));
        let mut sums = [<AkitaField as WithAccumulator>::SumAccumulator::default(); 2];
        let mut weighted = [<AkitaField as WithAccumulator>::Accumulator::default(); 3];
        for (p, lo) in (0..len / 2).zip(&lo_evals) {
            let c_base = 2 * (base + 2 * p);
            let m0 = mag_slice[c_base];
            let m1 = mag_slice[c_base + 1];
            let m2 = mag_slice[c_base + 2];
            let m3 = mag_slice[c_base + 3];
            if (m0 | m1 | m2 | m3) == 0 {
                continue;
            }
            let a0 = rd[c_base] as usize;
            let a1 = rd[c_base + 1] as usize;
            let a2 = rd[c_base + 2] as usize;
            let a3 = rd[c_base + 3] as usize;
            if a0 == none && a1 == none && a2 == none && a3 == none {
                continue;
            }
            let (wa0, wa1) = (eq_c0[a0] + eq_c1[a1], eq_c0[a2] + eq_c1[a3]);
            if wa0.is_zero() && wa1.is_zero() {
                continue;
            }
            let neg_bits = (neg_slice[c_base >> 6] >> (c_base & 63)) & 0xf;
            let inc0 = bind_pair_akita(m0, (neg_bits & 1) != 0, m1, (neg_bits & 2) != 0, coeffs);
            let inc1 = bind_pair_akita(m2, (neg_bits & 4) != 0, m3, (neg_bits & 8) != 0, coeffs);
            if !inc0.is_zero() || !inc1.is_zero() {
                accumulate_block_pair_02inf(&mut sums, &mut weighted, (inc0, inc1), (wa0, wa1), lo);
            }
        }
        [
            lt_hi[hi] * sums[0].reduce() + eq_hi[hi] * weighted[0].reduce(),
            lt_hi[hi] * sums[1].reduce() + eq_hi[hi] * weighted[1].reduce(),
            eq_hi[hi] * weighted[2].reduce(),
        ]
    };
    let evals_02inf = if bound_len >= PARALLEL_ROUND_THRESHOLD {
        (0..blocks)
            .into_par_iter()
            .map(run_block)
            .reduce(|| [AkitaField::zero(); 3], add_evals)
    } else {
        (0..blocks).fold([AkitaField::zero(); 3], |acc, hi| {
            add_evals(acc, run_block(hi))
        })
    };
    expect_from_akita_evals(evals_02inf_to_023(
        expect_to_akita(previous_claim),
        evals_02inf,
    ))
}

#[cfg(all(feature = "parallel", feature = "akita"))]
fn fused_round2_from_compact_bound1<F: JoltField>(
    mut inc: CompactInc<F>,
    rd: Vec<u8>,
    eq_address: Vec<F>,
    (r0, r1): (F, F),
    previous_claim: F,
    lt: &SplitLt<F>,
) -> (Vec<RegPair<F>>, [F; 3]) {
    use jolt_field::{One as _, Zero as _};
    let Some((lt_lo, lt_hi, eq_hi)) = lt.split() else {
        unreachable!("compact round 2 always has split LT with lo_len >= 16")
    };
    let (lt_lo, lt_hi, eq_hi) = (
        expect_akita_slice(lt_lo),
        expect_akita_slice(lt_hi),
        expect_akita_slice(eq_hi),
    );
    let (r0, r1) = (expect_to_akita(r0), expect_to_akita(r1));
    let (om0, om1) = (AkitaField::one() - r0, AkitaField::one() - r1);
    let pos_w = [om0 * om1, r0 * om1, om0 * r1, r0 * r1];
    let neg_w = pos_w.map(|w| -w);
    let eq_a = expect_akita_slice(&eq_address);
    let eq_w: [Vec<AkitaField>; 4] = std::array::from_fn(|k| {
        let mut table: Vec<AkitaField> = eq_a.iter().map(|&v| v * pos_w[k]).collect();
        table.push(AkitaField::zero());
        table
    });

    let bound_len = inc.quads;
    let rd_slice = rd.as_slice();
    let neg_slice = inc.neg.as_slice();
    let lo_len = lt_lo.len();
    let lo_evals = build_lo_evals_02inf(lt_lo);
    let wa_at_quad = |q: usize| {
        let b = 4 * q;
        (eq_w[0][rd_slice[b] as usize] + eq_w[1][rd_slice[b + 1] as usize])
            + (eq_w[2][rd_slice[b + 2] as usize] + eq_w[3][rd_slice[b + 3] as usize])
    };
    // SAFETY: `CompactInc` is only constructed for `AkitaField`, with `buf.capacity() >= quads`.
    let uninit = unsafe {
        std::slice::from_raw_parts_mut(
            inc.buf
                .as_mut_ptr()
                .cast::<MaybeUninit<RegPair<AkitaField>>>(),
            bound_len,
        )
    };
    let evals_02inf = run_split_chunks(uninit, lo_len, |hi, chunk| {
        let base = hi * lo_len;
        let chunk_len = chunk.len();
        let full_pairs = chunk_len / 2;
        let mut sums = [<AkitaField as WithAccumulator>::SumAccumulator::default(); 2];
        let mut weighted = [<AkitaField as WithAccumulator>::Accumulator::default(); 3];
        for (p, lo) in (0..full_pairs).zip(&lo_evals) {
            let q0 = base + 2 * p;
            // SAFETY: `CompactInc` initialized all `quads` slots as `[u64; 4]`; read before overwrite.
            let (ms0, ms1) = unsafe {
                (
                    chunk[2 * p].as_ptr().cast::<[u64; 4]>().read(),
                    chunk[2 * p + 1].as_ptr().cast::<[u64; 4]>().read(),
                )
            };
            let i0 = 4 * q0;
            let neg_byte = (neg_slice[i0 >> 6] >> (i0 & 63)) & 0xff;
            let b0 = RegPair {
                inc: bind_quad_akita(ms0, neg_byte & 0xf, &pos_w, &neg_w),
                wa: wa_at_quad(q0),
            };
            let b1 = RegPair {
                inc: bind_quad_akita(ms1, neg_byte >> 4, &pos_w, &neg_w),
                wa: wa_at_quad(q0 + 1),
            };
            chunk[2 * p] = MaybeUninit::new(b0);
            chunk[2 * p + 1] = MaybeUninit::new(b1);
            if (!b0.wa.is_zero() || !b1.wa.is_zero()) && (!b0.inc.is_zero() || !b1.inc.is_zero()) {
                accumulate_block_pair_02inf(
                    &mut sums,
                    &mut weighted,
                    (b0.inc, b1.inc),
                    (b0.wa, b1.wa),
                    lo,
                );
            }
        }
        if chunk_len % 2 == 1 {
            let p = full_pairs;
            let q0 = base + 2 * p;
            // SAFETY: same as above.
            let ms0 = unsafe { chunk[2 * p].as_ptr().cast::<[u64; 4]>().read() };
            let i0 = 4 * q0;
            let neg_bits = (neg_slice[i0 >> 6] >> (i0 & 63)) & 0xf;
            let b0 = RegPair {
                inc: bind_quad_akita(ms0, neg_bits, &pos_w, &neg_w),
                wa: wa_at_quad(q0),
            };
            chunk[2 * p] = MaybeUninit::new(b0);
            if !b0.wa.is_zero() && !b0.inc.is_zero() {
                accumulate_block_pair_02inf(
                    &mut sums,
                    &mut weighted,
                    (b0.inc, AkitaField::zero()),
                    (b0.wa, AkitaField::zero()),
                    &lo_evals[p],
                );
            }
        }
        [
            lt_hi[hi] * sums[0].reduce() + eq_hi[hi] * weighted[0].reduce(),
            lt_hi[hi] * sums[1].reduce() + eq_hi[hi] * weighted[1].reduce(),
            eq_hi[hi] * weighted[2].reduce(),
        ]
    });
    // SAFETY: every slot in `0..bound_len` was overwritten with a valid `RegPair<F>`.
    unsafe { inc.buf.set_len(bound_len) };
    drop_on_dedicated_thread("registers-val-compact-drop", (inc.neg, rd, eq_address));
    let evals_a = evals_02inf_to_023(expect_to_akita(previous_claim), evals_02inf);
    (inc.buf, expect_from_akita_evals(evals_a))
}

fn fused_dense_bind_and_message<F: JoltField>(
    src: &[RegPair<F>],
    dst_storage: Vec<RegPair<F>>,
    inc_tail: F,
    challenge: F,
    previous_claim: F,
    lt: &SplitLt<F>,
) -> (Vec<RegPair<F>>, [F; 3]) {
    let bound_len = src.len().div_ceil(2);
    let src_len = src.len();
    let dst = alloc_dense_buffer(dst_storage, bound_len);
    let bind_pair = |s0: RegPair<F>, s1: RegPair<F>| {
        let inc = if s0.inc == s1.inc {
            s0.inc
        } else {
            s0.inc + challenge * (s1.inc - s0.inc)
        };
        let wa = if s0.wa.is_zero() && s1.wa.is_zero() {
            F::zero()
        } else {
            s0.wa + challenge * (s1.wa - s0.wa)
        };
        RegPair { inc, wa }
    };
    if 2 * bound_len == src_len {
        let src_pairs = src.as_chunks::<2>().0;
        fused_bind_and_message_from(dst, bound_len, inc_tail, previous_claim, lt, |j| {
            let [s0, s1] = src_pairs[j];
            bind_pair(s0, s1)
        })
    } else {
        fused_bind_and_message_from(dst, bound_len, inc_tail, previous_claim, lt, |j| {
            let i0 = 2 * j;
            let s0 = src[i0];
            let s1 = if i0 + 1 < src_len {
                src[i0 + 1]
            } else {
                RegPair {
                    inc: inc_tail,
                    wa: F::zero(),
                }
            };
            bind_pair(s0, s1)
        })
    }
}

fn dense_message_evals<F: JoltField>(pairs: &[RegPair<F>], inc_tail: F, lt: &SplitLt<F>) -> [F; 3] {
    let half = pairs.len().div_ceil(2);
    let pair_at = |y: usize| -> ((F, F), (F, F)) {
        let p0 = pairs.get(2 * y).copied().unwrap_or(RegPair {
            inc: inc_tail,
            wa: F::zero(),
        });
        let p1 = pairs.get(2 * y + 1).copied().unwrap_or(RegPair {
            inc: inc_tail,
            wa: F::zero(),
        });
        ((p0.inc, p1.inc), (p0.wa, p1.wa))
    };
    #[cfg(feature = "parallel")]
    if half >= PARALLEL_ROUND_THRESHOLD {
        return triple_product_round_evals(
            half,
            |y| pair_at(y).0,
            |y| pair_at(y).1,
            |y| lt.pair(y),
        );
    }
    let mut acc = [F::Accumulator::default(); 3];
    for y in 0..half {
        let (inc, wa) = pair_at(y);
        if !(wa.0.is_zero() && wa.1.is_zero()) {
            accumulate_triple_product(&mut acc, inc, wa, lt.pair(y));
        }
    }
    acc.map(F::Accumulator::reduce)
}

fn rows_round0_evals<F: JoltField>(
    access: &BundleAccess<'_, RdIncRow>,
    rd: &[Option<u8>],
    eq_address: &[F],
    lt: &SplitLt<F>,
) -> Result<[F; 3], SumcheckError<F>> {
    let half = rd.len().div_ceil(2);
    let val = |j: usize| {
        rd.get(j)
            .copied()
            .flatten()
            .map_or(F::zero(), |k| eq_address[k as usize])
    };
    map_reduce_chunks(
        half,
        scan_chunk_size(half).max(PARALLEL_ROUND_THRESHOLD),
        |range| {
            let mut acc = [F::Accumulator::default(); 3];
            for y in range {
                let wa = (val(2 * y), val(2 * y + 1));
                if !wa.0.is_zero() || !wa.1.is_zero() {
                    let even = access.row(2 * y).map_err(|_| row_unavailable())?;
                    let odd = access.row(2 * y + 1).map_err(|_| row_unavailable())?;
                    accumulate_triple_product(
                        &mut acc,
                        (even.rd_inc.to_field::<F>(), odd.rd_inc.to_field::<F>()),
                        wa,
                        lt.pair(y),
                    );
                }
            }
            Ok(acc.map(F::Accumulator::reduce))
        },
        |left, right| Ok(add_evals(left?, right?)),
        || Ok([F::zero(); 3]),
    )
}

fn bind_rows_to_dense<F: JoltField>(
    store: &BundleStore<RdIncRow>,
    prefix_len: usize,
    tail: F,
    rd: &[Option<u8>],
    eq_address: &[F],
    challenge: F,
) -> Result<Vec<RegPair<F>>, SumcheckError<F>> {
    let none = eq_address.len();
    let side = none + 1;
    let value = |address: usize| eq_address.get(address).copied().unwrap_or(F::zero());
    let bound_wa: Vec<F> = (0..side * side)
        .map(|pair| {
            let lo = value(pair / side);
            lo + challenge * (value(pair % side) - lo)
        })
        .collect();
    let bound_len = prefix_len.max(rd.len()).div_ceil(2);
    let access = store.access();
    let address = |j: usize| rd.get(j).copied().flatten().map_or(none, usize::from);
    let inc_at = |j: usize| -> Result<F, SumcheckError<F>> {
        if j < prefix_len {
            Ok(access
                .row(j)
                .map_err(|_| row_unavailable())?
                .rd_inc
                .to_field::<F>())
        } else {
            Ok(tail)
        }
    };
    let bind_entry = |j: usize| -> Result<RegPair<F>, SumcheckError<F>> {
        let (lo_inc, hi_inc) = (inc_at(2 * j)?, inc_at(2 * j + 1)?);
        Ok(RegPair {
            inc: lo_inc + challenge * (hi_inc - lo_inc),
            wa: bound_wa[address(2 * j) * side + address(2 * j + 1)],
        })
    };
    #[cfg(feature = "parallel")]
    if bound_len >= PARALLEL_ROUND_THRESHOLD {
        return (0..bound_len).into_par_iter().map(bind_entry).collect();
    }
    (0..bound_len).map(bind_entry).collect()
}

impl<F: JoltField> ValueTail<F> for ValEvaluationKernel<F> {
    fn from_columns(
        rounds: RoundOrder,
        inc: Vec<F>,
        selector: Vec<F>,
        lt: SplitLt<F>,
    ) -> (Self, [F; 3]) {
        let pairs: Vec<_> = inc
            .into_iter()
            .zip(selector)
            .map(|(inc, wa)| RegPair { inc, wa })
            .collect();
        let inc_tail = F::zero();
        let evals = dense_message_evals(&pairs, inc_tail, &lt);
        let state = EvalState::Dense {
            pairs,
            scratch: Vec::new(),
            inc_tail,
        };
        (Self { rounds, state, lt }, evals)
    }
}

impl<F: JoltField> ValEvaluationKernel<F> {
    pub(super) fn scan(
        scanner: impl ValueScanner<F>,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersValEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersValEvaluation<F>>>, KernelError<F>>
    {
        let (address, cycle) = evaluation_point(&inputs)?;
        let _ = cycle_count(witness, cycle.len())?;
        let kernel = Self::start(scanner, address, cycle, F::zero())?;
        let _ = session.take::<SharedRdIndices>();
        let _ = session.take::<Box<dyn RegisterDestinations<F>>>();
        Ok(kernel)
    }

    fn bind_only(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        let state = mem::replace(&mut self.state, EvalState::Failed);
        match state {
            EvalState::UnboundRows {
                store,
                prefix_len,
                tail,
                rd,
                eq_address,
            } => {
                let pairs =
                    bind_rows_to_dense(&store, prefix_len, tail, &rd, &eq_address, challenge)?;
                self.state = EvalState::Dense {
                    pairs,
                    scratch: Vec::new(),
                    inc_tail: tail,
                };
            }
            EvalState::Dense {
                pairs,
                scratch,
                inc_tail,
            } => {
                let bound_len = pairs.len().div_ceil(2);
                let release_large = bound_len <= 1
                    && (pairs.capacity() >= OFF_THREAD_RELEASE_LEN
                        || scratch.capacity() >= OFF_THREAD_RELEASE_LEN);
                let (mut dst, released_scratch) = if release_large {
                    (Vec::with_capacity(bound_len), Some(scratch))
                } else {
                    (alloc_dense_buffer(scratch, bound_len), None)
                };
                for j in 0..bound_len {
                    let s0 = pairs[2 * j];
                    let s1 = pairs.get(2 * j + 1).copied().unwrap_or(RegPair {
                        inc: inc_tail,
                        wa: F::zero(),
                    });
                    dst.push(RegPair {
                        inc: s0.inc + challenge * (s1.inc - s0.inc),
                        wa: s0.wa + challenge * (s1.wa - s0.wa),
                    });
                }
                if let Some(old_scratch) = released_scratch {
                    drop_on_dedicated_thread("registers-val-drop", (pairs, old_scratch));
                    self.state = EvalState::Dense {
                        pairs: dst,
                        scratch: Vec::new(),
                        inc_tail,
                    };
                } else {
                    self.state = EvalState::Dense {
                        pairs: dst,
                        scratch: pairs,
                        inc_tail,
                    };
                }
            }
            #[cfg(all(feature = "parallel", feature = "akita"))]
            EvalState::CompactReady { .. } | EvalState::CompactBound1 { .. } => {
                return Err(row_unavailable());
            }
            EvalState::Failed => return Err(row_unavailable()),
        }
        self.lt.bind(challenge);
        self.rounds.advance();
        Ok(())
    }

    fn round_message(
        &mut self,
        bind: Option<F>,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        let evals = match bind {
            None => match mem::replace(&mut self.state, EvalState::Failed) {
                EvalState::UnboundRows {
                    store,
                    prefix_len,
                    tail,
                    rd,
                    eq_address,
                } => {
                    #[cfg(all(feature = "parallel", feature = "akita"))]
                    if tail.is_zero() && prefix_len >= ROUND0_COMPACT_MIN_LEN {
                        if let Some((lt_lo, lt_hi, eq_hi)) =
                            self.lt.split().filter(|(lt_lo, ..)| {
                                lt_lo.len() >= 64 && lt_lo.len().is_multiple_of(64)
                            })
                        {
                            let _span =
                                tracing::info_span!("RegistersValEvaluation::round0_compact")
                                    .entered();
                            if let Some((inc, rd_compact, evals)) = precompute_round0_compact(
                                &store,
                                prefix_len,
                                &rd,
                                &eq_address,
                                (lt_lo, lt_hi, eq_hi),
                            )? {
                                if rd.capacity() >= OFF_THREAD_RELEASE_LEN {
                                    drop_on_dedicated_thread("registers-val-rd-drop", rd);
                                }
                                self.state = EvalState::CompactReady {
                                    inc,
                                    rd: rd_compact,
                                    eq_address,
                                };
                                return Ok(UnivariatePoly::from_evals_and_hint(
                                    previous_claim,
                                    &evals,
                                ));
                            }
                        }
                    }
                    let evals = rows_round0_evals(&store.access(), &rd, &eq_address, &self.lt)?;
                    self.state = EvalState::UnboundRows {
                        store,
                        prefix_len,
                        tail,
                        rd,
                        eq_address,
                    };
                    evals
                }
                other => {
                    self.state = other;
                    return Err(row_unavailable().into());
                }
            },
            Some(challenge) => {
                self.lt.bind(challenge);
                self.rounds.advance();
                match mem::replace(&mut self.state, EvalState::Failed) {
                    #[cfg(all(feature = "parallel", feature = "akita"))]
                    EvalState::CompactReady {
                        inc,
                        rd,
                        eq_address,
                    } => {
                        let _span =
                            tracing::info_span!("RegistersValEvaluation::lazy_round1").entered();
                        let evals = lazy_round1_from_compact(
                            &inc,
                            &rd,
                            &eq_address,
                            challenge,
                            previous_claim,
                            &self.lt,
                        );
                        self.state = EvalState::CompactBound1 {
                            inc,
                            rd,
                            eq_address,
                            r0: challenge,
                        };
                        evals
                    }
                    #[cfg(all(feature = "parallel", feature = "akita"))]
                    EvalState::CompactBound1 {
                        inc,
                        rd,
                        eq_address,
                        r0,
                    } => {
                        let _span =
                            tracing::info_span!("RegistersValEvaluation::fused_round2").entered();
                        let (pairs, evals) = fused_round2_from_compact_bound1(
                            inc,
                            rd,
                            eq_address,
                            (r0, challenge),
                            previous_claim,
                            &self.lt,
                        );
                        self.state = EvalState::Dense {
                            pairs,
                            scratch: Vec::new(),
                            inc_tail: F::zero(),
                        };
                        evals
                    }
                    EvalState::Dense {
                        pairs,
                        scratch,
                        inc_tail,
                    } => {
                        let _span =
                            tracing::info_span!("RegistersValEvaluation::fused_dense_round")
                                .entered();
                        let (next_pairs, evals) = fused_dense_bind_and_message(
                            &pairs,
                            scratch,
                            inc_tail,
                            challenge,
                            previous_claim,
                            &self.lt,
                        );
                        self.state = EvalState::Dense {
                            pairs: next_pairs,
                            scratch: pairs,
                            inc_tail,
                        };
                        evals
                    }
                    EvalState::UnboundRows {
                        store,
                        prefix_len,
                        tail,
                        rd,
                        eq_address,
                    } => {
                        let pairs = bind_rows_to_dense(
                            &store,
                            prefix_len,
                            tail,
                            &rd,
                            &eq_address,
                            challenge,
                        )?;
                        let evals = dense_message_evals(&pairs, tail, &self.lt);
                        self.state = EvalState::Dense {
                            pairs,
                            scratch: Vec::new(),
                            inc_tail: tail,
                        };
                        evals
                    }
                    EvalState::Failed => return Err(row_unavailable().into()),
                }
            }
        };

        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }
}

impl<F: JoltField> ProveRounds<F, SumcheckKernelError<F>> for ValEvaluationKernel<F> {
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        let message = self.round_message(bind, previous_claim)?;
        self.rounds.record_message();
        Ok(message)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        Ok(self.bind_only(bind)?)
    }
}

impl<F: JoltField> SumcheckKernel<F> for ValEvaluationKernel<F> {
    type Relation = RegistersValEvaluation<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RegistersValEvaluationOutputClaims<F>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let EvalState::Dense {
            pairs, inc_tail, ..
        } = &self.state
        else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "increment table absent after full binding",
            });
        };
        debug_assert!(pairs.len() <= 1);
        let (rd_inc, rd_wa) = pairs
            .first()
            .map_or((*inc_tail, F::zero()), |pair| (pair.inc, pair.wa));
        Ok(RegistersValEvaluationOutputClaims { rd_inc, rd_wa })
    }

    /// Pin the split-LT tables to the verifier's scalar path: the fully bound
    /// LT value must equal `derive_output_term(LtCycle)`.
    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let id = JoltDerivedId::from(RegistersValEvaluationPublic::LtCycle);
        pin_derived_term(
            relation,
            id,
            input_points,
            output_points,
            challenges,
            self.lt.final_value(),
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use jolt_claims::protocols::jolt::geometry::dimensions::{
        TraceDimensions, REGISTER_ADDRESS_BITS,
    };
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_claims::NoChallenges;
    use jolt_field::Fr;
    use jolt_poly::Polynomial;
    use jolt_verifier::stages::stage5::registers_val_evaluation::{
        RegistersValEvaluation, RegistersValEvaluationInputClaims,
    };
    use jolt_witness::{collect_bundles, JoltWitnessOracle};

    use super::super::registers_read_write::test_support::{
        assert_kernel_parity_with_session, assert_nontrivial, challenge_sequence,
        structured_fixture, TraceFixture,
    };
    use super::super::registers_read_write::{RegisterCycleRow, SharedRdIndices};
    use super::OptimizedRegistersValEvaluation;
    #[cfg(all(feature = "parallel", feature = "akita"))]
    use super::RdIncRow;
    use crate::ProofSession;

    enum IndexSource {
        Collect,
        /// Reclaimed from a session carry parked by stage 4.
        Parked,
        /// A stale (wrong-length) carry is parked; `prepare` must fall back
        /// to collecting.
        StaleParked,
    }

    fn run_parity(fixture: TraceFixture, log_t: usize, seed: u64, source: &IndexSource) {
        fixture.with_plane(log_t, |backend| {
            let relation = RegistersValEvaluation::<Fr>::new(TraceDimensions::new(log_t));
            let point = challenge_sequence(REGISTER_ADDRESS_BITS + log_t, seed ^ 0x3C3C);
            let grid = JoltWitnessOracle::<Fr>::oracle_table(
                backend,
                JoltPolynomialId::Virtual(JoltVirtualPolynomial::RegistersVal),
            )
            .unwrap();
            let input_claim = Polynomial::new(grid).evaluate(&point);
            assert_nontrivial(input_claim);

            let mut session = ProofSession::default();
            match source {
                IndexSource::Collect => {}
                IndexSource::Parked => {
                    let rows: Vec<RegisterCycleRow> = collect_bundles(backend, 1 << log_t).unwrap();
                    session.park(SharedRdIndices::new(
                        rows.iter().map(|row| row.rd.map(|(k, ..)| k)).collect(),
                        1 << log_t,
                    ));
                }
                IndexSource::StaleParked => {
                    session.park(SharedRdIndices::new(
                        vec![None; (1 << log_t) + 1],
                        (1 << log_t) + 1,
                    ));
                }
            }

            let claims = RegistersValEvaluationInputClaims {
                registers_val: input_claim,
            };
            let points = RegistersValEvaluationInputClaims {
                registers_val: point,
            };
            let round_challenges = challenge_sequence(log_t, seed);
            assert_kernel_parity_with_session(
                &mut session,
                &OptimizedRegistersValEvaluation,
                backend,
                &relation,
                &claims,
                &points,
                &NoChallenges::default(),
                input_claim,
                &round_challenges,
            );
        });
    }

    #[test]
    fn zero_suffix_boundaries_match_reference() {
        for prefix in [1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32] {
            run_parity(
                structured_fixture(prefix),
                5,
                601 + prefix as u64,
                &IndexSource::Parked,
            );
        }
    }

    #[test]
    fn parity_structured_odd_log_t() {
        run_parity(structured_fixture(8), 3, 53, &IndexSource::Collect);
    }

    #[test]
    fn parity_structured_even_log_t() {
        run_parity(structured_fixture(16), 4, 59, &IndexSource::Collect);
    }

    #[test]
    fn parity_minimal_padded_trace() {
        let mut fixture = TraceFixture::new();
        fixture.op(Some(4), Some(1), None);
        fixture.op(Some(4), Some(4), Some(4));
        fixture.op(None, Some(4), None);
        run_parity(fixture, 2, 61, &IndexSource::Collect);
    }

    #[test]
    fn parity_single_cycle_round() {
        let mut fixture = TraceFixture::new();
        fixture.op(Some(11), Some(11), None);
        fixture.op(Some(11), None, Some(11));
        run_parity(fixture, 1, 67, &IndexSource::Collect);
    }

    #[test]
    fn parity_with_parked_indices() {
        run_parity(structured_fixture(8), 3, 71, &IndexSource::Parked);
    }

    #[test]
    fn parity_with_stale_parked_indices_falls_back() {
        run_parity(structured_fixture(8), 3, 73, &IndexSource::StaleParked);
    }

    /// Stage 5's side of the `rd` handoff, at 2^13 cycles with Fr, the first
    /// 5000 before the constant suffix: the indices stage 4 parked, moved in
    /// and counted once (10000 bytes), the 128-entry address eq table (4096),
    /// the 129²-entry bound address-pair table (532512), the split LT tables
    /// of 2^6 and twice 2^7 entries with the 2^7-entry dense table their
    /// switch builds beside them (14336), and 2500 64-byte increment–address
    /// pairs reserved at the 360-byte fallible-collect allowance each.
    #[test]
    fn peak_bytes_holds_the_parked_rd_indices_once() {
        assert_eq!(
            OptimizedRegistersValEvaluation::peak_bytes::<Fr>(13, 5000),
            Some(10_000 + 4_096 + 532_512 + 14_336 + 900_000)
        );
    }

    #[cfg(all(feature = "parallel", feature = "akita"))]
    #[test]
    fn compact_precompute_and_fused_rounds_match_dense_reference() {
        use super::{
            mul_i128_akita, precompute_round0_compact, EvalState, SplitLt, ValEvaluationKernel,
        };
        use crate::optimized::support::{BundleStore, RoundOrder};
        use crate::SumcheckKernel;
        use jolt_field::{One, Prime128Offset6A23801F as AkitaField, Ring, Zero};
        use jolt_poly::{EqPolynomial, UnivariatePoly};
        use jolt_sumcheck::ProveRounds;
        use jolt_verifier::stages::stage5::registers_val_evaluation::RegistersValEvaluationInputClaims;
        use jolt_witness::witnesses::RdInc;

        let sample_a = AkitaField::from_u128(0xdead_beef_cafe_babe_0123_4567_89ab_cdef);
        for n in [
            i128::MIN,
            -i128::from(u64::MAX) - 1,
            -i128::from(u64::MAX),
            -1,
            0,
            1,
            i128::from(u64::MAX),
            i128::MAX,
        ] {
            assert_eq!(
                mul_i128_akita(sample_a, n),
                sample_a * AkitaField::from_i128(n)
            );
        }

        let log_t = 12usize;
        let cycles = 1usize << log_t;
        let r_cycle = challenge_sequence::<AkitaField>(log_t, 0x2222);
        for (case_idx, (prefix_len, rd_len, addr0, ch01)) in [
            (257, 255, None, None),
            (
                255,
                260,
                Some(AkitaField::zero()),
                Some((AkitaField::zero(), AkitaField::one())),
            ),
            (
                192,
                192,
                Some(AkitaField::one()),
                Some((AkitaField::one(), AkitaField::zero())),
            ),
            (
                258,
                259,
                Some(-AkitaField::one()),
                Some((-AkitaField::one(), -AkitaField::one())),
            ),
            (259, 260, None, None),
        ]
        .into_iter()
        .enumerate()
        {
            let mut r_address =
                challenge_sequence::<AkitaField>(REGISTER_ADDRESS_BITS, 0x1111 + case_idx as u64);
            if let Some(a0) = addr0 {
                r_address[0] = a0;
            }
            let mut challenges = challenge_sequence::<AkitaField>(log_t, 0x3333 + case_idx as u64);
            if let Some((c0, c1)) = ch01 {
                (challenges[0], challenges[1]) = (c0, c1);
            }
            let eq_address = EqPolynomial::<AkitaField>::evals(&r_address, None);
            let mut rows = vec![RdIncRow { rd_inc: RdInc(0) }; cycles];
            for (c, row) in rows.iter_mut().take(prefix_len).enumerate() {
                row.rd_inc = RdInc(match c % 5 {
                    0 => 0,
                    1 => i128::from(u64::MAX),
                    2 => -i128::from(u64::MAX),
                    3 => (c as i128) * 1_000_003 + 7,
                    _ => -((c as i128) * 999_983 + 11),
                });
            }
            let mut rd: Vec<Option<u8>> = (0..rd_len)
                .map(|c| (c % 5 != 0).then_some((c % (1 << REGISTER_ADDRESS_BITS)) as u8))
                .collect();
            rd.truncate(rd.iter().rposition(Option::is_some).map_or(0, |i| i + 1));

            let lt_init = SplitLt::new(&r_cycle);
            let (lt_lo, lt_hi, eq_hi) = lt_init.split().unwrap();
            if case_idx == 0 {
                let mut wide = rows.clone();
                wide[17].rd_inc = RdInc(i128::from(u64::MAX) + 1);
                assert!(precompute_round0_compact(
                    &BundleStore::Retained(wide),
                    prefix_len,
                    &rd,
                    &eq_address,
                    (lt_lo, lt_hi, eq_hi)
                )
                .unwrap()
                .is_none());
            }
            let store = BundleStore::Retained(rows.clone());
            let (compact_inc, rd_compact, r0_evals) = precompute_round0_compact(
                &store,
                prefix_len,
                &rd,
                &eq_address,
                (lt_lo, lt_hi, eq_hi),
            )
            .unwrap()
            .unwrap();
            let mut claim: AkitaField = (0..(cycles / 2))
                .map(|y| {
                    let (lt0, lt1) = lt_init.pair(y);
                    let wa = |i: usize| {
                        rd.get(i)
                            .copied()
                            .flatten()
                            .map_or(AkitaField::zero(), |k| eq_address[k as usize])
                    };
                    AkitaField::from_i128(rows[2 * y].rd_inc.0) * wa(2 * y) * lt0
                        + AkitaField::from_i128(rows[2 * y + 1].rd_inc.0) * wa(2 * y + 1) * lt1
                })
                .sum();
            let mut ref_k = ValEvaluationKernel {
                rounds: RoundOrder::new(log_t),
                state: EvalState::UnboundRows {
                    store: BundleStore::Retained(rows),
                    prefix_len,
                    tail: AkitaField::zero(),
                    rd,
                    eq_address: eq_address.clone(),
                },
                lt: SplitLt::new(&r_cycle),
            };
            let mut opt_rounds = RoundOrder::new(log_t);
            opt_rounds.record_message();
            let mut opt_k = ValEvaluationKernel {
                rounds: opt_rounds,
                state: EvalState::CompactReady {
                    inc: compact_inc,
                    rd: rd_compact,
                    eq_address,
                },
                lt: SplitLt::new(&r_cycle),
            };
            let opt0 = UnivariatePoly::from_evals_and_hint(claim, &r0_evals);
            assert_eq!(ref_k.prove_round(None, 0, claim).unwrap(), opt0);
            claim = opt0.evaluate(challenges[0]);
            for round in 1..log_t {
                let opt_p = opt_k
                    .prove_round(Some(challenges[round - 1]), round, claim)
                    .unwrap();
                assert_eq!(
                    ref_k
                        .prove_round(Some(challenges[round - 1]), round, claim)
                        .unwrap(),
                    opt_p
                );
                claim = opt_p.evaluate(challenges[round]);
            }
            ref_k.finish_rounds(challenges[log_t - 1]).unwrap();
            opt_k.finish_rounds(challenges[log_t - 1]).unwrap();
            let dummy = RegistersValEvaluationInputClaims {
                registers_val: AkitaField::zero(),
            };
            assert_eq!(
                ref_k.output_claims(&dummy).unwrap(),
                opt_k.output_claims(&dummy).unwrap()
            );
        }
    }

    #[test]
    fn split_chunks_parallel_and_serial_match_direct_oracle() {
        use super::{fused_dense_bind_and_message, RegPair, SplitLt};
        use jolt_field::{One, Ring, Zero};
        use jolt_poly::{LtPolynomial, UnivariatePoly};

        let bind_dense = |v: &[Fr], r: Fr, tail: Fr| -> Vec<Fr> {
            (0..v.len().div_ceil(2))
                .map(|j| {
                    let a = v[2 * j];
                    let b = v.get(2 * j + 1).copied().unwrap_or(tail);
                    a + r * (b - a)
                })
                .collect()
        };
        let direct_poly = |inc: &[Fr], wa: &[Fr], lt: &[Fr], inc_tail: Fr| -> UnivariatePoly<Fr> {
            let mut s = [Fr::zero(); 4];
            for y in 0..inc.len().div_ceil(2) {
                let i0 = inc[2 * y];
                let i1 = inc.get(2 * y + 1).copied().unwrap_or(inc_tail);
                let w0 = wa[2 * y];
                let w1 = wa.get(2 * y + 1).copied().unwrap_or(Fr::zero());
                let (l0, l1) = (lt[2 * y], lt[2 * y + 1]);
                let (di, dw, dl) = (i1 - i0, w1 - w0, l1 - l0);
                for (t, slot) in s.iter_mut().enumerate() {
                    let tf = Fr::from_u64(t as u64);
                    *slot += (i0 + tf * di) * (w0 + tf * dw) * (l0 + tf * dl);
                }
            }
            UnivariatePoly::from_evals_and_hint(s[0] + s[1], &[s[0], s[2], s[3]])
        };

        for (case_idx, (log_t, init_len, inc_tail)) in [
            (14usize, 16_384usize, Fr::zero()),
            (12usize, 2_045usize, Fr::from_u64(13)),
        ]
        .into_iter()
        .enumerate()
        {
            let r_cycle = challenge_sequence::<Fr>(log_t, 0x5100 + case_idx as u64);
            let r_bind = Fr::from_u64(37 + case_idx as u64 * 19);
            let lt_full = LtPolynomial::evaluations(&r_cycle);
            let lt_bound = bind_dense(&lt_full, r_bind, Fr::zero());
            let mut split_lt = SplitLt::new(&r_cycle);
            split_lt.bind(r_bind);
            assert!(split_lt.split().is_some_and(|(lo, ..)| lo.len() >= 16));

            let inc_in: Vec<Fr> = (0..init_len)
                .map(|j| Fr::from_u64((j as u64).wrapping_mul(17).wrapping_add(3)))
                .collect();
            let wa_in: Vec<Fr> = (0..init_len)
                .map(|j| {
                    if j % 5 == 0 {
                        Fr::zero()
                    } else {
                        Fr::from_u64((j as u64).wrapping_mul(29).wrapping_add(11))
                    }
                })
                .collect();
            let pairs_in: Vec<RegPair<Fr>> = inc_in
                .iter()
                .zip(&wa_in)
                .map(|(&inc, &wa)| RegPair { inc, wa })
                .collect();

            let inc_bound = bind_dense(&inc_in, r_bind, inc_tail);
            let wa_bound = bind_dense(&wa_in, r_bind, Fr::zero());
            let expected_poly = direct_poly(&inc_bound, &wa_bound, &lt_bound, inc_tail);
            let previous_claim =
                expected_poly.evaluate(Fr::zero()) + expected_poly.evaluate(Fr::one());
            assert_nontrivial(previous_claim);

            let (got_pairs, got_evals) = fused_dense_bind_and_message(
                &pairs_in,
                Vec::new(),
                inc_tail,
                r_bind,
                previous_claim,
                &split_lt,
            );
            assert_eq!(
                UnivariatePoly::from_evals_and_hint(previous_claim, &got_evals),
                expected_poly
            );
            assert_eq!(got_pairs.len(), inc_bound.len());
            for (j, pair) in got_pairs.iter().enumerate() {
                assert_eq!((pair.inc, pair.wa), (inc_bound[j], wa_bound[j]));
            }
        }
    }
}
