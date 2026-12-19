use std::ops::Range;
use std::sync::Arc;

use akita_algebra::ntt::butterfly::inverse_ntt;
use akita_algebra::tables::q128_primes;
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, DigitMontLut, MontCoeff};
use akita_error::AkitaError;
use akita_pcs::custom_source::CommitInnerPlan;
use jolt_field::Fp128x8i32;
use rayon::prelude::*;

use super::digit_windows::{flush_digit_accumulators, DigitAccumulator, DigitWindows};
use super::one_hot_ntt::OneHotNtt;
use super::source::{PackedK16Layout, TraceOneHotColumn};
use super::traversal::{row_is_committed, visit_segment_ring_row_range};
use super::MAX_WIDE_ACCUMULATIONS;
use crate::AkitaField;

const DIGIT_LIMBS: usize = 8;
const DIGIT_BITS: usize = 16;
pub(super) const MAX_NTT_POSITIONS: usize = 252;
const LIB_DOT_BATCH: usize = 6;
const DOT_BATCH: usize = if cfg!(all(
    feature = "metal",
    target_os = "macos",
    target_arch = "aarch64"
)) {
    12
} else {
    LIB_DOT_BATCH
};
const COLUMN_TILE: usize = 4;
const COMMIT_RING_DIMENSION: usize = 512;
const COMMIT_ONE_HOT_K: usize = 16;
const MAX_ACCUMULATED_POSITIONS: usize =
    (MAX_WIDE_ACCUMULATIONS / (COMMIT_RING_DIMENSION / COMMIT_ONE_HOT_K) / MAX_NTT_POSITIONS)
        * MAX_NTT_POSITIONS;
const NTT_MIN_SHIFTS_PER_RING: usize = 10;
const _: () = assert!(MAX_NTT_POSITIONS.is_multiple_of(DOT_BATCH));
const _: () = assert!(MAX_ACCUMULATED_POSITIONS >= MAX_NTT_POSITIONS);
const _: () = assert!(
    std::mem::size_of::<MontCoeff<i32>>() == std::mem::size_of::<i32>()
        && std::mem::align_of::<MontCoeff<i32>>() == std::mem::align_of::<i32>()
);
type NttRing<const D: usize> = CyclotomicCrtNtt<i32, 1, D>;
/// A matrix row's base-2^16 limbs in the NTT domain, in the kernel's lane
/// order: one vector of rings per limb.
pub(super) type MatrixLimbs<const D: usize> = [Vec<NttRing<D>>; DIGIT_LIMBS];

#[derive(Clone, Copy)]
struct PackedK16Col {
    plane: u8,
    shift: u8,
    is_ram: bool,
}

fn packed_k16_cols(layout: PackedK16Layout, num_columns: usize) -> Option<Vec<PackedK16Col>> {
    if !layout.is_valid(num_columns) {
        return None;
    }
    let (inst, bc, ram) = (
        layout.instruction_cols,
        layout.bytecode_cols,
        layout.ram_cols,
    );
    Some(
        (0..num_columns)
            .map(|col| {
                if col < inst {
                    let s = 4 * (inst - 1 - col);
                    PackedK16Col {
                        plane: u8::from(s < 64),
                        shift: (s & 63) as u8,
                        is_ram: false,
                    }
                } else if col < inst + bc {
                    PackedK16Col {
                        plane: 2,
                        shift: (4 * (bc - 1 - (col - inst))) as u8,
                        is_ram: false,
                    }
                } else {
                    PackedK16Col {
                        plane: 3,
                        shift: (4 * (ram - 1 - (col - inst - bc))) as u8,
                        is_ram: true,
                    }
                }
            })
            .collect(),
    )
}

#[inline(always)]
fn center_ring<const D: usize>(ring: &mut [MontCoeff<i32>; D], p: i32) {
    let half = p / 2;
    for coeff in ring.iter_mut() {
        let mut v = coeff.raw();
        if v > half {
            v -= p;
        } else if v < -half {
            v += p;
        }
        *coeff = MontCoeff::from_raw(v);
    }
}

#[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
#[expect(
    unsafe_code,
    reason = "NEON centered pointwise dot (1..=12 products); slice bounds and D % 8 == 0 checked below"
)]
fn add_assign_pointwise_dot_centered<const D: usize>(
    acc: &mut NttRing<D>,
    lhs: &[NttRing<D>],
    rhs: &[NttRing<D>],
    params: &CrtNttParamSet<i32, 1, D>,
) {
    use std::arch::aarch64::*;

    /// # Safety
    ///
    /// `COUNT <= DOT_BATCH`, `d % 8 == 0`, `acc` is valid for `d` writable `i32`s,
    /// and each `lhs[..COUNT]` / `rhs[..COUNT]` is valid for `d` readable `i32`s
    /// without aliasing `acc`.
    #[inline(always)]
    unsafe fn dot_count<const COUNT: usize>(
        acc: *mut i32,
        lhs: &[*const i32; DOT_BATCH],
        rhs: &[*const i32; DOT_BATCH],
        d: usize,
        p: i32,
        pinv: i32,
    ) {
        // SAFETY: NEON is part of the aarch64 baseline, and every load and
        // store covers 4 lanes at offset `i` or `i + 4` with `i + 8 <= d`,
        // inside the extents this function's contract guarantees.
        unsafe {
            let p_d = vdup_n_s32(p);
            let pinv_d = vdup_n_s32(pinv);
            let vp = vdupq_n_s32(p);
            let vnegp = vdupq_n_s32(-p);
            let mut i = 0usize;
            // Both operands are centered in [-(p-1)/2, (p-1)/2] with p < 2^30:
            //   |sum| <= 12 * (p/2)^2 < 3 * 2^60
            //   |sum - corr * p| < 3 * 2^60 + 2^31 * p < 5 * 2^60 < i64::MAX
            //   |res| = |(sum - corr * p) >> 32| <= 1.25 * p < 2 * p < 2^31
            // One conditional +/- p maps `res` into (-p, p), and a second maps
            // `acc + res` in (-2p, 2p) back into (-p, p).
            while i + 8 <= d {
                let mut lo0 = vdupq_n_s64(0);
                let mut hi0 = vdupq_n_s64(0);
                let mut lo1 = vdupq_n_s64(0);
                let mut hi1 = vdupq_n_s64(0);
                for prod in 0..COUNT {
                    let l0 = vld1q_s32(lhs[prod].add(i));
                    let r0 = vld1q_s32(rhs[prod].add(i));
                    let l1 = vld1q_s32(lhs[prod].add(i + 4));
                    let r1 = vld1q_s32(rhs[prod].add(i + 4));
                    lo0 = vmlal_s32(lo0, vget_low_s32(l0), vget_low_s32(r0));
                    hi0 = vmlal_high_s32(hi0, l0, r0);
                    lo1 = vmlal_s32(lo1, vget_low_s32(l1), vget_low_s32(r1));
                    hi1 = vmlal_high_s32(hi1, l1, r1);
                }
                for (off, lo, hi) in [(i, lo0, hi0), (i + 4, lo1, hi1)] {
                    let lc = vmull_s32(vmul_s32(vmovn_s64(lo), pinv_d), p_d);
                    let hc = vmull_s32(vmul_s32(vmovn_s64(hi), pinv_d), p_d);
                    let res = vcombine_s32(
                        vshrn_n_s64::<32>(vsubq_s64(lo, lc)),
                        vshrn_n_s64::<32>(vsubq_s64(hi, hc)),
                    );
                    let res = vsubq_s32(
                        res,
                        vandq_s32(vreinterpretq_s32_u32(vcgeq_s32(res, vp)), vp),
                    );
                    let res = vaddq_s32(
                        res,
                        vandq_s32(vreinterpretq_s32_u32(vcleq_s32(res, vnegp)), vp),
                    );
                    let a = vld1q_s32(acc.add(off));
                    let s = vaddq_s32(a, res);
                    let s = vsubq_s32(s, vandq_s32(vreinterpretq_s32_u32(vcgeq_s32(s, vp)), vp));
                    let s = vaddq_s32(s, vandq_s32(vreinterpretq_s32_u32(vcleq_s32(s, vnegp)), vp));
                    vst1q_s32(acc.add(off), s);
                }
                i += 8;
            }
        }
    }

    assert_eq!(lhs.len(), rhs.len(), "pointwise dot length mismatch");
    assert!(
        lhs.len() <= DOT_BATCH,
        "pointwise dot exceeds centered lazy reduction bound"
    );
    assert!(D.is_multiple_of(8), "centered NEON dot requires D % 8 == 0");
    let count = lhs.len();
    if count == 0 {
        return;
    }
    let ptrs = |slice: &[NttRing<D>]| -> [*const i32; DOT_BATCH] {
        std::array::from_fn(|i| {
            slice
                .get(i)
                .map_or(std::ptr::null(), |e| e.limbs[0].as_ptr().cast::<i32>())
        })
    };
    let (lhs_ptrs, rhs_ptrs) = (ptrs(lhs), ptrs(rhs));
    let prime = params.primes[0];
    let acc_ptr = acc.limbs[0].as_mut_ptr().cast::<i32>();
    macro_rules! dispatch_dot {
        ($($n:literal),+) => {
            match count {
                $($n => dot_count::<$n>(acc_ptr, &lhs_ptrs, &rhs_ptrs, D, prime.p, prime.pinv),)+
                _ => unreachable!("count bounded by DOT_BATCH"),
            }
        };
    }
    // SAFETY: `count <= DOT_BATCH`, first `count` pointers point to valid `D`-element
    // `i32` arrays, `acc_ptr` is disjoint, and `D % 8 == 0`.
    unsafe { dispatch_dot!(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12) };
}

pub(super) struct PreparedNttCommit<'a, const D: usize> {
    params: CrtNttParamSet<i32, 1, D>,
    lut: DigitMontLut<i32, 1>,
    one_hot: Option<OneHotNtt>,
    matrix: Arc<MatrixLimbs<D>>,
    coefficients: &'a [CyclotomicRing<AkitaField, D>],
}

impl<'a, const D: usize> PreparedNttCommit<'a, D> {
    pub(super) fn admits(source: &TraceOneHotColumn, plan: CommitInnerPlan) -> bool {
        D == COMMIT_RING_DIMENSION
            && source.one_hot_k == COMMIT_ONE_HOT_K
            && plan.n_a == 1
            && plan.num_digits_inner == 1
    }

    pub(super) fn is_admitted(source: &TraceOneHotColumn, plan: CommitInnerPlan) -> bool {
        Self::admission(source, plan).is_some()
    }

    fn admission(
        source: &TraceOneHotColumn,
        plan: CommitInnerPlan,
    ) -> Option<(usize, CrtNttParamSet<i32, 1, D>)> {
        if !Self::admits(source, plan) {
            return None;
        }
        let active_positions = plan.num_positions_per_block.min(
            source
                .rows
                .nonzero_prefix_len()
                .div_ceil(D / source.one_hot_k),
        );
        if active_positions < 32 {
            return None;
        }
        let params = CrtNttParamSet::new([q128_primes()[0]]);
        if params.pointwise_dot_batch_size() != LIB_DOT_BATCH || params.primes[0].p >= (1 << 30) {
            return None;
        }
        // Every integer convolution coefficient is bounded by
        // positions * (D/K) * (2^16-1), so one small prime suffices when we
        // reconstruct every `MAX_NTT_POSITIONS` positions.
        let coefficient_bound = MAX_NTT_POSITIONS * (D / source.one_hot_k) * 65535;
        if coefficient_bound as u64 >= params.primes[0].p as u64 / 2 {
            return None;
        }
        Some((active_positions, params))
    }

    fn matrix_limbs(
        params: &CrtNttParamSet<i32, 1, D>,
        one_hot: Option<&OneHotNtt>,
        matrix_row: &[CyclotomicRing<AkitaField, D>],
    ) -> MatrixLimbs<D> {
        let _span = tracing::info_span!("trace_onehot_commit_prepare_ntt").entered();
        let p = params.primes[0].p;
        std::array::from_fn(|limb| {
            matrix_row
                .par_iter()
                .map(|ring| {
                    let digits = std::array::from_fn(|j| {
                        ((ring.coeffs[j].to_canonical_u128() >> (limb * DIGIT_BITS)) & 65535)
                            as i128
                    });
                    let mut ring = NttRing::from_centered_coefficients(&digits, params);
                    center_ring(&mut ring.limbs[0], p);
                    if let Some(one_hot) = one_hot {
                        one_hot.to_lane_order(&mut ring.limbs[0]);
                    }
                    ring
                })
                .collect()
        })
    }

    #[cfg(any(test, not(all(feature = "metal", target_os = "macos"))))]
    pub(super) fn new(
        source: &TraceOneHotColumn,
        plan: CommitInnerPlan,
        matrix_row: &'a [CyclotomicRing<AkitaField, D>],
    ) -> Option<Self> {
        Self::new_with_cached(source, plan, matrix_row, None)
    }

    pub(super) fn new_with_cached(
        source: &TraceOneHotColumn,
        plan: CommitInnerPlan,
        matrix_row: &'a [CyclotomicRing<AkitaField, D>],
        cached: Option<Arc<MatrixLimbs<D>>>,
    ) -> Option<Self> {
        let (active_positions, params) = Self::admission(source, plan)?;
        let lut = DigitMontLut::new_with_digit_bound(&params, 2);
        let one_hot = OneHotNtt::new(&params, &lut);
        let active_row = matrix_row.get(..active_positions)?;
        let matrix = cached.unwrap_or_else(|| {
            let row = if cfg!(all(feature = "metal", target_os = "macos")) {
                matrix_row
                    .get(..plan.num_positions_per_block)
                    .unwrap_or(active_row)
            } else {
                active_row
            };
            Arc::new(Self::matrix_limbs(&params, one_hot.as_ref(), row))
        });
        Some(Self {
            params,
            lut,
            one_hot,
            matrix,
            coefficients: matrix_row,
        })
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn matrix_arc(&self) -> Arc<MatrixLimbs<D>> {
        Arc::clone(&self.matrix)
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(super) fn active_coefficients(&self) -> &'a [CyclotomicRing<AkitaField, D>] {
        let len = self.matrix[0].len().min(self.coefficients.len());
        &self.coefficients[..len]
    }

    pub(super) fn new_scratch(source: &TraceOneHotColumn) -> NttCommitScratch<D> {
        NttCommitScratch::<D>::new(source)
    }

    pub(super) fn commit_part(
        &self,
        source: &TraceOneHotColumn,
        block_ring_start: usize,
        rings: Range<usize>,
    ) -> Result<Vec<CyclotomicRing<AkitaField, D>>, AkitaError> {
        let mut scratch = Self::new_scratch(source);
        let mut result = vec![CyclotomicRing::zero(); source.rows.num_columns()];
        self.commit_part_into(&mut scratch, source, block_ring_start, rings, &mut result)?;
        self.finish_block(&mut scratch, &mut result);
        Ok(result)
    }

    /// Accumulates `rings` of one trace block into `scratch`, deferring NTT
    /// reconstruction until `MAX_NTT_POSITIONS` have accumulated and flushing
    /// digit accumulators into `result` when they reach `MAX_ACCUMULATED_POSITIONS`.
    /// Callers must call [`Self::finish_block`] before switching blocks or
    /// reading `result`.
    pub(super) fn commit_part_into(
        &self,
        scratch: &mut NttCommitScratch<D>,
        source: &TraceOneHotColumn,
        block_ring_start: usize,
        rings: Range<usize>,
        result: &mut [CyclotomicRing<AkitaField, D>],
    ) -> Result<(), AkitaError> {
        debug_assert_eq!(scratch.buffered, 0);
        let mut cursor = rings.start;
        while cursor < rings.end {
            let room_ntt = MAX_NTT_POSITIONS - scratch.ntt_positions;
            let room_acc = MAX_ACCUMULATED_POSITIONS - scratch.accumulated_positions;
            let step = (rings.end - cursor).min(room_ntt).min(room_acc);
            let end = cursor + step;
            if scratch.packed_cols.is_some() {
                scratch.accumulate_packed_range(self, source, block_ring_start, cursor..end);
            } else {
                visit_segment_ring_row_range::<D>(source, cursor, end, |ring, rows, masks| {
                    scratch.push(self, ring - block_ring_start, rows, masks);
                })?;
                scratch.accumulate(self);
            }
            scratch.ntt_positions += step;
            scratch.accumulated_positions += step;
            if scratch.ntt_positions == MAX_NTT_POSITIONS {
                scratch.reconstruct(self);
                scratch.ntt_positions = 0;
            }
            if scratch.accumulated_positions == MAX_ACCUMULATED_POSITIONS {
                if scratch.ntt_positions != 0 {
                    scratch.reconstruct(self);
                    scratch.ntt_positions = 0;
                }
                flush_digit_accumulators(&mut scratch.digit_accumulators, result);
                scratch.accumulated_positions = 0;
            }
            cursor = end;
        }
        Ok(())
    }

    pub(super) fn finish_block(
        &self,
        scratch: &mut NttCommitScratch<D>,
        result: &mut [CyclotomicRing<AkitaField, D>],
    ) {
        debug_assert_eq!(scratch.buffered, 0);
        if scratch.ntt_positions != 0 {
            scratch.reconstruct(self);
            scratch.ntt_positions = 0;
        }
        if scratch.accumulated_positions != 0 {
            flush_digit_accumulators(&mut scratch.digit_accumulators, result);
            scratch.accumulated_positions = 0;
        }
    }
}

pub(super) struct NttCommitScratch<const D: usize> {
    num_columns: usize,
    rows_per_ring: usize,
    one_hot_k: usize,
    packed_cols: Option<Vec<PackedK16Col>>,
    packed_planes: [Vec<u64>; 4],
    rows: Vec<u8>,
    masks: Vec<u64>,
    populated_rows: [usize; DOT_BATCH],
    buffered: usize,
    batch_start: usize,
    ntt_positions: usize,
    accumulated_positions: usize,
    transformed: Vec<[NttRing<D>; DOT_BATCH]>,
    accumulators: Vec<[NttRing<D>; DIGIT_LIMBS]>,
    ntt_used: Vec<bool>,
    digit_accumulators: Vec<DigitAccumulator<D>>,
    windows: Vec<DigitWindows<D>>,
    shifts: Vec<usize>,
}

impl<const D: usize> NttCommitScratch<D> {
    fn new(source: &TraceOneHotColumn) -> Self {
        let num_columns = source.rows.num_columns();
        let rows_per_ring = D / source.one_hot_k;
        let packed_cols = source
            .rows
            .packed_k16_layout()
            .and_then(|layout| packed_k16_cols(layout, num_columns));
        let packed = packed_cols.is_some();
        let plane_len = usize::from(packed) * DOT_BATCH * rows_per_ring;
        let row_buffer_len = usize::from(!packed) * DOT_BATCH * rows_per_ring;
        Self {
            num_columns,
            rows_per_ring,
            one_hot_k: source.one_hot_k,
            packed_cols,
            packed_planes: std::array::from_fn(|_| vec![0u64; plane_len]),
            rows: vec![0; row_buffer_len * num_columns],
            masks: vec![0; row_buffer_len],
            populated_rows: [0; DOT_BATCH],
            buffered: 0,
            batch_start: 0,
            ntt_positions: 0,
            accumulated_positions: 0,
            transformed: (0..COLUMN_TILE)
                .map(|_| std::array::from_fn(|_| NttRing::zero()))
                .collect(),
            accumulators: (0..num_columns)
                .map(|_| std::array::from_fn(|_| NttRing::zero()))
                .collect(),
            ntt_used: vec![false; num_columns],
            digit_accumulators: vec![[Fp128x8i32([0; 8]); D]; num_columns],
            windows: (0..DOT_BATCH).map(|_| DigitWindows::new()).collect(),
            shifts: vec![0; DOT_BATCH * rows_per_ring],
        }
    }

    fn accumulate_packed_range(
        &mut self,
        prepared: &PreparedNttCommit<'_, D>,
        source: &TraceOneHotColumn,
        block_ring_start: usize,
        rings: Range<usize>,
    ) {
        let rows_per_ring = self.rows_per_ring;
        let prefix_rows = source.rows.nonzero_prefix_len();
        let ring_end = rings.end.min(prefix_rows.div_ceil(rows_per_ring));
        for start in (rings.start..ring_end).step_by(DOT_BATCH) {
            let batch_len = (start + DOT_BATCH).min(ring_end) - start;
            let (row_start, total_rows) = (start * rows_per_ring, batch_len * rows_per_ring);
            let populated = prefix_rows.saturating_sub(row_start).min(total_rows);
            if populated == 0 {
                break;
            }
            let [p0, p1, p2, p3] = &mut self.packed_planes;
            source.rows.fill_packed_k16_planes(
                row_start,
                &mut p0[..populated],
                &mut p1[..populated],
                &mut p2[..populated],
                &mut p3[..populated],
            );
            if populated < total_rows {
                for p in [p0, p1, p2, p3] {
                    p[populated..total_rows].fill(0);
                }
            }
            let (mut slot_or, mut plane_or) = ([[0u64; DOT_BATCH]; 4], [0u64; 4]);
            for (plane, words) in self.packed_planes.iter().enumerate() {
                for (slot, chunk) in words[..total_rows].chunks_exact(rows_per_ring).enumerate() {
                    let s_or = chunk.iter().fold(0u64, |acc, &w| acc | w);
                    slot_or[plane][slot] = s_or;
                    plane_or[plane] |= s_or;
                }
            }
            self.batch_start = start - block_ring_start;
            self.buffered = batch_len;
            self.accumulate_packed_batch(prepared, &plane_or, &slot_or);
        }
    }

    fn accumulate_batch_columns(
        &mut self,
        prepared: &PreparedNttCommit<'_, D>,
        mut fill_column: impl FnMut(&Self, usize, &mut [usize], &mut [usize; DOT_BATCH]) -> usize,
    ) {
        let mut windows_loaded = false;
        let mut tile_columns = [0usize; COLUMN_TILE];
        let mut tile_len = 0;
        let (num_columns, rows_per_ring, buffered) =
            (self.num_columns, self.rows_per_ring, self.buffered);
        let mut shift_buf = std::mem::take(&mut self.shifts);
        for column in 0..num_columns {
            let mut slot_lens = [0usize; DOT_BATCH];
            let selected = fill_column(self, column, &mut shift_buf, &mut slot_lens);
            if selected == 0 {
                continue;
            }
            let mut shifts = [&[][..]; DOT_BATCH];
            for (slot, chunk) in shift_buf
                .chunks_exact(rows_per_ring)
                .take(buffered)
                .enumerate()
            {
                shifts[slot] = &chunk[..slot_lens[slot]];
            }
            let shifts = &shifts[..buffered];
            if selected < shifts.len() * NTT_MIN_SHIFTS_PER_RING {
                let windows = &mut self.windows[..buffered];
                if !windows_loaded {
                    for (slot, window) in windows.iter_mut().enumerate() {
                        window.load(&prepared.coefficients[self.batch_start + slot]);
                    }
                    windows_loaded = true;
                }
                DigitWindows::accumulate_slots(
                    windows,
                    &mut self.digit_accumulators[column],
                    shifts,
                );
                continue;
            }
            transform_batch_slots(prepared, shifts, &mut self.transformed[tile_len]);
            self.ntt_used[column] = true;
            tile_columns[tile_len] = column;
            tile_len += 1;
            if tile_len == COLUMN_TILE {
                self.accumulate_tile(prepared, &tile_columns);
                tile_len = 0;
            }
        }
        self.shifts = shift_buf;
        self.accumulate_tile(prepared, &tile_columns[..tile_len]);
        self.buffered = 0;
    }

    fn accumulate_packed_batch(
        &mut self,
        prepared: &PreparedNttCommit<'_, D>,
        plane_or: &[u64; 4],
        slot_or: &[[u64; DOT_BATCH]; 4],
    ) {
        let ram_any = (plane_or[3] >> 63) != 0;
        self.accumulate_batch_columns(prepared, |this, column, shift_buf, slot_lens| {
            let Some(cols) = this.packed_cols.as_deref() else {
                return 0;
            };
            let spec = cols[column];
            let (plane_idx, shift) = (usize::from(spec.plane), spec.shift);
            let nibble_mask = 0xfu64 << shift;
            if spec.is_ram {
                if !ram_any {
                    return 0;
                }
            } else if (plane_or[plane_idx] & nibble_mask) == 0 {
                return 0;
            }
            let plane = &this.packed_planes[plane_idx];
            let (rows_per_ring, buffered) = (this.rows_per_ring, this.buffered);
            let mut selected = 0usize;
            if spec.is_ram {
                for (slot, buffer) in shift_buf
                    .chunks_exact_mut(rows_per_ring)
                    .take(buffered)
                    .enumerate()
                {
                    if (slot_or[3][slot] >> 63) == 0 {
                        continue;
                    }
                    let mut len = 0usize;
                    for (row, &word) in plane[slot * rows_per_ring..(slot + 1) * rows_per_ring]
                        .iter()
                        .enumerate()
                    {
                        if (word >> 63) != 0 {
                            buffer[len] = row * COMMIT_ONE_HOT_K + ((word >> shift) & 0xf) as usize;
                            len += 1;
                        }
                    }
                    slot_lens[slot] = len;
                    selected += len;
                }
            } else {
                for (slot, buffer) in shift_buf
                    .chunks_exact_mut(rows_per_ring)
                    .take(buffered)
                    .enumerate()
                {
                    if (slot_or[plane_idx][slot] & nibble_mask) == 0 {
                        continue;
                    }
                    let mut len = 0usize;
                    for (row, &word) in plane[slot * rows_per_ring..(slot + 1) * rows_per_ring]
                        .iter()
                        .enumerate()
                    {
                        let hot = ((word >> shift) & 0xf) as usize;
                        if hot != 0 {
                            buffer[len] = row * COMMIT_ONE_HOT_K + hot;
                            len += 1;
                        }
                    }
                    slot_lens[slot] = len;
                    selected += len;
                }
            }
            selected
        });
    }

    fn push(
        &mut self,
        prepared: &PreparedNttCommit<'_, D>,
        position: usize,
        rows: &[u8],
        masks: &[u64],
    ) {
        if self.buffered == 0 {
            self.batch_start = position;
        }
        let row_start = self.buffered * self.rows_per_ring * self.num_columns;
        self.rows[row_start..row_start + rows.len()].copy_from_slice(rows);
        let mask_start = self.buffered * self.rows_per_ring;
        self.masks[mask_start..mask_start + masks.len()].copy_from_slice(masks);
        self.populated_rows[self.buffered] = masks.len();
        self.buffered += 1;
        if self.buffered == DOT_BATCH {
            self.accumulate(prepared);
        }
    }

    fn accumulate(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        if self.buffered == 0 {
            return;
        }
        self.accumulate_batch_columns(prepared, |this, column, shift_buf, slot_lens| {
            let mut selected = 0usize;
            for (slot, buffer) in shift_buf
                .chunks_exact_mut(this.rows_per_ring)
                .take(this.buffered)
                .enumerate()
            {
                let row_start = slot * this.rows_per_ring;
                let mut len = 0;
                for row in 0..this.populated_rows[slot] {
                    let hot = this.rows[(row_start + row) * this.num_columns + column];
                    buffer[len] = row * this.one_hot_k + usize::from(hot);
                    len += usize::from(row_is_committed(hot, this.masks[row_start + row], column));
                }
                slot_lens[slot] = len;
                selected += len;
            }
            selected
        });
    }

    /// Reuse one matrix limb across several columns while its rings remain
    /// cache-resident. The arithmetic and reconstruction bounds are unchanged;
    /// only the order of independent column updates changes.
    fn accumulate_tile(&mut self, prepared: &PreparedNttCommit<'_, D>, columns: &[usize]) {
        if columns.is_empty() {
            return;
        }
        for (limb, matrix) in prepared.matrix.iter().enumerate() {
            let matrix = &matrix[self.batch_start..self.batch_start + self.buffered];
            for (&column, transformed) in columns.iter().zip(&self.transformed) {
                #[cfg(all(feature = "metal", target_os = "macos", target_arch = "aarch64"))]
                add_assign_pointwise_dot_centered(
                    &mut self.accumulators[column][limb],
                    matrix,
                    &transformed[..self.buffered],
                    &prepared.params,
                );
                #[cfg(not(all(feature = "metal", target_os = "macos", target_arch = "aarch64")))]
                self.accumulators[column][limb].add_assign_pointwise_dot(
                    matrix,
                    &transformed[..self.buffered],
                    &prepared.params,
                );
            }
        }
    }

    fn reconstruct(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        let prime = prepared.params.primes[0];
        for column in 0..self.num_columns {
            if !std::mem::take(&mut self.ntt_used[column]) {
                continue;
            }
            for (limb, accumulator) in self.accumulators[column].iter_mut().enumerate() {
                if let Some(one_hot) = &prepared.one_hot {
                    one_hot.to_library_order(&mut accumulator.limbs[0]);
                }
                inverse_ntt(
                    &mut accumulator.limbs[0],
                    prime,
                    &prepared.params.twiddles[0],
                    prepared.params.kernel_plan(),
                );
                for (digits, &value) in self.digit_accumulators[column]
                    .iter_mut()
                    .zip(&accumulator.limbs[0])
                {
                    // Multiplication by raw 1 removes Montgomery scaling. Akita's signed
                    // reduction returns z = (a - t*p) / 2^32 with a, t signed 32-bit words;
                    // `NttPrime::new` asserts p < 2^30, so |a - t*p| < 2^62 fits in i64 and
                    // |z| < (p+1)/2: z is already the centered residue in [-(p-1)/2, (p-1)/2].
                    digits.0[limb] += prime.mul(value, MontCoeff::from_raw(1)).raw();
                }
                *accumulator = NttRing::zero();
            }
        }
    }
}

fn transform_batch_slots<const D: usize>(
    prepared: &PreparedNttCommit<'_, D>,
    shifts: &[&[usize]],
    out: &mut [NttRing<D>; DOT_BATCH],
) {
    let p = prepared.params.primes[0].p;
    for (slot, slot_shifts) in shifts.iter().enumerate() {
        if slot_shifts.is_empty() {
            out[slot] = NttRing::zero();
        } else if slot > 0 && *slot_shifts == shifts[slot - 1] {
            // Equal coefficient positions have the same transform, even
            // though the dot product uses a different key for each slot.
            out[slot] = out[slot - 1].clone();
        } else if let Some(one_hot) = &prepared.one_hot {
            one_hot.transform_centered(slot_shifts, &mut out[slot].limbs[0]);
        } else {
            let mut coefficients = [0i8; D];
            for &shift in *slot_shifts {
                coefficients[shift] = 1;
            }
            out[slot].assign_i8_with_lut(&coefficients, &prepared.params, &prepared.lut);
            center_ring(&mut out[slot].limbs[0], p);
        }
    }
}
