use std::ops::Range;

use akita_algebra::{ring::WideCyclotomicRing, CyclotomicRing};
use akita_error::AkitaError;
use akita_pcs::custom_source::{RootPolyShape, SubringCoefficientPackingPlan};
use akita_types::FpExtEncoding;
use jolt_field::{CanonicalEncoding, ExtField, PseudoMersenne, Unreduced, Zero};
use rayon::prelude::*;

#[cfg(all(feature = "metal", target_os = "macos"))]
use super::metal::packing::{
    supports as metal_packing_supports, tasks_shared_batched as metal_packing_tasks_shared_batched,
    Lane as MetalPackingLane, PositionWeights as MetalPositionWeights,
    SharedHostPacking as MetalSharedHostPacking, DEVICE_BATCH_TASKS as METAL_PACKING_BATCH_TASKS,
};
use super::source::{validate_dimension, PackedCycleRowsView, PackedK16Layout, TraceOneHotColumn};
use super::{K256_ROW_BATCH, NO_SELECTED_ROW, TASKS_PER_RAYON_WORKER};
use crate::AkitaField;

#[inline(always)]
pub(super) fn row_is_committed(selected_row: u8, committed_zero_mask: u64, column: usize) -> bool {
    selected_row != NO_SELECTED_ROW || committed_zero_mask & (1u64 << column) != 0
}

pub(super) type AkitaWideRing<const D: usize> =
    WideCyclotomicRing<<AkitaField as Unreduced>::Wide, D>;

// Canonical reduction on every add costs more than tracking 2^128 wraps and
// applying 2^128 = MODULUS_OFFSET only when the tile is flushed.
#[derive(Clone)]
pub(super) struct DeferredFp128Ring<const D: usize> {
    pub(super) lo: [u64; D],
    pub(super) hi: [u64; D],
    pub(super) wraps: [i16; D],
}

impl<const D: usize> DeferredFp128Ring<D> {
    pub(super) fn zero() -> Self {
        Self {
            lo: [0; D],
            hi: [0; D],
            wraps: [0; D],
        }
    }

    #[inline(always)]
    pub(super) fn add_coefficient(&mut self, index: usize, value: AkitaField) {
        let [value_lo, value_hi] = value.to_limbs();
        let (lo, carry_lo) = self.lo[index].overflowing_add(value_lo);
        let (hi, carry_hi) = self.hi[index].carrying_add(value_hi, carry_lo);
        self.lo[index] = lo;
        self.hi[index] = hi;
        self.wraps[index] += i16::from(carry_hi);
    }

    #[inline(always)]
    pub(super) fn sub_coefficient(&mut self, index: usize, value: AkitaField) {
        let [value_lo, value_hi] = value.to_limbs();
        let (lo, borrow_lo) = self.lo[index].overflowing_sub(value_lo);
        let (hi, borrow_hi) = self.hi[index].borrowing_sub(value_hi, borrow_lo);
        self.lo[index] = lo;
        self.hi[index] = hi;
        self.wraps[index] -= i16::from(borrow_hi);
    }

    #[inline(always)]
    pub(super) fn shift_accumulate(
        &mut self,
        source: &CyclotomicRing<AkitaField, D>,
        shift: usize,
    ) {
        debug_assert!(shift < D);
        let (lo, hi) = source.coefficients().split_at(D - shift);
        for (index, &value) in lo.iter().enumerate() {
            self.add_coefficient(index + shift, value);
        }
        for (index, &value) in hi.iter().enumerate() {
            self.sub_coefficient(index, value);
        }
    }

    pub(super) fn reduce_and_clear(&mut self) -> CyclotomicRing<AkitaField, D> {
        CyclotomicRing::from_coefficients(std::array::from_fn(|index| {
            let lo = std::mem::take(&mut self.lo[index]);
            let hi = std::mem::take(&mut self.hi[index]);
            let wraps = std::mem::take(&mut self.wraps[index]);
            debug_assert!(usize::from(wraps.unsigned_abs()) <= K256_ROW_BATCH);

            let base = AkitaField::from_u128_reduced(u128::from(lo) | (u128::from(hi) << 64));
            let correction = AkitaField::from_u128_reduced(
                u128::from(wraps.unsigned_abs()) * <AkitaField as PseudoMersenne>::OFFSET,
            );
            if wraps >= 0 {
                base + correction
            } else {
                base - correction
            }
        }))
    }
}

/// Visits ring elements within one semantic column segment. Each callback
/// receives the segment-relative ring index and `(column, coefficient)` pairs
/// contributed by the same trace rows.
pub(super) fn visit_segment_ring_range<const D: usize>(
    source: &TraceOneHotColumn,
    ring_start: usize,
    ring_end: usize,
    mut visit: impl FnMut(usize, &[(usize, usize)]),
) -> Result<(), AkitaError> {
    validate_dimension::<D>(source.one_hot_k)?;
    let segment_rings = source.segment_ring_elems::<D>()?;
    if ring_start > ring_end || ring_end > segment_rings {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot ring range {ring_start}..{ring_end} exceeds segment size {segment_rings}"
        )));
    }
    let k = source.one_hot_k;
    let num_columns = source.rows.num_columns();
    let mut selected_rows = vec![NO_SELECTED_ROW; num_columns];
    if k >= D {
        let rings_per_row = k / D;
        let row_start = ring_start / rings_per_row;
        let row_end = ring_end.div_ceil(rings_per_row);
        let mut buckets = vec![Vec::new(); rings_per_row];
        for row in row_start..row_end.min(source.rows.nonzero_prefix_len()) {
            source.rows.fill_row(row, &mut selected_rows);
            let committed_zero_mask = source.rows.committed_digit_zero_mask(row);
            for bucket in &mut buckets {
                bucket.clear();
            }
            for (column, &hot) in selected_rows.iter().enumerate() {
                if !row_is_committed(hot, committed_zero_mask, column) {
                    continue;
                }
                let hot = usize::from(hot);
                if hot >= k {
                    return Err(AkitaError::InvalidInput(format!(
                        "trace one-hot row {hot} is outside K={k}"
                    )));
                }
                buckets[hot / D].push((column, hot % D));
            }
            for (offset, contributions) in buckets.iter().enumerate() {
                let ring = row * rings_per_row + offset;
                if ring_start <= ring && ring < ring_end {
                    visit(ring, contributions);
                }
            }
        }
    } else {
        let rows_per_ring = D / k;
        let mut contributions = Vec::with_capacity(num_columns * rows_per_ring);
        let ring_end = ring_end.min(source.rows.nonzero_prefix_len().div_ceil(rows_per_ring));
        for ring in ring_start..ring_end {
            contributions.clear();
            for row_offset in 0..rows_per_ring {
                let row = ring * rows_per_ring + row_offset;
                if row >= source.rows.nonzero_prefix_len() {
                    break;
                }
                source.rows.fill_row(row, &mut selected_rows);
                let committed_zero_mask = source.rows.committed_digit_zero_mask(row);
                for (column, &hot) in selected_rows.iter().enumerate() {
                    if !row_is_committed(hot, committed_zero_mask, column) {
                        continue;
                    }
                    let hot = usize::from(hot);
                    if hot >= k {
                        return Err(AkitaError::InvalidInput(format!(
                            "trace one-hot row {hot} is outside K={k}"
                        )));
                    }
                    contributions.push((column, row_offset * k + hot));
                }
            }
            visit(ring, &contributions);
        }
    }
    Ok(())
}

/// Visits K<D ring elements as row indices for the D/K trace rows packed
/// into each ring. This avoids expanding the row buffer into contribution
/// tuples when a kernel can consume the indices directly.
pub(super) fn visit_segment_ring_row_range<const D: usize>(
    source: &TraceOneHotColumn,
    ring_start: usize,
    ring_end: usize,
    mut visit: impl FnMut(usize, &[u8], &[u64]),
) -> Result<(), AkitaError> {
    validate_dimension::<D>(source.one_hot_k)?;
    if source.one_hot_k >= D {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot row traversal requires K={} < D={D}",
            source.one_hot_k
        )));
    }
    let segment_rings = source.segment_ring_elems::<D>()?;
    if ring_start > ring_end || ring_end > segment_rings {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot ring range {ring_start}..{ring_end} exceeds segment size {segment_rings}"
        )));
    }
    let rows_per_ring = D / source.one_hot_k;
    let num_columns = source.rows.num_columns();
    if !source.rows.num_rows().is_multiple_of(rows_per_ring) {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot row count {} is not aligned to {rows_per_ring} rows per D={D} ring",
            source.rows.num_rows()
        )));
    }
    let row_index_count = num_columns.checked_mul(rows_per_ring).ok_or_else(|| {
        AkitaError::InvalidInput("trace one-hot row-index buffer size overflow".to_string())
    })?;
    let mut selected_rows = vec![NO_SELECTED_ROW; row_index_count];
    let mut committed_zero_masks = vec![0u64; rows_per_ring];
    let ring_end = ring_end.min(source.rows.nonzero_prefix_len().div_ceil(rows_per_ring));
    for ring in ring_start..ring_end {
        let row_start = ring * rows_per_ring;
        let populated_rows = source
            .rows
            .nonzero_prefix_len()
            .saturating_sub(row_start)
            .min(rows_per_ring);
        let populated_indices = &mut selected_rows[..populated_rows * num_columns];
        let populated_masks = &mut committed_zero_masks[..populated_rows];
        source
            .rows
            .fill_rows_with_masks(row_start, populated_indices, populated_masks);
        for &hot in populated_indices.iter() {
            if hot != NO_SELECTED_ROW && usize::from(hot) >= source.one_hot_k {
                return Err(AkitaError::InvalidInput(format!(
                    "trace one-hot row {hot} is outside K={}",
                    source.one_hot_k
                )));
            }
        }
        visit(ring, populated_indices, populated_masks);
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
struct DeferredSlot {
    lo: u64,
    hi: u64,
    wraps: u32,
}

impl DeferredSlot {
    #[inline(always)]
    fn add(&mut self, w_lo: u64, w_hi: u64) {
        let (lo, c0) = self.lo.overflowing_add(w_lo);
        let (hi, c1) = self.hi.carrying_add(w_hi, c0);
        self.lo = lo;
        self.hi = hi;
        self.wraps += u32::from(c1);
    }
}

#[inline(always)]
fn add_nonzero_nibbles_aos<const D: usize>(
    slots: &mut [[DeferredSlot; D]],
    col_start: usize,
    col_count: usize,
    mut word: u64,
    r_base: usize,
    w_lo: u64,
    w_hi: u64,
) {
    if col_count == 0 {
        return;
    }
    if col_count < 16 {
        word &= (1u64 << (4 * col_count)) - 1;
    }
    while word != 0 {
        let tz = (word.trailing_zeros() as usize) & !3usize;
        let h = ((word >> tz) & 0xf) as usize;
        word ^= (h as u64) << tz;
        let lc = col_count - 1 - (tz >> 2);
        slots[col_start + lc][r_base + h].add(w_lo, w_hi);
    }
}

#[inline(always)]
fn accumulate_packed_row<const D: usize>(
    slots: &mut [[DeferredSlot; D]],
    layout: PackedK16Layout,
    row: [u64; 4],
    r_base: usize,
    weight_limbs: [u64; 2],
) {
    let [hi, lo, bc, ram_raw] = row;
    let [w_lo, w_hi] = weight_limbs;
    let hi_cols = layout.instruction_cols.saturating_sub(16);
    let lo_cols = layout.instruction_cols - hi_cols;
    let bc_start = layout.instruction_cols;
    let ram_start = bc_start + layout.bytecode_cols;
    add_nonzero_nibbles_aos(slots, 0, hi_cols, hi, r_base, w_lo, w_hi);
    add_nonzero_nibbles_aos(slots, hi_cols, lo_cols, lo, r_base, w_lo, w_hi);
    add_nonzero_nibbles_aos(
        slots,
        bc_start,
        layout.bytecode_cols,
        bc,
        r_base,
        w_lo,
        w_hi,
    );
    if layout.ram_cols > 0 && ram_raw != 0 {
        let enc = (ram_raw - 1) & ((1u64 << 60) - 1);
        for lc in 0..layout.ram_cols {
            let h = ((enc >> (4 * (layout.ram_cols - 1 - lc))) & 0xf) as usize;
            slots[ram_start + lc][r_base + h].add(w_lo, w_hi);
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DeferredCycleRowsInput<'a> {
    pub(super) cycle_rows: PackedCycleRowsView<'a>,
    pub(super) layout: PackedK16Layout,
    pub(super) nonzero_rows: usize,
    pub(super) positions_per_block: usize,
    pub(super) base_pos_weights: &'a [AkitaField],
}

struct PackedDeferredWorker<const D: usize> {
    slots: Vec<[DeferredSlot; D]>,
}

impl<const D: usize> PackedDeferredWorker<D> {
    fn new(num_columns: usize) -> Self {
        Self {
            slots: vec![[DeferredSlot::default(); D]; num_columns],
        }
    }

    fn accumulate_range(&mut self, input: &DeferredCycleRowsInput<'_>, rings: Range<usize>) {
        const ONE_HOT_K: usize = 16;
        let rows_per_ring = D / ONE_HOT_K;
        let cycle_rows = input.cycle_rows;
        let words = cycle_rows.words;
        let stride_u64 = cycle_rows.stride_u64;
        let last_rep_base = (cycle_rows.num_reps - 1) * stride_u64;
        let last_row = [
            words[last_rep_base + cycle_rows.lookup_hi_off],
            words[last_rep_base + cycle_rows.lookup_lo_off],
            words[last_rep_base + cycle_rows.bytecode_off] & cycle_rows.bytecode_mask,
            words[last_rep_base + cycle_rows.ram_plus_one_off],
        ];

        let end_ring = rings.end.min(input.nonzero_rows.div_ceil(rows_per_ring));
        for ring in rings.start..end_ring {
            let weight_limbs = input.base_pos_weights[ring % input.positions_per_block].to_limbs();
            let ring_row_base = ring * rows_per_ring;
            let ring_rows = input
                .nonzero_rows
                .saturating_sub(ring_row_base)
                .min(rows_per_ring);
            let rep_rows = cycle_rows
                .num_reps
                .saturating_sub(ring_row_base)
                .min(ring_rows);
            for r in 0..ring_rows {
                let row = if r < rep_rows {
                    let base = (ring_row_base + r) * stride_u64;
                    [
                        words[base + cycle_rows.lookup_hi_off],
                        words[base + cycle_rows.lookup_lo_off],
                        words[base + cycle_rows.bytecode_off] & cycle_rows.bytecode_mask,
                        words[base + cycle_rows.ram_plus_one_off],
                    ]
                } else {
                    last_row
                };
                accumulate_packed_row(
                    &mut self.slots,
                    input.layout,
                    row,
                    r * ONE_HOT_K,
                    weight_limbs,
                );
            }
        }
    }

    fn flush_and_clear<E: ExtField<AkitaField>>(
        &mut self,
        packing_weights: &[E],
        subring_dimension: usize,
    ) -> Vec<E> {
        let stride = packing_weights.len();
        let mut blocks = vec![E::zero(); self.slots.len() * subring_dimension];
        for (col_slots, col_blocks) in self
            .slots
            .iter_mut()
            .zip(blocks.chunks_exact_mut(subring_dimension))
        {
            for (coeff, slot) in col_slots.iter_mut().enumerate() {
                if slot.lo != 0 || slot.hi != 0 || slot.wraps != 0 {
                    let s = std::mem::take(slot);
                    let sum =
                        AkitaField::from_u128_reduced(u128::from(s.lo) | (u128::from(s.hi) << 64))
                            + AkitaField::from_u128_reduced(
                                u128::from(s.wraps) * <AkitaField as PseudoMersenne>::OFFSET,
                            );
                    col_blocks[coeff / stride] += packing_weights[coeff % stride].mul_base(sum);
                }
            }
        }
        blocks
    }
}

fn validate_deferred_cycle_rows<const D: usize>(
    cycle_rows: PackedCycleRowsView<'_>,
    layout: PackedK16Layout,
    num_columns: usize,
    stride: usize,
    subring_dimension: usize,
) -> bool {
    let (s, n) = (cycle_rows.stride_u64, cycle_rows.num_reps);
    D == 512
        && stride > 0
        && stride * subring_dimension == D
        && layout.is_valid(num_columns)
        && s > 0
        && n > 0
        && cycle_rows.lookup_hi_off < s
        && cycle_rows.lookup_lo_off < s
        && cycle_rows.bytecode_off < s
        && cycle_rows.ram_plus_one_off < s
        && n.checked_mul(s)
            .is_some_and(|need| cycle_rows.words.len() >= need)
}

pub(super) fn pack_cycle_rows_deferred<const D: usize, E: ExtField<AkitaField>>(
    input: &DeferredCycleRowsInput<'_>,
    rings: Range<usize>,
    num_columns: usize,
    packing_weights: &[E],
    subring_dimension: usize,
) -> Option<Vec<E>> {
    if rings.end < rings.start
        || !validate_deferred_cycle_rows::<D>(
            input.cycle_rows,
            input.layout,
            num_columns,
            packing_weights.len(),
            subring_dimension,
        )
    {
        return None;
    }
    let mut worker = PackedDeferredWorker::<D>::new(num_columns);
    worker.accumulate_range(input, rings);
    Some(worker.flush_and_clear(packing_weights, subring_dimension))
}

pub(super) fn coefficient_packing_partials_columns<E, const D: usize>(
    source: &TraceOneHotColumn,
    plan: SubringCoefficientPackingPlan<'_, E>,
) -> Result<Vec<Vec<AkitaField>>, AkitaError>
where
    E: ExtField<AkitaField> + FpExtEncoding<AkitaField>,
{
    plan.validate::<D>(source.num_vars)?;
    let point = plan.tables.point();
    let expected = point.num_live_positions();
    let actual = RootPolyShape::<AkitaField, D>::num_ring_elems(source);
    if actual != expected {
        return Err(AkitaError::InvalidSize { expected, actual });
    }

    let geometry = point.geometry();
    if E::DEGREE != geometry.extension_degree() {
        return Err(AkitaError::InvalidSetup(
            "coefficient-packing field extension degree mismatch".to_string(),
        ));
    }
    let num_blocks = point.num_live_blocks();
    let subring_dimension = geometry.challenge_subring_dimension();
    let stride = geometry.subring_embedding_stride();
    if plan.tables.packing_weights().len() != stride {
        return Err(AkitaError::InvalidSetup(
            "coefficient-packing weight width disagrees with its geometry".to_string(),
        ));
    }
    let packed_len = num_blocks.checked_mul(subring_dimension).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing accumulator length overflow".to_string())
    })?;
    let _span = tracing::info_span!("trace_onehot_coefficient_packing").entered();
    let positions_per_block = point.num_positions_per_block();
    let segment_rings = source.segment_ring_elems::<D>()?;
    let num_columns = source.rows.num_columns();
    let position_weights = plan.tables.position_weights();
    let packing_weights = plan.tables.packing_weights();

    // Segments and blocks are both powers of two, so a ring range inside one
    // `span` meets exactly one block per column, at consecutive positions.
    // Summing position weights per `(column, coefficient)` first leaves one
    // packing-weight multiplication per coefficient instead of per nonzero.
    let span = positions_per_block.min(segment_rings);
    let prefix_rings = source.nonzero_ring_prefix::<D>()?;
    let spans = prefix_rings.div_ceil(span);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let device = E::DEGREE == 1
        && source.one_hot_k < D
        && source.rows.num_rows().is_multiple_of(D / source.one_hot_k)
        && metal_packing_supports(source, D);
    let base_pos_weights = (E::DEGREE == 1)
        .then(|| {
            position_weights
                .iter()
                .map(FpExtEncoding::degree_one_base)
                .collect::<Option<Vec<AkitaField>>>()
        })
        .flatten();
    let fast_cycle_rows = (E::DEGREE == 1 && source.one_hot_k == 16 && D == 512)
        .then(|| {
            Some((
                source.rows.packed_cycle_rows()?,
                source.rows.packed_k16_layout()?,
            ))
        })
        .flatten();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let tasks_per_worker = if device {
        TASKS_PER_RAYON_WORKER * METAL_PACKING_BATCH_TASKS
    } else {
        TASKS_PER_RAYON_WORKER
    };
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let tasks_per_worker = TASKS_PER_RAYON_WORKER;
    let schedule =
        trace_block_task_schedule::<D>(source.one_hot_k, span, spans.max(1), tasks_per_worker);
    let task_rings = |task: usize| {
        let (part_start, part_end) = schedule.part_range(task % schedule.parts);
        let span_start = task / schedule.parts * span;
        (span_start + part_start, span_start + part_end)
    };
    let pack_sums = |ring_start: usize, sums: &[E]| {
        let mut blocks = vec![E::zero(); num_columns * subring_dimension];
        for (column_sums, column_blocks) in sums
            .as_chunks::<D>()
            .0
            .iter()
            .zip(blocks.chunks_exact_mut(subring_dimension))
        {
            for (coefficient, sum) in column_sums.iter().enumerate() {
                column_blocks[coefficient / stride] += *sum * packing_weights[coefficient % stride];
            }
        }
        (ring_start, blocks)
    };
    let host_task = |task: usize| {
        let (ring_start, ring_end) = task_rings(task);
        if let (Some((cycle_rows, layout)), Some(base_pos)) =
            (fast_cycle_rows, base_pos_weights.as_deref())
        {
            let input = DeferredCycleRowsInput {
                cycle_rows,
                layout,
                nonzero_rows: source.rows.nonzero_prefix_len(),
                positions_per_block,
                base_pos_weights: base_pos,
            };
            if let Some(blocks) = pack_cycle_rows_deferred::<D, E>(
                &input,
                ring_start..ring_end,
                num_columns,
                packing_weights,
                subring_dimension,
            ) {
                return Ok::<_, AkitaError>((ring_start, blocks));
            }
        }
        let mut sums = vec![E::zero(); num_columns * D];
        // segment_ring_elems above checks the logical domain's alignment at D.
        if source.one_hot_k < D && source.rows.num_rows().is_multiple_of(D / source.one_hot_k) {
            visit_segment_ring_row_range::<D>(
                source,
                ring_start,
                ring_end,
                |ring, selected_rows, masks| {
                    let weight = position_weights[ring % positions_per_block];
                    for (row_offset, (row, &mask)) in selected_rows
                        .chunks_exact(num_columns)
                        .zip(masks)
                        .enumerate()
                    {
                        for (column, &hot) in row.iter().enumerate() {
                            if row_is_committed(hot, mask, column) {
                                let coefficient = row_offset * source.one_hot_k + usize::from(hot);
                                sums[column * D + coefficient] += weight;
                            }
                        }
                    }
                },
            )?;
        } else {
            let first_position = ring_start % positions_per_block;
            visit_segment_ring_range::<D>(source, ring_start, ring_end, |ring, contributions| {
                let offset = ring - ring_start;
                for &(column, coefficient) in contributions {
                    sums[column * D + coefficient] += position_weights[first_position + offset];
                }
            })?;
        }
        Ok::<_, AkitaError>(pack_sums(ring_start, &sums))
    };
    let live_tasks = (0..spans * schedule.parts)
        .filter(|&task| task_rings(task).0 < prefix_rings)
        .collect::<Vec<_>>();
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let device_weights = if device && !live_tasks.is_empty() {
        match base_pos_weights.as_deref() {
            Some(w) if u32::try_from(w.len()).is_ok() => MetalPositionWeights::new(w)?,
            _ => None,
        }
    } else {
        None
    };
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let device_partials = if let Some(device_weights) = device_weights {
        enum HostWorker<E: ExtField<AkitaField>, const D: usize> {
            Deferred(PackedDeferredWorker<D>),
            Fallback(Vec<E>),
        }
        struct BatchedHost<'a, E: ExtField<AkitaField>, F, R, const D: usize> {
            live_tasks: &'a [usize],
            task_rings: R,
            fast: Option<DeferredCycleRowsInput<'a>>,
            num_columns: usize,
            span: usize,
            packing_weights: &'a [E],
            subring_dimension: usize,
            fallback: F,
        }
        impl<E, F, R, const D: usize> MetalSharedHostPacking for BatchedHost<'_, E, F, R, D>
        where
            E: ExtField<AkitaField>,
            F: Fn(usize) -> Result<(usize, Vec<E>), AkitaError> + Sync,
            R: Fn(usize) -> (usize, usize) + Sync,
        {
            type Worker = HostWorker<E, D>;
            type Output = (usize, Vec<E>);

            fn new_worker(&self) -> Self::Worker {
                if self.fast.is_some() {
                    HostWorker::Deferred(PackedDeferredWorker::<D>::new(self.num_columns))
                } else {
                    HostWorker::Fallback(vec![E::zero(); self.num_columns * self.subring_dimension])
                }
            }

            fn accumulate(
                &self,
                worker: &mut Self::Worker,
                task_index: usize,
            ) -> Result<(), AkitaError> {
                let task = self.live_tasks[task_index];
                match (worker, &self.fast) {
                    (HostWorker::Deferred(d), Some(input)) => {
                        let (ring_start, ring_end) = (self.task_rings)(task);
                        d.accumulate_range(input, ring_start..ring_end);
                    }
                    (HostWorker::Fallback(acc), _) => {
                        for (dst, src) in acc.iter_mut().zip((self.fallback)(task)?.1) {
                            *dst += src;
                        }
                    }
                    _ => unreachable!("worker variant matches fast availability"),
                }
                Ok(())
            }

            fn flush(
                &self,
                worker: &mut Self::Worker,
                group: usize,
            ) -> Result<Self::Output, AkitaError> {
                let blocks = match worker {
                    HostWorker::Deferred(d) => {
                        d.flush_and_clear(self.packing_weights, self.subring_dimension)
                    }
                    HostWorker::Fallback(acc) => std::mem::replace(acc, vec![E::zero(); acc.len()]),
                };
                Ok((group * self.span, blocks))
            }
        }

        let fast = fast_cycle_rows
            .zip(base_pos_weights.as_deref())
            .filter(|&((cr, l), _)| {
                validate_deferred_cycle_rows::<D>(
                    cr,
                    l,
                    num_columns,
                    packing_weights.len(),
                    subring_dimension,
                )
            })
            .map(
                |((cycle_rows, layout), base_pos_weights)| DeferredCycleRowsInput {
                    cycle_rows,
                    layout,
                    nonzero_rows: source.rows.nonzero_prefix_len(),
                    positions_per_block,
                    base_pos_weights,
                },
            );
        let batched_host = BatchedHost::<E, _, _, D> {
            live_tasks: &live_tasks,
            task_rings,
            fast,
            num_columns,
            span,
            packing_weights,
            subring_dimension,
            fallback: host_task,
        };
        let max_positions = live_tasks
            .iter()
            .map(|&t| {
                let (s, e) = task_rings(t);
                e - s
            })
            .max()
            .unwrap_or(0)
            .saturating_mul(METAL_PACKING_BATCH_TASKS)
            .min(span);
        let compact_staging = source.packed_staging_format(num_columns).is_some();
        Some(metal_packing_tasks_shared_batched(
            live_tasks.len(),
            |i| live_tasks[i] / schedule.parts,
            || MetalPackingLane::new_for_source(max_positions, num_columns, compact_staging),
            |lane, tasks| {
                let (ring_start, _) = task_rings(live_tasks[tasks.start]);
                let (_, ring_end) = task_rings(live_tasks[tasks.end - 1]);
                let blocks = lane.pack_into(
                    source,
                    ring_start..ring_end,
                    ring_start % positions_per_block,
                    &device_weights,
                    packing_weights,
                    subring_dimension,
                )?;
                Ok((ring_start, blocks))
            },
            &batched_host,
        )?)
    } else {
        None
    };
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let device_partials = None::<Vec<(usize, Vec<E>)>>;
    let partials = match device_partials {
        Some(partials) => partials,
        None => live_tasks
            .into_par_iter()
            .map(host_task)
            .collect::<Result<Vec<_>, _>>()?,
    };
    let partial_width = geometry.partial_base_field_width();
    let output_len = num_blocks.checked_mul(partial_width).ok_or_else(|| {
        AkitaError::InvalidInput("coefficient-packing output length overflow".to_string())
    })?;
    let coordinates = (0..num_columns)
        .into_par_iter()
        .map(|column| {
            let mut col_packed = vec![E::zero(); packed_len];
            let col_off = column * subring_dimension;
            for (ring_start, blocks) in &partials {
                let block = ring_start / positions_per_block;
                let src = &blocks[col_off..col_off + subring_dimension];
                for (dst, value) in col_packed[block * subring_dimension..][..subring_dimension]
                    .iter_mut()
                    .zip(src)
                {
                    *dst += *value;
                }
            }
            let mut col_coords = vec![AkitaField::zero(); output_len];
            for (block, block_vals) in col_packed.chunks_exact(subring_dimension).enumerate() {
                for (subring, coefficient) in block_vals.iter().enumerate() {
                    let extension_coordinates = coefficient.ext_coords();
                    if extension_coordinates.len() != geometry.extension_degree() {
                        return Err(AkitaError::InvalidSetup(
                            "coefficient-packing extension encoding width mismatch".to_string(),
                        ));
                    }
                    for (extension_coordinate, &coordinate) in
                        extension_coordinates.iter().enumerate()
                    {
                        let local_index = geometry
                            .partial_base_field_coordinate_index(extension_coordinate, subring)?;
                        col_coords[block * partial_width + local_index] = coordinate;
                    }
                }
            }
            Ok(col_coords)
        })
        .collect::<Result<Vec<_>, AkitaError>>()?;
    Ok(coordinates)
}

pub(super) fn flush_wide<const D: usize>(
    wide: &mut [AkitaWideRing<D>],
    reduced: &mut [CyclotomicRing<AkitaField, D>],
) {
    for (wide, reduced) in wide.iter_mut().zip(reduced) {
        *reduced += std::mem::replace(wide, WideCyclotomicRing::zero()).reduce();
    }
}

pub(super) fn flush_deferred_rank<const D: usize>(
    rank_deferred: &mut [DeferredFp128Ring<D>],
    reduced: &mut [CyclotomicRing<AkitaField, D>],
    n_a: usize,
    a: usize,
) {
    for (column, value) in rank_deferred.iter_mut().enumerate() {
        let index = column * n_a + a;
        reduced[index] += value.reduce_and_clear();
    }
}

pub(super) fn validate_block_geometry(
    segment_rings: usize,
    num_columns: usize,
    num_positions: usize,
) -> Result<(usize, usize), AkitaError> {
    if num_positions == 0 || !num_positions.is_power_of_two() {
        return Err(AkitaError::InvalidInput(format!(
            "trace one-hot positions per block {num_positions} must be a nonzero power of two"
        )));
    }
    let num_blocks = segment_rings
        .div_ceil(num_positions)
        .checked_mul(num_columns)
        .ok_or_else(|| AkitaError::InvalidInput("trace one-hot block count overflow".into()))?;
    Ok((segment_rings, num_blocks))
}

pub(super) struct TraceBlockTaskSchedule {
    num_positions: usize,
    ring_alignment: usize,
    pub(super) parts: usize,
}

impl TraceBlockTaskSchedule {
    /// Start every part of an unaligned schedule at a multiple of `batch`
    /// positions. `batch` need not divide `num_positions`: the last part
    /// absorbs the remainder instead of becoming a short task of its own.
    pub(super) fn with_ring_alignment(mut self, batch: usize) -> Self {
        debug_assert_eq!(self.ring_alignment, 1);
        self.ring_alignment = batch;
        self.parts = self.parts.min((self.num_positions / batch).max(1));
        self
    }

    pub(super) fn part_range(&self, part: usize) -> (usize, usize) {
        debug_assert!(part < self.parts);
        let aligned_positions = self.num_positions / self.ring_alignment;
        let end = if part + 1 == self.parts {
            self.num_positions
        } else {
            (part + 1) * aligned_positions / self.parts * self.ring_alignment
        };
        (
            part * aligned_positions / self.parts * self.ring_alignment,
            end,
        )
    }
}

/// Split each block into enough position parts that the blocks holding work
/// (`live_blocks`, the rest lying wholly past a constant suffix) give every
/// Rayon worker `tasks_per_worker` tasks.
pub(super) fn trace_block_task_schedule<const D: usize>(
    one_hot_k: usize,
    num_positions: usize,
    live_blocks: usize,
    tasks_per_worker: usize,
) -> TraceBlockTaskSchedule {
    debug_assert!(num_positions > 0);
    let ring_alignment = (one_hot_k / D).max(1).min(num_positions);
    debug_assert_eq!(num_positions % ring_alignment, 0);
    let max_parts = num_positions / ring_alignment;
    let target_tasks = rayon::current_num_threads()
        .saturating_mul(tasks_per_worker)
        .max(1);
    TraceBlockTaskSchedule {
        num_positions,
        ring_alignment,
        parts: target_tasks
            .div_ceil(live_blocks.max(1))
            .clamp(1, max_parts),
    }
}
