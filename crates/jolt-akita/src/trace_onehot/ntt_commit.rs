use std::ops::Range;

use akita_algebra::ntt::{butterfly::inverse_ntt, I32_LAZY_DOT_BATCH as MAX_DOT_BATCH};
use akita_algebra::tables::q128_primes;
use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing, DigitMontLut, MontCoeff};
use akita_error::AkitaError;
use akita_pcs::custom_source::CommitInnerPlan;
use jolt_field::Fp128x8i32;
use rayon::prelude::*;

use super::digit_windows::{flush_digit_accumulators, DigitAccumulator, DigitWindows};
use super::one_hot_ntt::OneHotNtt;
use super::source::TraceOneHotColumn;
use super::traversal::{row_is_committed, visit_segment_ring_row_range};
use super::MAX_WIDE_ACCUMULATIONS;
use crate::AkitaField;

const DIGIT_LIMBS: usize = 8;
const DIGIT_BITS: usize = 16;
const MAX_DIGIT: usize = (1 << DIGIT_BITS) - 1;
const COLUMN_TILE: usize = 4;
type NttRing<const D: usize> = CyclotomicCrtNtt<i32, 1, D>;

pub(super) enum NttDispatch {
    Disabled,
    AnyEligible,
    Parallel { full_blocks: usize, parts: usize },
}

pub(super) struct PreparedNttCommit<'a, const D: usize> {
    params: CrtNttParamSet<i32, 1, D>,
    lut: DigitMontLut<i32, 1>,
    one_hot: Option<OneHotNtt<D>>,
    matrix: Vec<[Vec<NttRing<D>>; DIGIT_LIMBS]>,
    coefficients: &'a [&'a [CyclotomicRing<AkitaField, D>]],
    dot_batch: usize,
    max_ntt_positions: usize,
    max_accumulated_positions: usize,
}

impl<'a, const D: usize> PreparedNttCommit<'a, D> {
    pub(super) fn new(
        source: &TraceOneHotColumn,
        plan: CommitInnerPlan,
        a_rows: &'a [&'a [CyclotomicRing<AkitaField, D>]],
        dispatch: NttDispatch,
    ) -> Option<Self> {
        let k = source.one_hot_k;
        if matches!(dispatch, NttDispatch::Disabled)
            || k >= D
            || !D.is_multiple_of(k)
            || plan.n_a == 0
            || a_rows.len() != plan.n_a
            || plan.num_digits_inner != 1
        {
            return None;
        }
        let rows_per_ring = D / k;
        let active_positions = plan
            .num_positions_per_block
            .min(source.rows.nonzero_prefix_len().div_ceil(rows_per_ring));
        if active_positions < 32 {
            return None;
        }
        let params = CrtNttParamSet::new([q128_primes()[0]]);
        let dot_batch = params.pointwise_dot_batch_size();
        if dot_batch == 0 || dot_batch > MAX_DOT_BATCH {
            return None;
        }
        // Each signed limb convolution is bounded by positions * (D/K) * (2^16-1).
        let max_raw =
            (params.primes[0].p as usize / 2).saturating_sub(1) / (rows_per_ring * MAX_DIGIT);
        // Sparse shifts and reconstructed limbs share the same signed digit lanes.
        let wide_positions = MAX_WIDE_ACCUMULATIONS / rows_per_ring;
        let max_ntt_positions = max_raw.min(wide_positions) / dot_batch * dot_batch;
        if max_ntt_positions == 0 {
            return None;
        }
        if let NttDispatch::Parallel { full_blocks, parts } = dispatch {
            // Alignment can leave too few tasks to amortize key preparation.
            // Count only full batches in complete blocks.
            let aligned_parts = parts.min(plan.num_positions_per_block / max_ntt_positions);
            if full_blocks * aligned_parts < rayon::current_num_threads() {
                return None;
            }
        }
        let max_accumulated_positions = wide_positions / max_ntt_positions * max_ntt_positions;

        let _span = tracing::info_span!("trace_onehot_commit_prepare_ntt").entered();
        let lut = DigitMontLut::new_with_digit_bound(&params, 2);
        let one_hot = OneHotNtt::new(&params, &lut, k);
        let matrix = a_rows
            .iter()
            .map(|row| {
                std::array::from_fn(|limb| {
                    row[..active_positions]
                        .par_iter()
                        .map(|ring| {
                            let digits = std::array::from_fn(|j| {
                                ((ring.coeffs[j].to_canonical_u128() >> (limb * DIGIT_BITS))
                                    & MAX_DIGIT as u128) as i128
                            });
                            let mut ring = NttRing::from_centered_coefficients(&digits, &params);
                            if let Some(one_hot) = &one_hot {
                                one_hot.to_lane_order(&mut ring.limbs[0]);
                            }
                            ring
                        })
                        .collect()
                })
            })
            .collect();
        Some(Self {
            params,
            lut,
            one_hot,
            matrix,
            coefficients: a_rows,
            dot_batch,
            max_ntt_positions,
            max_accumulated_positions,
        })
    }

    pub(super) fn max_ntt_positions(&self) -> usize {
        self.max_ntt_positions
    }

    pub(super) fn commit_part(
        &self,
        source: &TraceOneHotColumn,
        block_ring_start: usize,
        rings: Range<usize>,
    ) -> Result<Vec<CyclotomicRing<AkitaField, D>>, AkitaError> {
        let mut scratch = NttCommitScratch::<D>::new(source, self);
        let mut result =
            vec![CyclotomicRing::zero(); source.rows.num_columns() * self.matrix.len()];
        let mut accumulated_positions = 0;
        for start in (rings.start..rings.end).step_by(self.max_ntt_positions) {
            let end = start.saturating_add(self.max_ntt_positions).min(rings.end);
            visit_segment_ring_row_range::<D>(source, start, end, |ring, rows, masks| {
                scratch.push(self, ring - block_ring_start, rows, masks);
            })?;
            scratch.accumulate(self);
            scratch.reconstruct(self);
            accumulated_positions += end - start;
            if accumulated_positions >= self.max_accumulated_positions {
                flush_digit_accumulators(&mut scratch.digit_accumulators, &mut result);
                accumulated_positions = 0;
            }
        }
        if accumulated_positions != 0 {
            flush_digit_accumulators(&mut scratch.digit_accumulators, &mut result);
        }
        Ok(result)
    }
}

struct NttCommitScratch<const D: usize> {
    num_columns: usize,
    rows_per_ring: usize,
    one_hot_k: usize,
    rows: Vec<u8>,
    masks: Vec<u64>,
    populated_rows: [usize; MAX_DOT_BATCH],
    buffered: usize,
    batch_start: usize,
    transformed: Vec<[NttRing<D>; MAX_DOT_BATCH]>,
    accumulators: Vec<[NttRing<D>; DIGIT_LIMBS]>,
    ntt_used: Vec<bool>,
    digit_accumulators: Vec<DigitAccumulator<D>>,
    windows: Vec<Vec<DigitWindows<D>>>,
    shifts: Vec<usize>,
}

impl<const D: usize> NttCommitScratch<D> {
    fn new(source: &TraceOneHotColumn, prepared: &PreparedNttCommit<'_, D>) -> Self {
        let num_columns = source.rows.num_columns();
        let rows_per_ring = D / source.one_hot_k;
        let num_outputs = num_columns * prepared.matrix.len();
        let dot_batch = prepared.dot_batch;
        Self {
            num_columns,
            rows_per_ring,
            one_hot_k: source.one_hot_k,
            rows: vec![0; dot_batch * rows_per_ring * num_columns],
            masks: vec![0; dot_batch * rows_per_ring],
            populated_rows: [0; MAX_DOT_BATCH],
            buffered: 0,
            batch_start: 0,
            transformed: (0..COLUMN_TILE)
                .map(|_| std::array::from_fn(|_| NttRing::zero()))
                .collect(),
            accumulators: (0..num_outputs)
                .map(|_| std::array::from_fn(|_| NttRing::zero()))
                .collect(),
            ntt_used: vec![false; num_columns],
            digit_accumulators: vec![[Fp128x8i32([0; 8]); D]; num_outputs],
            windows: (0..prepared.matrix.len())
                .map(|_| (0..dot_batch).map(|_| DigitWindows::new()).collect())
                .collect(),
            shifts: vec![0; dot_batch * rows_per_ring],
        }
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
        if self.buffered == prepared.dot_batch {
            self.accumulate(prepared);
        }
    }

    fn accumulate(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        if self.buffered == 0 {
            return;
        }
        let mut windows_loaded = [false; MAX_DOT_BATCH];
        let mut tile_columns = [0usize; COLUMN_TILE];
        let mut tile_len = 0;
        let num_columns = self.num_columns;
        let rows_per_ring = self.rows_per_ring;
        let one_hot_k = self.one_hot_k;
        let n_a = prepared.matrix.len();
        // The crossover is ten shifts for 32 rows. Scale with the packed
        // rows while leaving single-shift batches on the sparse path.
        let min_shifts = (rows_per_ring * 5).div_ceil(16).max(2);
        for column in 0..num_columns {
            let rows = &self.rows;
            let masks = &self.masks;
            let mut selected = 0;
            let mut shifts = [&[][..]; MAX_DOT_BATCH];
            for (slot, buffer) in self
                .shifts
                .chunks_exact_mut(rows_per_ring)
                .take(self.buffered)
                .enumerate()
            {
                let row_start = slot * rows_per_ring;
                let mut len = 0;
                for row in 0..self.populated_rows[slot] {
                    let hot = rows[(row_start + row) * num_columns + column];
                    buffer[len] = row * one_hot_k + usize::from(hot);
                    len += usize::from(row_is_committed(hot, masks[row_start + row], column));
                }
                shifts[slot] = &buffer[..len];
                selected += len;
            }
            if selected == 0 {
                continue;
            }
            let shifts = &shifts[..self.buffered];
            if selected < self.buffered * min_shifts {
                for (slot, slot_shifts) in shifts.iter().enumerate() {
                    if !slot_shifts.is_empty() && !windows_loaded[slot] {
                        for (windows, coefficients) in
                            self.windows.iter_mut().zip(prepared.coefficients)
                        {
                            windows[slot].load(&coefficients[self.batch_start + slot]);
                        }
                        windows_loaded[slot] = true;
                    }
                }
                for (a, windows) in self.windows.iter().enumerate() {
                    DigitWindows::accumulate_slots(
                        &windows[..self.buffered],
                        &mut self.digit_accumulators[column * n_a + a],
                        shifts,
                    );
                }
                continue;
            }
            for (slot, slot_shifts) in shifts.iter().enumerate() {
                if slot_shifts.is_empty() {
                    self.transformed[tile_len][slot] = NttRing::zero();
                } else if slot > 0 && *slot_shifts == shifts[slot - 1] {
                    // Equal coefficient positions have the same transform, even
                    // though the dot product uses a different key for each slot.
                    self.transformed[tile_len][slot] = self.transformed[tile_len][slot - 1].clone();
                } else if let Some(one_hot) = &prepared.one_hot {
                    one_hot.transform(slot_shifts, &mut self.transformed[tile_len][slot].limbs[0]);
                } else {
                    let mut coefficients = [0i8; D];
                    for &shift in *slot_shifts {
                        coefficients[shift] = 1;
                    }
                    self.transformed[tile_len][slot].assign_i8_with_lut(
                        &coefficients,
                        &prepared.params,
                        &prepared.lut,
                    );
                }
            }
            self.ntt_used[column] = true;
            tile_columns[tile_len] = column;
            tile_len += 1;
            if tile_len == COLUMN_TILE {
                self.accumulate_tile(prepared, &tile_columns);
                tile_len = 0;
            }
        }
        self.accumulate_tile(prepared, &tile_columns[..tile_len]);
        self.buffered = 0;
    }

    // Keep one matrix limb cache-resident across the column tile.
    fn accumulate_tile(&mut self, prepared: &PreparedNttCommit<'_, D>, columns: &[usize]) {
        if columns.is_empty() {
            return;
        }
        let n_a = prepared.matrix.len();
        for (a, row) in prepared.matrix.iter().enumerate() {
            for (limb, matrix) in row.iter().enumerate() {
                let matrix = &matrix[self.batch_start..self.batch_start + self.buffered];
                for (&column, transformed) in columns.iter().zip(&self.transformed) {
                    self.accumulators[column * n_a + a][limb].add_assign_pointwise_dot(
                        matrix,
                        &transformed[..self.buffered],
                        &prepared.params,
                    );
                }
            }
        }
    }

    fn reconstruct(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        let prime = prepared.params.primes[0];
        let n_a = prepared.matrix.len();
        for (column, used) in self.ntt_used.iter_mut().enumerate() {
            if !std::mem::take(used) {
                continue;
            }
            for a in 0..n_a {
                let output = column * n_a + a;
                for (limb, accumulator) in self.accumulators[output].iter_mut().enumerate() {
                    if let Some(one_hot) = &prepared.one_hot {
                        one_hot.to_library_order(&mut accumulator.limbs[0]);
                    }
                    inverse_ntt(
                        &mut accumulator.limbs[0],
                        prime,
                        &prepared.params.twiddles[0],
                        prepared.params.kernel_plan(),
                    );
                    for (digits, &value) in self.digit_accumulators[output]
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
}
