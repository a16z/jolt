use std::ops::Range;

use akita_algebra::ntt::butterfly::inverse_ntt;
use akita_algebra::ntt::{tile_dot, I32_LAZY_DOT_BATCH};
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
pub(super) const MAX_NTT_POSITIONS: usize = 252;
/// Key positions one dot pass covers.
const DOT_BATCH: usize = tile_dot::SLOTS;
/// Columns one dot pass serves, sharing its key loads.
const COLUMN_TILE: usize = 4;
const COMMIT_RING_DIMENSION: usize = 512;
const COMMIT_ONE_HOT_K: usize = 16;
const MAX_ACCUMULATED_POSITIONS: usize =
    (MAX_WIDE_ACCUMULATIONS / (COMMIT_RING_DIMENSION / COMMIT_ONE_HOT_K) / MAX_NTT_POSITIONS)
        * MAX_NTT_POSITIONS;
const NTT_MIN_SHIFTS_PER_RING: usize = 10;
/// Positions whose digit windows a sparse pass keeps loaded. Half a dot
/// batch: the windows of twelve positions overflow the first-level cache.
const SPARSE_SLOTS: usize = DOT_BATCH / 2;

/// A column whose batch goes through the digit windows: its shifts are
/// `lens[slot]` entries per slot, in slot order, from `start` on.
struct SparseColumn {
    column: usize,
    start: usize,
    lens: [usize; DOT_BATCH],
}
const _: () = assert!(MAX_NTT_POSITIONS.is_multiple_of(DOT_BATCH));
const _: () = assert!(MAX_ACCUMULATED_POSITIONS >= MAX_NTT_POSITIONS);
type NttRing<const D: usize> = CyclotomicCrtNtt<i32, 1, D>;

/// The limbs of `DOT_BATCH` consecutive key positions in [`tile_dot`]'s key
/// layout.
type KeyBatch = [i32; tile_dot::key_len(DIGIT_LIMBS, COMMIT_RING_DIMENSION)];
/// Allocations a large prepared key is split across, each filled by its own
/// pass. The host's retained region places a proof's later tables by the
/// sizes and order of these blocks: one block for the whole key, or eight
/// allocated at once, raised a 2^27-cycle proof's peak footprint by several
/// GiB.
const KEY_CHUNKS: usize = DIGIT_LIMBS;
/// Smallest block that region places. A key whose chunks would be smaller is
/// one zeroed allocation instead, which goes back to the system when freed:
/// freed blocks of a few MiB stay cached by the allocator, about the size of
/// the whole key at 2^20 cycles.
const KEY_CHUNK_MIN_BYTES: usize = 64 << 20;

/// The key's limbs by batch of `DOT_BATCH` positions, each batch in
/// [`tile_dot`]'s key layout and zero past the last position.
enum PreparedKey {
    Flat(Vec<i32>),
    Chunks {
        chunks: Vec<Vec<KeyBatch>>,
        batches_per_chunk: usize,
    },
}

impl PreparedKey {
    fn batch(&self, batch: usize) -> &[i32] {
        match self {
            Self::Flat(words) => {
                &words[batch * size_of::<KeyBatch>() / size_of::<i32>()..]
                    [..size_of::<KeyBatch>() / size_of::<i32>()]
            }
            Self::Chunks {
                chunks,
                batches_per_chunk,
            } => &chunks[batch / batches_per_chunk][batch % batches_per_chunk],
        }
    }
}

pub(super) struct PreparedNttCommit<'a, const D: usize> {
    params: CrtNttParamSet<i32, 1, D>,
    lut: DigitMontLut<i32, 1>,
    one_hot: Option<OneHotNtt>,
    matrix: PreparedKey,
    coefficients: &'a [CyclotomicRing<AkitaField, D>],
}

impl<'a, const D: usize> PreparedNttCommit<'a, D> {
    pub(super) fn new(
        source: &TraceOneHotColumn,
        plan: CommitInnerPlan,
        matrix_row: &'a [CyclotomicRing<AkitaField, D>],
    ) -> Option<Self> {
        if D != COMMIT_RING_DIMENSION
            || source.one_hot_k != COMMIT_ONE_HOT_K
            || plan.n_a != 1
            || plan.num_digits_inner != 1
        {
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
        let prime = params.primes[0];
        if params.pointwise_dot_batch_size() != I32_LAZY_DOT_BATCH
            || tile_dot::max_passes(prime) < MAX_NTT_POSITIONS / DOT_BATCH
        {
            return None;
        }
        // Split A into canonical base-2^16 limbs. Every integer convolution
        // coefficient is bounded by positions * (D/K) * (2^16-1), so one
        // small prime suffices when we reconstruct every 252 positions.
        // The binary input transform is shared by all eight A limbs.
        let coefficient_bound = MAX_NTT_POSITIONS * (D / source.one_hot_k) * 65535;
        if coefficient_bound as u64 >= prime.p as u64 / 2 {
            return None;
        }
        let _span = tracing::info_span!("trace_onehot_commit_prepare_ntt").entered();
        let lut = DigitMontLut::new_with_digit_bound(&params, 2);
        let one_hot = OneHotNtt::new(&params, &lut);
        // One pass over the positions: a coefficient leaves Montgomery form
        // once for its eight digits.
        let fill_batch = |batch: &mut [i32], rings: &[CyclotomicRing<AkitaField, D>]| {
            for (slot, ring) in rings.iter().enumerate() {
                let canonical: [u128; D] =
                    std::array::from_fn(|j| ring.coeffs[j].to_canonical_u128());
                for limb in 0..DIGIT_LIMBS {
                    let digits = std::array::from_fn(|j| {
                        ((canonical[j] >> (limb * DIGIT_BITS)) & 65535) as i128
                    });
                    let mut limb_ring = NttRing::from_centered_coefficients(&digits, &params);
                    if let Some(one_hot) = &one_hot {
                        one_hot.to_lane_order(&mut limb_ring.limbs[0]);
                    }
                    tile_dot::write_key(batch, DIGIT_LIMBS, limb, slot, &limb_ring.limbs[0], prime);
                }
            }
        };
        let positions = &matrix_row[..active_positions];
        let batches = active_positions.div_ceil(DOT_BATCH);
        let batch_len = tile_dot::key_len(DIGIT_LIMBS, D);
        let matrix = if batches * size_of::<KeyBatch>() / KEY_CHUNKS >= KEY_CHUNK_MIN_BYTES {
            let batches_per_chunk = batches.div_ceil(KEY_CHUNKS);
            let key_batch = |rings: &[CyclotomicRing<AkitaField, D>]| {
                #[expect(
                    clippy::large_stack_arrays,
                    reason = "192 KiB, moved straight into its slot of the collected vector"
                )]
                let mut batch: KeyBatch =
                    [0; tile_dot::key_len(DIGIT_LIMBS, COMMIT_RING_DIMENSION)];
                fill_batch(&mut batch, rings);
                batch
            };
            PreparedKey::Chunks {
                chunks: positions
                    .chunks(batches_per_chunk * DOT_BATCH)
                    .map(|positions| positions.par_chunks(DOT_BATCH).map(key_batch).collect())
                    .collect(),
                batches_per_chunk,
            }
        } else {
            let mut words = vec![0; batches * batch_len];
            words
                .par_chunks_mut(batch_len)
                .zip(positions.par_chunks(DOT_BATCH))
                .for_each(|(batch, rings)| fill_batch(batch, rings));
            PreparedKey::Flat(words)
        };
        Some(Self {
            params,
            lut,
            one_hot,
            matrix,
            coefficients: matrix_row,
        })
    }

    pub(super) fn commit_part(
        &self,
        source: &TraceOneHotColumn,
        block_ring_start: usize,
        rings: Range<usize>,
    ) -> Result<Vec<CyclotomicRing<AkitaField, D>>, AkitaError> {
        let mut scratch = NttCommitScratch::<D>::new(source);
        let mut result = vec![CyclotomicRing::zero(); source.rows.num_columns()];
        let mut accumulated_positions = 0;
        for start in (rings.start..rings.end).step_by(MAX_NTT_POSITIONS) {
            let end = start.saturating_add(MAX_NTT_POSITIONS).min(rings.end);
            visit_segment_ring_row_range::<D>(source, start, end, |ring, rows, masks| {
                scratch.push(self, ring - block_ring_start, rows, masks);
            })?;
            scratch.accumulate(self);
            scratch.reconstruct(self);
            accumulated_positions += end - start;
            if accumulated_positions == MAX_ACCUMULATED_POSITIONS {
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
    populated_rows: [usize; DOT_BATCH],
    buffered: usize,
    batch_start: usize,
    /// One [`tile_dot`] input per column of a tile.
    transformed: Vec<i32>,
    /// One transform's output on its way into `transformed`, and one limb's
    /// residues on their way out of `sums`.
    ring: NttRing<D>,
    /// Every column's [`tile_dot`] sums since the last reconstruction.
    sums: Vec<i64>,
    ntt_used: Vec<bool>,
    digit_accumulators: Vec<DigitAccumulator<D>>,
    windows: Vec<DigitWindows<D>>,
    shifts: Vec<usize>,
    /// The batch's sparse columns and their shifts, back to back.
    sparse: Vec<SparseColumn>,
    sparse_shifts: Vec<usize>,
}

impl<const D: usize> NttCommitScratch<D> {
    fn new(source: &TraceOneHotColumn) -> Self {
        let num_columns = source.rows.num_columns();
        let rows_per_ring = D / source.one_hot_k;
        Self {
            num_columns,
            rows_per_ring,
            one_hot_k: source.one_hot_k,
            rows: vec![0; DOT_BATCH * rows_per_ring * num_columns],
            masks: vec![0; DOT_BATCH * rows_per_ring],
            populated_rows: [0; DOT_BATCH],
            buffered: 0,
            batch_start: 0,
            transformed: vec![0; COLUMN_TILE * tile_dot::input_len(D)],
            ring: NttRing::zero(),
            sums: vec![0; num_columns * tile_dot::sums_len(DIGIT_LIMBS, D)],
            ntt_used: vec![false; num_columns],
            digit_accumulators: vec![[Fp128x8i32([0; 8]); D]; num_columns],
            windows: (0..SPARSE_SLOTS).map(|_| DigitWindows::new()).collect(),
            shifts: vec![0; DOT_BATCH * rows_per_ring],
            sparse: Vec::with_capacity(num_columns),
            sparse_shifts: Vec::with_capacity(num_columns * DOT_BATCH * NTT_MIN_SHIFTS_PER_RING),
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
            // A batch is one key entry: a range that starts inside one leaves
            // the slots before it empty.
            let lead = position % DOT_BATCH;
            self.batch_start = position - lead;
            self.populated_rows[..lead].fill(0);
            self.buffered = lead;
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
        let mut tile_columns = [0usize; COLUMN_TILE];
        let mut tile_len = 0;
        let num_columns = self.num_columns;
        let rows_per_ring = self.rows_per_ring;
        let one_hot_k = self.one_hot_k;
        for column in 0..num_columns {
            let rows = &self.rows;
            let masks = &self.masks;
            let mut selected = 0;
            let mut shifts = [&[][..]; DOT_BATCH];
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
            if selected < self.buffered * NTT_MIN_SHIFTS_PER_RING {
                let start = self.sparse_shifts.len();
                for slot_shifts in shifts {
                    self.sparse_shifts.extend_from_slice(slot_shifts);
                }
                self.sparse.push(SparseColumn {
                    column,
                    start,
                    lens: shifts.map(<[usize]>::len),
                });
                continue;
            }
            let input_len = tile_dot::input_len(D);
            let input = &mut self.transformed[tile_len * input_len..][..input_len];
            for (slot, slot_shifts) in shifts.iter().enumerate() {
                if slot_shifts.is_empty() {
                    tile_dot::clear_input(input, slot, D);
                    continue;
                }
                if slot > 0 && *slot_shifts == shifts[slot - 1] {
                    // Equal coefficient positions have the same transform, even
                    // though the dot product uses a different key for each slot.
                    tile_dot::copy_input(input, slot - 1, slot, D);
                    continue;
                }
                if let Some(one_hot) = &prepared.one_hot {
                    one_hot.transform(slot_shifts, tile_dot::input_slot_mut(input, slot, D));
                } else {
                    let mut coefficients = [0i8; D];
                    for &shift in *slot_shifts {
                        coefficients[shift] = 1;
                    }
                    self.ring
                        .assign_i8_with_lut(&coefficients, &prepared.params, &prepared.lut);
                    prepared.params.primes[0].reduce_range_in_place(&mut self.ring.limbs[0]);
                    tile_dot::write_input(input, slot, &self.ring.limbs[0]);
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
        self.accumulate_sparse(prepared);
        self.buffered = 0;
    }

    /// Adds the batch's sparse columns through the digit windows, a few
    /// positions at a time so that their windows stay cache-resident across
    /// the columns.
    fn accumulate_sparse(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        for first in (0..self.buffered).step_by(SPARSE_SLOTS) {
            let slots = first..(first + SPARSE_SLOTS).min(self.buffered);
            if self
                .sparse
                .iter()
                .all(|sparse| sparse.lens[slots.clone()].iter().all(|&len| len == 0))
            {
                continue;
            }
            for (window, slot) in self.windows.iter_mut().zip(slots.clone()) {
                window.load(&prepared.coefficients[self.batch_start + slot]);
            }
            for sparse in &self.sparse {
                let mut offset = sparse.start + sparse.lens[..first].iter().sum::<usize>();
                let mut slot_shifts = [&[][..]; SPARSE_SLOTS];
                for (slot_shifts, &len) in slot_shifts.iter_mut().zip(&sparse.lens[slots.clone()]) {
                    *slot_shifts = &self.sparse_shifts[offset..offset + len];
                    offset += len;
                }
                DigitWindows::accumulate_slots(
                    &self.windows[..slots.len()],
                    &mut self.digit_accumulators[sparse.column],
                    &slot_shifts[..slots.len()],
                );
            }
        }
        self.sparse.clear();
        self.sparse_shifts.clear();
    }

    /// One pass over the batch's key entry serves every limb of every column
    /// in the tile.
    fn accumulate_tile(&mut self, prepared: &PreparedNttCommit<'_, D>, columns: &[usize]) {
        if columns.is_empty() {
            return;
        }
        let per_column = tile_dot::sums_len(DIGIT_LIMBS, D);
        let mut tile: [&mut [i64]; COLUMN_TILE] = Default::default();
        let mut rest = self.sums.as_mut_slice();
        let mut next_column = 0;
        // Tile columns are increasing, so their sums split off in order.
        for (sums, &column) in tile.iter_mut().zip(columns) {
            let (_, tail) =
                std::mem::take(&mut rest).split_at_mut((column - next_column) * per_column);
            let (chosen, tail) = tail.split_at_mut(per_column);
            *sums = chosen;
            rest = tail;
            next_column = column + 1;
        }
        tile_dot::accumulate(
            &mut tile[..columns.len()],
            prepared.matrix.batch(self.batch_start / DOT_BATCH),
            &self.transformed[..columns.len() * tile_dot::input_len(D)],
            DIGIT_LIMBS,
            D,
            prepared.params.primes[0],
            prepared.params.kernel_plan(),
        );
    }

    fn reconstruct(&mut self, prepared: &PreparedNttCommit<'_, D>) {
        let prime = prepared.params.primes[0];
        let per_column = tile_dot::sums_len(DIGIT_LIMBS, D);
        for column in 0..self.num_columns {
            if !std::mem::take(&mut self.ntt_used[column]) {
                continue;
            }
            let sums = &mut self.sums[column * per_column..][..per_column];
            let residues = &mut self.ring.limbs[0];
            for limb in 0..DIGIT_LIMBS {
                tile_dot::reduce(
                    sums,
                    DIGIT_LIMBS,
                    limb,
                    residues,
                    prime,
                    prepared.params.kernel_plan(),
                );
                if let Some(one_hot) = &prepared.one_hot {
                    one_hot.to_library_order(residues);
                }
                inverse_ntt(
                    residues,
                    prime,
                    &prepared.params.twiddles[0],
                    prepared.params.kernel_plan(),
                );
                for (digits, &value) in self.digit_accumulators[column]
                    .iter_mut()
                    .zip(residues.iter())
                {
                    // Multiplication by raw 1 removes Montgomery scaling. Akita's signed
                    // reduction returns z = (a - t*p) / 2^32 with a, t signed 32-bit words;
                    // `NttPrime::new` asserts p < 2^30, so |a - t*p| < 2^62 fits in i64 and
                    // |z| < (p+1)/2: z is already the centered residue in [-(p-1)/2, (p-1)/2].
                    digits.0[limb] += prime.mul(value, MontCoeff::from_raw(1)).raw();
                }
            }
            sums.fill(0);
        }
    }
}
