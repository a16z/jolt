use std::cmp::Reverse;
use std::mem::size_of;
#[cfg(feature = "parallel")]
use std::mem::MaybeUninit;
use std::ops::Range;
use std::slice;
use std::sync::Arc;

use jolt_field::Prime128Offset6A23801F as AkitaField;
use metal::{
    objc::rc::autoreleasepool, Buffer, ComputePipelineState, MTLDispatchType, MTLResourceOptions,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::{
    alloc_bytes, checked_u32, checked_u32_mul, compile_r0_pair, encode_dispatch_1d, field_bytes,
    host_slice, plan_tiles, validate_buffer_sizes, validate_finalized_sums, HandoffCheckBuffers,
    PrefixGroup, RamCycleHandoff, SliceCursor, TileMeta, TilePlan, FINALIZE_THREADS,
    HANDOFF_CHECK_PIPELINE, THREADS, TILE_LANES,
};
use crate::metal::solinas::{
    allocate_buffer, create_command_buffer, create_compute_encoder,
    create_compute_encoder_with_dispatch_type, validate_completed_command, Fp128, MetalError,
    PendingFill, SolinasMetal,
};

const SECOND_TILE_WARPS_PER_TG: usize = 4;
const SECOND_TILE_THREADS_PER_TG: u64 = (TILE_LANES * SECOND_TILE_WARPS_PER_TG) as u64;

const LOAD_PIPELINE: &str = "solinas_ram_cycle_second_load";
const RO_LOAD_PIPELINE: &str = "solinas_ram_cycle_second_ro_load";
const MESSAGE_PIPELINE: &str = "solinas_ram_cycle_second_message";
const RO_MESSAGE_PIPELINE: &str = "solinas_ram_cycle_second_ro_message";
const FINALIZE_PIPELINE: &str = "solinas_ram_cycle_second_finalize";
const HANDOFF_PIPELINE: &str = "solinas_ram_cycle_second_handoff";
const RO_HANDOFF_PIPELINE: &str = "solinas_ram_cycle_second_ro_handoff";
const SPLIT_SEG_PIPELINE: &str = "solinas_ram_cycle_second_split_seg";
const SPLIT_REDUCE_PIPELINE: &str = "solinas_ram_cycle_second_split_reduce";
const SPLIT_HANDOFF_REDUCE_PIPELINE: &str = "solinas_ram_cycle_second_split_handoff_reduce";
const CHUNK_GROUPS: usize = 64;
const DEFAULT_SPLIT_SEG_BITS: usize = 7;

/// Layout matches `RamCycleSecondParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    round: u32,
    in_bits: u32,
    tiles: u32,
    stride_bits: u32,
}

/// Layout matches `RamCycleSecondSums` in `shader.metal`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct SecondSums {
    fields: [Fp128; 3],
    invalid: u32,
}

/// Layout matches `RamCycleSplitSegInfo` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SplitSegInfo {
    prev: u64,
    next: u64,
    block_hi: u32,
    _pad: u32,
}

/// Layout matches `RamCycleSplitCellMeta` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SplitCellMeta {
    prev_val: u64,
    cell_id: u32,
    seg_start: u32,
    seg_count: u32,
    _pad: u32,
}

/// Layout matches `RamCycleSecondFinalizeCounts` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct SecondFinalizeCounts {
    rw_count: u32,
    ro_count: u32,
    split_count: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<Params>() == 16);
const _: () = assert!(size_of::<SecondSums>() == 64);
const _: () = assert!(size_of::<SplitSegInfo>() == 24);
const _: () = assert!(size_of::<SplitCellMeta>() == 24);
const _: () = assert!(size_of::<SecondFinalizeCounts>() == 16);

pub(crate) struct RamCycleSecondSource {
    pub(super) context: SolinasMetal,
    pub(super) groups: Arc<Vec<PrefixGroup>>,
}

#[derive(Clone, Copy)]
pub(crate) struct RamCycleCell {
    pub(crate) row: u32,
    pub(crate) column: u32,
    pub(crate) prev_val: u64,
    pub(crate) next_val: u64,
}

#[derive(Clone, Copy)]
struct Group {
    /// Column in high 32 bits, block in low 32 bits.
    key: u64,
    pre: u64,
    post: u64,
    source: u32,
    has_write: bool,
}

struct RowSplitCell {
    prev_val: u64,
    rw_cell_offset: u32,
    seg_start: u32,
    seg_count: u32,
}

struct RowSplitSeg {
    group_start: u32,
    len: u32,
    prev: u64,
    next: u64,
    block_hi: u32,
}

struct Row {
    rw_groups: Vec<Group>,
    rw_chunk_groups: Vec<u32>,
    rw_chunk_cells: Vec<u32>,
    ro_groups: Vec<Group>,
    ro_chunk_groups: Vec<u32>,
    ro_chunk_cells: Vec<u32>,
    split_groups: Vec<Group>,
    split_segs: Vec<RowSplitSeg>,
    split_cells: Vec<RowSplitCell>,
    ro_cells: Vec<RamCycleCell>,
    rw_cells: Vec<RamCycleCell>,
}

impl Row {
    fn new(row: u32, mut groups: Vec<Group>, bits: usize, seg_bits: usize) -> Self {
        const DIGIT_BITS: u32 = 11;
        let (min_col, max_col) = groups.iter().fold((u32::MAX, 0u32), |(lo, hi), g| {
            let col = (g.key >> 32) as u32;
            (lo.min(col), hi.max(col))
        });
        let mut columns = max_col.saturating_sub(min_col);
        if columns != 0 {
            let mut scratch: Vec<Group> = Vec::with_capacity(groups.len());
            let mut shift = 0u32;
            while columns != 0 {
                let digit = |g: &Group| {
                    ((((g.key >> 32) as u32) - min_col) >> shift & ((1 << DIGIT_BITS) - 1)) as usize
                };
                let mut starts = [0u32; 1 << DIGIT_BITS];
                for g in &groups {
                    starts[digit(g)] += 1;
                }
                let mut next = 0;
                for start in &mut starts {
                    next += std::mem::replace(start, next);
                }
                let dst = scratch.spare_capacity_mut();
                for g in &groups {
                    let slot = &mut starts[digit(g)];
                    let _ = dst[*slot as usize].write(*g);
                    *slot += 1;
                }
                // SAFETY: `starts` is the exclusive prefix sum of the digit histogram.
                unsafe { scratch.set_len(groups.len()) };
                std::mem::swap(&mut groups, &mut scratch);
                scratch.clear();
                shift += DIGIT_BITS;
                columns >>= DIGIT_BITS;
            }
        }
        Self::from_sorted(row, &groups, bits, seg_bits)
    }

    /// Requires `(column, block)` order, supplied by the stable column sort in `Row::new`.
    fn from_sorted(row: u32, groups: &[Group], bits: usize, seg_bits: usize) -> Self {
        let (mut rw_groups, mut rw_chunk_groups, mut rw_chunk_cells, mut rw_cells) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut rw_chunk_start, mut rw_gap) = (0usize, false);
        let (mut ro_groups, mut ro_chunk_groups, mut ro_chunk_cells, mut ro_cells) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut ro_chunk_start = 0usize;
        let (mut split_groups, mut split_segs, mut split_cells) =
            (Vec::new(), Vec::new(), Vec::new());

        let split_enabled = seg_bits < bits;
        let seg_blocks = 1usize << seg_bits;
        let seg_mask = !((1u32 << seg_bits) - 1);

        let mut pos = 0usize;
        while pos < groups.len() {
            let column = (groups[pos].key >> 32) as u32;
            let run_start = pos;
            let mut cell_has_write = false;
            while pos < groups.len() && (groups[pos].key >> 32) as u32 == column {
                cell_has_write |= groups[pos].has_write || groups[pos].pre != groups[pos].post;
                pos += 1;
            }
            let run_len = pos - run_start;
            let (first, last) = (groups[run_start], groups[pos - 1]);
            let cell = RamCycleCell {
                row,
                column,
                prev_val: first.pre,
                next_val: last.post,
            };
            if split_enabled && run_len > seg_blocks {
                let rw_cell_offset = rw_cells.len() as u32;
                rw_cells.push(cell);
                rw_gap = true;
                let seg_start = split_segs.len() as u32;
                let mut seg_pos = run_start;
                while seg_pos < pos {
                    let block_hi = ((groups[seg_pos].key as u32) & 0x3fff_ffff) & seg_mask;
                    let s_start = seg_pos;
                    while seg_pos < pos
                        && (((groups[seg_pos].key as u32) & 0x3fff_ffff) & seg_mask) == block_hi
                    {
                        seg_pos += 1;
                    }
                    let g_start = split_groups.len() as u32;
                    split_groups.extend_from_slice(&groups[s_start..seg_pos]);
                    split_segs.push(RowSplitSeg {
                        group_start: g_start,
                        len: (seg_pos - s_start) as u32,
                        prev: groups[s_start].pre,
                        next: groups[seg_pos - 1].post,
                        block_hi,
                    });
                }
                split_cells.push(RowSplitCell {
                    prev_val: first.pre,
                    rw_cell_offset,
                    seg_start,
                    seg_count: split_segs.len() as u32 - seg_start,
                });
            } else if !cell_has_write {
                let gpos = ro_groups.len();
                let cur_len = gpos - ro_chunk_start;
                if gpos == 0
                    || cur_len >= CHUNK_GROUPS
                    || (split_enabled && cur_len > 0 && cur_len + run_len > seg_blocks)
                {
                    ro_chunk_start = gpos;
                    ro_chunk_groups.push(gpos as u32);
                    ro_chunk_cells.push(ro_cells.len() as u32);
                }
                ro_cells.push(cell);
                ro_groups.extend_from_slice(&groups[run_start..pos]);
            } else {
                let gpos = rw_groups.len();
                let cur_len = gpos - rw_chunk_start;
                if gpos == 0
                    || rw_gap
                    || cur_len >= CHUNK_GROUPS
                    || (split_enabled && cur_len > 0 && cur_len + run_len > seg_blocks)
                {
                    rw_chunk_start = gpos;
                    rw_chunk_groups.push(gpos as u32);
                    rw_chunk_cells.push(rw_cells.len() as u32);
                    rw_gap = false;
                }
                rw_cells.push(cell);
                rw_groups.extend_from_slice(&groups[run_start..pos]);
            }
        }
        Self {
            rw_groups,
            rw_chunk_groups,
            rw_chunk_cells,
            ro_groups,
            ro_chunk_groups,
            ro_chunk_cells,
            split_groups,
            split_segs,
            split_cells,
            ro_cells,
            rw_cells,
        }
    }
}

struct SecondStreamBufs {
    keys: Buffer,
    pre: Buffer,
    post: Option<Buffer>,
    source: Buffer,
    val_diffs: Option<Buffer>,
    ras: Buffer,
    tiles: Buffer,
    lane_lens: Buffer,
    lane_ids: Buffer,
    partials: Buffer,
    total_slots: usize,
    tile_count: usize,
}

fn stream_buf_sizes(
    plan: &TilePlan,
    has_rw: bool,
    partial_tiles: usize,
) -> Result<[u64; 10], MetalError> {
    let keys = alloc_bytes(plan.slots, size_of::<u32>())?;
    let vals = alloc_bytes(plan.slots, size_of::<u64>())?;
    let fields = field_bytes(plan.slots)?;
    let lanes = alloc_bytes(plan.padded_lanes, size_of::<u32>())?;
    Ok([
        keys,
        vals,
        if has_rw { vals } else { 0 },
        keys,
        if has_rw { fields } else { 0 },
        fields,
        alloc_bytes(plan.tiles, size_of::<TileMeta>())?,
        lanes,
        lanes,
        field_bytes(3 * partial_tiles)?,
    ])
}

fn alloc_second_stream(
    alloc: &impl Fn(u64) -> Result<Buffer, MetalError>,
    s: [u64; 10],
    plan: &TilePlan,
) -> Result<SecondStreamBufs, MetalError> {
    Ok(SecondStreamBufs {
        keys: alloc(s[0])?,
        pre: alloc(s[1])?,
        post: (s[2] > 0).then(|| alloc(s[2])).transpose()?,
        source: alloc(s[3])?,
        val_diffs: (s[4] > 0).then(|| alloc(s[4])).transpose()?,
        ras: alloc(s[5])?,
        tiles: alloc(s[6])?,
        lane_lens: alloc(s[7])?,
        lane_ids: alloc(s[8])?,
        partials: alloc(s[9])?,
        total_slots: plan.slots,
        tile_count: plan.tiles,
    })
}

pub(crate) struct RamCycleSecondLevel {
    context: SolinasMetal,
    load: ComputePipelineState,
    ro_load: ComputePipelineState,
    message_r0: ComputePipelineState,
    message: ComputePipelineState,
    ro_message_r0: ComputePipelineState,
    ro_message: ComputePipelineState,
    finalize: ComputePipelineState,
    handoff: ComputePipelineState,
    ro_handoff: ComputePipelineState,
    split_seg: ComputePipelineState,
    split_reduce: ComputePipelineState,
    split_handoff_reduce: ComputePipelineState,
    check_handoff: ComputePipelineState,
    // Drop order: wait on the private-queue fill before releasing output buffers.
    outputs_fill: PendingFill,
    rw: SecondStreamBufs,
    ro: SecondStreamBufs,
    split: SecondStreamBufs,
    split_seg_infos: Buffer,
    split_cell_metas: Buffer,
    split_seg_out: Buffer,
    tables: Buffer,
    e_in: Buffer,
    e_out: Buffer,
    sums: Buffer,
    cell_values: Buffer,
    invalid_handoff: Buffer,
    groups: usize,
    split_cell_count: usize,
    split_seg_bits: usize,
    bits: usize,
    weight_capacity: usize,
    cells: Vec<RamCycleCell>,
    row_cell_splits: Vec<(Range<usize>, Range<usize>)>,
}

struct ChunkRef {
    len: u32,
    row_idx: u32,
    group_start: u32,
    lane_id: u32,
}

fn push_chunk_refs(
    chunk_groups: &[u32],
    chunk_cells: &[u32],
    groups_len: u32,
    row_idx: u32,
    first_cell: u32,
    cells_len: usize,
    out: &mut Vec<ChunkRef>,
) -> Result<(), MetalError> {
    for (idx, &start) in chunk_groups.iter().enumerate() {
        let end = chunk_groups.get(idx + 1).copied().unwrap_or(groups_len);
        let lane_id = first_cell
            .checked_add(chunk_cells[idx])
            .ok_or(MetalError::InputTooLong(cells_len))?;
        out.push(ChunkRef {
            len: end - start,
            row_idx,
            group_start: start,
            lane_id,
        });
    }
    Ok(())
}

fn sort_and_plan_chunks(refs: &mut [ChunkRef]) -> Result<TilePlan, MetalError> {
    #[cfg(feature = "parallel")]
    refs.par_sort_unstable_by_key(|chunk| Reverse(chunk.len));
    #[cfg(not(feature = "parallel"))]
    refs.sort_unstable_by_key(|chunk| Reverse(chunk.len));
    let lens: Vec<u32> = refs.iter().map(|chunk| chunk.len).collect();
    plan_tiles(&lens)
}

#[cfg(feature = "parallel")]
fn partition_row_groups_by_column_quantiles(
    first_block: usize,
    last_block: usize,
    group_offsets: &[u32],
    prefix_groups: &[PrefixGroup],
    num_buckets: usize,
) -> Vec<Vec<Group>> {
    const HIST_BITS: u32 = 12;
    const HIST_BINS: usize = 1 << HIST_BITS;

    let start_g = group_offsets[first_block] as usize;
    let end_g = group_offsets[last_block] as usize;
    let total = end_g - start_g;
    if total == 0 {
        return vec![Vec::new()];
    }
    let stride = (total / 4096).clamp(1, 64);
    let (mut min_col, mut max_col, mut idx) = (u32::MAX, 0u32, start_g);
    while idx < end_g {
        let col = prefix_groups[idx].column;
        min_col = min_col.min(col);
        max_col = max_col.max(col);
        idx += stride;
    }
    let last_col = prefix_groups[end_g - 1].column;
    min_col = min_col.min(last_col);
    max_col = max_col.max(last_col);

    if min_col >= max_col || num_buckets <= 1 {
        let mut single = Vec::with_capacity(total);
        for block in first_block..last_block {
            let start = group_offsets[block] as usize;
            let end = group_offsets[block + 1] as usize;
            for (offset, group) in prefix_groups[start..end].iter().enumerate() {
                single.push(Group {
                    key: u64::from(group.column) << 32 | block as u64,
                    pre: group.pre,
                    post: group.post,
                    source: (start + offset) as u32,
                    has_write: group.has_write,
                });
            }
        }
        return vec![single];
    }

    let hist_shift = (max_col - min_col).bit_width().saturating_sub(HIST_BITS);
    let col_to_bin = |col: u32| -> usize {
        ((col.saturating_sub(min_col) >> hist_shift) as usize).min(HIST_BINS - 1)
    };
    let block_span = last_block - first_block;
    let num_slices = 18usize.min(block_span).max(1);
    let slice_blocks = block_span.div_ceil(num_slices);

    let slice_hists: Vec<Vec<u32>> = (0..num_slices)
        .into_par_iter()
        .map(|s| {
            let b_lo = first_block + s * slice_blocks;
            let b_hi = (b_lo + slice_blocks).min(last_block);
            let mut hist = vec![0u32; HIST_BINS];
            if b_lo < b_hi {
                for g in &prefix_groups[group_offsets[b_lo] as usize..group_offsets[b_hi] as usize]
                {
                    hist[col_to_bin(g.column)] += 1;
                }
            }
            hist
        })
        .collect();

    let mut global_hist = vec![0u32; HIST_BINS];
    for sh in &slice_hists {
        for (dst, &c) in global_hist.iter_mut().zip(sh) {
            *dst += c;
        }
    }

    let mut bin_to_bucket = vec![0u8; HIST_BINS];
    let (mut bucket_idx, mut running, mut cur_bucket_count) = (0usize, 0usize, 0usize);
    for (bin, &count) in global_hist.iter().enumerate() {
        let c = count as usize;
        if c == 0 {
            bin_to_bucket[bin] = bucket_idx as u8;
            continue;
        }
        if cur_bucket_count > 0
            && bucket_idx + 1 < num_buckets
            && running * num_buckets >= (bucket_idx + 1) * total
        {
            bucket_idx += 1;
            cur_bucket_count = 0;
        }
        bin_to_bucket[bin] = bucket_idx as u8;
        running += c;
        cur_bucket_count += c;
    }
    let actual_buckets = bucket_idx + 1;

    let mut slice_counts = vec![vec![0usize; actual_buckets]; num_slices];
    let mut bucket_totals = vec![0usize; actual_buckets];
    for (s, sh) in slice_hists.iter().enumerate() {
        for (bin, &c) in sh.iter().enumerate() {
            if c != 0 {
                let b = bin_to_bucket[bin] as usize;
                slice_counts[s][b] += c as usize;
                bucket_totals[b] += c as usize;
            }
        }
    }

    let mut bucket_vecs: Vec<Vec<Group>> = bucket_totals
        .iter()
        .map(|&n| Vec::with_capacity(n))
        .collect();
    let mut slice_dests: Vec<Vec<&mut [MaybeUninit<Group>]>> = (0..num_slices)
        .map(|_| Vec::with_capacity(actual_buckets))
        .collect();
    for (b, bvec) in bucket_vecs.iter_mut().enumerate() {
        let mut rest = bvec.spare_capacity_mut();
        for s in 0..num_slices {
            let (head, tail) = rest.split_at_mut(slice_counts[s][b]);
            slice_dests[s].push(head);
            rest = tail;
        }
    }

    slice_dests
        .into_par_iter()
        .enumerate()
        .for_each(|(s, mut dests)| {
            let b_lo = first_block + s * slice_blocks;
            let b_hi = (b_lo + slice_blocks).min(last_block);
            let mut cursors = vec![0usize; actual_buckets];
            for block in b_lo..b_hi {
                let start = group_offsets[block] as usize;
                let end = group_offsets[block + 1] as usize;
                for (offset, group) in prefix_groups[start..end].iter().enumerate() {
                    let b = bin_to_bucket[col_to_bin(group.column)] as usize;
                    let pos = cursors[b];
                    let _ = dests[b][pos].write(Group {
                        key: u64::from(group.column) << 32 | block as u64,
                        pre: group.pre,
                        post: group.post,
                        source: (start + offset) as u32,
                        has_write: group.has_write,
                    });
                    cursors[b] = pos + 1;
                }
            }
        });

    for (bvec, &n) in bucket_vecs.iter_mut().zip(&bucket_totals) {
        // SAFETY: each slice initialized every slot of its disjoint subslice summing to `n`.
        unsafe { bvec.set_len(n) };
    }
    bucket_vecs
}

impl RamCycleSecondSource {
    pub(crate) fn build(
        self,
        group_offsets: &[u32],
        bits: usize,
        weight_capacity: usize,
    ) -> Result<RamCycleSecondLevel, MetalError> {
        self.build_with_split_seg_bits(group_offsets, bits, weight_capacity, DEFAULT_SPLIT_SEG_BITS)
    }

    fn build_with_split_seg_bits(
        self,
        group_offsets: &[u32],
        bits: usize,
        weight_capacity: usize,
        split_seg_bits: usize,
    ) -> Result<RamCycleSecondLevel, MetalError> {
        let blocks = group_offsets.len().saturating_sub(1);
        let groups = group_offsets.last().copied().unwrap_or(0) as usize;
        if groups == 0 || blocks == 0 {
            return Err(MetalError::EmptyInput);
        }
        if blocks > (1usize << 30) {
            return Err(MetalError::InputTooLong(blocks));
        }
        if bits == 0 || bits >= u32::BITS as usize || self.groups.len() != groups {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle second level has the wrong shape",
            ));
        }
        let seg_bits = split_seg_bits.max(1).min(bits);
        let _ = checked_u32_mul(groups, 2)?;
        let row_blocks = 1usize
            .checked_shl(bits as u32)
            .ok_or(MetalError::InputTooLong(bits))?;
        let row_count = blocks.div_ceil(row_blocks);
        let _ = checked_u32(row_count)?;
        let build_row_single = |row: usize| {
            let first_block = row * row_blocks;
            let last_block = (first_block + row_blocks).min(blocks);
            let cap = (group_offsets[last_block] - group_offsets[first_block]) as usize;
            let mut row_groups = Vec::with_capacity(cap);
            for block in first_block..last_block {
                let start = group_offsets[block] as usize;
                let end = group_offsets[block + 1] as usize;
                for (offset, group) in self.groups[start..end].iter().enumerate() {
                    row_groups.push(Group {
                        key: u64::from(group.column) << 32 | block as u64,
                        pre: group.pre,
                        post: group.post,
                        source: (start + offset) as u32,
                        has_write: group.has_write,
                    });
                }
            }
            Row::new(row as u32, row_groups, bits, seg_bits)
        };
        #[cfg(feature = "parallel")]
        let rows: Vec<Row> = if row_count < 16 && groups >= 65_536 {
            let num_buckets = (32 / row_count).clamp(2, 32);
            let mut tasks: Vec<(u32, Vec<Group>)> = Vec::with_capacity(row_count * num_buckets);
            for row in 0..row_count {
                let first_block = row * row_blocks;
                let last_block = (first_block + row_blocks).min(blocks);
                for bucket in partition_row_groups_by_column_quantiles(
                    first_block,
                    last_block,
                    group_offsets,
                    &self.groups,
                    num_buckets,
                ) {
                    if !bucket.is_empty() {
                        tasks.push((row as u32, bucket));
                    }
                }
            }
            tasks
                .into_par_iter()
                .map(|(row, bucket)| Row::new(row, bucket, bits, seg_bits))
                .collect()
        } else {
            (0..row_count)
                .into_par_iter()
                .map(build_row_single)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let rows: Vec<Row> = (0..row_count).map(build_row_single).collect();

        if rows
            .iter()
            .map(|r| r.rw_groups.len() + r.ro_groups.len() + r.split_groups.len())
            .sum::<usize>()
            != groups
        {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle second level disagrees with the prefix's groups",
            ));
        }

        let mut chunk_refs = Vec::with_capacity(rows.iter().map(|r| r.rw_chunk_groups.len()).sum());
        let mut ro_chunk_refs =
            Vec::with_capacity(rows.iter().map(|r| r.ro_chunk_groups.len()).sum());
        let mut split_chunk_refs =
            Vec::with_capacity(rows.iter().map(|r| r.split_segs.len()).sum());
        let mut split_seg_infos = Vec::with_capacity(split_chunk_refs.capacity());
        let mut split_cell_metas =
            Vec::with_capacity(rows.iter().map(|r| r.split_cells.len()).sum());
        let mut cells = Vec::with_capacity(
            rows.iter()
                .map(|r| r.ro_cells.len() + r.rw_cells.len())
                .sum(),
        );
        let mut row_cell_splits = Vec::with_capacity(rows.len());
        for (row_idx, row) in rows.iter().enumerate() {
            let ro_start = cells.len();
            let row_idx_u32 = checked_u32(row_idx)?;
            push_chunk_refs(
                &row.ro_chunk_groups,
                &row.ro_chunk_cells,
                checked_u32(row.ro_groups.len())?,
                row_idx_u32,
                checked_u32(ro_start)?,
                cells.len(),
                &mut ro_chunk_refs,
            )?;
            cells.extend_from_slice(&row.ro_cells);
            let ro_end = cells.len();
            let rw_first_cell = checked_u32(ro_end)?;
            push_chunk_refs(
                &row.rw_chunk_groups,
                &row.rw_chunk_cells,
                checked_u32(row.rw_groups.len())?,
                row_idx_u32,
                rw_first_cell,
                cells.len(),
                &mut chunk_refs,
            )?;
            let row_seg_base = checked_u32(split_seg_infos.len())?;
            for seg in &row.split_segs {
                let seg_id = checked_u32(split_seg_infos.len())?;
                split_seg_infos.push(SplitSegInfo {
                    prev: seg.prev,
                    next: seg.next,
                    block_hi: seg.block_hi,
                    _pad: 0,
                });
                split_chunk_refs.push(ChunkRef {
                    len: seg.len,
                    row_idx: row_idx_u32,
                    group_start: seg.group_start,
                    lane_id: seg_id,
                });
            }
            for sc in &row.split_cells {
                let cell_id = rw_first_cell
                    .checked_add(sc.rw_cell_offset)
                    .ok_or(MetalError::InputTooLong(cells.len()))?;
                let seg_start = row_seg_base
                    .checked_add(sc.seg_start)
                    .ok_or(MetalError::InputTooLong(split_seg_infos.len()))?;
                split_cell_metas.push(SplitCellMeta {
                    prev_val: sc.prev_val,
                    cell_id,
                    seg_start,
                    seg_count: sc.seg_count,
                    _pad: 0,
                });
            }
            cells.extend_from_slice(&row.rw_cells);
            row_cell_splits.push((ro_start..ro_end, ro_end..cells.len()));
        }
        let _ = checked_u32_mul(cells.len(), 2)?;
        if chunk_refs.is_empty() && ro_chunk_refs.is_empty() && split_chunk_refs.is_empty() {
            return Err(MetalError::EmptyInput);
        }
        let rw_plan = sort_and_plan_chunks(&mut chunk_refs)?;
        let ro_plan = sort_and_plan_chunks(&mut ro_chunk_refs)?;
        let split_plan = sort_and_plan_chunks(&mut split_chunk_refs)?;
        let split_cell_count = split_cell_metas.len();
        let split_reduce_warps = split_cell_count.div_ceil(TILE_LANES);
        let split_seg_count = split_seg_infos.len();
        let _ = checked_u32_mul(split_seg_count, 2)?;
        let split_partial_tiles = split_plan.tiles.max(split_reduce_warps);
        let total_tiles = rw_plan
            .tiles
            .checked_add(ro_plan.tiles)
            .and_then(|v| v.checked_add(split_partial_tiles))
            .ok_or(MetalError::InputTooLong(rw_plan.tiles))?;
        let _ = checked_u32_mul(total_tiles, 3)?;

        let context = self.context;
        let load = context.compile_named_pipeline(LOAD_PIPELINE)?;
        let ro_load = context.compile_named_pipeline(RO_LOAD_PIPELINE)?;
        let (message_r0, message) = compile_r0_pair(&context, MESSAGE_PIPELINE)?;
        let (ro_message_r0, ro_message) = compile_r0_pair(&context, RO_MESSAGE_PIPELINE)?;
        let finalize = context.compile_named_pipeline(FINALIZE_PIPELINE)?;
        let handoff = context.compile_named_pipeline(HANDOFF_PIPELINE)?;
        let ro_handoff = context.compile_named_pipeline(RO_HANDOFF_PIPELINE)?;
        let split_seg = context.compile_named_pipeline(SPLIT_SEG_PIPELINE)?;
        let split_reduce = context.compile_named_pipeline(SPLIT_REDUCE_PIPELINE)?;
        let split_handoff_reduce = context.compile_named_pipeline(SPLIT_HANDOFF_REDUCE_PIPELINE)?;
        let check_handoff = context.compile_named_pipeline(HANDOFF_CHECK_PIPELINE)?;

        for pipeline in [
            &message_r0,
            &message,
            &ro_message_r0,
            &ro_message,
            &finalize,
            &handoff,
            &ro_handoff,
            &split_seg,
            &split_reduce,
        ] {
            let limits = SolinasMetal::limits(pipeline);
            if limits.thread_execution_width != TILE_LANES
                || limits.max_total_threads_per_threadgroup < SECOND_TILE_THREADS_PER_TG as usize
            {
                return Err(MetalError::EmptyInput);
            }
        }
        if SolinasMetal::limits(&finalize).max_total_threads_per_threadgroup
            < FINALIZE_THREADS as usize
            || SolinasMetal::limits(&check_handoff).max_total_threads_per_threadgroup
                < FINALIZE_THREADS as usize
            || SolinasMetal::limits(&split_handoff_reduce).max_total_threads_per_threadgroup
                < THREADS as usize
        {
            return Err(MetalError::EmptyInput);
        }

        let rw_s = stream_buf_sizes(&rw_plan, true, rw_plan.tiles)?;
        let ro_s = stream_buf_sizes(&ro_plan, false, ro_plan.tiles)?;
        let sp_s = stream_buf_sizes(&split_plan, true, split_partial_tiles)?;
        let split_seg_infos_bytes = alloc_bytes(split_seg_count, size_of::<SplitSegInfo>())?;
        let split_cell_metas_bytes = alloc_bytes(split_cell_count, size_of::<SplitCellMeta>())?;
        let split_seg_out_bytes = field_bytes(2 * split_seg_count)?;
        let tables_bytes = field_bytes(
            2usize
                .checked_shl(bits as u32)
                .ok_or(MetalError::InputTooLong(bits))?,
        )?;
        let weight_bytes = field_bytes(weight_capacity)?;
        let sums_bytes = alloc_bytes(1, size_of::<SecondSums>())?;
        let cell_values_bytes = field_bytes(2 * cells.len())?;
        let invalid_bytes = alloc_bytes(1, size_of::<u32>())?;

        let mut all_sizes = Vec::with_capacity(38);
        for s in [rw_s, ro_s, sp_s] {
            all_sizes.extend(s.into_iter().filter(|&b| b > 0));
        }
        all_sizes.extend_from_slice(&[
            split_seg_infos_bytes,
            split_cell_metas_bytes,
            split_seg_out_bytes,
            tables_bytes,
            weight_bytes,
            weight_bytes,
            sums_bytes,
            cell_values_bytes,
            invalid_bytes,
        ]);
        validate_buffer_sizes(&context, &all_sizes)?;

        let alloc = |bytes| {
            allocate_buffer(
                &context.device,
                bytes,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let mut level = RamCycleSecondLevel {
            load,
            ro_load,
            message_r0,
            message,
            ro_message_r0,
            ro_message,
            finalize,
            handoff,
            ro_handoff,
            split_seg,
            split_reduce,
            split_handoff_reduce,
            check_handoff,
            outputs_fill: PendingFill::none(),
            rw: alloc_second_stream(&alloc, rw_s, &rw_plan)?,
            ro: alloc_second_stream(&alloc, ro_s, &ro_plan)?,
            split: alloc_second_stream(&alloc, sp_s, &split_plan)?,
            split_seg_infos: alloc(split_seg_infos_bytes)?,
            split_cell_metas: alloc(split_cell_metas_bytes)?,
            split_seg_out: alloc(split_seg_out_bytes)?,
            tables: alloc(tables_bytes)?,
            e_in: alloc(weight_bytes)?,
            e_out: alloc(weight_bytes)?,
            sums: alloc(sums_bytes)?,
            cell_values: alloc(cell_values_bytes)?,
            invalid_handoff: alloc(invalid_bytes)?,
            groups,
            split_cell_count,
            split_seg_bits: seg_bits,
            bits,
            weight_capacity,
            cells,
            row_cell_splits,
            context,
        };

        let mut fill_bufs: Vec<&Buffer> = Vec::with_capacity(10);
        if let Some(vd) = &level.rw.val_diffs {
            if rw_plan.tiles > 0 {
                fill_bufs.extend([vd, &level.rw.ras]);
            }
        }
        if ro_plan.tiles > 0 {
            fill_bufs.extend([&level.ro.ras, &level.ro.partials]);
        }
        if let Some(vd) = &level.split.val_diffs {
            if split_plan.tiles > 0 {
                fill_bufs.extend([
                    vd,
                    &level.split.ras,
                    &level.split_seg_out,
                    &level.split.partials,
                ]);
            }
        }
        fill_bufs.extend([&level.rw.partials, &level.cell_values]);
        level.outputs_fill = match level
            .context
            .fill_and_touch_private_async(&fill_bufs, &[])?
        {
            Some(command) => PendingFill::new(command),
            None => PendingFill::none(),
        };

        // SAFETY: input buffers are disjoint from `outputs_fill` and sized for their plans above.
        unsafe {
            if rw_plan.tiles > 0 {
                host_slice::<TileMeta>(&level.rw.tiles, rw_plan.tiles)
                    .copy_from_slice(&rw_plan.meta);
                scatter_second_stream::<true, true>(
                    &rows,
                    |r| &r.rw_groups,
                    &chunk_refs,
                    &rw_plan,
                    &level.rw,
                );
            }
            if ro_plan.tiles > 0 {
                host_slice::<TileMeta>(&level.ro.tiles, ro_plan.tiles)
                    .copy_from_slice(&ro_plan.meta);
                scatter_second_stream::<false, true>(
                    &rows,
                    |r| &r.ro_groups,
                    &ro_chunk_refs,
                    &ro_plan,
                    &level.ro,
                );
            }
            if split_plan.tiles > 0 {
                host_slice::<TileMeta>(&level.split.tiles, split_plan.tiles)
                    .copy_from_slice(&split_plan.meta);
                host_slice::<SplitSegInfo>(&level.split_seg_infos, split_seg_count)
                    .copy_from_slice(&split_seg_infos);
                host_slice::<SplitCellMeta>(&level.split_cell_metas, split_cell_count)
                    .copy_from_slice(&split_cell_metas);
                scatter_second_stream::<true, false>(
                    &rows,
                    |r| &r.split_groups,
                    &split_chunk_refs,
                    &split_plan,
                    &level.split,
                );
            }
        }
        crate::mem::drop_in_background_thread((rows, chunk_refs, ro_chunk_refs, split_chunk_refs));
        Ok(level)
    }
}

/// # Safety
/// Stream input buffers are shared storage sized for `plan` and unused by any command.
unsafe fn scatter_second_stream<const HAS_POST: bool, const TRACK_COLS: bool>(
    rows: &[Row],
    row_groups: impl Fn(&Row) -> &[Group] + Sync,
    chunk_refs: &[ChunkRef],
    plan: &TilePlan,
    stream: &SecondStreamBufs,
) {
    // SAFETY: caller's contract.
    let (mut keys, mut pre, mut post, mut source, mut lens, mut lane_ids) = unsafe {
        (
            SliceCursor::new(host_slice::<u32>(&stream.keys, plan.slots)),
            SliceCursor::new(host_slice::<u64>(&stream.pre, plan.slots)),
            stream
                .post
                .as_ref()
                .map(|b| SliceCursor::new(host_slice::<u64>(b, plan.slots))),
            SliceCursor::new(host_slice::<u32>(&stream.source, plan.slots)),
            SliceCursor::new(host_slice::<u32>(&stream.lane_lens, plan.padded_lanes)),
            SliceCursor::new(host_slice::<u32>(&stream.lane_ids, plan.padded_lanes)),
        )
    };
    let jobs: Vec<_> = plan
        .meta
        .iter()
        .enumerate()
        .map(|(tile_idx, tm)| {
            let slot_len = tm.max_len as usize * TILE_LANES;
            let ref_start = tile_idx * TILE_LANES;
            let ref_end = (ref_start + TILE_LANES).min(chunk_refs.len());
            (
                tm.max_len as usize,
                &chunk_refs[ref_start..ref_end],
                keys.take(slot_len),
                pre.take(slot_len),
                post.as_mut().map(|p| p.take(slot_len)),
                source.take(slot_len),
                lens.take(TILE_LANES),
                lane_ids.take(TILE_LANES),
            )
        })
        .collect();
    type SecondTileJob<'a> = (
        usize,
        &'a [ChunkRef],
        &'a mut [u32],
        &'a mut [u64],
        Option<&'a mut [u64]>,
        &'a mut [u32],
        &'a mut [u32],
        &'a mut [u32],
    );
    let run =
        |(max_len, refs, dst_k, dst_pr, dst_po, dst_sr, dst_ln, dst_id): SecondTileJob<'_>| {
            let mut src_groups: [&[Group]; TILE_LANES] = [&[]; TILE_LANES];
            let mut prev_cols = [u32::MAX; TILE_LANES];
            for (lane, src_group) in src_groups.iter_mut().enumerate() {
                if let Some(chunk) = refs.get(lane) {
                    dst_ln[lane] = chunk.len;
                    dst_id[lane] = chunk.lane_id;
                    let row = &rows[chunk.row_idx as usize];
                    let start = chunk.group_start as usize;
                    *src_group = &row_groups(row)[start..start + chunk.len as usize];
                } else {
                    (dst_ln[lane], dst_id[lane]) = (0, 0);
                }
            }
            let post_buf = dst_po.unwrap_or(&mut []);
            let mut active = refs.len();
            for s in 0..max_len {
                while active > 0 && s >= src_groups[active - 1].len() {
                    active -= 1;
                }
                let base = s * TILE_LANES;
                for lane in 0..active {
                    let g = src_groups[lane][s];
                    let block = (g.key as u32) & 0x3fff_ffff;
                    let is_new_col = if TRACK_COLS {
                        let col = (g.key >> 32) as u32;
                        let changed = s == 0 || col != prev_cols[lane];
                        prev_cols[lane] = col;
                        changed
                    } else {
                        s == 0
                    };
                    let write_bit = if HAS_POST {
                        u32::from(g.pre != g.post) << 31
                    } else {
                        0
                    };
                    dst_k[base + lane] = block | (u32::from(is_new_col) << 30) | write_bit;
                    dst_pr[base + lane] = g.pre;
                    if HAS_POST {
                        post_buf[base + lane] = g.post;
                    }
                    dst_sr[base + lane] = g.source;
                }
                dst_sr[base + active..base + TILE_LANES].fill(u32::MAX);
            }
        };
    #[cfg(feature = "parallel")]
    jobs.into_par_iter().for_each(run);
    #[cfg(not(feature = "parallel"))]
    jobs.into_iter().for_each(run);
}

impl RamCycleSecondLevel {
    fn params(&self, round: usize, in_bits: u32, tiles: usize) -> Params {
        Params {
            round: round as u32,
            in_bits,
            tiles: tiles as u32,
            stride_bits: self.bits as u32,
        }
    }

    fn write_tables(&mut self, tables: [&[AkitaField]; 2]) -> Result<(), MetalError> {
        let stride = 1usize << self.bits;
        // SAFETY: the buffer holds two `stride`-long tables; `&mut self` excludes
        // every other host view, and each command is waited on before its
        // method returns.
        let fields = unsafe { host_slice::<Fp128>(&self.tables, 2 * stride) };
        for (slots, table) in fields.chunks_mut(stride).zip(tables) {
            if table.len() > stride {
                return Err(MetalError::InputTooLong(table.len()));
            }
            for (slot, value) in slots.iter_mut().zip(table) {
                *slot = Fp128::from_jolt_field(value);
            }
        }
        Ok(())
    }

    pub(crate) fn bits(&self) -> usize {
        self.bits
    }

    pub(crate) fn load(&mut self, handoff: &RamCycleHandoff) -> Result<(), MetalError> {
        if handoff.groups != self.groups {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle second level disagrees with the prefix's handoff",
            ));
        }
        self.outputs_fill.wait_and_validate()?;
        let rw_count = checked_u32(self.rw.total_slots)?;
        let ro_count = checked_u32(self.ro.total_slots)?;
        let split_count = checked_u32(self.split.total_slots)?;
        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder_with_dispatch_type(
                &command_buffer,
                MTLDispatchType::Concurrent,
            )?;
            for (stream, count) in [(&self.rw, rw_count), (&self.split, split_count)] {
                if let (true, Some(vd)) = (stream.total_slots > 0, &stream.val_diffs) {
                    encode_dispatch_1d(
                        encoder,
                        &self.load,
                        &[
                            &handoff.group_values,
                            &stream.source,
                            &stream.pre,
                            vd,
                            &stream.ras,
                        ],
                        &count,
                        (stream.total_slots as u64).div_ceil(THREADS),
                        THREADS,
                    );
                }
            }
            if self.ro.total_slots > 0 {
                encode_dispatch_1d(
                    encoder,
                    &self.ro_load,
                    &[&handoff.group_values, &self.ro.source, &self.ro.ras],
                    &ro_count,
                    (self.ro.total_slots as u64).div_ceil(THREADS),
                    THREADS,
                );
            }
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<_, MetalError>(())
        })?;
        validate_completed_command(&command_buffer)
    }

    pub(crate) fn message(
        &mut self,
        round: usize,
        tables: [&[AkitaField]; 2],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; 3], MetalError> {
        if round >= self.bits
            || !e_in.len().is_power_of_two()
            || e_in.len().max(e_out.len()) > self.weight_capacity
            || tables.iter().any(|table| table.len() != 1 << round)
        {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle second-level round has the wrong table or weight shape",
            ));
        }
        self.write_tables(tables)?;
        // SAFETY: weight buffers hold `weight_capacity` fields; `&mut self`
        // excludes every other host view, and each command is waited on before
        // its method returns.
        unsafe {
            for (buffer, weights) in [(&self.e_in, e_in), (&self.e_out, e_out)] {
                for (slot, value) in host_slice::<Fp128>(buffer, self.weight_capacity)
                    .iter_mut()
                    .zip(weights)
                {
                    *slot = Fp128::from_jolt_field(value);
                }
            }
        }
        let in_bits = e_in.len().trailing_zeros();
        let pipeline = if round == 0 {
            &self.message_r0
        } else {
            &self.message
        };
        let ro_pipeline = if round == 0 {
            &self.ro_message_r0
        } else {
            &self.ro_message
        };
        let split_local = round < self.split_seg_bits;
        let split_reduce_warps = self.split_cell_count.div_ceil(TILE_LANES);
        let split_partials_count = if self.split.tile_count == 0 {
            0
        } else if split_local {
            self.split.tile_count
        } else {
            split_reduce_warps
        };
        let finalize_counts = SecondFinalizeCounts {
            rw_count: self.rw.tile_count as u32,
            ro_count: self.ro.tile_count as u32,
            split_count: split_partials_count as u32,
            _pad: 0,
        };
        let tile_groups = |tiles: usize| tiles.div_ceil(SECOND_TILE_WARPS_PER_TG) as u64;
        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder_with_dispatch_type(
                &command_buffer,
                MTLDispatchType::Concurrent,
            )?;
            let rw_streams: Vec<&SecondStreamBufs> = if split_local {
                vec![&self.rw, &self.split]
            } else {
                vec![&self.rw]
            };
            for stream in rw_streams {
                if let (true, Some(post), Some(vd)) =
                    (stream.tile_count > 0, &stream.post, &stream.val_diffs)
                {
                    encode_dispatch_1d(
                        encoder,
                        pipeline,
                        &[
                            &stream.keys,
                            &stream.pre,
                            post,
                            vd,
                            &stream.ras,
                            &stream.tiles,
                            &stream.lane_lens,
                            &self.tables,
                            &self.e_in,
                            &self.e_out,
                            &stream.partials,
                        ],
                        &self.params(round, in_bits, stream.tile_count),
                        tile_groups(stream.tile_count),
                        SECOND_TILE_THREADS_PER_TG,
                    );
                }
            }
            if self.ro.tile_count > 0 {
                encode_dispatch_1d(
                    encoder,
                    ro_pipeline,
                    &[
                        &self.ro.keys,
                        &self.ro.pre,
                        &self.ro.ras,
                        &self.ro.tiles,
                        &self.ro.lane_lens,
                        &self.tables,
                        &self.e_in,
                        &self.e_out,
                        &self.ro.partials,
                    ],
                    &self.params(round, in_bits, self.ro.tile_count),
                    tile_groups(self.ro.tile_count),
                    SECOND_TILE_THREADS_PER_TG,
                );
            }
            if !split_local {
                if let (true, Some(post), Some(vd)) = (
                    self.split.tile_count > 0,
                    &self.split.post,
                    &self.split.val_diffs,
                ) {
                    encode_dispatch_1d(
                        encoder,
                        &self.split_seg,
                        &[
                            &self.split.keys,
                            &self.split.pre,
                            post,
                            vd,
                            &self.split.ras,
                            &self.split.tiles,
                            &self.split.lane_lens,
                            &self.split.lane_ids,
                            &self.tables,
                            &self.split_seg_out,
                        ],
                        &self.params(round, in_bits, self.split.tile_count),
                        tile_groups(self.split.tile_count),
                        SECOND_TILE_THREADS_PER_TG,
                    );
                }
            }
            encoder.end_encoding();

            if self.split.tile_count > 0 && !split_local {
                let red = &create_compute_encoder(&command_buffer)?;
                encode_dispatch_1d(
                    red,
                    &self.split_reduce,
                    &[
                        &self.split_cell_metas,
                        &self.split_seg_infos,
                        &self.split_seg_out,
                        &self.e_in,
                        &self.e_out,
                        &self.split.partials,
                    ],
                    &self.params(round, in_bits, self.split_cell_count),
                    tile_groups(split_reduce_warps),
                    SECOND_TILE_THREADS_PER_TG,
                );
                red.end_encoding();
            }

            let fin = &create_compute_encoder(&command_buffer)?;
            encode_dispatch_1d(
                fin,
                &self.finalize,
                &[
                    &self.rw.partials,
                    &self.ro.partials,
                    &self.split.partials,
                    &self.sums,
                ],
                &finalize_counts,
                1,
                FINALIZE_THREADS,
            );
            fin.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<_, MetalError>(())
        })?;
        validate_completed_command(&command_buffer)?;

        // SAFETY: the completed finalizer wrote the shared result.
        let sums = unsafe { self.sums.contents().cast::<SecondSums>().read() };
        validate_finalized_sums(
            sums.fields,
            sums.invalid,
            self.context.offset,
            "RAM cycle second-level partials",
            "RAM cycle second-level sums",
        )
    }

    pub(crate) fn handoff(&mut self, tables: [&[AkitaField]; 2]) -> Result<(), MetalError> {
        if tables.iter().any(|table| table.len() != 1 << self.bits) {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle second-level handoff has the wrong table shape",
            ));
        }
        self.write_tables(tables)?;
        let checks = HandoffCheckBuffers::prepare(
            &self.context,
            &self.invalid_handoff,
            2 * self.cells.len(),
            0,
        )?;
        let tile_groups = |tiles: usize| tiles.div_ceil(SECOND_TILE_WARPS_PER_TG) as u64;
        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder_with_dispatch_type(
                &command_buffer,
                MTLDispatchType::Concurrent,
            )?;
            if let (true, Some(post), Some(vd)) =
                (self.rw.tile_count > 0, &self.rw.post, &self.rw.val_diffs)
            {
                encode_dispatch_1d(
                    encoder,
                    &self.handoff,
                    &[
                        &self.rw.keys,
                        &self.rw.pre,
                        post,
                        vd,
                        &self.rw.ras,
                        &self.rw.tiles,
                        &self.rw.lane_lens,
                        &self.rw.lane_ids,
                        &self.tables,
                        &self.cell_values,
                    ],
                    &self.params(self.bits, 0, self.rw.tile_count),
                    tile_groups(self.rw.tile_count),
                    SECOND_TILE_THREADS_PER_TG,
                );
            }
            if self.ro.tile_count > 0 {
                encode_dispatch_1d(
                    encoder,
                    &self.ro_handoff,
                    &[
                        &self.ro.keys,
                        &self.ro.pre,
                        &self.ro.ras,
                        &self.ro.tiles,
                        &self.ro.lane_lens,
                        &self.ro.lane_ids,
                        &self.tables,
                        &self.cell_values,
                    ],
                    &self.params(self.bits, 0, self.ro.tile_count),
                    tile_groups(self.ro.tile_count),
                    SECOND_TILE_THREADS_PER_TG,
                );
            }
            if let (true, Some(post), Some(vd)) = (
                self.split.tile_count > 0,
                &self.split.post,
                &self.split.val_diffs,
            ) {
                encode_dispatch_1d(
                    encoder,
                    &self.split_seg,
                    &[
                        &self.split.keys,
                        &self.split.pre,
                        post,
                        vd,
                        &self.split.ras,
                        &self.split.tiles,
                        &self.split.lane_lens,
                        &self.split.lane_ids,
                        &self.tables,
                        &self.split_seg_out,
                    ],
                    &self.params(self.bits, 0, self.split.tile_count),
                    tile_groups(self.split.tile_count),
                    SECOND_TILE_THREADS_PER_TG,
                );
            }
            encoder.end_encoding();

            if self.split_cell_count > 0 {
                let red = &create_compute_encoder(&command_buffer)?;
                encode_dispatch_1d(
                    red,
                    &self.split_handoff_reduce,
                    &[
                        &self.split_cell_metas,
                        &self.split_seg_out,
                        &self.cell_values,
                    ],
                    &(self.split_cell_count as u32),
                    (self.split_cell_count as u64).div_ceil(THREADS),
                    THREADS,
                );
                red.end_encoding();
            }

            checks.encode(
                &command_buffer,
                &self.check_handoff,
                &self.invalid_handoff,
                &self.cell_values,
                &self.cell_values,
            )?;
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<_, MetalError>(())
        })?;
        validate_completed_command(&command_buffer)?;
        checks.validate(
            &self.invalid_handoff,
            self.context.offset,
            "RAM cycle second-level cells",
            "RAM cycle second-level cells",
        )
    }

    pub(crate) fn cells(&self) -> &[RamCycleCell] {
        &self.cells
    }

    pub(crate) fn row_cell_splits(&self) -> &[(Range<usize>, Range<usize>)] {
        &self.row_cell_splits
    }

    pub(crate) fn cell_value(&self, index: usize) -> [AkitaField; 2] {
        // SAFETY: the buffer holds two fields per cell. Its writers are the
        // build's zero fill, which `load` waits for, and `handoff`'s commands,
        // which complete before that `&mut self` method returns; callers
        // (`MetalRamReadWriteKernel::leave_second`) read after both.
        let values = unsafe {
            slice::from_raw_parts(
                self.cell_values.contents().cast::<Fp128>(),
                2 * self.cells.len(),
            )
        };
        [
            values[2 * index].into_jolt_field(),
            values[2 * index + 1].into_jolt_field(),
        ]
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::collections::BTreeMap;

    use jolt_field::{One as _, Ring as _, Zero as _};

    use super::*;

    fn make_handoff(context: &SolinasMetal, vals: &[Fp128], groups: usize) -> RamCycleHandoff {
        let buf = allocate_buffer(
            &context.device,
            std::mem::size_of_val(vals) as u64,
            MTLResourceOptions::StorageModeShared,
        )
        .unwrap();
        // SAFETY: `buf` is freshly allocated for `vals.len()` elements.
        unsafe { host_slice::<Fp128>(&buf, vals.len()).copy_from_slice(vals) };
        RamCycleHandoff {
            group_values: buf,
            groups,
            increments: Vec::new(),
            scales: Vec::new(),
        }
    }

    #[test]
    fn second_finalize_matches_cpu_and_detects_non_canonical_partials() {
        let context = SolinasMetal::for_akita().unwrap();
        let pm1 = AkitaField::zero() - AkitaField::from_u64(1);
        let mut partials = Vec::with_capacity(3 * 300);
        let mut cpu = [AkitaField::zero(); 3];
        for t in 0..300u64 {
            let vals = match t % 3 {
                0 => [pm1, pm1, pm1],
                1 => [AkitaField::zero(), AkitaField::one(), pm1],
                _ => [
                    AkitaField::from_u64(u64::MAX),
                    pm1 - AkitaField::from_u64(t * 13),
                    AkitaField::from_u64(t * 29 + 3),
                ],
            };
            for (s, v) in cpu.iter_mut().zip(vals) {
                *s += v;
                partials.push(Fp128::from_jolt_field(&v));
            }
        }
        let run = |p: &[Fp128]| {
            let pipe = context.compile_named_pipeline(FINALIZE_PIPELINE).unwrap();
            let mk = |s: &[Fp128]| {
                let b = allocate_buffer(
                    &context.device,
                    size_of_val(s) as u64,
                    MTLResourceOptions::StorageModeShared,
                )
                .unwrap();
                // SAFETY: `b` is freshly allocated for `s.len()` elements.
                unsafe { host_slice::<Fp128>(&b, s.len()).copy_from_slice(s) };
                b
            };
            let (rw, ro, sp) = (mk(&p[..450]), mk(&p[450..720]), mk(&p[720..]));
            let out = allocate_buffer(
                &context.device,
                size_of::<SecondSums>() as u64,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
            let counts = SecondFinalizeCounts {
                rw_count: 150,
                ro_count: 90,
                split_count: 60,
                _pad: 0,
            };
            let cb = create_command_buffer(&context.queue).unwrap();
            autoreleasepool(|| {
                let enc = &create_compute_encoder(&cb).unwrap();
                encode_dispatch_1d(
                    enc,
                    &pipe,
                    &[&rw, &ro, &sp, &out],
                    &counts,
                    1,
                    FINALIZE_THREADS,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
            });
            validate_completed_command(&cb).unwrap();
            // SAFETY: completed GPU command wrote `SecondSums`.
            unsafe { out.contents().cast::<SecondSums>().read() }
        };
        let sums = run(&partials);
        assert_eq!(sums.invalid, u32::MAX);
        for (got, exp) in sums.fields.iter().zip(cpu) {
            assert!(got.is_canonical(context.offset));
            assert_eq!(got.into_jolt_field::<AkitaField>(), exp);
        }
        partials[277 * 3 + 1] = Fp128::from_u128(u128::MAX - u128::from(context.offset) + 1);
        partials[190 * 3 + 2] = Fp128::from_u128(u128::MAX);
        assert_eq!(run(&partials).invalid, (190 * 3 + 2) as u32);
    }

    #[test]
    fn second_message_unit_in_fast_path_matches_non_unit_and_scaled_in() {
        let context = SolinasMetal::for_akita().unwrap();
        let blocks = 16usize;
        let bits = 2usize;
        let mut group_offsets = Vec::with_capacity(blocks + 1);
        let mut groups = Vec::new();
        let mut group_values = Vec::new();
        group_offsets.push(0u32);
        for block in 0..blocks {
            for col in 0..4u32 {
                if (block + col as usize).is_multiple_of(2) {
                    let is_ro_col = col == 3;
                    let pre = if is_ro_col {
                        777
                    } else {
                        100 + (block as u64) * 7 + u64::from(col)
                    };
                    let post = if !is_ro_col && (block + col as usize).is_multiple_of(4) {
                        pre + 19
                    } else {
                        pre
                    };
                    groups.push(PrefixGroup {
                        column: col,
                        pre,
                        post,
                        has_write: !is_ro_col,
                    });
                    let val = if is_ro_col {
                        AkitaField::from_u64(pre)
                    } else {
                        AkitaField::from_u64(pre + 500 + (block as u64) * 11)
                    };
                    let ra = AkitaField::from_u64(3 + (block as u64) * 5 + u64::from(col));
                    group_values.push(Fp128::from_jolt_field(&val));
                    group_values.push(Fp128::from_jolt_field(&ra));
                }
            }
            group_offsets.push(groups.len() as u32);
        }
        let handoff = make_handoff(&context, &group_values, groups.len());
        let mut level = RamCycleSecondSource {
            context,
            groups: Arc::new(groups),
        }
        .build(&group_offsets, bits, blocks)
        .unwrap();
        level.load(&handoff).unwrap();

        let a = [AkitaField::from_u64(13), AkitaField::from_u64(29)];
        let b = [
            AkitaField::from_u64(7),
            AkitaField::from_u64(11),
            AkitaField::from_u64(17),
            AkitaField::from_u64(23),
        ];
        let mut flat_ab = Vec::with_capacity(8);
        for &bv in &b {
            for &av in &a {
                flat_ab.push(bv * av);
            }
        }
        let alpha = AkitaField::from_u64(0xDEAD_BEEF_1234_5679);

        for (round, eq_t, suf_t) in [
            (0usize, vec![AkitaField::one()], vec![AkitaField::zero()]),
            (
                1usize,
                vec![AkitaField::from_u64(41), AkitaField::from_u64(43)],
                vec![AkitaField::from_u64(47), AkitaField::from_u64(53)],
            ),
        ] {
            let pairs = blocks >> (round + 1);
            let e_out_split = &b[..pairs / 2];
            let e_out_flat = &flat_ab[..pairs];
            let general = level
                .message(round, [&eq_t, &suf_t], &a, e_out_split)
                .unwrap();
            let unit_in = level
                .message(round, [&eq_t, &suf_t], &[AkitaField::one()], e_out_flat)
                .unwrap();
            assert_eq!(unit_in, general, "round {round} unit in_bits==0");

            let scaled_in = level
                .message(round, [&eq_t, &suf_t], &[alpha], e_out_flat)
                .unwrap();
            for (got, base) in scaled_in.into_iter().zip(general) {
                assert_eq!(got, alpha * base, "round {round} scaled in_bits==0");
            }

            let zero_in = level
                .message(round, [&eq_t, &suf_t], &[AkitaField::zero()], e_out_flat)
                .unwrap();
            assert_eq!(
                zero_in,
                [AkitaField::zero(); 3],
                "round {round} zero in_bits==0"
            );
        }
    }

    #[test]
    fn second_split_hot_cells_and_unit_in_fast_path_match_unsplit() {
        let context = SolinasMetal::for_akita().unwrap();
        let (bits, blocks) = (4usize, 32usize);
        let (mut offsets, mut groups, mut vals) = (vec![0u32], Vec::new(), Vec::new());
        for block in 0..blocks {
            for col in 0..6u32 {
                let present = match col {
                    0 => block % 5 == 0,
                    1 => block % 7 != 3,
                    2 => block % 6 == 1,
                    3 => block % 3 != 1,
                    4 => block % 5 == 2,
                    _ => block % 4 != 2,
                };
                if !present {
                    continue;
                }
                let is_ro = col == 2 || col == 3;
                let pre = if is_ro {
                    900 + u64::from(col)
                } else {
                    200 + block as u64 * 13 + u64::from(col) * 3
                };
                let post = if is_ro || (col == 5 && block.is_multiple_of(2)) {
                    pre
                } else {
                    pre + 17 + (block as u64 % 5)
                };
                groups.push(PrefixGroup {
                    column: col,
                    pre,
                    post,
                    has_write: !is_ro,
                });
                let val = if is_ro {
                    AkitaField::from_u64(pre)
                } else {
                    AkitaField::from_u64(pre + 311 + block as u64 * 9)
                };
                let ra = AkitaField::from_u64(5 + block as u64 * 7 + u64::from(col) * 11);
                vals.extend([Fp128::from_jolt_field(&val), Fp128::from_jolt_field(&ra)]);
            }
            offsets.push(groups.len() as u32);
        }
        let handoff = make_handoff(&context, &vals, groups.len());
        let g_arc = Arc::new(groups);
        let mut unsplit = RamCycleSecondSource {
            context: context.clone(),
            groups: Arc::clone(&g_arc),
        }
        .build_with_split_seg_bits(&offsets, bits, blocks, bits)
        .unwrap();
        let mut split = RamCycleSecondSource {
            context,
            groups: g_arc,
        }
        .build_with_split_seg_bits(&offsets, bits, blocks, 2)
        .unwrap();
        assert_eq!(unsplit.split_cell_count, 0);
        assert!(split.split_cell_count > 0);
        unsplit.load(&handoff).unwrap();
        split.load(&handoff).unwrap();

        let alpha = AkitaField::from_u64(0xCAFE_BABE_1337_0001);
        for round in 0..bits {
            let eq_t: Vec<_> = (0..(1 << round))
                .map(|i| AkitaField::from_u64(3 + i as u64 * 17))
                .collect();
            let suf_t: Vec<_> = (0..(1 << round))
                .map(|i| AkitaField::from_u64(11 + i as u64 * 23))
                .collect();
            let pairs = blocks >> (round + 1);
            let e_out: Vec<_> = (0..pairs)
                .map(|i| AkitaField::from_u64(7 + i as u64 * 19))
                .collect();
            let unit = split
                .message(round, [&eq_t, &suf_t], &[AkitaField::one()], &e_out)
                .unwrap();
            assert_eq!(
                unit,
                unsplit
                    .message(round, [&eq_t, &suf_t], &[AkitaField::one()], &e_out)
                    .unwrap()
            );
            let scaled = split
                .message(round, [&eq_t, &suf_t], &[alpha], &e_out)
                .unwrap();
            for (g, b) in scaled.into_iter().zip(unit) {
                assert_eq!(g, alpha * b);
            }
            if pairs >= 2 {
                let e_in2 = [AkitaField::from_u64(13), AkitaField::from_u64(29)];
                assert_eq!(
                    split
                        .message(round, [&eq_t, &suf_t], &e_in2, &e_out[..pairs / 2])
                        .unwrap(),
                    unsplit
                        .message(round, [&eq_t, &suf_t], &e_in2, &e_out[..pairs / 2])
                        .unwrap(),
                );
            }
        }
        let h_eq: Vec<_> = (0..(1 << bits))
            .map(|i| AkitaField::from_u64(5 + i as u64 * 31))
            .collect();
        let h_suf: Vec<_> = (0..(1 << bits))
            .map(|i| AkitaField::from_u64(19 + i as u64 * 37))
            .collect();
        unsplit.handoff([&h_eq, &h_suf]).unwrap();
        split.handoff([&h_eq, &h_suf]).unwrap();
        let map_of = |lvl: &RamCycleSecondLevel| {
            let mut m = BTreeMap::new();
            for (idx, c) in lvl.cells().iter().enumerate() {
                assert!(m
                    .insert(
                        (c.row, c.column),
                        (c.prev_val, c.next_val, lvl.cell_value(idx))
                    )
                    .is_none());
            }
            m
        };
        assert_eq!(map_of(&split), map_of(&unsplit));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn quantile_column_partition_balances_skewed_addresses_and_preserves_order() {
        // High-bit buckets would put 95% of these groups in one bucket.
        let blocks = 256usize;
        let mut group_offsets = Vec::with_capacity(blocks + 1);
        let mut prefix_groups = Vec::new();
        group_offsets.push(0u32);
        for block in 0..blocks {
            for j in 0..40u32 {
                let col = if j < 38 {
                    4096 + ((block as u32 * 37 + j * 53) % 2048)
                } else {
                    (1u32 << 19) + j
                };
                prefix_groups.push(PrefixGroup {
                    column: col,
                    pre: u64::from(col) * 3 + block as u64,
                    post: u64::from(col) * 3 + block as u64 + 1,
                    has_write: (block + j as usize).is_multiple_of(3),
                });
            }
            let start = group_offsets[block] as usize;
            prefix_groups[start..].sort_by_key(|g| g.column);
            let unique_len = {
                let slice = &mut prefix_groups[start..];
                let mut write = 0usize;
                for read in 0..slice.len() {
                    if write == 0 || slice[read].column != slice[write - 1].column {
                        slice[write] = slice[read];
                        write += 1;
                    }
                }
                write
            };
            prefix_groups.truncate(start + unique_len);
            group_offsets.push(prefix_groups.len() as u32);
        }

        let total = prefix_groups.len();
        let num_buckets = 16usize;
        let buckets = partition_row_groups_by_column_quantiles(
            0,
            blocks,
            &group_offsets,
            &prefix_groups,
            num_buckets,
        );
        assert!(
            buckets.len() >= 8,
            "expected well-split buckets, got {}",
            buckets.len()
        );
        assert_eq!(buckets.iter().map(Vec::len).sum::<usize>(), total);

        let max_len = buckets.iter().map(Vec::len).max().unwrap();
        let avg = total / buckets.len();
        assert!(
            max_len <= 2 * avg,
            "skewed buckets unbalanced: max={max_len}, avg={avg}"
        );

        let mut prev_max_col: Option<u32> = None;
        for bucket in &buckets {
            assert!(!bucket.is_empty());
            let b_min = bucket.iter().map(|g| (g.key >> 32) as u32).min().unwrap();
            let b_max = bucket.iter().map(|g| (g.key >> 32) as u32).max().unwrap();
            if let Some(pm) = prev_max_col {
                assert!(pm < b_min, "overlapping bucket columns: {pm} >= {b_min}");
            }
            prev_max_col = Some(b_max);
            for w in bucket.windows(2) {
                let b0 = w[0].key as u32;
                let b1 = w[1].key as u32;
                assert!(b0 <= b1, "block order broken inside bucket: {b0} > {b1}");
            }
        }

        let single_groups: Vec<PrefixGroup> = (0..16)
            .map(|i| PrefixGroup {
                column: 42,
                pre: i,
                post: i + 1,
                has_write: true,
            })
            .collect();
        let single_offsets: Vec<u32> = (0..=16u32).collect();
        let single_buckets =
            partition_row_groups_by_column_quantiles(0, 16, &single_offsets, &single_groups, 16);
        assert_eq!(single_buckets.len(), 1);
        assert_eq!(single_buckets[0].len(), 16);

        let empty_buckets = partition_row_groups_by_column_quantiles(0, 0, &[0u32], &[], 16);
        assert_eq!(empty_buckets.len(), 1);
        assert!(empty_buckets[0].is_empty());
    }
}
