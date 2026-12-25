use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::thread::Builder;
use std::{
    iter::once,
    mem::{size_of, MaybeUninit},
    ops::Range,
    ptr, slice,
};

use jolt_field::{Prime128Offset6A23801F as AkitaField, Ring as _};
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBufferRef, ComputeCommandEncoderRef,
    ComputePipelineState, MTLDispatchType, MTLResourceOptions, MTLSize, NSRange,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::runtime::PipelineConstant;
use super::{
    allocate_buffer, commit_command_buffer, create_blit_encoder, create_command_buffer,
    create_command_queue, create_compute_encoder, create_compute_encoder_with_dispatch_type,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, PendingFill, SolinasMetal,
};

mod second;

pub(crate) use second::{RamCycleSecondLevel, RamCycleSecondSource};

pub(super) const SOURCE: &str = include_str!("shader.metal");

const ROUND_ZERO_CONSTANT: u64 = 50;
const INC_MESSAGE_PIPELINE: &str = "solinas_ram_cycle_prefix_inc_message";
const INC_SUBSUMS_PIPELINE: &str = "solinas_ram_cycle_prefix_inc_subsums";
const INC_COMBINE_PIPELINE: &str = "solinas_ram_cycle_prefix_inc_combine";
const INC_HANDOFF_COMBINE_PIPELINE: &str = "solinas_ram_cycle_prefix_inc_handoff_combine";
const VAL_MESSAGE_PIPELINE: &str = "solinas_ram_cycle_prefix_val_message";
const VAL_RO_MESSAGE_PIPELINE: &str = "solinas_ram_cycle_prefix_val_ro_message";
const VAL_HANDOFF_PIPELINE: &str = "solinas_ram_cycle_prefix_val_handoff";
const VAL_RO_HANDOFF_PIPELINE: &str = "solinas_ram_cycle_prefix_val_ro_handoff";
const FINALIZE_PIPELINE: &str = "solinas_ram_cycle_prefix_finalize";
const HANDOFF_CHECK_PIPELINE: &str = "solinas_ram_cycle_prefix_validate_handoff";
const FINALIZE_THREADS: u64 = 256;
// Validation shader reports a dispatch-local u32 index, reserving u32::MAX.
const HANDOFF_CHECK_FIELDS: usize = 1 << 30;
// Row indices occupy bits 0..15 of packed access words in `shader.metal`.
pub(crate) const RAM_CYCLE_PREFIX_MAX_BLOCK_BITS: usize = 15;
const THREADS: u64 = 64;
const TILE_LANES: usize = 32;
pub(super) const TILE_WARPS_PER_TG: usize = 2;
pub(super) const TILE_THREADS_PER_TG: u64 = (TILE_LANES * TILE_WARPS_PER_TG) as u64;
pub(crate) const VAL_CHUNK_TARGET: usize = 64;

/// Layout matches `RamCyclePrefixParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    one_plus_gamma: Fp128,
    gamma_cubed: Fp128,
    round: u32,
    block_bits: u32,
    in_bits: u32,
    blocks: u32,
    sub_bits: u32,
    tile_count: u32,
}

/// Layout matches `RamCycleTileMeta` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct TileMeta {
    pub(super) base: u32,
    pub(super) max_len: u32,
}

/// Layout matches `RamCyclePrefixSums` in `shader.metal`.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PrefixSums {
    fields: [Fp128; 2],
    invalid: u32,
}

/// Layout matches `RamCyclePrefixFinalizeCounts` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct FinalizeCounts {
    inc_count: u32,
    val_count: u32,
    ro_val_count: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<Params>() == 64);
const _: () = assert!(size_of::<TileMeta>() == 8);
const _: () = assert!(size_of::<PrefixSums>() == 48);
const _: () = assert!(size_of::<FinalizeCounts>() == 16);

pub(crate) struct BuiltRamCyclePrefix {
    pub(crate) prefix: RamCyclePrefix,
    pub(crate) group_offsets: Vec<u32>,
    pub(crate) groups: Arc<Vec<PrefixGroup>>,
}

#[derive(Clone, Copy)]
pub(crate) struct PrefixBuildConfig {
    pub(crate) blocks: usize,
    pub(crate) block_bits: usize,
    pub(crate) weight_capacity: usize,
    pub(crate) gamma: AkitaField,
}

#[derive(Clone, Copy)]
pub(crate) struct PrefixGroup {
    pub(crate) column: u32,
    pub(crate) pre: u64,
    pub(crate) post: u64,
    pub(crate) has_write: bool,
}

pub(crate) struct IncSubBlock {
    pub(crate) block: u32,
    pub(crate) sub: u32,
    pub(crate) start: u32,
    pub(crate) len: u32,
}

pub(crate) struct ValChunk {
    pub(crate) block: u32,
    pub(crate) group_offset_in_batch: u32,
    pub(crate) start: u32,
    pub(crate) len: u32,
}

pub(crate) struct PrefixFillBatch {
    pub(crate) inc_row_flags: Vec<u32>,
    pub(crate) inc_deltas: Vec<u64>,
    pub(crate) inc_subs: Vec<IncSubBlock>,
    pub(crate) val_keys: Vec<u32>,
    pub(crate) val_pre: Vec<u64>,
    pub(crate) val_post: Vec<u64>,
    pub(crate) val_chunks: Vec<ValChunk>,
    pub(crate) ro_val_keys: Vec<u32>,
    pub(crate) ro_val_pre: Vec<u64>,
    pub(crate) ro_val_chunks: Vec<ValChunk>,
    pub(crate) groups: Vec<PrefixGroup>,
    pub(crate) block_group_counts: Vec<u32>,
}

struct ValStreamBufs {
    keys: Buffer,
    pre: Buffer,
    post: Option<Buffer>,
    tiles: Buffer,
    lane_lens: Buffer,
    lane_blocks: Buffer,
    lane_group_bases: Buffer,
    partials: Buffer,
    tile_count: usize,
}

struct IncStreamBufs {
    row_flags: Buffer,
    deltas: Buffer,
    tiles: Buffer,
    lane_lens: Buffer,
    lane_blocks: Buffer,
    lane_sub_ids: Buffer,
    sub_sums: Buffer,
    partials: Buffer,
    tile_count: usize,
}

pub(crate) struct RamCyclePrefix {
    context: SolinasMetal,
    inc_message_r0: ComputePipelineState,
    inc_message: ComputePipelineState,
    inc_subsums: ComputePipelineState,
    inc_combine: ComputePipelineState,
    inc_handoff_combine: ComputePipelineState,
    val_message_r0: ComputePipelineState,
    val_message: ComputePipelineState,
    val_ro_message_r0: ComputePipelineState,
    val_ro_message: ComputePipelineState,
    val_handoff: ComputePipelineState,
    val_ro_handoff: ComputePipelineState,
    finalize: ComputePipelineState,
    check_handoff: ComputePipelineState,
    inc: IncStreamBufs,
    val: ValStreamBufs,
    ro_val: ValStreamBufs,
    tables: Buffer,
    e_in: Buffer,
    e_out: Buffer,
    sums: Buffer,
    invalid_handoff: Buffer,
    blocks: usize,
    block_bits: usize,
    sub_bits: usize,
    weight_capacity: usize,
    one_plus_gamma: Fp128,
    gamma_cubed: Fp128,
    handoff_outputs: Option<HandoffOutputs>,
    touch_in_flight: Arc<AtomicBool>,
}

pub(crate) struct RamCycleHandoff {
    group_values: Buffer,
    groups: usize,
    pub(crate) increments: Vec<AkitaField>,
    pub(crate) scales: Vec<AkitaField>,
}

impl RamCycleHandoff {
    pub(crate) fn groups(&self) -> usize {
        self.groups
    }

    pub(crate) fn group(&self, index: usize) -> [AkitaField; 2] {
        // SAFETY: completed handoff wrote `2 * groups` validated canonical fields.
        let values = unsafe {
            slice::from_raw_parts(
                self.group_values.contents().cast::<Fp128>(),
                2 * self.groups,
            )
        };
        [
            values[2 * index].into_jolt_field(),
            values[2 * index + 1].into_jolt_field(),
        ]
    }
}

struct HandoffOutputs {
    // Drop order: wait on the private-queue fill before releasing buffers.
    fill: PendingFill,
    groups: usize,
    group_values: Buffer,
    increments: Buffer,
}

pub(super) fn field_bytes(fields: usize) -> Result<u64, MetalError> {
    alloc_bytes(fields, size_of::<Fp128>())
}

pub(super) fn alloc_bytes(count: usize, elem_size: usize) -> Result<u64, MetalError> {
    let bytes = count
        .checked_mul(elem_size)
        .ok_or(MetalError::InputTooLong(count))?;
    Ok(bytes.max(16) as u64)
}

pub(super) fn checked_u32(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| MetalError::InputTooLong(value))
}

pub(super) fn checked_u32_mul(value: usize, factor: usize) -> Result<u32, MetalError> {
    checked_u32(
        value
            .checked_mul(factor)
            .ok_or(MetalError::InputTooLong(value))?,
    )
}

pub(super) fn compile_r0_pair(
    context: &SolinasMetal,
    name: &'static str,
) -> Result<(ComputePipelineState, ComputePipelineState), MetalError> {
    Ok((
        context.compile_specialized_pipeline(
            name,
            &[(ROUND_ZERO_CONSTANT, PipelineConstant::Bool(true))],
        )?,
        context.compile_specialized_pipeline(
            name,
            &[(ROUND_ZERO_CONSTANT, PipelineConstant::Bool(false))],
        )?,
    ))
}

pub(super) fn validate_buffer_sizes(
    context: &SolinasMetal,
    sizes: &[u64],
) -> Result<(), MetalError> {
    let mut total_bytes = 0u64;
    for &bytes in sizes {
        context.validate_buffer_length(bytes)?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or(MetalError::InputTooLong(usize::MAX))?;
    }
    context.validate_additional_working_set(total_bytes)
}

pub(super) fn encode_dispatch_1d<P>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
    params: &P,
    groups: u64,
    threads: u64,
) {
    encoder.set_compute_pipeline_state(pipeline);
    for (index, &buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    set_inline_bytes(encoder, buffers.len() as u64, params);
    encoder.dispatch_thread_groups(MTLSize::new(groups, 1, 1), MTLSize::new(threads, 1, 1));
}

pub(super) fn validate_finalized_sums<const N: usize>(
    fields: [Fp128; N],
    invalid: u32,
    offset: u32,
    partial_side: &'static str,
    sum_side: &'static str,
) -> Result<[AkitaField; N], MetalError> {
    if invalid != u32::MAX {
        return Err(MetalError::NonCanonicalInput {
            side: partial_side,
            index: invalid as usize,
            offset,
        });
    }
    for (index, value) in fields.iter().enumerate() {
        if !value.is_canonical(offset) {
            return Err(MetalError::NonCanonicalInput {
                side: sum_side,
                index,
                offset,
            });
        }
    }
    Ok(fields.map(|value| value.into_jolt_field()))
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct HandoffCheckExtent {
    groups: Range<usize>,
    increments: Range<usize>,
}

fn handoff_check_extents(groups: usize, increments: usize) -> Vec<HandoffCheckExtent> {
    if groups + increments <= HANDOFF_CHECK_FIELDS {
        return vec![HandoffCheckExtent {
            groups: 0..groups,
            increments: 0..increments,
        }];
    }
    let mut out = Vec::new();
    for base in (0..groups).step_by(HANDOFF_CHECK_FIELDS) {
        out.push(HandoffCheckExtent {
            groups: base..(base + HANDOFF_CHECK_FIELDS).min(groups),
            increments: 0..0,
        });
    }
    for base in (0..increments).step_by(HANDOFF_CHECK_FIELDS) {
        out.push(HandoffCheckExtent {
            groups: 0..0,
            increments: base..(base + HANDOFF_CHECK_FIELDS).min(increments),
        });
    }
    out
}

pub(super) struct HandoffCheckBuffers {
    extents: Vec<HandoffCheckExtent>,
    extra: Vec<Buffer>,
}

impl HandoffCheckBuffers {
    pub(super) fn prepare(
        context: &SolinasMetal,
        primary: &Buffer,
        groups: usize,
        increments: usize,
    ) -> Result<Self, MetalError> {
        let extents = handoff_check_extents(groups, increments);
        let extra = (1..extents.len())
            .map(|_| {
                allocate_buffer(
                    &context.device,
                    size_of::<u32>() as u64,
                    MTLResourceOptions::StorageModeShared,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        for result in once(primary).chain(&extra) {
            // SAFETY: each shared buffer holds one u32 and no command is writing it.
            unsafe { result.contents().cast::<u32>().write(u32::MAX) };
        }
        Ok(Self { extents, extra })
    }

    pub(super) fn encode(
        &self,
        command_buffer: &CommandBufferRef,
        pipeline: &ComputePipelineState,
        primary: &Buffer,
        groups_buf: &Buffer,
        increments_buf: &Buffer,
    ) -> Result<(), MetalError> {
        for (check, result) in self.extents.iter().zip(once(primary).chain(&self.extra)) {
            let width = check.groups.len() + check.increments.len();
            if width == 0 {
                continue;
            }
            let encoder = &create_compute_encoder(command_buffer)?;
            encoder.set_compute_pipeline_state(pipeline);
            encoder.set_buffer(
                0,
                Some(groups_buf),
                (check.groups.start * size_of::<Fp128>()) as u64,
            );
            encoder.set_buffer(
                1,
                Some(increments_buf),
                (check.increments.start * size_of::<Fp128>()) as u64,
            );
            encoder.set_buffer(2, Some(result), 0);
            set_inline_bytes(encoder, 3, &(check.groups.len() as u32));
            encoder.dispatch_threads(
                MTLSize::new(width as u64, 1, 1),
                MTLSize::new(FINALIZE_THREADS, 1, 1),
            );
            encoder.end_encoding();
        }
        Ok(())
    }

    pub(super) fn validate(
        &self,
        primary: &Buffer,
        offset: u32,
        group_side: &'static str,
        inc_side: &'static str,
    ) -> Result<(), MetalError> {
        for (check, result) in self.extents.iter().zip(once(primary).chain(&self.extra)) {
            if check.groups.is_empty() && check.increments.is_empty() {
                continue;
            }
            // SAFETY: the command updating every shared error index has completed.
            let pos = unsafe { result.contents().cast::<u32>().read() };
            if pos != u32::MAX {
                let pos = pos as usize;
                let (side, index) = if pos < check.groups.len() {
                    (group_side, check.groups.start + pos)
                } else {
                    (inc_side, check.increments.start + pos - check.groups.len())
                };
                return Err(MetalError::NonCanonicalInput {
                    side,
                    index,
                    offset,
                });
            }
        }
        Ok(())
    }
}

pub(super) struct TilePlan {
    pub(super) meta: Vec<TileMeta>,
    pub(super) slots: usize,
    pub(super) tiles: usize,
    pub(super) padded_lanes: usize,
}

pub(super) fn plan_tiles(lengths: &[u32]) -> Result<TilePlan, MetalError> {
    let (meta, slots) = build_tile_metas(lengths)?;
    let tiles = meta.len();
    let padded_lanes = tiles
        .checked_mul(TILE_LANES)
        .ok_or(MetalError::InputTooLong(tiles))?;
    let _ = checked_u32(padded_lanes)?;
    Ok(TilePlan {
        meta,
        slots,
        tiles,
        padded_lanes,
    })
}

pub(super) struct SliceCursor<'a, T>(&'a mut [T]);

impl<'a, T> SliceCursor<'a, T> {
    pub(super) fn new(slice: &'a mut [T]) -> Self {
        Self(slice)
    }

    pub(super) fn take(&mut self, len: usize) -> &'a mut [T] {
        let (head, tail) = std::mem::take(&mut self.0).split_at_mut(len);
        self.0 = tail;
        head
    }
}

pub(super) fn build_tile_metas(lengths: &[u32]) -> Result<(Vec<TileMeta>, usize), MetalError> {
    let mut tiles = Vec::with_capacity(lengths.len().div_ceil(TILE_LANES));
    let mut cursor = 0usize;
    for chunk in lengths.chunks(TILE_LANES) {
        let max_len = chunk[0];
        let base = checked_u32(cursor)?;
        let span = (max_len as usize)
            .checked_mul(TILE_LANES)
            .ok_or(MetalError::InputTooLong(max_len as usize))?;
        let next = cursor
            .checked_add(span)
            .ok_or(MetalError::InputTooLong(cursor))?;
        let _ = checked_u32(next)?;
        tiles.push(TileMeta { base, max_len });
        cursor = next;
    }
    Ok((tiles, cursor))
}

type TileRef = (u32, u32, u32);

fn collect_and_plan_refs<T>(
    batches: &[PrefixFillBatch],
    max_len: usize,
    items: impl Fn(&PrefixFillBatch) -> &[T],
    len_of: impl Fn(&T) -> u32,
) -> Result<(Vec<TileRef>, TilePlan), MetalError> {
    let refs: Vec<TileRef> = batches
        .iter()
        .enumerate()
        .flat_map(|(b_idx, batch)| {
            items(batch)
                .iter()
                .enumerate()
                .map(|(i_idx, item)| (len_of(item), b_idx as u32, i_idx as u32))
                .collect::<Vec<_>>()
        })
        .collect();
    let mut counts = vec![0usize; max_len + 1];
    for &(len, _, _) in &refs {
        counts[len as usize] += 1;
    }
    let mut offsets = vec![0usize; max_len + 1];
    let mut cursor = 0usize;
    for len in (0..=max_len).rev() {
        offsets[len] = cursor;
        cursor += counts[len];
    }
    let mut sorted = vec![(0u32, 0u32, 0u32); refs.len()];
    for item in refs {
        let slot = &mut offsets[item.0 as usize];
        sorted[*slot] = item;
        *slot += 1;
    }
    let lens: Vec<u32> = sorted.iter().map(|&(len, _, _)| len).collect();
    let plan = plan_tiles(&lens)?;
    Ok((sorted, plan))
}

fn val_stream_sizes(plan: &TilePlan, has_post: bool) -> Result<[u64; 8], MetalError> {
    let lane = alloc_bytes(plan.padded_lanes, size_of::<u32>())?;
    let vals = alloc_bytes(plan.slots, size_of::<u64>())?;
    Ok([
        alloc_bytes(plan.slots, size_of::<u32>())?,
        vals,
        if has_post { vals } else { 0 },
        alloc_bytes(plan.tiles, size_of::<TileMeta>())?,
        lane,
        lane,
        lane,
        field_bytes(2 * plan.tiles)?,
    ])
}

fn alloc_val_stream(
    alloc: &impl Fn(u64) -> Result<Buffer, MetalError>,
    s: [u64; 8],
    tile_count: usize,
) -> Result<ValStreamBufs, MetalError> {
    Ok(ValStreamBufs {
        keys: alloc(s[0])?,
        pre: alloc(s[1])?,
        post: (s[2] > 0).then(|| alloc(s[2])).transpose()?,
        tiles: alloc(s[3])?,
        lane_lens: alloc(s[4])?,
        lane_blocks: alloc(s[5])?,
        lane_group_bases: alloc(s[6])?,
        partials: alloc(s[7])?,
        tile_count,
    })
}

impl SolinasMetal {
    pub(crate) fn build_ram_cycle_prefix(
        &self,
        batches: &[PrefixFillBatch],
        config: PrefixBuildConfig,
    ) -> Result<BuiltRamCyclePrefix, MetalError> {
        let PrefixBuildConfig {
            blocks,
            block_bits,
            weight_capacity,
            gamma,
        } = config;
        if blocks == 0 {
            return Err(MetalError::EmptyInput);
        }
        if !(1..=RAM_CYCLE_PREFIX_MAX_BLOCK_BITS).contains(&block_bits) {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle-prefix block does not fit the packed row word",
            ));
        }
        let _ = checked_u32_mul(blocks, 2)?;
        let _ = checked_u32(
            blocks
                .checked_shl((block_bits - 1) as u32)
                .ok_or(MetalError::InputTooLong(blocks))?,
        )?;
        let sub_bits = block_bits.min(3);
        let subs_per_block = 1usize << sub_bits;
        let sub_sums_fields = blocks
            .checked_mul(subs_per_block)
            .and_then(|v| v.checked_mul(2))
            .ok_or(MetalError::InputTooLong(blocks))?;
        let _ = checked_u32(sub_sums_fields)?;

        let (inc_message_r0, inc_message) = compile_r0_pair(self, INC_MESSAGE_PIPELINE)?;
        let inc_subsums = self.compile_named_pipeline(INC_SUBSUMS_PIPELINE)?;
        let inc_combine = self.compile_named_pipeline(INC_COMBINE_PIPELINE)?;
        let inc_handoff_combine = self.compile_named_pipeline(INC_HANDOFF_COMBINE_PIPELINE)?;
        let (val_message_r0, val_message) = compile_r0_pair(self, VAL_MESSAGE_PIPELINE)?;
        let (val_ro_message_r0, val_ro_message) = compile_r0_pair(self, VAL_RO_MESSAGE_PIPELINE)?;
        let val_handoff = self.compile_named_pipeline(VAL_HANDOFF_PIPELINE)?;
        let val_ro_handoff = self.compile_named_pipeline(VAL_RO_HANDOFF_PIPELINE)?;
        let finalize = self.compile_named_pipeline(FINALIZE_PIPELINE)?;
        let check_handoff = self.compile_named_pipeline(HANDOFF_CHECK_PIPELINE)?;

        for pipeline in [
            &inc_message_r0,
            &inc_message,
            &inc_subsums,
            &inc_combine,
            &val_message_r0,
            &val_message,
            &val_ro_message_r0,
            &val_ro_message,
            &val_handoff,
            &val_ro_handoff,
            &finalize,
        ] {
            let limits = Self::limits(pipeline);
            if limits.thread_execution_width != TILE_LANES
                || limits.max_total_threads_per_threadgroup < TILE_THREADS_PER_TG as usize
            {
                return Err(MetalError::EmptyInput);
            }
        }
        if Self::limits(&finalize).max_total_threads_per_threadgroup < FINALIZE_THREADS as usize
            || Self::limits(&check_handoff).max_total_threads_per_threadgroup
                < FINALIZE_THREADS as usize
        {
            return Err(MetalError::EmptyInput);
        }

        let _ = checked_u32(batches.len())?;
        let mut group_offsets = Vec::with_capacity(blocks + 1);
        let mut total_groups = 0u32;
        group_offsets.push(0);
        let mut batch_group_bases = Vec::with_capacity(batches.len());
        for batch in batches {
            let _ = checked_u32(batch.inc_subs.len())?;
            let _ = checked_u32(batch.val_chunks.len())?;
            let _ = checked_u32(batch.ro_val_chunks.len())?;
            batch_group_bases.push(total_groups);
            for &count in &batch.block_group_counts {
                total_groups = total_groups
                    .checked_add(count)
                    .ok_or(MetalError::InputTooLong(total_groups as usize))?;
                group_offsets.push(total_groups);
            }
        }
        let _ = checked_u32_mul(total_groups as usize, 2)?;
        let total_batch_groups: usize = batches.iter().map(|b| b.groups.len()).sum();
        if total_batch_groups != total_groups as usize {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle prefix group count disagrees with batch groups",
            ));
        }
        let mut groups: Vec<PrefixGroup> = Vec::with_capacity(total_batch_groups);
        {
            let mut cursor = SliceCursor::new(groups.spare_capacity_mut());
            let jobs: Vec<(&[PrefixGroup], &mut [MaybeUninit<PrefixGroup>])> = batches
                .iter()
                .map(|b| (b.groups.as_slice(), cursor.take(b.groups.len())))
                .collect();
            let copy_batch = |(src, dst): (&[PrefixGroup], &mut [MaybeUninit<PrefixGroup>])| {
                // SAFETY: `dst` is split to `src.len()` from disjoint uninitialized spare capacity.
                unsafe {
                    ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast(), src.len());
                }
            };
            #[cfg(feature = "parallel")]
            jobs.into_par_iter().for_each(copy_batch);
            #[cfg(not(feature = "parallel"))]
            jobs.into_iter().for_each(copy_batch);
        }
        // SAFETY: every slot in `0..total_batch_groups` was initialized by `copy_batch`.
        unsafe { groups.set_len(total_batch_groups) };
        let groups = Arc::new(groups);

        let (inc_refs, inc_plan) = collect_and_plan_refs(
            batches,
            1usize << (block_bits - sub_bits),
            |b| &b.inc_subs,
            |s| s.len,
        )?;
        if inc_refs.is_empty() {
            return Err(MetalError::EmptyInput);
        }
        let (val_refs, val_plan) =
            collect_and_plan_refs(batches, 1usize << block_bits, |b| &b.val_chunks, |c| c.len)?;
        let (ro_val_refs, ro_val_plan) = collect_and_plan_refs(
            batches,
            1usize << block_bits,
            |b| &b.ro_val_chunks,
            |c| c.len,
        )?;

        let total_val_tiles = val_plan
            .tiles
            .checked_add(ro_val_plan.tiles)
            .ok_or(MetalError::InputTooLong(val_plan.tiles))?;
        let max_inc_partials = inc_plan.tiles.max(blocks.div_ceil(TILE_LANES));
        let max_partials = max_inc_partials
            .checked_add(total_val_tiles)
            .ok_or(MetalError::InputTooLong(max_inc_partials))?;
        let _ = checked_u32_mul(max_partials, 2)?;

        let inc_lane_bytes = alloc_bytes(inc_plan.padded_lanes, size_of::<u32>())?;
        let inc_sizes = [
            alloc_bytes(inc_plan.slots, size_of::<u32>())?,
            alloc_bytes(inc_plan.slots, size_of::<u64>())?,
            alloc_bytes(inc_plan.tiles, size_of::<TileMeta>())?,
            inc_lane_bytes,
            inc_lane_bytes,
            inc_lane_bytes,
            field_bytes(sub_sums_fields)?,
            field_bytes(2 * max_inc_partials)?,
        ];
        let val_sizes = val_stream_sizes(&val_plan, true)?;
        let ro_sizes = val_stream_sizes(&ro_val_plan, false)?;
        let tables_bytes = field_bytes(4usize << block_bits)?;
        let weight_bytes = field_bytes(weight_capacity)?;
        let sums_bytes = alloc_bytes(1, size_of::<PrefixSums>())?;
        let invalid_bytes = alloc_bytes(1, size_of::<u32>())?;

        let mut all_sizes = Vec::with_capacity(28);
        all_sizes.extend_from_slice(&inc_sizes);
        all_sizes.extend(val_sizes.into_iter().filter(|&b| b > 0));
        all_sizes.extend(ro_sizes.into_iter().filter(|&b| b > 0));
        all_sizes.extend_from_slice(&[
            tables_bytes,
            weight_bytes,
            weight_bytes,
            sums_bytes,
            invalid_bytes,
        ]);
        validate_buffer_sizes(self, &all_sizes)?;

        let alloc =
            |bytes| allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared);
        let inc = IncStreamBufs {
            row_flags: alloc(inc_sizes[0])?,
            deltas: alloc(inc_sizes[1])?,
            tiles: alloc(inc_sizes[2])?,
            lane_lens: alloc(inc_sizes[3])?,
            lane_blocks: alloc(inc_sizes[4])?,
            lane_sub_ids: alloc(inc_sizes[5])?,
            sub_sums: alloc(inc_sizes[6])?,
            partials: alloc(inc_sizes[7])?,
            tile_count: inc_plan.tiles,
        };
        let val = alloc_val_stream(&alloc, val_sizes, val_plan.tiles)?;
        let ro_val = alloc_val_stream(&alloc, ro_sizes, ro_val_plan.tiles)?;

        // SAFETY: each shared buffer was sized for these lengths above and no command uses them yet.
        unsafe {
            host_slice::<Fp128>(&inc.sub_sums, sub_sums_fields).fill(Fp128::ZERO);
            host_slice::<TileMeta>(&inc.tiles, inc_plan.tiles).copy_from_slice(&inc_plan.meta);
            scatter_inc_tiles(
                batches,
                &inc_refs,
                &inc_plan.meta,
                subs_per_block as u32,
                &inc,
                inc_plan.slots,
                inc_plan.padded_lanes,
            );
            if val_plan.tiles > 0 {
                host_slice::<TileMeta>(&val.tiles, val_plan.tiles).copy_from_slice(&val_plan.meta);
                scatter_val_stream::<true>(batches, &batch_group_bases, &val_refs, &val_plan, &val);
            }
            if ro_val_plan.tiles > 0 {
                host_slice::<TileMeta>(&ro_val.tiles, ro_val_plan.tiles)
                    .copy_from_slice(&ro_val_plan.meta);
                scatter_val_stream::<false>(
                    batches,
                    &batch_group_bases,
                    &ro_val_refs,
                    &ro_val_plan,
                    &ro_val,
                );
            }
        }

        let mut prefix = RamCyclePrefix {
            context: self.clone(),
            inc_message_r0,
            inc_message,
            inc_subsums,
            inc_combine,
            inc_handoff_combine,
            val_message_r0,
            val_message,
            val_ro_message_r0,
            val_ro_message,
            val_handoff,
            val_ro_handoff,
            finalize,
            check_handoff,
            inc,
            val,
            ro_val,
            tables: alloc(tables_bytes)?,
            e_in: alloc(weight_bytes)?,
            e_out: alloc(weight_bytes)?,
            sums: alloc(sums_bytes)?,
            invalid_handoff: alloc(invalid_bytes)?,
            blocks,
            block_bits,
            sub_bits,
            weight_capacity,
            one_plus_gamma: Fp128::from_jolt_field(&(AkitaField::from_u64(1) + gamma)),
            gamma_cubed: Fp128::from_jolt_field(&(gamma * gamma * gamma)),
            handoff_outputs: None,
            touch_in_flight: Arc::new(AtomicBool::new(false)),
        };
        prefix.handoff_outputs = Some(prefix.new_handoff_outputs(total_groups as usize)?);
        prefix.touch_columns();
        Ok(BuiltRamCyclePrefix {
            prefix,
            group_offsets,
            groups,
        })
    }
}

/// # Safety
/// Buffers in `inc` are shared storage sized for `slots` / `padded_lanes` and unused by any command.
unsafe fn scatter_inc_tiles(
    batches: &[PrefixFillBatch],
    inc_refs: &[TileRef],
    tiles: &[TileMeta],
    subs_per_block: u32,
    inc: &IncStreamBufs,
    slots: usize,
    padded_lanes: usize,
) {
    // SAFETY: caller's contract.
    let (mut flags, mut deltas, mut lens, mut blocks, mut subs) = unsafe {
        (
            SliceCursor::new(host_slice::<u32>(&inc.row_flags, slots)),
            SliceCursor::new(host_slice::<u64>(&inc.deltas, slots)),
            SliceCursor::new(host_slice::<u32>(&inc.lane_lens, padded_lanes)),
            SliceCursor::new(host_slice::<u32>(&inc.lane_blocks, padded_lanes)),
            SliceCursor::new(host_slice::<u32>(&inc.lane_sub_ids, padded_lanes)),
        )
    };
    let jobs: Vec<_> = tiles
        .iter()
        .enumerate()
        .map(|(tile_idx, tm)| {
            let slot_len = tm.max_len as usize * TILE_LANES;
            let ref_start = tile_idx * TILE_LANES;
            let ref_end = (ref_start + TILE_LANES).min(inc_refs.len());
            (
                tm.max_len as usize,
                &inc_refs[ref_start..ref_end],
                flags.take(slot_len),
                deltas.take(slot_len),
                lens.take(TILE_LANES),
                blocks.take(TILE_LANES),
                subs.take(TILE_LANES),
            )
        })
        .collect();
    type IncTileJob<'a> = (
        usize,
        &'a [TileRef],
        &'a mut [u32],
        &'a mut [u64],
        &'a mut [u32],
        &'a mut [u32],
        &'a mut [u32],
    );
    let run = |(max_len, refs, dst_fl, dst_dl, dst_ln, dst_bk, dst_sb): IncTileJob<'_>| {
        let mut src_fl: [&[u32]; TILE_LANES] = [&[]; TILE_LANES];
        let mut src_dl: [&[u64]; TILE_LANES] = [&[]; TILE_LANES];
        for lane in 0..TILE_LANES {
            if let Some(&(len, batch_idx, sub_idx)) = refs.get(lane) {
                let batch = &batches[batch_idx as usize];
                let sub = &batch.inc_subs[sub_idx as usize];
                dst_ln[lane] = len;
                dst_bk[lane] = sub.block;
                dst_sb[lane] = sub.block * subs_per_block + sub.sub;
                let range = sub.start as usize..(sub.start + len) as usize;
                src_fl[lane] = &batch.inc_row_flags[range.clone()];
                src_dl[lane] = &batch.inc_deltas[range];
            } else {
                (dst_ln[lane], dst_bk[lane], dst_sb[lane]) = (0, 0, u32::MAX);
            }
        }
        let mut active = refs.len();
        for s in 0..max_len {
            while active > 0 && s >= src_fl[active - 1].len() {
                active -= 1;
            }
            let base = s * TILE_LANES;
            for lane in 0..active {
                dst_fl[base + lane] = src_fl[lane][s];
                dst_dl[base + lane] = src_dl[lane][s];
            }
        }
    };
    #[cfg(feature = "parallel")]
    jobs.into_par_iter().for_each(run);
    #[cfg(not(feature = "parallel"))]
    jobs.into_iter().for_each(run);
}

/// # Safety
/// Buffers in `stream` are shared storage sized for `plan` and unused by any command.
unsafe fn scatter_val_stream<const HAS_POST: bool>(
    batches: &[PrefixFillBatch],
    batch_group_bases: &[u32],
    refs: &[TileRef],
    plan: &TilePlan,
    stream: &ValStreamBufs,
) {
    // SAFETY: caller's contract.
    let (mut keys, mut pre, mut post, mut lens, mut blocks, mut groups) = unsafe {
        (
            SliceCursor::new(host_slice::<u32>(&stream.keys, plan.slots)),
            SliceCursor::new(host_slice::<u64>(&stream.pre, plan.slots)),
            stream
                .post
                .as_ref()
                .map(|b| SliceCursor::new(host_slice::<u64>(b, plan.slots))),
            SliceCursor::new(host_slice::<u32>(&stream.lane_lens, plan.padded_lanes)),
            SliceCursor::new(host_slice::<u32>(&stream.lane_blocks, plan.padded_lanes)),
            SliceCursor::new(host_slice::<u32>(
                &stream.lane_group_bases,
                plan.padded_lanes,
            )),
        )
    };
    let jobs: Vec<_> = plan
        .meta
        .iter()
        .enumerate()
        .map(|(tile_idx, tm)| {
            let slot_len = tm.max_len as usize * TILE_LANES;
            let ref_start = tile_idx * TILE_LANES;
            let ref_end = (ref_start + TILE_LANES).min(refs.len());
            (
                tm.max_len as usize,
                &refs[ref_start..ref_end],
                keys.take(slot_len),
                pre.take(slot_len),
                post.as_mut().map(|p| p.take(slot_len)),
                lens.take(TILE_LANES),
                blocks.take(TILE_LANES),
                groups.take(TILE_LANES),
            )
        })
        .collect();
    type ValTileJob<'a> = (
        usize,
        &'a [TileRef],
        &'a mut [u32],
        &'a mut [u64],
        Option<&'a mut [u64]>,
        &'a mut [u32],
        &'a mut [u32],
        &'a mut [u32],
    );
    let run = |(max_len, refs, dst_k, dst_pr, dst_po, dst_ln, dst_bk, dst_gr): ValTileJob<'_>| {
        let mut src_k: [&[u32]; TILE_LANES] = [&[]; TILE_LANES];
        let mut src_pr: [&[u64]; TILE_LANES] = [&[]; TILE_LANES];
        let mut src_po: [&[u64]; TILE_LANES] = [&[]; TILE_LANES];
        for lane in 0..TILE_LANES {
            if let Some(&(len, batch_idx, chunk_idx)) = refs.get(lane) {
                let batch = &batches[batch_idx as usize];
                let chunk = if HAS_POST {
                    &batch.val_chunks[chunk_idx as usize]
                } else {
                    &batch.ro_val_chunks[chunk_idx as usize]
                };
                dst_ln[lane] = len;
                dst_bk[lane] = chunk.block;
                dst_gr[lane] = batch_group_bases[batch_idx as usize] + chunk.group_offset_in_batch;
                let range = chunk.start as usize..(chunk.start + len) as usize;
                if HAS_POST {
                    src_k[lane] = &batch.val_keys[range.clone()];
                    src_pr[lane] = &batch.val_pre[range.clone()];
                    src_po[lane] = &batch.val_post[range];
                } else {
                    src_k[lane] = &batch.ro_val_keys[range.clone()];
                    src_pr[lane] = &batch.ro_val_pre[range];
                }
            } else {
                (dst_ln[lane], dst_bk[lane], dst_gr[lane]) = (0, 0, 0);
            }
        }
        let post_buf = dst_po.unwrap_or(&mut []);
        let mut active = refs.len();
        for s in 0..max_len {
            while active > 0 && s >= src_k[active - 1].len() {
                active -= 1;
            }
            let base = s * TILE_LANES;
            for lane in 0..active {
                dst_k[base + lane] = src_k[lane][s];
                dst_pr[base + lane] = src_pr[lane][s];
                if HAS_POST {
                    post_buf[base + lane] = src_po[lane][s];
                }
            }
        }
    };
    #[cfg(feature = "parallel")]
    jobs.into_par_iter().for_each(run);
    #[cfg(not(feature = "parallel"))]
    jobs.into_iter().for_each(run);
}

/// # Safety
/// `buffer` is shared storage of at least `len` elements of `T`, and no
/// device command or other host view uses it while the slice lives.
pub(super) unsafe fn host_slice<'a, T>(buffer: &Buffer, len: usize) -> &'a mut [T] {
    // SAFETY: the caller's contract.
    unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<T>(), len) }
}

impl RamCyclePrefix {
    pub(crate) fn touch_columns(&self) {
        if self.touch_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        let mut columns = Vec::with_capacity(20);
        for buf in [
            &self.inc.row_flags,
            &self.inc.deltas,
            &self.inc.tiles,
            &self.inc.lane_lens,
            &self.inc.lane_blocks,
            &self.inc.lane_sub_ids,
            &self.inc.sub_sums,
        ] {
            columns.push(buf.clone());
        }
        for stream in [&self.val, &self.ro_val] {
            if stream.tile_count > 0 {
                for buf in [
                    &stream.keys,
                    &stream.pre,
                    &stream.tiles,
                    &stream.lane_lens,
                    &stream.lane_blocks,
                    &stream.lane_group_bases,
                ] {
                    columns.push(buf.clone());
                }
                if let Some(post) = &stream.post {
                    columns.push(post.clone());
                }
            }
        }
        let context = self.context.clone();
        let in_flight = Arc::clone(&self.touch_in_flight);
        let spawned = Builder::new()
            .name("ram-prefix-touch".to_owned())
            .spawn(move || {
                struct ClearOnDrop(Arc<AtomicBool>);
                impl Drop for ClearOnDrop {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::Release);
                    }
                }
                let _guard = ClearOnDrop(in_flight);
                let _span = tracing::info_span!("RamCyclePrefix::touch_columns").entered();
                if let Err(error) = context.touch_pages_batch_private(&columns) {
                    tracing::warn!(%error, "RAM cycle-prefix residency pass failed");
                }
            });
        if spawned.is_err() {
            self.touch_in_flight.store(false, Ordering::Release);
        }
    }

    pub(crate) fn set_gamma(&mut self, gamma: AkitaField) {
        self.one_plus_gamma = Fp128::from_jolt_field(&(AkitaField::from_u64(1) + gamma));
        self.gamma_cubed = Fp128::from_jolt_field(&(gamma * gamma * gamma));
    }

    fn new_handoff_outputs(&self, groups: usize) -> Result<HandoffOutputs, MetalError> {
        let _ = checked_u32_mul(groups, 2)?;
        let group_bytes = field_bytes(2 * groups)?;
        let inc_bytes = field_bytes(2 * self.blocks)?;
        validate_buffer_sizes(&self.context, &[group_bytes, inc_bytes])?;
        let shared = MTLResourceOptions::StorageModeShared;
        let group_values = allocate_buffer(&self.context.device, group_bytes, shared)?;
        let increments = allocate_buffer(&self.context.device, inc_bytes, shared)?;
        let fill = autoreleasepool(|| {
            let queue = create_command_queue(&self.context.device)?;
            let fill = create_command_buffer(&queue)?;
            let encoder = &create_blit_encoder(&fill)?;
            encoder.fill_buffer(&group_values, NSRange::new(0, group_bytes), 0);
            encoder.fill_buffer(&increments, NSRange::new(0, inc_bytes), 0);
            encoder.end_encoding();
            Ok::<_, MetalError>(PendingFill::new(commit_command_buffer(&queue, fill)))
        })?;
        Ok(HandoffOutputs {
            fill,
            groups,
            group_values,
            increments,
        })
    }

    fn write_fields(
        buffer: &mut Buffer,
        capacity: usize,
        offset: usize,
        values: &[AkitaField],
    ) -> Result<(), MetalError> {
        if offset + values.len() > capacity {
            return Err(MetalError::InputTooLong(values.len()));
        }
        // SAFETY: `buffer` holds `capacity` fields and is a `RamCyclePrefix`
        // field that is never cloned out, so the exclusive borrow excludes every
        // other host view; each command is waited on before its method returns.
        let fields = unsafe { host_slice::<Fp128>(buffer, capacity) };
        for (slot, value) in fields[offset..].iter_mut().zip(values) {
            *slot = Fp128::from_jolt_field(value);
        }
        Ok(())
    }

    fn params(&self, round: usize, in_bits: usize, tile_count: usize) -> Params {
        Params {
            one_plus_gamma: self.one_plus_gamma,
            gamma_cubed: self.gamma_cubed,
            round: round as u32,
            block_bits: self.block_bits as u32,
            in_bits: in_bits as u32,
            blocks: self.blocks as u32,
            sub_bits: self.sub_bits as u32,
            tile_count: tile_count as u32,
        }
    }

    pub(crate) fn message(
        &mut self,
        round: usize,
        tables: [&[AkitaField]; 4],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; 2], MetalError> {
        if round >= self.block_bits {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle-prefix round is past the block",
            ));
        }
        let pairs = self.blocks << (self.block_bits - round - 1);
        if !e_in.len().is_power_of_two()
            || e_in.len() * e_out.len() != pairs
            || tables.iter().any(|table| table.len() != 1 << round)
        {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle-prefix round has the wrong table or weight shape",
            ));
        }
        let stride = 1 << self.block_bits;
        for (index, table) in tables.into_iter().enumerate() {
            Self::write_fields(&mut self.tables, 4 * stride, index * stride, table)?;
        }
        Self::write_fields(&mut self.e_in, self.weight_capacity, 0, e_in)?;
        Self::write_fields(&mut self.e_out, self.weight_capacity, 0, e_out)?;
        let in_bits = e_in.len().trailing_zeros() as usize;
        let use_inc_direct = round + self.sub_bits < self.block_bits;
        let inc_warps = self.blocks.div_ceil(TILE_LANES);
        let finalize_counts = FinalizeCounts {
            inc_count: if use_inc_direct {
                self.inc.tile_count
            } else {
                inc_warps
            } as u32,
            val_count: self.val.tile_count as u32,
            ro_val_count: self.ro_val.tile_count as u32,
            _pad: 0,
        };
        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder_with_dispatch_type(
                &command_buffer,
                MTLDispatchType::Concurrent,
            )?;
            let inc_params = self.params(round, in_bits, self.inc.tile_count);
            let inc_groups = self.inc.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64;
            if use_inc_direct {
                encode_dispatch_1d(
                    encoder,
                    if round == 0 {
                        &self.inc_message_r0
                    } else {
                        &self.inc_message
                    },
                    &[
                        &self.inc.row_flags,
                        &self.inc.deltas,
                        &self.inc.tiles,
                        &self.inc.lane_lens,
                        &self.inc.lane_blocks,
                        &self.tables,
                        &self.e_in,
                        &self.e_out,
                        &self.inc.partials,
                    ],
                    &inc_params,
                    inc_groups,
                    TILE_THREADS_PER_TG,
                );
            } else {
                encode_dispatch_1d(
                    encoder,
                    &self.inc_subsums,
                    &[
                        &self.inc.row_flags,
                        &self.inc.deltas,
                        &self.inc.tiles,
                        &self.inc.lane_lens,
                        &self.inc.lane_sub_ids,
                        &self.tables,
                        &self.inc.sub_sums,
                    ],
                    &inc_params,
                    inc_groups,
                    TILE_THREADS_PER_TG,
                );
            }
            if let (true, Some(post)) = (self.val.tile_count > 0, &self.val.post) {
                encode_dispatch_1d(
                    encoder,
                    if round == 0 {
                        &self.val_message_r0
                    } else {
                        &self.val_message
                    },
                    &[
                        &self.val.keys,
                        &self.val.pre,
                        post,
                        &self.val.tiles,
                        &self.val.lane_lens,
                        &self.val.lane_blocks,
                        &self.tables,
                        &self.e_in,
                        &self.e_out,
                        &self.val.partials,
                    ],
                    &self.params(round, in_bits, self.val.tile_count),
                    self.val.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64,
                    TILE_THREADS_PER_TG,
                );
            }
            if self.ro_val.tile_count > 0 {
                encode_dispatch_1d(
                    encoder,
                    if round == 0 {
                        &self.val_ro_message_r0
                    } else {
                        &self.val_ro_message
                    },
                    &[
                        &self.ro_val.keys,
                        &self.ro_val.pre,
                        &self.ro_val.tiles,
                        &self.ro_val.lane_lens,
                        &self.ro_val.lane_blocks,
                        &self.tables,
                        &self.e_in,
                        &self.e_out,
                        &self.ro_val.partials,
                    ],
                    &self.params(round, in_bits, self.ro_val.tile_count),
                    self.ro_val.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64,
                    TILE_THREADS_PER_TG,
                );
            }
            encoder.end_encoding();

            if !use_inc_direct {
                let combine = &create_compute_encoder(&command_buffer)?;
                encode_dispatch_1d(
                    combine,
                    &self.inc_combine,
                    &[
                        &self.inc.sub_sums,
                        &self.e_in,
                        &self.e_out,
                        &self.inc.partials,
                    ],
                    &self.params(round, in_bits, inc_warps),
                    inc_warps.div_ceil(TILE_WARPS_PER_TG) as u64,
                    TILE_THREADS_PER_TG,
                );
                combine.end_encoding();
            }

            let fin = &create_compute_encoder(&command_buffer)?;
            encode_dispatch_1d(
                fin,
                &self.finalize,
                &[
                    &self.inc.partials,
                    &self.val.partials,
                    &self.ro_val.partials,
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
        let sums = unsafe { self.sums.contents().cast::<PrefixSums>().read() };
        validate_finalized_sums(
            sums.fields,
            sums.invalid,
            self.context.offset,
            "RAM cycle-prefix partials",
            "RAM cycle-prefix sums",
        )
    }

    pub(crate) fn handoff(
        &mut self,
        tables: [&[AkitaField]; 4],
        groups: usize,
    ) -> Result<RamCycleHandoff, MetalError> {
        let stride = 1 << self.block_bits;
        if tables.iter().any(|table| table.len() != stride) {
            return Err(MetalError::InvalidInstructionInputState(
                "RAM cycle-prefix handoff has the wrong table shape",
            ));
        }
        for (index, table) in tables.into_iter().enumerate() {
            Self::write_fields(&mut self.tables, 4 * stride, index * stride, table)?;
        }
        let mut outputs = match self.handoff_outputs.take() {
            Some(outputs) if outputs.groups == groups => outputs,
            _ => self.new_handoff_outputs(groups)?,
        };
        outputs.fill.wait_and_validate()?;
        let HandoffOutputs {
            group_values: group_buffer,
            increments,
            ..
        } = outputs;
        let checks = HandoffCheckBuffers::prepare(
            &self.context,
            &self.invalid_handoff,
            2 * groups,
            2 * self.blocks,
        )?;
        let inc_params = self.params(self.block_bits, 0, self.inc.tile_count);
        let command_buffer = create_command_buffer(&self.context.queue)?;
        autoreleasepool(|| {
            let encoder = &create_compute_encoder_with_dispatch_type(
                &command_buffer,
                MTLDispatchType::Concurrent,
            )?;
            encode_dispatch_1d(
                encoder,
                &self.inc_subsums,
                &[
                    &self.inc.row_flags,
                    &self.inc.deltas,
                    &self.inc.tiles,
                    &self.inc.lane_lens,
                    &self.inc.lane_sub_ids,
                    &self.tables,
                    &self.inc.sub_sums,
                ],
                &inc_params,
                self.inc.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64,
                TILE_THREADS_PER_TG,
            );
            if let (true, Some(post)) = (self.val.tile_count > 0, &self.val.post) {
                encode_dispatch_1d(
                    encoder,
                    &self.val_handoff,
                    &[
                        &self.val.keys,
                        &self.val.pre,
                        post,
                        &self.val.tiles,
                        &self.val.lane_lens,
                        &self.val.lane_group_bases,
                        &self.tables,
                        &group_buffer,
                    ],
                    &self.params(self.block_bits, 0, self.val.tile_count),
                    self.val.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64,
                    TILE_THREADS_PER_TG,
                );
            }
            if self.ro_val.tile_count > 0 {
                encode_dispatch_1d(
                    encoder,
                    &self.val_ro_handoff,
                    &[
                        &self.ro_val.keys,
                        &self.ro_val.pre,
                        &self.ro_val.tiles,
                        &self.ro_val.lane_lens,
                        &self.ro_val.lane_group_bases,
                        &self.tables,
                        &group_buffer,
                    ],
                    &self.params(self.block_bits, 0, self.ro_val.tile_count),
                    self.ro_val.tile_count.div_ceil(TILE_WARPS_PER_TG) as u64,
                    TILE_THREADS_PER_TG,
                );
            }
            encoder.end_encoding();

            let combine = &create_compute_encoder(&command_buffer)?;
            encode_dispatch_1d(
                combine,
                &self.inc_handoff_combine,
                &[&self.inc.sub_sums, &increments],
                &inc_params,
                (self.blocks as u64).div_ceil(THREADS),
                THREADS,
            );
            combine.end_encoding();

            checks.encode(
                &command_buffer,
                &self.check_handoff,
                &self.invalid_handoff,
                &group_buffer,
                &increments,
            )?;
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<_, MetalError>(())
        })?;
        validate_completed_command(&command_buffer)?;
        checks.validate(
            &self.invalid_handoff,
            self.context.offset,
            "RAM cycle-prefix groups",
            "RAM cycle-prefix increments",
        )?;

        // SAFETY: completed handoff wrote every block slot and validated canonicality.
        let increments = unsafe { host_slice::<Fp128>(&increments, 2 * self.blocks) };
        let block_sums = increments.as_chunks::<2>().0;
        Ok(RamCycleHandoff {
            increments: block_sums.iter().map(|s| s[0].into_jolt_field()).collect(),
            scales: block_sums.iter().map(|s| s[1].into_jolt_field()).collect(),
            group_values: group_buffer,
            groups,
        })
    }

    pub(crate) fn second_source(&self, groups: Arc<Vec<PrefixGroup>>) -> RamCycleSecondSource {
        RamCycleSecondSource {
            context: self.context.clone(),
            groups,
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use super::*;

    #[test]
    fn handoff_checks_and_tile_metas_enforce_u32_bounds() {
        let blocks = 1 << (31 - 12);
        let (group_fields, inc_fields) = (2 * blocks * 4095, 2 * blocks);
        let limit = HANDOFF_CHECK_FIELDS;
        let checks = handoff_check_extents(group_fields, inc_fields);
        assert_eq!(
            checks.iter().map(|c| c.groups.clone()).collect::<Vec<_>>(),
            [
                0..limit,
                limit..2 * limit,
                2 * limit..3 * limit,
                3 * limit..group_fields,
                0..0
            ]
        );
        assert_eq!(
            checks.into_iter().map(|c| c.increments).collect::<Vec<_>>(),
            [0..0, 0..0, 0..0, 0..0, 0..inc_fields]
        );
        assert_eq!(
            handoff_check_extents(2 * (1 << 26), 2 * (1 << 14)),
            [HandoffCheckExtent {
                groups: 0..(2 * (1 << 26)),
                increments: 0..(2 * (1 << 14))
            }]
        );

        let mut max_tile = vec![134_217_727u32; TILE_LANES];
        let (tiles, slots) = build_tile_metas(&max_tile).unwrap();
        assert_eq!((tiles.len(), slots), (1, 4_294_967_264));
        max_tile.push(1);
        assert!(matches!(
            build_tile_metas(&max_tile),
            Err(MetalError::InputTooLong(4_294_967_296))
        ));
        assert!(matches!(
            build_tile_metas(&[134_217_728]),
            Err(MetalError::InputTooLong(4_294_967_296))
        ));
    }
}
