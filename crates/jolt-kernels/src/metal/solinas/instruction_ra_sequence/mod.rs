//! Resident 4-bit lazy-prefix sequence for four-factor Instruction RA groups.

use std::{
    mem::{size_of, MaybeUninit},
    slice,
};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::{Accumulator, One, Prime128Offset6A23801F as AkitaField, WithAccumulator, Zero};
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBufferRef, ComputeCommandEncoderRef,
    ComputePipelineState, MTLResourceOptions, MTLSize,
};
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use super::{
    address_sequence::{byte_length, to_u32},
    allocate_buffer, commit_command_buffer, create_command_buffer, create_command_queue,
    create_compute_encoder, encode_column_reductions, set_inline_bytes, validate_completed_command,
    Fp128, MetalError, PendingFill, PipelineLimits, ResidentLookupIndexPlane, SolinasMetal,
    SpareBuffer, SpareFieldBuffers,
};
use crate::optimized::constant_suffix::ConstantSuffix;
use crate::optimized::instruction_read_raf::InstructionCycleRow;

const CHUNK_BITS: usize = 4;
const FACTORS: usize = 128 / CHUNK_BITS;
const BINS: usize = 1 << CHUNK_BITS;
const GROUPS: usize = FACTORS / 4;
pub(crate) const INSTRUCTION_RA_MATERIALIZE_WIDTH: usize = 16;
const SAMPLES: usize = 4;
const SIMD_WIDTH: usize = 32;
const DEFAULT_MESSAGE_THREADS: usize = 128;
const W8_MESSAGE_THREADS: usize = 64;
const DEFAULT_MATERIALIZE_THREADS: usize = 128;
const DEFAULT_DENSE_THREADS: usize = 256;
const HOST_PARTIAL_REDUCE_THRESHOLD: usize = 8192;
/// Padded per-factor strides matching `INSTRUCTION_RA_PAD_*_STRIDE` in the
/// shader to break power-of-two L1 cache-set aliasing.
const PAD_PAIR_STRIDE: usize = 260;
const PAD_BR8_STRIDE: usize = 132;
const PAD_BR16_STRIDE: usize = 260;
const PAIR_ENTRIES: usize = 1 << 16;
const PAIR_VALUES: usize = 3;

const PAIRED_GROUP_MESSAGE_PIPELINE: &str = "solinas_instruction_ra_paired_group_first_message";
const MESSAGE_WIDTH_2_PIPELINE: &str = "solinas_instruction_ra_message_width_2";
const MESSAGE_WIDTH_4_PIPELINE: &str = "solinas_instruction_ra_message_width_4";
const MESSAGE_WIDTH_8_PIPELINE: &str = "solinas_instruction_ra_message_width_8";
const MATERIALIZE_WIDTH_16_PIPELINE: &str = "solinas_instruction_ra_materialize_width_16";
const DENSE_TRANSITION_PIPELINE: &str = "solinas_instruction_ra_dense_transition";
const REDUCE_PIPELINE: &str = "solinas_instruction_claim_reduce";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct InstructionRaSequenceConfig {
    pub message_threads_per_threadgroup: Option<usize>,
    pub materialize_threads_per_threadgroup: Option<usize>,
}

impl Default for InstructionRaSequenceConfig {
    fn default() -> Self {
        Self {
            message_threads_per_threadgroup: Some(DEFAULT_MESSAGE_THREADS),
            materialize_threads_per_threadgroup: Some(DEFAULT_MATERIALIZE_THREADS),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MessageParams {
    e_in_length: u32,
    e_out_length: u32,
    lookup_rows: u32,
    x_out_base: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct MaterializeParams {
    source_elements: u32,
    e_in_length: u32,
    e_out_length: u32,
    lookup_rows: u32,
}

/// Column-major `[lo; rows]` then `[hi; rows]`; rows at or after `prefix_rows` logically equal `pad_lookup`.
#[derive(Clone)]
pub(crate) struct InstructionRaLookupWords {
    buffer: Buffer,
    rows: usize,
    prefix_rows: usize,
    pad_lookup: u128,
    device_registry_id: u64,
}

impl InstructionRaLookupWords {
    pub(in crate::metal::solinas) fn from_buffer(
        buffer: Buffer,
        rows: usize,
        device_registry_id: u64,
    ) -> Self {
        Self {
            buffer,
            rows,
            prefix_rows: rows,
            pad_lookup: 0,
            device_registry_id,
        }
    }

    pub(crate) fn with_suffix(mut self, prefix_rows: usize, pad_lookup: u128) -> Self {
        self.prefix_rows = prefix_rows.min(self.rows);
        self.pad_lookup = pad_lookup;
        self
    }

    pub(crate) fn active_blocks(&self, block_rows: usize, total_blocks: usize) -> usize {
        self.prefix_rows.div_ceil(block_rows).min(total_blocks)
    }

    pub(crate) fn len(&self) -> usize {
        self.rows
    }

    pub(crate) fn device_registry_id(&self) -> u64 {
        self.device_registry_id
    }
}

pub(crate) struct PendingInstructionRaGroupMessages {
    // Declared ahead of `partials` so an unconsumed drop drains the command
    // before releasing its buffers.
    command: PendingFill,
    context: SolinasMetal,
    partials: Option<Buffer>,
    active_blocks: usize,
    total_blocks: usize,
    suffix_group_eval: Vec<AkitaField>,
    weighted_suffix_outer_sum: AkitaField,
}

pub(crate) enum InstructionRaGroupDispatch {
    Single,
    Paced { pair_tables: Buffer },
}

impl PendingInstructionRaGroupMessages {
    pub(crate) fn finish(
        mut self,
        outer: Option<&[AkitaField]>,
    ) -> Result<Vec<[AkitaField; SAMPLES]>, MetalError> {
        self.command.wait_and_validate()?;
        let suffix_outer_sum = if let Some(outer) = outer {
            if outer.len() != self.total_blocks {
                return Err(MetalError::InvalidInstructionRaState(
                    "deferred outer table length changed",
                ));
            }
            outer[self.active_blocks..]
                .iter()
                .copied()
                .sum::<AkitaField>()
        } else {
            self.weighted_suffix_outer_sum
        };
        let Some(partials) = self.partials else {
            return Ok(self
                .suffix_group_eval
                .iter()
                .map(|&group_eval| {
                    let s = suffix_outer_sum * group_eval;
                    [s, s, s, AkitaField::zero()]
                })
                .collect());
        };
        // SAFETY: the completed command wrote `active_blocks` fields for each
        // group's four samples in this shared buffer.
        let values = unsafe {
            slice::from_raw_parts(
                partials.contents().cast::<Fp128>(),
                GROUPS * SAMPLES * self.active_blocks,
            )
        };
        self.context
            .validate_inputs("instruction RA group messages", values)?;
        let active = self.active_blocks;
        Ok(values
            .par_chunks_exact(SAMPLES * active)
            .enumerate()
            .map(|(group_idx, group)| {
                let suffix = suffix_outer_sum * self.suffix_group_eval[group_idx];
                std::array::from_fn(|sample| {
                    let lane = &group[sample * active..][..active];
                    let mut total = if let Some(outer) = outer {
                        let mut sum = <AkitaField as WithAccumulator>::Accumulator::default();
                        for (value, &weight) in lane.iter().zip(&outer[..active]) {
                            sum.fmadd(value.into_jolt_field(), weight);
                        }
                        sum.reduce()
                    } else {
                        lane.iter()
                            .map(|value| value.into_jolt_field::<AkitaField>())
                            .sum()
                    };
                    if sample < 3 {
                        total += suffix;
                    }
                    total
                })
            })
            .collect())
    }
}

struct Pipelines {
    width_2: ComputePipelineState,
    width_4: ComputePipelineState,
    width_8: ComputePipelineState,
    materialize: ComputePipelineState,
    dense_transition: ComputePipelineState,
    reduce: ComputePipelineState,
}

struct Buffers {
    branches: Buffer,
    row_pairs: Buffer,
    dense_a: SpareBuffer,
    dense_b: SpareBuffer,
    e_in: Buffer,
    e_out: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
}

pub(crate) struct InstructionRaSequenceStorage {
    /// Declared ahead of `buffers` so an early drop drains the in-flight
    /// prefault before releasing leased spare dense buffers.
    prefault: PendingFill,
    context: SolinasMetal,
    config: InstructionRaSequenceConfig,
    pipelines: Pipelines,
    reduction_limits: PipelineLimits,
    buffers: Buffers,
    rows: usize,
    e_in_capacity: usize,
    e_out_capacity: usize,
    message_threads_per_threadgroup: usize,
    materialize_threads_per_threadgroup: usize,
    dense_threads_per_threadgroup: usize,
    dense_a_bytes: u64,
    dense_b_bytes: u64,
    dense_a_reused: bool,
    dense_b_reused: bool,
}

#[cfg(feature = "allocative")]
impl Allocative for InstructionRaSequenceStorage {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_storage"),
            device_storage_bytes(&self.buffers),
        );
        visitor.exit();
    }
}

pub struct InstructionRaSequence {
    context: SolinasMetal,
    lookups: Option<InstructionRaLookupWords>,
    pipelines: Pipelines,
    reduction_limits: PipelineLimits,
    buffers: Buffers,
    rows: usize,
    prefix_rows: usize,
    pad_factors: Vec<AkitaField>,
    pad_sum: AkitaField,
    e_in_capacity: usize,
    e_out_capacity: usize,
    message_threads_per_threadgroup: usize,
    materialize_threads_per_threadgroup: usize,
    dense_threads_per_threadgroup: usize,
    branch_width: usize,
    host_branches: Option<Vec<AkitaField>>,
    host_partial_reduce_threshold: usize,
    dense: bool,
    dense_in_a: bool,
    dense_elements: usize,
    /// `dense_active_elements..dense_elements` logically equals `pad_factors[factor]` and may be unmaterialized.
    dense_active_elements: usize,
}

#[cfg(feature = "allocative")]
impl Allocative for InstructionRaSequence {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_storage"),
            device_storage_bytes(&self.buffers),
        );
        visitor.exit();
    }
}

impl SolinasMetal {
    pub(crate) fn prewarm_instruction_ra_pipelines(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        [
            PAIRED_GROUP_MESSAGE_PIPELINE,
            MESSAGE_WIDTH_2_PIPELINE,
            MESSAGE_WIDTH_4_PIPELINE,
            MESSAGE_WIDTH_8_PIPELINE,
            MATERIALIZE_WIDTH_16_PIPELINE,
            DENSE_TRANSITION_PIPELINE,
            REDUCE_PIPELINE,
        ]
        .par_iter()
        .try_for_each(|&name| self.compile_named_pipeline(name).map(|_| ()))
    }

    pub(crate) fn upload_instruction_ra_lookups(
        &self,
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Result<ResidentLookupIndexPlane, MetalError> {
        let count = rows.len();
        let _ = to_u32(count)?;
        let lookup_bytes = byte_length::<[u64; 2]>(count)?;
        let inverse_bytes = byte_length::<u32>(count)?;
        self.validate_buffer_length(lookup_bytes)?;
        self.validate_buffer_length(inverse_bytes)?;
        let checkout = self
            .lookup_plane_pool
            .checkout(&self.device, [lookup_bytes, inverse_bytes])?;
        let [lookups, _] = checkout.buffers;
        // SAFETY: the exclusively leased shared buffer has the checked
        // capacity above and is not submitted to any GPU command until
        // initialization completes.
        let output =
            unsafe { slice::from_raw_parts_mut(lookups.contents().cast::<[u64; 2]>(), count) };
        const CHUNK: usize = 1 << 16;
        output
            .par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(chunk, output)| {
                let start = chunk * CHUNK;
                for (offset, output) in output.iter_mut().enumerate() {
                    let value = rows[start + offset].lookup_index();
                    *output = [value as u64, (value >> 64) as u64];
                }
            });
        let mut touch =
            self.begin_touch_pages_pair_on_fill_queue(&lookups, lookup_bytes, &lookups, 0)?;
        touch.wait_and_validate()?;
        Ok(ResidentLookupIndexPlane::from_buffer_with_owner(
            lookups,
            count,
            self.device_registry_id(),
            Some(checkout.lease as _),
        ))
    }

    pub(crate) fn upload_instruction_ra_lookup_words(
        &self,
        rows: &ConstantSuffix<InstructionCycleRow>,
    ) -> Result<InstructionRaLookupWords, MetalError> {
        let count = rows.len();
        let _ = to_u32(count)?;
        let bytes = byte_length::<[u64; 2]>(count)?;
        self.validate_buffer_length(bytes)?;
        let buffer = allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        // SAFETY: the fresh shared buffer holds `2 * count` words and has no GPU readers yet.
        let words =
            unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<u64>(), 2 * count) };
        let (low, high) = words.split_at_mut(count);
        const CHUNK: usize = 1 << 16;
        low.par_chunks_mut(CHUNK)
            .zip(high.par_chunks_mut(CHUNK))
            .enumerate()
            .for_each(|(chunk, (low, high))| {
                let start = chunk * CHUNK;
                for (offset, (low, high)) in low.iter_mut().zip(high).enumerate() {
                    let value = rows[start + offset].lookup_index();
                    *low = value as u64;
                    *high = (value >> 64) as u64;
                }
            });
        self.touch_pages(&buffer)?;
        let prefix_rows = rows.prefix_len();
        let pad_lookup = if count > 0 {
            rows[prefix_rows].lookup_index()
        } else {
            0
        };
        Ok(
            InstructionRaLookupWords::from_buffer(buffer, count, self.device_registry_id())
                .with_suffix(prefix_rows, pad_lookup),
        )
    }

    pub(crate) fn instruction_ra_pair_tables(
        &self,
        chunk_tables: &[AkitaField],
    ) -> Result<Buffer, MetalError> {
        let pairs = chunk_tables.len() / (2 * BINS);
        let elements = pairs * PAIR_ENTRIES * PAIR_VALUES;
        let buffer = new_buffer(self, elements)?;
        // SAFETY: the fresh shared buffer holds `elements` fields and has no GPU readers yet.
        let output =
            unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), elements) };
        output
            .par_chunks_mut(PAIR_ENTRIES * PAIR_VALUES)
            .zip(chunk_tables.par_chunks(2 * BINS))
            .for_each(|(table, factors)| {
                let (first, second) = factors.split_at(BINS);
                for (index, entry) in table
                    .as_chunks_mut::<PAIR_VALUES>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    let (lo, hi) = (index >> 8, index & 0xff);
                    let (hi_0, hi_1) = (first[hi >> 4], second[hi & 0xf]);
                    let (step_0, step_1) = (hi_0 - first[lo >> 4], hi_1 - second[lo & 0xf]);
                    let quadratic = [
                        hi_0 * hi_1,
                        (hi_0 + step_0) * (hi_1 + step_1),
                        step_0 * step_1,
                    ];
                    for (output, value) in entry.iter_mut().zip(&quadratic) {
                        *output = Fp128::from_jolt_field(value);
                    }
                }
            });
        Ok(buffer)
    }

    pub(crate) fn begin_instruction_ra_group_messages(
        &self,
        lookups: &InstructionRaLookupWords,
        chunk_tables: &[AkitaField],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        dispatch: InstructionRaGroupDispatch,
    ) -> Result<PendingInstructionRaGroupMessages, MetalError> {
        validate_lookups(self, lookups)?;
        let rows = lookups.rows;
        if chunk_tables.len() != FACTORS * BINS {
            return Err(MetalError::InstructionRaStorageLength {
                expected: FACTORS * BINS,
                got: chunk_tables.len(),
            });
        }
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(rows))?;
        if e_in.is_empty() || e_out.is_empty() || covered != rows / 2 {
            return Err(MetalError::InstructionRaWeightShape {
                expected: rows / 2,
                covered,
            });
        }
        let pipeline = self.compile_named_pipeline(PAIRED_GROUP_MESSAGE_PIPELINE)?;
        let limits = Self::limits(&pipeline);
        if limits.thread_execution_width != SIMD_WIDTH {
            return Err(MetalError::UnsupportedInstructionRaExecutionWidth {
                pipeline: PAIRED_GROUP_MESSAGE_PIPELINE,
                expected: SIMD_WIDTH,
                got: limits.thread_execution_width,
            });
        }
        let threads = Self::resolve_threadgroup_width(Some(GROUPS * SIMD_WIDTH), limits)?;
        let (tables, own_queue, slices) = match dispatch {
            InstructionRaGroupDispatch::Single => {
                (self.instruction_ra_pair_tables(chunk_tables)?, false, 1)
            }
            InstructionRaGroupDispatch::Paced { pair_tables } => (pair_tables, true, 4),
        };
        let total_blocks = e_out.len();
        let active_blocks = lookups.active_blocks(2 * e_in.len(), total_blocks);
        let pad_factors = pad_factor_values(chunk_tables, lookups.pad_lookup);
        let e_in_sum: AkitaField = e_in.iter().copied().sum();
        let suffix_group_eval: Vec<AkitaField> = pad_factors
            .as_chunks::<4>()
            .0
            .iter()
            .map(|group| e_in_sum * group[0] * group[1] * group[2] * group[3])
            .collect();
        let weighted_suffix_outer_sum: AkitaField = e_out[active_blocks..].iter().copied().sum();
        if active_blocks == 0 {
            return Ok(PendingInstructionRaGroupMessages {
                command: PendingFill::none(),
                context: self.clone(),
                partials: None,
                active_blocks: 0,
                total_blocks,
                suffix_group_eval,
                weighted_suffix_outer_sum,
            });
        }
        let e_in_buffer = new_buffer(self, e_in.len())?;
        write_fields(&e_in_buffer, e_in.len(), e_in)?;
        let e_out_buffer = new_buffer(self, active_blocks)?;
        write_fields(&e_out_buffer, active_blocks, &e_out[..active_blocks])?;
        let partials = new_buffer(self, GROUPS * SAMPLES * active_blocks)?;
        let params = MessageParams {
            e_in_length: to_u32(e_in.len())?,
            e_out_length: to_u32(active_blocks)?,
            lookup_rows: to_u32(rows)?,
            x_out_base: 0,
        };
        let queue = if own_queue {
            create_command_queue(&self.device)?
        } else {
            self.queue.clone()
        };
        let submit = |first_block, blocks| {
            autoreleasepool(|| {
                let command_buffer = create_command_buffer(&queue)?;
                let encoder = &create_compute_encoder(&command_buffer)?;
                encoder.set_compute_pipeline_state(&pipeline);
                encoder.set_buffer(0, Some(&lookups.buffer), 0);
                encoder.set_buffer(2, Some(&tables), 0);
                encoder.set_buffer(3, Some(&e_in_buffer), 0);
                encoder.set_buffer(4, Some(&e_out_buffer), 0);
                encoder.set_buffer(5, Some(&partials), 0);
                set_inline_bytes(
                    encoder,
                    6,
                    &MessageParams {
                        x_out_base: first_block,
                        ..params
                    },
                );
                encoder.dispatch_thread_groups(
                    MTLSize {
                        width: blocks,
                        height: 1,
                        depth: 1,
                    },
                    MTLSize {
                        width: threads as u64,
                        height: 1,
                        depth: 1,
                    },
                );
                encoder.end_encoding();
                Ok::<_, MetalError>(commit_command_buffer(&queue, command_buffer))
            })
        };
        let command = if slices == 1 {
            PendingFill::new(submit(0, u64::from(params.e_out_length))?)
        } else {
            let step = params.e_out_length.div_ceil(slices);
            for first_block in (0..params.e_out_length).step_by(step as usize) {
                let blocks = step.min(params.e_out_length - first_block);
                let mut pending = PendingFill::new(submit(first_block, u64::from(blocks))?);
                pending.wait_and_validate()?;
            }
            PendingFill::none()
        };
        Ok(PendingInstructionRaGroupMessages {
            command,
            context: self.clone(),
            partials: Some(partials),
            active_blocks,
            total_blocks,
            suffix_group_eval,
            weighted_suffix_outer_sum,
        })
    }

    pub(crate) fn prepare_instruction_ra_storage(
        &self,
        rows: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: InstructionRaSequenceConfig,
        mut spare: Option<&mut SpareFieldBuffers>,
    ) -> Result<InstructionRaSequenceStorage, MetalError> {
        if rows < 2 * INSTRUCTION_RA_MATERIALIZE_WIDTH || !rows.is_power_of_two() {
            return Err(MetalError::InvalidInstructionRaRows(rows));
        }
        let covered = e_in_capacity
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(rows))?;
        if e_in_capacity == 0 || e_out_capacity == 0 || covered != rows / 2 {
            return Err(MetalError::InstructionRaWeightShape {
                expected: rows / 2,
                covered,
            });
        }

        let compile_checked = |name: &'static str| -> Result<ComputePipelineState, MetalError> {
            let p = self.compile_named_pipeline(name)?;
            let limits = Self::limits(&p);
            if limits.thread_execution_width != SIMD_WIDTH {
                return Err(MetalError::UnsupportedInstructionRaExecutionWidth {
                    pipeline: name,
                    expected: SIMD_WIDTH,
                    got: limits.thread_execution_width,
                });
            }
            Ok(p)
        };
        let pipelines = Pipelines {
            width_2: compile_checked(MESSAGE_WIDTH_2_PIPELINE)?,
            width_4: compile_checked(MESSAGE_WIDTH_4_PIPELINE)?,
            width_8: compile_checked(MESSAGE_WIDTH_8_PIPELINE)?,
            materialize: compile_checked(MATERIALIZE_WIDTH_16_PIPELINE)?,
            dense_transition: compile_checked(DENSE_TRANSITION_PIPELINE)?,
            reduce: compile_checked(REDUCE_PIPELINE)?,
        };
        let message_limits = Self::limits(&pipelines.width_2);
        let materialize_limits = Self::limits(&pipelines.materialize);
        let reduction_limits = Self::limits(&pipelines.reduce);
        let dense_limits = Self::limits(&pipelines.dense_transition);
        let message_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config.message_threads_per_threadgroup,
            message_limits,
        )?;
        let materialize_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config.materialize_threads_per_threadgroup,
            materialize_limits,
        )?;
        let dense_threads_per_threadgroup = Self::resolve_threadgroup_width(
            Some(DEFAULT_DENSE_THREADS.min(dense_limits.max_total_threads_per_threadgroup)),
            dense_limits,
        )?;

        let branch_capacity = FACTORS * PAD_BR16_STRIDE;
        let row_pairs_capacity = FACTORS * 2 * PAD_PAIR_STRIDE;
        let dense_capacity = FACTORS
            .checked_mul(rows / INSTRUCTION_RA_MATERIALIZE_WIDTH)
            .ok_or(MetalError::InputTooLong(rows))?;
        let partial_capacity = SAMPLES
            .checked_mul(e_out_capacity)
            .ok_or(MetalError::InputTooLong(e_out_capacity))?;
        // A spare may be longer than asked for; the kernels index by logical capacities.
        let mut dense = |elements: usize| -> Result<(SpareBuffer, u64, bool), MetalError> {
            let bytes = byte_length::<Fp128>(elements)?;
            match spare.as_mut().and_then(|spare| spare.take_fitting(bytes)) {
                Some(buffer) => Ok((buffer, bytes, true)),
                None => Ok((
                    SpareBuffer::unowned(new_buffer(self, elements)?),
                    bytes,
                    false,
                )),
            }
        };
        let (dense_a, dense_a_bytes, dense_a_reused) = dense(dense_capacity)?;
        let (dense_b, dense_b_bytes, dense_b_reused) = dense(dense_capacity / 2)?;
        Ok(InstructionRaSequenceStorage {
            context: self.clone(),
            pipelines,
            reduction_limits,
            buffers: Buffers {
                branches: new_buffer(self, branch_capacity)?,
                row_pairs: new_buffer(self, row_pairs_capacity)?,
                dense_a,
                dense_b,
                e_in: new_buffer(self, e_in_capacity)?,
                e_out: new_buffer(self, e_out_capacity)?,
                partial_a: new_buffer(self, partial_capacity)?,
                partial_b: new_buffer(self, partial_capacity)?,
            },
            rows,
            e_in_capacity,
            e_out_capacity,
            message_threads_per_threadgroup,
            materialize_threads_per_threadgroup,
            dense_threads_per_threadgroup,
            dense_a_bytes,
            dense_b_bytes,
            dense_a_reused,
            dense_b_reused,
            config,
            prefault: PendingFill::none(),
        })
    }
}

impl InstructionRaSequenceStorage {
    /// Touches both logical prefixes when both buffers are reused; otherwise write-faults only fresh buffers.
    pub(crate) fn prefault(&mut self) -> Result<(), MetalError> {
        let a = self.buffers.dense_a.buffer();
        let b = self.buffers.dense_b.buffer();
        self.prefault = if self.dense_a_reused && self.dense_b_reused {
            self.context.begin_touch_pages_pair_on_fill_queue(
                a,
                self.dense_a_bytes,
                b,
                self.dense_b_bytes,
            )?
        } else {
            self.context.begin_fault_pages_pair_on_fill_queue(
                a,
                if self.dense_a_reused {
                    0
                } else {
                    self.dense_a_bytes
                },
                b,
                if self.dense_b_reused {
                    0
                } else {
                    self.dense_b_bytes
                },
            )?
        };
        Ok(())
    }

    pub(crate) fn matches(
        &self,
        context: &SolinasMetal,
        rows: usize,
        e_in_capacity: usize,
        e_out_capacity: usize,
        config: InstructionRaSequenceConfig,
    ) -> bool {
        self.context.device_registry_id() == context.device_registry_id()
            && self.rows == rows
            && self.e_in_capacity == e_in_capacity
            && self.e_out_capacity == e_out_capacity
            && self.config == config
    }

    pub(crate) fn attach(
        mut self,
        lookups: InstructionRaLookupWords,
        chunk_tables: &[AkitaField],
    ) -> Result<InstructionRaSequence, MetalError> {
        if self.prefault.is_some() {
            let _span =
                tracing::info_span!("MetalInstructionRaVirtualization::prefault_wait").entered();
            self.prefault.wait_and_validate()?;
        }
        if lookups.len() != self.rows {
            return Err(MetalError::InvalidInstructionRaState(
                "lookup words do not match the preallocated sequence",
            ));
        }
        if chunk_tables.len() != FACTORS * BINS {
            return Err(MetalError::InstructionRaStorageLength {
                expected: FACTORS * BINS,
                got: chunk_tables.len(),
            });
        }
        validate_lookups(&self.context, &lookups)?;
        let prefix_rows = lookups.prefix_rows;
        let pad_factors = pad_factor_values(chunk_tables, lookups.pad_lookup);
        let pad_sum = pad_factors
            .as_chunks::<4>()
            .0
            .iter()
            .map(|group| group[0] * group[1] * group[2] * group[3])
            .sum();

        Ok(InstructionRaSequence {
            context: self.context,
            lookups: Some(lookups),
            pipelines: self.pipelines,
            reduction_limits: self.reduction_limits,
            buffers: self.buffers,
            rows: self.rows,
            prefix_rows,
            pad_factors,
            pad_sum,
            e_in_capacity: self.e_in_capacity,
            e_out_capacity: self.e_out_capacity,
            message_threads_per_threadgroup: self.message_threads_per_threadgroup,
            materialize_threads_per_threadgroup: self.materialize_threads_per_threadgroup,
            dense_threads_per_threadgroup: self.dense_threads_per_threadgroup,
            branch_width: 1,
            host_branches: Some(chunk_tables.to_vec()),
            host_partial_reduce_threshold: HOST_PARTIAL_REDUCE_THRESHOLD,
            dense: false,
            dense_in_a: true,
            dense_elements: 0,
            dense_active_elements: 0,
        })
    }
}

#[cfg(feature = "allocative")]
fn device_storage_bytes(buffers: &Buffers) -> usize {
    [
        &buffers.branches,
        &buffers.row_pairs,
        buffers.dense_a.buffer(),
        buffers.dense_b.buffer(),
        &buffers.e_in,
        &buffers.e_out,
        &buffers.partial_a,
        &buffers.partial_b,
    ]
    .into_iter()
    .fold(0usize, |bytes, buffer| {
        bytes.saturating_add(buffer.length() as usize)
    })
}

impl InstructionRaSequence {
    pub fn message(
        &mut self,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        if self.dense || self.branch_width != 1 {
            return Err(MetalError::InvalidInstructionRaState(
                "round-zero message requires an unbound lazy sequence",
            ));
        }
        let lookups = self
            .lookups
            .as_ref()
            .ok_or(MetalError::InvalidInstructionRaState(
                "the lookup words are missing",
            ))?;
        let chunk_tables =
            self.host_branches
                .as_deref()
                .ok_or(MetalError::InvalidInstructionRaState(
                    "host branch tables are missing",
                ))?;
        let groups = self
            .context
            .begin_instruction_ra_group_messages(
                lookups,
                chunk_tables,
                e_in,
                e_out,
                InstructionRaGroupDispatch::Single,
            )?
            .finish(None)?;
        let mut total = [AkitaField::zero(); SAMPLES];
        for g in groups {
            for s in 0..SAMPLES {
                total[s] += g[s];
            }
        }
        Ok(total)
    }

    pub fn bind_and_message(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        if self.dense {
            self.execute_dense(challenge, e_in, e_out)
        } else {
            self.execute_lazy(challenge, e_in, e_out)
        }
    }

    pub fn read_current_tables(&self, output: &mut [AkitaField]) -> Result<(), MetalError> {
        if !self.dense {
            return Err(MetalError::InvalidInstructionRaState(
                "lazy tables cannot be read as dense tables",
            ));
        }
        let elements = FACTORS * self.dense_elements;
        if output.len() != elements {
            return Err(MetalError::InstructionRaStorageLength {
                expected: elements,
                got: output.len(),
            });
        }
        let active = self.dense_active_elements.min(self.dense_elements);
        if active == 0 {
            for (dst, &pad) in output
                .chunks_exact_mut(self.dense_elements)
                .zip(&self.pad_factors)
            {
                dst.fill(pad);
            }
            return Ok(());
        }
        let values = self.dense_source_buffer().contents().cast::<Fp128>();
        for (factor, (dst_factor, &pad)) in output
            .chunks_exact_mut(self.dense_elements)
            .zip(&self.pad_factors)
            .enumerate()
        {
            // SAFETY: the buffer holds `FACTORS * dense_elements` slots. The
            // completed dispatch initialized at least `active` slots per factor.
            let src_factor =
                unsafe { slice::from_raw_parts(values.add(factor * self.dense_elements), active) };
            self.context
                .validate_inputs("instruction RA dense tables", src_factor)?;
            for (out, value) in dst_factor[..active].iter_mut().zip(src_factor) {
                *out = value.into_jolt_field();
            }
            dst_factor[active..].fill(pad);
        }
        Ok(())
    }

    pub const fn current_elements(&self) -> usize {
        if self.dense {
            self.dense_elements
        } else {
            self.rows / self.branch_width
        }
    }

    copy_field_getters! { pub, {
        is_dense => dense: bool,
    }}

    fn pad_dense_source_boundary(&self, from: usize, to: usize) {
        let values = self
            .dense_source_buffer()
            .contents()
            .cast::<MaybeUninit<Fp128>>();
        for (factor, pad) in self.pad_factors.iter().enumerate() {
            // SAFETY: validated weights keep `from..to` inside each factor's
            // stride, and the previous command has completed.
            let boundary = unsafe {
                slice::from_raw_parts_mut(
                    values.add(factor * self.dense_elements + from),
                    to - from,
                )
            };
            boundary.fill(MaybeUninit::new(Fp128::from_jolt_field(pad)));
        }
    }

    fn suffix_contrib(
        &self,
        active_blocks: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> AkitaField {
        if active_blocks < e_out.len() {
            let e_in_sum: AkitaField = e_in.iter().copied().sum();
            let e_out_suffix: AkitaField = e_out[active_blocks..].iter().copied().sum();
            e_in_sum * e_out_suffix * self.pad_sum
        } else {
            AkitaField::zero()
        }
    }

    fn dispatch_and_finish(
        &mut self,
        dispatch_groups: usize,
        threads: usize,
        suffix_contrib: AkitaField,
        encode: impl FnOnce(&ComputeCommandEncoderRef) -> Result<(), MetalError>,
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        let queue = self.context.queue.clone();
        let command_buffer = create_command_buffer(&queue)?;
        let (final_in_a, partial_count) = autoreleasepool(|| {
            let encoder = &create_compute_encoder(&command_buffer)?;
            encode(encoder)?;
            Self::encode_message_dispatch(encoder, dispatch_groups, threads);
            let (final_in_a, partial_count) =
                if dispatch_groups <= self.host_partial_reduce_threshold {
                    (true, dispatch_groups)
                } else {
                    (
                        encode_column_reductions(
                            encoder,
                            &self.pipelines.reduce,
                            &self.buffers.partial_a,
                            &self.buffers.partial_b,
                            dispatch_groups,
                            SAMPLES,
                            self.reduction_limits.thread_execution_width,
                        )?,
                        1,
                    )
                };
            encoder.end_encoding();
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<(bool, usize), MetalError>((final_in_a, partial_count))
        })?;
        let mut message = self.finish_command(&command_buffer, final_in_a, partial_count)?;
        for slot in &mut message[..3] {
            *slot += suffix_contrib;
        }
        Ok(message)
    }

    fn execute_lazy(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        if self.dense {
            return Err(MetalError::InvalidInstructionRaState(
                "the lazy prefix has already materialized",
            ));
        }
        let next_width = self.branch_width * 2;
        if next_width > INSTRUCTION_RA_MATERIALIZE_WIDTH {
            return Err(MetalError::InvalidInstructionRaState(
                "branch width exceeds the materialization point",
            ));
        }
        let source_elements = self.rows / next_width;
        self.validate_weights(source_elements / 2, e_in, e_out)?;
        let materialize = next_width == INSTRUCTION_RA_MATERIALIZE_WIDTH;
        let block_rows = 2 * next_width * e_in.len();
        let active_blocks = self.prefix_rows.div_ceil(block_rows).min(e_out.len());
        let suffix_contrib = self.suffix_contrib(active_blocks, e_in, e_out);
        if active_blocks == 0 {
            self.branch_width = next_width;
            if materialize {
                self.dense = true;
                self.dense_in_a = true;
                self.dense_elements = source_elements;
                self.dense_active_elements = 0;
                self.host_branches = None;
                let _ = self.lookups.take();
            }
            return Ok([
                suffix_contrib,
                suffix_contrib,
                suffix_contrib,
                AkitaField::zero(),
            ]);
        }

        self.write_weights(e_in, &e_out[..active_blocks])?;
        let lookup_buf = self
            .lookups
            .as_ref()
            .ok_or(MetalError::InvalidInstructionRaState(
                "the lookup words are missing",
            ))?
            .buffer
            .clone();
        let lookup_rows = to_u32(self.rows)?;
        let active_blocks_u32 = to_u32(active_blocks)?;
        let message_params = MessageParams {
            e_in_length: to_u32(e_in.len())?,
            e_out_length: active_blocks_u32,
            lookup_rows,
            x_out_base: 0,
        };
        let materialize_params = MaterializeParams {
            source_elements: to_u32(source_elements)?,
            e_in_length: message_params.e_in_length,
            e_out_length: active_blocks_u32,
            lookup_rows,
        };
        let prev = self
            .host_branches
            .as_deref()
            .ok_or(MetalError::InvalidInstructionRaState(
                "host branch tables are missing",
            ))?;
        let next_host_branches =
            self.update_host_branches_and_pairs(prev, challenge, next_width, materialize)?;
        let tables = if !materialize && matches!(next_width, 2 | 4) {
            self.buffers.row_pairs.clone()
        } else {
            self.buffers.branches.clone()
        };
        let pipeline = if materialize {
            self.pipelines.materialize.clone()
        } else {
            self.message_pipeline(next_width)?.clone()
        };
        let max_threads = if materialize {
            self.materialize_threads_per_threadgroup
        } else if next_width == 8 {
            self.message_threads_per_threadgroup.min(W8_MESSAGE_THREADS)
        } else {
            self.message_threads_per_threadgroup
        };
        let threads = e_in.len().saturating_mul(2).clamp(SIMD_WIDTH, max_threads);
        let dense_a = self.buffers.dense_a.buffer().clone();
        let e_in_buf = self.buffers.e_in.clone();
        let e_out_buf = self.buffers.e_out.clone();
        let partial_a = self.buffers.partial_a.clone();
        let message =
            self.dispatch_and_finish(active_blocks, threads, suffix_contrib, |encoder| {
                encoder.set_compute_pipeline_state(&pipeline);
                encoder.set_buffer(0, Some(&lookup_buf), 0);
                encoder.set_buffer(2, Some(&tables), 0);
                if materialize {
                    encoder.set_buffer(3, Some(&dense_a), 0);
                    encoder.set_buffer(4, Some(&e_in_buf), 0);
                    encoder.set_buffer(5, Some(&e_out_buf), 0);
                    encoder.set_buffer(6, Some(&partial_a), 0);
                    set_inline_bytes(encoder, 7, &materialize_params);
                } else {
                    encoder.set_buffer(3, Some(&e_in_buf), 0);
                    encoder.set_buffer(4, Some(&e_out_buf), 0);
                    encoder.set_buffer(5, Some(&partial_a), 0);
                    set_inline_bytes(encoder, 6, &message_params);
                }
                Ok(())
            })?;
        self.branch_width = next_width;
        if materialize {
            self.dense = true;
            self.dense_in_a = true;
            self.dense_elements = source_elements;
            self.dense_active_elements = active_blocks * 2 * e_in.len();
            self.host_branches = None;
            let _ = self.lookups.take();
        } else {
            self.host_branches = Some(next_host_branches);
        }
        Ok(message)
    }

    fn execute_dense(
        &mut self,
        challenge: AkitaField,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        if !self.dense || self.dense_elements < 4 {
            return Err(MetalError::InvalidInstructionRaState(
                "dense transition needs at least four elements per factor",
            ));
        }
        self.validate_weights(self.dense_elements / 4, e_in, e_out)?;
        let block_src = 4 * e_in.len();
        let active_blocks = self
            .dense_active_elements
            .div_ceil(block_src)
            .min(e_out.len());
        let suffix_contrib = self.suffix_contrib(active_blocks, e_in, e_out);
        if active_blocks == 0 {
            self.dense_elements /= 2;
            self.dense_in_a = !self.dense_in_a;
            self.dense_active_elements = 0;
            return Ok([
                suffix_contrib,
                suffix_contrib,
                suffix_contrib,
                AkitaField::zero(),
            ]);
        }
        let needed_src = active_blocks * block_src;
        if needed_src > self.dense_active_elements {
            self.pad_dense_source_boundary(self.dense_active_elements, needed_src);
        }

        self.write_weights(e_in, &e_out[..active_blocks])?;
        let params = MaterializeParams {
            source_elements: to_u32(self.dense_elements)?,
            e_in_length: to_u32(e_in.len())?,
            e_out_length: to_u32(active_blocks)?,
            lookup_rows: 0,
        };
        let (dispatch_groups, dense_threads) = if e_in.len() < SIMD_WIDTH / 2 {
            let threads = self.dense_threads_per_threadgroup;
            ((active_blocks * e_in.len()).div_ceil(threads / 2), threads)
        } else {
            (
                active_blocks,
                e_in.len()
                    .saturating_mul(2)
                    .clamp(SIMD_WIDTH, self.dense_threads_per_threadgroup),
            )
        };
        let pipeline = self.pipelines.dense_transition.clone();
        let src = self.dense_source_buffer().clone();
        let dst = self.dense_destination_buffer().clone();
        let e_in_buf = self.buffers.e_in.clone();
        let e_out_buf = self.buffers.e_out.clone();
        let partial_a = self.buffers.partial_a.clone();
        let challenge_fp = Fp128::from_jolt_field(&challenge);
        let message =
            self.dispatch_and_finish(dispatch_groups, dense_threads, suffix_contrib, |encoder| {
                encoder.set_compute_pipeline_state(&pipeline);
                encoder.set_buffer(0, Some(&src), 0);
                encoder.set_buffer(1, Some(&dst), 0);
                encoder.set_buffer(2, Some(&e_in_buf), 0);
                encoder.set_buffer(3, Some(&e_out_buf), 0);
                encoder.set_buffer(4, Some(&partial_a), 0);
                set_inline_bytes(encoder, 5, &challenge_fp);
                set_inline_bytes(encoder, 6, &params);
                Ok(())
            })?;
        self.dense_elements /= 2;
        self.dense_in_a = !self.dense_in_a;
        self.dense_active_elements = active_blocks * 2 * e_in.len();
        Ok(message)
    }

    fn validate_weights(
        &self,
        expected: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Result<(), MetalError> {
        let covered = e_in
            .len()
            .checked_mul(e_out.len())
            .ok_or(MetalError::InputTooLong(expected))?;
        if e_in.is_empty()
            || e_out.is_empty()
            || e_in.len() > self.e_in_capacity
            || e_out.len() > self.e_out_capacity
            || covered != expected
        {
            return Err(MetalError::InstructionRaWeightShape { expected, covered });
        }
        Ok(())
    }

    fn write_weights(&self, e_in: &[AkitaField], e_out: &[AkitaField]) -> Result<(), MetalError> {
        write_fields(&self.buffers.e_in, self.e_in_capacity, e_in)?;
        write_fields(&self.buffers.e_out, self.e_out_capacity, e_out)
    }

    fn message_pipeline(&self, width: usize) -> Result<&ComputePipelineState, MetalError> {
        match width {
            2 => Ok(&self.pipelines.width_2),
            4 => Ok(&self.pipelines.width_4),
            8 => Ok(&self.pipelines.width_8),
            _ => Err(MetalError::InvalidInstructionRaState(
                "no lazy message pipeline for this branch width",
            )),
        }
    }

    fn encode_message_dispatch(
        encoder: &ComputeCommandEncoderRef,
        groups: usize,
        threads_per_threadgroup: usize,
    ) {
        let simdgroups = threads_per_threadgroup / SIMD_WIDTH;
        encoder
            .set_threadgroup_memory_length(0, (SAMPLES * simdgroups * size_of::<Fp128>()) as u64);
        encoder.dispatch_thread_groups(
            MTLSize {
                width: groups as u64,
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: threads_per_threadgroup as u64,
                height: 1,
                depth: 1,
            },
        );
    }

    fn update_host_branches_and_pairs(
        &self,
        prev: &[AkitaField],
        challenge: AkitaField,
        next_width: usize,
        materialize: bool,
    ) -> Result<Vec<AkitaField>, MetalError> {
        let prev_per_factor = self.branch_width * BINS;
        let next_per_factor = next_width * BINS;
        let expected_prev = FACTORS * prev_per_factor;
        if prev.len() != expected_prev {
            return Err(MetalError::InstructionRaStorageLength {
                expected: expected_prev,
                got: prev.len(),
            });
        }
        let one_minus_r = AkitaField::one() - challenge;
        let mut next = vec![AkitaField::zero(); FACTORS * next_per_factor];
        for (src, dst) in prev
            .chunks_exact(prev_per_factor)
            .zip(next.chunks_exact_mut(next_per_factor))
        {
            let (lo_dst, hi_dst) = dst.split_at_mut(prev_per_factor);
            for ((&v, lo), hi) in src.iter().zip(lo_dst.iter_mut()).zip(hi_dst.iter_mut()) {
                *lo = one_minus_r * v;
                *hi = challenge * v;
            }
        }
        let use_pairs = !materialize && matches!(next_width, 2 | 4);
        let (buf, required) = if use_pairs {
            (
                &self.buffers.row_pairs,
                FACTORS * (next_width / 2) * PAD_PAIR_STRIDE,
            )
        } else {
            let stride = if next_width == 8 {
                PAD_BR8_STRIDE
            } else {
                PAD_BR16_STRIDE
            };
            (&self.buffers.branches, FACTORS * stride)
        };
        let capacity = (buf.length() as usize) / size_of::<Fp128>();
        if required > capacity {
            return Err(MetalError::InstructionRaStorageLength {
                expected: required,
                got: capacity,
            });
        }
        // SAFETY: `buf` is a shared buffer with at least `required` `Fp128`
        // slots and no GPU command accesses it before encoding.
        let out = unsafe { slice::from_raw_parts_mut(buf.contents().cast::<Fp128>(), required) };
        if use_pairs {
            for (table_out, pair_src) in out
                .as_chunks_mut::<PAD_PAIR_STRIDE>()
                .0
                .iter_mut()
                .zip(next.as_chunks::<{ 2 * BINS }>().0.iter())
            {
                let (first_row, second_row) = pair_src.split_at(BINS);
                for (a, &va) in first_row.iter().enumerate() {
                    let row_out = &mut table_out[a * BINS..(a + 1) * BINS];
                    for (dst, &vb) in row_out.iter_mut().zip(second_row) {
                        *dst = Fp128::from_jolt_field(&(va + vb));
                    }
                }
            }
        } else {
            let dest_stride = required / FACTORS;
            for (dst_factor, src_factor) in out
                .chunks_exact_mut(dest_stride)
                .zip(next.chunks_exact(next_per_factor))
            {
                for (dst, val) in dst_factor[..next_per_factor].iter_mut().zip(src_factor) {
                    *dst = Fp128::from_jolt_field(val);
                }
            }
        }
        Ok(next)
    }

    fn finish_command(
        &mut self,
        command_buffer: &CommandBufferRef,
        final_in_a: bool,
        partial_count: usize,
    ) -> Result<[AkitaField; SAMPLES], MetalError> {
        validate_completed_command(command_buffer)?;
        let buffer = if final_in_a {
            &self.buffers.partial_a
        } else {
            &self.buffers.partial_b
        };
        let total = SAMPLES
            .checked_mul(partial_count)
            .ok_or(MetalError::InputTooLong(partial_count))?;
        let capacity = (buffer.length() as usize) / size_of::<Fp128>();
        if total > capacity {
            return Err(MetalError::InstructionRaStorageLength {
                expected: total,
                got: capacity,
            });
        }
        // SAFETY: the completed command wrote `SAMPLES * partial_count`
        // sample-major partials at the front of the selected shared buffer.
        let values = unsafe { slice::from_raw_parts(buffer.contents().cast::<Fp128>(), total) };
        self.context
            .validate_inputs("instruction RA lazy message", values)?;
        Ok(std::array::from_fn(|sample| {
            let mut sum = <AkitaField as WithAccumulator>::Accumulator::default();
            for value in &values[sample * partial_count..(sample + 1) * partial_count] {
                sum.add(value.into_jolt_field());
            }
            sum.reduce()
        }))
    }

    fn dense_source_buffer(&self) -> &Buffer {
        if self.dense_in_a {
            &self.buffers.dense_a
        } else {
            &self.buffers.dense_b
        }
    }

    fn dense_destination_buffer(&self) -> &Buffer {
        if self.dense_in_a {
            &self.buffers.dense_b
        } else {
            &self.buffers.dense_a
        }
    }
}

fn pad_factor_values(chunk_tables: &[AkitaField], pad_lookup: u128) -> Vec<AkitaField> {
    let mask = BINS - 1;
    (0..FACTORS)
        .map(|factor| {
            let shift = (FACTORS - 1 - factor) * CHUNK_BITS;
            let bin = ((pad_lookup >> shift) as usize) & mask;
            chunk_tables[factor * BINS + bin]
        })
        .collect()
}

fn validate_lookups(
    context: &SolinasMetal,
    lookups: &InstructionRaLookupWords,
) -> Result<(), MetalError> {
    let expected = byte_length::<[u64; 2]>(lookups.rows)?;
    if lookups.buffer.length() < expected {
        return Err(MetalError::InstructionRaPlaneLength {
            name: "lookup-word",
            expected,
            got: lookups.buffer.length(),
        });
    }
    let expected = context.device.registry_id();
    let got = lookups.device_registry_id;
    if got != expected {
        return Err(MetalError::InstructionRaPlaneDevice { expected, got });
    }
    Ok(())
}

fn new_buffer(context: &SolinasMetal, elements: usize) -> Result<Buffer, MetalError> {
    let bytes = byte_length::<Fp128>(elements)?;
    context.validate_buffer_length(bytes)?;
    allocate_buffer(
        &context.device,
        bytes,
        MTLResourceOptions::StorageModeShared,
    )
}

fn write_fields(buffer: &Buffer, capacity: usize, values: &[AkitaField]) -> Result<(), MetalError> {
    if values.len() > capacity {
        return Err(MetalError::InstructionRaStorageLength {
            expected: capacity,
            got: values.len(),
        });
    }
    // SAFETY: the shared buffer has `capacity` fields and has no active GPU readers.
    let output = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), capacity) };
    for (output, value) in output.iter_mut().zip(values) {
        *output = Fp128::from_jolt_field(value);
    }
    Ok(())
}

const _: () = assert!(size_of::<MessageParams>() == 16);
const _: () = assert!(size_of::<MaterializeParams>() == 16);

#[cfg(test)]
#[expect(clippy::expect_used, reason = "test setup fails loudly")]
mod tests {
    use jolt_field::Ring as _;
    use jolt_witness::witnesses::FusedInc;
    use metal::foreign_types::ForeignType as _;

    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;

    fn weight_capacities(rows: usize) -> (usize, usize) {
        let e_out = 1usize << (rows.ilog2() / 2);
        ((rows / 2) / e_out, e_out)
    }

    fn cpu_eval_groups(
        tables: &[Vec<AkitaField>],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
    ) -> Vec<[AkitaField; SAMPLES]> {
        let mut out = vec![[AkitaField::zero(); SAMPLES]; GROUPS];
        for (x_out, &w_out) in e_out.iter().enumerate() {
            for (x_in, &w_in) in e_in.iter().enumerate() {
                let pair = x_out * e_in.len() + x_in;
                let w = w_out * w_in;
                for (g, dst) in out.iter_mut().enumerate() {
                    let mut acc = [AkitaField::one(); SAMPLES];
                    for f in 0..4 {
                        let (lo, hi) =
                            (tables[g * 4 + f][2 * pair], tables[g * 4 + f][2 * pair + 1]);
                        let step = hi - lo;
                        acc[0] *= hi;
                        acc[1] *= hi + step;
                        acc[2] *= hi + step + step;
                        acc[3] *= step;
                    }
                    for s in 0..SAMPLES {
                        dst[s] += w * acc[s];
                    }
                }
            }
        }
        out
    }

    fn upload_test_lookups(context: &SolinasMetal, lookups: &[u128]) -> InstructionRaLookupWords {
        let rows = lookups.len();
        let buf = allocate_buffer(
            &context.device,
            byte_length::<[u64; 2]>(rows).expect("lookup bytes"),
            MTLResourceOptions::StorageModeShared,
        )
        .expect("allocate lookup words");
        // SAFETY: freshly allocated shared buffer of `2 * rows` u64 words.
        let words = unsafe { slice::from_raw_parts_mut(buf.contents().cast::<u64>(), 2 * rows) };
        for (i, &v) in lookups.iter().enumerate() {
            words[i] = v as u64;
            words[rows + i] = (v >> 64) as u64;
        }
        InstructionRaLookupWords::from_buffer(buf, rows, context.device_registry_id())
    }

    fn verify_full_sequence_against_cpu(
        context: &SolinasMetal,
        lookups: &[u128],
        lookup_words: InstructionRaLookupWords,
        chunk_tables: &[AkitaField],
        force_gpu_reduce: bool,
        spare: Option<&mut SpareFieldBuffers>,
    ) {
        let rows = lookups.len();
        let (e_in_cap, e_out_cap) = weight_capacities(rows);
        let mut storage = context
            .prepare_instruction_ra_storage(
                rows,
                e_in_cap,
                e_out_cap,
                InstructionRaSequenceConfig::default(),
                spare,
            )
            .expect("prepare storage");
        storage.prefault().expect("prefault");
        let mut seq = storage
            .attach(lookup_words.clone(), chunk_tables)
            .expect("attach");
        if force_gpu_reduce {
            seq.host_partial_reduce_threshold = 0;
        }
        let mask = (1u128 << CHUNK_BITS) - 1;
        let mut cpu: Vec<Vec<AkitaField>> = (0..FACTORS)
            .map(|f| {
                let sh = (FACTORS - 1 - f) * CHUNK_BITS;
                let t = &chunk_tables[f * BINS..(f + 1) * BINS];
                lookups
                    .iter()
                    .map(|&l| t[((l >> sh) & mask) as usize])
                    .collect()
            })
            .collect();
        let mut cur_e_in: Vec<_> = (0..e_in_cap)
            .map(|i| AkitaField::from_u64(i as u64 * 7 + 3))
            .collect();
        let mut cur_e_out: Vec<_> = (0..e_out_cap)
            .map(|i| AkitaField::from_u64(i as u64 * 11 + 5))
            .collect();
        let expected_groups = cpu_eval_groups(&cpu, &cur_e_in, &cur_e_out);

        let single = context
            .begin_instruction_ra_group_messages(
                &lookup_words,
                chunk_tables,
                &cur_e_in,
                &cur_e_out,
                InstructionRaGroupDispatch::Single,
            )
            .expect("single")
            .finish(None)
            .expect("finish single");
        assert_eq!(single, expected_groups);

        let pair_tables = context
            .instruction_ra_pair_tables(chunk_tables)
            .expect("pair tables");
        let unit_outer = vec![AkitaField::one(); cur_e_out.len()];
        let paced = context
            .begin_instruction_ra_group_messages(
                &lookup_words,
                chunk_tables,
                &cur_e_in,
                &unit_outer,
                InstructionRaGroupDispatch::Paced { pair_tables },
            )
            .expect("paced")
            .finish(Some(&cur_e_out))
            .expect("finish paced");
        assert_eq!(paced, expected_groups);

        for round in 0usize.. {
            let actual = if round == 0 {
                seq.message(&cur_e_in, &cur_e_out).expect("r0")
            } else {
                let r = AkitaField::from_u64(round as u64 * 37 + 19);
                let one_minus_r = AkitaField::one() - r;
                for factor in &mut cpu {
                    *factor = factor
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| one_minus_r * p[0] + r * p[1])
                        .collect();
                }
                seq.bind_and_message(r, &cur_e_in, &cur_e_out)
                    .expect("bind")
            };
            let expected = cpu_eval_groups(&cpu, &cur_e_in, &cur_e_out)
                .into_iter()
                .fold([AkitaField::zero(); SAMPLES], |mut acc, g| {
                    for s in 0..SAMPLES {
                        acc[s] += g[s];
                    }
                    acc
                });
            assert_eq!(actual, expected, "round {round} mismatch");
            if round > 0 && seq.current_elements() <= 4 {
                break;
            }
            if cur_e_out.len() > 1 {
                cur_e_out.truncate(cur_e_out.len() / 2);
            } else {
                cur_e_in.truncate(cur_e_in.len() / 2);
            }
        }
        assert!(seq.is_dense());
        let mut gpu_dense = vec![AkitaField::zero(); FACTORS * seq.current_elements()];
        seq.read_current_tables(&mut gpu_dense).expect("read dense");
        assert_eq!(gpu_dense, cpu.into_iter().flatten().collect::<Vec<_>>());
    }

    #[test]
    fn sequence_oracle_covers_zero_groups_borrow_suffix_and_gpu_reduce() {
        let context = SolinasMetal::for_akita().expect("Metal context");
        let p_minus_1 = AkitaField::zero() - AkitaField::one();
        let mut chunk_tables: Vec<_> = (0..FACTORS * BINS)
            .map(|i| {
                if i % 7 == 0 {
                    AkitaField::zero()
                } else if i % 11 == 0 {
                    p_minus_1
                } else {
                    AkitaField::from_u64(i as u64 * 23 + 1)
                }
            })
            .collect();
        chunk_tables[0] = AkitaField::zero();
        let pad_lookup = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210u128;
        let rows = 1024usize;
        for (prefix_rows, force_gpu_reduce) in [(0, false), (17, false), (613, true), (rows, true)]
        {
            let lookups: Vec<u128> = (0..rows)
                .map(|i| {
                    if i >= prefix_rows {
                        pad_lookup
                    } else if i % 16 < 4 {
                        0
                    } else if i % 16 < 8 {
                        0x1111_2222_3333_4444_5555_6666_7777_8888u128
                    } else {
                        ((i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15) << 64)
                            | (i as u128).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                    }
                })
                .collect();
            let words =
                upload_test_lookups(&context, &lookups).with_suffix(prefix_rows, pad_lookup);
            verify_full_sequence_against_cpu(
                &context,
                &lookups,
                words,
                &chunk_tables,
                force_gpu_reduce,
                None,
            );
        }
    }

    #[test]
    fn spare_storage_prefault_touches_dirty_oversized_buffers_and_propagates_fault() {
        let context = SolinasMetal::for_akita().expect("Metal context");
        let rows = 8192usize;
        let (e_in_cap, e_out_cap) = weight_capacities(rows);
        let dense_a_bytes =
            byte_length::<Fp128>(FACTORS * (rows / INSTRUCTION_RA_MATERIALIZE_WIDTH))
                .expect("dense_a");
        let dense_b_bytes = dense_a_bytes / 2;
        let extra = 65536u64;
        let make_dirty = |len: u64| {
            let buf = allocate_buffer(&context.device, len, MTLResourceOptions::StorageModeShared)
                .expect("allocate dirty spare buffer");
            // SAFETY: freshly allocated shared buffer of `len` bytes.
            unsafe { slice::from_raw_parts_mut(buf.contents().cast::<u8>(), len as usize) }
                .fill(0xA5);
            SpareBuffer::unowned(buf)
        };
        let (spare_a, spare_b) = (
            make_dirty(dense_a_bytes + extra),
            make_dirty(dense_b_bytes + extra),
        );
        let (check_a, check_b) = (spare_a.buffer().clone(), spare_b.buffer().clone());
        let mut spares = SpareFieldBuffers::new(vec![spare_a, spare_b]);
        let pad_lookup = 0xa5a5_5a5a_1234_5678_9abc_def0_0fed_cba9u128;
        let lookups: Vec<u128> = (0..rows)
            .map(|i| {
                if i < 777 {
                    (i as u128).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                } else {
                    pad_lookup
                }
            })
            .collect();
        let chunk_tables: Vec<_> = (0..FACTORS * BINS)
            .map(|i| AkitaField::from_u64(i as u64 * 13 + 7))
            .collect();
        let words = upload_test_lookups(&context, &lookups).with_suffix(777, pad_lookup);
        verify_full_sequence_against_cpu(
            &context,
            &lookups,
            words.clone(),
            &chunk_tables,
            false,
            Some(&mut spares),
        );
        for (buf, logical) in [(&check_a, dense_a_bytes), (&check_b, dense_b_bytes)] {
            // SAFETY: buffer is resident and `attach` already waited for `prefault`.
            let tail = unsafe {
                slice::from_raw_parts(
                    buf.contents().cast::<u8>().add(logical as usize),
                    extra as usize,
                )
            };
            assert!(tail.iter().all(|&b| b == 0xA5));
        }

        let mut spares_fail =
            SpareFieldBuffers::new(vec![make_dirty(dense_a_bytes), make_dirty(dense_b_bytes)]);
        let mut storage_fail = context
            .prepare_instruction_ra_storage(
                rows,
                e_in_cap,
                e_out_cap,
                InstructionRaSequenceConfig::default(),
                Some(&mut spares_fail),
            )
            .expect("prepare fail");
        let fail = FailNextCommitGuard::fail_at(&context, 1);
        storage_fail.prefault().expect("prefault");
        assert!(matches!(
            storage_fail.attach(words, &chunk_tables),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
    }

    #[test]
    fn upload_instruction_ra_lookups_pools_and_tracks_watermark() {
        let context = SolinasMetal::for_akita().expect("Metal context");
        let make_rows = |count: usize, seed: u128| {
            ConstantSuffix::new(
                (0..count)
                    .map(|i| {
                        InstructionCycleRow::new(
                            seed ^ ((i as u128) * 0x10001 + 7),
                            Some(i % 4),
                            i.is_multiple_of(2),
                            i & 0xff,
                            None,
                            FusedInc(i as i128),
                        )
                    })
                    .collect(),
                count,
            )
        };
        let rows_256 = make_rows(256, 0xfeed_face_cafe_babe_0123_4567_89ab_cdef);
        let plane = context
            .upload_instruction_ra_lookups(&rows_256)
            .expect("upload 256");
        let lookups_ptr = plane.lookups().as_ptr() as usize;
        let clone = plane.clone();
        drop(plane);
        assert_eq!(context.lookup_plane_pool.cached_lengths(), [None, None]);
        drop(clone);
        let exp_256 = [
            Some((256 * size_of::<[u64; 2]>()) as u64),
            Some((256 * size_of::<u32>()) as u64),
        ];
        assert_eq!(context.lookup_plane_pool.cached_lengths(), exp_256);

        let rows_128 = make_rows(128, 0x1111_2222_3333_4444_5555_6666_7777_8888);
        let plane_small = context
            .upload_instruction_ra_lookups(&rows_128)
            .expect("upload 128");
        assert_eq!(plane_small.lookups().as_ptr() as usize, lookups_ptr);
        // SAFETY: `plane_small` owns `128` initialized `[u64; 2]` lookup entries.
        let words = unsafe {
            slice::from_raw_parts(plane_small.lookups().contents().cast::<[u64; 2]>(), 128)
        };
        for (i, &[lo, hi]) in words.iter().enumerate() {
            let exp = rows_128[i].lookup_index();
            assert_eq!([lo, hi], [exp as u64, (exp >> 64) as u64]);
        }
        drop(plane_small);
        assert_eq!(context.lookup_plane_pool.cached_lengths(), exp_256);

        drop(
            context
                .upload_instruction_ra_lookups(&make_rows(512, 0x9999_8888_7777_6666))
                .expect("upload 512"),
        );
        assert_eq!(
            context.lookup_plane_pool.cached_lengths(),
            [
                Some((512 * size_of::<[u64; 2]>()) as u64),
                Some((512 * size_of::<u32>()) as u64)
            ]
        );
    }
}
