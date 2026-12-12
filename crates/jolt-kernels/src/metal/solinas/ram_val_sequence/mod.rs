use std::{
    mem::{size_of, MaybeUninit},
    slice,
};

#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use jolt_field::{One as _, Prime128Offset6A23801F as AkitaField};
use metal::objc::rc::autoreleasepool;
use metal::{
    Buffer, CommandBufferRef, ComputeCommandEncoderRef, ComputePipelineState, MTLResourceOptions,
    MTLSize,
};
use rayon::prelude::*;

use super::ram_cycle_prefix::{alloc_bytes, checked_u32, field_bytes, validate_buffer_sizes};
use super::runtime::{PendingFill, PipelineConstant};
use super::{
    allocate_buffer, create_command_buffer, create_compute_encoder, encode_column_reductions,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, PipelineLimits, SolinasMetal,
};
use crate::optimized::support::SplitLt;

const DENSE_FACTORS: usize = 2;
const OUTPUT_FACTORS: usize = 3;
const REDUCTION_COLUMNS: usize = 4;
const MESSAGE_SAMPLES: usize = 3;
const SIMD_WIDTH: usize = 32;
const MESSAGE_THREADS: usize = 128;
const COOP_THREADS: usize = 256;
const COOP_BLOCKS_PER_SIMD: usize = 4;
const MATERIALIZE_WIDTH: usize = 8;
pub(crate) const RAM_VAL_CPU_TAIL_MAX_ELEMENTS: usize = 1024;

const PREFIX_PIPELINE: &str = "solinas_ram_val_sparse_prefix";
const MATERIALIZE_PIPELINE: &str = "solinas_ram_val_materialize_width_8";
const DENSE_PIPELINE: &str = "solinas_ram_val_dense_transition";
const REDUCE_PIPELINE: &str = "solinas_instruction_ra_reduce";

pub(crate) struct RamValIncrementChunk {
    pub(crate) first_block32: usize,
    pub(crate) cycles_and_sign: Vec<u32>,
    pub(crate) magnitudes: Vec<u64>,
    pub(crate) block32_counts: Vec<u32>,
}

/// Layout matches `RamValPrefixParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct PrefixParams {
    increment_count: u32,
    live_blocks32: u32,
    prefix_len: u32,
    lt_lo_shift: u32,
}

/// Layout matches `RamValMaterializeParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct MaterializeParams {
    source_elements: u32,
    live_blocks32: u32,
    prefix_len: u32,
    lt_lo_shift: u32,
}

/// Layout matches `RamValDenseParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct DenseParams {
    source_elements: u32,
    lt_lo_shift: u32,
    lt_is_dense: u32,
    _reserved: u32,
}

struct Pipelines {
    prefix: Vec<(usize, ComputePipelineState)>,
    materialize: ComputePipelineState,
    dense: ComputePipelineState,
    reduce: ComputePipelineState,
}

struct Buffers {
    addresses: Buffer,
    cycles_and_sign: Buffer,
    magnitudes: Buffer,
    block32_offsets: Buffer,
    eq_address: Buffer,
    cycle_weights: Buffer,
    lt_lo: Buffer,
    lt_hi: Buffer,
    eq_hi: Buffer,
    dense_a: Buffer,
    dense_b: Buffer,
    partial_a: Buffer,
    partial_b: Buffer,
}

pub(crate) struct RamValSequenceInput<'a> {
    pub(crate) rows: usize,
    pub(crate) addresses: &'a [u32],
    pub(crate) live_blocks32: usize,
    pub(crate) increment_count: usize,
    pub(crate) chunks: &'a [RamValIncrementChunk],
    pub(crate) eq_address: &'a [AkitaField],
    pub(crate) r_cycle: &'a [AkitaField],
    pub(crate) gamma: AkitaField,
}

pub(crate) struct RamValSequence {
    // Drop order: wait on any in-flight async prefault before releasing buffers.
    pending_prefault: PendingFill,
    buffers: Buffers,
    context: SolinasMetal,
    pipelines: Pipelines,
    reduction_limits: PipelineLimits,
    rows: usize,
    addr_prefix_len: usize,
    live_blocks32: usize,
    increment_count: usize,
    partial_groups: usize,
    message_threads: usize,
    coop_threads: usize,
    branch_width: usize,
    cycle_weights: Vec<AkitaField>,
    lt: SplitLt<AkitaField>,
    lt_lo_capacity: usize,
    lt_hi_capacity: usize,
    dense: bool,
    dense_in_a: bool,
    dense_elements: usize,
}

#[cfg(feature = "allocative")]
impl Allocative for RamValSequence {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        let b = &self.buffers;
        let bytes = [
            &b.addresses,
            &b.cycles_and_sign,
            &b.magnitudes,
            &b.block32_offsets,
            &b.eq_address,
            &b.cycle_weights,
            &b.lt_lo,
            &b.lt_hi,
            &b.eq_hi,
            &b.dense_a,
            &b.dense_b,
            &b.partial_a,
            &b.partial_b,
        ]
        .into_iter()
        .fold(0usize, |acc, buf| acc.saturating_add(buf.length() as usize));
        visitor.visit_simple(Key::new("device_storage"), bytes);
        visitor.exit();
    }
}

impl SolinasMetal {
    fn compile_ram_val_prefix_pipeline(
        &self,
        width: usize,
    ) -> Result<ComputePipelineState, MetalError> {
        self.compile_specialized_pipeline(
            PREFIX_PIPELINE,
            &[(21, PipelineConstant::UInt(checked_u32(width)?))],
        )
    }

    pub(crate) fn prewarm_ram_val_pipelines(&self) -> Result<(), MetalError> {
        for width in [1usize, 2, 4] {
            let _ = self.compile_ram_val_prefix_pipeline(width)?;
        }
        for name in [MATERIALIZE_PIPELINE, DENSE_PIPELINE, REDUCE_PIPELINE] {
            let _ = self.compile_named_pipeline(name)?;
        }
        Ok(())
    }

    pub(crate) fn prepare_ram_val_sequence(
        &self,
        input: &RamValSequenceInput<'_>,
    ) -> Result<RamValSequence, MetalError> {
        let &RamValSequenceInput {
            rows,
            addresses,
            live_blocks32,
            increment_count,
            chunks,
            eq_address,
            r_cycle,
            gamma,
        } = input;
        if rows < 256 || !rows.is_power_of_two() {
            return Err(MetalError::InvalidRamRaRows(rows));
        }
        let log_t = rows.ilog2() as usize;
        if log_t > 31 || r_cycle.len() != log_t {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check cycle point does not match the row domain",
            ));
        }
        if increment_count == 0 || live_blocks32 == 0 {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check sparse prefix requires a nonempty increment stream",
            ));
        }
        let address_domain = eq_address.len();
        if address_domain == 0 || !address_domain.is_power_of_two() {
            return Err(MetalError::RamRaStorageLength {
                expected: address_domain.next_power_of_two().max(1),
                got: address_domain,
            });
        }

        let prefix = [1usize, 2, 4]
            .into_iter()
            .map(|width| Ok((width, self.compile_ram_val_prefix_pipeline(width)?)))
            .collect::<Result<Vec<_>, MetalError>>()?;
        let pipelines = Pipelines {
            prefix,
            materialize: self.compile_named_pipeline(MATERIALIZE_PIPELINE)?,
            dense: self.compile_named_pipeline(DENSE_PIPELINE)?,
            reduce: self.compile_named_pipeline(REDUCE_PIPELINE)?,
        };
        let reduction_limits = Self::limits(&pipelines.reduce);
        let dense_limits = Self::limits(&pipelines.dense);
        let coop_limits = Self::limits(&pipelines.materialize);
        for (name, limits) in [
            (MATERIALIZE_PIPELINE, coop_limits),
            (DENSE_PIPELINE, dense_limits),
            (REDUCE_PIPELINE, reduction_limits),
        ] {
            if limits.thread_execution_width != SIMD_WIDTH {
                return Err(MetalError::UnsupportedRamRaExecutionWidth {
                    pipeline: name,
                    expected: SIMD_WIDTH,
                    got: limits.thread_execution_width,
                });
            }
        }
        let mut message_threads =
            Self::resolve_threadgroup_width(Some(MESSAGE_THREADS), dense_limits)?;
        for (_, pipeline) in &pipelines.prefix {
            let limits = Self::limits(pipeline);
            if limits.thread_execution_width != SIMD_WIDTH {
                return Err(MetalError::UnsupportedRamRaExecutionWidth {
                    pipeline: PREFIX_PIPELINE,
                    expected: SIMD_WIDTH,
                    got: limits.thread_execution_width,
                });
            }
            message_threads = message_threads.min(Self::resolve_threadgroup_width(
                Some(message_threads),
                limits,
            )?);
        }
        let coop_threads =
            Self::resolve_threadgroup_width(Some(COOP_THREADS), coop_limits)?.max(SIMD_WIDTH);

        let lt = SplitLt::new_plus_constant(r_cycle, gamma);
        let Some((lt_lo, lt_hi, eq_hi)) = lt.split() else {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check split LT requires at least two cycle variables",
            ));
        };
        if lt_lo.len() <= MATERIALIZE_WIDTH {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check split LT exhausts before width-8 materialization",
            ));
        }

        let (lt_lo_capacity, lt_hi_capacity) = (lt_lo.len(), lt_hi.len());
        let addr_prefix_len = addresses.len().min(rows);
        let source_elements = rows / MATERIALIZE_WIDTH;
        let total_blocks32 = source_elements / 4;
        let coop_blocks_per_group = (coop_threads / SIMD_WIDTH) * COOP_BLOCKS_PER_SIMD;
        let partial_groups = increment_count
            .div_ceil(message_threads)
            .max(total_blocks32.div_ceil(coop_blocks_per_group))
            .max((source_elements / 4).max(1).div_ceil(message_threads))
            .max(1);
        let partial_capacity = REDUCTION_COLUMNS
            .checked_mul(partial_groups)
            .ok_or(MetalError::InputTooLong(partial_groups))?;
        let dense_a_capacity = DENSE_FACTORS
            .checked_mul(source_elements)
            .ok_or(MetalError::InputTooLong(source_elements))?;
        let address_elements = addr_prefix_len.max(1);
        let block32_offset_elements = live_blocks32
            .checked_add(1)
            .ok_or(MetalError::InputTooLong(live_blocks32))?;

        let sizes = [
            alloc_bytes(address_elements, size_of::<u32>())?,
            alloc_bytes(increment_count, size_of::<u32>())?,
            alloc_bytes(increment_count, size_of::<u64>())?,
            alloc_bytes(block32_offset_elements, size_of::<u32>())?,
            field_bytes(address_domain)?,
            field_bytes(MATERIALIZE_WIDTH)?,
            field_bytes(lt_lo_capacity)?,
            field_bytes(lt_hi_capacity)?,
            field_bytes(eq_hi.len())?,
            field_bytes(dense_a_capacity)?,
            field_bytes(dense_a_capacity / 2)?,
            field_bytes(partial_capacity)?,
            field_bytes(partial_capacity)?,
        ];
        validate_buffer_sizes(self, &sizes)?;
        let alloc = |bytes: u64| -> Result<Buffer, MetalError> {
            let buffer =
                allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
            if buffer.contents().is_null() {
                return Err(MetalError::InvalidRamRaState(
                    "shared RAM buffer has no host mapping",
                ));
            }
            Ok(buffer)
        };
        let buffers = Buffers {
            addresses: alloc(sizes[0])?,
            cycles_and_sign: alloc(sizes[1])?,
            magnitudes: alloc(sizes[2])?,
            block32_offsets: alloc(sizes[3])?,
            eq_address: alloc(sizes[4])?,
            cycle_weights: alloc(sizes[5])?,
            lt_lo: alloc(sizes[6])?,
            lt_hi: alloc(sizes[7])?,
            eq_hi: alloc(sizes[8])?,
            dense_a: alloc(sizes[9])?,
            dense_b: alloc(sizes[10])?,
            partial_a: alloc(sizes[11])?,
            partial_b: alloc(sizes[12])?,
        };

        if addr_prefix_len > 0 {
            // SAFETY: `buffers.addresses` owns `address_elements >= addr_prefix_len` u32s.
            let dst = unsafe {
                slice::from_raw_parts_mut(
                    buffers.addresses.contents().cast::<u32>(),
                    addr_prefix_len,
                )
            };
            dst.par_chunks_mut(1 << 16)
                .zip(addresses[..addr_prefix_len].par_chunks(1 << 16))
                .for_each(|(out, src)| out.copy_from_slice(src));
        } else {
            // SAFETY: `address_elements >= 1`.
            unsafe { *buffers.addresses.contents().cast::<u32>() = u32::MAX };
        }

        let mut chunk_offsets = Vec::with_capacity(chunks.len());
        let mut running = 0usize;
        for chunk in chunks {
            if chunk.cycles_and_sign.len() != chunk.magnitudes.len() {
                return Err(MetalError::InvalidRamRaState(
                    "RAM value-check increment chunk cycles and magnitudes length mismatch",
                ));
            }
            chunk_offsets.push(running);
            running = running
                .checked_add(chunk.cycles_and_sign.len())
                .ok_or(MetalError::InputTooLong(increment_count))?;
        }
        if running != increment_count {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check increment chunks do not sum to increment_count",
            ));
        }

        {
            // SAFETY: `block32_offsets` owns `live_blocks32 + 1` u32s, exclusively accessed here.
            let offsets_dst = unsafe {
                slice::from_raw_parts_mut(
                    buffers.block32_offsets.contents().cast::<u32>(),
                    block32_offset_elements,
                )
            };
            let (mut acc, mut cursor_block) = (0u32, 0usize);
            offsets_dst[0] = 0;
            for chunk in chunks {
                while cursor_block < chunk.first_block32 && cursor_block < live_blocks32 {
                    cursor_block += 1;
                    offsets_dst[cursor_block] = acc;
                }
                for &count in &chunk.block32_counts {
                    if cursor_block >= live_blocks32 {
                        break;
                    }
                    acc = acc
                        .checked_add(count)
                        .ok_or(MetalError::InputTooLong(increment_count))?;
                    cursor_block += 1;
                    offsets_dst[cursor_block] = acc;
                }
            }
            while cursor_block < live_blocks32 {
                cursor_block += 1;
                offsets_dst[cursor_block] = acc;
            }
            if acc as usize != increment_count {
                return Err(MetalError::InvalidRamRaState(
                    "RAM value-check block32 counts do not sum to increment_count",
                ));
            }
        }

        let cs_base = buffers.cycles_and_sign.contents().cast::<u32>() as usize;
        let mag_base = buffers.magnitudes.contents().cast::<u64>() as usize;
        chunks
            .par_iter()
            .zip(chunk_offsets.par_iter().copied())
            .for_each(|(chunk, offset)| {
                let len = chunk.cycles_and_sign.len();
                if len == 0 {
                    return;
                }
                // SAFETY: disjoint `[offset..offset+len)` ranges within allocated shared buffers.
                unsafe {
                    slice::from_raw_parts_mut((cs_base as *mut u32).add(offset), len)
                        .copy_from_slice(&chunk.cycles_and_sign);
                    slice::from_raw_parts_mut((mag_base as *mut u64).add(offset), len)
                        .copy_from_slice(&chunk.magnitudes);
                }
            });

        // SAFETY: the byte sizes above use these capacities, and GPU access
        // does not begin until after these initial uploads.
        unsafe {
            write_fields(&buffers.eq_address, address_domain, eq_address)?;
            write_fields(
                &buffers.cycle_weights,
                MATERIALIZE_WIDTH,
                &[AkitaField::one()],
            )?;
            write_fields(&buffers.lt_lo, lt_lo_capacity, lt_lo)?;
            write_fields(&buffers.lt_hi, lt_hi_capacity, lt_hi)?;
            write_fields(&buffers.eq_hi, eq_hi.len(), eq_hi)?;
        }

        let pending_prefault = match self.fill_and_touch_private_async(
            &[
                &buffers.dense_a,
                &buffers.dense_b,
                &buffers.partial_a,
                &buffers.partial_b,
            ],
            &[
                &buffers.addresses,
                &buffers.cycles_and_sign,
                &buffers.magnitudes,
                &buffers.block32_offsets,
                &buffers.eq_address,
            ],
        )? {
            Some(command) => PendingFill::new(command),
            None => PendingFill::none(),
        };

        Ok(RamValSequence {
            pending_prefault,
            context: self.clone(),
            pipelines,
            reduction_limits,
            buffers,
            rows,
            addr_prefix_len,
            live_blocks32,
            increment_count,
            partial_groups,
            message_threads,
            coop_threads,
            branch_width: 1,
            cycle_weights: vec![AkitaField::one()],
            lt,
            lt_lo_capacity,
            lt_hi_capacity,
            dense: false,
            dense_in_a: true,
            dense_elements: 0,
        })
    }
}

impl RamValSequence {
    pub(crate) fn message(&mut self) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        self.execute_prefix(None)
    }

    pub(crate) fn bind_and_message(
        &mut self,
        challenge: AkitaField,
    ) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        if self.dense {
            self.execute_dense(challenge)
        } else {
            self.execute_prefix(Some(challenge))
        }
    }

    pub(crate) fn read_dense_tail_if_small(
        &self,
    ) -> Result<Option<[Vec<AkitaField>; OUTPUT_FACTORS]>, MetalError> {
        if !self.dense || self.dense_elements > RAM_VAL_CPU_TAIL_MAX_ELEMENTS {
            return Ok(None);
        }
        let n = self.dense_elements;
        // SAFETY: the previous command completed synchronously and initialized
        // `DENSE_FACTORS * n` canonical `Fp128`s in `dense_source_buffer()`.
        let values = unsafe {
            slice::from_raw_parts(
                self.dense_source_buffer().contents().cast::<Fp128>(),
                DENSE_FACTORS * n,
            )
        };
        let inc = values[..n]
            .iter()
            .copied()
            .map(Fp128::into_jolt_field::<AkitaField>)
            .collect();
        let ra = values[n..2 * n]
            .iter()
            .copied()
            .map(Fp128::into_jolt_field::<AkitaField>)
            .collect();
        let lt = match &self.lt {
            SplitLt::Dense(values) => values[..n].to_vec(),
            SplitLt::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                let lo_len = lt_lo.len();
                (0..n)
                    .map(|i| lt_hi[i / lo_len] + eq_hi[i / lo_len] * lt_lo[i % lo_len])
                    .collect()
            }
        };
        Ok(Some([inc, ra, lt]))
    }

    fn upload_current_lt(&mut self) -> Result<(u32, bool), MetalError> {
        match &self.lt {
            SplitLt::Split { lt_lo, .. } => {
                // SAFETY: preparation sized this shared buffer by `lt_lo_capacity`.
                // Prefault does not touch it, and round dispatches wait before returning.
                unsafe { write_fields(&self.buffers.lt_lo, self.lt_lo_capacity, lt_lo)? };
                Ok((lt_lo.len().ilog2(), false))
            }
            SplitLt::Dense(values) => {
                // SAFETY: preparation sized this shared buffer by `lt_hi_capacity`.
                // Prefault does not touch it, and round dispatches wait before returning.
                unsafe { write_fields(&self.buffers.lt_hi, self.lt_hi_capacity, values)? };
                Ok((0, true))
            }
        }
    }

    fn execute_prefix(
        &mut self,
        challenge: Option<AkitaField>,
    ) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        if self.dense {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check sparse prefix has already materialized",
            ));
        }
        let next_width = if challenge.is_some() {
            self.branch_width * 2
        } else {
            self.branch_width
        };
        if next_width > MATERIALIZE_WIDTH {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check branch width exceeds the materialization point",
            ));
        }

        let next_cycle_weights = match challenge {
            Some(challenge) => {
                let complement = AkitaField::one() - challenge;
                let mut next = Vec::with_capacity(self.cycle_weights.len() * 2);
                next.extend(self.cycle_weights.iter().map(|w| *w * complement));
                next.extend(self.cycle_weights.iter().map(|w| *w * challenge));
                self.lt.bind(challenge);
                next
            }
            None => self.cycle_weights.clone(),
        };
        // SAFETY: the shared weights buffer holds `MATERIALIZE_WIDTH` elements.
        // Prefault does not touch it, and round dispatches wait before returning.
        unsafe {
            write_fields(
                &self.buffers.cycle_weights,
                MATERIALIZE_WIDTH,
                &next_cycle_weights,
            )?;
        }
        let (lt_lo_shift, lt_is_dense) = self.upload_current_lt()?;
        if lt_is_dense {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check split LT collapsed during sparse prefix",
            ));
        }

        let materialize = next_width == MATERIALIZE_WIDTH;
        let threads = if materialize {
            self.coop_threads
        } else {
            self.message_threads
        };
        let groups = if materialize {
            let total_blocks32 = (self.rows / MATERIALIZE_WIDTH) / 4;
            let blocks_per_group = (self.coop_threads / SIMD_WIDTH) * COOP_BLOCKS_PER_SIMD;
            total_blocks32.div_ceil(blocks_per_group)
        } else {
            self.increment_count.div_ceil(self.message_threads)
        };
        if groups == 0 || groups > self.partial_groups {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check message dispatch exceeds its prepared reduction storage",
            ));
        }
        let prefix_params = PrefixParams {
            increment_count: checked_u32(self.increment_count)?,
            live_blocks32: checked_u32(self.live_blocks32)?,
            prefix_len: checked_u32(self.addr_prefix_len)?,
            lt_lo_shift,
        };
        let materialize_params = MaterializeParams {
            source_elements: checked_u32(self.rows / MATERIALIZE_WIDTH)?,
            live_blocks32: prefix_params.live_blocks32,
            prefix_len: prefix_params.prefix_len,
            lt_lo_shift,
        };
        let prefix_pipeline = if materialize {
            None
        } else {
            Some(
                self.pipelines
                    .prefix
                    .iter()
                    .find_map(|(w, p)| (*w == next_width).then_some(p))
                    .ok_or(MetalError::InvalidRamRaState(
                        "RAM value-check sparse prefix pipeline is missing",
                    ))?,
            )
        };

        self.pending_prefault.wait_and_validate()?;
        let message = self.run_message_command(groups, threads, |encoder| {
            if let Some(pipeline) = prefix_pipeline {
                bind_buffers(
                    encoder,
                    pipeline,
                    &[
                        &self.buffers.addresses,
                        &self.buffers.cycles_and_sign,
                        &self.buffers.magnitudes,
                        &self.buffers.eq_address,
                        &self.buffers.cycle_weights,
                        &self.buffers.lt_lo,
                        &self.buffers.lt_hi,
                        &self.buffers.eq_hi,
                        &self.buffers.partial_a,
                    ],
                );
                set_inline_bytes(encoder, 9, &prefix_params);
            } else {
                bind_buffers(
                    encoder,
                    &self.pipelines.materialize,
                    &[
                        &self.buffers.addresses,
                        &self.buffers.cycles_and_sign,
                        &self.buffers.magnitudes,
                        &self.buffers.block32_offsets,
                        &self.buffers.eq_address,
                        &self.buffers.cycle_weights,
                        &self.buffers.lt_lo,
                        &self.buffers.lt_hi,
                        &self.buffers.eq_hi,
                        &self.buffers.dense_a,
                        &self.buffers.partial_a,
                    ],
                );
                set_inline_bytes(encoder, 11, &materialize_params);
                let simdgroups = threads / SIMD_WIDTH;
                encoder.set_threadgroup_memory_length(
                    1,
                    (SIMD_WIDTH * simdgroups * size_of::<Fp128>()) as u64,
                );
                encoder.set_threadgroup_memory_length(
                    2,
                    (SIMD_WIDTH * simdgroups * size_of::<u32>()) as u64,
                );
            }
        })?;

        if challenge.is_some() {
            self.branch_width = next_width;
            self.cycle_weights = next_cycle_weights;
        }
        if materialize {
            self.dense = true;
            self.dense_in_a = true;
            self.dense_elements = self.rows / MATERIALIZE_WIDTH;
        }
        Ok(message)
    }

    fn execute_dense(
        &mut self,
        challenge: AkitaField,
    ) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        if !self.dense || self.dense_elements < 4 {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check dense transition needs at least four elements per factor",
            ));
        }
        self.lt.bind(challenge);
        let (lt_lo_shift, lt_is_dense) = self.upload_current_lt()?;

        let groups = (self.dense_elements / 4).div_ceil(self.message_threads);
        if groups == 0 || groups > self.partial_groups {
            return Err(MetalError::InvalidRamRaState(
                "RAM value-check dense dispatch exceeds its prepared reduction storage",
            ));
        }
        let params = DenseParams {
            source_elements: checked_u32(self.dense_elements)?,
            lt_lo_shift,
            lt_is_dense: u32::from(lt_is_dense),
            _reserved: 0,
        };
        let challenge_fp = Fp128::from_jolt_field(&challenge);
        let message = self.run_message_command(groups, self.message_threads, |encoder| {
            bind_buffers(
                encoder,
                &self.pipelines.dense,
                &[
                    self.dense_source_buffer(),
                    if self.dense_in_a {
                        &self.buffers.dense_b
                    } else {
                        &self.buffers.dense_a
                    },
                    &self.buffers.lt_lo,
                    &self.buffers.lt_hi,
                    &self.buffers.eq_hi,
                    &self.buffers.partial_a,
                ],
            );
            set_inline_bytes(encoder, 6, &challenge_fp);
            set_inline_bytes(encoder, 7, &params);
        })?;

        self.dense_elements /= 2;
        self.dense_in_a = !self.dense_in_a;
        Ok(message)
    }

    fn run_message_command(
        &self,
        groups: usize,
        threads: usize,
        encode: impl FnOnce(&ComputeCommandEncoderRef),
    ) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        let command_buffer = create_command_buffer(&self.context.queue)?;
        let final_in_a = autoreleasepool(|| {
            let encoder = &create_compute_encoder(&command_buffer)?;
            encode(encoder);
            let simdgroups = threads / SIMD_WIDTH;
            encoder.set_threadgroup_memory_length(
                0,
                (REDUCTION_COLUMNS * simdgroups * size_of::<Fp128>()) as u64,
            );
            encoder.dispatch_thread_groups(
                MTLSize::new(groups as u64, 1, 1),
                MTLSize::new(threads as u64, 1, 1),
            );
            let reduction = encode_column_reductions(
                encoder,
                &self.pipelines.reduce,
                &self.buffers.partial_a,
                &self.buffers.partial_b,
                groups,
                REDUCTION_COLUMNS,
                self.reduction_limits.thread_execution_width,
            );
            encoder.end_encoding();
            let final_in_a = reduction?;
            command_buffer.commit();
            command_buffer.wait_until_completed();
            Ok::<bool, MetalError>(final_in_a)
        })?;
        self.finish_command(&command_buffer, final_in_a)
    }

    fn finish_command(
        &self,
        command_buffer: &CommandBufferRef,
        final_in_a: bool,
    ) -> Result<[AkitaField; MESSAGE_SAMPLES], MetalError> {
        validate_completed_command(command_buffer)?;
        let buffer = if final_in_a {
            &self.buffers.partial_a
        } else {
            &self.buffers.partial_b
        };
        // SAFETY: completed reduction initialized the leading value of every column.
        let values =
            unsafe { slice::from_raw_parts(buffer.contents().cast::<Fp128>(), REDUCTION_COLUMNS) };
        self.context
            .validate_inputs("RAM value-check message", values)?;
        Ok(std::array::from_fn(|index| values[index].into_jolt_field()))
    }

    fn dense_source_buffer(&self) -> &Buffer {
        if self.dense_in_a {
            &self.buffers.dense_a
        } else {
            &self.buffers.dense_b
        }
    }
}

fn bind_buffers(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    buffers: &[&Buffer],
) {
    encoder.set_compute_pipeline_state(pipeline);
    for (index, &buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
}

/// # Safety
/// `buffer` must have a live, aligned host mapping for `capacity` fields.
/// This call must have exclusive access to that storage, including on the GPU.
unsafe fn write_fields(
    buffer: &Buffer,
    capacity: usize,
    values: &[AkitaField],
) -> Result<(), MetalError> {
    if values.len() > capacity {
        return Err(MetalError::RamRaStorageLength {
            expected: capacity,
            got: values.len(),
        });
    }
    // SAFETY: the caller provides exclusive mapped storage for at least
    // `values.len()` fields. These slots need not be initialized yet.
    let output = unsafe {
        slice::from_raw_parts_mut(buffer.contents().cast::<MaybeUninit<Fp128>>(), values.len())
    };
    for (output, value) in output.iter_mut().zip(values) {
        let _ = output.write(Fp128::from_jolt_field(value));
    }
    Ok(())
}

const _: () = assert!(size_of::<PrefixParams>() == 16);
const _: () = assert!(size_of::<MaterializeParams>() == 16);
const _: () = assert!(size_of::<DenseParams>() == 16);

#[cfg(test)]
#[expect(clippy::unwrap_used, clippy::expect_used, reason = "test module")]
mod tests {
    use jolt_field::Ring as _;

    use super::super::runtime::{commit_command_buffer, fault_injection::FailNextCommitGuard};
    use super::*;

    #[test]
    fn ram_val_sequence_rejects_small_log_t_and_validates_pending_prefault() {
        let context = SolinasMetal::for_akita().unwrap();
        let eq_address = vec![AkitaField::from_u64(3); 8];
        for log_t in [6usize, 7] {
            let rows = 1usize << log_t;
            let addresses = vec![0u32; rows];
            let r_cycle: Vec<AkitaField> = (0..log_t)
                .map(|i| AkitaField::from_u64(i as u64 + 11))
                .collect();
            let mut block32_counts = vec![0u32; rows / 32];
            block32_counts[0] = 1;
            let chunks = vec![RamValIncrementChunk {
                first_block32: 0,
                cycles_and_sign: vec![0u32],
                magnitudes: vec![5u64],
                block32_counts,
            }];
            assert!(context
                .prepare_ram_val_sequence(&RamValSequenceInput {
                    rows,
                    addresses: &addresses,
                    live_blocks32: rows / 32,
                    increment_count: 1,
                    chunks: &chunks,
                    eq_address: &eq_address,
                    r_cycle: &r_cycle,
                    gamma: AkitaField::from_u64(7),
                })
                .is_err());
        }

        let log_t = 10usize;
        let rows = 1usize << log_t;
        let addresses = vec![1u32; rows];
        let r_cycle: Vec<AkitaField> = (0..log_t)
            .map(|i| AkitaField::from_u64(i as u64 + 19))
            .collect();
        let mut block32_counts = vec![0u32; rows / 32];
        block32_counts[0] = 1;
        let chunks = vec![RamValIncrementChunk {
            first_block32: 0,
            cycles_and_sign: vec![3u32],
            magnitudes: vec![17u64],
            block32_counts,
        }];
        let input = RamValSequenceInput {
            rows,
            addresses: &addresses,
            live_blocks32: rows / 32,
            increment_count: 1,
            chunks: &chunks,
            eq_address: &eq_address,
            r_cycle: &r_cycle,
            gamma: AkitaField::from_u64(7),
        };
        let mut ok_seq = context.prepare_ram_val_sequence(&input).unwrap();
        assert!(ok_seq.pending_prefault.is_some());
        let _ = ok_seq.message().unwrap();
        assert!(!ok_seq.pending_prefault.is_some());

        let mut fail_seq = context.prepare_ram_val_sequence(&input).unwrap();
        let _ = fail_seq.pending_prefault.wait_and_validate();
        let _guard = FailNextCommitGuard::fail_at(&context, 1);
        let injected = autoreleasepool(|| {
            let cb = create_command_buffer(&context.fill_queue).unwrap();
            commit_command_buffer(&context.fill_queue, cb)
        });
        fail_seq.pending_prefault = PendingFill::new(injected);
        assert!(matches!(
            fail_seq
                .message()
                .expect_err("failed pending_prefault must surface"),
            MetalError::CommandFailed(_)
        ));
    }
}
