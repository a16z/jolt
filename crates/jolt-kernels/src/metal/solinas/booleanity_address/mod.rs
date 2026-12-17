use std::ops::Range;
use std::{
    cell::Cell,
    mem::{size_of, ManuallyDrop},
    slice,
};

use jolt_field::Prime128Offset6A23801F as AkitaField;
use jolt_field::Zero as _;
use jolt_poly::EqPolynomial;
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBufferRef, ComputePassDescriptor,
    ComputePipelineState, MTLDispatchType, MTLResourceOptions, MTLSize,
};

use super::booleanity::{byte_length, write_fields};
use super::runtime::PushforwardScratch;
use super::{
    allocate_buffer, commit_command_buffer, create_command_buffer, create_compute_encoder,
    create_compute_encoder_with_descriptor, set_inline_bytes, validate_completed_command,
    BlockClaims, BooleanityRows, BooleanitySelector, Fp128, InFlightCommands, MetalError,
    PipelineLimits, SolinasMetal, AKITA_OFFSET_6A23801F,
};

const SIMD_WIDTH: usize = 32;
const ACCUMULATOR_WORDS: usize = 5;
const MAX_INNER_LOG2: usize = 16;
const PAIRED_TILE_PIPELINES: [&str; 3] = [
    "solinas_booleanity_address_tile_paired_lookup_8b",
    "solinas_booleanity_address_tile_paired_bytecode_nb",
    "solinas_booleanity_address_tile_paired_ram_nb",
];
const PAIRED_FINALIZE_PIPELINE: &str = "solinas_booleanity_address_finalize_paired";
const PAIRED_BYTES_PER_TILE: usize = 4;
const PAIRED_BINS: usize = 256;
const PAIRED_MAX_PARTIAL_SLOTS: usize = 256;
const OUTPUT_SLOTS: usize = 32;
const PAIRED_SHARED_COMMAND_ROWS: usize = 1 << 23;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BooleanityAddressPushforwardConfig {
    pub inner_log2: usize,
    pub tile_threads_per_threadgroup: Option<usize>,
    pub finalize_threads_per_threadgroup: Option<usize>,
}

impl Default for BooleanityAddressPushforwardConfig {
    fn default() -> Self {
        Self {
            inner_log2: 15,
            tile_threads_per_threadgroup: Some(512),
            finalize_threads_per_threadgroup: Some(1024),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PairedTileParams {
    rows: u32,
    total_bytes: u32,
    e_in_length: u32,
    e_out_length: u32,
    x_out_base: u32,
    byte_offset: u32,
    bytes_in_tile: u32,
    source_word: u32,
    shifts: [u32; PAIRED_BYTES_PER_TILE],
    masks: [u32; PAIRED_BYTES_PER_TILE],
    active_mask_lo: u32,
    active_mask_hi: u32,
    num_tgs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PairedFinalizeParams {
    total_bytes: u32,
    e_out_length: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PairedTileKind {
    Lookup8b = 0,
    BytecodeNb = 1,
    RamNb = 2,
}

struct PairedTile {
    kind: PairedTileKind,
    byte_offset: usize,
    bytes_in_tile: usize,
    source_word: u32,
    shifts: [u32; PAIRED_BYTES_PER_TILE],
    masks: [u32; PAIRED_BYTES_PER_TILE],
    active_mask_lo: u32,
    active_mask_hi: u32,
}

struct PairedPlan {
    tiles: Vec<PairedTile>,
    /// Per physical byte: `(low_nibble_logical, high_nibble_logical, keep_zero)`.
    byte_to_logical: Vec<(Option<usize>, Option<usize>, bool)>,
    max_blocks_per_command: usize,
}

impl PairedPlan {
    fn build(
        selectors: &[BooleanitySelector],
        e_in_length: usize,
        e_out_length: usize,
    ) -> Option<Self> {
        let mut cursor = 0usize;
        let mut tiles = Vec::new();
        let mut byte_to_logical = Vec::new();

        let n_lu = selectors
            .iter()
            .take_while(|s| matches!(s, BooleanitySelector::Lookup { .. }))
            .count();
        if n_lu != 0 && n_lu != 32 {
            return None;
        }
        if n_lu == 32 {
            if !(0..32).all(|i| {
                selectors[i]
                    == BooleanitySelector::Lookup {
                        shift: (124 - 4 * i) as u32,
                    }
            }) {
                return None;
            }
            for (w_idx, source_word) in [1u32, 0u32].into_iter().enumerate() {
                let byte_offset = byte_to_logical.len();
                for b in 0..8 {
                    let hi = w_idx * 16 + 2 * b;
                    byte_to_logical.push((Some(hi + 1), Some(hi), false));
                }
                tiles.push(PairedTile {
                    kind: PairedTileKind::Lookup8b,
                    byte_offset,
                    bytes_in_tile: PAIRED_BYTES_PER_TILE,
                    source_word,
                    shifts: [56, 48, 40, 32],
                    masks: [0xFF; PAIRED_BYTES_PER_TILE],
                    active_mask_lo: u32::MAX,
                    active_mask_hi: u32::MAX,
                });
            }
            cursor = 32;
        }

        let mut push_cold = |source_word: u32,
                             kind: PairedTileKind,
                             keep_zero: bool,
                             max_chunks: usize,
                             make: fn(u32) -> BooleanitySelector|
         -> Option<()> {
            let count = selectors[cursor..]
                .iter()
                .take_while(|s| match source_word {
                    4 => matches!(s, BooleanitySelector::Bytecode { .. }),
                    _ => matches!(s, BooleanitySelector::Ram { .. }),
                })
                .count();
            if count > max_chunks
                || !(0..count).all(|i| selectors[cursor + i] == make(((count - 1 - i) * 4) as u32))
            {
                return None;
            }
            let mut entries = Vec::with_capacity(count.div_ceil(2));
            let mut i = usize::from(count & 1 == 1);
            if i == 1 {
                entries.push((((count - 1) * 4) as u32, 0x0Fu32, Some(cursor), None));
            }
            while i < count {
                entries.push((
                    ((count - 2 - i) * 4) as u32,
                    0xFFu32,
                    Some(cursor + i + 1),
                    Some(cursor + i),
                ));
                i += 2;
            }
            for chunk in entries.chunks(PAIRED_BYTES_PER_TILE) {
                let byte_offset = byte_to_logical.len();
                let (mut shifts, mut masks, mut active_mask) = (
                    [0u32; PAIRED_BYTES_PER_TILE],
                    [0u32; PAIRED_BYTES_PER_TILE],
                    0u64,
                );
                for (local, &(shift, mask, lo, hi)) in chunk.iter().enumerate() {
                    shifts[local] = shift;
                    masks[local] = mask;
                    active_mask |= u64::from(mask) << shift;
                    byte_to_logical.push((lo, hi, keep_zero));
                }
                tiles.push(PairedTile {
                    kind,
                    byte_offset,
                    bytes_in_tile: chunk.len(),
                    source_word,
                    shifts,
                    masks,
                    active_mask_lo: active_mask as u32,
                    active_mask_hi: (active_mask >> 32) as u32,
                });
            }
            cursor += count;
            Some(())
        };

        push_cold(4, PairedTileKind::BytecodeNb, false, 14, |shift| {
            BooleanitySelector::Bytecode { shift }
        })?;
        push_cold(3, PairedTileKind::RamNb, true, 8, |shift| {
            BooleanitySelector::Ram { shift }
        })?;
        if cursor != selectors.len() || tiles.is_empty() {
            return None;
        }
        let max_blocks_per_command = e_out_length
            .div_ceil(OUTPUT_SLOTS)
            .max((PAIRED_SHARED_COMMAND_ROWS / e_in_length).max(1))
            .min(e_out_length);
        Some(Self {
            tiles,
            byte_to_logical,
            max_blocks_per_command,
        })
    }
}

pub struct BooleanityAddressPushforward {
    context: SolinasMetal,
    tile_pipelines: Vec<ComputePipelineState>,
    finalize_pipeline: ComputePipelineState,
    rows_buf: BooleanityRows,
    scratch: ManuallyDrop<PushforwardScratch>,
    polys: usize,
    e_in_length: usize,
    e_out_length: usize,
    tile_threads_per_threadgroup: usize,
    finalize_threads_per_threadgroup: usize,
    filled_slots: Cell<Option<usize>>,
    paired: PairedPlan,
}

impl Drop for BooleanityAddressPushforward {
    fn drop(&mut self) {
        // SAFETY: `Drop::drop` runs once and nothing reads `self.scratch` afterwards.
        let scratch = unsafe { ManuallyDrop::take(&mut self.scratch) };
        if let Ok(mut pool) = self.context.pushforward_scratch.lock() {
            if pool
                .as_ref()
                .is_none_or(|e| scratch.partials.length() >= e.partials.length())
            {
                *pool = Some(scratch);
            }
        }
    }
}

impl SolinasMetal {
    pub(crate) fn prewarm_booleanity_address_pushforward(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        for name in PAIRED_TILE_PIPELINES
            .into_iter()
            .chain([PAIRED_FINALIZE_PIPELINE])
        {
            let _ = self.compile_named_pipeline(name)?;
        }
        Ok(())
    }

    pub fn prepare_booleanity_address_pushforward(
        &self,
        rows: BooleanityRows,
        selectors: &[BooleanitySelector],
        chunk_bits: usize,
        reference_cycle: &[AkitaField],
        config: BooleanityAddressPushforwardConfig,
    ) -> Result<BooleanityAddressPushforward, MetalError> {
        if config.inner_log2 > reference_cycle.len() {
            return Err(MetalError::InvalidBooleanityAddressInnerLog2(
                config.inner_log2,
            ));
        }
        let (out_point, in_point) =
            reference_cycle.split_at(reference_cycle.len() - config.inner_log2);
        let e_out = EqPolynomial::evals(out_point, None);
        let e_in = EqPolynomial::evals(in_point, None);
        self.prepare_booleanity_address_pushforward_with_weights(
            rows, selectors, chunk_bits, &e_in, &e_out, config,
        )
    }

    pub(crate) fn prepare_booleanity_address_pushforward_with_weights(
        &self,
        rows: BooleanityRows,
        selectors: &[BooleanitySelector],
        chunk_bits: usize,
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        config: BooleanityAddressPushforwardConfig,
    ) -> Result<BooleanityAddressPushforward, MetalError> {
        if self.offset != AKITA_OFFSET_6A23801F {
            return Err(MetalError::UnexpectedSolinasOffset {
                expected: AKITA_OFFSET_6A23801F,
                got: self.offset,
            });
        }
        self.validate_booleanity_rows(&rows)?;
        let rows_len = rows.len();
        if rows_len == 0 || !rows_len.is_power_of_two() {
            return Err(MetalError::InvalidBooleanityRows(rows_len));
        }
        if selectors.is_empty() {
            return Err(MetalError::EmptyInput);
        }
        if config.inner_log2 > MAX_INNER_LOG2 {
            return Err(MetalError::InvalidBooleanityAddressInnerLog2(
                config.inner_log2,
            ));
        }
        let e_in_length = 1usize << config.inner_log2;
        if e_in.len() != e_in_length
            || e_out.is_empty()
            || e_in_length
                .checked_mul(e_out.len())
                .ok_or(MetalError::InputTooLong(rows_len))?
                != rows_len
        {
            return Err(MetalError::BooleanityWeightShape {
                expected: rows_len,
                covered: e_in.len().saturating_mul(e_out.len()),
            });
        }
        if chunk_bits != 4 {
            return Err(MetalError::InvalidBooleanityState(
                "address pushforward requires four-bit chunks",
            ));
        }
        let plan = PairedPlan::build(selectors, e_in_length, e_out.len())
            .ok_or(MetalError::InvalidBooleanitySelector)?;

        let tile_pipelines = PAIRED_TILE_PIPELINES
            .iter()
            .map(|name| self.compile_named_pipeline(name))
            .collect::<Result<Vec<_>, _>>()?;
        let finalize_pipeline = self.compile_named_pipeline(PAIRED_FINALIZE_PIPELINE)?;
        let tile_pipeline_limits: Vec<_> = tile_pipelines.iter().map(Self::limits).collect();
        let finalize_limits = Self::limits(&finalize_pipeline);
        for (pipeline, limits) in PAIRED_TILE_PIPELINES
            .into_iter()
            .zip(tile_pipeline_limits.iter().copied())
            .chain([(PAIRED_FINALIZE_PIPELINE, finalize_limits)])
        {
            if limits.thread_execution_width != SIMD_WIDTH {
                return Err(MetalError::UnsupportedBooleanityExecutionWidth {
                    pipeline,
                    expected: SIMD_WIDTH,
                    got: limits.thread_execution_width,
                });
            }
        }
        let tile_limits = PipelineLimits {
            thread_execution_width: SIMD_WIDTH,
            max_total_threads_per_threadgroup: tile_pipeline_limits
                .iter()
                .map(|l| l.max_total_threads_per_threadgroup)
                .min()
                .ok_or(MetalError::EmptyInput)?,
            static_threadgroup_memory_length: tile_pipeline_limits
                .iter()
                .map(|l| l.static_threadgroup_memory_length)
                .max()
                .ok_or(MetalError::EmptyInput)?,
        };
        let tile_threads_per_threadgroup =
            Self::resolve_threadgroup_width(config.tile_threads_per_threadgroup, tile_limits)?;
        let finalize_threads_per_threadgroup = Self::resolve_threadgroup_width(
            config.finalize_threads_per_threadgroup,
            finalize_limits,
        )?;
        if finalize_threads_per_threadgroup < PAIRED_BINS
            || !finalize_threads_per_threadgroup.is_multiple_of(PAIRED_BINS)
        {
            return Err(MetalError::InvalidBooleanityAddressFinalizeWidth(
                finalize_threads_per_threadgroup,
            ));
        }

        let max_tile_bytes = plan
            .tiles
            .iter()
            .map(|t| t.bytes_in_tile)
            .max()
            .unwrap_or(1);
        let max_tg_mem = self.device.max_threadgroup_memory_length();
        for (static_bytes, dyn_bytes) in [
            (
                tile_limits.static_threadgroup_memory_length,
                max_tile_bytes * PAIRED_BINS * ACCUMULATOR_WORDS * size_of::<u32>(),
            ),
            (
                finalize_limits.static_threadgroup_memory_length,
                finalize_threads_per_threadgroup * size_of::<Fp128>(),
            ),
        ] {
            let requested = static_bytes
                .checked_add(dyn_bytes as u64)
                .ok_or(MetalError::InputTooLong(dyn_bytes))?;
            if requested > max_tg_mem {
                return Err(MetalError::BooleanityAddressThreadgroupMemory {
                    requested,
                    maximum: max_tg_mem,
                });
            }
        }

        let total_bytes = plan.byte_to_logical.len();
        let max_tgs = e_out.len().clamp(1, PAIRED_MAX_PARTIAL_SLOTS);
        let device_output_elements = total_bytes
            .checked_mul(PAIRED_BINS)
            .ok_or(MetalError::InputTooLong(total_bytes))?;
        let partial_elements = max_tgs
            .checked_mul(device_output_elements)
            .ok_or(MetalError::InputTooLong(max_tgs))?;
        let sizes = [
            size_of::<u64>() as u64,
            byte_length::<Fp128>(e_in.len())?,
            byte_length::<Fp128>(e_out.len())?,
            byte_length::<Fp128>(partial_elements)?,
            byte_length::<Fp128>(
                device_output_elements
                    .checked_mul(OUTPUT_SLOTS)
                    .ok_or(MetalError::InputTooLong(device_output_elements))?,
            )?,
        ];
        let mut additional = 0u64;
        for bytes in sizes {
            self.validate_buffer_length(bytes)?;
            additional = additional
                .checked_add(bytes)
                .ok_or(MetalError::InputTooLong(device_output_elements))?;
        }
        self.validate_additional_working_set(additional)?;

        let reuse = |existing: Option<Buffer>, bytes: u64, opts: MTLResourceOptions| match existing
        {
            Some(buf) if buf.length() >= bytes => Ok(buf),
            _ => allocate_buffer(&self.device, bytes, opts),
        };
        let mut pooled = self
            .pushforward_scratch
            .lock()
            .ok()
            .and_then(|mut pool| pool.take());
        let shared = MTLResourceOptions::StorageModeShared;
        let scratch = PushforwardScratch {
            selectors: reuse(
                pooled.as_ref().map(|s| s.selectors.clone()),
                sizes[0],
                shared,
            )?,
            e_in: reuse(pooled.as_ref().map(|s| s.e_in.clone()), sizes[1], shared)?,
            e_out: reuse(pooled.as_ref().map(|s| s.e_out.clone()), sizes[2], shared)?,
            partials: reuse(
                pooled.as_ref().map(|s| s.partials.clone()),
                sizes[3],
                MTLResourceOptions::StorageModePrivate,
            )?,
            output: reuse(pooled.take().map(|s| s.output), sizes[4], shared)?,
        };
        write_fields(&scratch.e_in, e_in.len(), e_in)?;
        write_fields(&scratch.e_out, e_out.len(), e_out)?;

        Ok(BooleanityAddressPushforward {
            context: self.clone(),
            tile_pipelines,
            finalize_pipeline,
            rows_buf: rows,
            scratch: ManuallyDrop::new(scratch),
            polys: selectors.len(),
            e_in_length,
            e_out_length: e_out.len(),
            tile_threads_per_threadgroup,
            finalize_threads_per_threadgroup,
            filled_slots: Cell::new(None),
            paired: plan,
        })
    }
}

impl BooleanityAddressPushforward {
    copy_field_getters! { pub, {
        e_in_length: usize,
    }}

    #[cfg(test)]
    pub fn static_buffer_identities(&self) -> [usize; 5] {
        use metal::foreign_types::ForeignType;
        [
            self.scratch.selectors.as_ptr() as usize,
            self.scratch.e_in.as_ptr() as usize,
            self.scratch.e_out.as_ptr() as usize,
            self.scratch.partials.as_ptr() as usize,
            self.scratch.output.as_ptr() as usize,
        ]
    }

    pub fn execute(&self) -> Result<(), MetalError> {
        self.execute_beside_with_step(&BlockClaims::new(self.e_out_length), self.e_out_length)
    }

    pub(crate) fn execute_beside(&self, claims: &BlockClaims) -> Result<(), MetalError> {
        self.execute_beside_with_step(claims, self.paired.max_blocks_per_command)
    }

    fn execute_beside_with_step(
        &self,
        claims: &BlockClaims,
        step: usize,
    ) -> Result<(), MetalError> {
        self.filled_slots.set(None);
        let slots = autoreleasepool(|| {
            let mut in_flight = InFlightCommands::new();
            let mut slots = 0;
            while let Some(blocks) = claims.claim_device(step) {
                let command_buffer = create_command_buffer(&self.context.queue)?;
                self.encode_paired_blocks(&command_buffer, blocks, slots)?;
                in_flight.push(
                    commit_command_buffer(&self.context.queue, command_buffer),
                    (),
                );
                slots += 1;
                if in_flight.len() > 1 {
                    if let Some((previous, ())) = in_flight.pop() {
                        previous.wait_until_completed();
                        validate_completed_command(&previous)?;
                    }
                }
            }
            while let Some((last, ())) = in_flight.pop() {
                last.wait_until_completed();
                validate_completed_command(&last)?;
            }
            Ok::<usize, MetalError>(slots)
        })
        .inspect_err(|_| claims.close())?;
        self.filled_slots.set(Some(slots));
        Ok(())
    }

    fn encode_paired_blocks(
        &self,
        command_buffer: &CommandBufferRef,
        blocks: Range<usize>,
        slot: usize,
    ) -> Result<(), MetalError> {
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| MetalError::InputTooLong(v));
        let plan = &self.paired;
        let total_bytes_usize = plan.byte_to_logical.len();
        let (rows, total_bytes, e_in_length, e_out_length, num_tgs, x_out_base) = (
            to_u32(self.rows_buf.len())?,
            to_u32(total_bytes_usize)?,
            to_u32(self.e_in_length)?,
            to_u32(blocks.len())?,
            to_u32(blocks.len().clamp(1, PAIRED_MAX_PARTIAL_SLOTS))?,
            to_u32(blocks.start)?,
        );

        let descriptor = ComputePassDescriptor::new();
        descriptor.set_dispatch_type(MTLDispatchType::Concurrent);
        let tile_encoder = &create_compute_encoder_with_descriptor(command_buffer, descriptor)?;
        tile_encoder.set_buffer(0, Some(self.rows_buf.buffer()), 0);
        tile_encoder.set_buffer(1, Some(&self.scratch.e_in), 0);
        tile_encoder.set_buffer(2, Some(&self.scratch.e_out), 0);
        tile_encoder.set_buffer(3, Some(&self.scratch.partials), 0);
        for tile in &plan.tiles {
            tile_encoder.set_compute_pipeline_state(&self.tile_pipelines[tile.kind as usize]);
            set_inline_bytes(
                tile_encoder,
                4,
                &PairedTileParams {
                    rows,
                    total_bytes,
                    e_in_length,
                    e_out_length,
                    x_out_base,
                    byte_offset: to_u32(tile.byte_offset)?,
                    bytes_in_tile: to_u32(tile.bytes_in_tile)?,
                    source_word: tile.source_word,
                    shifts: tile.shifts,
                    masks: tile.masks,
                    active_mask_lo: tile.active_mask_lo,
                    active_mask_hi: tile.active_mask_hi,
                    num_tgs,
                },
            );
            tile_encoder.set_threadgroup_memory_length(
                0,
                (tile.bytes_in_tile * PAIRED_BINS * ACCUMULATOR_WORDS * size_of::<u32>()) as u64,
            );
            tile_encoder.dispatch_thread_groups(
                MTLSize::new(u64::from(num_tgs), 1, 1),
                MTLSize::new(self.tile_threads_per_threadgroup as u64, 1, 1),
            );
        }
        tile_encoder.end_encoding();

        let finalize = &create_compute_encoder(command_buffer)?;
        finalize.set_compute_pipeline_state(&self.finalize_pipeline);
        finalize.set_buffer(0, Some(&self.scratch.partials), 0);
        finalize.set_buffer(
            1,
            Some(&self.scratch.output),
            (slot * total_bytes_usize * PAIRED_BINS * size_of::<Fp128>()) as u64,
        );
        set_inline_bytes(
            finalize,
            2,
            &PairedFinalizeParams {
                total_bytes,
                e_out_length: num_tgs,
            },
        );
        finalize.set_threadgroup_memory_length(
            0,
            (self.finalize_threads_per_threadgroup * size_of::<Fp128>()) as u64,
        );
        finalize.dispatch_thread_groups(
            MTLSize::new(total_bytes_usize as u64, 1, 1),
            MTLSize::new(self.finalize_threads_per_threadgroup as u64, 1, 1),
        );
        finalize.end_encoding();
        Ok(())
    }

    pub fn read_masses(&self) -> Result<Vec<AkitaField>, MetalError> {
        let slots = self.filled_slots.get().ok_or(MetalError::NotExecuted)?;
        let plan = &self.paired;
        let slot_elements = plan.byte_to_logical.len() * PAIRED_BINS;
        // SAFETY: `output` holds `OUTPUT_SLOTS * slot_elements` fields and `slots` commands completed.
        let values = unsafe {
            slice::from_raw_parts(
                self.scratch.output.contents().cast::<Fp128>(),
                slots * slot_elements,
            )
        };
        let mut byte_sums = vec![AkitaField::zero(); slot_elements];
        for (slot, chunk) in values.chunks_exact(slot_elements).enumerate() {
            for (bin, (acc, value)) in byte_sums.iter_mut().zip(chunk).enumerate() {
                if !value.is_canonical(self.context.offset) {
                    return Err(MetalError::NonCanonicalInput {
                        side: "Booleanity address output",
                        index: slot * slot_elements + bin,
                        offset: self.context.offset,
                    });
                }
                *acc += value.into_jolt_field();
            }
        }
        let mut output = vec![AkitaField::zero(); self.polys * 16];
        for (byte_index, byte_sum) in byte_sums.as_chunks::<PAIRED_BINS>().0.iter().enumerate() {
            let (lo, hi, keep_zero) = plan.byte_to_logical[byte_index];
            let limit = if hi.is_none() { 16 } else { PAIRED_BINS };
            for (logical, shift) in [(lo, 0u8), (hi, 4u8)] {
                let Some(logical_index) = logical else {
                    continue;
                };
                let dst = &mut output[logical_index * 16..(logical_index + 1) * 16];
                for (bin, &weight) in byte_sum[..limit].iter().enumerate() {
                    let digit = (bin >> shift) & 15;
                    if digit != 0 || keep_zero {
                        dst[digit] += weight;
                    }
                }
            }
        }
        Ok(output)
    }
}

const _: () = assert!(size_of::<PairedTileParams>() == 76);
const _: () = assert!(size_of::<PairedFinalizeParams>() == 8);

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use jolt_field::{Prime128Offset6A23801F as AkitaField, Ring};
    use jolt_witness::witnesses::FusedInc;

    use super::*;
    use crate::metal::solinas::BooleanityRow;
    use crate::optimized::constant_suffix::ConstantSuffix;
    use crate::optimized::instruction_read_raf::InstructionCycleRow;
    use crate::optimized::one_hot_histograms::{
        pushforwards, pushforwards_beside, FamilySelectors, SharedRows,
    };

    fn family_selectors(lookup: u32, bc: u32, ram: u32) -> Vec<BooleanitySelector> {
        (0..lookup)
            .rev()
            .map(|c| BooleanitySelector::Lookup { shift: 4 * c })
            .chain(
                (0..bc)
                    .rev()
                    .map(|c| BooleanitySelector::Bytecode { shift: 4 * c }),
            )
            .chain(
                (0..ram)
                    .rev()
                    .map(|c| BooleanitySelector::Ram { shift: 4 * c }),
            )
            .collect()
    }

    fn rows(count: usize) -> Vec<BooleanityRow> {
        let mut s = 0xa11a_5eed_0123_4567u128;
        (0..count)
            .map(|row| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 43;
                BooleanityRow::new(
                    s,
                    (!row.is_multiple_of(7)).then_some(((s >> 61) as u64) & 0x00ff_ffff_ffff_fffe),
                    (!row.is_multiple_of(11)).then_some((s as u64) & (u32::MAX as u64 - 1)),
                    0,
                )
                .unwrap()
            })
            .collect()
    }

    fn fields(count: usize, mut state: u64) -> Vec<AkitaField> {
        (0..count)
            .map(|_| {
                state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut v = state;
                v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                v ^= v >> 31;
                AkitaField::from_u128(u128::from(v) | ((u128::from(!v) << 64) & (u128::MAX >> 1)))
            })
            .collect()
    }

    fn cycle_row(lookup: u128, pc: usize, ram: Option<u64>) -> InstructionCycleRow {
        InstructionCycleRow::new(lookup, None, false, pc, ram, FusedInc(0))
    }

    fn resident(ctx: &SolinasMetal, rows: &[InstructionCycleRow]) -> BooleanityRows {
        let rows: Vec<_> = rows
            .iter()
            .map(|row| {
                BooleanityRow::new(
                    row.lookup_index(),
                    Some(row.bytecode_pc() as u64),
                    row.remapped_ram_address(),
                    0,
                )
                .unwrap()
            })
            .collect();
        ctx.prepare_booleanity_rows(&rows).unwrap()
    }

    fn cpu_selectors((lookup, bc, ram): (u32, u32, u32)) -> FamilySelectors {
        FamilySelectors::new::<AkitaField>((lookup as usize, bc as usize, ram as usize), 4).unwrap()
    }

    /// The host pushforward that the device kernel replaces, over the same rows.
    fn cpu_masses(
        rows: &[InstructionCycleRow],
        counts: (u32, u32, u32),
        point: &[AkitaField],
    ) -> Vec<AkitaField> {
        let host = ConstantSuffix::new(rows.to_vec(), rows.len());
        pushforwards(&host, point, &cpu_selectors(counts), 16, true)
            .unwrap()
            .concat()
    }

    fn prepare_with(
        ctx: &SolinasMetal,
        resident: BooleanityRows,
        selectors: &[BooleanitySelector],
        e_in: &[AkitaField],
        e_out: &[AkitaField],
        tile_threads: usize,
    ) -> BooleanityAddressPushforward {
        ctx.prepare_booleanity_address_pushforward_with_weights(
            resident,
            selectors,
            4,
            e_in,
            e_out,
            BooleanityAddressPushforwardConfig {
                inner_log2: e_in.len().trailing_zeros() as usize,
                tile_threads_per_threadgroup: Some(tile_threads),
                finalize_threads_per_threadgroup: Some(256),
            },
        )
        .unwrap()
    }

    fn prepare_at(
        ctx: &SolinasMetal,
        resident: BooleanityRows,
        (lookup, bc, ram): (u32, u32, u32),
        point: &[AkitaField],
        inner_log2: usize,
        tile_threads: usize,
    ) -> BooleanityAddressPushforward {
        ctx.prepare_booleanity_address_pushforward(
            resident,
            &family_selectors(lookup, bc, ram),
            4,
            point,
            BooleanityAddressPushforwardConfig {
                inner_log2,
                tile_threads_per_threadgroup: Some(tile_threads),
                finalize_threads_per_threadgroup: Some(256),
            },
        )
        .unwrap()
    }

    #[test]
    fn paired_kernels_match_cpu_across_shapes_tg_widths_sub_simd_and_multiblock() {
        let ctx = SolinasMetal::for_akita().unwrap();
        let counts = (32, 5, 7);
        let test_rows: Vec<_> = (0..(1usize << 15))
            .map(|i| {
                let (sg, lane) = (i / 32, (i & 31) as u64);
                let ram = match sg % 4 {
                    0 => (lane % 2 == 0).then_some(0xf000_0000 | lane),
                    1 => (lane % 3 != 0).then_some(0x0003_0000 | lane),
                    2 => Some(0x0704_0506 ^ lane),
                    _ => None,
                };
                let pc = match sg % 3 {
                    0 => 0x0002_0500 | lane,
                    1 if lane % 2 == 0 => 0x0000_0300 | lane,
                    _ => 0,
                };
                let lookup = if sg % 5 == 0 {
                    0u128
                } else {
                    let lo = (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(13);
                    let hi = (i as u64)
                        .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                        .wrapping_add(29);
                    (u128::from(hi) << 64) | u128::from(lo)
                };
                cycle_row(lookup, pc as usize, ram)
            })
            .collect();
        let resident_rows = resident(&ctx, &test_rows);
        let point = fields(15, 0x1122_3344_5566_7788);
        let expected = cpu_masses(&test_rows, counts, &point);

        for tile_threads in [64, 512] {
            let inv = prepare_at(&ctx, resident_rows.clone(), counts, &point, 6, tile_threads);
            inv.execute().unwrap();
            assert_eq!(
                inv.read_masses().unwrap(),
                expected,
                "tile_threads={tile_threads}"
            );
        }

        let shared_rows = 259 * 64;
        let inv = prepare_at(&ctx, resident_rows, counts, &point, 6, 256);
        inv.execute_beside(&BlockClaims::new(259)).unwrap();
        let host = pushforwards_beside(
            &ConstantSuffix::new(test_rows.clone(), test_rows.len()),
            &point,
            &cpu_selectors(counts),
            16,
            true,
            Some(SharedRows {
                rows: shared_rows,
                claim: &|| None::<Range<usize>>,
            }),
        )
        .unwrap();
        let merged: Vec<_> = inv
            .read_masses()
            .unwrap()
            .into_iter()
            .zip(host.into_iter().flatten())
            .map(|(device, host)| device + host)
            .collect();
        assert_eq!(merged, expected);

        let sub_rows = &test_rows[..2048];
        let sub_res = resident(&ctx, sub_rows);
        let sub_point = &point[4..];
        for (bc, ram) in [(1, 1), (4, 5), (5, 7), (8, 8)] {
            let inv = prepare_at(&ctx, sub_res.clone(), (0, bc, ram), sub_point, 6, 256);
            inv.execute().unwrap();
            assert_eq!(
                inv.read_masses().unwrap(),
                cpu_masses(sub_rows, (0, bc, ram), sub_point)
            );
        }

        let tiny_rows = &test_rows[..16];
        let tiny_point = &point[11..];
        let inv = prepare_at(
            &ctx,
            resident(&ctx, tiny_rows),
            (0, 2, 3),
            tiny_point,
            2,
            256,
        );
        inv.execute().unwrap();
        assert_eq!(
            inv.read_masses().unwrap(),
            cpu_masses(tiny_rows, (0, 2, 3), tiny_point)
        );
    }

    #[test]
    fn paired_specialized_kernels_handle_maximal_carry_single_hot_bin() {
        let ctx = SolinasMetal::for_akita().unwrap();
        let near_modulus = AkitaField::from_u128(u128::MAX - 0x6a23_801f);
        let counts = (32, 5, 7);
        // Hits c1 = c3 = 65,535 in the packed 16-bit SoA-5 carry word (`e_in = 65,536`).
        let hot_row = cycle_row(
            0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10u128,
            0x0001_0203,
            Some(5),
        );
        let test_rows = vec![hot_row; 1 << 16];
        let (e_in, e_out) = (vec![near_modulus; 1 << 16], vec![near_modulus]);
        let inv = prepare_with(
            &ctx,
            resident(&ctx, &test_rows),
            &family_selectors(counts.0, counts.1, counts.2),
            &e_in,
            &e_out,
            256,
        );
        inv.execute().unwrap();
        // Every row is the hot row, so the masses are the row's unit-weight
        // pushforward scaled by the total weight 2^16 * near_modulus^2.
        let scale = AkitaField::from_u64(1 << 16) * near_modulus * near_modulus;
        let expected: Vec<_> = cpu_masses(&[hot_row; 2], counts, &[AkitaField::zero()])
            .into_iter()
            .map(|mass| mass * scale)
            .collect();
        assert_eq!(inv.read_masses().unwrap(), expected);
    }

    #[test]
    fn execute_beside_drains_queued_command_when_previous_fails() {
        use crate::metal::solinas::fault_injection::FailNextCommitGuard;

        let ctx = SolinasMetal::for_akita().unwrap();
        let inv = prepare_with(
            &ctx,
            ctx.prepare_booleanity_rows(&rows(1 << 14)).unwrap(),
            &family_selectors(0, 2, 2),
            &fields(1 << 12, 13),
            &fields(4, 29),
            256,
        );
        let fail = FailNextCommitGuard::fail_at(&ctx, 1);
        let err = inv
            .execute_beside_with_step(&BlockClaims::new(4), 1)
            .unwrap_err();
        assert!(matches!(err, MetalError::CommandFailed(_)), "got {err:?}");
        assert_eq!((fail.injected_count(), fail.drained_on_drop()), (1, 1));
    }

    #[test]
    fn pushforward_scratch_pool_reuses_isolates_and_clears_stale_partials() {
        let ctx = SolinasMetal::for_akita().unwrap();
        let big_rows = rows(1 << 12);
        let big_res = ctx.prepare_booleanity_rows(&big_rows).unwrap();
        let zero_res = ctx
            .prepare_booleanity_rows(&[BooleanityRow::default(); 256])
            .unwrap();
        let (big_sel, small_sel) = (family_selectors(32, 4, 5), family_selectors(32, 3, 4));
        let (big_ei, big_eo) = (fields(1024, 7), fields(4, 11));
        let (small_ei, small_eo) = (fields(64, 13), fields(4, 17));

        let inv_big = prepare_with(&ctx, big_res.clone(), &big_sel, &big_ei, &big_eo, 256);
        let big_ids = inv_big.static_buffer_identities();
        inv_big.execute().unwrap();
        let big_masses = inv_big.read_masses().unwrap();
        drop(inv_big);

        let inv_small = prepare_with(&ctx, zero_res, &small_sel, &small_ei, &small_eo, 256);
        assert_eq!(inv_small.static_buffer_identities(), big_ids);
        inv_small.execute().unwrap();
        assert_eq!(
            inv_small.read_masses().unwrap(),
            vec![AkitaField::zero(); small_sel.len() * 16]
        );

        let inv_conc = prepare_with(&ctx, big_res, &big_sel, &big_ei, &big_eo, 256);
        assert!(!inv_conc
            .static_buffer_identities()
            .iter()
            .any(|id| big_ids.contains(id)));
        inv_conc.execute().unwrap();
        assert_eq!(inv_conc.read_masses().unwrap(), big_masses);

        let grow_ctx = SolinasMetal::for_akita().unwrap();
        let tiny_res = grow_ctx.prepare_booleanity_rows(&big_rows[..128]).unwrap();
        let tiny_sel = family_selectors(0, 0, 1);
        let (tiny_ei, tiny_eo) = (fields(64, 23), fields(2, 29));
        let inv_tiny = prepare_with(
            &grow_ctx,
            tiny_res.clone(),
            &tiny_sel,
            &tiny_ei,
            &tiny_eo,
            256,
        );
        let tiny_ids = inv_tiny.static_buffer_identities();
        drop(inv_tiny);

        let grow_big_res = grow_ctx.prepare_booleanity_rows(&big_rows).unwrap();
        let inv_grown = prepare_with(
            &grow_ctx,
            grow_big_res.clone(),
            &big_sel,
            &big_ei,
            &big_eo,
            256,
        );
        let grown_ids = inv_grown.static_buffer_identities();
        assert_ne!(grown_ids[3], tiny_ids[3]);
        inv_grown.execute().unwrap();
        assert_eq!(inv_grown.read_masses().unwrap(), big_masses);

        let inv_tiny2 = prepare_with(&grow_ctx, tiny_res, &tiny_sel, &tiny_ei, &tiny_eo, 256);
        drop(inv_grown);
        drop(inv_tiny2);
        let inv_after = prepare_with(&grow_ctx, grow_big_res, &big_sel, &big_ei, &big_eo, 256);
        assert_eq!(inv_after.static_buffer_identities(), grown_ids);
        inv_after.execute().unwrap();
        assert_eq!(inv_after.read_masses().unwrap(), big_masses);
        drop((inv_conc, inv_small));
    }
}
