use std::{ffi::c_void, mem::size_of, ops::Range, slice, sync::Arc};

use jolt_field::Prime128Offset6A23801F as AkitaField;
use metal::{objc::rc::autoreleasepool, Buffer, MTLResourceOptions, MTLSize, NSRange};

use crate::metal::solinas::booleanity::{byte_length, write_fields};
use crate::metal::solinas::runtime::{InFlightCommand, NoCopyBuffer};
use crate::metal::solinas::{
    allocate_buffer, commit_command_buffer, create_blit_encoder, create_command_buffer,
    create_compute_encoder, set_inline_bytes, validate_completed_command, Fp128, FusedColumns,
    MetalError, SolinasMetal, AKITA_OFFSET_6A23801F,
};
use crate::optimized::{
    constant_suffix::ConstantSuffix, instruction_read_raf::InstructionCycleRow,
};

const SAME_POINT_THREADS: usize = 256;
const SAME_POINT_REDUCE_THREADS: usize = 256;
const SAME_POINT_MAX_TGS: usize = 512;
const SAME_POINT_MAX_PREFIX_ROWS: usize = 1 << 30;
const SAME_POINT_MAX_ADDRESSES: usize = 1 << 16;
const SAME_POINT_SOA6_WORDS: usize = 6;
const SAME_POINT_TARGET_SHARD_ELEMS: usize = 16 * 8192;

const MULTI_POINT_ROWS_PIPELINE: &str = "solinas_bytecode_address_multi_point_rows";
const MULTI_POINT_COLUMNS_PIPELINE: &str = "solinas_bytecode_address_multi_point_columns";
const MULTI_POINT_REDUCE_PIPELINE: &str = "solinas_bytecode_address_multi_point_reduce";
pub(crate) const MULTI_POINT_MAX_POINTS: usize = 6;
pub(crate) const MULTI_POINT_MAX_TABLES: usize = 8;
const MULTI_POINT_SOA5_WORDS: usize = 5;
const MULTI_POINT_TG_SLOTS: usize = 256;
const MULTI_POINT_TG_SLOTS_WIDE: usize = 128;
/// Matches 16-bit per-block carry counters in `solinas_soa5_add_tg`.
const MULTI_POINT_MAX_E_IN_LEN: usize = u16::MAX as usize;
const APPLE_SILICON_PAGE_BYTES: usize = 16 * 1024;

const _: () = assert!(size_of::<InstructionCycleRow>() == 5 * size_of::<u64>());
const _: () = assert!(MULTI_POINT_TG_SLOTS.is_power_of_two());
const _: () = assert!(MULTI_POINT_TG_SLOTS_WIDE.is_power_of_two());

#[repr(C)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct BytecodeMultiPointParams {
    row_begin: u32,
    row_end: u32,
    first_block: u32,
    num_blocks: u32,
    e_in_length: u32,
    addresses: u32,
    num_shards: u32,
    num_tgs: u32,
    num_points: u32,
    num_tables: u32,
    point_tables: u32,
    word_offset: u32,
    tg_slots: u32,
}

const _: [(); 52] = [(); size_of::<BytecodeMultiPointParams>()];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PointTables {
    Base,
    Weighted,
    Both,
}

impl PointTables {
    pub(crate) const fn count(self) -> usize {
        match self {
            Self::Base | Self::Weighted => 1,
            Self::Both => 2,
        }
    }

    const fn bits(self) -> u32 {
        match self {
            Self::Base => 1,
            Self::Weighted => 2,
            Self::Both => 3,
        }
    }
}

pub(crate) struct MultiPointRequest<'a> {
    pub(crate) e_in: &'a [AkitaField],
    pub(crate) e_out: &'a [AkitaField],
    pub(crate) tables: PointTables,
}

struct RowsInterior {
    start: usize,
    bytes: usize,
    rows: Range<usize>,
    word_offset: usize,
}

impl RowsInterior {
    fn of(address: usize, prefix_len: usize) -> Option<Self> {
        let row_bytes = size_of::<InstructionCycleRow>();
        let start = address.checked_next_multiple_of(APPLE_SILICON_PAGE_BYTES)?;
        let end = address.checked_add(prefix_len.checked_mul(row_bytes)?)?
            / APPLE_SILICON_PAGE_BYTES
            * APPLE_SILICON_PAGE_BYTES;
        let first = (start - address).div_ceil(row_bytes);
        let last = end.checked_sub(address)? / row_bytes;
        if end <= start || last <= first {
            return None;
        }
        let head = address + first * row_bytes - start;
        head.is_multiple_of(size_of::<u64>()).then(|| Self {
            start,
            bytes: end - start,
            rows: first..last,
            word_offset: head / size_of::<u64>(),
        })
    }
}

enum MultiPointInputOwner {
    Rows(Arc<NoCopyBuffer>),
    Columns(FusedColumns),
}

/// `command_buffer` is declared first so `Drop` waits for completion before releasing inputs.
pub(crate) struct BytecodeMultiPointInFlight {
    command_buffer: InFlightCommand,
    _input: MultiPointInputOwner,
    _e_in: Buffer,
    _e_out: Buffer,
    _dev_tables: Buffer,
    status: Buffer,
    output: Buffer,
    tables: usize,
    capacity: usize,
    offset: u32,
    covered: Range<usize>,
}

// SAFETY: moved across threads once; `command_buffer` drops first and waits for completion
// before any referenced buffer is released, and `status`/`output` are read only after waiting.
unsafe impl Send for BytecodeMultiPointInFlight {}

pub(crate) enum BytecodeMultiPointFinish {
    Ready(BytecodeMultiPointOutput),
    ExceededCapacity { largest_pc: usize },
}

impl BytecodeMultiPointInFlight {
    pub(crate) fn covered(&self) -> Range<usize> {
        self.covered.clone()
    }

    pub(crate) fn finish(self) -> Result<BytecodeMultiPointFinish, MetalError> {
        let command = self.command_buffer.wait().ok_or(MetalError::NotExecuted)?;
        validate_completed_command(&command)?;
        // SAFETY: `status` holds `[u32; 2]` and the command has completed.
        let [out_of_domain, largest_pc] = unsafe { *self.status.contents().cast::<[u32; 2]>() };
        match out_of_domain {
            0 => Ok(BytecodeMultiPointFinish::Ready(BytecodeMultiPointOutput {
                output: self.output.clone(),
                tables: self.tables,
                capacity: self.capacity,
                offset: self.offset,
                largest_pc: largest_pc as usize,
            })),
            1 => Ok(BytecodeMultiPointFinish::ExceededCapacity {
                largest_pc: largest_pc as usize,
            }),
            _ => Err(MetalError::InputTooLong(self.capacity)),
        }
    }
}

pub(crate) struct BytecodeMultiPointOutput {
    output: Buffer,
    tables: usize,
    capacity: usize,
    offset: u32,
    largest_pc: usize,
}

impl BytecodeMultiPointOutput {
    pub(crate) const fn largest_pc(&self) -> usize {
        self.largest_pc
    }

    pub(crate) fn tables(&self, addresses: usize) -> Result<Vec<Vec<AkitaField>>, MetalError> {
        if addresses > self.capacity {
            return Err(MetalError::InputTooLong(addresses));
        }
        // SAFETY: `output` holds `tables * capacity` `Fp128`s written by the completed command.
        let raw = unsafe {
            slice::from_raw_parts(
                self.output.contents().cast::<Fp128>(),
                self.tables * self.capacity,
            )
        };
        raw.chunks_exact(self.capacity)
            .map(|table| {
                table[..addresses]
                    .iter()
                    .enumerate()
                    .map(|(index, value)| {
                        value
                            .is_canonical(self.offset)
                            .then(|| value.into_jolt_field())
                            .ok_or(MetalError::NonCanonicalOutput {
                                index,
                                offset: self.offset,
                            })
                    })
                    .collect()
            })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum PushforwardQueue {
    Main,
    Beside,
}

impl SolinasMetal {
    fn launch_multi_point(
        &self,
        queue: PushforwardQueue,
        covered: Range<usize>,
        word_offset: usize,
        points: &[MultiPointRequest<'_>],
        capacity: usize,
        input: MultiPointInputOwner,
    ) -> Result<BytecodeMultiPointInFlight, MetalError> {
        if self.offset != AKITA_OFFSET_6A23801F {
            return Err(MetalError::UnexpectedSolinasOffset {
                expected: AKITA_OFFSET_6A23801F,
                got: self.offset,
            });
        }
        let pipeline = self.compile_named_pipeline(match &input {
            MultiPointInputOwner::Rows(_) => MULTI_POINT_ROWS_PIPELINE,
            MultiPointInputOwner::Columns(_) => MULTI_POINT_COLUMNS_PIPELINE,
        })?;
        let reduce_pipeline = self.compile_named_pipeline(MULTI_POINT_REDUCE_PIPELINE)?;
        let max_tg_mem = self.device.max_threadgroup_memory_length();
        for (p, threads) in [
            (&pipeline, SAME_POINT_THREADS),
            (&reduce_pipeline, SAME_POINT_REDUCE_THREADS),
        ] {
            let limits = Self::limits(p);
            if threads > limits.max_total_threads_per_threadgroup {
                return Err(MetalError::InvalidThreadgroupWidth {
                    requested: threads,
                    execution_width: limits.thread_execution_width,
                    maximum: limits.max_total_threads_per_threadgroup,
                });
            }
            if limits.static_threadgroup_memory_length > max_tg_mem {
                return Err(MetalError::InvalidInstructionInputState(
                    "bytecode multi-point pipeline threadgroup memory exceeds device limit",
                ));
            }
        }

        let tables: usize = points.iter().map(|p| p.tables.count()).sum();
        let e_in_length = points.first().map_or(0, |p| p.e_in.len());
        if points.is_empty()
            || points.len() > MULTI_POINT_MAX_POINTS
            || tables > MULTI_POINT_MAX_TABLES
            || e_in_length == 0
            || points.iter().any(|p| p.e_in.len() != e_in_length)
            || capacity == 0
            || covered.is_empty()
        {
            return Err(MetalError::EmptyInput);
        }
        if e_in_length > MULTI_POINT_MAX_E_IN_LEN {
            return Err(MetalError::InputTooLong(e_in_length));
        }
        if capacity > SAME_POINT_MAX_ADDRESSES {
            return Err(MetalError::InputTooLong(capacity));
        }
        if covered.end > SAME_POINT_MAX_PREFIX_ROWS {
            return Err(MetalError::InputTooLong(covered.end));
        }
        let first_block = covered.start / e_in_length;
        let num_blocks = (covered.end - 1) / e_in_length + 1 - first_block;
        if let Some(short) = points
            .iter()
            .find(|p| p.e_out.len() < first_block + num_blocks)
        {
            return Err(MetalError::LengthMismatch {
                lhs: short.e_out.len(),
                rhs: first_block + num_blocks,
            });
        }
        let num_shards =
            (SAME_POINT_TARGET_SHARD_ELEMS / capacity).clamp(2, if tables > 4 { 8 } else { 16 });
        let num_tgs = num_blocks.clamp(1, SAME_POINT_MAX_TGS);
        let tg_slots = if tables > 4 {
            MULTI_POINT_TG_SLOTS_WIDE
        } else {
            MULTI_POINT_TG_SLOTS
        };
        let tg_mem_bytes = tg_slots
            .checked_add(
                tables
                    .checked_mul(MULTI_POINT_SOA5_WORDS)
                    .and_then(|v| v.checked_mul(tg_slots))
                    .ok_or(MetalError::InputTooLong(tg_slots))?,
            )
            .and_then(|w| w.checked_mul(size_of::<u32>()))
            .ok_or(MetalError::InputTooLong(tg_slots))? as u64;
        if Self::limits(&pipeline)
            .static_threadgroup_memory_length
            .saturating_add(tg_mem_bytes)
            > max_tg_mem
        {
            return Err(MetalError::InvalidInstructionInputState(
                "bytecode multi-point pipeline threadgroup memory exceeds device limit",
            ));
        }

        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| MetalError::InputTooLong(v));
        let params = BytecodeMultiPointParams {
            row_begin: to_u32(covered.start)?,
            row_end: to_u32(covered.end)?,
            first_block: to_u32(first_block)?,
            num_blocks: to_u32(num_blocks)?,
            e_in_length: to_u32(e_in_length)?,
            addresses: to_u32(capacity)?,
            num_shards: to_u32(num_shards)?,
            num_tgs: to_u32(num_tgs)?,
            num_points: to_u32(points.len())?,
            num_tables: to_u32(tables)?,
            point_tables: points
                .iter()
                .enumerate()
                .map(|(i, p)| p.tables.bits() << (2 * i))
                .sum(),
            word_offset: to_u32(word_offset)?,
            tg_slots: to_u32(tg_slots)?,
        };

        let (e_in_elements, e_out_elements, output_elements) = (
            points.len() * e_in_length,
            points.len() * num_blocks,
            tables * capacity,
        );
        let _ = (to_u32(e_in_elements)?, to_u32(e_out_elements)?);
        let dev_bytes = (tables * SAME_POINT_SOA6_WORDS * num_shards)
            .checked_mul(capacity)
            .and_then(|w| w.checked_mul(size_of::<u32>()))
            .ok_or(MetalError::InputTooLong(capacity))? as u64;
        let (e_in_bytes, e_out_bytes, output_bytes) = (
            byte_length::<Fp128>(e_in_elements)?,
            byte_length::<Fp128>(e_out_elements)?,
            byte_length::<Fp128>(output_elements)?,
        );
        for bytes in [e_in_bytes, e_out_bytes, dev_bytes, output_bytes] {
            self.validate_buffer_length(bytes)?;
        }

        let shared = MTLResourceOptions::StorageModeShared;
        let e_in_buffer = allocate_buffer(&self.device, e_in_bytes, shared)?;
        let e_out_buffer = allocate_buffer(&self.device, e_out_bytes, shared)?;
        let e_in_flat: Vec<_> = points.iter().flat_map(|p| p.e_in).copied().collect();
        let e_out_flat: Vec<_> = points
            .iter()
            .flat_map(|p| &p.e_out[first_block..first_block + num_blocks])
            .copied()
            .collect();
        write_fields(&e_in_buffer, e_in_elements, &e_in_flat)?;
        write_fields(&e_out_buffer, e_out_elements, &e_out_flat)?;
        let dev_tables = allocate_buffer(
            &self.device,
            dev_bytes,
            MTLResourceOptions::StorageModePrivate,
        )?;
        let status = allocate_buffer(&self.device, size_of::<[u32; 2]>() as u64, shared)?;
        // SAFETY: `status` is a fresh shared buffer of `[u32; 2]`.
        unsafe { *status.contents().cast::<[u32; 2]>() = [0; 2] };
        let output = allocate_buffer(&self.device, output_bytes, shared)?;

        let queue = match queue {
            PushforwardQueue::Main => &self.queue,
            PushforwardQueue::Beside => self.bytecode_pushforward_queue()?,
        };
        let command_buffer = create_command_buffer(queue)?;
        autoreleasepool(|| {
            let blit = &create_blit_encoder(&command_buffer)?;
            blit.fill_buffer(&dev_tables, NSRange::new(0, dev_bytes), 0);
            blit.end_encoding();

            let encoder = &create_compute_encoder(&command_buffer)?;
            encoder.set_compute_pipeline_state(&pipeline);
            let slot = match &input {
                MultiPointInputOwner::Rows(mapped) => {
                    encoder.set_buffer(0, Some(&**mapped), 0);
                    1
                }
                MultiPointInputOwner::Columns(columns) => {
                    let (packed, magnitudes, _) = columns.metal_buffers();
                    encoder.set_buffer(0, Some(packed), 0);
                    encoder.set_buffer(1, Some(magnitudes), 0);
                    2
                }
            };
            encoder.set_buffer(slot, Some(&e_in_buffer), 0);
            encoder.set_buffer(slot + 1, Some(&e_out_buffer), 0);
            encoder.set_buffer(slot + 2, Some(&dev_tables), 0);
            encoder.set_buffer(slot + 3, Some(&status), 0);
            set_inline_bytes(encoder, slot + 4, &params);
            encoder.set_threadgroup_memory_length(0, tg_mem_bytes);
            encoder.dispatch_thread_groups(
                MTLSize::new(u64::from(params.num_tgs), 1, 1),
                MTLSize::new(SAME_POINT_THREADS as u64, 1, 1),
            );

            encoder.set_compute_pipeline_state(&reduce_pipeline);
            encoder.set_buffer(0, Some(&dev_tables), 0);
            encoder.set_buffer(1, Some(&output), 0);
            set_inline_bytes(encoder, 2, &params);
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    output_elements.div_ceil(SAME_POINT_REDUCE_THREADS) as u64,
                    1,
                    1,
                ),
                MTLSize::new(SAME_POINT_REDUCE_THREADS as u64, 1, 1),
            );
            encoder.end_encoding();
            Ok::<_, MetalError>(())
        })?;

        Ok(BytecodeMultiPointInFlight {
            command_buffer: InFlightCommand::new(commit_command_buffer(queue, command_buffer)),
            _input: input,
            _e_in: e_in_buffer,
            _e_out: e_out_buffer,
            _dev_tables: dev_tables,
            status,
            output,
            tables,
            capacity,
            offset: self.offset,
            covered,
        })
    }

    pub(crate) fn launch_bytecode_multi_point_rows(
        &self,
        queue: PushforwardQueue,
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        points: &[MultiPointRequest<'_>],
        capacity: usize,
    ) -> Result<BytecodeMultiPointInFlight, MetalError> {
        let prefix_len = rows.prefix_len();
        if prefix_len > SAME_POINT_MAX_PREFIX_ROWS {
            return Err(MetalError::InputTooLong(prefix_len));
        }
        let interior = RowsInterior::of(rows.representatives().as_ptr() as usize, prefix_len)
            .ok_or(MetalError::EmptyInput)?;
        // SAFETY: RowsInterior::of bounds the aligned range to immutable rows
        // owned by the Arc. BytecodeMultiPointInFlight drains before dropping its input.
        let (mapped, _) = unsafe {
            self.shared_no_copy_buffer_with_options(
                Arc::clone(&rows),
                interior.start as *mut c_void,
                interior.bytes as u64,
                MTLResourceOptions::StorageModeShared
                    | MTLResourceOptions::HazardTrackingModeUntracked,
            )?
        };
        self.launch_multi_point(
            queue,
            interior.rows,
            interior.word_offset,
            points,
            capacity,
            MultiPointInputOwner::Rows(mapped),
        )
    }

    pub(crate) fn launch_bytecode_multi_point_columns(
        &self,
        queue: PushforwardQueue,
        columns: FusedColumns,
        prefix_len: usize,
        points: &[MultiPointRequest<'_>],
        capacity: usize,
    ) -> Result<BytecodeMultiPointInFlight, MetalError> {
        let (packed, magnitudes, cycles) = columns.metal_buffers();
        if prefix_len > cycles {
            return Err(MetalError::LengthMismatch {
                lhs: cycles,
                rhs: prefix_len,
            });
        }
        for (buf, elem) in [(packed, size_of::<u32>()), (magnitudes, size_of::<u64>())] {
            let needed = prefix_len
                .checked_mul(elem)
                .ok_or(MetalError::InputTooLong(prefix_len))?;
            if buf.length() < needed as u64 {
                return Err(MetalError::LengthMismatch {
                    lhs: buf.length() as usize,
                    rhs: needed,
                });
            }
        }
        self.launch_multi_point(
            queue,
            0..prefix_len,
            0,
            points,
            capacity,
            MultiPointInputOwner::Columns(columns),
        )
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Mutex, PoisonError};

    use jolt_field::{Ring as _, Zero as _};
    use jolt_witness::witnesses::FusedInc;
    use metal::{CommandBuffer, MTLCommandBufferStatus};

    use super::*;
    use crate::optimized::bytecode_read_raf::bytecode_cycle_column;

    const ROW_BYTES: usize = size_of::<InstructionCycleRow>();

    fn drop_rows(_: Vec<InstructionCycleRow>) {}

    fn rows_with(
        prefix_len: usize,
        f: impl Fn(usize) -> (usize, i128),
    ) -> Vec<InstructionCycleRow> {
        let mut rows = Vec::with_capacity(16_384);
        rows.extend((0..=prefix_len).map(|cycle| {
            let (pc, inc) = f(cycle);
            InstructionCycleRow::new(cycle as u128, None, false, pc, None, FusedInc(inc))
        }));
        rows
    }

    fn unwrap_ready(finish: BytecodeMultiPointFinish) -> BytecodeMultiPointOutput {
        match finish {
            BytecodeMultiPointFinish::Ready(output) => output,
            BytecodeMultiPointFinish::ExceededCapacity { .. } => unreachable!("expected Ready"),
        }
    }

    #[test]
    fn rows_interior_is_the_largest_run_of_whole_rows_inside_pages() {
        let page = APPLE_SILICON_PAGE_BYTES;
        for (address, prefix_len) in [
            (10 * page, 2000),
            (10 * page + 8, 2000),
            (10 * page + 16_376, 5000),
            (3 * page + 40, 1230),
        ] {
            let interior = RowsInterior::of(address, prefix_len).unwrap();
            let (first, last) = (interior.rows.start, interior.rows.end);
            assert!(interior.start.is_multiple_of(page) && interior.bytes.is_multiple_of(page));
            assert!(address + first * ROW_BYTES >= interior.start);
            assert!(
                address + last * ROW_BYTES <= interior.start + interior.bytes && last <= prefix_len
            );
            assert!(first == 0 || address + (first - 1) * ROW_BYTES < interior.start);
            assert!(address + (last + 1) * ROW_BYTES > interior.start + interior.bytes);
            assert_eq!(
                interior.start + interior.word_offset * size_of::<u64>(),
                address + first * ROW_BYTES
            );
        }
        assert!(RowsInterior::of(10 * page + 8, 400).is_none());
    }

    #[test]
    fn multi_point_pass_fails_on_a_pc_at_capacity() {
        let context = SolinasMetal::for_akita().unwrap();
        let capacity = 64;
        let rows = Arc::new(ConstantSuffix::new_pooled(
            rows_with(12_000, |c| {
                (
                    if c == 6000 {
                        capacity + 17
                    } else {
                        c % capacity
                    },
                    c as i128 + 1,
                )
            }),
            1 << 14,
            drop_rows,
        ));
        let (e_in, e_out) = (
            vec![AkitaField::from_u64(3); 128],
            vec![AkitaField::from_u64(5); 128],
        );
        let req = [MultiPointRequest {
            e_in: &e_in,
            e_out: &e_out,
            tables: PointTables::Both,
        }];
        let pass = context
            .launch_bytecode_multi_point_rows(
                PushforwardQueue::Beside,
                Arc::clone(&rows),
                &req,
                capacity,
            )
            .unwrap();
        assert!(pass.covered().contains(&6000));
        assert!(matches!(
            pass.finish(),
            Ok(BytecodeMultiPointFinish::ExceededCapacity { largest_pc }) if largest_pc == capacity + 17
        ));
        let output = unwrap_ready(
            context
                .launch_bytecode_multi_point_rows(
                    PushforwardQueue::Beside,
                    rows,
                    &req,
                    2 * capacity,
                )
                .unwrap()
                .finish()
                .unwrap(),
        );
        assert_eq!(output.largest_pc(), capacity + 17);
    }

    #[test]
    fn multi_point_rows_and_columns_match_cpu_across_spills_u64_mags_and_seven_tables() {
        let context = SolinasMetal::for_akita().unwrap();
        let (prefix_len, addresses) = (10_000, 1024);
        let reps = rows_with(prefix_len, |cycle| {
            let h = (cycle as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(13);
            let mag: u64 = match cycle % 4 {
                0 => 0,
                1 => (h & 0xffff_ffff) | 1,
                2 => h | (1u64 << 40),
                _ => u64::MAX,
            };
            let inc = i128::from(mag);
            (
                (h as usize >> 5) % addresses,
                if (h >> 63) == 0 { inc } else { -inc },
            )
        });
        let rows = Arc::new(ConstantSuffix::new_pooled(reps, 1 << 14, drop_rows));
        let columns = context
            .fill_fused_columns(rows.len(), |c| bytecode_cycle_column(&rows[c]))
            .unwrap();
        let field_vec = |len: usize, seed: u64| -> Vec<AkitaField> {
            (0..len)
                .map(|i| {
                    let lo = (i as u64)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(seed);
                    let hi = (i as u64)
                        .wrapping_mul(0xbf58_476d_1ce4_e5b9)
                        .wrapping_add(seed ^ 0x1234_5678);
                    AkitaField::from_u128((u128::from(hi) << 64) | u128::from(lo))
                })
                .collect()
        };
        let e_in: Vec<_> = (0..6).map(|p| field_vec(128, 1 + 2 * p)).collect();
        let e_out: Vec<_> = (0..6).map(|p| field_vec(128, 2 + 2 * p)).collect();
        let kinds = [
            PointTables::Base,
            PointTables::Base,
            PointTables::Base,
            PointTables::Weighted,
            PointTables::Both,
            PointTables::Weighted,
        ];
        let requests: Vec<_> = e_in
            .iter()
            .zip(&e_out)
            .zip(kinds)
            .map(|((e_in, e_out), tables)| MultiPointRequest {
                e_in,
                e_out,
                tables,
            })
            .collect();

        let col_pass = context
            .launch_bytecode_multi_point_columns(
                PushforwardQueue::Main,
                columns,
                prefix_len,
                &requests,
                addresses,
            )
            .unwrap();
        assert_eq!(col_pass.covered(), 0..prefix_len);
        let col_out = unwrap_ready(col_pass.finish().unwrap());
        let row_pass = context
            .launch_bytecode_multi_point_rows(
                PushforwardQueue::Beside,
                Arc::clone(&rows),
                &requests,
                addresses,
            )
            .unwrap();
        let covered = row_pass.covered();
        let row_out = unwrap_ready(row_pass.finish().unwrap());

        let cpu_range = |range: Range<usize>| {
            let mut expected = vec![vec![AkitaField::zero(); addresses]; 7];
            for cycle in range {
                let row = &rows[cycle];
                let (pc, inc, b, j) = (
                    row.bytecode_pc(),
                    row.fused_inc::<AkitaField>(),
                    cycle / 128,
                    cycle % 128,
                );
                let mut t = 0;
                for (p, kind) in kinds.into_iter().enumerate() {
                    let w = e_out[p][b] * e_in[p][j];
                    if matches!(kind, PointTables::Base | PointTables::Both) {
                        expected[t][pc] += w;
                        t += 1;
                    }
                    if matches!(kind, PointTables::Weighted | PointTables::Both) {
                        expected[t][pc] += w * inc;
                        t += 1;
                    }
                }
            }
            expected
        };
        assert_eq!(col_out.tables(addresses).unwrap(), cpu_range(0..prefix_len));
        assert_eq!(row_out.tables(addresses).unwrap(), cpu_range(covered));
    }

    #[test]
    fn dropping_a_pass_waits_for_the_device_before_releasing_the_rows() {
        static OBSERVED: Mutex<Option<CommandBuffer>> = Mutex::new(None);
        static RELEASED: AtomicBool = AtomicBool::new(false);
        static COMPLETED_AT_RELEASE: AtomicBool = AtomicBool::new(false);

        fn on_release(_: Vec<InstructionCycleRow>) {
            let status = OBSERVED
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
                .map(|c| c.status());
            COMPLETED_AT_RELEASE.store(
                status == Some(MTLCommandBufferStatus::Completed),
                Ordering::Release,
            );
            RELEASED.store(true, Ordering::Release);
        }

        let context = SolinasMetal::for_akita().unwrap();
        let rows = Arc::new(ConstantSuffix::new_pooled(
            rows_with(16_000, |c| (c % 4095, c as i128 + 1)),
            1 << 14,
            on_release,
        ));
        let (e_in, e_out) = (
            vec![AkitaField::from_u64(3); 128],
            vec![AkitaField::from_u64(5); 128],
        );
        let pass = context
            .launch_bytecode_multi_point_rows(
                PushforwardQueue::Main,
                Arc::clone(&rows),
                &[MultiPointRequest {
                    e_in: &e_in,
                    e_out: &e_out,
                    tables: PointTables::Base,
                }],
                4096,
            )
            .unwrap();
        *OBSERVED.lock().unwrap_or_else(PoisonError::into_inner) =
            pass.command_buffer.command_buffer_clone();
        drop(rows);
        assert!(!RELEASED.load(Ordering::Acquire));
        drop(pass);
        assert!(RELEASED.load(Ordering::Acquire));
        assert!(COMPLETED_AT_RELEASE.load(Ordering::Acquire));
    }
}
