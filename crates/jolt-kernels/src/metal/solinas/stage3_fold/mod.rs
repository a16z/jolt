use std::mem::size_of;
use std::panic::resume_unwind;
use std::slice;
use std::sync::{Arc, Mutex, MutexGuard};

use jolt_field::{Prime128Offset6A23801F as AkitaField, Ring as _, Zero as _};
use jolt_poly::{EqPlusOnePrefixSuffix, EqPolynomial};
use jolt_riscv::{CircuitFlags, JoltTraceRow, TraceRowDeviceLayout};
use metal::{
    objc::rc::autoreleasepool, Buffer, CommandBuffer, ComputePipelineState, MTLCommandBufferStatus,
    MTLResourceOptions, MTLSize,
};

use super::runtime::InFlightCommand;
use super::{
    allocate_buffer, commit_command_buffer, create_command_buffer, create_compute_encoder,
    set_inline_bytes, validate_completed_command, Fp128, MetalError, SolinasMetal, TracePlane,
    AKITA_OFFSET_6A23801F,
};
use crate::optimized::registers_claim_reduction::ClaimReductionFolds;
use crate::optimized::spartan_shift::ShiftFolds;

const STAGE3_TRACE_FOLD_PIPELINE: &str = "solinas_stage3_trace_fold";
const STAGE3_EARLY_PARTIAL_PIPELINE: &str = "solinas_stage3_early_folds_partial";
const STAGE3_EARLY_REDUCE_PIPELINE: &str = "solinas_stage3_early_folds_reduce";
const STAGE3_TRACE_FOLD_COLUMNS: usize = 8;
const STAGE3_EARLY_FOLD_COLUMNS: usize = 11;
const STAGE3_EARLY_STRIPES: usize = 16;
const STAGE3_EARLY_PARTIAL_THREADS: usize = 64;
const STAGE3_EARLY_REDUCE_THREADS: usize = 256;
const STAGE3_SHIFT_COLUMNS: usize = 5;
const STAGE3_REGISTERS_COLUMNS: usize = 3;
const STAGE3_FOLD_THREADS: usize = 128;
const SIMD_WIDTH: usize = 32;

/// Layout matches `Stage3EarlyFoldParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stage3EarlyFoldParams {
    physical_rows: u32,
    width: u32,
    live_high: u32,
    stripe_rows: u32,
    stripes: u32,
    load_bit: u32,
    store_bit: u32,
    virtual_bit: u32,
    first_bit: u32,
    _pad: u32,
}

/// Layout matches `Stage3TraceFoldParams` in `shader.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Stage3TraceFoldParams {
    physical_rows: u32,
    prefix_elements: u32,
    suffix_elements: u32,
    live_chunks: u32,
    load_bit: u32,
    store_bit: u32,
    virtual_bit: u32,
    first_bit: u32,
}

const _: () = assert!(size_of::<Stage3EarlyFoldParams>() == 40);
const _: () = assert!(size_of::<Stage3TraceFoldParams>() == 32);

pub(crate) struct Stage3TraceFolds {
    pub(crate) shift: Option<[Vec<AkitaField>; STAGE3_SHIFT_COLUMNS]>,
    pub(crate) registers: Option<[Vec<AkitaField>; STAGE3_REGISTERS_COLUMNS]>,
}

struct CachedFolds {
    r_prefix: Vec<AkitaField>,
    folds: Stage3TraceFolds,
}

fn lock_or_unwind<'a, T>(mutex: &'a Mutex<T>, label: &'static str) -> MutexGuard<'a, T> {
    mutex
        .lock()
        .unwrap_or_else(|_| resume_unwind(Box::new(label)))
}

fn peer_failure_error(
    status: Option<MTLCommandBufferStatus>,
    fallback: &'static str,
) -> MetalError {
    status.map_or(
        MetalError::InvalidInstructionInputState(fallback),
        MetalError::CommandFailed,
    )
}

fn error_status(error: &MetalError) -> Option<MTLCommandBufferStatus> {
    match error {
        MetalError::CommandFailed(status) => Some(*status),
        _ => None,
    }
}

fn checked_bytes<T>(count: usize) -> Result<u64, MetalError> {
    count
        .checked_mul(size_of::<T>())
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or(MetalError::InputTooLong(count))
}

fn checked_u32(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| MetalError::InputTooLong(value))
}

fn trace_flag_bits() -> (u32, u32, u32, u32) {
    (
        TraceRowDeviceLayout::LOAD_BIT,
        TraceRowDeviceLayout::STORE_BIT,
        TraceRowDeviceLayout::circuit_flag_bit(CircuitFlags::VirtualInstruction),
        TraceRowDeviceLayout::circuit_flag_bit(CircuitFlags::IsFirstInSequence),
    )
}

/// # Safety
/// `buffer` must be shared storage of at least `values.len()` `Fp128` elements
/// with a non-null host pointer, and no GPU command or other host view may
/// access it during this call.
unsafe fn write_fp128s(buffer: &Buffer, values: &[AkitaField]) {
    // SAFETY: the caller's contract.
    let dst = unsafe { slice::from_raw_parts_mut(buffer.contents().cast::<Fp128>(), values.len()) };
    for (slot, value) in dst.iter_mut().zip(values) {
        *slot = Fp128::from_jolt_field(value);
    }
}

enum Stage3FoldState {
    Empty,
    Ready(Box<CachedFolds>),
    CapacityRefused,
    Failed(Option<MTLCommandBufferStatus>),
}

pub(crate) struct Stage3FoldShare {
    context: Arc<SolinasMetal>,
    log_t: usize,
    plane: Mutex<Option<TracePlane>>,
    cached: Mutex<Stage3FoldState>,
}

impl Stage3FoldShare {
    pub(crate) fn new(context: Arc<SolinasMetal>, plane: TracePlane, log_t: usize) -> Self {
        Self {
            context,
            log_t,
            plane: Mutex::new(Some(plane)),
            cached: Mutex::new(Stage3FoldState::Empty),
        }
    }

    fn take_with<T>(
        &self,
        r_prefix: &[AkitaField],
        overlap: &mut dyn FnMut(),
        extract: impl FnOnce(&mut Stage3TraceFolds) -> Option<T>,
    ) -> Result<Option<T>, MetalError> {
        let mut cached = lock_or_unwind(&self.cached, "Stage3FoldShare state mutex poisoned");
        match &mut *cached {
            Stage3FoldState::Empty => {
                let Some(plane) =
                    lock_or_unwind(&self.plane, "Stage3FoldShare plane mutex poisoned").take()
                else {
                    return Ok(None);
                };
                match self
                    .context
                    .fold_stage3_trace_with_overlap(&plane, r_prefix, self.log_t, overlap)
                {
                    Ok(folds) => {
                        *cached = Stage3FoldState::Ready(Box::new(CachedFolds {
                            r_prefix: r_prefix.to_vec(),
                            folds,
                        }));
                    }
                    Err(error) if error.is_capacity_error() => {
                        *cached = Stage3FoldState::CapacityRefused;
                        return Ok(None);
                    }
                    Err(error) => {
                        *cached = Stage3FoldState::Failed(error_status(&error));
                        return Err(error);
                    }
                }
            }
            Stage3FoldState::CapacityRefused => return Ok(None),
            Stage3FoldState::Failed(status) => {
                return Err(peer_failure_error(
                    *status,
                    "Metal stage-3 trace fold failed on peer consumer",
                ));
            }
            Stage3FoldState::Ready(_) => {}
        }
        match &mut *cached {
            Stage3FoldState::Ready(entry) if entry.r_prefix == r_prefix => {
                Ok(extract(&mut entry.folds))
            }
            _ => Ok(None),
        }
    }

    pub(crate) fn take_shift_with_overlap(
        &self,
        r_prefix: &[AkitaField],
        overlap: &mut dyn FnMut(),
    ) -> Result<Option<[Vec<AkitaField>; STAGE3_SHIFT_COLUMNS]>, MetalError> {
        self.take_with(r_prefix, overlap, |folds| folds.shift.take())
    }

    pub(crate) fn take_registers(
        &self,
        r_prefix: &[AkitaField],
    ) -> Result<Option<[Vec<AkitaField>; STAGE3_REGISTERS_COLUMNS]>, MetalError> {
        self.take_with(r_prefix, &mut || {}, |folds| folds.registers.take())
    }
}

impl SolinasMetal {
    fn check_akita_offset(&self) -> Result<(), MetalError> {
        if self.offset != AKITA_OFFSET_6A23801F {
            return Err(MetalError::UnexpectedSolinasOffset {
                expected: AKITA_OFFSET_6A23801F,
                got: self.offset,
            });
        }
        Ok(())
    }

    fn alloc_stage3_shared(&self, bytes: u64, err_msg: &'static str) -> Result<Buffer, MetalError> {
        self.validate_buffer_length(bytes)?;
        let buffer = allocate_buffer(&self.device, bytes, MTLResourceOptions::StorageModeShared)?;
        if buffer.contents().is_null() {
            return Err(MetalError::InvalidInstructionInputState(err_msg));
        }
        Ok(buffer)
    }

    pub(crate) fn fold_stage3_trace_with_overlap(
        &self,
        plane: &TracePlane,
        r_prefix: &[AkitaField],
        log_t: usize,
        overlap: &mut dyn FnMut(),
    ) -> Result<Stage3TraceFolds, MetalError> {
        let _span = tracing::info_span!("MetalStage3::trace_fold", log_t).entered();
        self.check_akita_offset()?;
        let bound = r_prefix.len();
        if bound == 0 || bound >= log_t || plane.device_registry_id() != self.device_registry_id() {
            return Err(MetalError::InvalidInstructionInputState(
                "invalid stage-3 trace fold geometry",
            ));
        }
        let cycles = 1usize
            .checked_shl(log_t as u32)
            .ok_or(MetalError::InputTooLong(log_t))?;
        let physical_rows = plane.physical_rows().min(cycles);
        let chunk = 1usize << bound;
        let remaining = 1usize << (log_t - bound);
        let live_chunks = physical_rows.div_ceil(chunk);
        let full_chunks = physical_rows / chunk;
        let partial = physical_rows % chunk;

        let tail_row = JoltTraceRow::default();
        let tail_values: [AkitaField; STAGE3_TRACE_FOLD_COLUMNS] = [
            AkitaField::from_u64(tail_row.unexpanded_pc()),
            AkitaField::from_u64(tail_row.pc()),
            AkitaField::from_u64(u64::from(
                tail_row
                    .circuit_flags()
                    .get(CircuitFlags::VirtualInstruction),
            )),
            AkitaField::from_u64(u64::from(
                tail_row
                    .circuit_flags()
                    .get(CircuitFlags::IsFirstInSequence),
            )),
            AkitaField::from_u64(u64::from(tail_row.is_noop())),
            AkitaField::from_u64(tail_row.rd_write_value()),
            AkitaField::from_u64(tail_row.rs1_value()),
            AkitaField::from_u64(tail_row.rs2_value()),
        ];

        let mut cols: [Vec<AkitaField>; STAGE3_TRACE_FOLD_COLUMNS];

        if live_chunks > 0 {
            let pipeline = self.compile_named_pipeline(STAGE3_TRACE_FOLD_PIPELINE)?;
            let limits = Self::limits(&pipeline);
            if limits.thread_execution_width != SIMD_WIDTH {
                return Err(MetalError::InvalidInstructionInputState(
                    "stage-3 trace fold requires 32-wide SIMD groups",
                ));
            }
            let max_threads = (limits.max_total_threads_per_threadgroup / SIMD_WIDTH) * SIMD_WIDTH;
            if max_threads < SIMD_WIDTH {
                return Err(MetalError::InvalidInstructionInputState(
                    "stage-3 trace fold threadgroup limit is below one SIMD group",
                ));
            }
            let threads = STAGE3_FOLD_THREADS.min(max_threads);
            let simdgroups = threads / SIMD_WIDTH;

            let eq_prefix = EqPolynomial::<AkitaField>::evals(r_prefix, None);
            let eq_bytes = checked_bytes::<Fp128>(chunk)?;
            let out_elements = STAGE3_TRACE_FOLD_COLUMNS
                .checked_mul(remaining)
                .ok_or(MetalError::InputTooLong(remaining))?;
            let out_bytes = checked_bytes::<Fp128>(out_elements)?;
            self.validate_buffer_length(eq_bytes)?;
            self.validate_buffer_length(out_bytes)?;

            let cached_pair = lock_or_unwind(
                &self.stage3_fold_scratch,
                "stage-3 fold scratch mutex poisoned",
            )
            .take();
            let (eq_buffer, out_buffer) = match cached_pair {
                Some((eq_buf, out_buf))
                    if eq_buf.length() >= eq_bytes
                        && out_buf.length() >= out_bytes
                        && !eq_buf.contents().is_null()
                        && !out_buf.contents().is_null() =>
                {
                    (eq_buf, out_buf)
                }
                _ => (
                    self.alloc_stage3_shared(
                        eq_bytes,
                        "the device rejected a stage-3 trace fold buffer",
                    )?,
                    self.alloc_stage3_shared(
                        out_bytes,
                        "the device rejected a stage-3 trace fold buffer",
                    )?,
                ),
            };
            // SAFETY: `eq_buffer` is a shared buffer of at least `eq_bytes` (`chunk == eq_prefix.len()`
            // `Fp128` elements) with non-null host pointer, exclusively owned before GPU submission.
            unsafe { write_fp128s(&eq_buffer, &eq_prefix) };

            let (load_bit, store_bit, virtual_bit, first_bit) = trace_flag_bits();
            let params = Stage3TraceFoldParams {
                physical_rows: checked_u32(physical_rows)?,
                prefix_elements: checked_u32(chunk)?,
                suffix_elements: checked_u32(remaining)?,
                live_chunks: checked_u32(live_chunks)?,
                load_bit,
                store_bit,
                virtual_bit,
                first_bit,
            };

            let command_buffer = create_command_buffer(&self.queue)?;
            let mut in_flight = autoreleasepool(|| {
                let encoder = &create_compute_encoder(&command_buffer)?;
                encoder.set_compute_pipeline_state(&pipeline);
                encoder.set_buffer(0, Some(plane.buffer()), 0);
                encoder.set_buffer(1, Some(&eq_buffer), 0);
                encoder.set_buffer(2, Some(&out_buffer), 0);
                set_inline_bytes(encoder, 3, &params);
                encoder.set_threadgroup_memory_length(
                    0,
                    (STAGE3_TRACE_FOLD_COLUMNS * simdgroups * size_of::<Fp128>()) as u64,
                );
                encoder.dispatch_thread_groups(
                    MTLSize::new(live_chunks as u64, 1, 1),
                    MTLSize::new(threads as u64, 1, 1),
                );
                encoder.end_encoding();
                Ok::<_, MetalError>(InFlightCommand::new(commit_command_buffer(
                    &self.queue,
                    command_buffer,
                )))
            })?;
            // Unwinding must drain the command before the caller can drop the zero-copy trace.
            cols = std::array::from_fn(|_| vec![AkitaField::zero(); remaining]);
            overlap();
            let result = in_flight.wait_and_validate().and_then(|()| {
                let raw = out_buffer.contents().cast::<Fp128>();
                for (col, dst) in cols.iter_mut().enumerate() {
                    // SAFETY: this column fits within `out_elements`; the completed
                    // kernel initialized its first `live_chunks` slots.
                    let src =
                        unsafe { slice::from_raw_parts(raw.add(col * remaining), live_chunks) };
                    self.validate_inputs_serial("stage3 trace fold outputs", src)?;
                    for (out, value) in dst[..live_chunks].iter_mut().zip(src) {
                        *out = value.into_jolt_field();
                    }
                }
                Ok(())
            });
            let mut slot = lock_or_unwind(
                &self.stage3_fold_scratch,
                "stage-3 fold scratch mutex poisoned",
            );
            if slot.is_none() {
                *slot = Some((eq_buffer, out_buffer));
            }
            drop(slot);
            result?;
        } else {
            cols = std::array::from_fn(|_| vec![AkitaField::zero(); remaining]);
            overlap();
        }

        if partial != 0 {
            let boundary_mass = EqPolynomial::<AkitaField>::suffix_sum(r_prefix, partial);
            for (dst, &tail) in cols.iter_mut().zip(&tail_values) {
                if !tail.is_zero() {
                    dst[full_chunks] += boundary_mass * tail;
                }
            }
        }
        if live_chunks < remaining {
            for (dst, &tail) in cols.iter_mut().zip(&tail_values) {
                if !tail.is_zero() {
                    dst[live_chunks..remaining].fill(tail);
                }
            }
        }

        let [upc, pc, is_virtual, is_first, is_noop, rd, rs1, rs2] = cols;
        Ok(Stage3TraceFolds {
            shift: Some([upc, pc, is_virtual, is_first, is_noop]),
            registers: Some([rd, rs1, rs2]),
        })
    }

    pub(crate) fn prepare_stage3_early_folds(
        &self,
        plane: &TracePlane,
        tau_low: &[AkitaField],
    ) -> Result<PreparedStage3EarlyFolds, MetalError> {
        let _span = tracing::info_span!("MetalStage3::prepare_early_folds", log_t = tau_low.len())
            .entered();
        self.check_akita_offset()?;
        let log_t = tau_low.len();
        if log_t < 2 || plane.device_registry_id() != self.device_registry_id() {
            return Err(MetalError::InvalidInstructionInputState(
                "invalid stage-3 early fold geometry",
            ));
        }
        let cycles = 1usize
            .checked_shl(log_t as u32)
            .ok_or(MetalError::InputTooLong(log_t))?;
        let physical_rows = plane.physical_rows().min(cycles);
        let prefix_vars = log_t - EqPlusOnePrefixSuffix::<AkitaField>::suffix_vars(log_t);
        let width = 1usize
            .checked_shl(prefix_vars as u32)
            .ok_or(MetalError::InputTooLong(prefix_vars))?;
        let live_high = physical_rows.div_ceil(width);

        if physical_rows == 0 || live_high == 0 {
            return Ok(PreparedStage3EarlyFolds {
                context: self.clone(),
                plane: plane.clone(),
                tau_low: tau_low.to_vec(),
                width,
                physical_rows: 0,
                dispatch: None,
            });
        }

        let partial_pipeline = self.compile_named_pipeline(STAGE3_EARLY_PARTIAL_PIPELINE)?;
        let reduce_pipeline = self.compile_named_pipeline(STAGE3_EARLY_REDUCE_PIPELINE)?;
        let partial_max = Self::limits(&partial_pipeline).max_total_threads_per_threadgroup;
        let reduce_max = Self::limits(&reduce_pipeline).max_total_threads_per_threadgroup;
        if partial_max == 0 || reduce_max == 0 {
            return Err(MetalError::InvalidInstructionInputState(
                "stage-3 early fold threadgroup limit is zero",
            ));
        }
        let partial_threads = STAGE3_EARLY_PARTIAL_THREADS.min(width).min(partial_max);
        let reduce_threads = STAGE3_EARLY_REDUCE_THREADS.min(width).min(reduce_max);

        let outer = EqPlusOnePrefixSuffix::new(tau_low);
        if outer.suffix_0.len() < live_high || outer.suffix_1.len() < live_high {
            return Err(MetalError::InvalidInstructionInputState(
                "stage-3 early fold suffix tables are shorter than live blocks",
            ));
        }
        let stripes = STAGE3_EARLY_STRIPES.min(live_high);
        let stripe_rows = live_high.div_ceil(stripes);

        let suffix_bytes = checked_bytes::<Fp128>(live_high)?;
        let partial_elements = stripes
            .checked_mul(STAGE3_EARLY_FOLD_COLUMNS)
            .and_then(|n| n.checked_mul(width))
            .ok_or(MetalError::InputTooLong(width))?;
        let partial_bytes = checked_bytes::<Fp128>(partial_elements)?;
        let out_bytes = checked_bytes::<Fp128>(
            STAGE3_EARLY_FOLD_COLUMNS
                .checked_mul(width)
                .ok_or(MetalError::InputTooLong(width))?,
        )?;
        let noop_cycles_bytes = checked_bytes::<u64>(ShiftFolds::<AkitaField>::NOOP_LIMIT)?;

        let err_msg = "the device rejected a stage-3 early fold buffer";
        let suffix_0 = self.alloc_stage3_shared(suffix_bytes, err_msg)?;
        let suffix_1 = self.alloc_stage3_shared(suffix_bytes, err_msg)?;
        let partials = self.alloc_stage3_shared(partial_bytes, err_msg)?;
        let outputs = self.alloc_stage3_shared(out_bytes, err_msg)?;
        let noop_count = self.alloc_stage3_shared(size_of::<u32>() as u64, err_msg)?;
        let noop_cycles = self.alloc_stage3_shared(noop_cycles_bytes, err_msg)?;

        // SAFETY: `suffix_0` was freshly allocated as shared storage for `live_high` `Fp128`
        // elements with a non-null host pointer and no GPU command accesses it yet.
        unsafe { write_fp128s(&suffix_0, &outer.suffix_0[..live_high]) };
        // SAFETY: `suffix_1` was freshly allocated as shared storage for `live_high` `Fp128`
        // elements with a non-null host pointer and no GPU command accesses it yet.
        unsafe { write_fp128s(&suffix_1, &outer.suffix_1[..live_high]) };
        // SAFETY: `noop_count` was freshly allocated for 4 bytes with non-null host pointer.
        unsafe { *noop_count.contents().cast::<u32>() = 0 };

        let (load_bit, store_bit, virtual_bit, first_bit) = trace_flag_bits();
        let params = Stage3EarlyFoldParams {
            physical_rows: checked_u32(physical_rows)?,
            width: checked_u32(width)?,
            live_high: checked_u32(live_high)?,
            stripe_rows: checked_u32(stripe_rows)?,
            stripes: checked_u32(stripes)?,
            load_bit,
            store_bit,
            virtual_bit,
            first_bit,
            _pad: 0,
        };

        Ok(PreparedStage3EarlyFolds {
            context: self.clone(),
            plane: plane.clone(),
            tau_low: tau_low.to_vec(),
            width,
            physical_rows,
            dispatch: Some(EarlyFoldDispatch {
                partial_pipeline,
                reduce_pipeline,
                buffers: EarlyFoldBuffers {
                    suffix_0,
                    suffix_1,
                    partials,
                    outputs,
                    noop_count,
                    noop_cycles,
                },
                params,
                partial_threads,
                reduce_threads,
                stripes,
            }),
        })
    }
}

struct EarlyFoldBuffers {
    suffix_0: Buffer,
    suffix_1: Buffer,
    partials: Buffer,
    outputs: Buffer,
    noop_count: Buffer,
    noop_cycles: Buffer,
}

struct EarlyFoldDispatch {
    partial_pipeline: ComputePipelineState,
    reduce_pipeline: ComputePipelineState,
    buffers: EarlyFoldBuffers,
    params: Stage3EarlyFoldParams,
    partial_threads: usize,
    reduce_threads: usize,
    stripes: usize,
}

pub(crate) struct PreparedStage3EarlyFolds {
    context: SolinasMetal,
    plane: TracePlane,
    tau_low: Vec<AkitaField>,
    width: usize,
    physical_rows: usize,
    dispatch: Option<EarlyFoldDispatch>,
}

// SAFETY: `PreparedStage3EarlyFolds` exclusively owns freshly allocated shared
// Metal buffers and compiled pipelines, safe to transfer across threads before
// encoding onto the command queue.
unsafe impl Send for PreparedStage3EarlyFolds {}

impl PreparedStage3EarlyFolds {
    pub(crate) fn submit(self) -> Result<PendingStage3EarlyFolds, MetalError> {
        let _span = tracing::info_span!("MetalStage3::submit_early_folds").entered();
        let Some(dispatch) = self.dispatch else {
            return Ok(PendingStage3EarlyFolds {
                context: self.context,
                command_buffer: None,
                _plane: self.plane,
                buffers: None,
                tau_low: self.tau_low,
                width: self.width,
                physical_rows: self.physical_rows,
            });
        };
        let queue = self.context.early_fold_queue()?;
        let command_buffer = autoreleasepool(|| {
            let command_buffer = create_command_buffer(queue)?;
            let encoder = &create_compute_encoder(&command_buffer)?;
            encoder.set_compute_pipeline_state(&dispatch.partial_pipeline);
            for (i, buf) in [
                self.plane.buffer(),
                &dispatch.buffers.suffix_0,
                &dispatch.buffers.suffix_1,
                &dispatch.buffers.partials,
                &dispatch.buffers.noop_count,
                &dispatch.buffers.noop_cycles,
            ]
            .iter()
            .enumerate()
            {
                encoder.set_buffer(i as u64, Some(buf), 0);
            }
            set_inline_bytes(encoder, 6, &dispatch.params);
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    self.width.div_ceil(dispatch.partial_threads) as u64,
                    dispatch.stripes as u64,
                    1,
                ),
                MTLSize::new(dispatch.partial_threads as u64, 1, 1),
            );

            encoder.set_compute_pipeline_state(&dispatch.reduce_pipeline);
            encoder.set_buffer(0, Some(&dispatch.buffers.partials), 0);
            encoder.set_buffer(1, Some(&dispatch.buffers.outputs), 0);
            set_inline_bytes(encoder, 2, &dispatch.params);
            encoder.dispatch_thread_groups(
                MTLSize::new(
                    self.width.div_ceil(dispatch.reduce_threads) as u64,
                    STAGE3_EARLY_FOLD_COLUMNS as u64,
                    1,
                ),
                MTLSize::new(dispatch.reduce_threads as u64, 1, 1),
            );
            encoder.end_encoding();
            Ok::<_, MetalError>(commit_command_buffer(queue, command_buffer))
        })?;

        Ok(PendingStage3EarlyFolds {
            context: self.context,
            command_buffer: Some(command_buffer),
            _plane: self.plane,
            buffers: Some(dispatch.buffers),
            tau_low: self.tau_low,
            width: self.width,
            physical_rows: self.physical_rows,
        })
    }
}

pub(crate) struct PendingStage3EarlyFolds {
    context: SolinasMetal,
    command_buffer: Option<CommandBuffer>,
    _plane: TracePlane,
    buffers: Option<EarlyFoldBuffers>,
    tau_low: Vec<AkitaField>,
    width: usize,
    physical_rows: usize,
}

// SAFETY: `PendingStage3EarlyFolds` exclusively owns its Metal command buffer
// and freshly allocated shared buffers; Metal command buffers and buffers are
// safe to move across threads and synchronize via `wait_until_completed`.
unsafe impl Send for PendingStage3EarlyFolds {}

impl Drop for PendingStage3EarlyFolds {
    fn drop(&mut self) {
        if let Some(command_buffer) = self.command_buffer.take() {
            command_buffer.wait_until_completed();
            #[cfg(test)]
            super::fault_injection::record_drained_on_drop(&command_buffer);
        }
    }
}

impl PendingStage3EarlyFolds {
    pub(crate) fn finish(
        mut self,
    ) -> Result<(ShiftFolds<AkitaField>, ClaimReductionFolds<AkitaField>), MetalError> {
        let _span = tracing::info_span!("MetalStage3::finish_early_folds").entered();
        let Some(command_buffer) = self.command_buffer.take() else {
            let outer = vec![[AkitaField::zero(); 8]; self.width];
            let regs = vec![[AkitaField::zero(); 3]; self.width];
            return Ok((
                ShiftFolds::from_parts(self.tau_low.clone(), outer, Some(Vec::new())),
                ClaimReductionFolds::from_parts(self.tau_low.clone(), regs),
            ));
        };
        command_buffer.wait_until_completed();
        validate_completed_command(&command_buffer)?;

        let Some(buffers) = self.buffers.take() else {
            return Err(MetalError::InvalidInstructionInputState(
                "stage-3 early fold buffers missing after command completion",
            ));
        };
        let out_elements = STAGE3_EARLY_FOLD_COLUMNS * self.width;
        // SAFETY: `command_buffer` completed with status Completed, and `outputs`
        // holds `11 * width` plain `Fp128` elements written by the reduce pass.
        let raw = unsafe {
            slice::from_raw_parts(buffers.outputs.contents().cast::<Fp128>(), out_elements)
        };
        self.context
            .validate_inputs_serial("stage3 early fold outputs", raw)?;

        let width = self.width;
        let mut outer = vec![[AkitaField::zero(); 8]; width];
        for col in 0..8 {
            for (dst, value) in outer.iter_mut().zip(&raw[col * width..(col + 1) * width]) {
                dst[col] = value.into_jolt_field();
            }
        }
        let mut regs = vec![[AkitaField::zero(); 3]; width];
        for col in 0..3 {
            for (dst, value) in regs
                .iter_mut()
                .zip(&raw[(8 + col) * width..(9 + col) * width])
            {
                dst[col] = value.into_jolt_field();
            }
        }

        // SAFETY: `noop_count` is a 4-byte shared buffer written by the completed partial pass.
        let raw_noop_count = unsafe { *buffers.noop_count.contents().cast::<u32>() } as usize;
        let noops = if raw_noop_count <= ShiftFolds::<AkitaField>::NOOP_LIMIT {
            // SAFETY: `noop_cycles` holds `NOOP_LIMIT` `u64` entries written by
            // the completed partial pass, and `raw_noop_count <= NOOP_LIMIT`.
            let raw_cycles = unsafe {
                slice::from_raw_parts(buffers.noop_cycles.contents().cast::<u64>(), raw_noop_count)
            };
            let mut cycles = Vec::with_capacity(raw_noop_count);
            for &cycle in raw_cycles {
                let idx = usize::try_from(cycle).map_err(|_| {
                    MetalError::InvalidInstructionInputState("no-op cycle index overflows usize")
                })?;
                if idx >= self.physical_rows {
                    return Err(MetalError::InvalidInstructionInputState(
                        "no-op cycle index out of trace bounds",
                    ));
                }
                cycles.push(idx);
            }
            Some(cycles)
        } else {
            None
        };

        Ok((
            ShiftFolds::from_parts(self.tau_low.clone(), outer, noops),
            ClaimReductionFolds::from_parts(self.tau_low.clone(), regs),
        ))
    }
}

enum EarlyStage3FoldsState {
    Deferred(PreparedStage3EarlyFolds),
    Pending(PendingStage3EarlyFolds),
    Ready {
        shift: Option<ShiftFolds<AkitaField>>,
        registers: Option<ClaimReductionFolds<AkitaField>>,
    },
    CapacityRefused,
    Failed(Option<MTLCommandBufferStatus>),
}

pub(crate) struct EarlyStage3FoldsShare {
    state: Mutex<EarlyStage3FoldsState>,
}

impl EarlyStage3FoldsShare {
    pub(crate) fn new_deferred(prepared: PreparedStage3EarlyFolds) -> Self {
        Self {
            state: Mutex::new(EarlyStage3FoldsState::Deferred(prepared)),
        }
    }

    pub(crate) fn trigger(&self) -> Result<(), MetalError> {
        let mut state = lock_or_unwind(&self.state, "EarlyStage3FoldsShare mutex poisoned");
        let next = match std::mem::replace(&mut *state, EarlyStage3FoldsState::Failed(None)) {
            EarlyStage3FoldsState::Deferred(prepared) => {
                EarlyStage3FoldsState::Pending(prepared.submit()?)
            }
            other => other,
        };
        *state = next;
        Ok(())
    }

    fn take_part<T>(
        &self,
        extract: impl FnOnce(
            &mut Option<ShiftFolds<AkitaField>>,
            &mut Option<ClaimReductionFolds<AkitaField>>,
        ) -> Option<T>,
    ) -> Result<Option<T>, MetalError> {
        let mut state = lock_or_unwind(&self.state, "EarlyStage3FoldsShare mutex poisoned");
        match std::mem::replace(&mut *state, EarlyStage3FoldsState::Failed(None)) {
            EarlyStage3FoldsState::Deferred(prepared) => {
                Self::finish_into(&mut state, prepared.submit()?)?;
            }
            EarlyStage3FoldsState::Pending(pending) => {
                Self::finish_into(&mut state, pending)?;
            }
            EarlyStage3FoldsState::Failed(status) => {
                *state = EarlyStage3FoldsState::Failed(status);
                return Err(peer_failure_error(
                    status,
                    "Metal stage-3 early folds failed on peer consumer",
                ));
            }
            other => *state = other,
        }
        match &mut *state {
            EarlyStage3FoldsState::Ready { shift, registers } => Ok(extract(shift, registers)),
            _ => Ok(None),
        }
    }

    fn finish_into(
        state: &mut EarlyStage3FoldsState,
        pending: PendingStage3EarlyFolds,
    ) -> Result<(), MetalError> {
        match pending.finish() {
            Ok((shift, registers)) => {
                *state = EarlyStage3FoldsState::Ready {
                    shift: Some(shift),
                    registers: Some(registers),
                };
                Ok(())
            }
            Err(error) if error.is_capacity_error() => {
                *state = EarlyStage3FoldsState::CapacityRefused;
                Ok(())
            }
            Err(error) => {
                *state = EarlyStage3FoldsState::Failed(error_status(&error));
                Err(error)
            }
        }
    }

    pub(crate) fn take_shift(&self) -> Result<Option<ShiftFolds<AkitaField>>, MetalError> {
        self.take_part(|shift, _| shift.take())
    }

    pub(crate) fn take_registers(
        &self,
    ) -> Result<Option<ClaimReductionFolds<AkitaField>>, MetalError> {
        self.take_part(|_, registers| registers.take())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use jolt_field::One as _;
    use jolt_riscv::{
        JoltInstructionKind, JoltInstructionRow, NormalizedOperands, RamAccess, RegisterRead,
        RegisterState, RegisterWrite,
    };
    use jolt_witness::RowSource as _;

    use super::*;
    use crate::metal::solinas::fault_injection::FailNextCommitGuard;
    use crate::optimized::booleanity::testing::{mixed_rows, with_trace_backend};
    use crate::optimized::registers_claim_reduction::OptimizedRegistersClaimReduction;
    use crate::optimized::spartan_shift::OptimizedSpartanShift;

    fn verify_fold_case(
        context: &SolinasMetal,
        log_t: usize,
        rows_vec: Vec<JoltTraceRow>,
        r_prefix: &[AkitaField],
        inject_error_first: bool,
    ) {
        with_trace_backend(log_t, 4, rows_vec, |witness, _| {
            let access = witness.random_access().unwrap();
            let plane = context.trace_plane(access.trace()).unwrap();
            if inject_error_first {
                let _fail = FailNextCommitGuard::fail_at(context, 1);
                assert!(context
                    .fold_stage3_trace_with_overlap(&plane, r_prefix, log_t, &mut || {})
                    .is_err());
            }
            let gpu = context
                .fold_stage3_trace_with_overlap(&plane, r_prefix, log_t, &mut || {})
                .unwrap();
            let shift = gpu.shift.unwrap();
            let regs = gpu.registers.unwrap();

            let bound = r_prefix.len();
            let eq = EqPolynomial::<AkitaField>::evals(r_prefix, None);
            let chunk = 1usize << bound;
            let remaining = 1usize << (log_t - bound);
            let rows = access.trace().proof_rows();
            let default_row = JoltTraceRow::default();
            for x_hi in 0..remaining {
                let mut expected = [AkitaField::zero(); 8];
                for (x_lo, &w) in eq.iter().enumerate() {
                    let row = rows.get(x_hi * chunk + x_lo).unwrap_or(&default_row);
                    expected[0] += w * AkitaField::from_u64(row.unexpanded_pc());
                    expected[1] += w * AkitaField::from_u64(row.pc());
                    if row.circuit_flags().get(CircuitFlags::VirtualInstruction) {
                        expected[2] += w;
                    }
                    if row.circuit_flags().get(CircuitFlags::IsFirstInSequence) {
                        expected[3] += w;
                    }
                    if row.is_noop() {
                        expected[4] += w;
                    }
                    expected[5] += w * AkitaField::from_u64(row.rd_write_value());
                    expected[6] += w * AkitaField::from_u64(row.rs1_value());
                    expected[7] += w * AkitaField::from_u64(row.rs2_value());
                }
                for c in 0..5 {
                    assert_eq!(
                        shift[c][x_hi], expected[c],
                        "log_t={log_t} shift {c}/{x_hi}"
                    );
                }
                for c in 0..3 {
                    assert_eq!(
                        regs[c][x_hi],
                        expected[5 + c],
                        "log_t={log_t} reg {c}/{x_hi}"
                    );
                }
            }
        });
    }

    #[test]
    fn stage3_overlap_unwind_drains_submitted_fold() {
        let context = SolinasMetal::for_akita().unwrap();
        with_trace_backend(10, 4, mixed_rows(700), |witness, _| {
            let plane = context
                .trace_plane(witness.random_access().unwrap().trace())
                .unwrap();
            let guard = FailNextCommitGuard::observe(&context);
            let panic = catch_unwind(AssertUnwindSafe(|| {
                context.fold_stage3_trace_with_overlap(
                    &plane,
                    &[AkitaField::from_u64(7)],
                    10,
                    &mut || resume_unwind(Box::new("overlap callback")),
                )
            }));
            assert_eq!(
                panic
                    .err()
                    .and_then(|p| p.downcast::<&str>().ok())
                    .as_deref(),
                Some(&"overlap callback")
            );
            assert_eq!((guard.committed_count(), guard.drained_on_drop()), (1, 1));
        });
    }

    #[test]
    fn stage3_trace_fold_matches_cpu_boundaries_extreme_values_and_share_cache() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let p_minus_1 = -AkitaField::one();
        let extreme_rows = (0..701usize)
            .map(|i| {
                if i % 11 == 0 {
                    return JoltTraceRow::default();
                }
                let (rs1_v, rs2_v, rd_v, upc, bpc) = match i % 3 {
                    0 => (u64::MAX, u64::MAX, u64::MAX, u64::MAX, u32::MAX),
                    1 => (
                        u64::MAX - 1,
                        u64::MAX - i as u64,
                        u64::MAX,
                        0xffff_ffff_ffff_fff0,
                        u32::MAX - 1,
                    ),
                    _ => (
                        0x8000_0000_0000_0000,
                        1,
                        u64::MAX - 7,
                        0x8000_0000 + 4 * i as u64,
                        1 + i as u32,
                    ),
                };
                let instruction = JoltInstructionRow {
                    instruction_kind: JoltInstructionKind::ADD,
                    address: upc as usize,
                    operands: NormalizedOperands {
                        rs1: Some(1),
                        rs2: Some(2),
                        rd: Some(3),
                        imm: 0,
                    },
                    virtual_sequence_remaining: (i % 3 == 0).then_some(1),
                    is_first_in_sequence: i % 5 == 0,
                    is_compressed: false,
                };
                let registers = RegisterState {
                    rs1: Some(RegisterRead {
                        register: 1,
                        value: rs1_v,
                    }),
                    rs2: Some(RegisterRead {
                        register: 2,
                        value: rs2_v,
                    }),
                    rd: Some(RegisterWrite {
                        register: 3,
                        pre_value: 0,
                        post_value: rd_v,
                    }),
                };
                JoltTraceRow::new(instruction, registers, RamAccess::NoOp, bpc).unwrap()
            })
            .collect();

        for (log_t, rows, inject_err) in [
            (11usize, mixed_rows(1025), false),
            (12, mixed_rows(3000), false),
            (16, extreme_rows, true),
        ] {
            let bound = log_t - log_t / 2;
            let r_prefix: Vec<AkitaField> = (0..bound)
                .map(|i| match i % 4 {
                    0 => p_minus_1,
                    1 => AkitaField::one(),
                    2 => AkitaField::zero(),
                    _ => AkitaField::from_u64(0x1234_5678 + 97 * i as u64),
                })
                .collect();
            verify_fold_case(&context, log_t, rows, &r_prefix, inject_err);
        }

        with_trace_backend(10, 4, mixed_rows(700), |witness, _| {
            let plane = context
                .trace_plane(witness.random_access().unwrap().trace())
                .unwrap();
            let r_prefix: Vec<AkitaField> = (0..5u64)
                .map(|i| AkitaField::from_u64(0x2222 + 31 * i))
                .collect();
            let wrong: Vec<AkitaField> = (0..5u64)
                .map(|i| AkitaField::from_u64(0x9999 + 31 * i))
                .collect();
            let obs = FailNextCommitGuard::observe(&context);
            let share = Stage3FoldShare::new(Arc::clone(&context), plane, 10);
            assert!(share
                .take_shift_with_overlap(&r_prefix, &mut || {})
                .unwrap()
                .is_some());
            assert!(share.take_registers(&wrong).unwrap().is_none());
            assert!(share.take_registers(&r_prefix).unwrap().is_some());
            assert_eq!(obs.committed_count(), 1);
        });
    }

    #[test]
    fn stage3_early_folds_match_cpu_with_noops_and_drop_drain() {
        let context = SolinasMetal::for_akita().unwrap();
        let mut rows = mixed_rows(1025);
        rows[0] = JoltTraceRow::default();
        rows[77] = JoltTraceRow::default();
        rows[1024] = JoltTraceRow::default();

        for (log_t, case_rows, tau) in [
            (
                11usize,
                rows,
                (0..11u64)
                    .map(|i| match i % 3 {
                        0 => AkitaField::zero(),
                        1 => AkitaField::one(),
                        _ => AkitaField::from_u64(42 + i),
                    })
                    .collect::<Vec<_>>(),
            ),
            (
                12,
                mixed_rows(3000),
                (0..12u64)
                    .map(|i| AkitaField::from_u64(0x9876_5432 + 131 * i))
                    .collect(),
            ),
        ] {
            with_trace_backend(log_t, 4, case_rows, |witness, _| {
                let plane = context
                    .trace_plane(witness.random_access().unwrap().trace())
                    .unwrap();
                let prepared = context.prepare_stage3_early_folds(&plane, &tau).unwrap();
                let share = EarlyStage3FoldsShare::new_deferred(prepared);
                let gpu_shift = share.take_shift().unwrap().unwrap();
                let gpu_regs = share.take_registers().unwrap().unwrap();
                assert!(matches!(share.take_shift(), Ok(None)));

                let cpu_shift =
                    OptimizedSpartanShift::folds_later(witness, &tau).unwrap()().unwrap();
                let cpu_regs = OptimizedRegistersClaimReduction::folds_later(witness, &tau)
                    .unwrap()()
                .unwrap();
                let (g_tau, g_outer, g_noops) = gpu_shift.parts();
                let (c_tau, c_outer, c_noops) = cpu_shift.parts();
                assert_eq!((g_tau, g_outer), (c_tau, c_outer));
                let mut g_n = g_noops.map(|s| s.to_vec());
                let mut c_n = c_noops.map(|s| s.to_vec());
                if let Some(v) = &mut g_n {
                    v.sort_unstable();
                }
                if let Some(v) = &mut c_n {
                    v.sort_unstable();
                }
                assert_eq!(g_n, c_n);
                assert_eq!(gpu_regs.parts(), cpu_regs.parts());
            });
        }

        with_trace_backend(10, 4, mixed_rows(700), |witness, _| {
            let plane = context
                .trace_plane(witness.random_access().unwrap().trace())
                .unwrap();
            let tau: Vec<AkitaField> = (0..10u64).map(|i| AkitaField::from_u64(7 + i)).collect();
            let obs = FailNextCommitGuard::observe(&context);
            drop(
                context
                    .prepare_stage3_early_folds(&plane, &tau)
                    .unwrap()
                    .submit()
                    .unwrap(),
            );
            assert_eq!((obs.committed_count(), obs.drained_on_drop()), (1, 1));
            drop(obs);

            let _fail = FailNextCommitGuard::fail_at(&context, 1);
            let share = EarlyStage3FoldsShare::new_deferred(
                context.prepare_stage3_early_folds(&plane, &tau).unwrap(),
            );
            assert!(matches!(
                share.take_shift(),
                Err(MetalError::CommandFailed(_))
            ));
            assert!(matches!(
                share.take_registers(),
                Err(MetalError::CommandFailed(_))
            ));
        });
    }

    #[test]
    fn stage3_fold_shares_propagate_poisoned_mutex_and_non_capacity_error() {
        with_trace_backend(10, 4, mixed_rows(700), |witness, _| {
            let context = Arc::new(SolinasMetal::for_akita().unwrap());
            let access = witness.random_access().unwrap();
            let trace = access.trace();
            let r_prefix: Vec<AkitaField> = (0..5u64)
                .map(|i| AkitaField::from_u64(0x2222 + 31 * i))
                .collect();

            let poisoned = Stage3FoldShare::new(
                Arc::clone(&context),
                context.trace_plane(trace).unwrap(),
                10,
            );
            assert!(catch_unwind(AssertUnwindSafe(|| {
                let _ = poisoned.take_shift_with_overlap(&r_prefix, &mut || {
                    resume_unwind(Box::new("injected overlap panic"))
                });
            }))
            .is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| poisoned.take_registers(&r_prefix))).is_err());

            let fail_share = Stage3FoldShare::new(
                Arc::clone(&context),
                context.trace_plane(trace).unwrap(),
                10,
            );
            {
                let _fail = FailNextCommitGuard::fail_at(&context, 1);
                assert!(matches!(
                    fail_share.take_shift_with_overlap(&r_prefix, &mut || {}),
                    Err(MetalError::CommandFailed(_))
                ));
            }
            assert!(matches!(
                fail_share.take_registers(&r_prefix),
                Err(MetalError::CommandFailed(_))
            ));

            let tau: Vec<AkitaField> = (0..10u64).map(|i| AkitaField::from_u64(7 + i)).collect();
            let early = EarlyStage3FoldsShare::new_deferred(
                context
                    .prepare_stage3_early_folds(&context.trace_plane(trace).unwrap(), &tau)
                    .unwrap(),
            );
            assert!(catch_unwind(AssertUnwindSafe(|| {
                let mut guard = early.state.lock().unwrap();
                *guard = EarlyStage3FoldsState::Failed(None);
                resume_unwind(Box::new("injected early share panic"));
            }))
            .is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| early.take_shift())).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| early.take_registers())).is_err());
            assert!(catch_unwind(AssertUnwindSafe(|| early.trigger())).is_err());
        });
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn stage3_early_folds_share_concurrent_rayon_pool_no_deadlock() {
        use rayon::ThreadPoolBuilder;
        with_trace_backend(12, 4, mixed_rows(3000), |witness, _| {
            let context = SolinasMetal::for_akita().unwrap();
            let plane = context
                .trace_plane(witness.random_access().unwrap().trace())
                .unwrap();
            let tau: Vec<AkitaField> = (0..12u64)
                .map(|i| AkitaField::from_u64(13 + 7 * i))
                .collect();
            let pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
            for i in 0..8 {
                let share = Arc::new(EarlyStage3FoldsShare::new_deferred(
                    context.prepare_stage3_early_folds(&plane, &tau).unwrap(),
                ));
                if i % 2 == 0 {
                    share.trigger().unwrap();
                    share.trigger().unwrap();
                }
                let (s1, s2) = (Arc::clone(&share), Arc::clone(&share));
                let (shift, regs) = pool.join(move || s1.take_shift(), move || s2.take_registers());
                assert!(matches!(shift, Ok(Some(_))));
                assert!(matches!(regs, Ok(Some(_))));
            }
        });
    }
}
