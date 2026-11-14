//! Device build of the Spartan shift's prefix–suffix sums from the native
//! Outer rows: the core rows carry the unexpanded PC and the flags, and the
//! Outer's extra rows carry the expanded PC.
use std::mem::MaybeUninit;

use bytemuck_derive::{NoUninit, Pod, Zeroable};
use jolt_claims::protocols::jolt::JoltVirtualPolynomial;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
use jolt_riscv::CircuitFlags;
use jolt_sumcheck::SumcheckError;
use jolt_verifier::stages::stage3::spartan_shift::SpartanShift;

use super::super::super::native_operands::{NEXT_IS_NOOP_FLAG, SOURCE_HEADER};
use super::super::super::spartan_shift::{
    OptimizedSpartanShift, ShiftFoldRequest, ShiftFolds, ShiftPrefixSums, ShiftSumRequest,
    ShiftSumSource,
};
use super::super::native::{column, OuterExtra, OuterSource};
use super::*;

const KERNEL: &str = "spartan_shift_q";
const FOLD_KERNEL: &str = "spartan_shift_fold";
const BACKEND: &str = "Metal Spartan shift";
const THREADS: usize = 32;
const _: () = assert!(size_of::<OuterExtra>() == 48);

/// The Outer source, kept for the stage-3 shift. Holding it keeps the extra
/// rows past the Outer openings; dropping it releases them.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct ForShift(#[cfg_attr(feature = "allocative", allocative(skip))] Arc<OuterSource>);

impl ForShift {
    pub(super) fn new(source: Arc<OuterSource>) -> Self {
        source.retain_extra();
        Self(source)
    }
}

impl Drop for ForShift {
    fn drop(&mut self) {
        self.0.release_extra();
    }
}

struct ShiftGpu {
    device: Arc<Device>,
    library: ShaderLibrary,
    virtual_bit: u32,
    first_bit: u32,
    min_prefix: usize,
    #[cfg(test)]
    dispatches: std::sync::atomic::AtomicUsize,
}

pub(crate) struct MetalSpartanShift(Arc<ShiftGpu>);

impl MetalSpartanShift {
    pub(crate) fn new(device: Arc<Device>, min_prefix: usize) -> Result<Self, MetalError> {
        let flag = |variable| {
            column(variable)
                .and_then(|location| location.checked_sub(32))
                .ok_or_else(|| invalid("Outer rows carry no shift flag"))
        };
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec
            .source("native_operands.metal", SOURCE_HEADER)
            .source("spartan_shift_q.metal", include_str!("../shift_q.metal"))
            .instantiate::<F>(KERNEL)
            .instantiate::<F>(FOLD_KERNEL);
        let library = ShaderLibrary::compile(&device, &spec)?;
        for kernel in [KERNEL, FOLD_KERNEL] {
            if library
                .pipeline(&host_name::<F>(kernel))?
                .thread_execution_width()
                != THREADS
            {
                return Err(invalid("shift sums assume a 32-lane execution width"));
            }
        }
        Ok(Self(Arc::new(ShiftGpu {
            virtual_bit: flag(JoltVirtualPolynomial::OpFlags(
                CircuitFlags::VirtualInstruction,
            ))?,
            first_bit: flag(JoltVirtualPolynomial::OpFlags(
                CircuitFlags::IsFirstInSequence,
            ))?,
            device,
            library,
            min_prefix,
            #[cfg(test)]
            dispatches: std::sync::atomic::AtomicUsize::new(0),
        })))
    }

    #[cfg(test)]
    pub(super) fn dispatches(&self) -> usize {
        self.0.dispatches.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl PrepareKernel<F, SpartanShift<F>> for MetalSpartanShift {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, SpartanShift<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = SpartanShift<F>>>, KernelError<F>> {
        let source = session.take::<ForShift>().and_then(|carry| {
            let same = {
                let core = carry.0.shared.core.lock().ok()?;
                witness
                    .random_access()
                    .is_some_and(|rows| rows.same_source(&core.identity))
            };
            same.then(|| {
                Box::new(DeviceShiftSums {
                    gpu: Arc::clone(&self.0),
                    carry,
                }) as Box<dyn ShiftSumSource<F>>
            })
        });
        OptimizedSpartanShift::prepare_with_source(witness, inputs, source)
    }
}

struct DeviceShiftSums {
    gpu: Arc<ShiftGpu>,
    carry: ForShift,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    prefix: u32,
    prefix_vars: u32,
    live_high: u32,
    first_is_noop: u32,
    virtual_bit: u32,
    first_bit: u32,
    next_noop_bit: u32,
    reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FoldParams {
    prefix: u32,
    prefix_vars: u32,
    first_is_noop: u32,
    virtual_bit: u32,
    first_bit: u32,
    next_noop_bit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, NoUninit)]
struct Gammas {
    pc: F,
    is_virtual: F,
    is_first: F,
}

fn failed(error: &MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: BACKEND,
        reason: error.to_string(),
    }
}

fn poisoned() -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: BACKEND,
        reason: "native source lock poisoned".to_owned(),
    }
}

impl ShiftSumSource<F> for DeviceShiftSums {
    fn prefix_sums(
        &mut self,
        request: &ShiftSumRequest<'_, F>,
    ) -> Result<Option<ShiftPrefixSums<F>>, SumcheckError<F>> {
        let source = &self.carry.0;
        let core = source.shared.core.lock().map_err(|_| poisoned())?;
        let extra = source.extra.lock().map_err(|_| poisoned())?;
        let Some(extra_rows) = extra.as_ref() else {
            return Ok(None);
        };
        let width = 1usize << request.prefix_vars;
        if core.cycles != request.cycles
            || core.prefix < request.constant_from
            || core.prefix < self.gpu.min_prefix
            || !width.is_multiple_of(THREADS)
            || request.suffix_rows.len() != request.cycles >> request.prefix_vars
        {
            return Ok(None);
        }
        let (Ok(prefix), Ok(prefix_vars), Ok(live_high)) = (
            u32::try_from(core.prefix),
            u32::try_from(request.prefix_vars),
            u32::try_from(core.prefix.div_ceil(width)),
        ) else {
            return Ok(None);
        };
        let span = tracing::info_span!(
            "metal_spartan_shift_sums",
            prefix = core.prefix,
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let device = &self.gpu.device;
        let suffix = DeviceBuffer::from_slice(device, request.suffix_rows.as_flattened())
            .map_err(|e| failed(&e))?;
        let sums =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, 4 * width).map_err(|e| failed(&e))?;
        let params = Params {
            prefix,
            prefix_vars,
            live_high,
            first_is_noop: u32::from(request.first_is_noop),
            virtual_bit: self.gpu.virtual_bit,
            first_bit: self.gpu.first_bit,
            next_noop_bit: NEXT_IS_NOOP_FLAG,
            reserved: 0,
        };
        let gammas = Gammas {
            pc: request.gamma_powers[1],
            is_virtual: request.gamma_powers[2],
            is_first: request.gamma_powers[3],
        };
        let pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<F>(KERNEL))
            .map_err(|e| failed(&e))?;
        let mut batch = Batch::new(device).map_err(|e| failed(&e))?;
        // SAFETY: thread `x_lo` reads core and extra rows `(x_hi << prefix_vars)
        // + x_lo` and the row before each only while they lie below `prefix`,
        // which both stored `prefix + 1`-row buffers cover; reads the four
        // suffix values of `x_hi < live_high <= suffix_rows.len()`; and writes
        // exactly its own four sums. The grid is `width` threads.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&core.buffer),
                        Binding::buffer(extra_rows),
                        Binding::buffer(&suffix),
                        Binding::buffer(&sums),
                        Binding::value(&params),
                        Binding::value(&gammas),
                    ],
                    Grid::linear(width, THREADS),
                )
                .map_err(|e| failed(&e))?;
        }
        let elapsed = batch.commit_and_wait().map_err(|e| failed(&e))?;
        let _ = span.record("gpu_s", elapsed.as_secs_f64());
        #[cfg(test)]
        let _ = self
            .gpu
            .dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: every thread of the grid wrote its four sums.
        let mut sums = unsafe { sums.assume_init() }.map_err(|e| failed(&e))?;
        let sums = sums
            .read()
            .map_err(|e| failed(&e))?
            .as_chunks::<4>()
            .0
            .to_vec();
        Ok(Some(ShiftPrefixSums {
            sums,
            prefix_cycles: core.prefix,
        }))
    }

    fn dense_folds(
        self: Box<Self>,
        request: &ShiftFoldRequest<'_, F>,
    ) -> Result<Option<ShiftFolds<F>>, SumcheckError<F>> {
        let source = &self.carry.0;
        let core = source.shared.core.lock().map_err(|_| poisoned())?;
        let extra = source.extra.lock().map_err(|_| poisoned())?;
        let Some(extra_rows) = extra.as_ref() else {
            return Ok(None);
        };
        let width = request.eq_prefix.len();
        if core.cycles != request.cycles
            || core.prefix < request.constant_from
            || core.prefix < self.gpu.min_prefix
            || !width.is_power_of_two()
            || !width.is_multiple_of(THREADS)
            || !request.cycles.is_multiple_of(width)
        {
            return Ok(None);
        }
        let chunks = request.cycles / width;
        let (Ok(prefix), Some(Ok(_threads))) = (
            u32::try_from(core.prefix),
            chunks.checked_mul(THREADS).map(u32::try_from),
        ) else {
            return Ok(None);
        };
        let span = tracing::info_span!(
            "metal_spartan_shift_folds",
            prefix = core.prefix,
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let device = &self.gpu.device;
        let eq = DeviceBuffer::from_slice(device, request.eq_prefix).map_err(|e| failed(&e))?;
        let folds =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, 5 * chunks).map_err(|e| failed(&e))?;
        let params = FoldParams {
            prefix,
            prefix_vars: width.trailing_zeros(),
            first_is_noop: u32::from(request.first_is_noop),
            virtual_bit: self.gpu.virtual_bit,
            first_bit: self.gpu.first_bit,
            next_noop_bit: NEXT_IS_NOOP_FLAG,
        };
        let pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<F>(FOLD_KERNEL))
            .map_err(|e| failed(&e))?;
        let mut batch = Batch::new(device).map_err(|e| failed(&e))?;
        // SAFETY: the SIMD group of chunk `x_hi` reads core and extra rows
        // `(x_hi << prefix_vars) + x_lo` and the row before each only while
        // they lie below `prefix`, which both stored `prefix + 1`-row buffers
        // cover; reads `eq[x_lo]` for `x_lo < width`; and its lane 0 writes
        // exactly the chunk's five folds. The grid is 32 threads per chunk.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&core.buffer),
                        Binding::buffer(extra_rows),
                        Binding::buffer(&eq),
                        Binding::buffer(&folds),
                        Binding::value(&params),
                    ],
                    Grid::linear(chunks * THREADS, THREADS),
                )
                .map_err(|e| failed(&e))?;
        }
        let elapsed = batch.commit_and_wait().map_err(|e| failed(&e))?;
        let _ = span.record("gpu_s", elapsed.as_secs_f64());
        #[cfg(test)]
        let _ = self
            .gpu
            .dispatches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: lane 0 of every chunk's SIMD group wrote its five folds.
        let mut folds = unsafe { folds.assume_init() }.map_err(|e| failed(&e))?;
        let sums = folds
            .read()
            .map_err(|e| failed(&e))?
            .as_chunks::<5>()
            .0
            .to_vec();
        let prefix_cycles = core.prefix;
        // Release both guards before `self.carry` drops and takes the extra lock.
        drop(extra);
        drop(core);
        Ok(Some(ShiftFolds {
            sums,
            prefix_cycles,
        }))
    }
}
