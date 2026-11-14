//! Device build of the claim reduction's prefix–suffix sums from the native
//! rows that the stage-2 and stage-3 Metal members already hold.
use std::mem::MaybeUninit;
use std::sync::Arc;

use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;

use super::super::native_operands::{ForRegistersClaim, SharedCore, SOURCE_HEADER};
use super::*;

const KERNEL: &str = "registers_claim_q";
const FOLD_KERNEL: &str = "registers_claim_fold";
const BACKEND: &str = "Metal registers claim reduction";
const THREADS: usize = 32;
/// Below this many live rows the host scan is already cheap.
const MIN_PREFIX: usize = 1 << 16;

struct Gpu {
    device: Arc<Device>,
    library: ShaderLibrary,
    #[cfg(test)]
    dispatches: std::sync::atomic::AtomicUsize,
}

pub(crate) struct MetalRegistersClaimReduction(Arc<Gpu>);

impl MetalRegistersClaimReduction {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Arc::new(Device::system_default()?);
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec
            .source("native_operands.metal", SOURCE_HEADER)
            .source("registers_claim_q.metal", include_str!("q.metal"))
            .instantiate::<F>(KERNEL)
            .instantiate::<F>(FOLD_KERNEL);
        let library = ShaderLibrary::compile(&device, &spec)?;
        for kernel in [KERNEL, FOLD_KERNEL] {
            if library
                .pipeline(&host_name::<F>(kernel))?
                .thread_execution_width()
                != THREADS
            {
                return Err(MetalError::InvalidDispatch {
                    pipeline: kernel.to_owned(),
                    reason: "claim reduction sums assume a 32-lane execution width".to_owned(),
                });
            }
        }
        Ok(Self(Arc::new(Gpu {
            device,
            library,
            #[cfg(test)]
            dispatches: std::sync::atomic::AtomicUsize::new(0),
        })))
    }

    #[cfg(test)]
    pub(crate) fn dispatches(&self) -> usize {
        self.0.dispatches.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl PrepareKernel<F, RegistersClaimReduction<F>> for MetalRegistersClaimReduction {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersClaimReduction<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersClaimReduction<F>>>, KernelError<F>>
    {
        let source = session
            .take::<ForRegistersClaim>()
            .map(|ForRegistersClaim(core)| {
                Box::new(DeviceSums {
                    gpu: Arc::clone(&self.0),
                    core,
                }) as Box<dyn PrefixSumSource<F>>
            });
        OptimizedRegistersClaimReduction::prepare_with_source(witness, inputs, source)
    }
}

struct DeviceSums {
    gpu: Arc<Gpu>,
    core: SharedCore,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    prefix: u32,
    prefix_vars: u32,
    live_high: u32,
    reserved: u32,
}

fn failed(error: &MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: BACKEND,
        reason: error.to_string(),
    }
}

impl PrefixSumSource<F> for DeviceSums {
    fn column_sums(
        &mut self,
        eq_suffix: &[F],
        prefix_vars: usize,
        cycles: usize,
    ) -> Result<Option<PrefixColumnSums<F>>, SumcheckError<F>> {
        let core = self.core.lock().map_err(|_| SumcheckError::Compute {
            backend: BACKEND,
            reason: "native source lock poisoned".to_owned(),
        })?;
        let width = 1usize << prefix_vars;
        if core.cycles != cycles
            || core.prefix < MIN_PREFIX
            || !width.is_multiple_of(THREADS)
            || eq_suffix.len() != cycles >> prefix_vars
        {
            return Ok(None);
        }
        let (Ok(prefix), Ok(shift), Ok(live_high)) = (
            u32::try_from(core.prefix),
            u32::try_from(prefix_vars),
            u32::try_from(core.prefix.div_ceil(width)),
        ) else {
            return Ok(None);
        };
        let span = tracing::info_span!(
            "metal_registers_claim_sums",
            prefix = core.prefix,
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let device = &self.gpu.device;
        let eq = DeviceBuffer::from_slice(device, eq_suffix).map_err(|e| failed(&e))?;
        let sums =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, 3 * width).map_err(|e| failed(&e))?;
        let params = Params {
            prefix,
            prefix_vars: shift,
            live_high,
            reserved: 0,
        };
        let pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<F>(KERNEL))
            .map_err(|e| failed(&e))?;
        let mut batch = Batch::new(device).map_err(|e| failed(&e))?;
        // SAFETY: thread `x_lo` reads rows `(x_hi << prefix_vars) + x_lo` only
        // while they lie below `prefix`, which the stored `prefix + 1` rows
        // cover, reads `eq_hi[x_hi]` for `x_hi < live_high <= eq_suffix.len()`,
        // and writes exactly its own three sums. The grid is `width` threads.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&core.buffer),
                        Binding::buffer(&eq),
                        Binding::buffer(&sums),
                        Binding::value(&params),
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
        // SAFETY: every thread of the grid wrote its three sums.
        let mut sums = unsafe { sums.assume_init() }.map_err(|e| failed(&e))?;
        let sums = sums
            .read()
            .map_err(|e| failed(&e))?
            .as_chunks::<3>()
            .0
            .to_vec();
        Ok(Some(PrefixColumnSums {
            sums,
            prefix_cycles: core.prefix,
            tail: [core.tail.rd, core.tail.rs1, core.tail.rs2],
        }))
    }

    fn chunk_folds(
        self: Box<Self>,
        eq_prefix: &[F],
        cycles: usize,
    ) -> Result<Option<PrefixColumnSums<F>>, SumcheckError<F>> {
        let core = self.core.lock().map_err(|_| SumcheckError::Compute {
            backend: BACKEND,
            reason: "native source lock poisoned".to_owned(),
        })?;
        let width = eq_prefix.len();
        if core.cycles != cycles
            || core.prefix < MIN_PREFIX
            || !width.is_power_of_two()
            || !width.is_multiple_of(THREADS)
            || !cycles.is_multiple_of(width)
        {
            return Ok(None);
        }
        let chunks = cycles / width;
        let (Ok(prefix), Some(Ok(_threads))) = (
            u32::try_from(core.prefix),
            chunks.checked_mul(THREADS).map(u32::try_from),
        ) else {
            return Ok(None);
        };
        let span = tracing::info_span!(
            "metal_registers_claim_folds",
            prefix = core.prefix,
            gpu_s = tracing::field::Empty
        );
        let _entered = span.enter();
        let device = &self.gpu.device;
        let eq = DeviceBuffer::from_slice(device, eq_prefix).map_err(|e| failed(&e))?;
        let folds =
            DeviceBuffer::<MaybeUninit<F>>::uninit(device, 3 * chunks).map_err(|e| failed(&e))?;
        let params = Params {
            prefix,
            prefix_vars: width.trailing_zeros(),
            live_high: 0,
            reserved: 0,
        };
        let pipeline = self
            .gpu
            .library
            .pipeline(&host_name::<F>(FOLD_KERNEL))
            .map_err(|e| failed(&e))?;
        let mut batch = Batch::new(device).map_err(|e| failed(&e))?;
        // SAFETY: the SIMD group of chunk `x_hi` reads rows
        // `(x_hi << prefix_vars) + x_lo` only while they lie below `prefix`,
        // which the stored `prefix + 1` rows cover, reads `eq_lo[x_lo]` for
        // `x_lo < width`, and its lane 0 writes exactly the chunk's three
        // folds. The grid is 32 threads per chunk.
        unsafe {
            batch
                .dispatch_unchecked(
                    pipeline,
                    &[
                        Binding::buffer(&core.buffer),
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
        // SAFETY: lane 0 of every chunk's SIMD group wrote its three folds.
        let mut folds = unsafe { folds.assume_init() }.map_err(|e| failed(&e))?;
        let sums = folds
            .read()
            .map_err(|e| failed(&e))?
            .as_chunks::<3>()
            .0
            .to_vec();
        Ok(Some(PrefixColumnSums {
            sums,
            prefix_cycles: core.prefix,
            tail: [core.tail.rd, core.tail.rs1, core.tail.rs2],
        }))
    }
}
