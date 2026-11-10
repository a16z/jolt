//! Markos' address-segment/cycle-tile sequence over the current native RAM seed.
//! The generic kernel retains Gruen, the CPU address rounds and all claims.
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex};

use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_field::{One, Ring, Zero};
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
use jolt_witness::RandomAccessRows;

use super::super::ram_trace::NO_ACCESS;
use super::super::ram_val_check::metal::source::{SparseSource, CAPTURE_BYTES};
use super::super::rw_matrix::AddressMajorEntry;
use super::*;

mod sequence;
mod source;
use sequence::Sequence;
use source::Layout;

const THREADS: usize = 256;
const TILE: usize = 4096;
const COLD: usize = 64;
const MIN_PREFIX: usize = 1 << 16;
const KERNELS: &[&str] = &[
    "ram_read_write_address",
    "ram_read_write_address_bounded",
    "ram_read_write_address_hot_count",
    "ram_read_write_address_hot_prefix",
    "ram_read_write_address_hot_scatter",
    "ram_read_write_address_hot_message",
    "ram_read_write_cycle",
    "ram_read_write_endpoint",
    "ram_read_write_reduce",
    "ram_read_write_roots",
    "ram_read_write_cycle_roots",
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Segment {
    offset: u32,
    length: u32,
    capacity: u32,
    aux_offset: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HotChunk {
    hot_index: u32,
    local_offset: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct HotSegment {
    segment_index: u32,
    first_chunk: u32,
    chunk_count: u32,
    aux_offset: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PhaseParams {
    work_items: u32,
    output_stride: u32,
    e_in_length: u32,
    bind: u32,
    emit_message: u32,
    hot_source_aux: u32,
    hot_threshold: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ReductionParams {
    input_count: u32,
    output_count: u32,
    columns: u32,
    reserved: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EndpointParams {
    segments: u32,
    e_in_length: u32,
    source_aux: u32,
    hot_threshold: u32,
    raf: u32,
}
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RootsParams {
    segments: u32,
    source_aux: u32,
    hot_threshold: u32,
    reserved: u32,
}

struct Gpu {
    device: Device,
    library: ShaderLibrary,
}
impl Gpu {
    fn encode<'a>(
        &'a self,
        batch: &mut Batch<'a>,
        name: &str,
        bindings: &[Binding<'a>],
        threads: usize,
    ) -> Result<(), MetalError> {
        if threads == 0 {
            return Ok(());
        }
        let _ = u32_len(threads)?;
        let pipeline = self.library.pipeline(&host_name::<F>(name))?;
        // SAFETY: each caller checks its buffer extents and passes complete 256-lane
        // groups whenever the kernel uses subgroup or threadgroup collectives.
        unsafe {
            batch.dispatch_unchecked(pipeline, bindings, Grid::linear(threads, THREADS))?;
        }
        Ok(())
    }
}

pub(crate) struct MetalRamReadWrite {
    gpu: Arc<Gpu>,
    min_prefix: usize,
}
impl MetalRamReadWrite {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec.source(
            "ram_rw_sequence.metal",
            include_str!("metal/sequence.metal"),
        );
        for name in KERNELS {
            spec = spec.instantiate::<F>(name);
        }
        let library = ShaderLibrary::compile(&device, &spec)?;
        for name in KERNELS {
            let pipeline = library.pipeline(&host_name::<F>(name))?;
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < THREADS
                || pipeline.static_threadgroup_memory_length()
                    > device.limits().max_threadgroup_memory_length
            {
                return Err(invalid("RAM sequence exceeds reflected device resources"));
            }
        }
        Ok(Self {
            gpu: Arc::new(Gpu { device, library }),
            min_prefix: MIN_PREFIX,
        })
    }
}

impl PrepareKernel<F, RamReadWriteChecking<F>> for MetalRamReadWrite {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamReadWriteChecking<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamReadWriteChecking<F>>>, KernelError<F>>
    {
        drop(session.take::<SparseSource>());
        let Some(rows) = witness.random_access() else {
            return OptimizedBackend.prepare(session, witness, inputs);
        };
        let prepared =
            OptimizedBackend::prepare_ram_source(session, witness, inputs, |session, records| {
                if records.value_prefix >= self.min_prefix {
                    if let Some(carry) = SparseSource::from_records(records, CAPTURE_BYTES) {
                        session.park(carry);
                    }
                }
            })?;
        let seed = match prepared {
            RamReadWritePreparation::Ready(kernel) => return Ok(kernel),
            RamReadWritePreparation::Native(seed) => seed,
        };
        let prefix = seed
            .columns
            .addresses
            .prefix_len()
            .max(seed.columns.value_prefix_len());
        let layout = if matches!(seed.order, ReadWriteOrder::CycleFirst)
            && (6..=31).contains(&seed.log_t)
            && prefix >= self.min_prefix
        {
            Layout::new(&self.gpu.device, &seed.columns, 1usize << seed.log_k)
                .map_err(compute_error)?
        } else {
            None
        };
        let Some(layout) = layout else {
            if seed.columns.value_prefix_len() < self.min_prefix {
                let values = map_indices(seed.columns.value_prefix_len(), |cycle| {
                    seed.columns.increment(cycle)
                });
                return Ok(Box::new(seed.into_cpu(values)));
            }
            let (increments, carry) =
                SparseSource::capture(&seed.columns, rows, 1usize << seed.log_t, CAPTURE_BYTES);
            if let Some(carry) = carry {
                session.park(carry);
            }
            return Ok(Box::new(seed.into_cpu(increments)));
        };
        let span = tracing::info_span!(
            "metal_ram_rw_upload",
            accesses = layout.accesses,
            union_rows = layout.union_rows,
            hot_rows = layout.hot_rows,
            peak_bytes = layout.peak_bytes
        );
        let _entered = span.enter();
        let (sequence, carry) = Sequence::new(
            Arc::clone(&self.gpu),
            layout,
            &seed.columns,
            rows,
            seed.log_t,
            seed.gamma,
        )
        .map_err(compute_error)?;
        if let Some(carry) = carry {
            session.park(carry);
        }
        Ok(Box::new(RamReadWriteKernel {
            phase: Some(Phase::Resident {
                cycle: Box::new(sequence),
                gruen: seed.gruen,
            }),
            inc: Increments::Sparse(Vec::new()),
            val_init: seed.val_init,
            gamma: seed.gamma,
            log_t: seed.log_t,
            log_k: seed.log_k,
        }))
    }
}

fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidLibrary {
        reason: reason.into(),
    }
}
fn u32_len(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid("RAM sequence extent exceeds u32"))
}
fn compute_error(error: MetalError) -> SumcheckError<F> {
    SumcheckError::Compute {
        backend: "Metal RAM read/write",
        reason: error.to_string(),
    }
}
