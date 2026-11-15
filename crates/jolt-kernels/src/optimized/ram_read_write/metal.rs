//! Markos' address-segment/cycle-tile sequence over the current native RAM seed.
//! The generic kernel retains Gruen, the CPU address rounds and all claims.
use std::mem::MaybeUninit;
use std::sync::{Arc, Mutex, Weak};

use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_field::{One, Ring, Zero};
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;
use jolt_poly::EqPolynomial;
use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
use jolt_witness::RandomAccessRows;

#[cfg(feature = "parallel")]
use super::super::ram_trace::{EarlyRamResident, ResidentBuild};
use super::super::ram_trace::{RamAddresses, NO_ACCESS};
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
    "ram_read_write_raf_hot",
    "ram_read_write_raf_hot_reduce",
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
pub(crate) struct MetalRamRaf {
    gpu: Arc<Gpu>,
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
    pub(crate) fn raf(&self) -> MetalRamRaf {
        MetalRamRaf {
            gpu: Arc::clone(&self.gpu),
        }
    }
    #[cfg(feature = "parallel")]
    pub(crate) fn early_sequence(&self) -> EarlyRamSequence {
        EarlyRamSequence {
            gpu: Arc::clone(&self.gpu),
            min_prefix: self.min_prefix,
        }
    }
}

/// Builds a trace's device sequence beside stage 1, on the thread that
/// collects its value columns: the layout and its fill read only the trace,
/// and stage 2 otherwise opens with them while the device waits.
#[cfg(feature = "parallel")]
pub(crate) struct EarlyRamSequence {
    gpu: Arc<Gpu>,
    min_prefix: usize,
}

/// A sequence built before stage 2 drew its batching challenge, with the
/// columns and geometry it was built for.
#[cfg(feature = "parallel")]
struct EarlySequence {
    sequence: Sequence,
    carry: Option<SparseSource>,
    addresses: Arc<RamAddresses>,
    k: usize,
    log_t: usize,
}

#[cfg(feature = "parallel")]
impl EarlyRamSequence {
    /// The build for a trace over `k` addresses. It declines, leaving stage 2
    /// to prepare as it would have, wherever stage 2's own path would not
    /// build this sequence; an error there is stage 2's to report.
    pub(crate) fn build(&self, k: usize) -> ResidentBuild {
        let (gpu, min_prefix) = (Arc::clone(&self.gpu), self.min_prefix);
        Box::new(move |columns, rows| {
            let log_t = columns.addresses.len().checked_ilog2()? as usize;
            let prefix = columns
                .addresses
                .prefix_len()
                .max(columns.value_prefix_len());
            if !(6..=31).contains(&log_t) || prefix < min_prefix {
                return None;
            }
            let layout = Layout::new(&gpu.device, columns, k).ok().flatten()?;
            let _span = tracing::info_span!("metal_ram_rw_upload", early = true).entered();
            let (sequence, carry) =
                Sequence::new(gpu, layout, columns, rows.clone(), log_t, F::zero()).ok()?;
            Some(Box::new(EarlySequence {
                sequence,
                carry,
                addresses: Arc::clone(&columns.addresses),
                k,
                log_t,
            }))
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
        drop(session.take::<RafSource>());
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
        let native = matches!(seed.order, ReadWriteOrder::CycleFirst)
            && (6..=31).contains(&seed.log_t)
            && prefix >= self.min_prefix;
        #[cfg(feature = "parallel")]
        let early = session
            .take::<EarlyRamResident>()
            .and_then(|resident| resident.0.downcast::<EarlySequence>().ok())
            .filter(|early| {
                native
                    && early.k == 1usize << seed.log_k
                    && early.log_t == seed.log_t
                    && Arc::ptr_eq(&early.addresses, &seed.columns.addresses)
            })
            .map(|early| {
                let EarlySequence {
                    mut sequence,
                    carry,
                    ..
                } = *early;
                sequence.set_gamma(seed.gamma);
                (sequence, carry)
            });
        #[cfg(not(feature = "parallel"))]
        let early = None;
        let layout = if native && early.is_none() {
            Layout::new(&self.gpu.device, &seed.columns, 1usize << seed.log_k)
                .map_err(compute_error)?
        } else {
            None
        };
        let resident = match (early, layout) {
            (Some(early), _) => Some(early),
            (None, Some(layout)) => {
                let span = tracing::info_span!(
                    "metal_ram_rw_upload",
                    accesses = layout.accesses,
                    union_rows = layout.union_rows,
                    hot_rows = layout.hot_rows,
                    peak_bytes = layout.peak_bytes
                );
                let _entered = span.enter();
                Some(
                    Sequence::new(
                        Arc::clone(&self.gpu),
                        layout,
                        &seed.columns,
                        rows.clone(),
                        seed.log_t,
                        seed.gamma,
                    )
                    .map_err(compute_error)?,
                )
            }
            (None, None) => None,
        };
        let Some((sequence, carry)) = resident else {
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
        if let Some(carry) = carry {
            session.park(carry);
        }
        session.park(RafSource {
            plane: Arc::downgrade(&sequence.address),
            gpu: Arc::clone(&self.gpu),
            source: rows,
            addresses: Arc::clone(&seed.columns.addresses),
            log_t: seed.log_t,
            log_k: seed.log_k,
        });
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

// Published only after complete source initialization. Stage2 prepares RAF before
// it binds RW, so this borrow needs no duplicate source or challenge callback.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RafSource {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    plane: Weak<Mutex<sequence::AddressPlane>>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<Gpu>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: RandomAccessRows,
    addresses: Arc<RamAddresses>,
    log_t: usize,
    log_k: usize,
}
impl PrepareKernel<F, RamRafEvaluation<F>> for MetalRamRaf {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RamRafEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamRafEvaluation<F>>>, KernelError<F>> {
        let Some(source) = session.take::<RafSource>() else {
            return OptimizedBackend.prepare(session, witness, inputs);
        };
        let relation = inputs.relation;
        let dims = relation.read_write_dimensions();
        if source.log_t != dims.log_t()
            || source.log_k != dims.log_k()
            || relation.ram_log_k() != dims.log_k()
            || relation.tau_low().len() != dims.log_t()
            || !Arc::ptr_eq(&source.gpu, &self.gpu)
            || !witness
                .random_access()
                .is_some_and(|rows| rows.same_source(&source.source))
        {
            return Err(KernelError::InvariantViolation {
                reason: "resident RAM RAF source/domain mismatch",
            });
        }
        let addresses = SharedRamAddresses::shared(session, witness, dims.log_t())?;
        if !Arc::ptr_eq(&addresses, &source.addresses) {
            return Err(KernelError::InvariantViolation {
                reason: "resident RAM RAF address identity mismatch",
            });
        }
        let plane = source
            .plane
            .upgrade()
            .ok_or(KernelError::InvariantViolation {
                reason: "resident RAM source retired before RAF preparation",
            })?;
        let mut plane = plane.lock().map_err(|_| KernelError::InvariantViolation {
            reason: "resident RAM source lock poisoned",
        })?;
        if plane.bound != 0 {
            return Err(KernelError::InvariantViolation {
                reason: "RAM RAF prepared after resident source binding",
            });
        }
        let split = relation.tau_low().len() / 2;
        let e_out = EqPolynomial::evals(&relation.tau_low()[..split], None);
        let e_in = EqPolynomial::evals(&relation.tau_low()[split..], None);
        let folded = plane.raf(&self.gpu, &e_in, &e_out).map_err(compute_error)?;
        drop(plane);
        RamCycleRecords::consumed(session, false);
        OptimizedBackend::prepare_ram_raf_folded(inputs, folded)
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

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "existing reference oracle fails immediately"
)]
pub(crate) mod tests;
