//! Proof-local native source and the complete Outer opening consumer.
use super::super::native_operands::{
    compute_error, invalid, ForProduct, ForRegisters, InputTerms, SharedCore, SOURCE_HEADER,
};
use super::super::spartan_product::metal::ProductGpu;
#[cfg(not(feature = "field-inline"))]
use super::super::spartan_product::metal::ResidentPair;
use super::native::{self, ColumnWidth, OuterSource, SCRATCH_BYTES};
use super::*;
use crate::metal::ProofScratch;
use bytemuck_derive::{Pod, Zeroable};
use jolt_akita::AkitaField as F;
use jolt_field::{Ring, Zero};
use jolt_metal::runtime::BufferHeap;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::{ErrorClass, MetalError};
use jolt_witness::RandomAccessRows;
use std::mem::MaybeUninit;
use std::sync::{Mutex, Weak};

#[cfg(not(feature = "field-inline"))]
mod remainder;
mod shift;
pub(crate) use shift::MetalSpartanShift;
#[cfg(not(feature = "field-inline"))]
mod uniskip;
const UNISKIP: &str = "spartan_outer_uniskip";
const REDUCE: &str = "spartan_outer_reduce";
const REDUCE_ROWS: usize = 1024;
const PREPARE: &str = "spartan_outer_prepare";
const COLLAPSE: &str = "spartan_outer_collapse";
/// The opening kernel of each [`ColumnWidth`], in `ColumnWidth::ALL` order.
const OPENINGS: [&str; 3] = [
    "spartan_outer_openings_flags",
    "spartan_outer_openings_words",
    "spartan_outer_openings_wide",
];
/// The most columns one opening group accumulates beside each other.
const OPENING_COLUMNS: usize = 10;
const THREADS: usize = 256;
const MIN_PREFIX: usize = 1 << 16;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct OuterParams {
    first_block: u32,
    blocks: u32,
    count: u32,
    in_len: u32,
    prefix: u32,
    cycles: u32,
    columns: u32,
    need_one: u32,
}
struct OuterGpu {
    #[cfg(not(feature = "field-inline"))]
    pairs: Arc<ProductGpu>,
    device: Arc<Device>,
    library: ShaderLibrary,
    terms: InputTerms,
    columns: Option<Vec<u32>>,
    min_prefix: usize,
    #[cfg(not(feature = "field-inline"))]
    reduce_rows: usize,
}
#[derive(Clone)]
pub(crate) struct MetalOuterUniskip(Arc<OuterGpu>);
/// A replaced Outer slot must not retain a source through its commit wrapper.
pub(crate) struct EarlyOuterCapture(Weak<OuterGpu>);
pub(crate) struct OuterCaptureJob {
    gpu: Arc<OuterGpu>,
    identity: RandomAccessRows,
    cycles: usize,
}
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct PreparedOuterSource {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Weak<OuterGpu>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    source: Arc<OuterSource>,
    /// Built beside the commitment so stage 1 starts on the device.
    #[cfg(not(feature = "field-inline"))]
    #[cfg_attr(feature = "allocative", allocative(skip))]
    grouping: Option<uniskip::Grouping>,
}
impl EarlyOuterCapture {
    pub(crate) fn prepare(
        &self,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Option<OuterCaptureJob> {
        let gpu = self.0.upgrade()?;
        let identity = gpu.source_identity(witness, log_t)?;
        Some(OuterCaptureJob {
            gpu,
            identity,
            cycles: 1 << log_t,
        })
    }
}
impl OuterCaptureJob {
    #[tracing::instrument(skip_all, name = "metal_outer_early_capture")]
    pub(crate) fn capture(self) -> Result<Option<PreparedOuterSource>, KernelError<F>> {
        let source = OuterSource::capture(
            &self.gpu.device,
            self.identity,
            self.cycles,
            self.gpu.min_prefix,
        )?;
        let Some(source) = source else {
            return Ok(None);
        };
        // A device short of room for the groups builds them in stage 1, after
        // the commitment's buffers are gone.
        #[cfg(not(feature = "field-inline"))]
        let grouping = match uniskip::Grouping::of_source(&self.gpu.device, &source) {
            Ok(grouping) => Some(grouping),
            Err(error) if error.class() == ErrorClass::Capacity => None,
            Err(error) => return Err(compute_error(error).into()),
        };
        Ok(Some(PreparedOuterSource {
            gpu: Arc::downgrade(&self.gpu),
            source,
            #[cfg(not(feature = "field-inline"))]
            grouping,
        }))
    }
}
impl PreparedOuterSource {
    /// The captured native core rows.
    pub(crate) fn core(&self) -> &SharedCore {
        &self.source.shared.core
    }

    fn validate(
        &self,
        gpu: &Arc<OuterGpu>,
        identity: &RandomAccessRows,
        cycles: usize,
    ) -> Result<(), KernelError<F>> {
        let core = self
            .source
            .shared
            .core
            .lock()
            .map_err(|_| compute_error(invalid("Outer core lock poisoned")))?;
        if !self.gpu.ptr_eq(&Arc::downgrade(gpu))
            || core.cycles != cycles
            || !core.identity.same_source(identity)
        {
            return Err(KernelError::InvariantViolation {
                reason: "prepared Outer source belongs to a different witness or factory",
            });
        }
        Ok(())
    }
}
impl OuterGpu {
    fn source_identity(
        &self,
        witness: &dyn JoltWitnessPlane<F>,
        log_t: usize,
    ) -> Option<RandomAccessRows> {
        #[cfg(feature = "field-inline")]
        if witness.field_inline().is_some() {
            return None;
        }
        if self.columns.is_none() || !(6..=31).contains(&log_t) {
            return None;
        }
        witness.random_access()
    }
}
impl MetalOuterUniskip {
    /// The stage-3 shift slot, which reads this slot's native rows.
    pub(crate) fn shift(&self) -> Result<MetalSpartanShift, MetalError> {
        MetalSpartanShift::new(Arc::clone(&self.0.device), self.0.min_prefix)
    }
    pub(crate) fn early_capture(&self) -> EarlyOuterCapture {
        EarlyOuterCapture(Arc::downgrade(&self.0))
    }
    pub(crate) fn with_product(pairs: Arc<ProductGpu>) -> Result<Self, MetalError> {
        let device = Arc::clone(&pairs.device);
        let terms = pairs.terms;
        let columns = SPARTAN_OUTER_R1CS_INPUTS
            .into_iter()
            .map(native::column)
            .collect();
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        spec = spec
            .source("native_operands.metal", SOURCE_HEADER)
            .source(
                "outer_reduce_geometry",
                &format!(
                    "#define OUTER_REDUCE_ROWS {REDUCE_ROWS}\n#define OUTER_OPENING_COLUMNS {OPENING_COLUMNS}"
                ),
            )
            .source("spartan_outer.metal", include_str!("outer.metal"))
            .instantiate::<F>(OPENINGS[0])
            .instantiate::<F>(OPENINGS[1])
            .instantiate::<F>(OPENINGS[2])
            .instantiate::<F>(UNISKIP)
            .instantiate::<F>(REDUCE)
            .instantiate::<F>(PREPARE)
            .instantiate::<F>(COLLAPSE);
        let library = ShaderLibrary::compile(&device, &spec)?;
        for name in OPENINGS
            .into_iter()
            .chain([UNISKIP, REDUCE, PREPARE, COLLAPSE])
        {
            let pipeline = library.pipeline(&host_name::<F>(name))?;
            if pipeline.thread_execution_width() != 32
                || pipeline.max_total_threads_per_threadgroup() < THREADS
                || pipeline.static_threadgroup_memory_length()
                    > device.limits().max_threadgroup_memory_length
            {
                return Err(invalid("Outer requires SIMD32 and 256 threads"));
            }
        }
        Ok(Self(Arc::new(OuterGpu {
            #[cfg(not(feature = "field-inline"))]
            pairs,
            device,
            library,
            terms,
            columns,
            min_prefix: MIN_PREFIX,
            #[cfg(not(feature = "field-inline"))]
            reduce_rows: REDUCE_ROWS,
        })))
    }
}
impl UniskipKernel<F, OuterRemainder<F>> for MetalOuterUniskip {
    #[tracing::instrument(
        skip_all,
        name = "SpartanOuterUniskip::prepare",
        fields(early_capture = false)
    )]
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<(), KernelError<F>> {
        let prepared = session.take::<PreparedOuterSource>();
        let Some(identity) = self.0.source_identity(witness, log_t) else {
            if prepared.is_some() {
                return Err(KernelError::InvariantViolation {
                    reason: "prepared Outer source supplied to an unsupported witness or domain",
                });
            }
            return OptimizedOuterUniskip.prepare(session, log_t, tau, witness);
        };
        #[cfg(not(feature = "field-inline"))]
        let mut grouping = None;
        let source = if let Some(prepared) = prepared {
            prepared.validate(&self.0, &identity, 1 << log_t)?;
            if !prepared
                .source
                .admit_continuation(&self.0.device)
                .map_err(compute_error)?
            {
                drop(prepared);
                return OptimizedOuterUniskip.prepare(session, log_t, tau, witness);
            }
            let _ = tracing::Span::current().record("early_capture", true);
            #[cfg(not(feature = "field-inline"))]
            {
                grouping = prepared.grouping;
            }
            prepared.source
        } else {
            // Early capacity or thread-creation decline is retried here after
            // stage0 temporaries drop. No completed source is captured twice.
            let Some(source) =
                OuterSource::capture(&self.0.device, identity, 1 << log_t, self.0.min_prefix)?
            else {
                return OptimizedOuterUniskip.prepare(session, log_t, tau, witness);
            };
            source
        };
        let prefix = source
            .shared
            .core
            .lock()
            .map_err(|_| compute_error(invalid("Outer core lock poisoned")))?
            .prefix;
        let compute = Arc::new(ResidentOuter {
            heap: ProofScratch::for_session(session, &self.0.device, log_t)
                .map_err(compute_error)?,
            gpu: Arc::clone(&self.0),
            source: Arc::clone(&source),
            prefix,
            claims: Mutex::new(None),
            #[cfg(not(feature = "field-inline"))]
            grouping: Mutex::new(grouping),
        });
        OptimizedOuterUniskip::prepare_from_store(
            session,
            log_t,
            tau,
            BundleStore::resolve(witness, 1 << log_t)?,
            Some(compute),
            #[cfg(feature = "field-inline")]
            Vec::new(),
        )?;
        // The source is complete and uniskip preparation succeeded. Protocol
        // ordering keeps Product after Outer; any later compute error aborts
        // the proof/session, rather than falling back after transcript progress.
        session.park(ForProduct(Arc::clone(&source.shared)));
        session.park(shift::ForShift::new(Arc::clone(&source)));
        if std::env::var("JOLT_METAL_REGISTERS_SHARED_CORE").as_deref() != Ok("0") {
            session.park(ForRegisters(Arc::clone(&source.shared.core)));
        }
        Ok(())
    }
    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        late_tau: &[F],
        inputs: &(),
    ) -> Result<UnivariatePoly<F>, KernelError<F>> {
        OptimizedOuterUniskip.first_round_poly(session, late_tau, inputs)
    }
}
struct OuterClaims {
    point: Vec<F>,
    values: Vec<F>,
}
struct ResidentOuter {
    heap: Option<Arc<BufferHeap>>,
    gpu: Arc<OuterGpu>,
    source: Arc<OuterSource>,
    prefix: usize,
    claims: Mutex<Option<OuterClaims>>,
    /// Category groups built with the source, until the uniskip takes them.
    #[cfg(not(feature = "field-inline"))]
    grouping: Mutex<Option<uniskip::Grouping>>,
}
impl OuterCompute<F> for ResidentOuter {
    fn prefix_cycles(&self) -> usize {
        self.prefix
    }
    #[cfg(not(feature = "field-inline"))]
    fn extension_values(&self, tau_low: &[F]) -> Result<Vec<F>, KernelError<F>> {
        self.extended_values(tau_low)
    }
    #[cfg(not(feature = "field-inline"))]
    fn prepare_columns(
        &self,
        folds: &PreparedBFolds<F>,
        lagrange: &[F],
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<Box<dyn PrefixProductDevice<F>>, KernelError<F>> {
        self.prepare_remainder(folds, lagrange, eq)
            .map_err(|error| compute_error(error).into())
    }
    fn finish_openings(&self, point: &[F]) -> Result<(), SumcheckError<F>> {
        self.openings(point).map_err(compute_error)
    }
    fn cached_openings(&self, point: &[F]) -> Result<Vec<F>, SumcheckKernelError<F>> {
        let invalid = || SumcheckKernelError::InvariantViolation {
            reason: "Outer opening cache is absent, poisoned or has a different point",
        };
        let cache = self.claims.lock().map_err(|_| invalid())?;
        let claims = cache.as_ref().ok_or_else(invalid)?;
        if claims.point != point {
            return Err(invalid());
        }
        Ok(claims.values.clone())
    }
}
impl ResidentOuter {
    fn openings(&self, point: &[F]) -> Result<(), MetalError> {
        let mut cache = self
            .claims
            .lock()
            .map_err(|_| invalid("Outer opening cache poisoned"))?;
        if let Some(claims) = cache.as_ref() {
            if claims.point != point {
                return Err(invalid("Outer opening point changed"));
            }
            return Ok(());
        }
        let span = tracing::info_span!("metal_outer_openings", gpu_s = tracing::field::Empty);
        let _span = span.enter();
        let core = self
            .source
            .shared
            .core
            .lock()
            .map_err(|_| invalid("Outer core lock poisoned"))?;
        if point.len() != core.cycles.ilog2() as usize {
            return Err(invalid("Outer opening point dimension"));
        }
        let columns = self
            .gpu
            .columns
            .as_ref()
            .ok_or_else(|| invalid("unsupported Outer columns"))?;
        let weights = PrefixCycleWeights::new(point, core.prefix);
        let tail = weights.block(weights.blocks() - 1);
        let (inner, outer) = weights.split_evals();
        let inner_buffer = DeviceBuffer::from_slice(&self.gpu.device, inner)?;
        let outer_buffer = DeviceBuffer::from_slice(&self.gpu.device, outer)?;
        // Each width's columns, with their places in the canonical order, in
        // chunks of equal length up to OPENING_COLUMNS.
        let mut kinds = Vec::with_capacity(ColumnWidth::ALL.len());
        for (width, name) in ColumnWidth::ALL.into_iter().zip(OPENINGS) {
            let places: Vec<_> = (0..columns.len())
                .filter(|&place| ColumnWidth::of(columns[place]) == width)
                .collect();
            if places.is_empty() {
                continue;
            }
            let locations: Vec<_> = places.iter().map(|&place| columns[place]).collect();
            let chunks = places.len().div_ceil(OPENING_COLUMNS);
            kinds.push((
                name,
                DeviceBuffer::from_slice(&self.gpu.device, &locations)?,
                word(places.len().div_ceil(chunks))?,
                chunks,
                places,
            ));
        }
        let lookup = self
            .source
            .shared
            .lookup
            .lock()
            .map_err(|_| invalid("Outer lookup lock poisoned"))?;
        let extra = self
            .source
            .extra
            .lock()
            .map_err(|_| invalid("Outer extra lock poisoned"))?;
        let extra_buffer = extra
            .as_ref()
            .ok_or_else(|| invalid("Outer source released before openings"))?;
        let blocks = tail.start.div_ceil(inner.len());
        let window = (SCRATCH_BYTES / 2 / (columns.len() * size_of::<F>())).max(1);
        let mut values = vec![F::zero(); columns.len()];
        let mut gpu_s = 0.0;
        for first in (0..blocks).step_by(window) {
            let count = window.min(blocks - first);
            let partials = kinds
                .iter()
                .map(|(.., places)| {
                    DeviceBuffer::<MaybeUninit<F>>::uninit(&self.gpu.device, count * places.len())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let params = kinds
                .iter()
                .map(|(.., places)| {
                    Ok(OuterParams {
                        first_block: word(first)?,
                        blocks: word(count)?,
                        count: word(tail.start)?,
                        in_len: word(inner.len())?,
                        prefix: word(core.prefix)?,
                        cycles: word(core.cycles)?,
                        columns: word(places.len())?,
                        need_one: 0,
                    })
                })
                .collect::<Result<Vec<_>, MetalError>>()?;
            let mut batch = Batch::new(&self.gpu.device)?;
            for (((name, locations, width, chunks, _), partials), params) in
                kinds.iter().zip(&partials).zip(&params)
            {
                // SAFETY: each block/column-chunk group writes one partial for
                // each of its columns; the chunks cover every column of the
                // width once. The source includes its tail representative and
                // guards logical-end successors.
                unsafe {
                    batch.dispatch_unchecked(
                        self.gpu.library.pipeline(&host_name::<F>(name))?,
                        &[
                            Binding::buffer(&core.buffer),
                            Binding::buffer(&*lookup),
                            Binding::buffer(extra_buffer),
                            Binding::buffer(locations),
                            Binding::buffer(&inner_buffer),
                            Binding::buffer(&outer_buffer),
                            Binding::buffer(partials),
                            Binding::value(params),
                            Binding::value(&self.gpu.terms),
                            Binding::value(width),
                        ],
                        Grid::linear(count * chunks * THREADS, THREADS),
                    )?;
                }
            }
            gpu_s += batch.commit_and_wait()?.as_secs_f64();
            for (partials, (.., places)) in partials.into_iter().zip(&kinds) {
                // SAFETY: completed groups wrote every scalar partial.
                let mut partials = unsafe { partials.assume_init() }?;
                for row in partials.read()?.chunks_exact(places.len()) {
                    for (&place, &value) in places.iter().zip(row) {
                        values[place] += value;
                    }
                }
            }
        }
        let mass = tail.inner[0] * tail.outer;
        let mut flags = vec![F::zero(); columns.len()];
        let mut scalars = vec![F::zero(); columns.len()];
        self.source.tail.visit_claims(
            |index, flag| flags[index] = F::from_bool(flag),
            |index, magnitude, positive| {
                let value = F::from_u128(magnitude);
                scalars[index] = if positive { value } else { -value };
            },
        );
        for ((value, flag), scalar) in values.iter_mut().zip(flags).zip(scalars) {
            *value += mass * (flag + scalar);
        }
        let _ = span.record("gpu_s", gpu_s);
        *cache = Some(OuterClaims {
            point: point.to_vec(),
            values,
        });
        drop(extra);
        drop(lookup);
        drop(core);
        self.source.release_outer()?;
        Ok(())
    }
}
fn word(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid("Outer index exceeds uint"))
}

#[cfg(all(test, not(feature = "field-inline")))]
mod tests;
