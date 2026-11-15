use jolt_akita::AkitaField;
use jolt_field::Zero;
use jolt_metal::runtime::{
    host_name, Batch, Binding, Device, DeviceBuffer, Grid, LibrarySpec, ShaderLibrary,
};
use jolt_metal::shaders::FIELD_HEADERS;
use jolt_metal::MetalError;

use std::sync::Mutex;
use std::thread::{Builder, JoinHandle};

#[cfg(feature = "parallel")]
use rayon::ThreadPoolBuilder;

use super::super::metal_rows::{ResidentInstructionRows, UploadedRows};
use super::*;

mod address;

const MIN_GPU_PREFIX: usize = 1 << 16;
const CPU_TAIL_ROWS: usize = 1 << 12;
const MAX_SIMDGROUPS: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq)]
enum HistogramMode {
    Full,
    Split,
}

impl HistogramMode {
    fn shader_mode(self) -> u8 {
        match self {
            Self::Full => 0,
            Self::Split => 1,
        }
    }
}

pub(crate) struct MetalInstructionReadRaf(Arc<ReadRafGpu>);

/// Lets an earlier stage start this kernel's scan prelude. The prelude needs
/// only the instruction rows and the claim-reduction point, both fixed by the
/// end of stage 2, so it can be built while later stages keep the device busy.
#[derive(Clone)]
pub(crate) struct EarlyReadRaf(Arc<ReadRafGpu>);

/// One proof's early prelude, as the stage-2 kernel that learns the point
/// holds it. The session holds the other end and decides when to build.
pub(crate) struct EarlyScan(Arc<EarlyShared>);

/// The session's end of an [`EarlyScan`].
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct EarlyScanCarry(#[cfg_attr(feature = "allocative", allocative(skip))] Arc<EarlyShared>);

struct EarlyShared {
    gpu: Arc<ReadRafGpu>,
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    state: Mutex<EarlyState>,
}

#[derive(Default)]
struct EarlyState {
    point: Option<Vec<AkitaField>>,
    job: Option<EarlyJob>,
}

struct EarlyJob {
    owner: Arc<ResidentInstructionRows>,
    worker: Option<JoinHandle<Result<ScanPrelude<AkitaField>, KernelError<AkitaField>>>>,
}

impl Drop for EarlyJob {
    /// A job nobody collected still finishes before its buffers go away.
    fn drop(&mut self) {
        if let Some(worker) = self.worker.take() {
            drop(worker.join());
        }
    }
}

impl EarlyReadRaf {
    /// `None` when the session holds no prepared instruction rows for this
    /// witness, or `JOLT_METAL_EARLY_READ_RAF=0` turns the early build off.
    pub(crate) fn arm(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        cycles: usize,
    ) -> Option<EarlyScan> {
        if std::env::var("JOLT_METAL_EARLY_READ_RAF").as_deref() == Ok("0") {
            return None;
        }
        let rows = InstructionCycleRow::prepared(session, witness, cycles)
            .ok()
            .flatten()?;
        let shared = Arc::new(EarlyShared {
            gpu: Arc::clone(&self.0),
            rows,
            state: Mutex::default(),
        });
        session.park(EarlyScanCarry(Arc::clone(&shared)));
        Some(EarlyScan(shared))
    }
}

impl EarlyScan {
    /// Records the claim-reduction point the prelude will be built for.
    pub(crate) fn set_point(&self, r_reduction: &[AkitaField]) {
        if let Ok(mut state) = self.0.state.lock() {
            if state.point.is_none() {
                state.point = Some(r_reduction.to_vec());
            }
        }
    }
}

impl EarlyShared {
    /// Starts the build on its own thread once the point is known. A second
    /// call or a failed spawn does nothing: stage 5 then builds the prelude.
    fn launch(&self) {
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        if state.job.is_some() {
            return;
        }
        let Some(point) = state.point.clone() else {
            return;
        };
        let owner = ResidentInstructionRows::detached(&self.rows);
        let (gpu, rows) = (Arc::clone(&self.gpu), Arc::clone(&self.rows));
        let scan_owner = Arc::clone(&owner);
        let parent = tracing::Span::current();
        let worker = Builder::new()
            .name("jolt-read-raf-early".into())
            .spawn(move || {
                let build = || {
                    ScanPrelude::build(&point, rows, |input| {
                        prepare_address_scan(&gpu, &scan_owner, input, MIN_GPU_PREFIX)
                    })
                };
                // The build shares the host with the stage it runs beside,
                // so it gets a pool of its own: on the caller's pool its long
                // tasks hold every worker, and each short parallel step of
                // that stage's rounds waits behind them with the device
                // idle. Two thirds of the cores finish before the stage
                // does; `JOLT_METAL_EARLY_READ_RAF_THREADS` overrides the
                // width.
                #[cfg(feature = "parallel")]
                let pool = std::env::var("JOLT_METAL_EARLY_READ_RAF_THREADS")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .or_else(|| Some((rayon::current_num_threads() * 2).div_ceil(3)))
                    .filter(|&threads| threads > 0)
                    .and_then(|threads| ThreadPoolBuilder::new().num_threads(threads).build().ok());
                #[cfg(feature = "parallel")]
                if let Some(pool) = pool {
                    return parent.in_scope(|| pool.install(build));
                }
                parent.in_scope(build)
            });
        if let Ok(worker) = worker {
            state.job = Some(EarlyJob {
                owner,
                worker: Some(worker),
            });
        }
    }
}

/// Starts the session's armed early prelude, if its point has been recorded.
pub(crate) fn launch_early_scan(session: &ProofSession) {
    if let Some(carry) = session.state::<EarlyScanCarry>() {
        carry.0.launch();
    }
}

impl MetalInstructionReadRaf {
    pub(crate) fn early(&self) -> EarlyReadRaf {
        EarlyReadRaf(Arc::clone(&self.0))
    }
}

impl MetalInstructionReadRaf {
    pub(crate) fn new() -> Result<Self, MetalError> {
        let device = Device::system_default()?;
        let histogram_mode = if std::env::var("JOLT_METAL_READRAF_SELECTED").as_deref() == Ok("0") {
            HistogramMode::Full
        } else {
            HistogramMode::Split
        };
        let mut spec = LibrarySpec::new();
        for (name, source) in FIELD_HEADERS {
            spec = spec.source(name, source);
        }
        let mut spec = spec
            .source(
                "read_raf_geometry",
                &format!("#define READ_RAF_MAX_SIMDGROUPS {MAX_SIMDGROUPS}"),
            )
            .source("read_raf.metal", include_str!("read_raf.metal"))
            .instantiate::<AkitaField>("read_raf_round5")
            .instantiate::<AkitaField>("read_raf_round9")
            .instantiate::<AkitaField>("read_raf_round17");
        spec = spec.source(
            "address_geometry",
            &format!(
                "#define ADDRESS_BINS {CHUNK_SIZE}u\n#define ADDRESS_JOB_LANES {}u\n#define ADDRESS_UNIFORM_SIMD {}\n#define ADDRESS_SELECTED {}",
                address::JOB_LANES,
                u8::from(std::env::var("JOLT_METAL_READRAF_UNIFORM_SIMD").as_deref() != Ok("0")),
                histogram_mode.shader_mode(),
            ),
        );
        spec = spec.source(
            "one_hot_atomic.metal",
            include_str!("../one_hot_atomic.metal"),
        );
        spec = spec.source("address.metal", include_str!("metal/address.metal"));
        for name in address::KERNELS {
            spec = spec.instantiate::<AkitaField>(name);
        }
        let alias_name = host_name::<AkitaField>("address_combine_aliased");
        let field = <AkitaField as jolt_metal::runtime::MslType>::MSL_NAME;
        spec = spec
            .source(
                "address_combine_alias.metal",
                &format!(
                    "template [[host_name(\"{alias_name}\")]] [[kernel]] \
                 decltype(address_combine<{field}, true>) address_combine<{field}, true>;"
                ),
            )
            .kernel(&alias_name);
        #[cfg(test)]
        {
            spec = spec.instantiate::<AkitaField>("address_suffix_oracle");
            spec = spec.instantiate::<AkitaField>("address_accumulator_oracle");
        }
        if histogram_mode == HistogramMode::Split {
            spec = spec.instantiate::<AkitaField>("address_histogram_classify");
            for (name, radix, lanes) in [
                ("address_histogram_full", false, address::JOB_LANES),
                ("address_histogram_radix16", true, address::JOB_LANES),
                ("address_histogram_radix16_one", true, 1),
                ("address_histogram_radix16_two", true, 2),
            ] {
                let host = host_name::<AkitaField>(name);
                spec = spec.source(name, &format!(
                    "template [[host_name(\"{host}\")]] [[kernel]] decltype(address_histogram_selected<{field}, {radix}, {lanes}>) address_histogram_selected<{field}, {radix}, {lanes}>;"
                )).kernel(&host);
            }
        }
        let library = ShaderLibrary::compile(&device, &spec)?;
        Ok(Self(Arc::new(ReadRafGpu {
            device,
            library,
            histogram_mode,
        })))
    }
}

impl PrepareKernel<AkitaField, InstructionReadRaf<AkitaField>> for MetalInstructionReadRaf {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, InstructionReadRaf<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = InstructionReadRaf<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        // A finished early prelude and the projection owner it filled. A
        // build that failed is dropped and repeated below, where its error
        // is reported.
        let early = session
            .take::<EarlyScanCarry>()
            .and_then(|carry| carry.0.state.lock().ok()?.job.take())
            .and_then(|mut job| {
                let prelude = job.worker.take()?.join().ok()?.ok()?;
                Some((Arc::clone(&job.owner), prelude))
            });
        let (early_owner, early): (Option<_>, Option<ScanPrelude<AkitaField>>) = early.unzip();
        let early_key = early
            .as_ref()
            .map(|prelude| (prelude.r_reduction.clone(), Arc::clone(&prelude.rows)));
        let cpu = OptimizedInstructionReadRafKernel::prepare_with_scanner(
            session,
            witness,
            inputs,
            early,
            |session, input| {
                let owner = ResidentInstructionRows::shared(session, &input.rows)?;
                let scan = prepare_address_scan(&self.0, &owner, input, MIN_GPU_PREFIX)?;
                // The address scan does not hold the projection (the device
                // scan reads its own keys), so carry it to the cycle consumer.
                // Dropping it here would make that consumer project every row again.
                owner.carry_to_next_stage(session);
                Ok(scan)
            },
        )?;
        // The scanner above did not run exactly when the kernel adopted the
        // early prelude; its projection then reaches the cycle consumer the same way.
        if let (Some(owner), Some((point, rows))) = (early_owner, early_key) {
            if point == cpu.r_reduction && Arc::ptr_eq(&rows, &cpu.rows) {
                owner.carry_to_next_stage(session);
            }
        }
        let resident = ResidentInstructionRows::shared(session, &cpu.rows)?;
        Ok(Box::new(MetalReadRafKernel {
            cpu,
            rows: Some(resident),
            device: None,
            gpu: Arc::clone(&self.0),
        }))
    }
}

/// Builds the address scanner and, for a device scan, fills `owner`'s
/// projection. Needs no session, so it can run on another thread.
fn prepare_address_scan(
    gpu: &Arc<ReadRafGpu>,
    owner: &ResidentInstructionRows,
    input: AddressScanInput<AkitaField>,
    minimum: usize,
) -> Result<Box<dyn AddressPhaseScanner<AkitaField>>, KernelError<AkitaField>> {
    if input.weights.len() < minimum {
        return Ok(Box::new(input.build()));
    }
    let host = build_projected_scan(gpu, owner, input)?;
    let device = address::DeviceAddressScan::try_new(Arc::clone(gpu), owner, &host, minimum)
        .map_err(compute_error)?;
    Ok(match device {
        Some(device) => Box::new(device),
        None => Box::new(host),
    })
}

fn build_projected_scan(
    gpu: &ReadRafGpu,
    owner: &ResidentInstructionRows,
    input: AddressScanInput<AkitaField>,
) -> Result<HostAddressScan<AkitaField>, KernelError<AkitaField>> {
    let _ = u32::try_from(input.weights.len())
        .map_err(|_| compute_error(invalid("address scan exceeds 32-bit indexing")))?;
    let allocation = tracing::info_span!("metal_ra_rows_allocate").entered();
    // Runtime admission checks the exact byte length and current device
    // working set. No staging Vec or zero fill precedes the complete writes.
    let mut projection =
        DeviceBuffer::<MaybeUninit<[u64; 4]>>::uninit(&gpu.device, input.rows.prefix_len())
            .map_err(compute_error)?;
    drop(allocation);
    let host = input.build_with_projection(
        projection.write_uninit().map_err(compute_error)?,
        InstructionCycleRow::compact_selectors,
    )?;
    let tail = host
        .rows
        .representatives()
        .last()
        .ok_or_else(|| compute_error(invalid("empty instruction domain")))?;
    // SAFETY: build_with_projection checked the exact prefix extent and
    // initialized every complete [u64;4] through disjoint host slices.
    // Arrays have no padding, and no GPU work has accessed the allocation.
    let prefix = unsafe { projection.assume_init().map_err(compute_error)? };
    owner
        .initialize(UploadedRows {
            prefix,
            tail: InstructionCycleRow::compact_selectors(tail),
        })
        .map_err(compute_error)?;
    Ok(host)
}

struct ReadRafGpu {
    device: Device,
    library: ShaderLibrary,
    histogram_mode: HistogramMode,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct DeviceCycle {
    gruen: GruenSplitEqPolynomial<AkitaField>,
    /// Combined-value and RA prefix lengths; the allocation uses their maximum.
    prefixes: [usize; 2],
    tails: Vec<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    values: DeviceBuffer<AkitaField>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct MetalReadRafKernel {
    cpu: OptimizedInstructionReadRafKernel<AkitaField>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    rows: Option<Arc<ResidentInstructionRows>>,
    /// While resident, the CPU cycle is absent. It is restored before CPU work
    /// or extraction; address state and final flag columns stay on the CPU.
    device: Option<DeviceCycle>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gpu: Arc<ReadRafGpu>,
}

enum RoundSource<'a> {
    Lazy {
        rows: &'a UploadedRows,
        ra: &'a [Vec<AkitaField>],
        claims: &'a [AkitaField],
        width: usize,
        bits: usize,
        // Base tables per virtual RA; only each lead table carries branches.
        factors: usize,
        bind: Option<AkitaField>,
    },
    Dense {
        values: &'a DeviceBuffer<AkitaField>,
        prefix: usize,
        bind: AkitaField,
    },
}

struct RoundOutput {
    polynomial: UnivariatePoly<AkitaField>,
    bound_prefix: Option<DeviceBuffer<AkitaField>>,
}

impl ReadRafGpu {
    fn round(
        &self,
        source: RoundSource<'_>,
        eq: &GruenSplitEqPolynomial<AkitaField>,
        prefixes: [usize; 2],
        tails: &[AkitaField],
        round: usize,
        claim: AkitaField,
    ) -> Result<RoundOutput, SumcheckError<AkitaField>> {
        let n = tails.len();
        let template = match n {
            5 => "read_raf_round5",
            9 => "read_raf_round9",
            17 => "read_raf_round17",
            _ => return Err(compute_error(invalid("unsupported product factor count"))),
        };
        let prefix = prefixes[0].max(prefixes[1]);
        let pairs = prefix.div_ceil(2);
        let in_len = eq.e_in_current_len();
        if in_len == 0 || pairs.div_ceil(in_len) > eq.e_out_current_len() {
            return Err(compute_error(invalid(
                "equality factors do not cover the prefix",
            )));
        }
        let need_zero = eq
            .round()
            .is_some_and(|round| round.linear_evals().0.is_zero())
            && !eq.current_scalar().is_zero();
        let (mode, input_prefix, width, bits, factors, bind) = match &source {
            RoundSource::Lazy {
                rows,
                width,
                bits,
                factors,
                bind,
                ..
            } => (
                usize::from(bind.is_some()),
                rows.prefix.len(),
                *width,
                *bits,
                *factors,
                bind.unwrap_or_else(AkitaField::zero),
            ),
            RoundSource::Dense { prefix, bind, .. } => (2, *prefix, 0, 0, 1, *bind),
        };
        let output_len = if mode == 0 {
            // Metal validates one pointee even when this mode never writes it.
            1
        } else {
            prefix
                .checked_mul(n)
                .ok_or_else(|| compute_error(invalid("device prefix size overflows")))?
        };
        let output = DeviceBuffer::<MaybeUninit<AkitaField>>::uninit(&self.device, output_len)
            .map_err(compute_error)?;
        let mut totals = vec![AkitaField::zero(); n + 1];
        if pairs != 0 {
            let span = tracing::info_span!(
                "metal_read_raf_dispatch",
                mode,
                width,
                product_factors = n,
                base_factors = factors,
                gpu_s = tracing::field::Empty
            );
            let _span = span.enter();
            let mut params = [0u32; 10];
            for (out, value) in params.iter_mut().zip([
                input_prefix,
                pairs,
                width,
                n - 1,
                bits,
                in_len,
                mode,
                prefix,
                usize::from(need_zero),
                factors,
            ]) {
                *out = u32::try_from(value)
                    .map_err(|_| compute_error(invalid("shape exceeds 32-bit indexing")))?;
            }
            // Placeholder bindings must contain a complete shader element;
            // the runtime's minimum allocation is smaller than a ulong4 row.
            let unused_fields =
                DeviceBuffer::<AkitaField>::zeroed(&self.device, 1).map_err(compute_error)?;
            let unused_rows =
                DeviceBuffer::<[u64; 4]>::zeroed(&self.device, 1).map_err(compute_error)?;
            let placeholder = [AkitaField::zero()];
            let (tables, claim_table): (&[Vec<AkitaField>], _) = match &source {
                RoundSource::Lazy { ra, claims, .. } => (ra, *claims),
                RoundSource::Dense { .. } => (&[], placeholder.as_slice()),
            };
            // The lazy tables double with every bound variable and reach
            // tens of megabytes: they go to the device end to end in one
            // copy, a table to a task.
            let ra_len: usize = tables.iter().map(Vec::len).sum();
            let ra = if ra_len == 0 {
                DeviceBuffer::from_slice(&self.device, &placeholder).map_err(compute_error)?
            } else {
                let mut ra = DeviceBuffer::<MaybeUninit<AkitaField>>::uninit(&self.device, ra_len)
                    .map_err(compute_error)?;
                let mut slots = ra.write_uninit().map_err(compute_error)?;
                let mut parts = Vec::with_capacity(tables.len());
                for table in tables {
                    let (part, rest) = slots.split_at_mut(table.len());
                    parts.push((part, table));
                    slots = rest;
                }
                let copy = |(part, table): (&mut [MaybeUninit<AkitaField>], &Vec<AkitaField>)| {
                    let _ = part.write_copy_of_slice(table);
                };
                #[cfg(feature = "parallel")]
                parts.into_par_iter().for_each(copy);
                #[cfg(not(feature = "parallel"))]
                parts.into_iter().for_each(copy);
                // SAFETY: the parts are the tables' lengths end to end, which
                // sum to the buffer's length, and each was copied whole.
                unsafe { ra.assume_init() }.map_err(compute_error)?
            };
            let claims =
                DeviceBuffer::from_slice(&self.device, claim_table).map_err(compute_error)?;
            let device_tails =
                DeviceBuffer::from_slice(&self.device, tails).map_err(compute_error)?;
            let tail_cache = TailFactorProducts::new(&tails[1..]);
            let cached = DeviceBuffer::from_slice(
                &self.device,
                tail_cache
                    .as_ref()
                    .map_or(placeholder.as_slice(), |cache| cache.products().as_slice()),
            )
            .map_err(compute_error)?;
            let e_in =
                DeviceBuffer::from_slice(&self.device, eq.e_in_current()).map_err(compute_error)?;
            let e_out = DeviceBuffer::from_slice(&self.device, eq.e_out_current())
                .map_err(compute_error)?;
            let groups = pairs.div_ceil(in_len);
            let partial_len = groups
                .checked_mul(n + 1)
                .ok_or_else(|| compute_error(invalid("partial size overflows")))?;
            let partials =
                DeviceBuffer::<MaybeUninit<AkitaField>>::uninit(&self.device, partial_len)
                    .map_err(compute_error)?;
            let pipeline = self
                .library
                .pipeline(&host_name::<AkitaField>(template))
                .map_err(compute_error)?;
            let simd = pipeline.thread_execution_width();
            if simd == 0 {
                return Err(compute_error(invalid("zero SIMD width")));
            }
            let simdgroups =
                (pipeline.max_total_threads_per_threadgroup().min(128) / simd).min(MAX_SIMDGROUPS);
            let threads = simdgroups * simd;
            if threads == 0 || simdgroups > simd {
                return Err(compute_error(invalid("unsupported SIMD geometry")));
            }
            let (rows, tail, previous) = match &source {
                RoundSource::Lazy { rows, .. } => (&rows.prefix, rows.tail, &unused_fields),
                RoundSource::Dense { values, .. } => (&unused_rows, [0; 4], *values),
            };
            let mut batch = Batch::new(&self.device).map_err(compute_error)?;
            // SAFETY: the selected mode accesses only its populated inputs.
            // Lazy loads substitute the representative suffix; dense loads use
            // factor tails. Groups own disjoint row/partial ranges, and all
            // dispatched lanes reach each reduction barrier.
            unsafe {
                batch
                    .dispatch_unchecked(
                        pipeline,
                        &[
                            Binding::buffer(rows),
                            Binding::buffer(&ra),
                            Binding::buffer(&claims),
                            Binding::buffer(previous),
                            Binding::buffer(&output),
                            Binding::buffer(&device_tails),
                            Binding::buffer(&cached),
                            Binding::buffer(&e_in),
                            Binding::buffer(&e_out),
                            Binding::buffer(&partials),
                            Binding::value(&params),
                            Binding::value(&tail),
                            Binding::value(&bind),
                        ],
                        Grid::linear(groups * threads, threads),
                    )
                    .map_err(compute_error)?;
            }
            let elapsed = batch.commit_and_wait().map_err(compute_error)?;
            let _ = span.record("gpu_s", elapsed.as_secs_f64());
            // SAFETY: every group writes all n+1 fields, including the unused
            // exceptional slot. The complete dispatch succeeded before readback.
            let mut partials = unsafe { partials.assume_init().map_err(compute_error)? };
            for values in partials.read().map_err(compute_error)?.chunks_exact(n + 1) {
                for (sum, value) in totals.iter_mut().zip(values) {
                    *sum += *value;
                }
            }
        }
        let suffix = eq.suffix_weight(pairs) * tails.iter().copied().product::<AkitaField>();
        for value in totals.iter_mut().take(n - 1) {
            *value += suffix;
        }
        totals[n] += suffix;
        let polynomial = eq
            .round()
            .ok_or(SumcheckError::InvalidEqRoundState { round })?
            .checked_toom(&totals[..n], claim, round, || totals[n])?;
        let bound_prefix = if mode == 0 {
            // This mode never writes its one-element binding placeholder.
            None
        } else {
            // SAFETY: the completed mode-1/2 dispatch visits every pair and both
            // sides, writing all n factors for each row < prefix exactly once.
            // An odd final row omits only the out-of-range sibling. With prefix
            // zero, no dispatch is needed because output has no logical elements.
            Some(unsafe { output.assume_init().map_err(compute_error)? })
        };
        Ok(RoundOutput {
            polynomial,
            bound_prefix,
        })
    }
}

impl MetalReadRafKernel {
    fn lazy_geometry(&self) -> Option<usize> {
        let cycle = self.cpu.cycle.as_ref()?;
        let (
            LazyFoldedRa::Lazy {
                tables: ra,
                width,
                factors,
                prefix_len,
                source,
                ..
            },
            LazyFoldedRa::Lazy {
                tables: claims,
                width: claim_width,
                factors: 1,
                ..
            },
        ) = (&cycle.ra, &cycle.combined_val)
        else {
            return None;
        };
        let columns = ra.len();
        if !matches!((columns, *factors), (8 | 16, 1) | (8, 2))
            || !matches!(*width, 1 | 2 | 4)
            || claim_width != width
            || claims.len() != 1
            || claims[0].len() != width * 256
            || !matches!(source.chunk_bits, 8 | 16)
            || source.chunks != columns
            || columns * source.chunk_bits != 128
            || ra.iter().enumerate().any(|(column, table)| {
                let branches = if column.is_multiple_of(*factors) {
                    *width
                } else {
                    1
                };
                table.len() != branches * (1 << source.chunk_bits)
            })
        {
            return None;
        }
        Some(*prefix_len)
    }

    fn lazy_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        claim: AkitaField,
    ) -> Result<Option<UnivariatePoly<AkitaField>>, SumcheckError<AkitaField>> {
        if self.lazy_geometry().is_none() {
            return Ok(None);
        }
        let cycle = self
            .cpu
            .cycle
            .as_ref()
            .ok_or_else(|| compute_error(invalid("missing CPU cycle")))?;
        let prefixes = if bind.is_some() {
            match (
                cycle.combined_val.next_materialized_len(),
                cycle.ra.next_materialized_len(),
            ) {
                (Some(c), Some(r)) => [c, r],
                _ => return Ok(None),
            }
        } else {
            [cycle.combined_val.prefix_len(), cycle.ra.prefix_len()]
        };
        let (
            LazyFoldedRa::Lazy {
                tables: ra,
                width,
                factors,
                source,
                ..
            },
            LazyFoldedRa::Lazy { tables: claims, .. },
        ) = (&cycle.ra, &cycle.combined_val)
        else {
            return Ok(None);
        };
        // A no-bind width-one message borrows the lazy owner and leaves its
        // equality state unchanged for the existing first-bind handoff.
        let resident = self
            .rows
            .as_ref()
            .ok_or_else(|| compute_error(invalid("missing shared rows")))?
            .resident(&self.gpu.device)
            .map_err(compute_error)?;
        let rows = resident
            .as_ref()
            .ok_or_else(|| compute_error(invalid("missing uploaded rows")))?;
        if rows.prefix.len() != source.rows.prefix_len() {
            return Err(compute_error(invalid("resident source prefix changed")));
        }
        let tails: Vec<_> = cycle
            .combined_val
            .tail_values()
            .iter()
            .chain(cycle.ra.tail_values())
            .copied()
            .collect();
        let mut gruen = cycle.gruen.clone();
        if let Some(challenge) = bind {
            gruen
                .round_mut()
                .ok_or(SumcheckError::InvalidEqRoundState { round })?
                .bind(challenge);
        }
        let RoundOutput {
            polynomial: message,
            bound_prefix: values,
        } = self.gpu.round(
            RoundSource::Lazy {
                rows,
                ra,
                claims: &claims[0],
                width: *width,
                bits: source.chunk_bits,
                factors: *factors,
                bind,
            },
            &gruen,
            prefixes,
            &tails,
            round,
            claim,
        )?;
        drop(resident);
        if let Some(challenge) = bind {
            let values =
                values.ok_or_else(|| compute_error(invalid("materialization omitted output")))?;
            let old = self.cpu.cycle.take();
            crate::mem::drop_in_background_thread(old);
            self.device = Some(DeviceCycle {
                gruen,
                prefixes,
                tails,
                values,
            });
            self.cpu.record_cycle_bind(challenge);
        }
        Ok(Some(message))
    }

    fn restore_cpu(&mut self) -> Result<(), SumcheckError<AkitaField>> {
        let Some(mut device) = self.device.take() else {
            return Ok(());
        };
        let n = device.tails.len();
        let rows = device.values.read().map_err(compute_error)?;
        let combined = map_indices(device.prefixes[0], |row| rows[row * n]);
        let ra = map_indices(device.prefixes[1] * (n - 1), |i| {
            rows[(i / (n - 1)) * n + 1 + i % (n - 1)]
        });
        let mut tails = device.tails;
        let combined_tail = tails.remove(0);
        self.cpu.cycle = Some(CycleState {
            gruen: device.gruen,
            combined_val: LazyFoldedRa::Prefix {
                values: vec![combined],
                tail: vec![combined_tail],
            },
            ra: LazyFoldedRa::Rows {
                values: ra,
                tail: tails,
            },
        });
        Ok(())
    }

    fn round_with_cutoff(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        claim: AkitaField,
        minimum: usize,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        if self
            .device
            .as_ref()
            .is_some_and(|state| state.prefixes[0].max(state.prefixes[1]) <= CPU_TAIL_ROWS)
        {
            self.restore_cpu()?;
        }
        if let Some(device) = &self.device {
            let challenge =
                bind.ok_or_else(|| compute_error(invalid("resident round has no bind")))?;
            let prefixes = device.prefixes.map(|length| length.div_ceil(2));
            let mut gruen = device.gruen.clone();
            gruen
                .round_mut()
                .ok_or(SumcheckError::InvalidEqRoundState { round })?
                .bind(challenge);
            let RoundOutput {
                polynomial: message,
                bound_prefix: values,
            } = self.gpu.round(
                RoundSource::Dense {
                    values: &device.values,
                    prefix: device.prefixes[0].max(device.prefixes[1]),
                    bind: challenge,
                },
                &gruen,
                prefixes,
                &device.tails,
                round,
                claim,
            )?;
            let values =
                values.ok_or_else(|| compute_error(invalid("dense bind omitted output")))?;
            let tails = device.tails.clone();
            self.device = Some(DeviceCycle {
                gruen,
                prefixes,
                tails,
                values,
            });
            self.cpu.record_cycle_bind(challenge);
            return Ok(message);
        }
        if let Some(challenge) = bind {
            if self.lazy_geometry().is_some_and(|prefix| prefix >= minimum) {
                if let Some(message) = self.lazy_round(Some(challenge), round, claim)? {
                    return Ok(message);
                }
            }
            self.cpu.bind(challenge)?;
        }
        if self.cpu.progress.bound() < self.cpu.address_bits() {
            return Ok(self.cpu.address_message(claim));
        }
        if self.lazy_geometry().is_some_and(|prefix| prefix >= minimum) {
            if let Some(message) = self.lazy_round(None, round, claim)? {
                return Ok(message);
            }
        }
        self.cpu.cycle_message(round, claim)
    }
}

impl ProveRounds<AkitaField> for MetalReadRafKernel {
    fn concurrent(&mut self) -> Option<&mut (dyn ProveRounds<AkitaField> + Send)> {
        Some(self)
    }

    fn num_rounds(&self) -> usize {
        self.cpu.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
        self.round_with_cutoff(bind, round, previous_claim, MIN_GPU_PREFIX)
    }
    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
        self.restore_cpu()?;
        self.cpu.finish_rounds(bind)
    }
}

impl SumcheckKernel<AkitaField> for MetalReadRafKernel {
    type Relation = InstructionReadRaf<AkitaField>;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, Self::Relation>,
    ) -> Result<InstructionReadRafOutputClaims<AkitaField>, SumcheckKernelError<AkitaField>> {
        self.cpu.output_claims(inputs)
    }
    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        if let Some(rows) = self.rows.take() {
            rows.carry_to_next_stage(session);
        }
        crate::mem::drop_in_background_thread(self);
    }
}

fn invalid(reason: &str) -> MetalError {
    MetalError::InvalidDispatch {
        pipeline: "instruction read RAF".into(),
        reason: reason.into(),
    }
}
fn compute_error(error: MetalError) -> SumcheckError<AkitaField> {
    SumcheckError::Compute {
        backend: "Metal instruction read RAF",
        reason: error.to_string(),
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests;
