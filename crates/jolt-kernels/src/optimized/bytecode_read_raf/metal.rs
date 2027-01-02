use std::thread::Builder;

use jolt_akita::AkitaField;

use super::*;
use crate::metal::solinas::bytecode_read_raf_address::multi_point::{
    BytecodeMultiPointFinish, BytecodeMultiPointInFlight, MultiPointRequest, PointTables,
    PushforwardQueue, MULTI_POINT_MAX_POINTS, MULTI_POINT_MAX_TABLES,
};
use crate::metal::solinas::{FusedColumns, MetalError, SolinasMetal};

/// An 8,192-address probe caps shard counters at 12 MiB; larger supported domains get one retry.
const INITIAL_PROBE_CAPACITY: usize = 8192;

fn metal_pushforward_error(error: MetalError) -> KernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: error.to_string(),
    }
    .into()
}

pub(crate) enum ColumnsPoll {
    Pending,
    Ready(FusedColumns),
    Unavailable,
    Failed(String),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct BytecodeCycleHost<F: JoltField>(CycleKernel<F>);

pub(crate) type CombinedSplitTerms<F> = Vec<(Vec<F>, Vec<F>)>;

pub(crate) struct BytecodeCycleGather<F> {
    pub(crate) chunk_bits: usize,
    pub(crate) tables: Vec<F>,
    pub(crate) low_bits: usize,
    pub(crate) combined: (CombinedSplitTerms<F>, F),
    pub(crate) fused_combined: CombinedSplitTerms<F>,
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
}

impl<F> BytecodeCycleGather<F> {
    pub(crate) fn prefix_len(&self) -> usize {
        self.rows.prefix_len()
    }

    #[inline]
    pub(crate) fn column(&self, cycle: usize) -> (u32, u64) {
        bytecode_cycle_column(&self.rows[cycle])
    }
}

/// Packs `(pc | (neg << 31), magnitude)`, saturating `pc` at `COLUMN_SIGN - 1`
/// so that no PC sets the sign bit. The cycle-phase gather keeps only the low
/// address bits, so a PC outside the bytecode domain aliases a valid address:
/// `OptimizedBytecodeReadRafAddress::prepare` rejects such PCs before the cycle
/// phase, and the device pushforwards size their domain from the largest PC and
/// decline above `DIRECT_PUSHFORWARD_ADDRESSES`.
#[inline]
pub(crate) fn bytecode_cycle_column(row: &InstructionCycleRow) -> (u32, u64) {
    let (magnitude, negative) = row.fused_inc_parts();
    let pc = row.bytecode_pc().min((COLUMN_SIGN - 1) as usize) as u32;
    (pc | (u32::from(negative) << 31), magnitude)
}

const COLUMN_SIGN: u32 = 1 << 31;

impl EarlyPushforwards<AkitaField> {
    /// Launches the pending seed on the beside queue once resident [`FusedColumns`]
    /// are ready, or over rows if unavailable or urgent; exits without launching if dropped.
    pub(crate) fn metal_start_when_ready(
        &self,
        context: &Arc<SolinasMetal>,
        poll_columns: impl Fn() -> ColumnsPoll + Send + 'static,
    ) {
        let Some(seed) = self.take_pending() else {
            return;
        };
        let (context, rows, addresses, wait_signal) = (
            Arc::clone(context),
            Arc::clone(&self.rows),
            Arc::clone(&self.addresses),
            Arc::clone(&self.wait_signal),
        );
        self.track(
            Builder::new()
                .name("bytecode-pushforwards".to_owned())
                .spawn(move || {
                    let (lock, condvar) = &*wait_signal;
                    let read_signal = || {
                        let signal = lock.lock().unwrap_or_else(PoisonError::into_inner);
                        (signal.state, signal.columns_generation)
                    };
                    if read_signal().0 == WaitState::Cancelled {
                        return Ok(None);
                    }
                    let prebuilt_points = DevicePushforwards::prepare_points(&rows, &seed);
                    let source = loop {
                        let (state, generation) = read_signal();
                        if state == WaitState::Cancelled {
                            return Ok(None);
                        }
                        match poll_columns() {
                            ColumnsPoll::Ready(columns) => break DeviceInput::Columns(columns),
                            ColumnsPoll::Unavailable => break DeviceInput::Rows,
                            ColumnsPoll::Failed(message) => {
                                return Err(SumcheckKernelError::ComputeBackend {
                                    backend: "metal",
                                    message,
                                }
                                .into());
                            }
                            ColumnsPoll::Pending if state == WaitState::Urgent => {
                                break DeviceInput::Rows;
                            }
                            ColumnsPoll::Pending => {
                                let mut guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                                while guard.state == WaitState::Waiting
                                    && guard.columns_generation == generation
                                {
                                    guard =
                                        condvar.wait(guard).unwrap_or_else(PoisonError::into_inner);
                                }
                            }
                        }
                    };
                    let _span = tracing::info_span!(
                        "BytecodeReadRaf::early_pushforwards",
                        beside = true,
                        device = true,
                        columns = matches!(source, DeviceInput::Columns(_)),
                    )
                    .entered();
                    let dispatch = DeviceDispatch::new(
                        &context,
                        PushforwardQueue::Beside,
                        &source,
                        &rows,
                        &addresses,
                    );
                    let device_values = match prebuilt_points {
                        Some(pts) => {
                            match DevicePushforwards::launch_prepared(&dispatch, pts, None)
                                .map_err(metal_pushforward_error)?
                            {
                                Some(device) => device
                                    .finish_with_retry(&dispatch, &seed)
                                    .map_err(metal_pushforward_error)?,
                                None => None,
                            }
                        }
                        None => None,
                    };
                    match device_values {
                        Some(values) => Ok(Some(values)),
                        None => host_pushforwards(&rows, &addresses, seed, true),
                    }
                }),
        );
    }

    pub(crate) fn metal_start_more(
        &self,
        seed: BytecodePushforwardSeed<AkitaField>,
        context: &Arc<SolinasMetal>,
    ) {
        let (context, rows, addresses) = (
            Arc::clone(context),
            Arc::clone(&self.rows),
            Arc::clone(&self.addresses),
        );
        self.track(
            Builder::new()
                .name("bytecode-pushforwards".to_owned())
                .spawn(move || {
                    let _span = tracing::info_span!(
                        "BytecodeReadRaf::early_pushforwards",
                        beside = true,
                        device = true
                    )
                    .entered();
                    let dispatch = DeviceDispatch::new(
                        &context,
                        PushforwardQueue::Beside,
                        &DeviceInput::Rows,
                        &rows,
                        &addresses,
                    );
                    if let Some(values) = DevicePushforwards::run(&dispatch, &seed, None)
                        .map_err(metal_pushforward_error)?
                    {
                        return Ok(Some(values));
                    }
                    host_pushforwards(&rows, &addresses, seed, true)
                }),
        );
    }

    /// Commits the main-queue command synchronously so it orders ahead of
    /// `EarlyMasses::start`; the worker waits, retries on overflow, or falls back to host.
    pub(crate) fn metal_start_late_gpu(
        &self,
        seed: BytecodePushforwardSeed<AkitaField>,
        context: Arc<SolinasMetal>,
        columns: Option<FusedColumns>,
    ) {
        let (rows, addresses) = (Arc::clone(&self.rows), Arc::clone(&self.addresses));
        let input = columns.map_or(DeviceInput::Rows, DeviceInput::Columns);
        let launched = match DevicePushforwards::launch(
            &DeviceDispatch::new(&context, PushforwardQueue::Main, &input, &rows, &addresses),
            &seed,
            None,
        ) {
            Ok(launched) => launched,
            Err(error) => {
                self.push_job(EarlyJob::Failed(metal_pushforward_error(error)));
                return;
            }
        };
        self.track(
            Builder::new()
                .name("bytecode-pushforwards".to_owned())
                .spawn(move || {
                    let _span = tracing::info_span!(
                        "BytecodeReadRaf::early_pushforwards",
                        beside = false,
                        device = true,
                        columns = matches!(input, DeviceInput::Columns(_)),
                    )
                    .entered();
                    let dispatch = DeviceDispatch::new(
                        &context,
                        PushforwardQueue::Main,
                        &input,
                        &rows,
                        &addresses,
                    );
                    let device_values = match launched {
                        Some(device) => device
                            .finish_with_retry(&dispatch, &seed)
                            .map_err(metal_pushforward_error)?,
                        None => None,
                    };
                    match device_values {
                        Some(values) => Ok(Some(values)),
                        None => host_pushforwards(&rows, &addresses, seed, false),
                    }
                }),
        );
    }
}

enum DeviceInput {
    Rows,
    Columns(FusedColumns),
}

struct DeviceDispatch<'a> {
    context: &'a SolinasMetal,
    queue: PushforwardQueue,
    input: &'a DeviceInput,
    rows: &'a Arc<ConstantSuffix<InstructionCycleRow>>,
    addresses: &'a OnceLock<Option<usize>>,
}

impl<'a> DeviceDispatch<'a> {
    fn new(
        context: &'a SolinasMetal,
        queue: PushforwardQueue,
        input: &'a DeviceInput,
        rows: &'a Arc<ConstantSuffix<InstructionCycleRow>>,
        addresses: &'a OnceLock<Option<usize>>,
    ) -> Self {
        Self {
            context,
            queue,
            input,
            rows,
            addresses,
        }
    }
}

/// A seed's pushforwards on the device: its distinct points in passes of at
/// most [`MULTI_POINT_MAX_POINTS`] points and [`MULTI_POINT_MAX_TABLES`] tables
/// over resident [`FusedColumns`] or the rows' page-aligned interior.
struct DevicePushforwards {
    points: Vec<DevicePoint>,
    passes: Vec<BytecodeMultiPointInFlight>,
    covered: Range<usize>,
    capacity: usize,
}

struct DevicePoint {
    point: Vec<AkitaField>,
    tables: PointTables,
    /// `eq(point, cycle) = e_out[cycle >> lo_bits] · e_in[cycle & (e_in.len() - 1)]`.
    e_in: Vec<AkitaField>,
    e_out: Vec<AkitaField>,
}

enum FinishOutcome {
    Values(EarlyPushforwardValues<AkitaField>),
    RetryCapacity(usize),
}

type LaunchedPasses = (Vec<BytecodeMultiPointInFlight>, Range<usize>);

impl DevicePushforwards {
    fn prepare_points(
        rows: &ConstantSuffix<InstructionCycleRow>,
        seed: &BytecodePushforwardSeed<AkitaField>,
    ) -> Option<Vec<DevicePoint>> {
        let log_t = seed.base.first().or_else(|| seed.weighted.first())?.len();
        let mut points: Vec<DevicePoint> = Vec::new();
        for (point, weighted) in seed
            .base
            .iter()
            .map(|point| (point, false))
            .chain(seed.weighted.iter().map(|point| (point, true)))
        {
            if point.len() != log_t || log_t >= usize::BITS as usize {
                return None;
            }
            let tables = |existing: Option<PointTables>| match (existing, weighted) {
                (None, false) => PointTables::Base,
                (None, true) => PointTables::Weighted,
                (Some(PointTables::Base), true) | (Some(PointTables::Weighted), false) => {
                    PointTables::Both
                }
                (Some(existing), _) => existing,
            };
            if let Some(known) = points.iter_mut().find(|known| known.point == *point) {
                known.tables = tables(Some(known.tables));
            } else {
                let (high, low) = point.split_at(log_t - log_t / 2);
                points.push(DevicePoint {
                    point: point.clone(),
                    tables: tables(None),
                    e_in: eq_table(low),
                    e_out: eq_table(high),
                });
            }
        }
        if rows.prefix_len() > 1usize << log_t {
            return None;
        }
        Some(points)
    }

    fn run(
        dispatch: &DeviceDispatch<'_>,
        seed: &BytecodePushforwardSeed<AkitaField>,
        capacity_override: Option<usize>,
    ) -> Result<Option<EarlyPushforwardValues<AkitaField>>, MetalError> {
        let Some(device) = Self::launch(dispatch, seed, capacity_override)? else {
            return Ok(None);
        };
        device.finish_with_retry(dispatch, seed)
    }

    fn launch_passes(
        dispatch: &DeviceDispatch<'_>,
        points: &[DevicePoint],
        capacity: usize,
    ) -> Result<Option<LaunchedPasses>, MetalError> {
        if points.is_empty() || dispatch.rows.prefix_len() == 0 {
            return Ok(None);
        }
        let mut passes = Vec::new();
        let mut start = 0;
        while start < points.len() {
            let mut end = start;
            let mut tables = 0;
            while end < points.len()
                && end - start < MULTI_POINT_MAX_POINTS
                && tables + points[end].tables.count() <= MULTI_POINT_MAX_TABLES
            {
                tables += points[end].tables.count();
                end += 1;
            }
            let requests = points[start..end]
                .iter()
                .map(|point| MultiPointRequest {
                    e_in: &point.e_in,
                    e_out: &point.e_out,
                    tables: point.tables,
                })
                .collect::<Vec<_>>();
            let launched = match dispatch.input {
                DeviceInput::Rows => dispatch.context.launch_bytecode_multi_point_rows(
                    dispatch.queue,
                    Arc::clone(dispatch.rows),
                    &requests,
                    capacity,
                ),
                DeviceInput::Columns(columns) => {
                    dispatch.context.launch_bytecode_multi_point_columns(
                        dispatch.queue,
                        columns.clone(),
                        dispatch.rows.prefix_len(),
                        &requests,
                        capacity,
                    )
                }
            };
            let pass = match launched {
                Ok(pass) => pass,
                Err(error)
                    if error.is_capacity_error() || matches!(error, MetalError::EmptyInput) =>
                {
                    return Ok(None);
                }
                Err(error) => return Err(error),
            };
            passes.push(pass);
            start = end;
        }
        let Some(first) = passes.first() else {
            return Ok(None);
        };
        let covered = first.covered();
        Ok(Some((passes, covered)))
    }

    fn launch_prepared(
        dispatch: &DeviceDispatch<'_>,
        points: Vec<DevicePoint>,
        capacity_override: Option<usize>,
    ) -> Result<Option<Self>, MetalError> {
        let capacity = match capacity_override {
            Some(cap) if cap > 0 && cap <= DIRECT_PUSHFORWARD_ADDRESSES => cap,
            Some(_) => return Ok(None),
            None => match dispatch.addresses.get() {
                None => INITIAL_PROBE_CAPACITY.min(DIRECT_PUSHFORWARD_ADDRESSES),
                Some(Some(addresses)) if *addresses <= DIRECT_PUSHFORWARD_ADDRESSES => *addresses,
                Some(_) => return Ok(None),
            },
        };
        let Some((passes, covered)) = Self::launch_passes(dispatch, &points, capacity)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            points,
            passes,
            covered,
            capacity,
        }))
    }

    fn launch(
        dispatch: &DeviceDispatch<'_>,
        seed: &BytecodePushforwardSeed<AkitaField>,
        capacity_override: Option<usize>,
    ) -> Result<Option<Self>, MetalError> {
        let Some(points) = Self::prepare_points(dispatch.rows, seed) else {
            return Ok(None);
        };
        Self::launch_prepared(dispatch, points, capacity_override)
    }

    fn finish_once(
        self,
        rows: &ConstantSuffix<InstructionCycleRow>,
        addresses: &OnceLock<Option<usize>>,
        seed: &BytecodePushforwardSeed<AkitaField>,
    ) -> Result<Option<(FinishOutcome, Vec<DevicePoint>)>, MetalError> {
        let mut outputs = Vec::with_capacity(self.passes.len());
        let mut gpu_max = 0usize;
        let mut exceeded = false;
        for pass in self.passes {
            match pass.finish()? {
                BytecodeMultiPointFinish::Ready(output) => {
                    gpu_max = gpu_max.max(output.largest_pc());
                    if !exceeded {
                        outputs.push(output);
                    }
                }
                BytecodeMultiPointFinish::ExceededCapacity { largest_pc } => {
                    gpu_max = gpu_max.max(largest_pc);
                    exceeded = true;
                }
            }
        }
        let representatives = rows.representatives();
        let prefix_len = rows.prefix_len();
        let edges = (0..self.covered.start).chain(self.covered.end..prefix_len);
        let Some(edge_and_tail_max) = edges
            .clone()
            .chain([prefix_len])
            .map(|cycle| representatives[cycle].bytecode_pc())
            .max()
        else {
            return Ok(None);
        };
        let Some(domain) = gpu_max
            .max(edge_and_tail_max)
            .checked_add(1)
            .map(usize::next_power_of_two)
        else {
            return Ok(None);
        };
        if exceeded || domain > self.capacity {
            return Ok(Some((FinishOutcome::RetryCapacity(domain), self.points)));
        }
        if *addresses.get_or_init(|| Some(domain)) != Some(domain) {
            return Ok(None);
        }
        let mut tables = Vec::new();
        for output in &outputs {
            tables.extend(output.tables(domain)?);
        }

        let tail = &representatives[prefix_len];
        let mut table = 0;
        let mut point_tables = Vec::with_capacity(self.points.len());
        for point in &self.points {
            let lo_bits = point.e_in.len().trailing_zeros();
            let (base, weighted) = match point.tables {
                PointTables::Base => (Some(table), None),
                PointTables::Weighted => (None, Some(table)),
                PointTables::Both => (Some(table), Some(table + 1)),
            };
            table += point.tables.count();
            let mass = EqPolynomial::suffix_sum(&point.point, prefix_len);
            for (row, eq) in edges
                .clone()
                .map(|cycle| {
                    let eq =
                        point.e_out[cycle >> lo_bits] * point.e_in[cycle & ((1 << lo_bits) - 1)];
                    (&representatives[cycle], eq)
                })
                .chain([(tail, mass)])
            {
                if let Some(base) = base {
                    tables[base][row.bytecode_pc()] += eq;
                }
                if let Some(weighted) = weighted {
                    tables[weighted][row.bytecode_pc()] += eq * row.fused_inc::<AkitaField>();
                }
            }
            point_tables.push((base, weighted));
        }

        let values = |points: &[Vec<AkitaField>], weighted: bool| {
            points
                .iter()
                .map(|wanted| {
                    let &(base, weighted_table) = self
                        .points
                        .iter()
                        .zip(&point_tables)
                        .find(|(point, _)| point.point == *wanted)?
                        .1;
                    let table = if weighted { weighted_table } else { base }?;
                    Some((wanted.clone(), tables[table].clone()))
                })
                .collect::<Option<Vec<_>>>()
        };
        let (Some(base), Some(weighted)) =
            (values(&seed.base, false), values(&seed.weighted, true))
        else {
            return Ok(None);
        };
        let result = EarlyPushforwardValues { base, weighted };
        Ok(Some((FinishOutcome::Values(result), self.points)))
    }

    fn finish_with_retry(
        self,
        dispatch: &DeviceDispatch<'_>,
        seed: &BytecodePushforwardSeed<AkitaField>,
    ) -> Result<Option<EarlyPushforwardValues<AkitaField>>, MetalError> {
        let prev_capacity = self.capacity;
        match self.finish_once(dispatch.rows, dispatch.addresses, seed)? {
            Some((FinishOutcome::Values(values), _)) => Ok(Some(values)),
            Some((FinishOutcome::RetryCapacity(needed), points))
                if needed > prev_capacity && needed <= DIRECT_PUSHFORWARD_ADDRESSES =>
            {
                let Some((passes, covered)) = Self::launch_passes(dispatch, &points, needed)?
                else {
                    return Ok(None);
                };
                let retried = Self {
                    points,
                    passes,
                    covered,
                    capacity: needed,
                };
                match retried.finish_once(dispatch.rows, dispatch.addresses, seed)? {
                    Some((FinishOutcome::Values(values), _)) => Ok(Some(values)),
                    Some((FinishOutcome::RetryCapacity(_), _)) | None => Ok(None),
                }
            }
            Some((FinishOutcome::RetryCapacity(_), _)) | None => Ok(None),
        }
    }
}

impl OptimizedBytecodeReadRafCycle {
    pub(crate) fn metal_prepare<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafCycle<F>>,
    ) -> Result<BytecodeCycleHost<F>, KernelError<F>> {
        Self::cycle_kernel(session, witness, inputs, Some(1)).map(BytecodeCycleHost)
    }
}

impl<F: JoltField> BytecodeCycleHost<F> {
    /// Materializes both coefficient prefixes before the host starts proving rounds.
    pub(crate) fn into_kernel(
        mut self,
    ) -> Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafCycle<F>>> {
        let explicit = self.0.rows.explicit_cycles();
        self.0.combined.extend(explicit);
        self.0.fused_combined.extend(explicit);
        Box::new(self.0)
    }

    pub(crate) fn kernel(
        &mut self,
    ) -> &mut (impl SumcheckKernel<F, Relation = BytecodeReadRafCycle<F>> + use<F>) {
        &mut self.0
    }

    pub(crate) fn kernel_ref(
        &self,
    ) -> &(impl SumcheckKernel<F, Relation = BytecodeReadRafCycle<F>> + use<F>) {
        &self.0
    }

    /// Tables the device binds: `c`, `inc`, `fused_c`, then each RA factor.
    pub(crate) fn metal_factor_count(&self) -> Option<usize> {
        let CycleRows::Lazy(rows) = &self.0.rows else {
            return None;
        };
        let factors = 3 + rows.ra.num_polys();
        (self.0.progress.bound() == 0 && self.0.degree + 1 == factors).then_some(factors)
    }

    /// The compact columns a device can gather the increment and the RA
    /// factors from: `Some` while nothing is bound and every RA factor is one
    /// table indexed by a fixed-width chunk of the PC, most-significant first.
    pub(crate) fn metal_gather(&self) -> Option<BytecodeCycleGather<F>> {
        let CycleRows::Lazy(LazyRows {
            ra:
                LazyFoldedRa::Lazy {
                    tables,
                    width: 1,
                    factors: 1,
                    source,
                    ..
                },
            ..
        }) = &self.0.rows
        else {
            return None;
        };
        let columns = tables.len();
        let chunk_bits = tables.first()?.len().checked_ilog2()? as usize;
        let pc_bits = columns * chunk_bits;
        let chunk = |pc: usize, column: usize| {
            (pc >> ((columns - 1 - column) * chunk_bits)) & ((1 << chunk_bits) - 1)
        };
        let probes =
            [0x5555_5555usize, 0x1234_5678, usize::MAX].map(|pc| pc & ((1 << pc_bits) - 1));
        let regular = pc_bits <= 31
            && source.selectors.len() == columns
            && tables.iter().all(|table| table.len() == 1 << chunk_bits)
            && source
                .selectors
                .iter()
                .enumerate()
                .all(|(column, selector)| {
                    probes
                        .iter()
                        .all(|&pc| selector.chunk_usize(pc) == chunk(pc, column))
                });
        if !regular {
            return None;
        }
        let low_bits = self.0.progress.total().div_ceil(2);
        let (fused_combined, fused_excess) = self.0.fused_combined.split_terms(low_bits);
        fused_excess.is_zero().then(|| BytecodeCycleGather {
            chunk_bits,
            tables: tables.concat(),
            low_bits,
            combined: self.0.combined.split_terms(low_bits),
            fused_combined,
            rows: Arc::clone(&source.rows),
        })
    }

    /// The round polynomial from the device's summand sums at `t = 1, …, degree`,
    /// or `t = 1, …, degree - 1` followed by the leading `t^degree` coefficient
    /// when `leading_coeff` is set.
    pub(crate) fn metal_message(
        &self,
        sums: &[F],
        previous_claim: F,
        leading_coeff: bool,
    ) -> Option<UnivariatePoly<F>> {
        let (at_one, rest) = sums.get(..self.0.degree)?.split_first()?;
        let p0 = previous_claim - *at_one;
        let mut evals = Vec::with_capacity(self.0.degree);
        evals.push(p0);
        evals.extend_from_slice(rest);
        if leading_coeff {
            let last = evals.len() - 1;
            let c_top = evals[last];
            evals[last] = match self.0.degree {
                6 => {
                    F::from_u64(720) * c_top + F::from_u64(6) * sums[4] - F::from_u64(15) * sums[3]
                        + F::from_u64(20) * sums[2]
                        - F::from_u64(15) * sums[1]
                        + F::from_u64(6) * *at_one
                        - p0
                }
                5 => {
                    F::from_u64(120) * c_top + F::from_u64(5) * sums[3] - F::from_u64(10) * sums[2]
                        + F::from_u64(10) * sums[1]
                        - F::from_u64(5) * *at_one
                        + p0
                }
                _ => return None,
            };
        }
        Some(round_poly_from_skipped_evals(&evals, previous_claim))
    }

    pub(crate) fn metal_bind_coefficients(&mut self, challenge: F) {
        self.0.combined.bind(challenge);
        self.0.fused_combined.bind(challenge);
        self.0.progress.advance();
    }

    pub(crate) fn metal_add_suffix(
        &self,
        first_pair: usize,
        sums: &mut [F],
        leading_coeff: bool,
    ) -> Option<()> {
        let CycleRows::Lazy(rows) = &self.0.rows else {
            return None;
        };
        let (lo, hi) = self.0.suffix_endpoints(first_pair, rows.ra.tail_values());
        let step = hi - lo;
        let mut value = hi;
        let eval_count = if leading_coeff {
            self.0.degree.checked_sub(1)?
        } else {
            self.0.degree
        };
        for sum in sums.get_mut(..eval_count)? {
            *sum += value;
            value += step;
        }
        Some(())
    }

    /// Takes back the materialized prefix, in [`Self::metal_factor_count`] order.
    pub(crate) fn metal_restore(&mut self, tables: Vec<Vec<F>>, elements: usize) -> Option<()> {
        let CycleRows::Lazy(rows) = &self.0.rows else {
            return None;
        };
        let mut tables = tables.into_iter();
        let combined = tables.next()?;
        let inc = tables.next()?;
        let fused_combined = tables.next()?;
        let tail = rows.fused_inc.tail_value();
        let ra = if combined.len() == elements {
            self.0.combined = EqPrefix::from_evals(combined);
            self.0.fused_combined = EqPrefix::from_evals(fused_combined);
            LazyFoldedRa::Dense(tables.map(Polynomial::new).collect())
        } else {
            self.0.combined.restore_explicit_prefix(combined);
            self.0
                .fused_combined
                .restore_explicit_prefix(fused_combined);
            LazyFoldedRa::Prefix {
                values: tables.collect(),
                tail: rows.ra.tail_values().to_vec(),
            }
        };
        self.0.rows = CycleRows::Lazy(LazyRows {
            ra,
            fused_inc: LazyFusedInc::Prefix { values: inc, tail },
        });
        Some(())
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use std::panic::AssertUnwindSafe;
    use std::sync::mpsc;

    use jolt_field::Ring as _;
    use jolt_witness::witnesses::FusedInc;

    use super::*;

    fn drop_rows(_: Vec<InstructionCycleRow>) {}

    fn trace_rows(
        prefix_len: usize,
        len: usize,
        pcs: usize,
    ) -> Arc<ConstantSuffix<InstructionCycleRow>> {
        let mut reps: Vec<_> = (0..prefix_len)
            .map(|c| {
                let h = (c as u64)
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(7);
                let mag = if c.is_multiple_of(3) {
                    0
                } else {
                    (h & 0xffff_ffff) | 1
                };
                let inc = i128::from(mag);
                InstructionCycleRow::new(
                    u128::from(h),
                    Some(c % 16),
                    c.is_multiple_of(2),
                    (h as usize >> 7) % (pcs - 1),
                    None,
                    FusedInc(if h >> 63 == 0 { inc } else { -inc }),
                )
            })
            .collect();
        reps.push(InstructionCycleRow::new(
            0,
            None,
            false,
            pcs - 1,
            None,
            FusedInc(-5),
        ));
        Arc::new(ConstantSuffix::new_pooled(reps, len, drop_rows))
    }

    fn point(log_t: usize, seed: u64) -> Vec<AkitaField> {
        (0..log_t as u64)
            .map(|i| {
                AkitaField::from_u64(
                    seed.wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(i * 2 + 5),
                )
            })
            .collect()
    }

    #[test]
    fn device_pushforwards_match_host_across_rows_columns_overflow_and_lifecycle() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let log_t = 13;
        let rows = trace_rows(3000, 1 << log_t, 700);
        let seed_multi = || BytecodePushforwardSeed {
            base: [1, 2, 3, 5, 6, 7].map(|s| point(log_t, s)).to_vec(),
            weighted: vec![point(log_t, 3), point(log_t, 4)],
        };
        let (addrs, host_addrs) = (OnceLock::new(), OnceLock::new());
        let dispatch = DeviceDispatch::new(
            &context,
            PushforwardQueue::Beside,
            &DeviceInput::Rows,
            &rows,
            &addrs,
        );
        let device = DevicePushforwards::launch(&dispatch, &seed_multi(), None)
            .unwrap()
            .unwrap();
        assert_eq!(device.passes.len(), 2);
        assert!(device.covered.end < rows.prefix_len());
        let got = device
            .finish_with_retry(&dispatch, &seed_multi())
            .unwrap()
            .unwrap();
        let expected = host_pushforwards(&rows, &host_addrs, seed_multi(), true)
            .unwrap()
            .unwrap();
        assert_eq!(
            (addrs.get(), got.base, got.weighted),
            (host_addrs.get(), expected.base, expected.weighted)
        );

        let columns = context
            .fill_fused_columns(rows.len(), |c| bytecode_cycle_column(&rows[c]))
            .unwrap();
        let seed = || BytecodePushforwardSeed {
            base: vec![point(log_t, 1), point(log_t, 2)],
            weighted: vec![point(log_t, 2)],
        };
        let exp_s = host_pushforwards(&rows, &OnceLock::new(), seed(), true)
            .unwrap()
            .unwrap();
        let (col_addrs, col_in) = (OnceLock::new(), DeviceInput::Columns(columns.clone()));
        let col_d = DeviceDispatch::new(
            &context,
            PushforwardQueue::Beside,
            &col_in,
            &rows,
            &col_addrs,
        );
        let resized = DevicePushforwards::run(&col_d, &seed(), Some(64))
            .unwrap()
            .unwrap();
        assert_eq!(col_addrs.get(), Some(&Some(1024)));
        assert_eq!(
            (&resized.base, &resized.weighted),
            (&exp_s.base, &exp_s.weighted)
        );

        let urgent = EarlyPushforwards::new(seed(), Arc::clone(&rows));
        urgent.metal_start_when_ready(&context, || ColumnsPoll::Pending);
        urgent.signal_urgent();
        let u = urgent.finish().unwrap().unwrap();
        assert_eq!((&u.base, &u.weighted), (&exp_s.base, &exp_s.weighted));

        let discarded = EarlyPushforwards::new(seed(), Arc::clone(&rows));
        discarded.metal_start_when_ready(&context, || ColumnsPoll::Pending);
        drop(discarded);

        let late = EarlyPushforwards::new(
            BytecodePushforwardSeed {
                base: vec![],
                weighted: vec![],
            },
            Arc::clone(&rows),
        );
        late.metal_start_late_gpu(seed(), Arc::clone(&context), None);
        let l = late.finish().unwrap().unwrap();
        assert_eq!((l.base, l.weighted), (exp_s.base, exp_s.weighted));
    }

    #[test]
    fn columns_saturates_high_pc_and_rejects_domain_coverage() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let (log_t, prefix_len, declared) = (13, 2500, 2048);
        for high_pc in [1usize << 31, 1usize << 32] {
            let mut reps: Vec<_> = (0..=prefix_len)
                .map(|c| {
                    InstructionCycleRow::new(
                        c as u128,
                        None,
                        false,
                        c % declared,
                        None,
                        FusedInc(7),
                    )
                })
                .collect();
            reps[100] = InstructionCycleRow::new(100, None, false, high_pc, None, FusedInc(7));
            let rows = Arc::new(ConstantSuffix::new_pooled(reps, 1 << log_t, drop_rows));
            let (packed, mag) = bytecode_cycle_column(&rows[100]);
            assert_eq!(
                (packed & !COLUMN_SIGN, packed & COLUMN_SIGN, mag),
                (COLUMN_SIGN - 1, 0, 7)
            );
            let columns = context
                .fill_fused_columns(rows.len(), |c| bytecode_cycle_column(&rows[c]))
                .unwrap();
            let seed = || BytecodePushforwardSeed {
                base: vec![point(log_t, 1)],
                weighted: vec![point(log_t, 1)],
            };
            let (dev_addrs, input) = (OnceLock::new(), DeviceInput::Columns(columns.clone()));
            let d = DeviceDispatch::new(
                &context,
                PushforwardQueue::Beside,
                &input,
                &rows,
                &dev_addrs,
            );
            assert!(DevicePushforwards::run(&d, &seed(), None)
                .unwrap()
                .is_none());
            assert_eq!(dev_addrs.get(), None);
            let early = EarlyPushforwards::new(seed(), Arc::clone(&rows));
            early.metal_start_when_ready(&context, move || ColumnsPoll::Ready(columns.clone()));
            let _ = early.finish().unwrap();
            assert!(!early.covers_domain(&rows, declared));
        }
    }

    #[test]
    fn early_pushforwards_wakes_on_columns_notify_and_propagates_worker_panic() {
        let context = Arc::new(SolinasMetal::for_akita().unwrap());
        let log_t = 13;
        let rows = trace_rows(3000, 1 << log_t, 700);
        let columns = context
            .fill_fused_columns(rows.len(), |c| bytecode_cycle_column(&rows[c]))
            .unwrap();
        let seed = || BytecodePushforwardSeed {
            base: vec![point(log_t, 9)],
            weighted: vec![point(log_t, 10)],
        };
        let expected = host_pushforwards(&rows, &OnceLock::new(), seed(), true)
            .unwrap()
            .unwrap();

        let (entered_tx, entered_rx) = mpsc::channel();
        let ready_slot: Arc<OnceLock<FusedColumns>> = Arc::new(OnceLock::new());
        let poll_slot = Arc::clone(&ready_slot);
        let early = EarlyPushforwards::new(seed(), Arc::clone(&rows));
        early.metal_start_when_ready(&context, move || {
            let _ = entered_tx.send(());
            poll_slot
                .get()
                .cloned()
                .map_or(ColumnsPoll::Pending, ColumnsPoll::Ready)
        });
        entered_rx.recv().unwrap();
        let _ = ready_slot.set(columns);
        early.notify_columns_changed();
        let got = early.finish().unwrap().unwrap();
        assert_eq!((got.base, got.weighted), (expected.base, expected.weighted));

        let failed = EarlyPushforwards::new(seed(), Arc::clone(&rows));
        failed.metal_start_when_ready(&context, || {
            ColumnsPoll::Failed("injected failure".to_owned())
        });
        assert!(matches!(
            failed.finish(),
            Err(KernelError::SumcheckKernel(SumcheckKernelError::ComputeBackend { backend: "metal", ref message }))
                if message.contains("injected failure")
        ));

        let panicking = EarlyPushforwards::new(seed(), Arc::clone(&rows));
        panicking.metal_start_when_ready(&context, || std::panic::resume_unwind(Box::new("boom")));
        assert!(std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = panicking.finish();
        }))
        .is_err());
    }
}
