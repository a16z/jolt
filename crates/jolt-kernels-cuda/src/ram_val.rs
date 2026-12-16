use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{RamValLt, RamValScanner, RamValStep};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::TensorEqTable;
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
use jolt_witness::JoltWitnessPlane;

use crate::abi::RamValKernels;
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{combine, download, round_error, upload, Buffer, HOST_PAIRS, TERMS, THREADS};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct RamVal;
type Relation = RamValCheck<Scalar>;
type Kernels = RamValKernels<Scalar>;
type Device = <Scalar as AbiType>::Device;
const FIRST_TERMS: usize = TERMS + 1;

fn blocks(live: usize) -> usize {
    live.div_ceil(2 * THREADS as usize).max(1)
}

impl DeviceKernel<Relation> for RamVal {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let log_t = inputs.relation.trace_dimensions().log_t();
        let log_k = inputs.relation.ram_log_k();
        let cycles = cx.rows.cycles();
        if log_t > 32 || log_k >= 32 || cycles != 1usize << log_t {
            return Err(Decline::UnsupportedShape("RAM value domain"));
        }
        let local = cycles / cx.workers;
        if local / 2 <= HOST_PAIRS {
            return Err(Decline::BelowMinimumSize);
        }
        let low = 1usize << CudaRamValScanner::low_vars(log_t);
        let high = cycles / low;
        if high < cx.workers || local > u32::MAX as usize {
            return Err(Decline::UnsupportedShape("RAM value LT shard"));
        }
        let lt = low + 2 * (high / cx.workers);
        let address = (1usize << (log_k / 2)) + (1usize << log_k.div_ceil(2));
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|worker| {
            let live = physical.saturating_sub(worker * local).min(local);
            let tables = 2 * (live.div_ceil(2) + live.div_ceil(4));
            let reduction = FIRST_TERMS * (blocks(live) + 1);
            (tables + reduction + lt + address) * size_of::<Device>()
        })
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        CudaRamValScanner {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            lowest: witness
                .program_preprocessing()
                .memory_layout
                .get_lowest_address(),
        }
        .prepare(inputs)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaRamValScanner {
    trace: Arc<ResidentTrace>,
    lowest: u64,
}

pub(crate) enum ValRequest {
    Start {
        lowest: u64,
        words: usize,
        address: Arc<[Scalar]>,
        width: usize,
        lt: Vec<Scalar>,
        high: usize,
        low: usize,
    },
    Bind {
        r: Scalar,
        rows: usize,
        weights: Weights,
    },
}

pub(crate) enum Weights {
    Low(Arc<[Device]>),
    Dense(Vec<Device>),
}

impl RamValScanner<Scalar> for CudaRamValScanner {
    fn start(
        &self,
        address: &[Scalar],
        low: &[Scalar],
        high: &[Scalar],
        eq_high: &[Scalar],
    ) -> Result<[Scalar; TERMS], KernelError<Scalar>> {
        let eq = TensorEqTable::new(address);
        let width = eq.e_in().len();
        let address: Arc<[Scalar]> = eq.e_in().iter().chain(eq.e_out()).copied().collect();
        let height = high.len() / self.trace.workers();
        let requests = high
            .chunks_exact(height)
            .zip(eq_high.chunks_exact(height))
            .map(|(hi, scale)| ValRequest::Start {
                lowest: self.lowest,
                words: eq.len(),
                address: Arc::clone(&address),
                width,
                lt: hi.iter().chain(scale).chain(low).copied().collect(),
                high: height,
                low: low.len(),
            });
        let [zero, two, three, invalid] = self
            .trace
            .ram_val(requests)
            .and_then(combine)
            .map_err(device_error)?;
        if !invalid.is_zero() {
            return Err(KernelError::InvariantViolation {
                reason: "RAM access address remapped beyond ram_K",
            });
        }
        Ok([zero, two, three])
    }

    fn bind(
        &self,
        r: Scalar,
        rows: usize,
        lt: RamValLt<'_, Scalar>,
    ) -> Result<RamValStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let local = rows / workers;
        if local < 2 || !rows.is_multiple_of(workers) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM value gather crossed a worker boundary",
            });
        }
        let bind = |weights| ValRequest::Bind {
            r,
            rows: local,
            weights,
        };
        let shards = match lt {
            RamValLt::Low(low) => {
                let bits: Arc<[Device]> = low.iter().copied().map(AbiType::to_device).collect();
                self.trace
                    .ram_val((0..workers).map(|_| bind(Weights::Low(Arc::clone(&bits)))))
            }
            RamValLt::Dense(table) => self.trace.ram_val(table.chunks_exact(local).map(|chunk| {
                bind(Weights::Dense(
                    chunk.iter().copied().map(AbiType::to_device).collect(),
                ))
            })),
        }
        .map_err(round_error)?;
        if local / 2 > HOST_PAIRS {
            return Ok(RamValStep::Samples(combine(shards).map_err(round_error)?));
        }
        let mut inc = Vec::with_capacity(rows);
        let mut ra = Vec::with_capacity(rows);
        for shard in shards {
            if shard.len() != 2 * local {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong RAM value shard length",
                });
            }
            for &[i, a] in shard.as_chunks::<2>().0 {
                inc.push(i);
                ra.push(a);
            }
        }
        Ok(RamValStep::Columns { inc, ra })
    }
}

pub(crate) struct ValWorker {
    kernels: Kernels,
    tables: HashMap<u64, Tables>,
}

struct Native {
    address: Buffer,
    lowest: u64,
    words: u32,
    log_width: u32,
}

struct Tables {
    native: Option<Native>,
    live: usize,
    rows: usize,
    data: Buffer,
    spare: Buffer,
    lt: Buffer,
    high: u32,
    partials: Buffer,
    out: Buffer,
}

fn invalid() -> CudaError {
    CudaError::Contract {
        operation: "RAM value tables",
        violation: Violation::MissingAllocation,
    }
}

impl ValWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ram_val.fatbin"));
        // SAFETY: ram_val.cu includes the generated prototypes for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
    }

    #[expect(
        unsafe_code,
        reason = "launches over checked RAM and split LT dimensions"
    )]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        trace: &DeviceBuffer<u8>,
        request: ValRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            ValRequest::Start {
                lowest,
                words,
                address,
                width,
                lt,
                high,
                low,
            } => {
                let live = trace.len() / size_of::<JoltTraceRow>();
                let rows = high * low;
                if live > rows
                    || !low.is_power_of_two()
                    || low < 2
                    || lt.len() != 2 * high + low
                    || !width.is_power_of_two()
                    || !words.is_power_of_two()
                    || width > words
                    || address.len() != width + words / width
                {
                    return Err(invalid());
                }
                let high = dimension(high)?;
                let native = Native {
                    address: upload(stream, &address)?,
                    lowest,
                    words: dimension(words)?,
                    log_width: width.ilog2(),
                };
                let lt = upload(stream, &lt)?;
                let n = blocks(live);
                let mut partials = Buffer::alloc(stream, FIRST_TERMS * n)?;
                // SAFETY: the validated factors cover both rows in each live
                // pair, including an odd prefix's implicit zero partner.
                unsafe {
                    self.kernels.val_native.launch(
                        stream,
                        Grid::new(dimension(n)?, THREADS),
                        trace,
                        dimension(live)?,
                        lowest,
                        native.words,
                        &native.address,
                        native.log_width,
                        &lt,
                        high,
                        low.ilog2(),
                        &mut partials,
                    )?;
                }
                let mut tables = Tables {
                    native: Some(native),
                    live,
                    rows,
                    lt,
                    high,
                    partials,
                    data: Buffer::alloc(stream, 2 * live.div_ceil(2))?,
                    spare: Buffer::alloc(stream, 2 * live.div_ceil(4))?,
                    out: Buffer::alloc(stream, FIRST_TERMS)?,
                };
                let values = tables.reduce(&self.kernels, stream, n, FIRST_TERMS)?;
                let _ = self.tables.insert(id, tables);
                Ok(values)
            }
            ValRequest::Bind { r, rows, weights } => {
                let tables = self.tables.get_mut(&id).ok_or_else(invalid)?;
                let result = tables.bind(&self.kernels, stream, trace, r, rows, weights)?;
                if rows / 2 <= HOST_PAIRS {
                    self.release(id);
                }
                Ok(result)
            }
        }
    }
}

impl Tables {
    #[expect(unsafe_code, reason = "typed first and subsequent binds")]
    fn bind(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        trace: &DeviceBuffer<u8>,
        r: Scalar,
        rows: usize,
        weights: Weights,
    ) -> Result<Vec<Scalar>, CudaError> {
        if rows < 2 || self.rows != 2 * rows {
            return Err(invalid());
        }
        let gather = rows / 2 <= HOST_PAIRS;
        let (offset, log_low, values) = match &weights {
            Weights::Low(values)
                if values.len().is_power_of_two()
                    && values.len() >= 2
                    && values.len() * self.high as usize == rows =>
            {
                (
                    2 * self.high as usize,
                    values.len().ilog2(),
                    values.as_ref(),
                )
            }
            Weights::Dense(values) if values.len() == rows => (0, 0, values.as_slice()),
            _ => return Err(invalid()),
        };
        if !gather {
            self.lt.copy_in(stream, offset, values)?;
        }
        let bound = self.live.div_ceil(2);
        let grid = Grid::new(dimension(blocks(bound))?, THREADS);
        let live = dimension(self.live)?;
        // SAFETY: each bind writes ceil(live/2) rows in a separate buffer
        // and the rows shrink monotonically. The first pass validated every
        // address. A gather skips both LT reads and partial writes.
        unsafe {
            if let Some(native) = self.native.take() {
                kernels.val_first.launch(
                    stream,
                    grid,
                    trace,
                    live,
                    native.lowest,
                    native.words,
                    &native.address,
                    native.log_width,
                    &self.lt,
                    self.high,
                    log_low,
                    r,
                    u32::from(gather),
                    &mut self.data,
                    &mut self.partials,
                )?;
            } else {
                kernels.val_bind.launch(
                    stream,
                    grid,
                    &self.data,
                    live,
                    &self.lt,
                    self.high,
                    log_low,
                    r,
                    u32::from(gather),
                    &mut self.spare,
                    &mut self.partials,
                )?;
                std::mem::swap(&mut self.data, &mut self.spare);
            }
        }
        self.live = bound;
        self.rows = rows;
        if gather {
            let mut values = download(stream, &self.data, 2 * bound)?;
            values.resize(2 * rows, Scalar::zero());
            return Ok(values);
        }
        self.reduce(kernels, stream, blocks(bound), TERMS)
    }

    #[expect(unsafe_code, reason = "typed block reduction")]
    fn reduce(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        n: usize,
        terms: usize,
    ) -> Result<Vec<Scalar>, CudaError> {
        // SAFETY: this pass emitted terms rows of n partials.
        unsafe {
            kernels.val_reduce.launch(
                stream,
                Grid::new(dimension(terms)?, THREADS),
                &self.partials,
                dimension(n)?,
                &mut self.out,
            )?;
        }
        download(stream, &self.out, terms)
    }
}
