use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{RamValScanner, RamValStep};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::TensorEqTable;
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
use jolt_witness::JoltWitnessPlane;

use crate::abi::RamValKernels;
use crate::prefix::dimension;
use crate::ram::address_eq_fields;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{combine, download, upload, Buffer, HOST_PAIRS, TERMS, THREADS};
use crate::slot::{device_error, round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct RamVal;
type Relation = RamValCheck<Scalar>;
type Kernels = RamValKernels<Scalar>;
type Device = <Scalar as AbiType>::Device;
const FIRST_TERMS: usize = TERMS + 1;
const GATHER_ROWS: usize = 64;

fn partial_fields(live: usize) -> usize {
    (FIRST_TERMS * blocks(live)).max(3 * GATHER_ROWS)
}

fn blocks(live: usize) -> usize {
    live.div_ceil(2 * THREADS as usize).max(1)
}

fn lt_fields(high: usize, low: usize) -> usize {
    2 * high + low
}

fn table_fields(live: usize) -> [usize; 2] {
    [2 * live.div_ceil(2), 2 * live.div_ceil(4)]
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
        let lt = lt_fields(high / cx.workers, low);
        let address = address_eq_fields(log_k);
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|worker| {
            let live = physical.saturating_sub(worker * local).min(local);
            let [data, spare] = table_fields(live);
            let reduction = partial_fields(live) + FIRST_TERMS;
            (data + spare + reduction + lt + address + log_t) * size_of::<Device>()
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
        weights: Arc<[Scalar]>,
        width: usize,
        gamma: Scalar,
        high: usize,
        first: usize,
    },
    Bind {
        r: Scalar,
        rows: usize,
    },
}

impl RamValScanner<Scalar> for CudaRamValScanner {
    fn start(
        &self,
        address: &[Scalar],
        cycle: &[Scalar],
        gamma: Scalar,
    ) -> Result<[Scalar; TERMS], KernelError<Scalar>> {
        let eq = TensorEqTable::new(address);
        let width = eq.e_in().len();
        let weights: Arc<[Scalar]> = eq
            .e_in()
            .iter()
            .chain(eq.e_out())
            .chain(cycle)
            .copied()
            .collect();
        let high = (self.trace.cycles >> Self::low_vars(cycle.len())) / self.trace.workers();
        let requests = (0..self.trace.workers()).map(|worker| ValRequest::Start {
            lowest: self.lowest,
            words: eq.len(),
            weights: Arc::clone(&weights),
            width,
            high,
            first: worker * high,
            gamma,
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
    ) -> Result<RamValStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let local = rows / workers;
        if local < 2 || !rows.is_multiple_of(workers) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "RAM value gather crossed a worker boundary",
            });
        }
        let requests = (0..workers).map(|_| ValRequest::Bind { r, rows: local });
        let shards = self.trace.ram_val(requests).map_err(round_error)?;
        if local > GATHER_ROWS {
            return Ok(RamValStep::Samples(combine(shards).map_err(round_error)?));
        }
        let mut inc = Vec::with_capacity(rows);
        let mut ra = Vec::with_capacity(rows);
        let mut lt = Vec::with_capacity(rows);
        for shard in shards {
            if shard.len() != 3 * local {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong RAM value shard length",
                });
            }
            for &[i, a, l] in shard.as_chunks::<3>().0 {
                inc.push(i);
                ra.push(a);
                lt.push(l);
            }
        }
        Ok(RamValStep::Columns { inc, ra, lt })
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
    low: u32,
    partials: Buffer,
    out: Buffer,
}

fn missing() -> CudaError {
    CudaError::Contract {
        operation: "RAM value tables",
        violation: Violation::MissingAllocation,
    }
}

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "RAM value dimensions",
        violation: Violation::LengthMismatch { from, to },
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
                weights,
                width,
                first,
                high,
                gamma,
            } => {
                let live = trace.len() / size_of::<JoltTraceRow>();
                if let Some(n) = [width, words, high]
                    .into_iter()
                    .find(|n| !n.is_power_of_two())
                {
                    return Err(size_error(n, n.next_power_of_two()));
                }
                if width > words {
                    return Err(size_error(width, words));
                }
                let offset = width + words / width;
                let log_t = weights.len().saturating_sub(offset);
                if !(2..=32).contains(&log_t) {
                    return Err(size_error(weights.len(), offset + log_t.clamp(2, 32)));
                }
                let low = 1usize << CudaRamValScanner::low_vars(log_t);
                let rows = high * low;
                let domain = (1usize << log_t) / low;
                if live > rows {
                    return Err(size_error(live, rows));
                }
                if first + high > domain {
                    return Err(size_error(first + high, domain));
                }
                let native = Native {
                    address: upload(stream, &weights)?,
                    lowest,
                    words: dimension(words)?,
                    log_width: width.ilog2(),
                };
                let mut lt = Buffer::alloc(stream, lt_fields(high, low))?;
                let n = blocks(live);
                let mut partials = Buffer::alloc(stream, partial_fields(live))?;
                let high = dimension(high)?;
                let low = dimension(low)?;
                // SAFETY: address holds offset + log_t fields and lt the
                // 2*high + low fields the kernel writes. The checks above keep
                // first + high inside the high domain and both shifts below 32.
                unsafe {
                    self.kernels.val_lt.launch(
                        stream,
                        Grid::new(high.max(low).div_ceil(THREADS), THREADS),
                        &native.address,
                        dimension(offset)?,
                        dimension(log_t)?,
                        dimension(first)?,
                        high,
                        low.ilog2(),
                        gamma,
                        &mut lt,
                    )?;
                }
                // SAFETY: trace holds live complete rows. address holds
                // width + words/width weights for power-of-two width <= words,
                // and ram_word maps only indices below words. live <= high*low,
                // an even count, keeps every LT read in the table, including an
                // odd prefix's zero partner. partials holds four fields per block.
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
                let [data, spare] = table_fields(live);
                let mut tables = Tables {
                    native: Some(native),
                    live,
                    rows,
                    lt,
                    high,
                    low,
                    partials,
                    data: Buffer::alloc(stream, data)?,
                    spare: Buffer::alloc(stream, spare)?,
                    out: Buffer::alloc(stream, FIRST_TERMS)?,
                };
                let values = tables.reduce(&self.kernels, stream, n, FIRST_TERMS)?;
                let _ = self.tables.insert(id, tables);
                Ok(values)
            }
            ValRequest::Bind { r, rows } => {
                let tables = self.tables.get_mut(&id).ok_or_else(missing)?;
                let result = tables.bind(&self.kernels, stream, trace, r, rows)?;
                if rows <= GATHER_ROWS {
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
    ) -> Result<Vec<Scalar>, CudaError> {
        if rows < 2 {
            return Err(size_error(rows, 2));
        }
        if self.rows != 2 * rows {
            return Err(size_error(2 * rows, self.rows));
        }
        let gather = if rows <= GATHER_ROWS { rows } else { 0 };
        let size = dimension(rows)?;
        let (terms, log_low, stride) = match size.cmp(&self.high) {
            Ordering::Greater => {
                let low = size / self.high;
                (low, low.ilog2(), self.low / low)
            }
            Ordering::Equal => (size, 0, 1),
            Ordering::Less => (size, 0, self.high / size),
        };
        // SAFETY: one thread binds each disjoint pair in the active LT
        // table. The last low pair expands into the separate high table.
        unsafe {
            kernels.val_lt_bind.launch(
                stream,
                Grid::new(terms.div_ceil(THREADS), THREADS),
                &mut self.lt,
                self.high,
                self.low,
                terms,
                log_low,
                stride,
                r,
            )?;
        }
        let bound = self.live.div_ceil(2);
        let grid = Grid::new(dimension(blocks(bound.max(gather)))?, THREADS);
        let live = dimension(self.live)?;
        // SAFETY: each bind writes ceil(live/2) rows in a separate buffer
        // and the rows shrink monotonically. The first pass validated every
        // address, and val_first reads them through the same ram_word bound.
        // Gather writes three fields per row, including padding, in the
        // reserved partials buffer.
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
                    stride,
                    r,
                    dimension(gather)?,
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
                    stride,
                    r,
                    dimension(gather)?,
                    &mut self.spare,
                    &mut self.partials,
                )?;
                std::mem::swap(&mut self.data, &mut self.spare);
            }
        }
        self.live = bound;
        self.rows = rows;
        if gather > 0 {
            return download(stream, &self.partials, 3 * rows);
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
