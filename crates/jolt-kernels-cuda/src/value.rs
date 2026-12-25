use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{ValueScanner, ValueStep};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{EqPolynomial, TensorEqTable};
use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
use jolt_verifier::stages::stage5::registers_val_evaluation::RegistersValEvaluation;
use jolt_witness::JoltWitnessPlane;

use crate::abi::ValueKernels;
use crate::prefix::dimension;
use crate::ram::{address_eq_fields, address_eq_weights, address_log_width};
use crate::reg_rw::RegWorker;
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{
    combine, dense_rows, download, upload, BindPrefix, Buffer, HOST_PAIRS, TERMS, THREADS,
};
use crate::slot::{device_error, round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct RamVal;
pub(crate) struct RegVal;
type RamRelation = RamValCheck<Scalar>;
type RegRelation = RegistersValEvaluation<Scalar>;
const REGISTERS: usize = 1 << REGISTER_ADDRESS_BITS;
type Kernels = ValueKernels<Scalar>;
type Device = <Scalar as AbiType>::Device;
const FIRST_TERMS: usize = TERMS + 1;
const GATHER_ROWS: usize = 64;

// Value tables overlap RW in stage 4 and read-RAF in stage 5.
fn dense_len(live: usize) -> usize {
    live.div_ceil(2).min(dense_rows(2, 1 << 30))
}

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
    let len = dense_len(live);
    [2 * len, 2 * len.div_ceil(2)]
}

fn plan_value(cx: PlanContext, log_t: usize, address: usize) -> Result<Plan, Decline> {
    let cycles = cx.rows.cycles();
    if log_t > 32 || cycles != 1usize << log_t {
        return Err(Decline::UnsupportedShape("value cycle domain"));
    }
    let local = cycles / cx.workers;
    if local / 2 <= HOST_PAIRS {
        return Err(Decline::BelowMinimumSize);
    }
    let low = 1usize << CudaValueScanner::low_vars(log_t);
    let high = cycles / low;
    if local > u32::MAX as usize {
        return Err(Decline::UnsupportedShape("value LT shard"));
    }
    let lt = lt_fields(high / cx.workers, low);
    let physical = cx.rows.physical_cycles();
    cx.trace_with(|worker| {
        let live = physical.saturating_sub(worker * local).min(local);
        let [data, spare] = table_fields(live);
        let reduction = partial_fields(live) + FIRST_TERMS;
        (data + spare + reduction + lt + address + log_t) * size_of::<Device>()
    })
}

impl DeviceKernel<RegRelation> for RegVal {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, RegRelation>,
    ) -> Result<Plan, Decline> {
        plan_value(cx, inputs.relation.trace_dimensions().log_t(), REGISTERS)
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, RegRelation>,
    ) -> Kernel<RegRelation> {
        CudaValueScanner {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            source: Source::Registers,
        }
        .prepare_registers(session, witness, inputs)
    }
}

impl DeviceKernel<RamRelation> for RamVal {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, RamRelation>,
    ) -> Result<Plan, Decline> {
        let log_k = inputs.relation.ram_log_k();
        if log_k >= 32 {
            return Err(Decline::UnsupportedShape("value domain"));
        }
        let address = address_eq_fields(log_k);
        plan_value(cx, inputs.relation.trace_dimensions().log_t(), address)
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, RamRelation>,
    ) -> Kernel<RamRelation> {
        CudaValueScanner {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            source: Source::Ram {
                lowest: witness
                    .program_preprocessing()
                    .memory_layout
                    .get_lowest_address(),
                log_k: inputs.relation.ram_log_k(),
            },
        }
        .prepare_ram(inputs)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaValueScanner {
    trace: Arc<ResidentTrace>,
    source: Source,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[derive(Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum Source {
    Ram { lowest: u64, log_k: usize },
    Registers,
}

pub(crate) enum ValRequest {
    Start {
        source: Source,
        weights: Arc<[Scalar]>,
        lt_offset: Scalar,
        high: usize,
        first: usize,
    },
    Bind {
        source: Source,
        r: Scalar,
        rows: usize,
        gather: bool,
    },
}

impl ValueScanner<Scalar> for CudaValueScanner {
    fn start(
        &self,
        address: &[Scalar],
        cycle: &[Scalar],
        lt_offset: Scalar,
    ) -> Result<[Scalar; TERMS], KernelError<Scalar>> {
        let weights: Arc<[Scalar]> = match self.source {
            Source::Ram { .. } => address_eq_weights(&TensorEqTable::new(address))
                .chain(cycle.iter().copied())
                .collect(),
            Source::Registers => {
                let mut eq = EqPolynomial::<Scalar>::evals(address, None);
                eq.extend_from_slice(cycle);
                eq.into()
            }
        };
        let high = (self.trace.cycles >> Self::low_vars(cycle.len())) / self.trace.workers();
        let requests = (0..self.trace.workers()).map(|worker| ValRequest::Start {
            source: self.source,
            weights: Arc::clone(&weights),
            high,
            first: worker * high,
            lt_offset,
        });
        let [zero, two, three, invalid] = self
            .trace
            .value(requests)
            .and_then(combine)
            .map_err(device_error)?;
        if !invalid.is_zero() {
            return Err(KernelError::InvariantViolation {
                reason: match self.source {
                    Source::Ram { .. } => "RAM access address remapped beyond ram_K",
                    Source::Registers => "register destination outside the proof domain",
                },
            });
        }
        Ok([zero, two, three])
    }

    fn bind(
        &self,
        r: Scalar,
        rows: usize,
    ) -> Result<ValueStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let local = rows / workers;
        if local < 2 || !rows.is_multiple_of(workers) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "value gather crossed a worker boundary",
            });
        }
        let gather = local <= GATHER_ROWS;
        let requests = (0..workers).map(|_| ValRequest::Bind {
            source: self.source,
            r,
            rows: local,
            gather,
        });
        let shards = self.trace.value(requests).map_err(round_error)?;
        if !gather {
            return Ok(ValueStep::Samples(combine(shards).map_err(round_error)?));
        }
        let mut inc = Vec::with_capacity(rows);
        let mut selector = Vec::with_capacity(rows);
        let mut lt = Vec::with_capacity(rows);
        for shard in shards {
            if shard.len() != 3 * local {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong value shard length",
                });
            }
            for &[i, s, l] in shard.as_chunks::<3>().0 {
                inc.push(i);
                selector.push(s);
                lt.push(l);
            }
        }
        Ok(ValueStep::Columns { inc, selector, lt })
    }
}

pub(crate) struct ValWorker {
    kernels: Kernels,
    tables: HashMap<(u64, Source), Tables>,
}

struct Native {
    prefix: BindPrefix,
    address: Buffer,
    selector: Selector,
}

enum Selector {
    Ram {
        lowest: u64,
        words: u32,
        log_width: u32,
    },
    Registers(DeviceBuffer<u8>),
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
        operation: "value tables",
        violation: Violation::MissingAllocation,
    }
}

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "value dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

impl ValWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/value.fatbin"));
        // SAFETY: value.cu includes the generated prototypes for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        self.tables.retain(|&(proof, _), _| proof != id);
    }

    #[expect(
        unsafe_code,
        reason = "launches over checked address and split LT dimensions"
    )]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        trace: &DeviceRows,
        registers: &mut RegWorker,
        request: ValRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            ValRequest::Start {
                source,
                weights,
                first,
                high,
                lt_offset,
            } => {
                let live = trace.len();
                if !high.is_power_of_two() {
                    return Err(size_error(high, high.next_power_of_two()));
                }
                let (selector, offset) = match source {
                    Source::Ram { lowest, log_k } if log_k < 32 => (
                        Selector::Ram {
                            lowest,
                            words: 1 << log_k,
                            log_width: dimension(address_log_width(log_k))?,
                        },
                        address_eq_fields(log_k),
                    ),
                    // Unreachable: RamVal::plan declines log_k >= 32.
                    Source::Ram { log_k, .. } => {
                        let words = u32::try_from(log_k)
                            .ok()
                            .and_then(|k| 1usize.checked_shl(k));
                        return Err(CudaError::Contract {
                            operation: "RAM value word count",
                            violation: Violation::LaunchDimension {
                                len: words.unwrap_or(usize::MAX),
                            },
                        });
                    }
                    Source::Registers => {
                        let rd = match registers.take_destinations(id, live)? {
                            Some(rd) => rd,
                            // A null device address selects the resident trace.
                            None => DeviceBuffer::alloc(stream, 0)?,
                        };
                        (Selector::Registers(rd), REGISTERS)
                    }
                };
                let log_t = weights.len().saturating_sub(offset);
                if !(2..=32).contains(&log_t) {
                    return Err(size_error(weights.len(), offset + log_t.clamp(2, 32)));
                }
                let low = 1usize << CudaValueScanner::low_vars(log_t);
                let domain = (1usize << log_t) / low;
                let end = first.saturating_add(high);
                if end > domain {
                    return Err(size_error(end, domain));
                }
                let rows = high * low;
                if live > rows {
                    return Err(size_error(live, rows));
                }
                if rows > u32::MAX as usize {
                    return Err(size_error(rows, u32::MAX as usize));
                }
                let native = Native {
                    prefix: BindPrefix::default(),
                    address: upload(stream, &weights)?,
                    selector,
                };
                let mut lt = Buffer::alloc(stream, lt_fields(high, low))?;
                let n = blocks(live);
                let mut partials = Buffer::alloc(stream, partial_fields(live))?;
                let high = dimension(high)?;
                let low = dimension(low)?;
                // SAFETY: the address weights hold offset + log_t fields and
                // lt the 2*high + low fields the kernel writes. The checks
                // above keep first + high inside the high domain and both
                // shifts below 32.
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
                        lt_offset,
                        &mut lt,
                    )?;
                }
                // SAFETY: trace holds live complete rows. live <= rows, an
                // even count, keeps every LT read in the table, including an
                // odd prefix's zero partner. The address weights hold offset
                // fields. RAM rows index both factors only for mapped words
                // below words, and register rows index the weights only for
                // destinations below words. rd is null (an empty buffer) or
                // holds one byte per live row, which
                // RegWorker::take_destinations checks. partials holds four
                // fields per block.
                unsafe {
                    let grid = Grid::new(dimension(n)?, THREADS);
                    match &native.selector {
                        Selector::Ram {
                            lowest,
                            words,
                            log_width,
                        } => self.kernels.val_native.launch(
                            stream,
                            grid,
                            trace.values(),
                            trace.ids(),
                            trace.tails(),
                            dimension(live)?,
                            *lowest,
                            *words,
                            &native.address,
                            *log_width,
                            &lt,
                            high,
                            low.ilog2(),
                            &mut partials,
                        )?,
                        Selector::Registers(rd) => self.kernels.val_reg_native.launch(
                            stream,
                            grid,
                            trace.values(),
                            trace.ids(),
                            trace.tails(),
                            dimension(live)?,
                            rd,
                            dimension(REGISTERS)?,
                            &native.address,
                            &lt,
                            high,
                            low.ilog2(),
                            &mut partials,
                        )?,
                    }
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
                let _ = self.tables.insert((id, source), tables);
                Ok(values)
            }
            ValRequest::Bind {
                source,
                r,
                rows,
                gather,
            } => {
                let tables = self.tables.get_mut(&(id, source)).ok_or_else(missing)?;
                let result = tables.bind(&self.kernels, stream, trace, r, rows, gather)?;
                if gather {
                    let _ = self.tables.remove(&(id, source));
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
        trace: &DeviceRows,
        r: Scalar,
        rows: usize,
        gather: bool,
    ) -> Result<Vec<Scalar>, CudaError> {
        if rows < 2 {
            return Err(size_error(rows, 2));
        }
        if self.rows != 2 * rows {
            return Err(size_error(2 * rows, self.rows));
        }
        if gather && 3 * rows > self.partials.len() {
            return Err(size_error(3 * rows, self.partials.len()));
        }
        let gathered = if gather { rows } else { 0 };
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
        let grid = Grid::new(dimension(blocks(bound.max(gathered)))?, THREADS);
        let live = dimension(self.live)?;
        // SAFETY: the first bind reads the same rows, address weights and
        // rd as the native launch, which validated every address. Each
        // window produces one row, stored only once it fits, and later
        // binds write ceil(live/2) rows in a separate buffer. Gather writes
        // three fields per row, including padding, in partials, which the
        // check above sized for them.
        unsafe {
            if let Some(native) = self.native.as_mut() {
                let physical = dimension(trace.len())?;
                let width = native.prefix.advance(stream, &mut self.spare, r)?;
                let store = 2 * bound <= self.data.len();
                match &native.selector {
                    Selector::Ram {
                        lowest,
                        words,
                        log_width,
                    } => kernels.val_first.launch(
                        stream,
                        grid,
                        trace.values(),
                        trace.ids(),
                        trace.tails(),
                        physical,
                        *lowest,
                        *words,
                        &native.address,
                        *log_width,
                        &self.lt,
                        self.high,
                        log_low,
                        stride,
                        r,
                        &self.spare,
                        width,
                        u32::from(store),
                        dimension(gathered)?,
                        &mut self.data,
                        &mut self.partials,
                    )?,
                    Selector::Registers(rd) => kernels.val_reg_first.launch(
                        stream,
                        grid,
                        trace.values(),
                        trace.ids(),
                        trace.tails(),
                        physical,
                        rd,
                        dimension(REGISTERS)?,
                        &native.address,
                        &self.lt,
                        self.high,
                        log_low,
                        stride,
                        r,
                        &self.spare,
                        width,
                        u32::from(store),
                        dimension(gathered)?,
                        &mut self.data,
                        &mut self.partials,
                    )?,
                }
                if store {
                    self.native = None;
                }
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
                    dimension(gathered)?,
                    &mut self.spare,
                    &mut self.partials,
                )?;
                std::mem::swap(&mut self.data, &mut self.spare);
            }
        }
        self.live = bound;
        self.rows = rows;
        if gather {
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
