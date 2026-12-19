use std::collections::HashMap;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{
    BoundRegister, Decline, OptimizedRegistersReadWrite, RegisterDestinations, RegisterGroup,
    RegisterScan, RegisterScanner,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::EqPolynomial;
use jolt_verifier::stages::stage4::registers_read_write_checking::RegistersReadWriteChecking;
use jolt_witness::JoltWitnessPlane;

use crate::abi::RegRwKernels;
use crate::prefix::dimension;
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{
    download, download_at, endpoint_terms, split_endpoints, Buffer, LastRound, RoundPlan,
    RoundScratch, TERMS, THREADS,
};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct RegRw;
type Relation = RegistersReadWriteChecking<Scalar>;
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/reg_rw.fatbin"));
const K: usize = 1 << REGISTER_ADDRESS_BITS;
const TILE: usize = 32;
const MAX_WINDOW: usize = 512;
const CHUNK: usize = 8;
const PREFIX_FIELDS: usize = 4 * TILE + 3 * TILE.div_ceil(CHUNK) * (1 << CHUNK);
const _: () = assert!(K == 128 && THREADS as usize == K);

fn boundaries(cols: usize) -> usize {
    2 * cols + cols / TILE
}

fn table_bytes(cols: usize, groups: usize) -> usize {
    groups
        * (boundaries(cols) * size_of::<u64>()
            + fields(cols) * size_of::<<Scalar as AbiType>::Device>())
}

// Keep the register tables below 10.1 GiB at 2^28, leaving room for
// the resident trace, mapped RAM, destination column and concurrent RAM Val.
fn window(local: usize, live: usize, cols: usize) -> usize {
    let limit = MAX_WINDOW.min(local / 2);
    let mut width = 128.min(limit);
    while width < limit && table_bytes(cols, live.div_ceil(width)) > (10 << 30) + (64 << 20) {
        width *= 2;
    }
    width
}

fn partials(live: usize) -> usize {
    live.div_ceil(THREADS as usize).max(1)
}

impl DeviceKernel<Relation> for RegRw {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        let log_t = inputs.relation.register_dimensions().log_t();
        if !OptimizedRegistersReadWrite::supports_scan(inputs)
            || log_t > 30
            || cycles != 1usize << log_t
        {
            return Err(Decline::UnsupportedShape("register read-write geometry"));
        }
        let workers = cx.workers;
        let local = cycles / workers;
        if local < 2 * TILE {
            return Err(Decline::BelowMinimumSize);
        }
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|i| {
            let live = physical.saturating_sub(i * local).min(local);
            // A narrower column set can move the transition earlier.
            let tables = (TILE..=K).step_by(TILE).fold(0, |peak, cols| {
                let width = window(local, live, cols);
                peak.max(table_bytes(cols, live.div_ceil(width)))
            });
            let scratch = RoundScratch::fields(log_t, workers) + TERMS * partials(live);
            live + K * size_of::<u32>()
                + tables
                + (scratch + PREFIX_FIELDS.max(2 * MAX_WINDOW))
                    * size_of::<<Scalar as AbiType>::Device>()
        })
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let gamma = inputs.challenges.gamma;
        let physical = plan.rows.physical_cycles();
        OptimizedRegistersReadWrite::with_scanner(session, inputs, |session, eq| {
            let trace = ResidentTrace::acquire(runtime, session, plan)?;
            let local = trace.cycles / trace.workers();
            let plans =
                RoundPlan::through(eq, trace.workers(), LastRound::FINAL).map_err(device_error)?;
            let requests = plans
                .into_iter()
                .map(|plan| RegRequest::Start { plan, local, gamma });
            for result in trace.reg_rw(requests).map_err(device_error)? {
                if !matches!(result, RegReply::Ready) {
                    return Err(KernelError::InvariantViolation {
                        reason: "invalid register operand or worker reply",
                    });
                }
            }
            let rd = Box::new(Destinations {
                trace: Arc::clone(&trace),
                physical,
            });
            Ok((CudaRegisterScanner(trace), rd))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Destinations {
    trace: Arc<ResidentTrace>,
    physical: usize,
}

impl RegisterDestinations<Scalar> for Destinations {
    fn download(self: Box<Self>, cycles: usize) -> Result<Vec<Option<u8>>, KernelError<Scalar>> {
        let Self { trace, physical } = *self;
        if trace.cycles != cycles {
            return Err(KernelError::InvariantViolation {
                reason: "register destination domain mismatch",
            });
        }
        let requests = (0..trace.workers()).map(|_| RegRequest::Download);
        let mut rd = Vec::with_capacity(physical);
        for result in trace.reg_rw(requests).map_err(device_error)? {
            let RegReply::Indices(indices) = result else {
                return Err(KernelError::InvariantViolation {
                    reason: "missing register destinations",
                });
            };
            // Map absence to zero and registers to 1..=K so validation
            // vectorizes over the whole shard.
            if indices
                .iter()
                .map(|index| index.wrapping_add(1))
                .max()
                .is_some_and(|end| end as usize > K)
            {
                return Err(KernelError::InvariantViolation {
                    reason: "register index outside the proof domain",
                });
            }
            rd.extend(
                indices
                    .into_iter()
                    .map(|index| (index != u8::MAX).then_some(index)),
            );
        }
        if rd.len() != physical {
            return Err(KernelError::InvariantViolation {
                reason: "wrong register destination count",
            });
        }
        Ok(rd)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaRegisterScanner(Arc<ResidentTrace>);

pub(crate) enum RegRequest {
    Download,
    Start {
        plan: RoundPlan,
        local: usize,
        gamma: Scalar,
    },
    Round(RegRound),
}

#[derive(Clone)]
pub(crate) struct RegRound {
    pairs: usize,
    bind: Option<Scalar>,
    need_one: bool,
    gather: bool,
    low: Option<Arc<[Scalar]>>,
}

pub(crate) enum RegReply {
    Ready,
    InvalidOperand,
    Indices(Vec<u8>),
    Scan(RegisterScan<Scalar>),
}

impl RegisterScanner<Scalar> for CudaRegisterScanner {
    fn scan(
        &self,
        challenges: &[Scalar],
        pairs: usize,
        need_one: bool,
    ) -> Result<RegisterScan<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.0.workers();
        let pairs = pairs / workers;
        let gather = LastRound::FINAL.reached(pairs);
        let low: Option<Arc<[Scalar]>> = if challenges.len() <= MAX_WINDOW.ilog2() as usize {
            let point: Vec<_> = challenges.iter().rev().copied().collect();
            let mut values = EqPolynomial::<Scalar>::evals(&point, None);
            let n = values.len();
            let mut sum = Scalar::zero();
            values.resize(2 * n, Scalar::zero());
            let (eq, tail) = values.split_at_mut(n);
            for (&x, y) in eq.iter().zip(tail).rev() {
                *y = sum;
                sum += x;
            }
            Some(values.into())
        } else {
            None
        };
        let round = RegRound {
            pairs,
            bind: challenges.last().copied(),
            need_one,
            gather,
            low,
        };
        let requests = (0..workers).map(|_| RegRequest::Round(round.clone()));
        let mut endpoints = [Scalar::zero(); 2];
        let mut one = need_one.then(Scalar::zero);
        let mut groups = Vec::new();
        for reply in self.0.reg_rw(requests).map_err(round_error)? {
            match reply {
                RegReply::Scan(RegisterScan::Endpoints(terms, at_one))
                    if !gather && at_one.is_some() == need_one =>
                {
                    for (sum, x) in endpoints.iter_mut().zip(terms) {
                        *sum += x;
                    }
                    for (sum, x) in one.iter_mut().zip(at_one) {
                        *sum += x;
                    }
                }
                RegReply::Scan(RegisterScan::Groups(rows)) if gather => groups.extend(rows),
                _ => {
                    return Err(SumcheckKernelError::InvariantViolation {
                        reason: "unexpected register worker reply",
                    })
                }
            }
        }
        if gather {
            Ok(RegisterScan::Groups(groups))
        } else {
            Ok(RegisterScan::Endpoints(endpoints, one))
        }
    }
}

struct Tables {
    edges: DeviceBuffer<u64>,
    data: Buffer,
}

const fn fields(cols: usize) -> usize {
    4 * cols + 1
}

fn packed_columns(bits: [u32; K / TILE]) -> Vec<u32> {
    let mut columns: Vec<_> = (0..K as u32).collect();
    let mut count = 0;
    for (word, mut live) in bits.into_iter().enumerate() {
        while live != 0 {
            columns.swap(count, word * TILE + live.trailing_zeros() as usize);
            count += 1;
            live &= live - 1;
        }
    }
    columns.truncate(count.max(1).next_multiple_of(TILE));
    columns
}

impl Tables {
    fn alloc(stream: Stream<'_>, groups: usize, cols: usize) -> Result<Self, CudaError> {
        Ok(Self {
            edges: DeviceBuffer::alloc(stream, boundaries(cols) * groups)?,
            data: Buffer::alloc(stream, fields(cols) * groups)?,
        })
    }

    #[expect(
        clippy::indexing_slicing,
        reason = "each row holds two boundaries and four fields per column plus one mask per warp"
    )]
    fn gather(
        &self,
        stream: Stream<'_>,
        groups: usize,
        step: usize,
        columns: &[u32],
    ) -> Result<RegisterScan<Scalar>, CudaError> {
        let cols = columns.len();
        let mut edge = vec![0; boundaries(cols)];
        let mut rows = Vec::with_capacity(2);
        for g in 0..groups {
            let offset = g * step;
            self.edges
                .copy_out(stream, offset * boundaries(cols), &mut edge)?;
            let row = download_at(stream, &self.data, offset * fields(cols), fields(cols))?;
            let mut registers: Vec<_> = (0..K).map(|_| None).collect();
            for (k, &id) in columns.iter().enumerate() {
                if edge[2 * cols + k / TILE] & (1 << (k % TILE)) != 0 {
                    registers[id as usize] = Some(BoundRegister {
                        value: row[k],
                        rs1: row[k + cols],
                        rs2: row[k + 2 * cols],
                        wa: row[k + 3 * cols],
                        before: edge[k],
                        after: edge[k + cols],
                    });
                }
            }
            rows.push(RegisterGroup {
                registers,
                inc: row[4 * cols],
            });
        }
        rows.resize_with(2, || RegisterGroup {
            registers: (0..K).map(|_| None).collect(),
            inc: Scalar::zero(),
        });
        Ok(RegisterScan::Groups(rows))
    }
}

struct State {
    columns: Vec<u32>,
    data: Tables,
    header: DeviceBuffer<u32>,
    window: usize,
    low: Buffer,
    groups: usize,
    width: usize,
    gamma: Scalar,
    scratch: RoundScratch,
}

pub(crate) struct RegWorker {
    kernels: RegRwKernels<Scalar>,
    states: HashMap<u64, State>,
    destinations: HashMap<u64, DeviceBuffer<u8>>,
}

impl RegWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: reg_rw.cu includes the generated RegRwKernels declarations.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            states: HashMap::new(),
            destinations: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.states.remove(&id);
        let _ = self.destinations.remove(&id);
    }

    pub(crate) fn take_destinations(
        &mut self,
        id: u64,
        live: usize,
    ) -> Result<Option<DeviceBuffer<u8>>, CudaError> {
        let Some(dest) = self.destinations.remove(&id) else {
            return Ok(None);
        };
        if dest.len() != live {
            return Err(CudaError::Contract {
                operation: "register destinations",
                violation: Violation::LengthMismatch {
                    from: dest.len(),
                    to: live,
                },
            });
        }
        Ok(Some(dest))
    }

    #[expect(unsafe_code, reason = "typed register index extraction")]
    pub(crate) fn handle(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceRows,
        request: RegRequest,
    ) -> Result<RegReply, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len();
        match request {
            RegRequest::Download => {
                let dest = self
                    .take_destinations(id, live)?
                    .ok_or(CudaError::Contract {
                        operation: "register destinations",
                        violation: Violation::MissingAllocation,
                    })?;
                let mut indices = vec![0; dest.len()];
                dest.copy_out(stream, 0, &mut indices)?;
                Ok(RegReply::Indices(indices))
            }
            RegRequest::Start { plan, local, gamma } => {
                let mut masks = DeviceBuffer::alloc(stream, K)?;
                let mut header = [0u32; K / TILE + 1];
                let mut dest = DeviceBuffer::alloc(stream, live)?;
                let mut scratch = RoundScratch::with_entries(
                    stream,
                    plan,
                    local / 2,
                    partials(live) * THREADS as usize,
                )?;
                if live != 0 {
                    let eq = scratch.next(local / 2, false)?;
                    let n = dimension(live)?;
                    masks.copy_in(stream, 0, &header)?;
                    // SAFETY: the bitmap and error word are zeroed. The first
                    // level covers all pairs, with three partials per block.
                    unsafe {
                        self.kernels.reg_masks.launch(
                            stream,
                            Grid::new(n.div_ceil(THREADS), THREADS),
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            n,
                            &mut masks,
                            &mut dest,
                            gamma,
                            gamma * gamma,
                            &scratch.weights,
                            eq.log_width,
                            eq.inner,
                            eq.outer,
                            &mut scratch.partials,
                        )?;
                    }
                    masks.copy_out(stream, 0, &mut header)?;
                }
                let [a, b, c, d, invalid] = header;
                if invalid != 0 {
                    return Ok(RegReply::InvalidOperand);
                }
                let columns = packed_columns([a, b, c, d]);
                let window = window(local, live, columns.len());
                let groups = live.div_ceil(window);
                masks.copy_in(stream, 0, &columns)?;
                let state = State {
                    data: Tables::alloc(stream, groups, columns.len())?,
                    columns,
                    header: masks,
                    window,
                    low: Buffer::alloc(stream, PREFIX_FIELDS.max(2 * window))?,
                    groups,
                    width: 1,
                    gamma,
                    scratch,
                };
                let _ = self.states.insert(id, state);
                let _ = self.destinations.insert(id, dest);
                Ok(RegReply::Ready)
            }
            RegRequest::Round(round) => {
                let state = self.states.get_mut(&id).ok_or(CudaError::Contract {
                    operation: "register worker state",
                    violation: Violation::MissingAllocation,
                })?;
                let scan = state.round(&self.kernels, stream, rows, &round)?;
                if round.gather {
                    let _ = self.states.remove(&id);
                }
                Ok(RegReply::Scan(scan))
            }
        }
    }
}

impl State {
    #[expect(
        unsafe_code,
        reason = "checked register tiles and disjoint typed bind destinations"
    )]
    fn round(
        &mut self,
        kernels: &RegRwKernels<Scalar>,
        stream: Stream<'_>,
        rows: &DeviceRows,
        round: &RegRound,
    ) -> Result<RegisterScan<Scalar>, CudaError> {
        let RegRound {
            pairs,
            bind,
            need_one,
            gather,
            ref low,
        } = *round;
        let live = rows.len();
        let width = self.width;
        if gather && live != 0 && width < self.window {
            return Err(CudaError::Contract {
                operation: "register gather",
                violation: Violation::OutOfOrder,
            });
        }
        self.width *= 2;
        if width == 1 && live != 0 {
            return self.endpoints(kernels, stream, dimension(partials(live))?, need_one);
        }
        let eq = self.scratch.next(pairs, bind.is_some())?;
        if live == 0 {
            return if gather {
                self.data.gather(stream, 0, 1, &self.columns)
            } else {
                Ok(RegisterScan::Endpoints(
                    [Scalar::zero(); 2],
                    need_one.then(Scalar::zero),
                ))
            };
        }
        let n = dimension(live)?;
        let low = low.as_deref();
        if low.is_some() != (width <= MAX_WINDOW) {
            return Err(CudaError::Contract {
                operation: "register window weights",
                violation: Violation::OutOfOrder,
            });
        }
        if let Some(low) = low.filter(|low| low.len() != 2 * width) {
            return Err(CudaError::Contract {
                operation: "register window weights",
                violation: Violation::LengthMismatch {
                    from: low.len(),
                    to: 2 * width,
                },
            });
        }
        if let Some(low) = low.filter(|_| width <= self.window) {
            let mut bits = Vec::with_capacity(self.low.len());
            bits.extend(low.iter().copied().map(AbiType::to_device));
            if width < self.window {
                let (weights, _) = low.split_at(width);
                for scale in [self.gamma, self.gamma * self.gamma] {
                    bits.extend(weights.iter().map(|w| (*w * scale).to_device()));
                }
                if width <= TILE {
                    // Each byte of a per-register access mask indexes the
                    // sum of the corresponding selector weights.
                    let mut sums = [Scalar::zero(); 1 << CHUNK];
                    for scale in [Scalar::one(), self.gamma, self.gamma * self.gamma] {
                        for chunk in weights.chunks(CHUNK) {
                            for (bit, &value) in chunk.iter().enumerate() {
                                let (lo, hi) = sums.split_at_mut(1 << bit);
                                let x = scale * value;
                                for (out, &sum) in hi.iter_mut().zip(lo.iter()) {
                                    *out = sum + x;
                                }
                            }
                            bits.extend(
                                sums.iter()
                                    .take(1 << chunk.len())
                                    .copied()
                                    .map(AbiType::to_device),
                            );
                        }
                    }
                }
            }
            self.low.copy_in(stream, 0, &bits)?;
        }
        let scratch = &mut self.scratch;
        let gamma = self.gamma;
        let r = bind.unwrap_or_default();
        let blocks;
        if width < self.window {
            let prefix = width <= TILE;
            blocks = if prefix {
                n.div_ceil(THREADS)
            } else {
                n.div_ceil(dimension(2 * width)?)
            };
            // SAFETY: both scans consume the checked window weights. Each
            // partial covers at least 128 cycles, except at the physical tail.
            unsafe {
                if prefix {
                    kernels.reg_prefix.launch(
                        stream,
                        Grid::new(blocks, THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        n,
                        dimension(width)?,
                        &self.low,
                        u32::from(need_one),
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        &mut scratch.partials,
                    )?;
                } else {
                    kernels.reg_windows.launch(
                        stream,
                        Grid::new(blocks, THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        n,
                        dimension(width)?,
                        &self.low,
                        u32::from(need_one),
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        &mut scratch.partials,
                    )?;
                }
            }
        } else {
            let threads = dimension(self.columns.len())?;
            let step = width / self.window;
            if width == self.window {
                // SAFETY: packed_columns maps every lane to an id below K;
                // tables and blocks use the same whole-warp column count.
                unsafe {
                    kernels.reg_materialize.launch(
                        stream,
                        Grid::new(dimension(self.groups)?, threads),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        n,
                        &self.header,
                        dimension(width)?,
                        &self.low,
                        &mut self.data.edges,
                        &mut self.data.data,
                    )?;
                }
            } else {
                let next = self.groups.div_ceil(2);
                // SAFETY: each lane updates its own column in the left
                // row of a disjoint pair. Doubling the distance preserves
                // group i at physical window i * step.
                unsafe {
                    kernels.reg_bind.launch(
                        stream,
                        Grid::new(dimension(next)?, threads),
                        dimension(self.groups)?,
                        dimension(step / 2)?,
                        &mut self.data.edges,
                        &mut self.data.data,
                        r,
                    )?;
                }
                self.groups = next;
            }
            if gather {
                return self.data.gather(stream, self.groups, step, &self.columns);
            }
            blocks = dimension(self.groups.div_ceil(2))?;
            // SAFETY: groups counts only cycles before the implicit tail.
            // Its pairs fit both the checked level and the initial partials.
            unsafe {
                kernels.reg_samples.launch(
                    stream,
                    Grid::new(blocks, threads),
                    dimension(self.groups)?,
                    dimension(step)?,
                    &self.data.edges,
                    &self.data.data,
                    gamma,
                    gamma * gamma,
                    u32::from(need_one),
                    &scratch.weights,
                    eq.log_width,
                    eq.inner,
                    eq.outer,
                    &mut scratch.partials,
                )?;
            }
        }
        self.endpoints(kernels, stream, blocks, need_one)
    }

    #[expect(unsafe_code, reason = "typed register endpoint reduction")]
    fn endpoints(
        &mut self,
        kernels: &RegRwKernels<Scalar>,
        stream: Stream<'_>,
        blocks: u32,
        need_one: bool,
    ) -> Result<RegisterScan<Scalar>, CudaError> {
        let scratch = &mut self.scratch;
        let count = endpoint_terms(need_one);
        // SAFETY: each scan emitted at least count rows of blocks partials.
        unsafe {
            kernels.reg_reduce.launch(
                stream,
                Grid::new(count as u32, 1024),
                &scratch.partials,
                blocks,
                &mut scratch.out,
            )?;
        }
        let values = download(stream, &scratch.out, count)?;
        let (terms, one) = split_endpoints(&values, need_one).ok_or(CudaError::Contract {
            operation: "register endpoints",
            violation: Violation::LengthMismatch {
                from: values.len(),
                to: count,
            },
        })?;
        Ok(RegisterScan::Endpoints(terms, one))
    }
}
