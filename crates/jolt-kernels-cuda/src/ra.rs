use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_kernels::__device::{
    Decline, OptimizedInstructionRaVirtualizationKernel, RaScanner, RaStep,
    RamRaVirtualizationKernel,
};
use jolt_kernels::{KernelError, MaybeAllocative, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_verifier::stages::stage6b::instruction_ra_virtualization::InstructionRaVirtualization;
use jolt_verifier::stages::stage6b::ram_ra_virtualization::RamRaVirtualization;
use jolt_witness::JoltWitnessPlane;

use crate::abi::{SelectorMode, VirtualKernels, RA_CORNERS, RA_MAX_RAM_FACTORS};
use crate::hot::{Hot, HotSource};
use crate::lookup::Lookup;
use crate::one_hot::{
    self, Kernels, Layout, Shape, Tables, INSTRUCTION_BYTES, LAST_ROUND, RAM_BYTES,
};
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{RoundPlan, RoundScratch, THREADS};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

type Instruction = InstructionRaVirtualization<Scalar>;
type Ram = RamRaVirtualization<Scalar>;
type Device = <Scalar as AbiType>::Device;
const QUARTIC: usize = 4;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaInstructionRa;

impl CudaInstructionRa {
    fn shape(relation: &Instruction) -> Shape {
        Shape {
            instruction: relation.dimensions().num_committed_ra_polys(),
            bytecode: 0,
            ram: 0,
            bits: relation.committed_chunk_bits(),
        }
    }
}

impl DeviceKernel<Instruction> for CudaInstructionRa {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Instruction>,
    ) -> Result<Plan, Decline> {
        let relation = inputs.relation;
        let dims = relation.dimensions();
        let shape = Self::shape(relation);
        if dims.num_committed_per_virtual() != QUARTIC
            || shape.instruction.checked_mul(shape.bits) != Some(128)
            || relation.instruction_address().len() != 128
        {
            return Err(Decline::UnsupportedShape("instruction RA virtualization"));
        }
        admit::<Self>(cx, shape, dims.log_t())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Instruction>,
    ) -> Kernel<Instruction> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        let _ = trace.ensure_lookup().map_err(device_error)?;
        let scanner = CudaRa {
            trace,
            shape: Self::shape(inputs.relation),
            family: CudaInstructionRa,
        };
        Ok(Box::new(
            OptimizedInstructionRaVirtualizationKernel::with_scanner(
                inputs.relation,
                inputs.challenges.gamma,
                scanner,
            )?,
        ))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaRamRaVirtualization;

impl CudaRamRaVirtualization {
    fn shape(relation: &Ram) -> Shape {
        Shape {
            instruction: 0,
            bytecode: 0,
            ram: relation.dimensions().num_committed_ra_polys(),
            bits: relation.committed_chunk_bits(),
        }
    }
}

impl DeviceKernel<Ram> for CudaRamRaVirtualization {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Ram>,
    ) -> Result<Plan, Decline> {
        let shape = Self::shape(inputs.relation);
        if !(1..=RA_MAX_RAM_FACTORS).contains(&shape.ram) {
            return Err(Decline::UnsupportedShape("RAM RA virtualization degree"));
        }
        admit::<Self>(cx, shape, inputs.relation.dimensions().log_t())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Ram>,
    ) -> Kernel<Ram> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        trace.ensure_hot(witness)?;
        let scanner = CudaRa {
            trace,
            shape: Self::shape(inputs.relation),
            family: CudaRamRaVirtualization,
        };
        RamRaVirtualizationKernel::with_scanner(session, witness, inputs.relation, scanner)
    }
}

fn layout<S: Family>(shape: Shape, local: usize) -> Result<Layout, Decline> {
    shape.plan(local, 0, S::BYTES)
}

pub(crate) fn cycle_fields<S: Family>(
    shape: Shape,
    log_t: usize,
    workers: usize,
) -> Result<usize, Decline> {
    let layout = layout::<S>(shape, (1usize << log_t) / workers)?;
    Ok(layout.fields() + RoundScratch::fields_for(log_t, workers, S::factors(shape) + 1))
}

fn admit<S: Family>(cx: PlanContext, shape: Shape, log_t: usize) -> Result<Plan, Decline> {
    let cycles = cx.rows.cycles();
    if log_t > 32 || cycles != 1usize << log_t {
        return Err(Decline::UnsupportedShape("RA virtualization domain"));
    }
    let fields = cycle_fields::<S>(shape, log_t, cx.workers)?;
    cx.one_hot(S::SOURCE, fields * size_of::<Device>())
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaRa<S> {
    trace: Arc<ResidentTrace>,
    shape: Shape,
    family: S,
}

impl<S: Family> RaScanner<Scalar> for CudaRa<S> {
    fn start(
        &self,
        tables: Vec<Vec<Scalar>>,
        active_groups: usize,
        eq: &GruenSplitEqPolynomial<Scalar>,
    ) -> Result<(), KernelError<Scalar>> {
        let workers = self.trace.workers();
        let shape = self.shape;
        let layout = layout::<S>(shape, self.trace.cycles / workers).map_err(|_| {
            KernelError::InvariantViolation {
                reason: "invalid admitted RA shape",
            }
        })?;
        if tables.len() != shape.columns()
            || tables.iter().any(|table| table.len() != 1 << shape.bits)
            || !(1..=shape.columns() / S::factors(shape)).contains(&active_groups)
        {
            return Err(KernelError::InvariantViolation {
                reason: "invalid RA scale tables",
            });
        }
        let scales: Arc<[Scalar]> = tables.into_iter().flatten().collect();
        let plans = RoundPlan::through(eq, workers, LAST_ROUND).map_err(device_error)?;
        let requests = plans.into_iter().map(|plan| VirtualRequest::Start {
            layout,
            plan,
            scales: Arc::clone(&scales),
            active_groups,
        });
        let _ = self
            .family
            .wave(&self.trace, requests)
            .map_err(device_error)?;
        Ok(())
    }

    fn step(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<RaStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let local = pairs / workers;
        let gather = LAST_ROUND.reached(local);
        let requests = (0..workers).map(|_| VirtualRequest::Scan {
            pairs: local,
            bind,
            gather,
        });
        let shards = self
            .family
            .wave(&self.trace, requests)
            .map_err(round_error)?;
        if gather {
            one_hot::columns(shards, self.shape.columns())
                .map(RaStep::Columns)
                .map_err(round_error)
        } else {
            one_hot::sum(shards, S::factors(self.shape) + 1)
                .map(RaStep::Samples)
                .map_err(round_error)
        }
    }
}

pub(crate) trait Family: MaybeAllocative + Send + Sync + 'static {
    const BYTES: usize;
    const SOURCE: HotSource;

    fn factors(shape: Shape) -> usize;

    fn wave(
        &self,
        trace: &ResidentTrace,
        requests: impl Iterator<Item = VirtualRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError>;
}

impl Family for CudaInstructionRa {
    const BYTES: usize = INSTRUCTION_BYTES;
    const SOURCE: HotSource = HotSource::Lookup;

    fn factors(_: Shape) -> usize {
        QUARTIC
    }

    fn wave(
        &self,
        trace: &ResidentTrace,
        requests: impl Iterator<Item = VirtualRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        trace.instruction_ra(requests)
    }
}

impl Family for CudaRamRaVirtualization {
    const BYTES: usize = RAM_BYTES;
    const SOURCE: HotSource = HotSource::Addresses;

    fn factors(shape: Shape) -> usize {
        shape.ram
    }

    fn wave(
        &self,
        trace: &ResidentTrace,
        requests: impl Iterator<Item = VirtualRequest>,
    ) -> Result<Vec<Vec<Scalar>>, CudaError> {
        trace.ram_virtual(requests)
    }
}

pub(crate) enum VirtualRows<'a> {
    Instruction(&'a Lookup),
    Ram(&'a Hot),
}

pub(crate) enum VirtualRequest {
    Start {
        layout: Layout,
        plan: RoundPlan,
        scales: Arc<[Scalar]>,
        active_groups: usize,
    },
    Scan {
        pairs: usize,
        bind: Option<Scalar>,
        gather: bool,
    },
}

pub(crate) struct VirtualWorker {
    kernels: VirtualKernels<Scalar>,
    instruction: HashMap<u64, State>,
    ram: HashMap<u64, State>,
}

struct State {
    tables: Tables,
    scratch: RoundScratch,
    shape: Shape,
    active_groups: u32,
}

impl VirtualWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/ra.fatbin"));
        // SAFETY: ra.cu includes the generated declarations for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            instruction: HashMap::new(),
            ram: HashMap::new(),
        })
    }

    pub fn release(&mut self, id: u64) {
        let _ = self.instruction.remove(&id);
        let _ = self.ram.remove(&id);
    }

    #[expect(
        unsafe_code,
        reason = "typed RA selector launch over checked round and table dimensions"
    )]
    pub fn handle(
        &mut self,
        context: &Context,
        id: u64,
        rows: VirtualRows<'_>,
        shared: &Kernels,
        request: VirtualRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let states = match rows {
            VirtualRows::Instruction(_) => &mut self.instruction,
            VirtualRows::Ram(_) => &mut self.ram,
        };
        match request {
            VirtualRequest::Start {
                layout,
                plan,
                scales,
                active_groups,
            } => {
                let shape = layout.shape();
                let cols = shape.columns();
                let size_error = |from, to| CudaError::Contract {
                    operation: "RA virtualization columns",
                    violation: Violation::LengthMismatch { from, to },
                };
                // Unreachable past CudaInstructionRa::plan, which admits
                // QUARTIC committed polynomials per virtual one
                // (num_committed_per_virtual, so cols = QUARTIC * num_virtual)
                // and instruction * bits == 128, and past
                // CudaRamRaVirtualization::plan's 1..=RA_MAX_RAM_FACTORS; each
                // family's shape holds only its own columns. Guards the column
                // contracts of the instruction_ra and ram_virtual launches in Scan.
                match rows {
                    VirtualRows::Instruction(_) => {
                        if shape.instruction != cols {
                            return Err(size_error(cols, shape.instruction));
                        }
                        if !cols.is_multiple_of(QUARTIC) {
                            return Err(size_error(cols, cols.next_multiple_of(QUARTIC)));
                        }
                        if shape.bits * cols != 128 {
                            return Err(size_error(shape.bits * cols, 128));
                        }
                    }
                    VirtualRows::Ram(_) => {
                        if shape.ram != cols {
                            return Err(size_error(cols, shape.ram));
                        }
                        if !(1..=RA_MAX_RAM_FACTORS).contains(&cols) {
                            return Err(size_error(cols, cols.clamp(1, RA_MAX_RAM_FACTORS)));
                        }
                    }
                }
                let factors = match rows {
                    VirtualRows::Instruction(_) => CudaInstructionRa::factors(shape),
                    VirtualRows::Ram(_) => CudaRamRaVirtualization::factors(shape),
                };
                let pairs = layout.local() / 2;
                let state = State {
                    tables: Tables::new(stream, layout, &scales)?,
                    scratch: RoundScratch::with_terms(stream, plan, pairs, pairs, factors + 1)?,
                    shape,
                    active_groups: dimension(active_groups)?,
                };
                let _ = states.insert(id, state);
                Ok(Vec::new())
            }
            VirtualRequest::Scan {
                pairs,
                bind,
                gather,
            } => {
                if let VirtualRows::Instruction(lookup) = rows {
                    if lookup.bits.len() != 2 * lookup.len() {
                        return Err(CudaError::Contract {
                            operation: "RA virtualization lookup",
                            violation: Violation::LengthMismatch {
                                from: lookup.bits.len(),
                                to: 2 * lookup.len(),
                            },
                        });
                    }
                }
                let state = states.get_mut(&id).ok_or(CudaError::Contract {
                    operation: "RA virtualization",
                    violation: Violation::MissingAllocation,
                })?;
                let tables = &mut state.tables;
                let scratch = &mut state.scratch;
                let eq = scratch.next(pairs, bind.is_some())?;
                let step = tables.step(shared, stream, pairs, bind)?;
                let (blocks, threads) = step.grid(pairs)?;
                let mode = if tables.can_tabulate_pairs(RA_CORNERS) {
                    // SAFETY: The unbound 32 tables have 16 entries each.
                    // dst fits RA_CORNERS fields and is idle until materialization.
                    unsafe {
                        self.kernels.instruction_corners.launch(
                            stream,
                            Grid::new(dimension(RA_CORNERS)?.div_ceil(THREADS), THREADS),
                            &tables.branches,
                            &mut tables.dst,
                        )?;
                    }
                    SelectorMode::Pairs as u32
                } else {
                    step.mode
                };
                // SAFETY: Start checks column counts against the selected
                // source, and the layout from Shape::plan keeps the highest
                // RAM chunk shift below 32. The instruction lookup holds two
                // limbs per live row, checked above, and the RAM launch
                // bounds row reads by its own word column. Tables::step
                // enforces the branch width and disjoint dense buffers,
                // RoundScratch the weight and partial lengths. Tiled reads
                // start at the 16-byte aligned lookup allocation base.
                unsafe {
                    match rows {
                        VirtualRows::Instruction(lookup) if step.tiled() => {
                            self.kernels.instruction_tile.launch(
                                stream,
                                Grid::new(blocks, threads),
                                &lookup.bits,
                                dimension(lookup.len())?,
                                state.active_groups,
                                &tables.branches,
                                &mut tables.dst,
                                dimension(2 * pairs)?,
                                step.width,
                                mode,
                                &scratch.weights,
                                eq.inner,
                                eq.outer,
                                eq.log_width,
                                &mut scratch.partials,
                            )?;
                        }
                        VirtualRows::Instruction(lookup) => self.kernels.instruction_ra.launch(
                            stream,
                            Grid::new(blocks, threads),
                            &lookup.bits,
                            dimension(lookup.len())?,
                            dimension(state.shape.instruction)?,
                            dimension(state.shape.bits)?,
                            state.active_groups,
                            &tables.branches,
                            &tables.src,
                            &mut tables.dst,
                            dimension(2 * pairs)?,
                            step.width,
                            mode,
                            step.r,
                            &scratch.weights,
                            eq.inner,
                            eq.outer,
                            eq.log_width,
                            &mut scratch.partials,
                        )?,
                        VirtualRows::Ram(hot) => self.kernels.ram_virtual.launch(
                            stream,
                            Grid::new(blocks, threads),
                            &hot.ram,
                            dimension(hot.ram.len())?,
                            dimension(state.shape.ram)?,
                            dimension(state.shape.bits)?,
                            &tables.branches,
                            &tables.src,
                            &mut tables.dst,
                            dimension(2 * pairs)?,
                            step.width,
                            step.mode,
                            step.r,
                            &scratch.weights,
                            eq.inner,
                            eq.outer,
                            eq.log_width,
                            &mut scratch.partials,
                        )?,
                    }
                }
                if gather {
                    let columns = tables.download(stream)?;
                    let _ = states.remove(&id);
                    Ok(columns)
                } else {
                    one_hot::reduce(shared, stream, &scratch.partials, blocks, &mut scratch.out)
                }
            }
        }
    }
}
