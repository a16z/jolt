use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{BytecodeCycleInput, BytecodeCycleScanner, BytecodeCycleStep};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::TensorEqTable;
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
use jolt_witness::JoltWitnessPlane;

use crate::abi::BYTECODE_MAX_DEGREE;
use crate::bytecode::{split, BytecodeWorker, STAGES};
use crate::hot::Hot;
use crate::one_hot::{self, Kernels, Layout, Shape, Tables, GATHER_PAIRS};
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{download, round_error, upload, Buffer, THREADS};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct BytecodeCycle;
type Relation = BytecodeReadRafCycle<Scalar>;
const EXTRA: usize = if cfg!(feature = "akita") { 3 } else { 1 };

impl BytecodeCycle {
    fn shape(relation: &Relation) -> Shape {
        Shape {
            instruction: 0,
            bytecode: relation.dimensions().num_committed_ra_polys(),
            ram: 0,
            bits: relation.committed_chunk_bits(),
        }
    }
}

impl DeviceKernel<Relation> for BytecodeCycle {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let relation = inputs.relation;
        let log_t = relation.dimensions().log_t();
        let log_k = relation.dimensions().log_k();
        let cycles = cx.rows.cycles();
        let local = cycles / cx.workers;
        let layout = Self::shape(relation).plan(local)?;
        if log_t > 32
            || cycles != 1usize << log_t
            || log_k > 32
            || relation.degree() > BYTECODE_MAX_DEGREE
        {
            return Err(Decline::UnsupportedShape("bytecode cycle dimensions"));
        }
        let (width, height) = split(cycles, cx.workers);
        if height == 0 {
            return Err(Decline::BelowMinimumSize);
        }
        let factors = STAGES * (width + height);
        let partials = relation.degree() * ((local / 2).div_ceil(THREADS as usize) + 1);
        let fields = layout.fields() + EXTRA * (local + local / 2) + factors + partials;
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|worker| {
            Hot::bytes(physical.saturating_sub(worker * local).min(local))
                + fields * size_of::<<Scalar as AbiType>::Device>()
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
        let words = witness.program_preprocessing().bytecode.bytecode.len();
        if words != 1usize << inputs.relation.dimensions().log_k() {
            return Err(KernelError::InvariantViolation {
                reason: "bytecode cycle address domain mismatch",
            });
        }
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        trace.ensure_hot(witness)?;
        let layout = Self::shape(inputs.relation)
            .plan(trace.cycles / trace.workers())
            .map_err(|_| KernelError::InvariantViolation {
                reason: "invalid admitted bytecode cycle shape",
            })?;
        CudaBytecodeCycle {
            trace,
            layout,
            degree: inputs.relation.degree(),
        }
        .prepare(inputs)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaBytecodeCycle {
    trace: Arc<ResidentTrace>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    layout: Layout,
    degree: usize,
}

pub(crate) enum CycleRequest {
    Start {
        layout: Layout,
        degree: usize,
        width: usize,
        terms: usize,
        fused: usize,
        entry: Scalar,
        eq: Vec<Scalar>,
        chunks: Arc<[Scalar]>,
    },
    Step {
        pairs: usize,
        bind: Option<Scalar>,
    },
}

impl BytecodeCycleScanner<Scalar> for CudaBytecodeCycle {
    fn start(&self, input: &BytecodeCycleInput<Scalar>) -> Result<(), KernelError<Scalar>> {
        let workers = self.trace.workers();
        let (width, height) = split(self.trace.cycles, workers);
        let terms = input.terms.len();
        #[cfg(feature = "akita")]
        let fused = &input.fused_terms[..];
        #[cfg(not(feature = "akita"))]
        let fused = &[];
        let mut factors = (0..workers)
            .map(|_| Vec::with_capacity((terms + fused.len()) * (width + height)))
            .collect::<Vec<_>>();
        for (point, weight) in input.terms.iter().chain(fused) {
            let eq = TensorEqTable::new_with_scaling(point, *weight);
            for (part, high) in factors.iter_mut().zip(eq.e_out().chunks_exact(height)) {
                part.extend_from_slice(eq.e_in());
                part.extend_from_slice(high);
            }
        }
        let chunks: Arc<[Scalar]> = input.chunk_eqs.iter().flatten().copied().collect();
        let requests = factors
            .into_iter()
            .enumerate()
            .map(|(i, eq)| CycleRequest::Start {
                layout: self.layout,
                degree: self.degree,
                width,
                terms,
                fused: fused.len(),
                entry: if i == 0 { input.entry } else { Scalar::zero() },
                eq,
                chunks: Arc::clone(&chunks),
            });
        let _ = self.trace.bytecode_cycle(requests).map_err(device_error)?;
        Ok(())
    }

    fn step(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<BytecodeCycleStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let pairs = pairs / workers;
        let requests = (0..workers).map(|_| CycleRequest::Step { pairs, bind });
        let shards = self.trace.bytecode_cycle(requests).map_err(round_error)?;
        if pairs == GATHER_PAIRS {
            one_hot::columns(shards, self.layout.shape().bytecode + EXTRA)
                .map(BytecodeCycleStep::Columns)
        } else {
            one_hot::sum(shards, self.degree).map(BytecodeCycleStep::Samples)
        }
        .map_err(round_error)
    }
}

pub(crate) struct CycleTables {
    selectors: Tables,
    shape: Shape,
    coefficients: Buffer,
    bound: Buffer,
    partials: Buffer,
    out: Buffer,
}

impl BytecodeWorker {
    #[expect(unsafe_code, reason = "checked coefficient and one-hot cycle launches")]
    pub fn cycle(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceBuffer<u8>,
        hot: &Hot,
        kernels: &Kernels,
        request: CycleRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let invalid = || CudaError::Contract {
            operation: "bytecode cycle tables",
            violation: Violation::MissingAllocation,
        };
        match request {
            CycleRequest::Start {
                layout,
                degree,
                width,
                terms,
                fused,
                entry,
                eq,
                chunks,
            } => {
                let local = layout.local();
                if layout.shape().instruction != 0
                    || layout.shape().ram != 0
                    || hot.len() > local
                    || hot.len() != rows.len() / size_of::<JoltTraceRow>()
                    || !(1..=BYTECODE_MAX_DEGREE).contains(&degree)
                    || !width.is_power_of_two()
                    || width > local
                    || !local.is_power_of_two()
                    || (fused != 0) != cfg!(feature = "akita")
                    || terms > STAGES
                    || fused > STAGES - terms
                    || eq.len() != (terms + fused) * (width + local / width)
                {
                    return Err(invalid());
                }
                let selectors = Tables::new(stream, layout, &chunks)?;
                let mut coefficients = Buffer::alloc(stream, EXTRA * local)?;
                let eq = upload(stream, &eq)?;
                let len = dimension(local)?;
                // SAFETY: each equality term covers the complete shard. Only
                // live cycles load a fused increment from the resident rows.
                unsafe {
                    self.kernels.bytecode_coefficients.launch(
                        stream,
                        Grid::new(len.div_ceil(THREADS), THREADS),
                        rows,
                        dimension(hot.len())?,
                        len,
                        &eq,
                        width.ilog2(),
                        dimension(terms)?,
                        dimension(fused)?,
                        entry,
                        &mut coefficients,
                    )?;
                }
                let state = CycleTables {
                    selectors,
                    shape: layout.shape(),
                    coefficients,
                    bound: Buffer::alloc(stream, EXTRA * (local / 2))?,
                    partials: Buffer::alloc(
                        stream,
                        degree * (local / 2).div_ceil(THREADS as usize),
                    )?,
                    out: Buffer::alloc(stream, degree)?,
                };
                let _ = self.cycles.insert(id, state);
                Ok(Vec::new())
            }
            CycleRequest::Step { pairs, bind } => {
                let state = self.cycles.get_mut(&id).ok_or_else(invalid)?;
                let ra = &mut state.selectors;
                let step = ra.step(kernels, stream, pairs, bind)?;
                let gather = pairs == GATHER_PAIRS;
                let blocks = dimension(pairs)?.div_ceil(THREADS);
                let degree = dimension(state.out.len())?;
                // SAFETY: step validates the bind and both table strides.
                // Every pair binds all columns and emits one sample per lane.
                unsafe {
                    self.kernels.bytecode_cycle.launch(
                        stream,
                        Grid::new(blocks, THREADS),
                        &hot.pc,
                        dimension(hot.len())?,
                        dimension(state.shape.bytecode)?,
                        dimension(state.shape.bits)?,
                        &ra.branches,
                        &ra.src,
                        &mut ra.dst,
                        dimension(2 * pairs)?,
                        step.width,
                        step.mode,
                        step.r,
                        degree,
                        u32::from(cfg!(feature = "akita")),
                        u32::from(bind.is_some()),
                        u32::from(gather),
                        &state.coefficients,
                        &mut state.bound,
                        &mut state.partials,
                    )?;
                }
                if bind.is_some() {
                    std::mem::swap(&mut state.coefficients, &mut state.bound);
                }
                if gather {
                    let mut columns = ra.download(stream)?;
                    columns.extend(download(stream, &state.coefficients, EXTRA * 2 * pairs)?);
                    let _ = self.cycles.remove(&id);
                    Ok(columns)
                } else {
                    one_hot::reduce(kernels, stream, &state.partials, blocks, &mut state.out)
                }
            }
        }
    }
}
