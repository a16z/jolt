use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Stream, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{
    BytecodeCycleInput, BytecodeCycleScanner, BytecodeCycleStep, Decline,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage6b::bytecode_read_raf::BytecodeReadRafCycle;
use jolt_witness::JoltWitnessPlane;

use crate::abi::{BytecodeKernels, SelectorMode, BYTECODE_MAX_DEGREE};
use crate::bytecode::{extend_factors, split, BytecodeWorker, STAGES};
use crate::hot::{Hot, HotSource};
use crate::one_hot::{
    self, Kernels, Layout, Shape, Tables, BYTECODE_BYTES, GATHER_PAIRS, LAST_ROUND,
};
use crate::prefix::dimension;
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{dense_rows, download, upload, Buffer, THREADS};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct BytecodeCycle;
type Relation = BytecodeReadRafCycle<Scalar>;
const EXTRA: usize = if cfg!(feature = "akita") { 3 } else { 1 };
const FIELD: usize = size_of::<<Scalar as AbiType>::Device>();

impl Layout {
    // Split equality factors fit through the first bind, so never store
    // full-length coefficient columns unless the next round gathers.
    fn coefficient_rows(self) -> usize {
        let budget = BYTECODE_BYTES - self.dense_fields() * FIELD;
        dense_rows(EXTRA, budget).min((self.local() / 2).max(4 * GATHER_PAIRS))
    }

    fn cycle_fields(self, degree: usize, width: usize, height: usize) -> Result<usize, Decline> {
        let rows = self.coefficient_rows();
        if rows <= 2 * GATHER_PAIRS || self.local() / rows > width {
            return Err(Decline::UnsupportedShape("bytecode coefficient depth"));
        }
        let factors = 2 * STAGES * (width + height) + self.local() / rows;
        let partials = degree * ((self.local() / 2).div_ceil(THREADS as usize) + 1);
        Ok(self.fields() + EXTRA * (rows + rows / 2) + factors + partials)
    }
}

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
        let layout = Self::shape(relation).plan(local, EXTRA, BYTECODE_BYTES)?;
        if log_t > 32
            || cycles != 1usize << log_t
            || log_k > 32
            || relation.degree() > BYTECODE_MAX_DEGREE
        {
            return Err(Decline::UnsupportedShape("bytecode cycle dimensions"));
        }
        let (width, height) = split(cycles, cx.workers);
        // Unreachable with at most 8 workers past Shape::plan's decline of a
        // first round that already reaches one_hot::LAST_ROUND; guards
        // extend_factors' chunks_exact.
        if height == 0 {
            return Err(Decline::BelowMinimumSize);
        }
        let fields = layout.cycle_fields(relation.degree(), width, height)?;
        cx.one_hot(HotSource::Addresses, fields * FIELD)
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
            .plan(trace.cycles / trace.workers(), EXTRA, BYTECODE_BYTES)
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
        gather: bool,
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
            extend_factors(&mut factors, point, *weight, self.trace.cycles);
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
        let gather = LAST_ROUND.reached(pairs);
        let requests = (0..workers).map(|_| CycleRequest::Step {
            pairs,
            bind,
            gather,
        });
        let shards = self.trace.bytecode_cycle(requests).map_err(round_error)?;
        if gather {
            one_hot::columns(shards, self.layout.shape().bytecode + EXTRA)
                .map(BytecodeCycleStep::Columns)
        } else {
            one_hot::sum(shards, self.degree).map(BytecodeCycleStep::Samples)
        }
        .map_err(round_error)
    }
}

struct Factors {
    eq: Buffer,
    spare: Buffer,
    weights: Buffer,
    width: usize,
    height: usize,
    terms: usize,
    fused: usize,
    entry: Scalar,
    span: usize,
    cached_inc: bool,
}

impl Factors {
    #[expect(unsafe_code, reason = "checked tensor and weight launches")]
    fn bind(
        &mut self,
        stream: Stream<'_>,
        kernels: &BytecodeKernels<Scalar>,
        common: &Kernels,
        r: Scalar,
    ) -> Result<(), CudaError> {
        let count = self.terms + self.fused;
        let len = count * (self.width / 2 + self.height);
        if self.width < 2 {
            return Err(size_error(self.width, 2));
        }
        if self.span * 2 > self.weights.len() {
            return Err(size_error(self.weights.len(), self.span * 2));
        }
        let factors = count * (self.width + self.height);
        if self.eq.len() < factors {
            return Err(size_error(self.eq.len(), factors));
        }
        if self.spare.len() < len {
            return Err(size_error(self.spare.len(), len));
        }
        // SAFETY: each factor covers the full shard and the two arrays
        // alternate as the low axis halves. The weights double in place.
        unsafe {
            kernels.bytecode_bind_factors.launch(
                stream,
                Grid::new(dimension(len)?.div_ceil(THREADS), THREADS),
                &self.eq,
                dimension(self.width)?,
                dimension(self.height)?,
                dimension(count)?,
                r,
                &mut self.spare,
            )?;
            if self.fused != 0 {
                let n = dimension(self.span)?;
                common.one_hot_double.launch(
                    stream,
                    Grid::new(n.div_ceil(THREADS), THREADS),
                    &mut self.weights,
                    n,
                    r,
                )?;
            }
        }
        std::mem::swap(&mut self.eq, &mut self.spare);
        self.width /= 2;
        self.span *= 2;
        self.entry *= Scalar::one() - r;
        Ok(())
    }
}

fn missing() -> CudaError {
    CudaError::Contract {
        operation: "bytecode cycle tables",
        violation: Violation::MissingAllocation,
    }
}

fn out_of_order() -> CudaError {
    CudaError::Contract {
        operation: "bytecode cycle step",
        violation: Violation::OutOfOrder,
    }
}

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "bytecode cycle dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

pub(crate) struct CycleTables {
    factors: Option<Factors>,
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
        rows: &DeviceRows,
        hot: &Hot,
        kernels: &Kernels,
        request: CycleRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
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
                let dense = layout.coefficient_rows();
                let shape = layout.shape();
                if shape.instruction != 0 {
                    return Err(size_error(shape.instruction, 0));
                }
                if shape.ram != 0 {
                    return Err(size_error(shape.ram, 0));
                }
                if hot.len() > local {
                    return Err(size_error(hot.len(), local));
                }
                if hot.len() != rows.len() {
                    return Err(size_error(rows.len(), hot.len()));
                }
                if !(1..=BYTECODE_MAX_DEGREE).contains(&degree) {
                    return Err(size_error(degree, degree.clamp(1, BYTECODE_MAX_DEGREE)));
                }
                if !width.is_power_of_two() {
                    return Err(size_error(width, width.next_power_of_two()));
                }
                if width > local {
                    return Err(size_error(width, local));
                }
                if dense <= 2 * GATHER_PAIRS {
                    return Err(size_error(dense, 2 * GATHER_PAIRS + 1));
                }
                if local / dense > width {
                    return Err(size_error(local / dense, width));
                }
                if !local.is_power_of_two() {
                    return Err(size_error(local, local.next_power_of_two()));
                }
                if (fused != 0) != cfg!(feature = "akita") {
                    return Err(size_error(fused, usize::from(cfg!(feature = "akita"))));
                }
                if !(1..=STAGES).contains(&terms) {
                    return Err(size_error(terms, terms.clamp(1, STAGES)));
                }
                if fused > STAGES - terms {
                    return Err(size_error(fused, STAGES - terms));
                }
                let factors = (terms + fused) * (width + local / width);
                if eq.len() != factors {
                    return Err(size_error(eq.len(), factors));
                }
                let selectors = Tables::new(stream, layout, &chunks)?;
                let mut weights = Buffer::alloc(stream, local / dense)?;
                weights.copy_in(stream, 0, &[Scalar::one().to_device()])?;
                let state = CycleTables {
                    factors: Some(Factors {
                        eq: upload(stream, &eq)?,
                        spare: Buffer::alloc(stream, eq.len())?,
                        weights,
                        width,
                        height: local / width,
                        terms,
                        fused,
                        entry,
                        span: 1,
                        cached_inc: false,
                    }),
                    selectors,
                    shape,
                    coefficients: Buffer::alloc(stream, EXTRA * dense)?,
                    bound: Buffer::alloc(stream, EXTRA * (dense / 2))?,
                    partials: Buffer::alloc(
                        stream,
                        degree * (local / 2).div_ceil(THREADS as usize),
                    )?,
                    out: Buffer::alloc(stream, degree)?,
                };
                let _ = self.cycles.insert(id, state);
                Ok(Vec::new())
            }
            CycleRequest::Step {
                pairs,
                bind,
                gather,
            } => {
                let state = self.cycles.get_mut(&id).ok_or_else(missing)?;
                let ra = &mut state.selectors;
                let step = ra.step(kernels, stream, pairs, bind)?;
                let blocks = dimension(pairs)?.div_ceil(THREADS);
                let degree = dimension(state.out.len())?;
                let len = 2 * pairs;
                let grid = Grid::new(blocks, THREADS);
                let live = dimension(hot.len())?;
                let cols = dimension(state.shape.bytecode)?;
                let bits = dimension(state.shape.bits)?;
                if let Some(factors) = &mut state.factors {
                    if let Some(r) = bind {
                        factors.bind(stream, &self.kernels, kernels, r)?;
                    }
                    let dense = state.coefficients.len() / EXTRA;
                    let materialize = len == dense;
                    if gather {
                        return Err(out_of_order());
                    }
                    if factors.width * factors.height != len {
                        return Err(size_error(factors.width * factors.height, len));
                    }
                    // Until selector materialization both dense buffers are idle.
                    // Cache the 4*dense increments in dst, then 2*dense in src,
                    // so the final pass can read src while filling dst.
                    let reverse = len == 2 * dense && step.mode == SelectorMode::Lazy as u32;
                    let (src, dst) = if reverse {
                        (&ra.dst, &mut ra.src)
                    } else {
                        (&ra.src, &mut ra.dst)
                    };
                    let cache = factors.fused > 0
                        && step.mode == SelectorMode::Lazy as u32
                        && (reverse || len == 4 * dense)
                        && len <= dst.len();
                    if factors.cached_inc {
                        if src.len() < 2 * len {
                            return Err(size_error(src.len(), 2 * len));
                        }
                        if step.mode == SelectorMode::Dense as u32 || !(reverse || materialize) {
                            return Err(out_of_order());
                        }
                    }
                    let writes = u32::from(materialize)
                        | (u32::from(cache) << 1)
                        | (u32::from(factors.cached_inc) << 2);
                    // SAFETY: Tables::step checks both selector strides. Only
                    // live rows supply increments. Factors cover len rows with
                    // span weights apiece. Cache writes and selector writes
                    // are mutually exclusive. Both cache bounds were checked.
                    unsafe {
                        self.kernels.bytecode_factored.launch(
                            stream,
                            grid,
                            &hot.pc,
                            live,
                            cols,
                            bits,
                            &ra.branches,
                            src,
                            dst,
                            dimension(len)?,
                            step.width,
                            step.mode,
                            step.r,
                            degree,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            &factors.eq,
                            factors.width.ilog2(),
                            dimension(factors.terms)?,
                            dimension(factors.fused)?,
                            factors.entry,
                            &factors.weights,
                            dimension(factors.span)?,
                            writes,
                            &mut state.coefficients,
                            &mut state.partials,
                        )?;
                    }
                    factors.cached_inc = cache;
                    if materialize {
                        state.factors = None;
                    }
                } else {
                    // SAFETY: step checked the selector strides. The dense
                    // columns halve into the alternate buffer on every bind.
                    unsafe {
                        self.kernels.bytecode_cycle.launch(
                            stream,
                            grid,
                            &hot.pc,
                            live,
                            cols,
                            bits,
                            &ra.branches,
                            &ra.src,
                            &mut ra.dst,
                            dimension(len)?,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ra::{CudaInstructionRa, CudaRamRaVirtualization};

    /// A 2^28-cycle shard's stage 6b cycle tables, hot cache and retained
    /// trace rows must leave 3 GiB of a 32 GiB device for the context and
    /// the buffers no plan counts.
    #[test]
    fn full_shard_cycle_tables_fit_alongside_the_hot_cache() -> Result<(), Decline> {
        let log_t = 28;
        let local = 1 << log_t;
        let bits = if cfg!(feature = "akita") { 4 } else { 8 };
        let shape = |instruction, bytecode, ram| Shape {
            instruction,
            bytecode,
            ram,
            bits,
        };
        let all = shape(128 / bits, 16 / bits, 16 / bits);
        let (width, height) = split(local, 1);
        let cycle = shape(0, all.bytecode, 0).plan(local, EXTRA, BYTECODE_BYTES)?;
        let fields = cycle.cycle_fields(BYTECODE_MAX_DEGREE, width, height)?
            + crate::booleanity::cycle_fields(all, log_t, 1)?
            + crate::ra::cycle_fields::<CudaInstructionRa>(shape(all.instruction, 0, 0), log_t, 1)?
            + crate::ra::cycle_fields::<CudaRamRaVirtualization>(shape(0, 0, all.ram), log_t, 1)?;
        let cache = HotSource::Both.cache_bytes(local, false, false);
        let retained = DeviceRows::bytes(local, 1 << (all.bytecode * bits));
        assert!(fields * FIELD + cache + retained <= 29 << 30);
        Ok(())
    }
}
