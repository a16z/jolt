use std::collections::HashMap;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::committed_openings;
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_claims::protocols::jolt::{JoltCommittedPolynomial, JoltPolynomialId};
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{
    BooleanityCycleScan, BooleanityCycleScanner, OneHotScanner, OptimizedBooleanityAddress,
    OptimizedBooleanityCycle, OptimizedHammingWeightClaimReduction,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{split_eq_vars, TensorEqTable};
use jolt_verifier::stages::stage6a::booleanity::BooleanityAddressPhase;
use jolt_verifier::stages::stage6b::booleanity::Booleanity;
use jolt_verifier::stages::stage7::hamming_weight_claim_reduction::HammingWeightClaimReduction;
use jolt_witness::JoltWitnessPlane;

use crate::abi::{BooleanityKernels, SelectorMode};
use crate::hot::{Hot, HotSource};
use crate::lookup::Lookup;
use crate::one_hot::{
    self, Kernels as OneHot, Layout, Shape, Tables, BOOLEANITY_BYTES, GATHER_PAIRS,
};
use crate::prefix::{dimension, MIN_CYCLES};
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{
    combine_endpoints, download, upload, Buffer, RoundPlan, RoundScratch, BUCKET_SLOTS, TERMS,
    THREADS,
};
use crate::slot::{device_error, round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct BooleanityAddress;
pub(crate) struct BooleanityCycle;
pub(crate) struct CudaHamming;
type Hamming = HammingWeightClaimReduction<Scalar>;
type Cycle = Booleanity<Scalar>;
type Relation = BooleanityAddressPhase<Scalar>;
const FIELD: usize = size_of::<<Scalar as AbiType>::Device>();

#[derive(Clone, Copy)]
struct Histogram {
    buckets: usize,
    stripes: usize,
}

impl From<BooleanityDimensions> for Shape {
    fn from(dims: BooleanityDimensions) -> Self {
        Self::ra(dims.layout, dims.log_k_chunk)
    }
}

impl Shape {
    fn ra(layout: JoltRaPolynomialLayout, bits: usize) -> Self {
        Self {
            instruction: layout.instruction(),
            bytecode: layout.bytecode(),
            ram: layout.ram(),
            bits,
        }
    }
}

impl Histogram {
    fn new(shape: Shape, live: usize) -> Result<Self, CudaError> {
        shape.check()?;
        let buckets = shape.columns() << shape.bits;
        Ok(Self {
            buckets,
            stripes: live.div_ceil(128).clamp(1, 128).next_power_of_two(),
        })
    }

    fn plan(cx: PlanContext, log_t: usize, shape: Shape) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        if log_t > 31 || cycles != 1usize << log_t {
            return Err(Decline::UnsupportedShape("one-hot trace domain"));
        }
        let local = cycles / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let high = 1usize << split_eq_vars(log_t).0;
        // Unreachable past MIN_CYCLES with at most 8 workers; guards masses' chunks_exact.
        if high < cx.workers {
            return Err(Decline::BelowMinimumSize);
        }
        let physical = cx.rows.physical_cycles();
        let hist = Histogram::new(shape, local.min(physical))
            .map_err(|_| Decline::UnsupportedShape("one-hot chunk dimensions"))?;
        let fields = cycles / high + high / cx.workers + hist.buckets;
        cx.one_hot(
            HotSource::Both,
            fields * FIELD + hist.slots() * size_of::<u64>(),
        )
    }

    fn slots(self) -> usize {
        self.buckets * self.stripes * BUCKET_SLOTS
    }
}

impl DeviceKernel<Relation> for BooleanityAddress {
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
        let dims = inputs.relation.dimensions();
        Histogram::plan(cx, dims.log_t, Shape::from(dims))
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        OptimizedBooleanityAddress::with_scanner(CudaHistogram { trace }, witness, inputs)
    }
}

impl DeviceKernel<Hamming> for CudaHamming {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Hamming>,
    ) -> Result<Plan, Decline> {
        let dims = inputs.relation.dimensions();
        Histogram::plan(
            cx,
            inputs.relation.r_cycle().len(),
            Shape::ra(dims.layout, dims.log_k_chunk),
        )
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Hamming>,
    ) -> Kernel<Hamming> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        OptimizedHammingWeightClaimReduction::with_scanner(
            CudaHistogram { trace },
            session,
            witness,
            inputs,
        )
    }
}

struct CudaHistogram {
    trace: Arc<ResidentTrace>,
}

pub(crate) enum BooleanityRequest {
    Address {
        shape: Shape,
        weights: Vec<Scalar>,
        width: usize,
    },
    Start {
        tables: Arc<[Scalar]>,
        gamma: Arc<[Scalar]>,
        layout: Layout,
        pairs: usize,
        plan: RoundPlan,
    },
    Round(CycleRound),
}

pub(crate) struct CycleRound {
    pairs: usize,
    bind: Option<Scalar>,
    need_one: bool,
    gather: bool,
}

impl OneHotScanner<Scalar> for CudaHistogram {
    fn masses(
        self,
        witness: &dyn JoltWitnessPlane<Scalar>,
        point: &[Scalar],
        layout: JoltRaPolynomialLayout,
        chunk_bits: usize,
    ) -> Result<Vec<Vec<Scalar>>, KernelError<Scalar>> {
        // The number of digits fixes the significance of each column. Even
        // omitting a valid trailing column would change the selector shifts.
        let is_ra = |id: &JoltCommittedPolynomial| {
            matches!(
                id,
                JoltCommittedPolynomial::InstructionRa(_)
                    | JoltCommittedPolynomial::BytecodeRa(_)
                    | JoltCommittedPolynomial::RamRa(_)
            )
        };
        let expected = committed_openings::proof_commitment_order(layout);
        if witness
            .committed_order()?
            .into_iter()
            .filter(is_ra)
            .ne(expected.into_iter().filter(is_ra))
        {
            return Err(KernelError::InvariantViolation {
                reason: "one-hot histogram layout disagrees with the witness",
            });
        }
        for id in layout.committed_polynomials() {
            if witness.shape(JoltPolynomialId::Committed(id))?.log_rows != point.len() + chunk_bits
            {
                return Err(KernelError::InvariantViolation {
                    reason: "one-hot histogram dimensions disagree with the witness",
                });
            }
        }
        let _ = self.trace.ensure_lookup().map_err(device_error)?;
        self.trace.ensure_hot(witness)?;
        let eq = TensorEqTable::new(point);
        let height = eq.e_out().len() / self.trace.workers();
        let requests = eq
            .e_out()
            .chunks_exact(height)
            .map(|outer| BooleanityRequest::Address {
                shape: Shape::ra(layout, chunk_bits),
                width: eq.e_in().len(),
                weights: [eq.e_in(), outer].concat(),
            });
        let k = 1 << chunk_bits;
        let shards = self.trace.booleanity(requests).map_err(device_error)?;
        let masses = one_hot::sum(shards, layout.total() * k).map_err(device_error)?;
        Ok(masses.chunks_exact(k).map(<[_]>::to_vec).collect())
    }
}

impl BooleanityKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed kernel module")]
    fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/booleanity.fatbin"));
        // SAFETY: booleanity.cu includes the generated BooleanityKernels ABI for both fields.
        unsafe { Module::load(context, IMAGE) }
    }

    #[expect(unsafe_code, reason = "typed launches over checked dimensions")]
    fn address(
        &self,
        context: &Context,
        hot: &Hot,
        lookup: &Lookup,
        shape: Shape,
        weights: &[Scalar],
        width: usize,
    ) -> Result<Vec<Scalar>, CudaError> {
        let live = hot.len();
        let size_error = |from, to| CudaError::Contract {
            operation: "one-hot histogram dimensions",
            violation: Violation::LengthMismatch { from, to },
        };
        let hist = Histogram::new(shape, live)?;
        if hot.ram.len() != live {
            return Err(size_error(hot.ram.len(), live));
        }
        if lookup.bits.len() != 2 * live {
            return Err(size_error(lookup.bits.len(), 2 * live));
        }
        if !width.is_power_of_two() {
            return Err(size_error(width, width.next_power_of_two()));
        }
        if width.ilog2() >= 32 {
            return Err(CudaError::Contract {
                operation: "one-hot histogram equality width",
                violation: Violation::LaunchDimension { len: width },
            });
        }
        let needed = width + live.div_ceil(width);
        if weights.len() < needed {
            return Err(size_error(weights.len(), needed));
        }
        if live == 0 {
            return Ok(vec![Scalar::zero(); hist.buckets]);
        }
        let stream = context.stream(Lane::Compute);
        let eq = upload(stream, weights)?;
        let mut sums = DeviceBuffer::alloc(stream, hist.slots())?;
        let mut out = Buffer::alloc(stream, hist.buckets)?;
        let grid = |len: u32| Grid::new(len.div_ceil(THREADS), THREADS);
        let live = dimension(live)?;
        let stripes = dimension(hist.stripes)?;
        let buckets = dimension(hist.buckets)?;
        let slots = dimension(hist.slots())?;
        // SAFETY: the columns and split equality table cover every physical
        // row. Histogram bounds the shifts and allocates all striped limbs.
        // Eight passes cap the shared bins at 8 * THREADS contributions.
        unsafe {
            self.booleanity_clear
                .launch(stream, grid(slots), slots, &mut sums)?;
            self.booleanity_scatter.launch(
                stream,
                grid(if live < 1 << 19 {
                    live
                } else {
                    live.div_ceil(8)
                }),
                &lookup.bits,
                &hot.pc,
                &hot.ram,
                live,
                dimension(shape.instruction)?,
                dimension(shape.bytecode)?,
                dimension(shape.ram)?,
                dimension(shape.bits)?,
                &eq,
                width.ilog2(),
                stripes,
                &mut sums,
            )?;
            self.booleanity_reduce.launch(
                stream,
                grid(buckets),
                &sums,
                buckets,
                stripes,
                &mut out,
            )?;
        }
        download(stream, &out, hist.buckets)
    }
}

pub(crate) fn cycle_fields(shape: Shape, log_t: usize, workers: usize) -> Result<usize, Decline> {
    let layout = shape.plan((1usize << log_t) / workers, 0, BOOLEANITY_BYTES)?;
    Ok(layout.fields() + layout.shape().columns() + RoundScratch::fields(log_t, workers))
}

impl DeviceKernel<Cycle> for BooleanityCycle {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Cycle>,
    ) -> Result<Plan, Decline> {
        let dims = inputs.relation.dimensions();
        let cycles = cx.rows.cycles();
        if dims.log_t > 31 || cycles != 1usize << dims.log_t {
            return Err(Decline::UnsupportedShape("booleanity cycle domain"));
        }
        let local = cycles / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let fields = cycle_fields(Shape::from(dims), dims.log_t, cx.workers)?;
        cx.one_hot(HotSource::Both, fields * FIELD)
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Cycle>,
    ) -> Kernel<Cycle> {
        let shape = Shape::from(inputs.relation.dimensions());
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        let local = trace.cycles / trace.workers();
        let layout = shape.plan(local, 0, BOOLEANITY_BYTES).map_err(|_| {
            KernelError::InvariantViolation {
                reason: "unsupported booleanity cycle shape after admission",
            }
        })?;
        OptimizedBooleanityCycle::with_scanner(witness, inputs, |tables, gamma, eq| {
            let _ = trace.ensure_lookup().map_err(device_error)?;
            trace.ensure_hot(witness)?;
            let tables: Arc<[Scalar]> = tables.into_iter().flatten().collect();
            let gamma: Arc<[Scalar]> = gamma.into();
            let plans =
                RoundPlan::through(eq, trace.workers(), GATHER_PAIRS).map_err(device_error)?;
            let requests = plans.into_iter().map(|plan| BooleanityRequest::Start {
                layout,
                plan,
                pairs: local / 2,
                tables: Arc::clone(&tables),
                gamma: Arc::clone(&gamma),
            });
            let _ = trace.booleanity(requests).map_err(device_error)?;
            Ok(CudaBooleanityCycle {
                trace,
                columns: shape.columns(),
            })
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaBooleanityCycle {
    trace: Arc<ResidentTrace>,
    columns: usize,
}

impl BooleanityCycleScanner<Scalar> for CudaBooleanityCycle {
    fn scan(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
        need_one: bool,
    ) -> Result<BooleanityCycleScan<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let pairs = pairs / workers;
        let gather = pairs == GATHER_PAIRS;
        let requests = (0..workers).map(|_| {
            BooleanityRequest::Round(CycleRound {
                pairs,
                bind,
                need_one,
                gather,
            })
        });
        let shards = self.trace.booleanity(requests).map_err(round_error)?;
        if gather {
            Ok(BooleanityCycleScan::Columns(
                one_hot::columns(shards, self.columns).map_err(round_error)?,
            ))
        } else {
            let (terms, one) = combine_endpoints(shards, need_one).map_err(round_error)?;
            Ok(BooleanityCycleScan::Samples(terms, one))
        }
    }
}

pub(crate) struct BooleanityWorker {
    kernels: BooleanityKernels<Scalar>,
    cycles: HashMap<u64, CycleState>,
}

struct CycleState {
    scratch: RoundScratch,
    tables: Tables,
    gamma: Buffer,
    active: u32,
    shape: Shape,
}

impl BooleanityWorker {
    pub fn load(context: &Context) -> Result<Self, CudaError> {
        Ok(Self {
            kernels: BooleanityKernels::load(context)?,
            cycles: HashMap::new(),
        })
    }

    pub fn release(&mut self, id: u64) {
        let _ = self.cycles.remove(&id);
    }

    pub fn handle(
        &mut self,
        context: &Context,
        id: u64,
        common: &OneHot,
        hot: &Hot,
        lookup: &Lookup,
        request: BooleanityRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            BooleanityRequest::Address {
                shape,
                weights,
                width,
            } => self
                .kernels
                .address(context, hot, lookup, shape, &weights, width),
            BooleanityRequest::Start {
                tables,
                gamma,
                layout,
                pairs,
                plan,
            } => {
                let shape = layout.shape();
                let size_error = |from, to| CudaError::Contract {
                    operation: "booleanity cycle dimensions",
                    violation: Violation::LengthMismatch { from, to },
                };
                for (from, to) in [
                    (gamma.len(), shape.columns()),
                    (hot.ram.len(), hot.len()),
                    (lookup.bits.len(), 2 * hot.len()),
                ] {
                    if from != to {
                        return Err(size_error(from, to));
                    }
                }
                if hot.len() > 2 * pairs {
                    return Err(size_error(hot.len(), 2 * pairs));
                }
                let state = CycleState {
                    shape,
                    scratch: RoundScratch::new(stream, plan, pairs)?,
                    tables: Tables::new(stream, layout, &tables)?,
                    gamma: upload(stream, &gamma)?,
                    active: dimension(gamma.iter().take_while(|v| !v.is_zero()).count())?,
                };
                let _ = self.cycles.insert(id, state);
                Ok(Vec::new())
            }
            BooleanityRequest::Round(round) => {
                let state = self.cycles.get_mut(&id).ok_or(CudaError::Contract {
                    operation: "booleanity cycle round",
                    violation: Violation::MissingAllocation,
                })?;
                let gather = round.gather;
                let result = state.round(stream, &self.kernels, common, hot, lookup, round)?;
                if gather {
                    self.release(id);
                }
                Ok(result)
            }
        }
    }
}

impl CycleState {
    #[expect(
        unsafe_code,
        reason = "typed launch over checked selector and equality dimensions"
    )]
    fn round(
        &mut self,
        stream: Stream<'_>,
        kernels: &BooleanityKernels<Scalar>,
        common: &OneHot,
        hot: &Hot,
        lookup: &Lookup,
        round: CycleRound,
    ) -> Result<Vec<Scalar>, CudaError> {
        let CycleRound {
            pairs,
            bind,
            need_one,
            gather,
        } = round;
        let level = self.scratch.next(pairs, bind.is_some())?;
        let step = self.tables.step(common, stream, pairs, bind)?;
        let (blocks, threads) = step.grid(pairs)?;
        let shape = self.shape;
        const SQUARES: usize = 32 * 256;
        let mode = if self.tables.can_tabulate_pairs(SQUARES + 32 * 16) {
            // SAFETY: The first 32 tables have 16 entries and a matching
            // gamma power each. dst holds all squares and endpoint terms.
            unsafe {
                kernels.booleanity_squares.launch(
                    stream,
                    Grid::new(dimension(SQUARES)?.div_ceil(THREADS), THREADS),
                    &self.tables.branches,
                    &self.gamma,
                    &mut self.tables.dst,
                )?;
            }
            SelectorMode::Pairs as u32
        } else {
            step.mode
        };
        // SAFETY: Start checked physical column lengths and gamma. The
        // selector step fixes the disjoint buffers and row count. The
        // matching scratch level covers these pairs and all three partials.
        // Tiled reads start at the 16-byte aligned lookup allocation base.
        unsafe {
            if step.tiled() {
                kernels.booleanity_tile.launch(
                    stream,
                    Grid::new(blocks, threads),
                    &lookup.bits,
                    &hot.pc,
                    &hot.ram,
                    dimension(hot.len())?,
                    dimension(shape.bytecode)?,
                    dimension(shape.ram)?,
                    &self.tables.branches,
                    &mut self.tables.dst,
                    dimension(pairs)?,
                    step.width,
                    mode,
                    &self.gamma,
                    self.active,
                    u32::from(need_one),
                    &self.scratch.weights,
                    level.log_width,
                    level.inner,
                    level.outer,
                    &mut self.scratch.partials,
                )?;
            } else {
                kernels.booleanity_cycle.launch(
                    stream,
                    Grid::new(blocks, threads),
                    &lookup.bits,
                    &hot.pc,
                    &hot.ram,
                    dimension(hot.len())?,
                    dimension(shape.instruction)?,
                    dimension(shape.bytecode)?,
                    dimension(shape.ram)?,
                    dimension(shape.bits)?,
                    &self.tables.branches,
                    &self.tables.src,
                    &mut self.tables.dst,
                    dimension(pairs)?,
                    step.width,
                    mode,
                    step.r,
                    &self.gamma,
                    self.active,
                    u32::from(need_one),
                    &self.scratch.weights,
                    level.log_width,
                    level.inner,
                    level.outer,
                    &mut self.scratch.partials,
                )?;
            }
        }
        if gather {
            self.tables.download(stream)
        } else {
            let mut terms = one_hot::reduce(
                common,
                stream,
                &self.scratch.partials,
                blocks,
                &mut self.scratch.out,
            )?;
            terms.truncate(if need_one { TERMS } else { TERMS - 1 });
            Ok(terms)
        }
    }
}
