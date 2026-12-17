use std::sync::Arc;

use jolt_cuda::{AbiType, CudaError, Violation};
use jolt_kernels::__device::{DeviceRamReadWrite, RamAddressBind, RamReadWriteScanner};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_verifier::stages::stage2::ram_read_write_checking::RamReadWriteChecking;
use jolt_witness::JoltWitnessPlane;

use crate::abi::RamCell;
use crate::output::Output;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{combine, round_error, RoundPlan, RoundScratch, TERMS, THREADS};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext, TracePlan};
use crate::{CudaConfig, Scalar};

mod worker;
pub(crate) use worker::RamWorker;

pub(crate) struct RamRw;
type Relation = RamReadWriteChecking<Scalar>;
type DeviceKernelImpl = DeviceRamReadWrite<Scalar, CudaRamReadWrite>;

const INC_WINDOW: usize = 16;

fn increment_capacity(cycles: usize) -> usize {
    (cycles / INC_WINDOW).max(INC_WINDOW)
}

impl RamRw {
    fn plan_sparse(
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
        counts: &[usize],
    ) -> Result<Plan, Decline> {
        let relation = inputs.relation;
        let log_t = relation.dimensions().log_t();
        let log_k = relation.ram_log_k();
        let ranges = relation.write_protected_word_intervals().len();
        // Cell indexing, the hash scratch (three words per entry) and
        // dense address triples all use u32 offsets.
        if !DeviceKernelImpl::supports(relation)
            || log_t > 30
            || log_k > 30
            || ranges > u32::MAX as usize / 2
            || cx.rows.cycles() != 1usize << log_t
        {
            return Err(Decline::UnsupportedShape("RAM read-write geometry"));
        }
        let workers = cx.workers;
        let local = cx.rows.cycles() / workers;
        if local < 2 || 1usize << (log_t / 2) < workers {
            return Err(Decline::BelowMinimumSize);
        }
        let words = 1usize << log_k;
        let physical = cx.rows.physical_cycles();
        let field = size_of::<<Scalar as AbiType>::Device>();
        // Product has reserved its factor buffers but only allocates the
        // round scratch after RAM read/write preparation.
        let fold = cx.stage2_fold_fields();
        let product = if fold > 0 && !cfg!(feature = "field-inline") {
            RoundScratch::fields(log_t, workers)
        } else {
            0
        };
        cx.trace_with(|i| {
            let live = physical.saturating_sub(i * local).min(local);
            // At the worker boundary each shard contributes at most one
            // cell per word. Release all shards before assembling that row set.
            let gathered = if i == 0 && workers > 1 {
                physical.min(workers * words)
            } else {
                0
            };
            let cells = counts.get(i).copied().unwrap_or(live).max(gathered);
            let inc = increment_capacity(local).max(workers);
            let sparse = cells * (2 * size_of::<RamCell>() + 3 * size_of::<u32>() + 4 * field)
                + 2 * inc * field;
            let partials = TERMS * cells.max(1).div_ceil(THREADS as usize);
            let cycles = RoundScratch::fields(log_t, workers) + partials;
            let address = if i == 0 {
                // The output tables can still be live when this worker
                // gathers the shards and allocates its dense address buffers.
                let dense = 3 * (words + words / 2) + 2 * words.div_ceil(2 * THREADS as usize) + 2;
                words + dense + Output::retained_fields(log_k)
            } else {
                0
            };
            sparse
                + (cycles + address + fold + product) * field
                + (live + 2) * size_of::<u32>()
                + 2 * ranges * size_of::<u64>()
        })
    }
}

impl DeviceKernel<Relation> for RamRw {
    fn admit(
        &self,
        config: &CudaConfig,
        runtime: &Runtime,
        session: &ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<TracePlan, KernelError<Scalar>> {
        // Before upload the only bound is one event per physical row.
        // A preceding scan lets us price the actual sparse support instead.
        if let (Some(trace), Some(rows)) = (
            session
                .state::<Arc<ResidentTrace>>()
                .filter(|t| t.uploaded()),
            witness.random_access(),
        ) {
            trace.check_domain(runtime, rows.cycles())?;
            let counts = trace.count_ram().map_err(device_error)?;
            config.admit_trace(runtime, session, witness, |cx| {
                Self::plan_sparse(cx, inputs, counts)
            })
        } else {
            config.admit_trace(runtime, session, witness, |cx| self.plan(cx, inputs))
        }
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        Self::plan_sparse(cx, inputs, &[])
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let lowest = witness
            .program_preprocessing()
            .memory_layout
            .get_lowest_address();
        let params = Params {
            gamma: inputs.challenges.gamma,
            words: 1 << inputs.relation.ram_log_k(),
            intervals: inputs
                .relation
                .write_protected_word_intervals()
                .iter()
                .flat_map(|&(lo, hi)| [lo as u64, hi as u64])
                .collect(),
        };
        DeviceKernelImpl::prepare(session, witness, inputs.relation, |session, eq, image| {
            let trace = ResidentTrace::acquire(runtime, session, plan)?;
            let workers = trace.workers();
            let plans = RoundPlan::through(eq, workers, 1).map_err(device_error)?;
            let counts = trace.count_ram().map_err(device_error)?;
            let mut image = Some(image);
            let requests =
                plans
                    .into_iter()
                    .zip(counts)
                    .map(|(plan, &capacity)| RamRequest::Start {
                        params: params.clone(),
                        plan,
                        source: Source::Trace {
                            lowest,
                            capacity,
                            cycles: trace.cycles / workers,
                            image: image.take(),
                        },
                    });
            let image = trace.start_ram(requests, params.words)?;
            Ok((CudaRamReadWrite { trace, params }, image))
        })
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Params {
    gamma: Scalar,
    words: usize,
    intervals: Arc<[u64]>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaRamReadWrite {
    trace: Arc<ResidentTrace>,
    params: Params,
}

pub(crate) struct ShardRow {
    keys: Vec<RamCell>,
    values: Vec<Scalar>,
    inc: Scalar,
}

pub(crate) enum Source {
    Trace {
        lowest: u64,
        capacity: usize,
        cycles: usize,
        image: Option<Vec<Scalar>>,
    },
    Shards(Vec<ShardRow>),
}

pub(crate) enum RamRequest {
    Count,
    Start {
        params: Params,
        plan: RoundPlan,
        source: Source,
    },
    Cycle {
        bind: Option<Scalar>,
        need_one: bool,
    },
    Address(RamAddressBind<Scalar>),
}

impl CudaRamReadWrite {
    fn first<const N: usize>(
        &self,
        request: RamRequest,
    ) -> Result<[Scalar; N], SumcheckKernelError<Scalar>> {
        self.trace
            .ram_first(request)
            .map_err(round_error)?
            .try_into()
            .map_err(|_: Vec<Scalar>| SumcheckKernelError::InvariantViolation {
                reason: "wrong RAM round result length",
            })
    }
}

impl RamReadWriteScanner<Scalar> for CudaRamReadWrite {
    fn cycle(
        &self,
        bind: Option<Scalar>,
        gruen: &GruenSplitEqPolynomial<Scalar>,
        need_one: bool,
    ) -> Result<[Scalar; 3], SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        let rounds = gruen.remaining_rounds();
        let shared = workers.ilog2() as usize;
        if rounds > shared {
            let scans = (0..workers).map(|_| RamRequest::Cycle { bind, need_one });
            return combine(self.trace.ram(scans).map_err(round_error)?).map_err(round_error);
        }
        let bind = if rounds == shared {
            let r = bind.ok_or(SumcheckKernelError::InvariantViolation {
                reason: "missing RAM worker-boundary bind",
            })?;
            let rows = self.trace.gather_ram(r).map_err(round_error)?;
            let plan = RoundPlan::through(gruen, 1, 1)
                .map_err(round_error)?
                .pop()
                .ok_or_else(|| {
                    round_error(CudaError::Contract {
                        operation: "RAM worker-boundary equality",
                        violation: Violation::MissingAllocation,
                    })
                })?;
            let _ = self.first::<0>(RamRequest::Start {
                params: self.params.clone(),
                plan,
                source: Source::Shards(rows),
            })?;
            None
        } else {
            bind
        };
        self.first(RamRequest::Cycle { bind, need_one })
    }

    fn address(
        &self,
        bind: RamAddressBind<Scalar>,
    ) -> Result<[Scalar; 2], SumcheckKernelError<Scalar>> {
        self.first(RamRequest::Address(bind))
    }

    fn finish(
        &self,
        bind: RamAddressBind<Scalar>,
    ) -> Result<[Scalar; 4], SumcheckKernelError<Scalar>> {
        self.first(RamRequest::Address(bind))
    }
}
