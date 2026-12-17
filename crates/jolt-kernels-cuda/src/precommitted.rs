use std::any::TypeId;
use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Lane, Violation};
use jolt_kernels::__device::{PrecommittedCycle, PrecommittedScanner, PrecommittedStep};
use jolt_kernels::precommitted_reduction::{AddressReductionKernel, CycleReductionKernel};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_witness::JoltWitnessPlane;

use crate::abi::BytecodeKernels;
use crate::bytecode::ProductTables;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{round_error, Buffer, HOST_PAIRS};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext, TraceUse};
use crate::Scalar;

type Device = <Scalar as AbiType>::Device;

pub(crate) struct PrecommittedCycleSlot;
pub(crate) struct PrecommittedAddressSlot;

fn plan(cx: PlanContext, vars: usize) -> Result<Plan, Decline> {
    if vars == 0 {
        return Err(Decline::BelowMinimumSize);
    }
    // ProductTables indexes both packed columns with u32 offsets.
    if vars > 30 {
        return Err(Decline::UnsupportedShape("precommitted table offsets"));
    }
    let words = 1usize << vars;
    let fields = 2 * words + ProductTables::scratch(words, 1);
    cx.plan(TraceUse::AddressOnly, |i| {
        if i == 0 {
            fields * size_of::<Device>()
        } else {
            0
        }
    })
}

impl<R> DeviceKernel<R> for PrecommittedCycleSlot
where
    R: PrecommittedCycle<Scalar> + 'static,
    CycleReductionKernel<Scalar, R>: SumcheckKernel<Scalar, Relation = R>,
{
    fn plan(&self, cx: PlanContext, inputs: &ProverInputs<'_, Scalar, R>) -> Result<Plan, Decline> {
        let schedule = inputs.relation.schedule();
        if schedule.cycle_phase_rounds().is_empty() {
            return Err(Decline::BelowMinimumSize);
        }
        plan(cx, schedule.poly_opening_round_permutation_be().len())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, R>,
    ) -> Kernel<R> {
        CudaPrecommitted {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            kind: TypeId::of::<R>(),
        }
        .cycle(witness, inputs.relation)
    }
}

impl<R> DeviceKernel<R> for PrecommittedAddressSlot
where
    R: ConcreteSumcheck<Scalar> + 'static,
    AddressReductionKernel<Scalar, R>: SumcheckKernel<Scalar, Relation = R>,
{
    fn plan(&self, cx: PlanContext, inputs: &ProverInputs<'_, Scalar, R>) -> Result<Plan, Decline> {
        let vars = inputs
            .relation
            .round_degrees()
            .into_iter()
            .filter(|&degree| degree != 0)
            .count();
        plan(cx, vars)
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, R>,
    ) -> Kernel<R> {
        CudaPrecommitted {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            kind: TypeId::of::<R>(),
        }
        .address(session, inputs.relation)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaPrecommitted {
    trace: Arc<ResidentTrace>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    kind: TypeId,
}

pub(crate) enum PrecommittedRequest {
    Start {
        kind: TypeId,
        columns: Vec<Device>,
        retain: bool,
    },
    Bind {
        kind: TypeId,
        pairs: usize,
        challenge: Scalar,
        handoff: bool,
    },
}

impl PrecommittedScanner<Scalar> for CudaPrecommitted {
    const HOST_PAIRS: usize = HOST_PAIRS;

    fn start(
        &self,
        value: &[Scalar],
        eq: &[Scalar],
        retain: bool,
    ) -> Result<[Scalar; 2], KernelError<Scalar>> {
        if value.len() != eq.len() {
            return Err(KernelError::InvariantViolation {
                reason: "precommitted column length mismatch",
            });
        }
        let columns = value
            .iter()
            .chain(eq)
            .copied()
            .map(AbiType::to_device)
            .collect();
        self.trace
            .precommitted(PrecommittedRequest::Start {
                kind: self.kind,
                columns,
                retain,
            })
            .map_err(device_error)?
            .try_into()
            .map_err(|_| KernelError::InvariantViolation {
                reason: "precommitted sample count",
            })
    }

    fn bind(
        &self,
        challenge: Scalar,
        pairs: usize,
        handoff: bool,
    ) -> Result<PrecommittedStep<Scalar>, SumcheckKernelError<Scalar>> {
        let reply = self
            .trace
            .precommitted(PrecommittedRequest::Bind {
                kind: self.kind,
                pairs,
                challenge,
                handoff,
            })
            .map_err(round_error)?;
        let invalid = SumcheckKernelError::InvariantViolation {
            reason: "precommitted bind reply shape",
        };
        match reply.as_slice() {
            [a, b] if !handoff => Ok(PrecommittedStep::Samples([*a, *b])),
            [a, b, columns @ ..] if handoff && columns.len() == 4 * pairs => {
                let (value, eq) = columns.split_at(2 * pairs);
                Ok(PrecommittedStep::Handoff {
                    samples: [*a, *b],
                    value: value.to_vec(),
                    eq: eq.to_vec(),
                })
            }
            _ => Err(invalid),
        }
    }
}

#[derive(Default)]
pub(crate) struct PrecommittedWorker {
    // All four reductions may be live in the same proof and batch.
    tables: HashMap<(u64, TypeId), ProductTables>,
}

impl PrecommittedWorker {
    pub fn release(&mut self, id: u64) {
        self.tables.retain(|&(proof, _), _| proof != id);
    }

    pub fn handle(
        &mut self,
        context: &Context,
        id: u64,
        kernels: &BytecodeKernels<Scalar>,
        request: PrecommittedRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            PrecommittedRequest::Start {
                kind,
                columns,
                retain,
            } => {
                let words = columns.len() / 2;
                let mut src = Buffer::alloc(stream, columns.len())?;
                src.copy_in(stream, 0, &columns)?;
                let mut tables = ProductTables::new(stream, src, words, 1)?;
                let samples = tables.sample(kernels, stream, words / 2, None)?;
                if retain {
                    let _ = self.tables.insert((id, kind), tables);
                }
                Ok(samples)
            }
            PrecommittedRequest::Bind {
                kind,
                pairs,
                challenge,
                handoff,
            } => {
                let key = (id, kind);
                let tables = self.tables.get_mut(&key).ok_or(CudaError::Contract {
                    operation: "precommitted product scan",
                    violation: Violation::MissingAllocation,
                })?;
                let mut samples = tables.sample(kernels, stream, pairs, Some(challenge))?;
                if handoff {
                    samples.extend(tables.columns(stream, pairs)?);
                    let _ = self.tables.remove(&key);
                }
                Ok(samples)
            }
        }
    }
}
