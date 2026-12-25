use std::sync::Arc;

use jolt_kernels::__device::{ClaimReductionScanner, OptimizedInstructionClaimReduction};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;
use jolt_witness::JoltWitnessPlane;

use crate::claim_reduction::Reduction;
#[cfg(not(feature = "field-inline"))]
use crate::product::Stage2Fold;
use crate::resident::{ResidentTrace, Runtime};
use crate::slot::{Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct Instruction;
type Relation = InstructionClaimReduction<Scalar>;

impl DeviceKernel<Relation> for Instruction {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        Reduction::Instruction.plan(cx, inputs.relation.rounds())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedInstructionClaimReduction::with_scanner(inputs, |_| {
            Ok(CudaInstructionScanner {
                trace: ResidentTrace::acquire(runtime, session, plan)?,
                #[cfg(not(feature = "field-inline"))]
                shared: session.take(),
            })
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaInstructionScanner {
    trace: Arc<ResidentTrace>,
    #[cfg(not(feature = "field-inline"))]
    shared: Option<Arc<Stage2Fold>>,
}

impl ClaimReductionScanner<Scalar, 5> for CudaInstructionScanner {
    fn build_q(
        &self,
        eq_suffix: &[Scalar],
        gamma: Scalar,
        gamma_sq: Scalar,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        Reduction::Instruction.build_q(&self.trace, eq_suffix, gamma, gamma_sq)
    }

    fn fold(
        &self,
        _r_prefix: &[Scalar],
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; 5]>, SumcheckKernelError<Scalar>> {
        #[cfg(not(feature = "field-inline"))]
        if let Some(shared) = &self.shared {
            return shared.instruction(&self.trace, _r_prefix, eq_prefix);
        }
        Reduction::Instruction.fold(&self.trace, eq_prefix)
    }
}
