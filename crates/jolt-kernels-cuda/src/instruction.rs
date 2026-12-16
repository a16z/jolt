use std::sync::Arc;

use jolt_kernels::__device::{ClaimReductionScanner, OptimizedInstructionClaimReduction};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::instruction_claim_reduction::InstructionClaimReduction;

use crate::claim_reduction::Reduction;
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
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedInstructionClaimReduction::with_scanner(inputs, |_| {
            Ok(CudaInstructionScanner(ResidentTrace::acquire(
                runtime, session, plan,
            )?))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaInstructionScanner(Arc<ResidentTrace>);

impl ClaimReductionScanner<Scalar, 5> for CudaInstructionScanner {
    fn build_q(
        &self,
        eq_suffix: &[Scalar],
        gamma: Scalar,
        gamma_sq: Scalar,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        Reduction::Instruction.build_q(&self.0, eq_suffix, gamma, gamma_sq)
    }

    fn fold(
        &self,
        _: &[Scalar],
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; 5]>, SumcheckKernelError<Scalar>> {
        Reduction::Instruction.fold(&self.0, eq_prefix)
    }
}
