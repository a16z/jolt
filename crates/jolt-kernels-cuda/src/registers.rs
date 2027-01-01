use std::sync::Arc;

use jolt_kernels::__device::{ClaimReductionScanner, OptimizedRegistersClaimReduction};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::registers_claim_reduction::RegistersClaimReduction;
use jolt_witness::JoltWitnessPlane;

use crate::claim_reduction::Reduction;
use crate::resident::{ResidentTrace, Runtime};
use crate::slot::{Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct Registers;
type Relation = RegistersClaimReduction<Scalar>;

impl DeviceKernel<Relation> for Registers {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        Reduction::Registers.plan(cx, inputs.relation.rounds())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedRegistersClaimReduction::with_scanner(inputs, |_| {
            Ok(CudaRegistersScanner(ResidentTrace::acquire(
                runtime, session, plan,
            )?))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaRegistersScanner(pub Arc<ResidentTrace>);

impl ClaimReductionScanner<Scalar, 3> for CudaRegistersScanner {
    fn build_q(
        &self,
        eq_suffix: &[Scalar],
        gamma: Scalar,
        gamma_sq: Scalar,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        Reduction::Registers.build_q(&self.0, eq_suffix, gamma, gamma_sq)
    }

    fn fold(
        &self,
        _: &[Scalar],
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; 3]>, SumcheckKernelError<Scalar>> {
        Reduction::Registers.fold(&self.0, eq_prefix)
    }
}
