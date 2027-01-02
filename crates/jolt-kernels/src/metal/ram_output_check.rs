use jolt_akita::AkitaField;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::ram_output_check::RamOutputCheck;
use jolt_witness::JoltWitnessPlane;

use super::deferred::DeferredKernel;
use super::MetalBackend;
use crate::optimized::OptimizedBackend;
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

struct DeferredRamOutputCheck;

pub(super) fn install<PCS>(_metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.ram_output_check = Box::new(DeferredRamOutputCheck);
}

impl PrepareKernel<AkitaField, RamOutputCheck<AkitaField>> for DeferredRamOutputCheck {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RamOutputCheck<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RamOutputCheck<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let rounds = inputs.relation.rounds();
        let build = OptimizedBackend::ram_output_check_later(session, witness, &inputs)?;
        DeferredKernel::spawn(rounds, build)
    }
}
