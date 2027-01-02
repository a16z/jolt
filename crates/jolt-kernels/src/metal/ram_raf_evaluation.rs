use jolt_akita::AkitaField;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
use jolt_witness::JoltWitnessPlane;

use super::deferred::DeferredKernel;
use super::MetalBackend;
use crate::optimized::OptimizedBackend;
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

struct DeferredRamRafEvaluation;

pub(super) fn install<PCS>(_metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.ram_raf_evaluation = Box::new(DeferredRamRafEvaluation);
}

impl PrepareKernel<AkitaField, RamRafEvaluation<AkitaField>> for DeferredRamRafEvaluation {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RamRafEvaluation<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RamRafEvaluation<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let rounds = inputs.relation.rounds();
        match OptimizedBackend::prepare_ram_raf_later(session, witness, &inputs)? {
            Some(job) => DeferredKernel::spawn(rounds, job),
            None => OptimizedBackend.prepare(session, witness, inputs),
        }
    }
}
