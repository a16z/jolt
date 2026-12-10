use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::registers_claim_reduction::RegistersClaimReduction;
use jolt_witness::JoltWitnessPlane;

use super::deferred::{DeferredKernel, EarlyTables};
use super::spartan_product::metal_error;
use super::spartan_shift::{EarlyStage3FoldsSlot, Stage3FoldShareSlot};
use super::MetalBackend;
use crate::optimized::registers_claim_reduction::{
    ClaimReductionFolds, OptimizedRegistersClaimReduction, RegistersDenseFoldFn,
};
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

struct DeferredRegistersClaimReduction;

pub(super) fn install<PCS>(_metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.registers_claim_reduction = Box::new(DeferredRegistersClaimReduction);
}

// Stage 3 computes the folds from the witness if prewarming does not supply them.
pub(super) fn start_early_folds(
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<AkitaField>,
    tau_low: &[AkitaField],
) {
    let job = match OptimizedRegistersClaimReduction::folds_later(witness, tau_low) {
        Ok(job) => job,
        Err(error) => {
            tracing::warn!(%error, "early registers claim-reduction fold setup failed");
            return;
        }
    };
    if let Some(early) = EarlyTables::start(move || match job() {
        Ok(folds) => Some(folds),
        Err(error) => {
            tracing::warn!(%error, "early registers claim-reduction fold failed");
            None
        }
    }) {
        session.park(early);
    }
}

impl PrepareKernel<AkitaField, RegistersClaimReduction<AkitaField>>
    for DeferredRegistersClaimReduction
{
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, RegistersClaimReduction<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = RegistersClaimReduction<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let rounds = inputs.relation.rounds();
        let early_gpu = session
            .state::<EarlyStage3FoldsSlot>()
            .map(|slot| Arc::clone(&slot.0));
        let early = session.take::<EarlyTables<ClaimReductionFolds<AkitaField>>>();
        let gpu_share = session.take::<Stage3FoldShareSlot>().map(|slot| slot.0);
        let uses_gpu_fold = gpu_share.is_some();
        let dense_fold = gpu_share.map(|share| {
            Box::new(move |r_prefix: &[AkitaField]| {
                share
                    .take_registers(r_prefix)
                    .map_err(|error| metal_error(&error))
            }) as RegistersDenseFoldFn<AkitaField>
        });
        let job = OptimizedRegistersClaimReduction::prepare_later_with_dense_fold(
            witness,
            &inputs,
            move || {
                if let Some(share) = early_gpu {
                    if let Some(folds) = share
                        .take_registers()
                        .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?
                    {
                        return Ok(Some(folds));
                    }
                }
                Ok(early.and_then(EarlyTables::finish))
            },
            dense_fold,
        )?;
        // SpartanShift populates the shared midpoint fold; its consumer stays on the same host lane.
        let beside_host = (!uses_gpu_fold)
            .then(|| OptimizedRegistersClaimReduction::dense_transition_round(rounds));
        DeferredKernel::spawn_beside_host(rounds, beside_host, job)
    }
}
