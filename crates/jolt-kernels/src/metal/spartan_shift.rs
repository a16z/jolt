use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_openings::CommitmentScheme;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::spartan_shift::SpartanShift;
use jolt_witness::JoltWitnessPlane;

use super::deferred::{DeferredKernel, EarlyTables};
use super::solinas::{
    EarlyStage3FoldsShare, MetalError, SolinasMetal, Stage3FoldShare, TracePlane,
};
use super::spartan_outer::metal_error;
use super::MetalBackend;
use crate::optimized::spartan_shift::{OptimizedSpartanShift, ShiftDenseFoldFn, ShiftFolds};
use crate::{JoltBackend, KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel};

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct Stage3FoldShareSlot(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(super) Arc<Stage3FoldShare>,
);

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(super) struct EarlyStage3FoldsSlot(
    #[cfg_attr(feature = "allocative", allocative(skip))] pub(super) Arc<EarlyStage3FoldsShare>,
);

const STAGE3_GPU_FOLD_MIN_CYCLES: usize = 1 << 20;

struct DeferredSpartanShift {
    context: Arc<SolinasMetal>,
}

pub(super) fn install<PCS>(metal: &MetalBackend, backend: &mut JoltBackend<AkitaField, PCS>)
where
    PCS: CommitmentScheme<Field = AkitaField>,
{
    backend.spartan_shift = Box::new(DeferredSpartanShift {
        context: Arc::clone(&metal.context),
    });
}

fn stage3_trace_plane(
    context: &SolinasMetal,
    witness: &dyn JoltWitnessPlane<AkitaField>,
    cycles: usize,
) -> Result<Option<TracePlane>, MetalError> {
    if cycles < STAGE3_GPU_FOLD_MIN_CYCLES {
        return Ok(None);
    }
    let Some(access) = witness
        .random_access()
        .filter(|access| access.cycles() == cycles)
    else {
        return Ok(None);
    };
    match context.trace_plane(access.trace()) {
        Ok(plane) => Ok(Some(plane)),
        Err(error) if error.is_capacity_error() || matches!(error, MetalError::EmptyInput) => {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

/// Starts the fused GPU build of stage 3's early shift and register folds at
/// `tau_low`. Returns `false` when callers should fall back to the host pool.
pub(super) fn start_gpu_early_folds(
    context: &SolinasMetal,
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<AkitaField>,
    tau_low: &[AkitaField],
) -> bool {
    let Some(cycles) = 1usize.checked_shl(tau_low.len() as u32) else {
        return false;
    };
    let plane = match stage3_trace_plane(context, witness, cycles) {
        Ok(Some(plane)) => plane,
        Ok(None) => return false,
        Err(error) => {
            tracing::warn!(%error, "Metal stage-3 early trace plane failed; deferring to prepare");
            return false;
        }
    };
    match context.prepare_stage3_early_folds(&plane, tau_low) {
        Ok(prepared) => {
            session.park(EarlyStage3FoldsSlot(Arc::new(
                EarlyStage3FoldsShare::new_deferred(prepared),
            )));
            true
        }
        Err(error) if error.is_capacity_error() => false,
        Err(error) => {
            tracing::warn!(%error, "Metal stage-3 early folds failed to prepare; using CPU");
            false
        }
    }
}

pub(super) fn start_early_folds(
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<AkitaField>,
    tau_low: &[AkitaField],
) {
    if let Ok(job) = OptimizedSpartanShift::folds_later(witness, tau_low) {
        if let Some(early) = EarlyTables::start(move || job().ok()) {
            session.park(early);
        }
    }
}

impl PrepareKernel<AkitaField, SpartanShift<AkitaField>> for DeferredSpartanShift {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        inputs: ProverInputs<'_, AkitaField, SpartanShift<AkitaField>>,
    ) -> Result<
        Box<dyn SumcheckKernel<AkitaField, Relation = SpartanShift<AkitaField>>>,
        KernelError<AkitaField>,
    > {
        let rounds = inputs.relation.rounds();
        let cycles = 1usize.checked_shl(rounds as u32).unwrap_or(0);
        let dense_fold = stage3_trace_plane(&self.context, witness, cycles)
            .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?
            .map(|plane| {
                let share = Arc::new(Stage3FoldShare::new(
                    Arc::clone(&self.context),
                    plane,
                    rounds,
                ));
                session.park(Stage3FoldShareSlot(Arc::clone(&share)));
                Box::new(move |r_prefix: &[AkitaField], overlap: &mut dyn FnMut()| {
                    share
                        .take_shift_with_overlap(r_prefix, overlap)
                        .map_err(|error| metal_error(&error))
                }) as ShiftDenseFoldFn<AkitaField>
            });
        let early_gpu = session
            .state::<EarlyStage3FoldsSlot>()
            .map(|slot| Arc::clone(&slot.0));
        let early = session.take::<EarlyTables<ShiftFolds<AkitaField>>>();
        let job = OptimizedSpartanShift::prepare_later_with_dense_fold(
            witness,
            &inputs,
            move || {
                if let Some(share) = early_gpu {
                    if let Some(folds) = share
                        .take_shift()
                        .map_err(|error| KernelError::SumcheckKernel(metal_error(&error)))?
                    {
                        return Ok(Some(folds));
                    }
                }
                Ok(early.and_then(EarlyTables::finish))
            },
            dense_fold,
        )?;
        DeferredKernel::spawn(rounds, job)
    }
}
