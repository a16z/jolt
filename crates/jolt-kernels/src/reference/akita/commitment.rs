//! Native CPU implementation of Akita's trace commitment kernel.

use std::sync::Arc;

use jolt_akita::{TraceOneHotCommitment, TraceOneHotRows};
use jolt_claims::protocols::jolt::lattice::increments::FusedIncLayout;
use jolt_field::JoltField;
use jolt_openings::{CommitmentScheme, GroupSetupMetadata, TransparentObjectSetup};
use jolt_witness::JoltWitnessPlane;

use crate::akita::commitment::{CommitWitness, WitnessCommitRequest, WitnessCommitment};
use crate::instruction_rows::InstructionCycleRow;
use crate::{KernelError, ProofSession, ReferenceBackend};

use super::witness::assemble_one_hot_trace_rows;

/// Longest trace whose increment commitment runs on the backend's side pool:
/// stage 0 of a 2^22-cycle proof is 4% shorter there, and a 2^27-cycle proof
/// 0.7% longer.
const SIDE_POOL_MAX_LOG_T: usize = 22;

impl<F, PCS> CommitWitness<F, PCS> for ReferenceBackend
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F> + TraceOneHotCommitment + TransparentObjectSetup,
    PCS::ProverSetup: GroupSetupMetadata,
{
    fn commit_witness(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        request: WitnessCommitRequest<'_, PCS>,
    ) -> Result<WitnessCommitment<PCS>, KernelError<F>> {
        let cycles = 1usize << request.shape().log_t;
        let prepared = InstructionCycleRow::commit_rows(session, witness, cycles)?;
        // A second view of the same rows for the increment commitment, which
        // runs on a thread of its own and waits for a pending collection.
        let increment_rows = InstructionCycleRow::commit_rows(session, witness, cycles)?;
        let assembled = assemble_one_hot_trace_rows(
            witness,
            prepared,
            request.plan(),
            request.shape().ra_layout,
            request.shape().log_k_chunk,
            request.shape().log_t,
        )?;
        #[cfg(feature = "field-inline")]
        let field_inc = super::field_inline::commit_field_inc::<F, PCS>(
            request.setup(),
            request.shape().log_t,
            assembled.increments.clone(),
        )?;
        #[cfg_attr(not(feature = "field-inline"), expect(unused_mut))]
        let mut group_hints = request.precommitted_hints().to_vec();
        #[cfg(feature = "field-inline")]
        group_hints.push(&field_inc.hint);
        #[cfg(feature = "metal")]
        let mut request = request;
        #[cfg(feature = "metal")]
        request.start_trace_commit();
        let log_t = request.shape().log_t;
        let fused_num_vars = FusedIncLayout::new(log_t).num_vars();
        let setup = request.setup();
        #[cfg(all(feature = "metal", feature = "parallel"))]
        let increment_pool = request.increment_pool();
        let commit_fused = || {
            let prepared = increment_rows.wait();
            let commit = || {
                super::increments::commit_fused_inc::<F, PCS>(
                    setup,
                    log_t,
                    witness,
                    prepared.as_deref(),
                )
            };
            #[cfg(all(feature = "metal", feature = "parallel"))]
            if let Some(pool) = increment_pool {
                return pool.install(commit);
            }
            // A small trace's increment commitment is mostly serial: queued
            // on the shared backend pool behind the trace commitment, it ran
            // last and held that commitment's final pass open. A long trace's
            // has parallel passes that two workers only slow down.
            if log_t <= SIDE_POOL_MAX_LOG_T {
                jolt_akita::beside_backend_pool(commit)
            } else {
                commit()
            }
        };
        let commit_trace = || {
            PCS::commit_trace_one_hot_before_bounded(
                request.setup(),
                request.plan().layout_digest(),
                Arc::clone(&assembled.rows) as Arc<dyn TraceOneHotRows>,
                &group_hints,
                fused_num_vars,
            )
        };
        // The trace commitment needs only the increment object's profile, so
        // the two commitments run side by side.
        #[cfg(feature = "parallel")]
        let (fused_inc, committed) = std::thread::scope(|scope| {
            let fused = scope.spawn(commit_fused);
            let committed = commit_trace();
            let fused = fused
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            (fused, committed)
        });
        #[cfg(not(feature = "parallel"))]
        let (fused_inc, committed) = (commit_fused(), commit_trace());
        let fused_inc = fused_inc?;
        assembled.rows.check_extraction()?;
        let (commitment, hint) = committed?;
        PCS::check_bounded_group(request.setup(), fused_num_vars, &fused_inc.hint)?;
        // With the opening's setup transforms prewarmed during the commitment
        // (`AKITA_PREWARM_OPENING_NTT=1`), releasing them here would undo it.
        if std::env::var_os("AKITA_PREWARM_OPENING_NTT").is_none_or(|value| value != "1") {
            PCS::release_post_commit_residency(request.setup())?;
        }
        #[cfg(feature = "field-inline")]
        session.park(assembled.increments);
        Ok(WitnessCommitment {
            fused_inc,
            commitment,
            hint,
            #[cfg(feature = "field-inline")]
            field_inc,
        })
    }
}
