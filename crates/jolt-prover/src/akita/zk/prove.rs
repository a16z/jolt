use std::sync::Arc;

use common::jolt_device::JoltDevice;
use jolt_akita::{
    zk::{AkitaZkOpening, AkitaZkSetup},
    AkitaCommitment, AkitaField, AkitaProverTranscript, AkitaScheme, AkitaVerifierTranscript,
};
use jolt_claims::protocols::jolt::{lattice::OneHotTraceShape, JoltRelationId};
use jolt_kernels::akita::commitment::WitnessCommitRequest;
use jolt_transcript::{ProverInit, VerifierInit};
use jolt_verifier::{
    config::JOLT_VERIFIER_CONFIG,
    stages::{
        pow::PowSite,
        zk::akita_zk::{
            AkitaZkContext, AkitaZkJoltProof as JoltZkProof, AkitaZkStatement, GroupPlans,
        },
    },
    validate_inputs_from_parts, ProofTranscriptConfig, VerifierError, JOLT_SESSION,
};
use jolt_witness::JoltWitnessPlane;
use jolt_zk::masking::{MaskedMessages, MaskedReader, MaskedSession};
use rand_core::{CryptoRng, RngCore};

use super::{commit::CommitTrace, preprocessing::commit_advice};
use crate::{
    akita::{preprocessing::AkitaProverPreprocessing, stages::prove_stages, witness::AdviceObject},
    boundary::finish_stage,
    stages::{formula_dimensions, grind_pow},
    JoltBackend, ProofMode, ProverConfig, ProverError,
};

type Opening = AkitaZkOpening;
pub type AkitaZkJoltProof = JoltZkProof<AkitaField, AkitaCommitment>;

const MAX_FRESH_COIN_RUNS: usize = 3;

pub fn prove<R: CryptoRng + RngCore + Send>(
    witness: impl JoltWitnessPlane<AkitaField>,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaZkSetup,
    config: &ProverConfig,
    trusted_advice: Option<&AdviceObject<AkitaScheme>>,
    public_io: &JoltDevice,
    rng: &mut R,
) -> Result<AkitaZkJoltProof, ProverError<AkitaField>> {
    with_fresh_coins(|| {
        prove_once(
            &witness,
            preprocessing,
            setup,
            config,
            trusted_advice,
            public_io,
            rng,
        )
    })
}

fn with_fresh_coins<T>(
    mut run: impl FnMut() -> Result<T, ProverError<AkitaField>>,
) -> Result<T, ProverError<AkitaField>> {
    for _ in 1..MAX_FRESH_COIN_RUNS {
        match run() {
            Err(ProverError::Verifier(VerifierError::AkitaZk(error))) if error.is_rerunnable() => {}
            outcome => return outcome,
        }
    }
    run()
}

fn prove_once<R: CryptoRng + RngCore + Send>(
    witness: impl JoltWitnessPlane<AkitaField>,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaZkSetup,
    config: &ProverConfig,
    trusted_advice: Option<&AdviceObject<AkitaScheme>>,
    public_io: &JoltDevice,
    rng: &mut R,
) -> Result<AkitaZkJoltProof, ProverError<AkitaField>> {
    let stage0 = tracing::info_span!("akita_stage0");
    let span = stage0.enter();
    let mut checked = validate_inputs_from_parts(
        &preprocessing.verifier,
        public_io,
        config.trace_length,
        config.ram_K,
        config.trace_polynomial_order,
        config.one_hot_config,
        trusted_advice.is_some(),
        !public_io.untrusted_advice.is_empty(),
        false,
    )?;
    checked.zk = true;
    let transcript_config = ProofTranscriptConfig {
        rw_config: config.rw_config,
        one_hot_config: config.one_hot_config,
        trace_polynomial_order: config.trace_polynomial_order,
    };
    let dimensions = formula_dimensions(
        &checked,
        config,
        preprocessing.verifier.program.bytecode_len(),
        JoltRelationId::HammingWeightClaimReduction,
    )?;
    let plans = GroupPlans::new(
        &checked,
        &preprocessing.verifier,
        &transcript_config,
        &dimensions,
    )?;
    let group_shape = plans.shape();
    let shape = setup
        .prepare_shape(&group_shape)
        .map_err(VerifierError::from)?;
    let registry = JoltBackend::reference_kernels(CommitTrace {
        shape: Arc::clone(&shape),
        fused_inc_index: group_shape.precommitted.len().checked_sub(1).ok_or(
            ProverError::InvariantViolation {
                reason: "missing fused increment shape",
            },
        )?,
        #[cfg(feature = "field-inline")]
        field_inc_index: usize::from(plans.untrusted_advice.is_some())
            + usize::from(plans.trusted_advice.is_some()),
    })
    .with_optimized_compute();
    let mut backend = registry.with_witness(witness);

    let untrusted = plans
        .untrusted_advice
        .as_ref()
        .map(|plan| {
            let max_bytes = usize::try_from(public_io.memory_layout.max_untrusted_advice_size)
                .map_err(|_| ProverError::InvariantViolation {
                    reason: "untrusted advice size does not fit usize",
                })?;
            commit_advice(&shape, 0, plan, &public_io.untrusted_advice, max_bytes)
        })
        .transpose()?;
    let advice_hints = untrusted
        .as_ref()
        .map(|(_, hint)| hint)
        .into_iter()
        .chain(trusted_advice.map(|object| &object.hint))
        .collect::<Vec<_>>();
    let direct = preprocessing
        .committed_program
        .as_ref()
        .map(|program| &program.direct_program);
    let program_hints = direct.map(|program| [&program.bytecode.hint, &program.program_image.hint]);
    let log_t = dimensions.trace.log_t();
    let committed = backend.commit_witness(
        WitnessCommitRequest::new(
            &preprocessing.pcs_setup,
            OneHotTraceShape {
                ra_layout: dimensions.ra_layout,
                log_t,
                log_k_chunk: config.one_hot_config.committed_chunk_bits(),
            },
            &advice_hints,
            program_hints,
        )
        .map_err(|error| VerifierError::FinalOpeningBatchFailed {
            reason: error.to_string(),
        })?,
    )?;
    drop(span);
    finish_stage("stage0", log_t, backend.session(), &());

    let statement = AkitaZkStatement {
        protocol: JOLT_VERIFIER_CONFIG,
        config: transcript_config,
        trace_length: config.trace_length,
        ram_k: config.ram_K,
        trace_commitment: committed.commitment,
        fused_inc_commitment: committed.fused_inc.commitment,
        untrusted_advice_commitment: untrusted.as_ref().map(|(commitment, _)| commitment.clone()),
        #[cfg(feature = "field-inline")]
        field_inc_commitment: committed.field_inc.commitment,
    };
    let context = AkitaZkContext::new(
        &preprocessing.verifier,
        &statement,
        public_io,
        trusted_advice.map(|object| &object.commitment),
    )?;
    let schedule = tracing::info_span!("akita_zk_pad_layout")
        .in_scope(|| context.pad_layout::<Opening>(shape.verifier_shape()))?;
    let tail_lease = shape
        .retain_tail(&schedule.layout)
        .map_err(VerifierError::from)?;
    let mut transcript = AkitaProverTranscript::init(&JOLT_SESSION, &context.statement());
    context.absorb_commitments(&mut transcript);
    let (mut pads, _) = tracing::info_span!("akita_zk_pad_commit")
        .in_scope(|| shape.commit_pads(&schedule.layout, &mut transcript, rng))
        .map_err(VerifierError::from)?;
    let mut messages = MaskedMessages::default();
    let mut nonces = {
        let mode = ProofMode::akita_zk(&mut pads, &mut messages);
        prove_stages(
            &mut backend,
            &mode,
            &checked,
            config,
            public_io,
            preprocessing,
            &mut transcript,
        )?
        .nonces()
    };
    let replay_span = tracing::info_span!("akita_zk_replay_and_claims").entered();
    let mut stage_replay = AkitaVerifierTranscript::init(
        &JOLT_SESSION,
        &context.statement(),
        transcript.narg_string(),
    );
    let stages = context.replay_stages::<Opening>(
        shape.verifier_shape(),
        &schedule,
        &messages,
        &nonces,
        &mut stage_replay,
    )?;
    check_replay(&transcript, stage_replay)?;

    nonces.set(
        PowSite::Stage8,
        if context.groups.has_selectors() {
            grind_pow::<AkitaField, _>(PowSite::Stage8, &mut transcript)?
        } else {
            None
        },
    );
    let groups = context.prover_opening_claims(&stages, &mut transcript)?;
    let (residual, stage_session) = stages.into_parts();
    stage_session.tape.finish().map_err(VerifierError::from)?;
    let mut pad_view = stage_session.pads;
    let prefix_start = transcript.narg_string().len();
    // This snapshot holds only public coins at the start of the masked opening.
    let prefix_sponge = transcript.duplex_sponge_state.clone();

    let mut hints = advice_hints.into_iter().cloned().collect::<Vec<_>>();
    #[cfg(feature = "field-inline")]
    hints.push(committed.field_inc.hint);
    hints.extend(program_hints.into_iter().flatten().cloned());
    hints.push(committed.fused_inc.hint);
    hints.push(committed.hint);
    drop(replay_span);
    let prefix = tracing::info_span!("akita_zk_masked_prefix")
        .in_scope(|| shape.prove_masked(groups.clone(), hints, &mut pads, &mut transcript))
        .map_err(VerifierError::from)?;
    shape
        .release_post_commit_residency()
        .map_err(VerifierError::from)?;
    let relation_span = tracing::info_span!("akita_zk_finish_relation").entered();
    let suffix = schedule.auxiliary_values(&residual, pads.pads())?;
    let mut auxiliary = MaskedMessages::default();
    let _prefix_slots = pads
        .send(prefix.auxiliary(), &mut auxiliary, &mut transcript)
        .map_err(VerifierError::from)?;
    let _suffix_slots = pads
        .send(&suffix, &mut auxiliary, &mut transcript)
        .map_err(VerifierError::from)?;
    let prefix_bytes =
        transcript
            .narg_string()
            .get(prefix_start..)
            .ok_or(ProverError::InvariantViolation {
                reason: "Akita ZK masked opening truncated the prover transcript",
            })?;
    let mut replay = AkitaVerifierTranscript::from_parts(prefix_sponge, prefix_bytes);
    let checked_prefix = prefix
        .lower_masked(shape.verifier_shape(), groups, &mut pad_view, &mut replay)
        .map_err(VerifierError::from)?;
    let (relation, _) = schedule.finish_relation::<_, Opening>(
        &residual,
        &checked_prefix,
        MaskedSession::new(pad_view, MaskedReader::new(&auxiliary)),
        &mut replay,
    )?;
    check_replay(&transcript, replay)?;
    messages.values.extend(auxiliary.values);
    drop(relation_span);
    let tail = tracing::info_span!("akita_zk_tail")
        .in_scope(|| shape.prove_tail(prefix, &relation, pads, &mut transcript, rng));
    drop(tail_lease);
    let cleanup = if std::env::var_os("JOLT_AKITA_ZK_RELEASE_TAIL").is_some() {
        shape.release_tail(&schedule.layout)
    } else {
        Ok(())
    };
    let (_, timings) = tail.map_err(VerifierError::from)?;
    cleanup.map_err(VerifierError::from)?;
    tracing::debug!(
        sigma_ns = timings.sigma_ns,
        sigma_attempts = timings.sigma_attempts,
        sigma_coins_worker_ns = timings.sigma.coins_ns,
        sigma_cdt_worker_ns = timings.sigma.cdt_ns,
        sigma_exp_worker_ns = timings.sigma.exp_ns,
        sigma_map_ns = timings.sigma.map_ns,
        sigma_quadratic_ns = timings.sigma.quadratic_ns,
        sigma_encode_ns = timings.sigma.bin_ns,
        sigma_commit_ns = timings.sigma.commit_ns,
        sigma_response_ns = timings.sigma.response_ns,
        completion_commit_ns = timings.completion.commit_ns,
        projection_ns = timings.completion.projection_ns,
        product_sumcheck_ns = timings.completion.product_sumcheck_ns,
        fused_sumcheck_ns = timings.completion.fused_sumcheck_ns,
        linear_weights_ns = timings.completion.linear_weights_ns,
        completion_opening_ns = timings.completion.akita_opening_ns,
        "Whiteout tail timings",
    );
    finish_stage("stage8", log_t, backend.session(), &());
    backend.finish();
    Ok(AkitaZkJoltProof {
        statement,
        nonces,
        masked_messages: messages,
        narg: transcript.narg_string().to_vec(),
    })
}

fn check_replay(
    prover: &AkitaProverTranscript,
    mut replay: AkitaVerifierTranscript<'_>,
) -> Result<(), ProverError<AkitaField>> {
    let mut forward = AkitaVerifierTranscript::from_parts(prover.duplex_sponge_state.clone(), &[]);
    if replay.verifier_message::<[u8; 32]>() != forward.verifier_message::<[u8; 32]>() {
        return Err(ProverError::InvariantViolation {
            reason: "Akita ZK verifier replay diverged from the prover transcript",
        });
    }
    replay.check_eof().map_err(VerifierError::from)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use jolt_zk::masking::ZkError;

    use super::*;

    #[test]
    fn fresh_coin_runs_retry_only_exhaustion() {
        let mut calls = 0;
        let result = with_fresh_coins(|| {
            calls += 1;
            match calls {
                1 => Err(VerifierError::from(ZkError::FoldOverflow { level: 2 }).into()),
                2 => Err(VerifierError::from(ZkError::AttemptsExhausted).into()),
                _ => Ok(()),
            }
        });
        assert!(result.is_ok());
        assert_eq!(calls, 3);

        calls = 0;
        let result = with_fresh_coins(|| {
            calls += 1;
            Err::<(), _>(VerifierError::from(ZkError::AttemptsExhausted).into())
        });
        assert!(matches!(
            result,
            Err(ProverError::Verifier(VerifierError::AkitaZk(
                ZkError::AttemptsExhausted
            )))
        ));
        assert_eq!(calls, 3);

        calls = 0;
        let result = with_fresh_coins(|| {
            calls += 1;
            Err::<(), _>(VerifierError::from(ZkError::InvalidRelation { reason: "test" }).into())
        });
        assert!(matches!(
            result,
            Err(ProverError::Verifier(VerifierError::AkitaZk(
                ZkError::InvalidRelation { .. }
            )))
        ));
        assert_eq!(calls, 1);
    }
}
