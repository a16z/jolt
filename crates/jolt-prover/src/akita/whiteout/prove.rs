use std::sync::Arc;

use common::jolt_device::JoltDevice;
use jolt_akita::{
    whiteout::{AkitaWhiteoutOpening, AkitaWhiteoutSetup},
    AkitaCommitment, AkitaField, AkitaProverTranscript, AkitaScheme, AkitaVerifierTranscript,
};
use jolt_claims::protocols::jolt::{lattice::OneHotTraceShape, JoltRelationId};
use jolt_kernels::akita::commitment::WitnessCommitRequest;
use jolt_transcript::{ProverInit, ProverTranscript, VerifierInit};
use jolt_verifier::{
    config::JOLT_VERIFIER_CONFIG,
    stages::{
        pow::PowSite,
        zk::whiteout::{GroupPlans, WhiteoutContext, WhiteoutProof, WhiteoutStatement},
    },
    validate_inputs_from_parts, ProofTranscriptConfig, VerifierError, JOLT_SESSION,
};
use jolt_witness::JoltWitnessPlane;
use jolt_zk::masking::{MaskedGroupOpening, MaskedMessages};
use rand_core::{CryptoRng, RngCore};

use super::{commit::CommitTrace, preprocessing::commit_advice};
use crate::{
    akita::{preprocessing::AkitaProverPreprocessing, stages::prove_stages, witness::AdviceObject},
    boundary::finish_stage,
    stages::{formula_dimensions, grind_pow},
    JoltBackend, ProofMode, ProverConfig, ProverError,
};

type Opening = AkitaWhiteoutOpening;
pub type WhiteoutJoltProof = WhiteoutProof<AkitaField, AkitaCommitment>;

const MAX_FRESH_COIN_RUNS: usize = 3;

pub fn prove<R: CryptoRng + RngCore + Send>(
    witness: impl JoltWitnessPlane<AkitaField>,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    trusted_advice: Option<&AdviceObject<AkitaScheme>>,
    public_io: &JoltDevice,
    rng: &mut R,
) -> Result<WhiteoutJoltProof, ProverError<AkitaField>> {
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
            Err(ProverError::Verifier(VerifierError::Whiteout(error))) if error.is_rerunnable() => {
            }
            outcome => return outcome,
        }
    }
    run()
}

fn prove_once<R: CryptoRng + RngCore + Send>(
    witness: impl JoltWitnessPlane<AkitaField>,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    trusted_advice: Option<&AdviceObject<AkitaScheme>>,
    public_io: &JoltDevice,
    rng: &mut R,
) -> Result<WhiteoutJoltProof, ProverError<AkitaField>> {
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
    let shape = Opening::shape(setup, &group_shape).map_err(VerifierError::from)?;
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
    finish_stage("stage0", log_t, backend.session(), &());
    drop(span);

    let statement = WhiteoutStatement {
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
    let context = WhiteoutContext::new(
        &preprocessing.verifier,
        &statement,
        public_io,
        trusted_advice.map(|object| &object.commitment),
    )?;
    let schedule = tracing::info_span!("whiteout_pad_layout")
        .in_scope(|| context.pad_layout::<Opening>(&shape))?;
    let mut transcript = AkitaProverTranscript::init(&JOLT_SESSION, &context.statement());
    context.absorb_commitments(&mut transcript);
    let (mut pads, _) = tracing::info_span!("whiteout_pad_commit")
        .in_scope(|| Opening::commit_pads(&shape, &schedule.layout, &mut transcript, rng))
        .map_err(VerifierError::from)?;
    let mut messages = MaskedMessages::default();
    let mut nonces = {
        let mode = ProofMode::whiteout(&mut pads, &mut messages);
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
    nonces.set(
        PowSite::Stage8,
        if context.groups.has_selectors() {
            grind_pow::<AkitaField, _>(PowSite::Stage8, &mut transcript)?
        } else {
            None
        },
    );
    let narg = transcript.narg_string().to_vec();
    let (groups, residual) = context.replay_stages::<Opening>(
        &shape,
        &schedule,
        &messages,
        &nonces,
        &narg,
        &mut transcript,
    )?;

    let mut hints = advice_hints.into_iter().cloned().collect::<Vec<_>>();
    #[cfg(feature = "field-inline")]
    hints.push(committed.field_inc.hint);
    hints.extend(program_hints.into_iter().flatten().cloned());
    hints.push(committed.fused_inc.hint);
    hints.push(committed.hint);
    let prefix = tracing::info_span!("whiteout_masked_prefix")
        .in_scope(|| Opening::prove_masked(&shape, groups, hints, &mut pads, &mut transcript))
        .map_err(VerifierError::from)?;
    let suffix = schedule.auxiliary_values(&residual, pads.pads())?;
    let _prefix_slots = pads
        .send(prefix.auxiliary(), &mut messages, &mut transcript)
        .map_err(VerifierError::from)?;
    let _suffix_slots = pads
        .send(&suffix, &mut messages, &mut transcript)
        .map_err(VerifierError::from)?;
    let mut replay = AkitaVerifierTranscript::init(
        &JOLT_SESSION,
        &context.statement(),
        transcript.narg_string(),
    );
    let (_, relation, _) =
        context.residual_relation::<Opening>(&shape, &schedule, &messages, &nonces, &mut replay)?;
    let mut next = [0u8; 32];
    transcript.verifier_message_oracle()(&[], &mut next);
    if replay.verifier_message::<[u8; 32]>() != next {
        return Err(ProverError::InvariantViolation {
            reason: "Whiteout verifier replay diverged from the prover transcript",
        });
    }
    replay.check_eof().map_err(VerifierError::from)?;
    let (_, timings) = tracing::info_span!("whiteout_tail")
        .in_scope(|| Opening::prove_tail(&shape, prefix, &relation, pads, &mut transcript, rng))
        .map_err(VerifierError::from)?;
    tracing::debug!(
        sigma_ns = timings.sigma_ns,
        sigma_attempts = timings.sigma_attempts,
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
    Ok(WhiteoutProof {
        statement,
        nonces,
        masked_messages: messages,
        narg: transcript.narg_string().to_vec(),
    })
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
            Err(ProverError::Verifier(VerifierError::Whiteout(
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
            Err(ProverError::Verifier(VerifierError::Whiteout(
                ZkError::InvalidRelation { .. }
            )))
        ));
        assert_eq!(calls, 1);
    }
}
