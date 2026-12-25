//! The Akita top-level prover: the stage recipes run in protocol order on
//! one transcript and one backend session, and their wire outputs assemble
//! into the Akita-envelope [`JoltProof`].

use std::borrow::BorrowMut;

use common::jolt_device::JoltDevice;
use jolt_crypto::VectorCommitment;
use jolt_field::{CanonicalBytes, JoltField};
use jolt_openings::{
    CommitmentScheme, GroupBatchOpening, GroupCommitmentMetadata, GroupSetupMetadata,
    TransparentObjectSetup,
};
use jolt_transcript::{Encoding, FieldTranscript, ProverInit, ProverState};
use jolt_verifier::config::JoltProtocolConfig;
use jolt_verifier::proof::{ClearProofClaims, JoltProof, JoltProofClaims, JoltStageProofs};
use jolt_verifier::stages::pow::PowSite;

use super::stage0::prove_stage0;
use super::stage8::prove_stage8;
use super::stages::Stages;
use super::witness::AdviceObject;
use crate::boundary::finish_stage;
use crate::{JoltProverPreprocessing, ProofMode, ProverConfig, ProverError};
use jolt_kernels::{JoltBackend, KernelContext};

/// See [`super::prove`].
#[tracing::instrument(skip_all, name = "jolt_prover::prove", fields(trace_length = config.trace_length))]
pub fn prove<F, PCS, VC, T>(
    mut backend: KernelContext<'_, F, JoltBackend<F, PCS>>,
    preprocessing: &JoltProverPreprocessing<PCS, VC>,
    config: &ProverConfig,
    trusted_advice: Option<&AdviceObject<PCS>>,
    public_io: &JoltDevice,
) -> Result<JoltProof<PCS, VC>, ProverError<F>>
where
    F: JoltField + CanonicalBytes + Encoding,
    PCS: CommitmentScheme<Field = F> + GroupBatchOpening + TransparentObjectSetup,
    PCS::ProverSetup: GroupSetupMetadata,
    PCS::VerifierSetup: GroupSetupMetadata,
    PCS::Output: Clone + PartialEq + Encoding + GroupCommitmentMetadata,
    VC: VectorCommitment<Field = F>,
    VC::Output: Clone + Encoding,
    T: FieldTranscript<F> + ProverInit + BorrowMut<ProverState<PCS::Sponge>>,
{
    // The Akita path is transparent-only (`akita` and `zk` are mutually
    // exclusive), so the mode context carries nothing; the shared stage
    // recipes still thread it to mint their clear recorders.
    let mode = ProofMode::<VC>::new(None)?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    backend.begin_metal_head_starts();
    let mut stage0 = prove_stage0::<F, PCS, VC, T>(
        &mut backend,
        preprocessing,
        config,
        trusted_advice,
        public_io,
    )?;
    let log_t = config.trace_length.ilog2() as usize;
    finish_stage("stage0", log_t, backend.session(), &());
    let stages = stage0.prove_stages(&mut backend, &mode, config, public_io, preprocessing)?;
    let mut pow_nonces = stages.nonces();
    let Stages {
        stage1,
        stage2,
        stage3,
        stage4,
        stage5,
        stage6a,
        stage6b,
        stage7,
    } = stages;
    let (joint_opening_proof, stage8_pow_nonce) =
        backend.open_and_finish(|session| -> Result<_, ProverError<F>> {
            let proof = prove_stage8::<F, PCS, VC, T>(
                &stage0.checked,
                config,
                preprocessing,
                &stage0.commitment,
                stage0.hint,
                &stage0.fused_inc,
                stage0.untrusted_advice.as_ref(),
                trusted_advice,
                #[cfg(feature = "field-inline")]
                &stage0.field_inc,
                preprocessing
                    .committed_program
                    .as_ref()
                    .map(|data| &data.direct_program),
                &stage4.clear_output,
                &stage6b.clear_output,
                &stage7.clear_output,
                &mut stage0.transcript,
            )?;
            finish_stage("stage8", log_t, session, &());
            Ok(proof)
        })?;

    pow_nonces.set(PowSite::Stage8, stage8_pow_nonce);

    Ok(JoltProof {
        protocol: JoltProtocolConfig::for_zk(false),
        commitments: stage0.commitment,
        fused_inc_commitment: Some(stage0.fused_inc.commitment),
        stages: JoltStageProofs {
            stage1_uni_skip_first_round_proof: stage1.uniskip_proof,
            stage1_sumcheck_proof: stage1.sumcheck_proof,
            stage2_uni_skip_first_round_proof: stage2.uniskip_proof,
            stage2_sumcheck_proof: stage2.sumcheck_proof,
            stage3_sumcheck_proof: stage3.sumcheck_proof,
            stage4_sumcheck_proof: stage4.sumcheck_proof,
            stage5_sumcheck_proof: stage5.sumcheck_proof,
            stage6a_sumcheck_proof: stage6a.sumcheck_proof,
            stage6b_sumcheck_proof: stage6b.sumcheck_proof,
            stage7_sumcheck_proof: stage7.sumcheck_proof,
            pow_nonces,
        },
        joint_opening_proof,
        untrusted_advice_commitment: stage0
            .untrusted_advice
            .map(|object| object.commitment.clone()),
        #[cfg(feature = "field-inline")]
        field_inc_commitment: Some(stage0.field_inc.commitment),
        claims: JoltProofClaims::Clear(ClearProofClaims {
            stage1: stage1.claims,
            stage2: stage2.claims,
            stage3: stage3.claims,
            stage4: stage4.claims,
            stage5: stage5.claims,
            stage6a: stage6a.claims,
            stage6b: stage6b.claims,
            stage7: stage7.claims,
        }),
        trace_length: config.trace_length,
        ram_K: config.ram_K,
        rw_config: config.rw_config,
        one_hot_config: config.one_hot_config,
        trace_polynomial_order: config.trace_polynomial_order,
        narg: stage0.transcript.narg_string().to_vec(),
    })
}
