//! Stage 3: the three-member batch (Spartan shift, instruction input
//! virtualization, registers claim reduction) — no uni-skip, all members
//! `log_T` rounds, every driver generated.
//!
//! Pure orchestration: the only hand-coded preparation is reading `τ_low`
//! and the product-remainder point from stage 2's carrier; the whole
//! prepare→prove→extract→check→finish sequence is the generated
//! [`StageProver::prove`](crate::StageProver::prove) driver over the
//! backend's slots.

use jolt_claims::protocols::jolt::TraceDimensions;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_kernels::{JoltBackend, KernelContext};
use jolt_openings::CommitmentScheme;
#[cfg(all(feature = "zk", not(feature = "akita")))]
use jolt_sumcheck::CommittedSumcheckWitness;
use jolt_sumcheck::SumcheckProof;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::pow::PowSite;

use crate::stages::grind_pow;
use jolt_verifier::stages::stage1::Stage1ClearOutput;
use jolt_verifier::stages::stage2::outputs::Stage2ClearOutput;
use jolt_verifier::stages::stage3::outputs::{
    InstructionInput, RegistersClaimReduction, SpartanShift, Stage3ClearOutput, Stage3OutputClaims,
    Stage3Sumchecks,
};
use jolt_verifier::stages::stage3::stage3_input_values_from_upstream;

use crate::recorder::ProofMode;
use crate::{ProverConfig, ProverError, StageProver as _};

/// Stage 3's outputs: the wire proof, the wire claims (the raw batch
/// aggregate — no uni-skip wrapper), and the verifier-typed cross-stage
/// carrier downstream stages consume.
pub struct Stage3ProverOutput<F: JoltField, C> {
    /// Nonce ground before the stage's challenge burst.
    pub pow_nonce: Option<u64>,
    pub sumcheck_proof: SumcheckProof<F, C>,
    pub claims: Stage3OutputClaims<F>,
    pub clear_output: Stage3ClearOutput<F>,
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    pub committed_witness: CommittedSumcheckWitness<F>,
}

/// Prove stage 3 on `transcript` (positioned at the stage-2 boundary).
#[tracing::instrument(skip_all)]
pub fn prove_stage3<F, PCS, VC, T>(
    backend: &mut KernelContext<'_, F, JoltBackend<F, PCS>>,
    mode: &ProofMode<'_, VC>,
    config: &ProverConfig,
    stage1: &Stage1ClearOutput<F>,
    stage2: &Stage2ClearOutput<F>,
    transcript: &mut T,
) -> Result<Stage3ProverOutput<F, VC::Output>, ProverError<F>>
where
    F: JoltField,
    PCS: CommitmentScheme<Field = F>,
    VC: VectorCommitment<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    let log_t = config.trace_length.ilog2() as usize;
    let trace_dimensions = TraceDimensions::new(log_t);
    let product_tau_low = stage2.product_tau_low.clone();
    let product_remainder_point = stage2.output_points.product_remainder_point().to_vec();

    let sumchecks = Stage3Sumchecks {
        shift: SpartanShift::new(
            trace_dimensions,
            product_tau_low.clone(),
            product_remainder_point.clone(),
        ),
        instruction_input: InstructionInput::new(trace_dimensions, product_remainder_point),
        registers_claim_reduction: RegistersClaimReduction::new(trace_dimensions, product_tau_low),
    };
    let pow_nonce = grind_pow::<F, _>(PowSite::Stage3, transcript)?;
    let challenges = sumchecks.draw_challenges(transcript)?;
    let input_points = sumchecks.empty_input_points();
    let inputs = stage3_input_values_from_upstream(&stage1.output_values, &stage2.output_values);

    let mut scheduler = backend.build_round_scheduler();
    let proved = mode.with_recorder(|recorder| {
        sumchecks.prove(
            backend,
            &mut *scheduler,
            &inputs,
            &input_points,
            &challenges,
            recorder,
            transcript,
        )
    })?;
    #[cfg(all(feature = "zk", not(feature = "akita")))]
    let (sumcheck_proof, committed_witness) = crate::recorder::split_recorded(proved.recorded)?;
    #[cfg(any(not(feature = "zk"), feature = "akita"))]
    let sumcheck_proof = proved.recorded.proof.into();

    Ok(Stage3ProverOutput {
        pow_nonce,
        sumcheck_proof,
        claims: proved.output_claims.clone(),
        clear_output: Stage3ClearOutput {
            output_values: proved.output_claims,
            output_points: proved.output_points,
        },
        #[cfg(all(feature = "zk", not(feature = "akita")))]
        committed_witness,
    })
}
