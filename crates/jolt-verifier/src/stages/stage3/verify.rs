use jolt_claims::protocols::jolt::{geometry::dimensions::TraceDimensions, JoltRelationId};
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_openings::VerifierCommitmentScheme;
use jolt_transcript::FieldTranscript;

use super::{
    instruction_input::{instruction_input_input_values_from_upstream, InstructionInput},
    outputs::{
        Stage3ClearOutput, Stage3InputClaims, Stage3Output, Stage3Sumchecks, Stage3ZkOutput,
    },
    registers_claim_reduction::{
        registers_claim_reduction_input_values_from_upstream, RegistersClaimReduction,
    },
    spartan_shift::{spartan_shift_input_values_from_upstream, SpartanShift},
};
use crate::{
    proof::JoltProof,
    stages::{
        pow::{check_pow, PowSite},
        stage1::{Stage1BatchOutputClaims, Stage1Output},
        stage2::{Stage2BatchOutputClaims, Stage2BatchOutputPoints, Stage2Output},
        zk::committed,
    },
    verifier::CheckedInputs,
    VerifierError,
};

/// Assemble the stage-3 consumed opening *values* from the upstream outputs into
/// the generated `Stage3InputClaims` aggregate. This is the single place the
/// stage's Outputs→Inputs dataflow is expressed: each per-relation `*_from_upstream`
/// helper wires which upstream opening feeds which downstream input.
pub fn stage3_input_values_from_upstream<F: JoltField>(
    stage1: &Stage1BatchOutputClaims<F>,
    stage2: &Stage2BatchOutputClaims<F>,
) -> Stage3InputClaims<F> {
    Stage3InputClaims {
        shift: spartan_shift_input_values_from_upstream(stage1, stage2),
        instruction_input: instruction_input_input_values_from_upstream(stage2),
        registers_claim_reduction: registers_claim_reduction_input_values_from_upstream(stage1),
    }
}

#[jolt_verifier_derive::fs_scope(Stage3)]
pub fn verify<PCS, VC, T, ZkProof>(
    checked: &CheckedInputs,
    proof: &JoltProof<PCS, VC, ZkProof>,
    transcript: &mut T,
    stage1: &Stage1Output<PCS::Field, VC::Output>,
    stage2: &Stage2Output<PCS::Field, VC::Output>,
) -> Result<Stage3Output<PCS::Field, VC::Output>, VerifierError>
where
    PCS: VerifierCommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
    T: FieldTranscript<PCS::Field>,
{
    let sumchecks = build_stage3_batch(
        checked.trace_length,
        Stage3Bindings {
            tau_low: stage2.product_tau_low().to_vec(),
            points: stage2.batch_output_points(),
        },
    );

    // Draw each relation's batching gamma in declaration order (shift, instruction
    // input, register reduction); each is a single `challenge()`. The drawn
    // challenges feed the input/output claims and populate the stage aggregate
    // carried downstream.
    check_pow(PowSite::Stage3, &proof.stages.pow_nonces, transcript)?;
    let challenges = sumchecks.draw_challenges(transcript)?;

    if !checked.zk {
        let claims = &proof.clear_claims()?.stage3;
        let stage1 = stage1.clear()?;
        let stage2 = stage2.clear()?;
        sumchecks.validate_output_claims(claims)?;

        let input_values =
            stage3_input_values_from_upstream(&stage1.output_values, &stage2.output_values);
        let input_points = sumchecks.empty_input_points();

        let output_points = sumchecks.verify_clear(
            &input_values,
            &input_points,
            &challenges,
            claims,
            &proof.stages.stage3_sumcheck_proof,
            transcript,
            3,
        )?;

        sumchecks.append_output_claims(transcript, claims);

        return Ok(Stage3Output::Clear(Stage3ClearOutput {
            output_values: claims.clone(),
            output_points,
        }));
    }

    {
        let consistency = sumchecks.verify_zk(&proof.stages.stage3_sumcheck_proof, transcript)?;
        let batch_output_claims = committed::verify_output_claim_commitments(
            checked,
            &proof.stages.stage3_sumcheck_proof,
            "stage3_sumcheck_proof",
            sumchecks.output_claim_count(),
            JoltRelationId::SpartanShift,
        )?;
        let output_points = sumchecks
            .derive_opening_points(&consistency.challenges(), &sumchecks.empty_input_points())?;

        Ok(Stage3Output::Zk(Stage3ZkOutput {
            challenges,
            batch_consistency: consistency,
            batch_output_claims,
            output_points,
        }))
    }
}

pub(crate) struct Stage3Bindings<'a, F: JoltField> {
    pub(crate) tau_low: Vec<F>,
    pub(crate) points: &'a Stage2BatchOutputPoints<F>,
}

pub(crate) fn build_stage3_batch<F: JoltField>(
    trace_length: usize,
    bindings: Stage3Bindings<'_, F>,
) -> Stage3Sumchecks<F> {
    let tau_low = bindings.tau_low;
    let product_remainder_point = bindings.points.product_remainder_point().to_vec();
    let dimensions = TraceDimensions::new(crate::num::ilog2(trace_length));
    Stage3Sumchecks {
        shift: SpartanShift::new(dimensions, tau_low.clone(), product_remainder_point.clone()),
        instruction_input: InstructionInput::new(dimensions, product_remainder_point),
        registers_claim_reduction: RegistersClaimReduction::new(dimensions, tau_low),
    }
}
