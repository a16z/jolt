#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::FieldRegistersTraceDimensions;
use jolt_claims::protocols::jolt::{
    geometry::{
        dimensions::TraceDimensions, ram::RamRafEvaluationDimensions,
        spartan::SpartanProductDimensions,
    },
    JoltReadWriteConfig, JoltRelationId,
};
use jolt_claims::NoChallenges;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_openings::VerifierCommitmentScheme;
use jolt_program::preprocess::PublicIoMemory;
use jolt_transcript::FieldTranscript;

#[cfg(feature = "field-inline")]
use super::field_registers_claim_reduction::{
    field_registers_claim_reduction_input_values_from_upstream, FieldRegistersClaimReduction,
};
use super::{
    instruction_claim_reduction::{
        instruction_claim_reduction_input_values_from_upstream, InstructionClaimReduction,
    },
    outputs::{
        Stage2BatchInputClaims, Stage2BatchSumchecks, Stage2ClearOutput, Stage2Output,
        Stage2ZkOutput,
    },
    product_remainder::{product_remainder_input_values_from_uniskip_output, ProductRemainder},
    product_uniskip::{product_uniskip_input_values_from_stage1, ProductUniskip},
    ram_output_check::{RamOutputCheck, RamOutputCheckInputClaims},
    ram_raf_evaluation::{ram_raf_evaluation_input_values_from_upstream, RamRafEvaluation},
    ram_read_write_checking::{ram_read_write_input_values_from_upstream, RamReadWriteChecking},
};
use crate::{
    proof::JoltProof,
    stages::{
        pow::{check_pow, PowSite},
        relations::ConcreteSumcheck,
        stage1::{Stage1ClearOutput, Stage1Output},
        uniskip,
        zk::committed,
    },
    verifier::CheckedInputs,
    VerifierError,
};

/// The product uni-skip step's outputs: the tau bindings and the uni-skip
/// reduction challenge are extracted mode-agnostically (clear: the single-entry
/// reduction point; ZK: the committed round challenge) so the batch relations —
/// `ProductRemainder::new` in particular — can be built before the mode branch.
struct ProductUniskipStep<F: JoltField, C> {
    tau_low: Vec<F>,
    tau_high: F,
    challenge: F,
    verified: ProductUniskipVerified<F, C>,
}

pub(crate) struct ProductBindings<'a, F> {
    pub(crate) tau_low: &'a [F],
    pub(crate) tau_high: F,
    pub(crate) challenge: F,
}

enum ProductUniskipVerified<F: JoltField, C> {
    Clear,
    Zk(uniskip::UniskipZk<F, C>),
}

/// Assemble the stage-2 batch consumed opening *values* from the upstream clear outputs into
/// the generated `Stage2BatchInputClaims` aggregate. Each per-relation `*_from_upstream`
/// helper wires which upstream opening feeds which downstream input. The product-remainder
/// input is the product uni-skip's output claim (a separate stage-2 sub-sumcheck), not an
/// upstream stage's opening.
pub fn stage2_batch_input_values_from_upstream<F: JoltField>(
    stage1: &Stage1ClearOutput<F>,
    product_uniskip_output_claim: F,
) -> Stage2BatchInputClaims<F> {
    Stage2BatchInputClaims {
        ram_read_write: ram_read_write_input_values_from_upstream(stage1),
        product_remainder: product_remainder_input_values_from_uniskip_output(
            product_uniskip_output_claim,
        ),
        instruction_claim_reduction: instruction_claim_reduction_input_values_from_upstream(stage1),
        #[cfg(feature = "field-inline")]
        field_registers_claim_reduction: field_registers_claim_reduction_input_values_from_upstream(
            stage1,
        ),
        ram_raf_evaluation: ram_raf_evaluation_input_values_from_upstream(stage1),
        ram_output_check: RamOutputCheckInputClaims::default(),
    }
}

#[jolt_verifier_derive::fs_scope(Stage2)]
pub fn verify<PCS, VC, T, ZkProof>(
    checked: &CheckedInputs,
    proof: &JoltProof<PCS, VC, ZkProof>,
    transcript: &mut T,
    stage1: &Stage1Output<PCS::Field, VC::Output>,
) -> Result<Stage2Output<PCS::Field, VC::Output>, VerifierError>
where
    PCS: VerifierCommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
    T: FieldTranscript<PCS::Field>,
{
    match (checked.zk, stage1) {
        (true, Stage1Output::Clear(_)) => {
            return Err(VerifierError::ExpectedCommittedProof { field: "stage1" });
        }
        (false, Stage1Output::Zk(_)) => {
            return Err(VerifierError::ExpectedClearProof { field: "stage1" });
        }
        _ => {}
    }

    let raf_dimensions = stage2_raf_dimensions(checked, proof.rw_config)?;
    let uniskip =
        verify_product_uniskip::<PCS, VC, T, ZkProof>(checked, proof, transcript, stage1)?;
    let sumchecks = build_stage2_batch(
        checked,
        raf_dimensions,
        ProductBindings {
            tau_low: &uniskip.tau_low,
            tau_high: uniskip.tau_high,
            challenge: uniskip.challenge,
        },
    )?;

    // Draw each relation's challenges in declaration order: the RAM read-write gamma, the
    // instruction claim-reduction gamma, under `field-inline` the field-inline claim-reduction
    // gamma (each a single `challenge()`), then the RAM output-check address reference
    // point (the last member's `draw_challenges` override — one raw `challenge()` per RAM
    // address variable, landing after the gammas as the inline draw did). The drawn challenges
    // feed the input/output claims and populate the stage aggregate carried downstream.
    check_pow(PowSite::Stage2, &proof.stages.pow_nonces, transcript)?;
    let challenges = sumchecks.draw_challenges(transcript)?;

    let input_points = sumchecks.empty_input_points();

    if checked.zk {
        let ProductUniskipVerified::Zk(product_uniskip) = uniskip.verified else {
            return Err(VerifierError::ExpectedCommittedProof {
                field: "stage2_uni_skip_first_round_proof",
            });
        };
        let consistency = sumchecks.verify_zk(&proof.stages.stage2_sumcheck_proof, transcript)?;
        // Both modes omit aliases from the canonical member output rows.
        let output_claim_count = sumchecks.output_claim_count();
        let batch_output_claims = committed::verify_output_claim_commitments(
            checked,
            &proof.stages.stage2_sumcheck_proof,
            "stage2_sumcheck_proof",
            output_claim_count,
            JoltRelationId::RamReadWriteChecking,
        )?;
        let output_points =
            sumchecks.derive_opening_points(&consistency.challenges(), &input_points)?;

        return Ok(Stage2Output::Zk(Stage2ZkOutput {
            challenges,
            product_uniskip_challenge: uniskip.challenge,
            product_tau_low: uniskip.tau_low,
            product_tau_high: uniskip.tau_high,
            product_uniskip_consistency: product_uniskip.consistency,
            product_uniskip_output_claims: product_uniskip.output_claims,
            batch_consistency: consistency,
            batch_output_claims,
            output_points,
        }));
    }

    let ProductUniskipVerified::Clear = uniskip.verified else {
        return Err(VerifierError::ExpectedClearProof {
            field: "stage2_uni_skip_first_round_proof",
        });
    };
    let stage1 = stage1.clear()?;
    let claims = &proof.clear_claims()?.stage2;
    sumchecks.validate_output_claims(&claims.batch_outputs)?;

    let input_values =
        stage2_batch_input_values_from_upstream(stage1, claims.product_uniskip_output_claim);

    let output_points = sumchecks.verify_clear(
        &input_values,
        &input_points,
        &challenges,
        &claims.batch_outputs,
        &proof.stages.stage2_sumcheck_proof,
        transcript,
        2,
    )?;

    sumchecks.append_output_claims(transcript, &claims.batch_outputs);

    Ok(Stage2Output::Clear(Stage2ClearOutput {
        output_values: claims.batch_outputs.clone(),
        output_points,
        product_tau_low: uniskip.tau_low,
    }))
}

/// The product uni-skip's low binding tau_low: the tail (`[1..]`) of stage
/// 1's raw remainder point, reversed. Shared by `verify_product_uniskip` and
/// the prove-side stage-2 recipe, so the derivation cannot drift.
pub fn product_tau_low<F: JoltField>(
    stage1_remainder: &[F],
    log_t: usize,
) -> Result<Vec<F>, VerifierError> {
    let mut tau_low = stage1_remainder
        .get(1..)
        .ok_or_else(|| VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", JoltRelationId::SpartanProductVirtualization),
            reason: "Stage 1 remainder challenge vector is empty".to_string(),
        })?
        .to_vec();
    if tau_low.len() != log_t {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", JoltRelationId::SpartanProductVirtualization),
            reason: format!(
                "Stage 1 remainder challenge tail length mismatch: expected {log_t}, got {}",
                tau_low.len()
            ),
        });
    }
    tau_low.reverse();
    Ok(tau_low)
}

fn verify_product_uniskip<PCS, VC, T, ZkProof>(
    checked: &CheckedInputs,
    proof: &JoltProof<PCS, VC, ZkProof>,
    transcript: &mut T,
    stage1: &Stage1Output<PCS::Field, VC::Output>,
) -> Result<ProductUniskipStep<PCS::Field, VC::Output>, VerifierError>
where
    PCS: VerifierCommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
    T: FieldTranscript<PCS::Field>,
{
    let log_t = crate::num::ilog2(checked.trace_length);
    let product_dimensions = SpartanProductDimensions::new(log_t);
    let tau_low = product_tau_low(&stage1.remainder_point(), log_t)?;

    check_pow(PowSite::Stage2TauHigh, &proof.stages.pow_nonces, transcript)?;
    let tau_high = uniskip::draw_spartan_product_tau_high(transcript)?;
    let uniskip_params = uniskip::UniskipParams::spartan_product();
    match stage1 {
        Stage1Output::Clear(stage1) => {
            let claims = &proof.clear_claims()?.stage2;
            let uniskip_relation =
                ProductUniskip::new(product_dimensions, tau_high, checked.public_io.panic);
            let uniskip_input_values = product_uniskip_input_values_from_stage1(stage1);
            let uniskip_input_claim =
                uniskip_relation.input_claim(&uniskip_input_values, &NoChallenges::default())?;

            let challenge = uniskip::verify_clear(
                &proof.stages.stage2_uni_skip_first_round_proof,
                &uniskip_params,
                uniskip_input_claim,
                claims.product_uniskip_output_claim,
                transcript,
            )?;
            Ok(ProductUniskipStep {
                tau_low,
                tau_high,
                challenge,
                verified: ProductUniskipVerified::Clear,
            })
        }
        Stage1Output::Zk(_) => {
            let verified = uniskip::verify_zk(
                checked,
                &proof.stages.stage2_uni_skip_first_round_proof,
                &uniskip_params,
                transcript,
            )?;
            Ok(ProductUniskipStep {
                tau_low,
                tau_high,
                challenge: verified.challenge,
                verified: ProductUniskipVerified::Zk(verified),
            })
        }
    }
}

pub(crate) fn stage2_raf_dimensions(
    checked: &CheckedInputs,
    rw_config: JoltReadWriteConfig,
) -> Result<RamRafEvaluationDimensions, VerifierError> {
    let trace_bits = crate::num::ilog2(checked.trace_length);
    let address_bits = crate::num::ilog2(checked.ram_K);
    RamRafEvaluationDimensions::try_from(rw_config.ram_dimensions(trace_bits, address_bits))
        .map_err(|error| VerifierError::StageClaimPublicInputFailed {
            stage: JoltRelationId::RamRafEvaluation,
            reason: error.to_string(),
        })
}

pub(crate) fn build_stage2_batch<F: JoltField>(
    checked: &CheckedInputs,
    raf_dimensions: RamRafEvaluationDimensions,
    product: ProductBindings<'_, F>,
) -> Result<Stage2BatchSumchecks<F>, VerifierError> {
    let tau_low = product.tau_low;
    let read_write_dimensions = raf_dimensions.read_write();
    let trace_bits = read_write_dimensions.log_t();
    let address_bits = read_write_dimensions.log_k();
    let trace_dimensions = TraceDimensions::new(trace_bits);
    let product_dimensions = SpartanProductDimensions::new(trace_bits);
    let lowest_address = checked.public_io.memory_layout.get_lowest_address();
    let public_memory = PublicIoMemory::new(&checked.public_io).map_err(|error| {
        VerifierError::StageClaimPublicInputFailed {
            stage: JoltRelationId::RamOutputCheck,
            reason: error.to_string(),
        }
    })?;
    Ok(Stage2BatchSumchecks {
        ram_read_write: RamReadWriteChecking::new(
            read_write_dimensions,
            address_bits,
            tau_low.to_vec(),
            checked.write_protected_word_intervals.clone(),
        ),
        product_remainder: ProductRemainder::new(
            product_dimensions,
            product.challenge,
            product.tau_high,
            tau_low.to_vec(),
        ),
        instruction_claim_reduction: InstructionClaimReduction::new(
            trace_dimensions,
            tau_low.to_vec(),
        ),
        #[cfg(feature = "field-inline")]
        field_registers_claim_reduction: FieldRegistersClaimReduction::new(
            FieldRegistersTraceDimensions::new(trace_bits),
            tau_low.to_vec(),
        ),
        ram_raf_evaluation: RamRafEvaluation::new(
            read_write_dimensions,
            raf_dimensions,
            address_bits,
            lowest_address,
            tau_low.to_vec(),
        ),
        ram_output_check: RamOutputCheck::new(read_write_dimensions, public_memory),
    })
}
