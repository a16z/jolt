use jolt_claims::protocols::jolt::{
    geometry::{
        bytecode::read_raf_output_openings,
        claim_reductions::program_image,
        dimensions::JoltFormulaDimensions,
        ram,
        spartan::{
            outer_uniskip_opening, product_uniskip_opening, SpartanOuterDimensions,
            SpartanProductDimensions,
        },
    },
    JoltCommittedPolynomial, JoltOpeningId, JoltRelationId,
};
use jolt_claims::NoChallenges;
use jolt_crypto::VectorCommitment;
use jolt_field::JoltField;
use jolt_openings::VerifierCommitmentScheme;
use jolt_sumcheck::{receive_masked_rounds, DegreeSchedule, RoundWire, SumcheckDomainSpec};
use jolt_transcript::FieldTranscript;
use jolt_zk::masking::{MaskedVerifier, ZkError};

use super::{member_input, JoltResidual, ResolvedExpr};
use crate::preprocessing::JoltVerifierPreprocessing;
use crate::stages::{
    pow::{check_pow, PowSite, StagePowNonces},
    stage1::{outer_remainder::OuterRemainder, outputs::Stage1BatchSumchecks},
    stage2::{
        product_tau_low,
        product_uniskip::ProductUniskip,
        verify::{build_stage2_batch, stage2_raf_dimensions, ProductBindings},
    },
    stage3::verify::{build_stage3_batch, Stage3Bindings},
    stage4::{
        stage4_input_points_from_upstream, verify::build_stage4_batch, RamValCheckInitStructure,
    },
    stage5::{stage5_input_points_from_upstream, verify::build_stage5_batch},
    stage6a::{
        batch::Stage6aBuildParts,
        outputs::{Stage6aCarriedChallenges, Stage6aSumchecks},
    },
    stage6b::{
        batch::{Stage6bBuildParts, Stage6bDraws},
        outputs::{Stage6bOutputPoints, Stage6bSumchecks},
        stage6b_input_points_from_upstream,
    },
    stage7::{
        hamming_weight_claim_reduction::hamming_weight_claim_reduction_dimensions,
        verify::{build_stage7_from_references, ProgramReferences},
        Stage7OutputPoints,
    },
    uniskip::{draw_spartan_outer_tau, draw_spartan_product_tau_high, UniskipParams},
};
use crate::{CheckedInputs, ProofTranscriptConfig, VerifierError};

pub(super) struct Replay<F: JoltField> {
    pub(super) residual: JoltResidual<F>,
    pub(super) ram_init: RamValCheckInitStructure<F>,
    pub(super) stage6b: Stage6bOutputPoints<F>,
    pub(super) stage7: Stage7OutputPoints<F>,
}

fn uniskip<F, C, T>(
    params: UniskipParams,
    input: ResolvedExpr<F>,
    output: JoltOpeningId,
    channel: &mut MaskedVerifier<'_, '_, F, C, T>,
    residual: &mut JoltResidual<F>,
) -> Result<F, VerifierError>
where
    F: JoltField,
    T: FieldTranscript<F>,
{
    let degrees = DegreeSchedule::uniform(1, params.degree());
    let rounds = receive_masked_rounds(&degrees, RoundWire::Full, channel)?;
    let challenge = rounds
        .first()
        .ok_or(ZkError::InvalidRelation {
            reason: "missing masked uni-skip round",
        })?
        .challenge;
    residual.record([output.into()], channel.receive_private(1)?)?;
    let domain = SumcheckDomainSpec::centered_integer(params.domain_size());
    residual.push_uniskip(degrees, rounds, domain, input, output.into());
    Ok(challenge)
}

pub(super) fn replay<PCS, VC, C, T>(
    checked: &CheckedInputs,
    preprocessing: &JoltVerifierPreprocessing<PCS, VC>,
    config: &ProofTranscriptConfig,
    nonces: &StagePowNonces,
    dimensions: &JoltFormulaDimensions,
    channel: &mut MaskedVerifier<'_, '_, PCS::Field, C, T>,
) -> Result<Replay<PCS::Field>, VerifierError>
where
    PCS: VerifierCommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
    T: FieldTranscript<PCS::Field>,
{
    let log_t = dimensions.trace.log_t();
    let mut residual = JoltResidual::new();

    check_pow(PowSite::Stage1Tau, nonces, channel.transcript())?;
    let tau = draw_spartan_outer_tau(channel.transcript(), log_t)?;
    let challenge = uniskip(
        UniskipParams::spartan_outer(),
        ResolvedExpr::zero(),
        outer_uniskip_opening(),
        channel,
        &mut residual,
    )?;
    let batch = Stage1BatchSumchecks {
        outer_remainder: OuterRemainder::new(SpartanOuterDimensions::rv64(log_t), tau, challenge),
    };
    check_pow(PowSite::Stage1, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let stage1 = batch.verify_masked(
        &batch.empty_input_points(),
        &challenges,
        channel,
        &mut residual,
    )?;
    let stage1_remainder = stage1.remainder_point();

    let raf_dimensions = stage2_raf_dimensions(checked, config.rw_config)?;
    let tau_low = product_tau_low(&stage1_remainder, log_t)?;
    check_pow(PowSite::Stage2TauHigh, nonces, channel.transcript())?;
    let tau_high = draw_spartan_product_tau_high(channel.transcript())?;
    let product = ProductUniskip::new(
        SpartanProductDimensions::new(log_t),
        tau_high,
        checked.public_io.panic,
    );
    let challenge = uniskip(
        UniskipParams::spartan_product(),
        member_input(&product, &NoChallenges::default())?,
        product_uniskip_opening(),
        channel,
        &mut residual,
    )?;
    let batch = build_stage2_batch(
        checked,
        raf_dimensions,
        ProductBindings {
            tau_low: &tau_low,
            tau_high,
            challenge,
        },
    )?;
    check_pow(PowSite::Stage2, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let stage2 = batch.verify_masked(
        &batch.empty_input_points(),
        &challenges,
        channel,
        &mut residual,
    )?;

    let batch = build_stage3_batch(
        checked.trace_length,
        Stage3Bindings {
            tau_low,
            points: &stage2,
        },
    );
    check_pow(PowSite::Stage3, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let stage3 = batch.verify_masked(
        &batch.empty_input_points(),
        &challenges,
        channel,
        &mut residual,
    )?;

    let (batch, ram_init) = build_stage4_batch(checked, preprocessing, config.rw_config, &stage2)?;
    let staged = ram_init
        .advice_blocks
        .iter()
        .map(|(kind, _)| ram::val_check_advice_opening(*kind))
        .chain(
            ram_init
                .program_image_point
                .as_ref()
                .map(|_| program_image::ram_val_check_contribution_opening()),
        )
        .map(Into::into)
        .collect::<Vec<_>>();
    residual.record_staged(&staged, channel.receive_private(staged.len())?)?;
    check_pow(PowSite::Stage4, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let inputs = stage4_input_points_from_upstream(&stage2, &stage3, &ram_init);
    let stage4 = batch.verify_masked(&inputs, &challenges, channel, &mut residual)?;

    let batch = build_stage5_batch(checked.ram_K, dimensions);
    check_pow(PowSite::Stage5, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let inputs = stage5_input_points_from_upstream(&stage2, &stage4);
    let stage5 = batch.verify_masked(&inputs, &challenges, channel, &mut residual)?;

    let stage1_cycle_binding = stage1.cycle_binding_checked(JoltRelationId::BytecodeReadRaf)?;
    let entry_bytecode_index = preprocessing
        .program
        .entry_bytecode_index_checked(JoltRelationId::BytecodeReadRaf)?;
    let committed_program = checked.precommitted.bytecode.is_some();
    let committed_chunk_bits = config.one_hot_config.committed_chunk_bits();
    let batch = Stage6aSumchecks::build_from_parts(Stage6aBuildParts {
        formula_dimensions: dimensions,
        committed_chunk_bits,
        committed_program,
        entry_bytecode_index,
        stage1_cycle_binding: &stage1_cycle_binding,
        stage2_points: &stage2,
        stage3_points: &stage3,
        stage4_points: &stage4,
        stage5_points: &stage5,
    })?;
    check_pow(PowSite::Stage6a, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let carried = Stage6aCarriedChallenges::from(&challenges);
    let stage6a = batch.verify_masked(
        &batch.empty_input_points(),
        &challenges,
        channel,
        &mut residual,
    )?;

    check_pow(PowSite::Stage6b, nonces, channel.transcript())?;
    let draws = Stage6bDraws::draw(channel.transcript(), committed_program)?;
    let batch = Stage6bSumchecks::build_from_parts(Stage6bBuildParts {
        formula_dimensions: dimensions,
        ram_log_k: crate::num::ilog2(checked.ram_K),
        committed_chunk_bits,
        precommitted: &checked.precommitted,
        entry_bytecode_index,
        bytecode_table_rows: preprocessing
            .program
            .as_full()
            .map(|program| program.bytecode.bytecode.as_slice()),
        carried: &carried,
        eta: draws.eta,
        stage1_cycle_binding,
        stage2_points: &stage2,
        stage3_points: &stage3,
        stage4_points: &stage4,
        stage5_points: &stage5,
        stage6a_points: &stage6a,
        address_val_stages: Vec::new(),
    })?;
    let challenges = batch.cycle_challenges(&carried, &draws);
    let inputs = stage6b_input_points_from_upstream(&batch, &stage2, &stage4, &stage5);
    let stage6b = batch.verify_masked(&inputs, &challenges, channel, &mut residual)?;

    if let Some(booleanity_point) = stage6b.booleanity_opening_point() {
        let bytecode_ids = read_raf_output_openings(dimensions.bytecode_read_raf).bytecode_ra;
        for (index, (id, point)) in bytecode_ids
            .into_iter()
            .zip(&stage6b.bytecode_read_raf.bytecode_ra)
            .enumerate()
        {
            if point.as_slice() == booleanity_point {
                let alias = JoltOpeningId::committed(
                    JoltCommittedPolynomial::BytecodeRa(index),
                    JoltRelationId::Booleanity,
                );
                residual.check_alias(alias.into(), id.into());
            }
        }
    }

    let hamming =
        hamming_weight_claim_reduction_dimensions(dimensions.ra_layout, committed_chunk_bits)?;
    let program = ProgramReferences::project(
        batch
            .bytecode_reduction
            .as_ref()
            .map(|reduction| reduction.weights()),
        ram_init.program_image_point.as_deref(),
    )?;
    let batch = build_stage7_from_references(hamming, &checked.precommitted, &stage6b, program)?;
    check_pow(PowSite::Stage7, nonces, channel.transcript())?;
    let challenges = batch.draw_challenges(channel.transcript())?;
    let stage7 = batch.verify_masked(
        &batch.empty_input_points(),
        &challenges,
        channel,
        &mut residual,
    )?;

    Ok(Replay {
        residual,
        ram_init,
        stage6b,
        stage7,
    })
}
