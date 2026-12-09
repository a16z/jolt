use super::*;

use jolt_claims::protocols::jolt::relations::claim_reductions::bytecode::AddressPhase as BytecodeAddressPhase;

pub(super) fn add_stage7<PCS, VC, ZkProof>(
    input: &BlindFoldInputs<'_, PCS, VC, ZkProof>,
    builder: Builder<PCS::Field, VC::Output>,
    values: &mut SourceValues<PCS::Field>,
) -> Result<Builder<PCS::Field, VC::Output>, VerifierError>
where
    PCS: CommitmentScheme,
    VC: VectorCommitment<Field = PCS::Field>,
    VC::Output: Clone,
{
    let formula_dimensions = formula_dimensions(input)?;
    let hamming_dimensions = hamming_weight::HammingWeightClaimReductionDimensions::new(
        formula_dimensions.ra_layout,
        input.proof.one_hot_config.committed_chunk_bits(),
    );
    let hamming_claims =
        relations::claim_reductions::hamming_weight::ClaimReduction::new(hamming_dimensions);
    let trusted_layout = advice_layout(input, JoltAdviceKind::Trusted);
    let trusted_claims = trusted_layout.as_ref().and_then(|layout| {
        layout.dimensions().has_address_phase().then(|| {
            relations::claim_reductions::advice::TrustedAddressPhase::new(layout.dimensions())
        })
    });
    let untrusted_layout = advice_layout(input, JoltAdviceKind::Untrusted);
    let untrusted_claims = untrusted_layout.as_ref().and_then(|layout| {
        layout.dimensions().has_address_phase().then(|| {
            relations::claim_reductions::advice::UntrustedAddressPhase::new(layout.dimensions())
        })
    });
    let bytecode_reduction_layout = input.checked.precommitted.bytecode.clone();
    let program_image_reduction_layout = input.checked.precommitted.program_image.clone();
    let bytecode_reduction_claims = bytecode_reduction_layout.as_ref().and_then(|layout| {
        layout
            .dimensions()
            .has_address_phase()
            .then(|| BytecodeAddressPhase::new(layout.dimensions()))
    });
    let program_image_reduction_claims =
        program_image_reduction_layout.as_ref().and_then(|layout| {
            layout.dimensions().has_address_phase().then(|| {
                relations::claim_reductions::program_image::AddressPhase::new(layout.dimensions())
            })
        });

    let gamma = input.stage7.challenges.hamming_weight_claim_reduction.gamma;
    values.public(
        VerifierPublicId::Challenge(JoltChallengeId::from(
            HammingWeightClaimReductionChallenge::Gamma,
        )),
        gamma,
    )?;
    let hamming_input = hamming_claims.input_expression::<PCS::Field>();
    let hamming_output = hamming_claims.factored_output_expression::<PCS::Field>();
    let hamming_sources = hamming_input
        .terms
        .iter()
        .flat_map(|term| &term.factors)
        .chain(hamming_output.sources());
    for &source in hamming_sources {
        if let Source::Derived(
            id @ JoltDerivedId::HammingWeightClaimReduction(
                HammingWeightClaimReductionPublic::GammaPow(exponent),
            ),
        ) = source
        {
            values.public(id, hamming_weight::gamma_pow(gamma, exponent))?;
        }
    }
    let hamming_point = input
        .stage7
        .batch_consistency
        .try_instance_point(hamming_claims.rounds())
        .map_err(|error| {
            stage_sumcheck_error(JoltRelationId::HammingWeightClaimReduction, error)
        })?;
    let rho_rev = hamming_point.iter().rev().copied().collect::<Vec<_>>();
    let booleanity_opening = input
        .stage6b
        .output_points
        .booleanity_opening_point()
        .ok_or_else(|| VerifierError::StageClaimPublicInputFailed {
            stage: JoltRelationId::HammingWeightClaimReduction,
            reason: "Stage 6 booleanity produced no opening point".to_string(),
        })?;
    let booleanity_r_address = point_prefix(
        booleanity_opening,
        hamming_dimensions.log_k_chunk,
        JoltRelationId::HammingWeightClaimReduction,
    )?;
    values.public(
        JoltDerivedId::from(HammingWeightClaimReductionPublic::EqBooleanity),
        try_eq_mle(&rho_rev, booleanity_r_address)
            .map_err(|error| public_error(JoltRelationId::HammingWeightClaimReduction, error))?,
    )?;
    let virtualization_points = stage6_virtualization_points(input, hamming_dimensions)?;
    for (index, point) in virtualization_points.iter().enumerate() {
        values.public(
            JoltDerivedId::from(HammingWeightClaimReductionPublic::EqVirtualization(index)),
            try_eq_mle(&rho_rev, point).map_err(|error| {
                public_error(JoltRelationId::HammingWeightClaimReduction, error)
            })?,
        )?;
    }
    // The stage-7 ZK output no longer carries each address phase's sumcheck point;
    // recompute the prefix-aligned point from the committed consistency, matching
    // `try_instance_point_at(0, rounds)` in the verifier's ZK arm.
    let address_phase_point = |rounds: usize, stage| {
        input
            .stage7
            .batch_consistency
            .try_instance_point_at(0, rounds)
            .map_err(|error| stage_sumcheck_error(stage, error))
    };
    if let (Some(layout), Some(claim)) = (trusted_layout.as_ref(), trusted_claims.as_ref()) {
        let point = address_phase_point(claim.rounds(), JoltRelationId::AdviceClaimReduction)?;
        add_advice_address_publics(input, values, layout, JoltAdviceKind::Trusted, &point)?;
    }
    if let (Some(layout), Some(claim)) = (untrusted_layout.as_ref(), untrusted_claims.as_ref()) {
        let point = address_phase_point(claim.rounds(), JoltRelationId::AdviceClaimReduction)?;
        add_advice_address_publics(input, values, layout, JoltAdviceKind::Untrusted, &point)?;
    }
    if let (Some(layout), Some(claim)) = (
        bytecode_reduction_layout.as_ref(),
        bytecode_reduction_claims.as_ref(),
    ) {
        let point = address_phase_point(claim.rounds(), JoltRelationId::BytecodeClaimReduction)?;
        add_bytecode_reduction_address_publics(input, values, layout, &point)?;
    }
    if let (Some(layout), Some(claim)) = (
        program_image_reduction_layout.as_ref(),
        program_image_reduction_claims.as_ref(),
    ) {
        let point =
            address_phase_point(claim.rounds(), JoltRelationId::ProgramImageClaimReduction)?;
        add_program_image_reduction_address_publics(input, values, layout, &point)?;
    }

    let output_openings = hamming_weight::claim_reduction_output_openings(hamming_dimensions);
    let mut output_ids = composite_ids(output_openings.all());
    let mut claims = vec![relation_claim(&hamming_claims)];
    if let Some(claim) = trusted_claims {
        claims.push(relation_claim(&claim));
        output_ids.push(advice::final_advice_opening(JoltAdviceKind::Trusted).into());
    }
    if let Some(claim) = untrusted_claims {
        claims.push(relation_claim(&claim));
        output_ids.push(advice::final_advice_opening(JoltAdviceKind::Untrusted).into());
    }
    if let Some(claim) = bytecode_reduction_claims {
        claims.push(relation_claim(&claim));
        output_ids.push(bytecode_reduction::final_program_bytecode_opening().into());
    }
    if let Some(claim) = program_image_reduction_claims {
        claims.push(relation_claim(&claim));
        output_ids.push(program_image::final_program_image_opening().into());
    }
    add_batched_stage(
        builder,
        "stage7.batch",
        hamming_claims.domain(),
        &claims,
        &input.stage7.batch_consistency,
        &input.stage7.batch_output_claims,
        values,
        output_ids,
        Vec::new(),
    )
}
