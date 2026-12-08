use std::sync::Arc;

use jolt_akita::{
    whiteout::{AkitaWhiteoutOpening, AkitaWhiteoutSetup, AkitaWhiteoutShape},
    AkitaCommitment, AkitaField, AkitaProverHint, AkitaScheduleArtifacts, AkitaScheme,
};
use jolt_claims::protocols::jolt::{lattice::packing::PrefixPackedObjectPlan, JoltRelationId};
use jolt_field::Ring;
use jolt_poly::Polynomial;
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_verifier::{
    stages::{formula_dimensions_from_parts, zk::whiteout::GroupPlans},
    ProofTranscriptConfig, VerifierError,
};
use jolt_zk::masking::{MaskedGroupOpening, ZkError};

use crate::{
    akita::{
        preprocessing::{preprocess_committed_objects, AkitaProverPreprocessing},
        witness::{commit_direct_objects, AdviceObject, DirectProgramObject},
    },
    PreprocessingError, ProverConfig, ProverError,
};

pub fn preprocess_committed(
    schedules: &Arc<AkitaScheduleArtifacts>,
    setup: &AkitaWhiteoutSetup,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    let invalid_program = |reason| PreprocessingError::InvalidCommittedProgram { reason };
    preprocess_committed_objects(
        schedules,
        program,
        config,
        untrusted_advice,
        trusted_advice,
        |program, layout| {
            let (plans, shape) = shape_for(
                setup,
                program,
                config,
                (untrusted_advice, trusted_advice),
                true,
            )
            .map_err(|error| invalid_program(error.to_string()))?;
            let offset = usize::from(plans.untrusted_advice.is_some())
                + usize::from(plans.trusted_advice.is_some())
                + usize::from(cfg!(feature = "field-inline"));
            commit_direct_objects(
                program,
                config.trace_polynomial_order,
                layout,
                |index, plan, coefficients| {
                    let (commitment, hint) =
                        commit_words(&shape, offset + index, plan, coefficients)?;
                    Ok(DirectProgramObject {
                        plan: plan.clone(),
                        commitment,
                        hint,
                    })
                },
            )
            .map_err(|error| invalid_program(error.to_string()))
        },
    )
}

pub fn commit_trusted_advice(
    setup: &AkitaWhiteoutSetup,
    preprocessing: &AkitaProverPreprocessing,
    config: &ProverConfig,
    untrusted_present: bool,
    bytes: &[u8],
) -> Result<AdviceObject<AkitaScheme>, PreprocessingError> {
    let invalid_advice = |reason| PreprocessingError::InvalidAdvice { reason };
    let program = preprocessing
        .program_arc()
        .ok_or_else(|| invalid_advice("missing prover program".into()))?;
    let (plans, shape) = shape_for(
        setup,
        &program,
        config,
        (untrusted_present, true),
        preprocessing.committed_program.is_some(),
    )
    .map_err(|error| invalid_advice(error.to_string()))?;
    let max_bytes = usize::try_from(program.memory_layout.max_trusted_advice_size)
        .map_err(|error| invalid_advice(error.to_string()))?;
    let plan = plans
        .trusted_advice
        .ok_or_else(|| invalid_advice("missing Whiteout advice layout".into()))?;
    let (commitment, hint) = commit_advice(
        &shape,
        usize::from(untrusted_present),
        &plan,
        bytes,
        max_bytes,
    )
    .map_err(|error| invalid_advice(error.to_string()))?;
    Ok(AdviceObject {
        plan,
        commitment,
        hint,
    })
}

fn shape_for(
    setup: &AkitaWhiteoutSetup,
    program: &JoltProgramPreprocessing,
    config: &ProverConfig,
    advice: (bool, bool),
    committed_program: bool,
) -> Result<(GroupPlans, Arc<AkitaWhiteoutShape>), VerifierError> {
    let bytecode_len = program.bytecode.code_size;
    let dimensions = formula_dimensions_from_parts(
        config.one_hot_config,
        config.trace_length.ilog2() as usize,
        bytecode_len,
        config.ram_K,
        JoltRelationId::HammingWeightClaimReduction,
    )?;
    let transcript_config = ProofTranscriptConfig {
        rw_config: config.rw_config,
        one_hot_config: config.one_hot_config,
        trace_polynomial_order: config.trace_polynomial_order,
    };
    let plans = GroupPlans::from_shape(
        &transcript_config,
        &dimensions,
        &program.memory_layout,
        advice,
        committed_program.then_some((bytecode_len, program.ram.bytecode_words.len())),
    )?;
    let shape = AkitaWhiteoutOpening::shape(setup, &plans.shape())?;
    Ok((plans, shape))
}

pub(super) fn commit_advice(
    shape: &AkitaWhiteoutShape,
    index: usize,
    plan: &PrefixPackedObjectPlan,
    advice: &[u8],
    max_bytes: usize,
) -> Result<(AkitaCommitment, AkitaProverHint), ProverError<AkitaField>> {
    let words = common::advice::canonical_advice_words(advice, max_bytes).map_err(|error| {
        VerifierError::FinalOpeningBatchFailed {
            reason: error.to_string(),
        }
    })?;
    commit_words(
        shape,
        index,
        plan,
        words.into_iter().map(AkitaField::from_u64).collect(),
    )
}

fn commit_words(
    shape: &AkitaWhiteoutShape,
    index: usize,
    plan: &PrefixPackedObjectPlan,
    mut values: Vec<AkitaField>,
) -> Result<(AkitaCommitment, AkitaProverHint), ProverError<AkitaField>> {
    let len = 1usize << plan.packing().packed_num_vars();
    if values.len() > len {
        return Err(VerifierError::from(ZkError::InvalidRelation {
            reason: "object exceeds the Whiteout commitment domain",
        })
        .into());
    }
    values.resize(len, AkitaField::default());
    shape
        .commit_group(index, plan.layout_digest(), &[Polynomial::new(values)])
        .map_err(VerifierError::from)
        .map_err(Into::into)
}
