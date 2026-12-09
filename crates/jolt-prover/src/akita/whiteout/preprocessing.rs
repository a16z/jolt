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
    config::JOLT_VERIFIER_CONFIG,
    stages::{
        formula_dimensions_from_parts,
        zk::whiteout::{pad_layout_from_preprocessing, GroupPlans, PadSchedule, WhiteoutStatement},
    },
    CommittedProgramPreprocessing, JoltVerifierPreprocessing, ProgramPreprocessing,
    ProofTranscriptConfig, VerifierError,
};
use jolt_zk::masking::ZkError;

use crate::{
    akita::{
        preprocessing::{AkitaProverPreprocessing, AkitaVerifierPreprocessing},
        witness::{commit_direct_objects, AdviceObject, DirectProgramObject},
    },
    CommittedProgramProverData, JoltProverPreprocessing, PreprocessingError, ProverConfig,
    ProverError,
};

pub fn preprocess_full(
    schedules: &Arc<AkitaScheduleArtifacts>,
    setup: &AkitaWhiteoutSetup,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    let advice = (untrusted_advice, trusted_advice);
    let (plans, shape) = shape_for(setup, &program, config, advice, false)?;
    let (pcs_setup, verifier_setup) =
        shape.witness_setup(Arc::clone(schedules), plans.trace.layout_digest())?;
    let preprocessing = JoltProverPreprocessing {
        verifier: JoltVerifierPreprocessing::new(
            ProgramPreprocessing::Full(Arc::new(program)),
            verifier_setup,
            None,
        )?,
        pcs_setup,
        committed_program: None,
    };
    prepare_prover(
        &preprocessing.verifier,
        setup,
        config,
        untrusted_advice,
        trusted_advice,
    )?;
    Ok(preprocessing)
}

pub fn preprocess_committed(
    schedules: &Arc<AkitaScheduleArtifacts>,
    setup: &AkitaWhiteoutSetup,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    let invalid_program = |reason| PreprocessingError::InvalidCommittedProgram { reason };
    crate::preprocessing::validate_committed_mode(&program)?;
    let meta = program
        .metadata()
        .ok_or_else(|| invalid_program("bytecode preprocessing has no valid code region".into()))?;
    let trace_order = config.trace_polynomial_order;
    let advice = (untrusted_advice, trusted_advice);
    let (plans, shape) = shape_for(setup, &program, config, advice, true)?;
    let layout = plans
        .program
        .as_ref()
        .ok_or_else(|| invalid_program("missing Akita ZK committed program packing plan".into()))?;
    let offset =
        usize::from(advice.0) + usize::from(advice.1) + usize::from(cfg!(feature = "field-inline"));
    let direct_program = commit_direct_objects::<AkitaScheme>(
        &program,
        trace_order,
        layout,
        |index, plan, coefficients| {
            let (commitment, hint) = commit_words(&shape, offset + index, plan, coefficients)?;
            Ok(DirectProgramObject {
                plan: plan.clone(),
                commitment,
                hint,
            })
        },
    )
    .map_err(|error| invalid_program(error.to_string()))?;
    let (pcs_setup, verifier_setup) =
        shape.witness_setup(Arc::clone(schedules), plans.trace.layout_digest())?;
    let public = CommittedProgramPreprocessing {
        meta,
        memory_layout: program.memory_layout.clone(),
        max_padded_trace_length: program.max_padded_trace_length,
        bytecode_commitment: direct_program.bytecode.commitment.clone(),
        program_image_commitment: direct_program.program_image.commitment.clone(),
        trace_order,
    };
    let preprocessing = JoltProverPreprocessing {
        verifier: JoltVerifierPreprocessing::new(
            ProgramPreprocessing::Committed(public),
            verifier_setup,
            None,
        )?,
        pcs_setup,
        committed_program: Some(CommittedProgramProverData {
            full: Arc::new(program),
            direct_program,
            trace_order,
        }),
    };
    prepare_prover(
        &preprocessing.verifier,
        setup,
        config,
        untrusted_advice,
        trusted_advice,
    )?;
    Ok(preprocessing)
}

fn prepare_prover(
    preprocessing: &AkitaVerifierPreprocessing,
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<(), VerifierError> {
    let (shape, schedule) = prepare_shape(
        preprocessing,
        setup,
        config,
        (untrusted_advice, trusted_advice),
    )?;
    shape.prepare_tail_prover(&schedule.layout)?;
    Ok(())
}

pub fn prepare_verifier(
    preprocessing: &AkitaVerifierPreprocessing,
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<PadSchedule, VerifierError> {
    let (shape, schedule) = prepare_shape(
        preprocessing,
        setup,
        config,
        (untrusted_advice, trusted_advice),
    )?;
    shape.prepare_tail_verifier(&schedule.layout)?;
    Ok(schedule)
}

fn prepare_shape(
    preprocessing: &AkitaVerifierPreprocessing,
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    advice: (bool, bool),
) -> Result<(Arc<AkitaWhiteoutShape>, PadSchedule), VerifierError> {
    let program = &preprocessing.program;
    let dimensions = formula_dimensions_from_parts(
        config.one_hot_config,
        config.trace_length.ilog2() as usize,
        program.bytecode_len(),
        config.ram_K,
        JoltRelationId::HammingWeightClaimReduction,
    )?;
    let config_fields = transcript_config(config);
    let plans = GroupPlans::from_shape(
        &config_fields,
        &dimensions,
        program.memory_layout(),
        advice,
        program
            .committed()
            .map(|_| (program.bytecode_len(), program.program_image_len_words())),
    )?;
    let groups = plans.shape();
    let shape = setup.prepare_shape(&groups)?;
    let untrusted = plans
        .untrusted_advice
        .as_ref()
        .map(|plan| shape.counting_commitment(0, plan.layout_digest()))
        .transpose()?;
    let trusted = plans
        .trusted_advice
        .as_ref()
        .map(|plan| shape.counting_commitment(usize::from(advice.0), plan.layout_digest()))
        .transpose()?;
    let group_count = groups.precommitted.len();
    let fused_inc = group_count.checked_sub(1).ok_or(ZkError::InvalidLayout {
        reason: "missing fused increment group",
    })?;
    let statement = WhiteoutStatement {
        protocol: JOLT_VERIFIER_CONFIG,
        config: config_fields,
        trace_length: config.trace_length,
        ram_k: config.ram_K,
        trace_commitment: shape.counting_commitment(group_count, plans.trace.layout_digest())?,
        fused_inc_commitment: shape
            .counting_commitment(fused_inc, plans.fused_inc.layout_digest())?,
        #[cfg(feature = "field-inline")]
        field_inc_commitment: shape.counting_commitment(
            usize::from(advice.0) + usize::from(advice.1),
            plans.field_inc.layout_digest(),
        )?,
        untrusted_advice_commitment: untrusted,
    };
    let schedule = pad_layout_from_preprocessing::<_, _, AkitaWhiteoutOpening>(
        preprocessing,
        &statement,
        trusted.as_ref(),
        &shape,
    )?;
    Ok((shape, schedule))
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
    let transcript_config = transcript_config(config);
    let plans = GroupPlans::from_shape(
        &transcript_config,
        &dimensions,
        &program.memory_layout,
        advice,
        committed_program.then_some((bytecode_len, program.ram.bytecode_words.len())),
    )?;
    let shape = setup.prepare_shape(&plans.shape())?;
    Ok((plans, shape))
}

fn transcript_config(config: &ProverConfig) -> ProofTranscriptConfig {
    ProofTranscriptConfig {
        rw_config: config.rw_config,
        one_hot_config: config.one_hot_config,
        trace_polynomial_order: config.trace_polynomial_order,
    }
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
