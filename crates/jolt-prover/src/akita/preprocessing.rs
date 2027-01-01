use akita_params::PolynomialGroupLayout;
use jolt_claims::protocols::jolt::lattice::increments::FusedIncLayout;
use std::collections::HashSet;
use std::sync::Arc;

use jolt_akita::{
    AkitaField, AkitaProverSetup, AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams,
    AkitaVerifierSetup, DenseGroupLayout, GroupedScheduleParams,
};
#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::lattice::FieldIncLayout;
use jolt_claims::protocols::jolt::lattice::{advice_packing_plan, committed_program_packing_plan};
use jolt_claims::protocols::jolt::{JoltAdviceKind, TracePolynomialOrder};
use jolt_crypto::NoVectorCommitment;
use jolt_openings::{CommitmentScheme, TransparentObjectSetup};
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_verifier::config::MIN_PADDED_TRACE_LENGTH;
use jolt_verifier::verifier::validate_domain_sizes;
use jolt_verifier::{
    CommittedProgramPreprocessing, JoltVerifierPreprocessing, ProgramPreprocessing,
};

use crate::{
    CommittedProgramProverData, JoltProverPreprocessing, PreprocessingError, ProverConfig,
};

use super::one_hot_trace_setup_shape;
use super::witness::{commit_advice, commit_direct_program, AdviceObject};

pub type AkitaVc = NoVectorCommitment<AkitaField>;
pub type AkitaProverPreprocessing = JoltProverPreprocessing<AkitaScheme, AkitaVc>;
pub type AkitaVerifierPreprocessing = JoltVerifierPreprocessing<AkitaScheme, AkitaVc>;

pub fn preprocess_full(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    preprocess_full_with_advice(schedule_artifacts, program, config, false, false)
}

pub fn preprocess_full_with_advice(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    let (pcs_setup, verifier_setup) = grouped_setup(
        schedule_artifacts,
        &program,
        config,
        untrusted_advice,
        trusted_advice,
        &[],
    )?;
    let verifier = JoltVerifierPreprocessing::new(
        ProgramPreprocessing::Full(Arc::new(program)),
        verifier_setup,
        None,
    )?;
    Ok(JoltProverPreprocessing {
        verifier,
        pcs_setup,
        committed_program: None,
    })
}

/// Build the prover setup for `config` under an existing full-program verifier
/// key. Use the same schedule artifacts and advice flags that
/// [`preprocess_full_with_advice`] used to build the key.
pub fn preprocess_full_for_verifier(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    verifier: &AkitaVerifierPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    let program = verifier
        .program
        .as_full()
        .ok_or_else(|| PreprocessingError::InvalidProgram {
            reason: "the verifier preprocessing is not for a full program".to_owned(),
        })?;
    let _ = validate_config(program, config)?;
    let (mut pcs_setup, _) = AkitaScheme::setup(grouped_setup_params(
        schedule_artifacts,
        program,
        config,
        untrusted_advice,
        trusted_advice,
        &[],
    )?)?;
    pcs_setup.adopt_verifier_setup(&verifier.pcs_setup)?;
    Ok(JoltProverPreprocessing {
        verifier: verifier.clone(),
        pcs_setup,
        committed_program: None,
    })
}

/// The grouped Akita setup: the canonical `OneHotTrace` object plus every
/// auxiliary object (advice, field increments, then direct program objects)
/// opened in one batch. Building it provisions the grouped schedule rows that
/// commit, prove, and verify later resolve without planning.
fn grouped_setup(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: &JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
    direct_program_physical_vars: &[usize],
) -> Result<(AkitaProverSetup, AkitaVerifierSetup), PreprocessingError> {
    let validated = validate_config(program, config)?;
    let setup = AkitaScheme::setup(grouped_setup_params(
        schedule_artifacts,
        program,
        config,
        untrusted_advice,
        trusted_advice,
        direct_program_physical_vars,
    )?)?;
    admissible_setup(
        setup,
        schedule_artifacts,
        program,
        validated,
        untrusted_advice,
        trusted_advice,
        direct_program_physical_vars,
    )
}

/// Bind the configured prover to one key for all trace and RAM domains the
/// program and catalog admit. Reuse the configured shape's prefix commitments
/// and defer the others until the merge can use the prover's expanded matrix.
///
/// Apply a one-hot override to every trace length. Otherwise, each trace
/// length uses its default one-hot policy.
#[expect(non_snake_case)]
pub(crate) fn admissible_setup(
    (mut prover_setup, verifier_setup): (AkitaProverSetup, AkitaVerifierSetup),
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: &JoltProgramPreprocessing,
    ValidatedConfig {
        config,
        ram_bounds: (min_ram_K, max_ram_K),
    }: ValidatedConfig<'_>,
    untrusted_advice: bool,
    trusted_advice: bool,
    direct_program_physical_vars: &[usize],
) -> Result<(AkitaProverSetup, AkitaVerifierSetup), PreprocessingError> {
    let invalid = |reason: String| PreprocessingError::InvalidConfiguration { reason };
    let max_trace_length = program.max_padded_trace_length;
    let one_hot_override = (config.one_hot_config
        != crate::config::one_hot_config(config.trace_length.ilog2() as usize))
    .then_some(config.one_hot_config);
    let shape_key = |shape: &ProverConfig| {
        one_hot_trace_setup_shape(shape, program.bytecode.code_size)
            .map(|(setup_shape, digest, _)| {
                (
                    shape.trace_length,
                    setup_shape.num_vars,
                    setup_shape.num_polys,
                    digest,
                )
            })
            .map_err(|error| invalid(error.to_string()))
    };
    let mut seen = HashSet::from([shape_key(config)?]);
    let mut setups = vec![verifier_setup];
    let powers_of_two = |min: usize, max: usize| {
        std::iter::successors(Some(min), |n: &usize| n.checked_mul(2))
            .take_while(move |&n| n <= max)
    };
    for trace_length in powers_of_two(MIN_PADDED_TRACE_LENGTH, max_trace_length) {
        for ram_K in powers_of_two(min_ram_K, max_ram_K) {
            let candidate_error = |reason: String| {
                invalid(format!(
                    "Akita candidate (T={trace_length}, K={ram_K}): {reason}"
                ))
            };
            let mut shape = ProverConfig::from_padded_dimensions::<AkitaField>(
                trace_length,
                ram_K,
                max_trace_length,
            )
            .map_err(|error| candidate_error(error.to_string()))?;
            shape.akita_chunk_profile = config.akita_chunk_profile;
            if let Some(one_hot_config) = one_hot_override {
                shape.one_hot_config = one_hot_config;
            }
            if !seen.insert(shape_key(&shape).map_err(|error| candidate_error(error.to_string()))?)
            {
                continue;
            }
            let params = grouped_setup_params(
                schedule_artifacts,
                program,
                &shape,
                untrusted_advice,
                trusted_advice,
                direct_program_physical_vars,
            )
            .map_err(|error| candidate_error(error.to_string()))?;
            if let Some(setup) = AkitaScheme::candidate_verifier_setup(&params)
                .map_err(|error| candidate_error(error.to_string()))?
            {
                setups.push(setup);
            }
        }
    }
    let merged = prover_setup.merge_and_adopt_verifier_setups(&setups)?;
    Ok((prover_setup, merged))
}

pub(crate) fn grouped_setup_params(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: &JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
    direct_program_physical_vars: &[usize],
) -> Result<AkitaSetupParams, PreprocessingError> {
    let (shape, layout_digest, one_hot_k) =
        one_hot_trace_setup_shape(config, program.bytecode.code_size).map_err(|error| {
            PreprocessingError::InvalidConfiguration {
                reason: error.to_string(),
            }
        })?;
    let untrusted_physical_vars = untrusted_advice
        .then(|| advice_physical_num_vars(program, JoltAdviceKind::Untrusted))
        .transpose()?;
    let trusted_physical_vars = trusted_advice
        .then(|| advice_physical_num_vars(program, JoltAdviceKind::Trusted))
        .transpose()?;
    let mut mandatory_dense_layouts = Vec::with_capacity(
        1 + usize::from(cfg!(feature = "field-inline")) + direct_program_physical_vars.len(),
    );
    #[cfg(feature = "field-inline")]
    mandatory_dense_layouts.push(DenseGroupLayout::FullWidth {
        num_vars: FieldIncLayout::new(config.trace_length.ilog2() as usize).num_vars(),
    });
    mandatory_dense_layouts.extend(
        direct_program_physical_vars
            .iter()
            .map(|&num_vars| DenseGroupLayout::Bounded { num_vars }),
    );
    mandatory_dense_layouts.push(DenseGroupLayout::Bounded {
        num_vars: FusedIncLayout::new(config.trace_length.ilog2() as usize).num_vars(),
    });
    let group_count = usize::from(untrusted_physical_vars.is_some())
        + usize::from(trusted_physical_vars.is_some())
        + mandatory_dense_layouts.len();
    let grouped_schedule = (group_count > 0).then(|| {
        GroupedScheduleParams::new(
            untrusted_physical_vars,
            trusted_physical_vars,
            mandatory_dense_layouts,
            PolynomialGroupLayout::new(shape.num_vars, shape.num_polys),
        )
    });
    let params = AkitaSetupParams::one_hot_only_grouped(
        shape.num_vars,
        shape.num_polys,
        shape.num_polys + group_count,
        layout_digest,
        one_hot_k,
        grouped_schedule,
        Arc::clone(schedule_artifacts),
    )
    .with_akita_chunk_profile(config.akita_chunk_profile);
    Ok(params)
}

pub fn preprocess_committed(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    preprocess_committed_with_advice(schedule_artifacts, program, config, false, false)
}

pub fn preprocess_committed_with_advice(
    schedule_artifacts: &Arc<AkitaScheduleArtifacts>,
    program: JoltProgramPreprocessing,
    config: &ProverConfig,
    untrusted_advice: bool,
    trusted_advice: bool,
) -> Result<AkitaProverPreprocessing, PreprocessingError> {
    crate::preprocessing::validate_committed_mode(&program)?;
    let metadata =
        program
            .metadata()
            .ok_or_else(|| PreprocessingError::InvalidCommittedProgram {
                reason: "bytecode preprocessing has no valid code region".to_owned(),
            })?;
    let trace_order = config.trace_polynomial_order;
    let plan = committed_program_packing_plan(
        program.bytecode.code_size,
        program.ram.bytecode_words.len(),
        trace_order,
    )
    .map_err(|error| PreprocessingError::InvalidCommittedProgram {
        reason: error.to_string(),
    })?;
    let physical_vars = [
        plan.bytecode.packing().packed_num_vars(),
        plan.program_image.packing().packed_num_vars(),
    ];
    let (pcs_setup, verifier_setup) = grouped_setup(
        schedule_artifacts,
        &program,
        config,
        untrusted_advice,
        trusted_advice,
        &physical_vars,
    )?;
    let direct_program =
        commit_direct_program::<AkitaScheme>(schedule_artifacts, &program, trace_order, &plan)
            .map_err(|error| PreprocessingError::InvalidCommittedProgram {
                reason: error.to_string(),
            })?;
    let committed_program = CommittedProgramPreprocessing {
        meta: metadata,
        memory_layout: program.memory_layout.clone(),
        max_padded_trace_length: program.max_padded_trace_length,
        bytecode_commitment: direct_program.bytecode.commitment.clone(),
        program_image_commitment: direct_program.program_image.commitment.clone(),
        trace_order,
    };
    let verifier = JoltVerifierPreprocessing::new(
        ProgramPreprocessing::Committed(committed_program),
        verifier_setup,
        None,
    )?;
    Ok(JoltProverPreprocessing {
        verifier,
        pcs_setup,
        committed_program: Some(CommittedProgramProverData {
            full: Arc::new(program),
            direct_program,
            trace_order,
        }),
    })
}

pub fn commit_trusted_advice(
    preprocessing: &AkitaProverPreprocessing,
    advice_bytes: &[u8],
) -> Result<AdviceObject<AkitaScheme>, PreprocessingError> {
    let max_bytes = usize::try_from(
        preprocessing
            .verifier
            .program
            .memory_layout()
            .max_trusted_advice_size,
    )
    .map_err(|_| PreprocessingError::InvalidAdvice {
        reason: "trusted advice size does not fit usize".to_owned(),
    })?;
    commit_advice::<AkitaScheme>(
        AkitaScheme::transparent_setup_context(&preprocessing.pcs_setup),
        JoltAdviceKind::Trusted,
        advice_bytes,
        max_bytes,
    )
    .map_err(|error| PreprocessingError::InvalidAdvice {
        reason: error.to_string(),
    })
}

fn advice_physical_num_vars(
    program: &JoltProgramPreprocessing,
    kind: JoltAdviceKind,
) -> Result<usize, PreprocessingError> {
    let max_bytes = match kind {
        JoltAdviceKind::Trusted => program.memory_layout.max_trusted_advice_size,
        JoltAdviceKind::Untrusted => program.memory_layout.max_untrusted_advice_size,
    };
    let max_bytes = usize::try_from(max_bytes).map_err(|_| PreprocessingError::InvalidAdvice {
        reason: "advice size does not fit usize".to_owned(),
    })?;
    let word_vars = (max_bytes / 8).next_power_of_two().ilog2() as usize;
    advice_packing_plan(kind, word_vars)
        .map(|plan| plan.packing().packed_num_vars())
        .map_err(|error| PreprocessingError::InvalidAdvice {
            reason: error.to_string(),
        })
}

pub(crate) struct ValidatedConfig<'a> {
    config: &'a ProverConfig,
    ram_bounds: (usize, usize),
}

pub(crate) fn validate_config<'a>(
    program: &JoltProgramPreprocessing,
    config: &'a ProverConfig,
) -> Result<ValidatedConfig<'a>, PreprocessingError> {
    if config.trace_polynomial_order != TracePolynomialOrder::CycleMajor {
        return Err(PreprocessingError::InvalidConfiguration {
            reason: "Akita supports only cycle-major trace polynomials".to_owned(),
        });
    }
    let ram_bounds = validate_domain_sizes(
        config.trace_length,
        config.ram_K,
        program.max_padded_trace_length,
        program.ram.min_bytecode_address,
        program.ram.bytecode_words.len(),
        &program.memory_layout,
    )
    .map_err(|error| PreprocessingError::InvalidConfiguration {
        reason: error.to_string(),
    })?;
    Ok(ValidatedConfig { config, ram_bounds })
}

#[cfg(all(test, not(feature = "field-inline")))]
#[expect(clippy::unwrap_used)]
mod tests {
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use jolt_akita::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme};
    use jolt_openings::OpeningsError;
    use jolt_program::execution::ExecutionDimensions;
    use jolt_program::preprocess::JoltProgramPreprocessing;
    use jolt_riscv::RV64IMAC_JOLT;

    use super::{grouped_setup_params, preprocess_full, preprocess_full_for_verifier};
    use crate::{PreprocessingError, ProverConfig};

    #[test]
    fn preprocessing_checks_the_program_domains_before_setup_and_reuse() {
        let layout = MemoryLayout::new(&MemoryConfig {
            program_size: Some(8),
            ..MemoryConfig::default()
        });
        let max_words = layout.max_ram_k().unwrap();
        let program =
            JoltProgramPreprocessing::new(vec![], vec![], layout, 0, 1 << 12, RV64IMAC_JOLT)
                .unwrap();
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let config = |trace, words| {
            ProverConfig::from_padded_dimensions::<AkitaField>(trace, words, 1 << 13).unwrap()
        };
        let boundary =
            preprocess_full(&artifacts, program.clone(), &config(1 << 12, max_words)).unwrap();
        for invalid in [config(1 << 13, max_words), config(1 << 12, max_words * 2)] {
            assert!(matches!(
                preprocess_full(&artifacts, program.clone(), &invalid),
                Err(PreprocessingError::InvalidConfiguration { .. })
            ));
            assert!(matches!(
                preprocess_full_for_verifier(
                    &artifacts,
                    &boundary.verifier,
                    &invalid,
                    false,
                    false
                ),
                Err(PreprocessingError::InvalidConfiguration { .. })
            ));
        }
    }

    /// The profile's budgeted setup: production grouped parameters always
    /// carry the bounded-dense increment group, which the limit prices
    /// instead of rejecting the shape.
    #[test]
    fn matrix_byte_limit_prices_the_production_grouped_setup() {
        let program = JoltProgramPreprocessing::new(
            Vec::new(),
            Vec::new(),
            MemoryLayout::default(),
            0,
            1 << 12,
            RV64IMAC_JOLT,
        )
        .unwrap();
        let config = ProverConfig::derive_from_dimensions::<AkitaField>(
            ExecutionDimensions {
                trace_length: 1,
                ends_in_halt: true,
                ..Default::default()
            },
            &program.memory_layout,
            program.ram.min_bytecode_address,
            program.ram.bytecode_words.len(),
            program.max_padded_trace_length,
        )
        .unwrap();
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let params =
            grouped_setup_params(&artifacts, &program, &config, false, false, &[]).unwrap();
        assert!(matches!(
            AkitaScheme::setup_with_matrix_byte_limit(params.clone(), 0),
            Err(OpeningsError::SetupExceedsBudget { limit: 0, .. })
        ));
        let _ = AkitaScheme::setup_with_matrix_byte_limit(params, usize::MAX).unwrap();
    }
}
