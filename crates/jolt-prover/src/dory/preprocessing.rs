use std::sync::Arc;

#[cfg(feature = "zk")]
use common::constants::MAX_BLINDFOLD_GENERATORS;
use common::jolt_device::MemoryLayout;
use jolt_claims::protocols::jolt::geometry::{
    claim_reductions::{bytecode, program_image},
    dimensions::{CommitmentMatrixShape, TracePolynomialOrder},
};
#[cfg(feature = "zk")]
use jolt_crypto::DeriveSetup;
use jolt_crypto::PedersenSetup;
use jolt_field::Ring;
use jolt_kernels::committed_program::{
    build_committed_bytecode_coeffs, program_image_words_padded,
};
use jolt_openings::{CommitmentScheme, StreamingCommitment};
#[cfg(feature = "zk")]
use jolt_openings::{ZkOpeningScheme, ZkStreamingCommitment};
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_verifier::{
    CommittedProgramPreprocessing, JoltVerifierPreprocessing, ProgramPreprocessing,
};

use super::stages::stage0::TrustedAdviceCommitment;
use crate::config::committed_log_k_chunk;
use crate::{
    CommittedProgramProverData, JoltProverPreprocessing, JoltSharedPreprocessing,
    PreprocessingError,
};

#[cfg(not(feature = "bls12-381"))]
mod curve {
    pub use jolt_crypto::Bn254G1 as DoryG1;
    use jolt_crypto::Pedersen;
    pub use jolt_dory::{DoryCommitment, DoryHint, DoryScheme as DoryCurveScheme};
    pub use jolt_field::Fr as DoryField;

    pub type DoryVc = Pedersen<DoryG1>;
}

#[cfg(feature = "bls12-381")]
mod curve {
    pub use jolt_crypto::Bls12381G1 as DoryG1;
    use jolt_crypto::TypedPedersen;
    pub use jolt_dory::{
        Bls12381DoryCommitment as DoryCommitment, Bls12381DoryHint as DoryHint,
        Bls12381DoryScheme as DoryCurveScheme,
    };
    pub use jolt_field::Bls12381Fr as DoryField;

    pub type DoryVc = TypedPedersen<DoryG1, DoryField>;
}

/// The Dory instantiation this build proves with: BN254 by default,
/// BLS12-381 under the `bls12-381` feature.
pub use curve::{DoryCommitment, DoryCurveScheme, DoryField, DoryG1, DoryHint, DoryVc};

pub type DoryProverPreprocessing = JoltProverPreprocessing<DoryCurveScheme, DoryVc>;
pub type DoryVerifierPreprocessing = JoltVerifierPreprocessing<DoryCurveScheme, DoryVc>;

impl JoltProverPreprocessing<DoryCurveScheme, DoryVc> {
    pub fn verifier_preprocessing(&self) -> DoryVerifierPreprocessing {
        self.verifier.clone()
    }

    #[cfg(feature = "zk")]
    #[expect(
        clippy::expect_used,
        reason = "the ZK constructor always installs the BlindFold setup"
    )]
    pub fn blindfold_setup(&self) -> PedersenSetup<DoryG1> {
        self.verifier
            .vc_setup
            .clone()
            .expect("ZK preprocessing carries a BlindFold setup")
    }
}

pub fn from_shared(
    shared: JoltSharedPreprocessing,
) -> Result<DoryProverPreprocessing, PreprocessingError> {
    let total_vars = setup_total_vars(
        &shared.program.memory_layout,
        &[],
        shared.program.max_padded_trace_length,
    );
    let pcs_setup = DoryCurveScheme::setup_prover(total_vars);
    let verifier = from_shared_parts(
        &shared,
        DoryCurveScheme::verifier_setup(&pcs_setup),
        blindfold_setup(&pcs_setup),
    )?;
    Ok(JoltProverPreprocessing {
        verifier,
        pcs_setup,
        committed_program: None,
    })
}

pub fn from_shared_parts(
    shared: &JoltSharedPreprocessing,
    pcs_setup: <DoryCurveScheme as CommitmentScheme>::VerifierSetup,
    vc_setup: Option<PedersenSetup<DoryG1>>,
) -> Result<DoryVerifierPreprocessing, PreprocessingError> {
    JoltVerifierPreprocessing::new(
        ProgramPreprocessing::Full(Arc::clone(&shared.program)),
        pcs_setup,
        vc_setup,
    )
    .map_err(PreprocessingError::from)
}

pub fn preprocess_committed(
    full: JoltProgramPreprocessing,
) -> Result<DoryProverPreprocessing, PreprocessingError> {
    preprocess_committed_with_order(full, TracePolynomialOrder::CycleMajor)
}

pub fn preprocess_committed_with_order(
    full: JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
) -> Result<DoryProverPreprocessing, PreprocessingError> {
    crate::preprocessing::validate_committed_mode(&full)?;
    let metadata = full
        .metadata()
        .ok_or_else(|| PreprocessingError::InvalidCommittedProgram {
            reason: "bytecode preprocessing has no valid code region".to_owned(),
        })?;
    let bytecode_candidate =
        bytecode::bytecode_total_vars(full.bytecode.code_size).map_err(|error| {
            PreprocessingError::InvalidCommittedProgram {
                reason: error.to_string(),
            }
        })?;
    let image_candidate = program_image::precommitted_candidate(full.ram.bytecode_words.len());
    let pcs_setup = DoryCurveScheme::setup_prover(setup_total_vars(
        &full.memory_layout,
        &[bytecode_candidate, image_candidate],
        full.max_padded_trace_length,
    ));

    let (bytecode_commitment, bytecode_hint) = commit_bytecode(&full, trace_order, &pcs_setup)?;
    let (program_image_commitment, program_image_hint) =
        commit_program_image(&full, image_candidate, &pcs_setup);
    let committed_program = CommittedProgramPreprocessing {
        meta: metadata,
        memory_layout: full.memory_layout.clone(),
        max_padded_trace_length: full.max_padded_trace_length,
        bytecode_commitment,
        program_image_commitment,
        trace_order,
    };
    let verifier = JoltVerifierPreprocessing::new(
        ProgramPreprocessing::Committed(committed_program),
        DoryCurveScheme::verifier_setup(&pcs_setup),
        blindfold_setup(&pcs_setup),
    )?;
    Ok(JoltProverPreprocessing {
        verifier,
        pcs_setup,
        committed_program: Some(CommittedProgramProverData {
            full: Arc::new(full),
            bytecode_hint,
            program_image_hint,
            trace_order,
        }),
    })
}

pub fn commit_trusted_advice(
    preprocessing: &DoryProverPreprocessing,
    advice_bytes: &[u8],
) -> Result<TrustedAdviceCommitment<DoryCurveScheme>, PreprocessingError> {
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
    let words =
        common::advice::canonical_advice_words(advice_bytes, max_bytes).map_err(|error| {
            PreprocessingError::InvalidAdvice {
                reason: error.to_string(),
            }
        })?;
    let evaluations: Vec<DoryField> = words.into_iter().map(DoryField::from_u64).collect();
    #[cfg(feature = "zk")]
    let (commitment, hint) = DoryCurveScheme::commit_zk(&evaluations, &preprocessing.pcs_setup)?;
    #[cfg(not(feature = "zk"))]
    let (commitment, hint) = DoryCurveScheme::commit(&evaluations, &preprocessing.pcs_setup)?;
    Ok(TrustedAdviceCommitment { commitment, hint })
}

fn blindfold_setup(
    setup: &<DoryCurveScheme as CommitmentScheme>::ProverSetup,
) -> Option<PedersenSetup<DoryG1>> {
    #[cfg(feature = "zk")]
    {
        Some(PedersenSetup::derive(setup, MAX_BLINDFOLD_GENERATORS))
    }
    #[cfg(not(feature = "zk"))]
    {
        let _ = setup;
        None
    }
}

fn advice_vars(max_advice_size_bytes: u64) -> usize {
    let words = (max_advice_size_bytes / 8).max(1);
    if words == 1 {
        0
    } else {
        (words - 1).ilog2() as usize + 1
    }
}

fn setup_total_vars(
    memory_layout: &MemoryLayout,
    extra_candidates: &[usize],
    max_padded_trace_length: usize,
) -> usize {
    let max_log_t = max_padded_trace_length.next_power_of_two().ilog2() as usize;
    let max_log_k_chunk = usize::from(committed_log_k_chunk(max_log_t));
    extra_candidates.iter().copied().fold(
        (max_log_k_chunk + max_log_t)
            .max(advice_vars(memory_layout.max_trusted_advice_size))
            .max(advice_vars(memory_layout.max_untrusted_advice_size)),
        usize::max,
    )
}

fn commit_table(
    table: &[DoryField],
    row_width: usize,
    setup: &<DoryCurveScheme as CommitmentScheme>::ProverSetup,
) -> (DoryCommitment, DoryHint) {
    let mut partial = DoryCurveScheme::begin(setup);
    for row in table.chunks(row_width) {
        DoryCurveScheme::feed(&mut partial, row, setup);
    }
    #[cfg(feature = "zk")]
    {
        DoryCurveScheme::finish_zk_with_hint(partial, setup)
    }
    #[cfg(not(feature = "zk"))]
    {
        DoryCurveScheme::finish_with_hint(partial, setup)
    }
}

fn commit_bytecode(
    full: &JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
    setup: &<DoryCurveScheme as CommitmentScheme>::ProverSetup,
) -> Result<(DoryCommitment, DoryHint), PreprocessingError> {
    let candidate = bytecode::bytecode_total_vars(full.bytecode.code_size).map_err(|error| {
        PreprocessingError::InvalidCommittedProgram {
            reason: error.to_string(),
        }
    })?;
    let table = build_committed_bytecode_coeffs::<DoryField>(&full.bytecode.bytecode, trace_order)
        .map_err(|error| PreprocessingError::InvalidCommittedProgram {
            reason: error.to_string(),
        })?;
    let row_width = 1usize << CommitmentMatrixShape::balanced(candidate).column_vars();
    Ok(commit_table(&table, row_width, setup))
}

fn commit_program_image(
    full: &JoltProgramPreprocessing,
    candidate: usize,
    setup: &<DoryCurveScheme as CommitmentScheme>::ProverSetup,
) -> (DoryCommitment, DoryHint) {
    let evaluations: Vec<DoryField> = program_image_words_padded(&full.ram.bytecode_words)
        .into_iter()
        .map(DoryField::from_u64)
        .collect();
    let row_width = 1usize << CommitmentMatrixShape::balanced(candidate).column_vars();
    commit_table(&evaluations, row_width, setup)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use crate::PreprocessingError;
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use jolt_program::preprocess::JoltProgramPreprocessing;
    use jolt_riscv::{JoltInstructionKind, JoltInstructionRow, NormalizedOperands, RV64IMAC_JOLT};

    use super::{from_shared, preprocess_committed, DoryProverPreprocessing};
    use crate::JoltSharedPreprocessing;

    fn assert_prover_preprocessing_round_trips(preprocessing: &DoryProverPreprocessing) {
        let encoded =
            bincode::serde::encode_to_vec(preprocessing, bincode::config::standard()).unwrap();
        let (decoded, consumed): (DoryProverPreprocessing, usize) =
            bincode::serde::decode_from_slice(&encoded, bincode::config::standard()).unwrap();

        assert_eq!(consumed, encoded.len());
        assert_eq!(
            bincode::serde::encode_to_vec(&decoded, bincode::config::standard()).unwrap(),
            encoded
        );
        assert_eq!(
            decoded.verifier.preprocessing_digest,
            preprocessing.verifier.preprocessing_digest
        );
        assert_eq!(decoded.program(), preprocessing.program());
    }

    fn single_instruction_program() -> JoltProgramPreprocessing {
        let entry = JoltInstructionRow {
            instruction_kind: JoltInstructionKind::ADDI,
            address: RAM_START_ADDRESS as usize,
            operands: NormalizedOperands {
                rd: Some(1),
                rs1: Some(0),
                ..NormalizedOperands::default()
            },
            ..JoltInstructionRow::default()
        };
        JoltProgramPreprocessing::new(
            vec![entry],
            Vec::new(),
            MemoryLayout::new(&MemoryConfig {
                program_size: Some(1024),
                ..Default::default()
            }),
            RAM_START_ADDRESS,
            1 << 12,
            RV64IMAC_JOLT,
        )
        .unwrap()
    }

    #[test]
    fn full_prover_preprocessing_round_trips() {
        let shared = JoltSharedPreprocessing::new(single_instruction_program()).unwrap();
        let preprocessing = from_shared(shared).unwrap();
        assert_prover_preprocessing_round_trips(&preprocessing);
    }

    #[cfg(not(feature = "field-inline"))]
    #[test]
    fn committed_prover_preprocessing_round_trips() {
        let preprocessing = preprocess_committed(single_instruction_program()).unwrap();
        assert_prover_preprocessing_round_trips(&preprocessing);
    }

    /// The committed verifier rejects only entry index 0, so the builder must
    /// refuse a no-op entry at any index.
    #[cfg(not(feature = "field-inline"))]
    #[test]
    fn committed_preprocessing_rejects_an_entry_that_is_not_an_instruction() {
        let mut padding_entry = single_instruction_program();
        padding_entry.bytecode.entry_address = 0;
        let mut noop_entry = single_instruction_program();
        let entry_index = noop_entry.bytecode.entry_bytecode_index().unwrap();
        assert_ne!(entry_index, 0);
        noop_entry.bytecode.bytecode[entry_index].instruction_kind = JoltInstructionKind::NoOp;
        for program in [padding_entry, noop_entry] {
            assert!(matches!(
                preprocess_committed(program),
                Err(PreprocessingError::InvalidProgram { .. })
            ));
        }
    }
    #[cfg(not(feature = "field-inline"))]
    #[test]
    fn committed_program_rejects_mismatched_bytecode_size() {
        let mut full = JoltProgramPreprocessing::new(
            Vec::new(),
            Vec::new(),
            MemoryLayout::default(),
            0,
            1 << 12,
            RV64IMAC_JOLT,
        )
        .unwrap();
        full.bytecode.code_size = 4;
        assert!(matches!(
            preprocess_committed(full),
            Err(PreprocessingError::InvalidCommittedProgram { .. })
        ));
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn committed_preprocessing_rejects_field_inline_mode() {
        let full = JoltProgramPreprocessing::new(
            Vec::new(),
            Vec::new(),
            MemoryLayout::default(),
            0,
            1 << 12,
            RV64IMAC_JOLT,
        )
        .unwrap();
        assert!(matches!(
            preprocess_committed(full),
            Err(PreprocessingError::InvalidCommittedProgram { .. })
        ));
    }
}
