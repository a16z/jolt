use std::sync::Arc;

#[cfg(feature = "zk")]
use common::constants::MAX_BLINDFOLD_GENERATORS;
use common::jolt_device::MemoryLayout;
use jolt_claims::protocols::jolt::geometry::{
    claim_reductions::{bytecode, program_image},
    dimensions::{CommitmentMatrixShape, TracePolynomialOrder},
};
#[cfg(feature = "bls12-381")]
use jolt_crypto::Bls12381;
#[cfg(not(feature = "bls12-381"))]
use jolt_crypto::Bn254;
#[cfg(feature = "zk")]
use jolt_crypto::DeriveSetup;
use jolt_crypto::{PairingGroup, Pedersen, PedersenSetup};
use jolt_dory::{
    DoryCommitmentOf, DoryCurve, DoryHintOf, DoryProverSetupOf, DorySchemeOf, DoryVerifierSetupOf,
};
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

/// The curve the aliases below name: BN254 by default, BLS12-381 under the
/// `bls12-381` feature. The profile harness and the test suites prove over
/// it. The functions of this module take any [`DoryCurve`], so a caller that
/// selects its own curve does not depend on this feature.
#[cfg(not(feature = "bls12-381"))]
pub type Curve = Bn254;
#[cfg(feature = "bls12-381")]
pub type Curve = Bls12381;

pub type DoryCurveScheme = DorySchemeOf<Curve>;
pub type DoryCurveCommitment = DoryCommitmentOf<Curve>;
pub type DoryField = <Curve as PairingGroup>::ScalarField;
pub type DoryG1 = <Curve as PairingGroup>::G1;
pub type DoryVc = Pedersen<DoryG1>;

pub type DoryProverPreprocessing = ProverPreprocessingOf<Curve>;
pub type DoryVerifierPreprocessing = VerifierPreprocessingOf<Curve>;

type ProverPreprocessingOf<C> =
    JoltProverPreprocessing<DorySchemeOf<C>, Pedersen<<C as PairingGroup>::G1>>;
type VerifierPreprocessingOf<C> =
    JoltVerifierPreprocessing<DorySchemeOf<C>, Pedersen<<C as PairingGroup>::G1>>;

impl<C: DoryCurve> JoltProverPreprocessing<DorySchemeOf<C>, Pedersen<C::G1>> {
    pub fn verifier_preprocessing(&self) -> VerifierPreprocessingOf<C> {
        self.verifier.clone()
    }

    #[cfg(feature = "zk")]
    #[expect(
        clippy::expect_used,
        reason = "the ZK constructor always installs the BlindFold setup"
    )]
    pub fn blindfold_setup(&self) -> PedersenSetup<C::G1> {
        self.verifier
            .vc_setup
            .clone()
            .expect("ZK preprocessing carries a BlindFold setup")
    }
}

pub fn from_shared<C: DoryCurve>(
    shared: JoltSharedPreprocessing,
) -> Result<ProverPreprocessingOf<C>, PreprocessingError> {
    let total_vars = setup_total_vars(
        &shared.program.memory_layout,
        &[],
        shared.program.max_padded_trace_length,
    );
    let pcs_setup = DorySchemeOf::<C>::setup_prover(total_vars);
    let verifier = from_shared_parts(
        &shared,
        DorySchemeOf::<C>::verifier_setup(&pcs_setup),
        blindfold_setup::<C>(&pcs_setup),
    )?;
    Ok(JoltProverPreprocessing {
        verifier,
        pcs_setup,
        committed_program: None,
    })
}

pub fn from_shared_parts<C: DoryCurve>(
    shared: &JoltSharedPreprocessing,
    pcs_setup: DoryVerifierSetupOf<C>,
    vc_setup: Option<PedersenSetup<C::G1>>,
) -> Result<VerifierPreprocessingOf<C>, PreprocessingError> {
    JoltVerifierPreprocessing::new(
        ProgramPreprocessing::Full(Arc::clone(&shared.program)),
        pcs_setup,
        vc_setup,
    )
    .map_err(PreprocessingError::from)
}

pub fn preprocess_committed<C: DoryCurve>(
    full: JoltProgramPreprocessing,
) -> Result<ProverPreprocessingOf<C>, PreprocessingError> {
    preprocess_committed_with_order(full, TracePolynomialOrder::CycleMajor)
}

pub fn preprocess_committed_with_order<C: DoryCurve>(
    full: JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
) -> Result<ProverPreprocessingOf<C>, PreprocessingError> {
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
    let pcs_setup = DorySchemeOf::<C>::setup_prover(setup_total_vars(
        &full.memory_layout,
        &[bytecode_candidate, image_candidate],
        full.max_padded_trace_length,
    ));

    let (bytecode_commitment, bytecode_hint) =
        commit_bytecode::<C>(&full, trace_order, &pcs_setup)?;
    let (program_image_commitment, program_image_hint) =
        commit_program_image::<C>(&full, image_candidate, &pcs_setup);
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
        DorySchemeOf::<C>::verifier_setup(&pcs_setup),
        blindfold_setup::<C>(&pcs_setup),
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

pub fn commit_trusted_advice<C: DoryCurve>(
    preprocessing: &ProverPreprocessingOf<C>,
    advice_bytes: &[u8],
) -> Result<TrustedAdviceCommitment<DorySchemeOf<C>>, PreprocessingError> {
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
    let evaluations: Vec<C::ScalarField> =
        words.into_iter().map(C::ScalarField::from_u64).collect();
    #[cfg(feature = "zk")]
    let (commitment, hint) = DorySchemeOf::<C>::commit_zk(&evaluations, &preprocessing.pcs_setup)?;
    #[cfg(not(feature = "zk"))]
    let (commitment, hint) = DorySchemeOf::<C>::commit(&evaluations, &preprocessing.pcs_setup)?;
    Ok(TrustedAdviceCommitment { commitment, hint })
}

fn blindfold_setup<C: DoryCurve>(setup: &DoryProverSetupOf<C>) -> Option<PedersenSetup<C::G1>> {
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

fn commit_table<C: DoryCurve>(
    table: &[C::ScalarField],
    row_width: usize,
    setup: &DoryProverSetupOf<C>,
) -> (DoryCommitmentOf<C>, DoryHintOf<C>) {
    let mut partial = DorySchemeOf::<C>::begin(setup);
    for row in table.chunks(row_width) {
        DorySchemeOf::<C>::feed(&mut partial, row, setup);
    }
    #[cfg(feature = "zk")]
    {
        DorySchemeOf::<C>::finish_zk_with_hint(partial, setup)
    }
    #[cfg(not(feature = "zk"))]
    {
        DorySchemeOf::<C>::finish_with_hint(partial, setup)
    }
}

fn commit_bytecode<C: DoryCurve>(
    full: &JoltProgramPreprocessing,
    trace_order: TracePolynomialOrder,
    setup: &DoryProverSetupOf<C>,
) -> Result<(DoryCommitmentOf<C>, DoryHintOf<C>), PreprocessingError> {
    let candidate = bytecode::bytecode_total_vars(full.bytecode.code_size).map_err(|error| {
        PreprocessingError::InvalidCommittedProgram {
            reason: error.to_string(),
        }
    })?;
    let table =
        build_committed_bytecode_coeffs::<C::ScalarField>(&full.bytecode.bytecode, trace_order)
            .map_err(|error| PreprocessingError::InvalidCommittedProgram {
                reason: error.to_string(),
            })?;
    let row_width = 1usize << CommitmentMatrixShape::balanced(candidate).column_vars();
    Ok(commit_table::<C>(&table, row_width, setup))
}

fn commit_program_image<C: DoryCurve>(
    full: &JoltProgramPreprocessing,
    candidate: usize,
    setup: &DoryProverSetupOf<C>,
) -> (DoryCommitmentOf<C>, DoryHintOf<C>) {
    let evaluations: Vec<C::ScalarField> = program_image_words_padded(&full.ram.bytecode_words)
        .into_iter()
        .map(C::ScalarField::from_u64)
        .collect();
    let row_width = 1usize << CommitmentMatrixShape::balanced(candidate).column_vars();
    commit_table::<C>(&evaluations, row_width, setup)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use crate::PreprocessingError;
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::{MemoryConfig, MemoryLayout};
    #[cfg(feature = "bls12-381")]
    use jolt_crypto::{Bls12381, Bn254};
    #[cfg(feature = "bls12-381")]
    use jolt_dory::DoryCurve;
    use jolt_field::CanonicalEncoding;
    use jolt_program::preprocess::JoltProgramPreprocessing;
    use jolt_riscv::{JoltInstructionKind, JoltInstructionRow, NormalizedOperands, RV64IMAC_JOLT};

    use super::{from_shared, preprocess_committed, Curve, DoryField, DoryProverPreprocessing};
    use crate::JoltSharedPreprocessing;

    /// The published order of the scalar field the aliases must name, as
    /// little-endian limbs: BN254's (EIP-197) or BLS12-381's.
    #[cfg(not(feature = "bls12-381"))]
    const SCALAR_FIELD_ORDER: [u64; 4] = [
        0x43e1_f593_f000_0001,
        0x2833_e848_79b9_7091,
        0xb850_45b6_8181_585d,
        0x3064_4e72_e131_a029,
    ];
    #[cfg(feature = "bls12-381")]
    const SCALAR_FIELD_ORDER: [u64; 4] = [
        0xffff_ffff_0000_0001,
        0x53bd_a402_fffe_5bfe,
        0x3339_d808_09a1_d805,
        0x73ed_a753_299d_7d48,
    ];

    #[cfg(feature = "bls12-381")]
    const BLS12_381_FULL_DIGEST: [u8; 32] = [
        82, 129, 75, 92, 139, 130, 112, 150, 163, 219, 223, 141, 138, 243, 70, 25, 45, 227, 173,
        85, 201, 176, 61, 172, 50, 61, 102, 36, 75, 97, 109, 176,
    ];

    #[test]
    fn curve_aliases_name_the_selected_scalar_field() {
        assert_eq!(DoryField::CHALLENGE_SET_LIMBS, SCALAR_FIELD_ORDER);
    }

    /// Full preprocessing serializes no curve data, so only the scheme's
    /// instance tag keeps a BLS12-381 key's digest apart from a BN254 key's.
    /// The frozen bytes pin that tag as jolt-verifier's digest goldens pin
    /// the untagged digests, and change only when those do.
    #[cfg(feature = "bls12-381")]
    #[test]
    fn bls12_381_full_digest_is_stable_and_differs_from_bn254() {
        fn digest<C: DoryCurve>() -> [u8; 32] {
            let shared = JoltSharedPreprocessing::new(single_instruction_program()).unwrap();
            from_shared::<C>(shared)
                .unwrap()
                .verifier
                .preprocessing_digest
        }
        let bls12_381 = digest::<Bls12381>();
        assert_ne!(digest::<Bn254>(), bls12_381);
        assert_eq!(bls12_381, BLS12_381_FULL_DIGEST);
    }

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
        let preprocessing = from_shared::<Curve>(shared).unwrap();
        assert_prover_preprocessing_round_trips(&preprocessing);
    }

    #[cfg(not(feature = "field-inline"))]
    #[test]
    fn committed_prover_preprocessing_round_trips() {
        let preprocessing = preprocess_committed::<Curve>(single_instruction_program()).unwrap();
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
                preprocess_committed::<Curve>(program),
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
            preprocess_committed::<Curve>(full),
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
            preprocess_committed::<Curve>(full),
            Err(PreprocessingError::InvalidCommittedProgram { .. })
        ));
    }
}
