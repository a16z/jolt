#[cfg(feature = "host")]
use std::error::Error as StdError;
#[cfg(all(feature = "host", not(feature = "akita")))]
use std::{
    io::{Error as IoError, ErrorKind},
    sync::Arc,
};

#[cfg(feature = "host")]
use common::constants::RAM_START_ADDRESS;
#[cfg(feature = "bls12-381")]
use jolt_crypto::Bls12381;
#[cfg(not(feature = "bls12-381"))]
use jolt_crypto::Bn254;
#[cfg(feature = "host")]
use jolt_crypto::PedersenSetup;
#[cfg(any(feature = "host", feature = "guest-verifier"))]
use jolt_crypto::{PairingGroup, Pedersen};
#[cfg(feature = "host")]
use jolt_dory::DoryHintOf;
#[cfg(any(feature = "host", feature = "guest-verifier"))]
use jolt_dory::{DoryCommitmentOf, DorySchemeOf};
#[cfg(all(feature = "host", not(feature = "akita")))]
use jolt_prover::dory::stages::stage0::TrustedAdviceCommitment;
#[cfg(feature = "host")]
use jolt_prover::JoltProverPreprocessing as GenericJoltProverPreprocessing;
#[cfg(all(feature = "host", not(feature = "akita")))]
use jolt_prover::ProverConfig;
#[cfg(all(
    any(feature = "host", feature = "guest-verifier"),
    feature = "transcript-blake2b"
))]
use jolt_transcript::Blake2b512;
#[cfg(all(
    any(feature = "host", feature = "guest-verifier"),
    not(feature = "transcript-blake2b")
))]
use jolt_transcript::Keccak;
#[cfg(feature = "host")]
use jolt_transcript::ProverState;
#[cfg(any(feature = "host", feature = "guest-verifier"))]
use jolt_transcript::VerifierState;
#[cfg(feature = "host")]
use jolt_verifier::ProgramPreprocessing as GenericProgramPreprocessing;
#[cfg(all(feature = "host", not(feature = "akita")))]
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend as WitnessTraceBackend};
#[cfg(feature = "host")]
use tracer::TracerInlineExpansionProvider;

#[cfg(feature = "host")]
pub use jolt_host as host;

/// The curve of the Dory instantiation: BN254 by default, BLS12-381 under the
/// `bls12-381` feature. The Dory aliases below derive from it. The SDK passes
/// it to jolt-prover's Dory helpers as a type parameter and names none of
/// that crate's curve aliases, so `jolt-prover/bls12-381` enabled by another
/// crate changes only the re-exported `jolt_prover::dory` aliases, never the
/// SDK's own types.
#[cfg(not(feature = "bls12-381"))]
type Curve = Bn254;
#[cfg(feature = "bls12-381")]
type Curve = Bls12381;

type DoryCurveScheme = DorySchemeOf<Curve>;
type DoryCurveCommitment = DoryCommitmentOf<Curve>;
#[cfg(feature = "host")]
type DoryCurveHint = DoryHintOf<Curve>;
type DoryField = <Curve as PairingGroup>::ScalarField;
type DoryG1 = <Curve as PairingGroup>::G1;
type DoryVc = Pedersen<DoryG1>;
/// The duplex sponge of the Fiat-Shamir transcript: Keccak, or Blake2b512 with
/// the `transcript-blake2b` feature.
#[cfg(all(
    any(feature = "host", feature = "guest-verifier"),
    not(feature = "transcript-blake2b")
))]
pub type ProtocolSponge = Keccak;
#[cfg(all(
    any(feature = "host", feature = "guest-verifier"),
    feature = "transcript-blake2b"
))]
pub type ProtocolSponge = Blake2b512;
#[cfg(feature = "host")]
pub type ProofTranscript = ProverState<ProtocolSponge>;
#[cfg(feature = "host")]
pub use jolt_program::execution::{ExecutionBackend, TraceError, TraceInputs, TraceOutput};
#[cfg(feature = "host")]
pub use tracer::TracerBackend;

pub use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
#[cfg(feature = "host")]
pub type PCS = DoryCurveScheme;
#[cfg(feature = "host")]
pub type F = DoryField;
#[cfg(feature = "host")]
pub use jolt_field::JoltField;
#[cfg(feature = "host")]
pub use jolt_openings::{CommitmentScheme, VerifierCommitmentScheme};
#[cfg(feature = "host")]
pub use jolt_program::preprocess::JoltProgramPreprocessing;
#[cfg(feature = "host")]
pub use jolt_prover::{CommittedProgramProverData, JoltSharedPreprocessing, PreprocessingError};
#[cfg(feature = "host")]
pub type JoltProverPreprocessing = GenericJoltProverPreprocessing<PCS, VerifierVC>;
#[cfg(feature = "host")]
pub type ProgramPreprocessing = GenericProgramPreprocessing<PCS>;
#[cfg(feature = "host")]
pub use tracer::AdviceTape;

#[cfg(feature = "host")]
pub type VerifierPCS = DoryCurveScheme;
#[cfg(feature = "host")]
pub type VerifierVC = DoryVc;
#[cfg(feature = "host")]
pub type VerifierField = DoryField;
#[cfg(feature = "host")]
pub type VerifierTranscript<'a> = VerifierState<'a, ProtocolSponge>;
#[cfg(feature = "host")]
pub type JoltVerifierPreprocessing =
    jolt_verifier::JoltVerifierPreprocessing<VerifierPCS, VerifierVC>;
#[cfg(feature = "host")]
pub type RV64IMACProof = jolt_verifier::JoltProof<VerifierPCS, VerifierVC>;
#[cfg(feature = "host")]
pub type JoltProof = RV64IMACProof;
#[cfg(feature = "host")]
pub type VerifierTrustedAdviceCommitment = DoryCurveCommitment;
#[cfg(feature = "host")]
pub type TrustedAdviceOpeningHint = DoryCurveHint;

#[cfg(feature = "host")]
pub type BlindfoldSetup = PedersenSetup<DoryG1>;

#[cfg(feature = "host")]
fn program_preprocessing(
    source: &mut dyn host::JoltProgramSource,
    mut memory_config: MemoryConfig,
    max_trace_length: usize,
) -> Result<JoltProgramPreprocessing, PreprocessingError> {
    let (bytecode, memory_init, program_size, entry_address) = source.decode();
    memory_config.program_size = Some(program_size);
    JoltProgramPreprocessing::new(
        bytecode,
        memory_init,
        MemoryLayout::try_new(&memory_config)?,
        entry_address,
        max_trace_length,
        source.instruction_profile(),
    )
    .map_err(Into::into)
}

#[cfg(feature = "host")]
pub fn preprocess_shared_program(
    source: &mut dyn host::JoltProgramSource,
    memory_config: MemoryConfig,
    max_trace_length: usize,
) -> Result<JoltSharedPreprocessing, PreprocessingError> {
    JoltSharedPreprocessing::new(program_preprocessing(
        source,
        memory_config,
        max_trace_length,
    )?)
}

#[cfg(feature = "host")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramPreprocessingMode {
    Full,
    Committed,
}

#[cfg(all(feature = "host", not(feature = "akita")))]
pub fn preprocess_program(
    source: &mut dyn host::JoltProgramSource,
    memory_config: MemoryConfig,
    max_trace_length: usize,
    mode: ProgramPreprocessingMode,
) -> Result<JoltProverPreprocessing, PreprocessingError> {
    let program = program_preprocessing(source, memory_config, max_trace_length)?;
    match mode {
        ProgramPreprocessingMode::Committed => {
            jolt_prover::dory::preprocess_committed::<Curve>(program)
        }
        ProgramPreprocessingMode::Full => {
            JoltSharedPreprocessing::new(program).and_then(jolt_prover::dory::from_shared::<Curve>)
        }
    }
}

#[cfg(all(feature = "host", not(feature = "akita")))]
pub fn verifier_preprocessing_from_prover(
    prover: &JoltProverPreprocessing,
) -> JoltVerifierPreprocessing {
    prover.verifier_preprocessing()
}

#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type VerifierPCS = DoryCurveScheme;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type VerifierVC = DoryVc;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type VerifierField = DoryField;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type VerifierTranscript<'a> = VerifierState<'a, ProtocolSponge>;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type JoltVerifierPreprocessing =
    jolt_verifier::JoltVerifierPreprocessing<VerifierPCS, VerifierVC>;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type RV64IMACProof = jolt_verifier::JoltProof<VerifierPCS, VerifierVC>;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type JoltProof = RV64IMACProof;
#[cfg(all(feature = "guest-verifier", not(feature = "host")))]
pub type VerifierTrustedAdviceCommitment = DoryCurveCommitment;

#[cfg(any(feature = "host", feature = "guest-verifier"))]
pub fn serialize_verifier_object<T: serde::Serialize>(
    item: &T,
) -> Result<Vec<u8>, bincode::error::EncodeError> {
    bincode::serde::encode_to_vec(item, bincode::config::standard())
}

#[cfg(any(feature = "host", feature = "guest-verifier"))]
pub fn deserialize_verifier_object<T: serde::de::DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, bincode::error::DecodeError> {
    let (value, consumed) = bincode::serde::decode_from_slice(bytes, bincode::config::standard())?;
    if consumed == bytes.len() {
        Ok(value)
    } else {
        Err(bincode::error::DecodeError::OtherString(
            "trailing bytes in verifier object".to_string(),
        ))
    }
}

#[cfg(feature = "host")]
pub fn serialize_and_print_size(
    item_name: &str,
    file_name: &str,
    item: &impl serde::Serialize,
) -> Result<(), Box<dyn StdError + Send + Sync>> {
    let data = bincode::serde::encode_to_vec(item, bincode::config::standard())?;
    std::fs::write(file_name, &data)?;
    let file_size_kb = data.len() as f64 / 1024.0;
    println!("{item_name} Written to {file_name}");
    println!("{item_name} size: {file_size_kb:.1} kB");
    Ok(())
}

#[cfg(feature = "host")]
pub fn compute_advice_tape(
    source: &dyn host::JoltProgramSource,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_layout: &MemoryLayout,
) -> Result<Option<Vec<u8>>, Box<dyn StdError + Send + Sync>> {
    let Some(elf) = source.get_elf_compute_advice_contents() else {
        return Ok(None);
    };
    let mut inline_provider = TracerInlineExpansionProvider::new();
    let program = jolt_program::build_jolt_program_with_inline_provider(
        &elf,
        &mut inline_provider,
        source.instruction_profile(),
    )?;
    let memory_config = MemoryConfig {
        max_untrusted_advice_size: memory_layout.max_untrusted_advice_size,
        max_trusted_advice_size: memory_layout.max_trusted_advice_size,
        max_input_size: memory_layout.max_input_size,
        max_output_size: memory_layout.max_output_size,
        stack_size: memory_layout.stack_size,
        heap_size: memory_layout.heap_size,
        program_size: Some(program.program_end - RAM_START_ADDRESS),
    };
    let trace = program.trace_with(
        &mut TracerBackend::new(),
        TraceInputs::new(
            inputs.to_vec(),
            untrusted_advice.to_vec(),
            trusted_advice.to_vec(),
            memory_config,
        ),
    )?;
    Ok(trace.advice_tape)
}

#[cfg(all(feature = "host", not(feature = "akita")))]
#[expect(
    clippy::too_many_arguments,
    reason = "SDK proof boundary mirrors guest inputs"
)]
pub fn prove_program(
    source: &dyn host::JoltProgramSource,
    preprocessing: &JoltProverPreprocessing,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    trusted_advice_commitment: Option<DoryCurveCommitment>,
    trusted_advice_hint: Option<DoryCurveHint>,
    advice_tape: Option<Vec<u8>>,
) -> Result<(RV64IMACProof, JoltDevice), Box<dyn StdError + Send + Sync>> {
    let program = Arc::new(source.build_jolt_program()?);
    let program_preprocessing = preprocessing.program_arc().ok_or_else(|| {
        IoError::new(
            ErrorKind::InvalidInput,
            "prover preprocessing does not retain the full program",
        )
    })?;
    let memory_layout = preprocessing.verifier.program.memory_layout();
    let memory_config = MemoryConfig {
        max_untrusted_advice_size: memory_layout.max_untrusted_advice_size,
        max_trusted_advice_size: memory_layout.max_trusted_advice_size,
        max_input_size: memory_layout.max_input_size,
        max_output_size: memory_layout.max_output_size,
        stack_size: memory_layout.stack_size,
        heap_size: memory_layout.heap_size,
        program_size: Some(memory_layout.program_size),
    };
    let trace_inputs = TraceInputs::new(
        inputs.to_vec(),
        untrusted_advice.to_vec(),
        trusted_advice.to_vec(),
        memory_config,
    )
    .with_advice_tape(advice_tape);
    let trace = program.trace_with(&mut TracerBackend::new(), trace_inputs)?;
    let public_io = trace.device.clone();
    let config = ProverConfig::derive_from_dimensions::<F>(
        trace.dimensions,
        memory_layout,
        preprocessing.verifier.program.min_bytecode_address(),
        preprocessing.verifier.program.program_image_len_words(),
        preprocessing.verifier.program.max_padded_trace_length(),
    )?;
    let witness_config = JoltVmWitnessConfig::new(
        config.trace_length.ilog2() as usize,
        config.ram_K,
        config.one_hot_config,
    )
    .include_trusted_advice(trusted_advice_commitment.is_some())
    .include_untrusted_advice(!untrusted_advice.is_empty());
    let witness_inputs = JoltVmWitnessInputs::new(&program, &program_preprocessing, trace);
    let witness = WitnessTraceBackend::try_new(witness_config, witness_inputs)?;
    #[cfg(feature = "field-inline")]
    let witness = witness.with_field_inline()?;
    let trusted_advice = match (trusted_advice_commitment, trusted_advice_hint) {
        (Some(commitment), Some(hint)) => Some(TrustedAdviceCommitment { commitment, hint }),
        (None, None) => None,
        _ => {
            return Err(IoError::new(
                ErrorKind::InvalidInput,
                "trusted advice commitment and hint must be supplied together",
            )
            .into())
        }
    };
    let backend = jolt_prover::JoltBackend::<F, PCS>::optimized();
    let proof = jolt_prover::dory::prove::<F, PCS, VerifierVC, ProofTranscript>(
        backend.with_witness(&witness),
        preprocessing,
        &config,
        trusted_advice.as_ref(),
        &public_io,
    )?;
    Ok((proof, public_io))
}
