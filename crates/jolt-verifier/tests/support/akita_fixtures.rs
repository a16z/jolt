#![expect(
    clippy::expect_used,
    reason = "fixture generation should fail loudly when prover artifact construction breaks"
)]

use std::sync::OnceLock;

use common::jolt_device::JoltDevice;
use jolt_akita::{
    AkitaChunkProfile, AkitaCommitment, AkitaField, AkitaScheduleArtifacts, AkitaScheme,
};
use jolt_host::Program;
use jolt_prover::akita;
use jolt_prover::akita::preprocessing::{self, AkitaProverPreprocessing, AkitaVc};
use jolt_prover::JoltBackend;
use jolt_prover::ProverConfig;
use jolt_transcript::{Keccak, ProverState, VerifierState};
use jolt_verifier::proof::JoltProof;
use jolt_verifier::{verify, JoltVerifierPreprocessing, VerifierError};

use super::guest_fixtures::{fixture_witness, prepare_guest, PreparedGuest};

const MAX_PADDED_TRACE_LENGTH: usize = 1 << 16;

pub type AkitaJoltProof = JoltProof<AkitaScheme, AkitaVc>;

pub struct AkitaFixtureCase {
    pub preprocessing: JoltVerifierPreprocessing<AkitaScheme, AkitaVc>,
    pub public_io: JoltDevice,
    pub proof: AkitaJoltProof,
    pub trusted_advice_commitment: Option<AkitaCommitment>,
}

impl AkitaFixtureCase {
    pub fn verify(&self) -> Result<(), VerifierError> {
        self.verify_proof(&self.proof)
    }

    pub fn verify_proof(&self, proof: &AkitaJoltProof) -> Result<(), VerifierError> {
        verify::<AkitaField, AkitaScheme, AkitaVc, VerifierState<'_, Keccak>>(
            &self.preprocessing,
            &self.public_io,
            proof,
            self.trusted_advice_commitment.as_ref(),
        )
    }
}

/// The muldiv case: `OneHotTrace` and dense `FusedInc`, with no advice objects.
pub fn akita_muldiv_case() -> &'static AkitaFixtureCase {
    static CASE: OnceLock<AkitaFixtureCase> = OnceLock::new();
    CASE.get_or_init(generate_muldiv)
}

/// The advice case: both advice kinds alongside `OneHotTrace` and `FusedInc`
/// in one grouped opening.
pub fn akita_advice_case() -> &'static AkitaFixtureCase {
    static CASE: OnceLock<AkitaFixtureCase> = OnceLock::new();
    CASE.get_or_init(generate_advice)
}

/// The committed-program case: direct bytecode and program-image objects in
/// the native grouped opening.
pub fn akita_committed_muldiv_case() -> &'static AkitaFixtureCase {
    static CASE: OnceLock<AkitaFixtureCase> = OnceLock::new();
    CASE.get_or_init(generate_committed_muldiv)
}

fn prepare_muldiv() -> PreparedGuest {
    let inputs = postcard::to_stdvec(&[9u32, 5u32, 3u32]).expect("serialize inputs");
    prepare_guest(Program::new("muldiv-guest"), &inputs, &[], &[])
}

fn generate_muldiv() -> AkitaFixtureCase {
    let run = prepare_muldiv();
    let config = derive_config(&run);
    let preprocessing = preprocessing::preprocess_full(
        &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
        run.program_preprocessing.clone(),
        &config,
    )
    .expect("Akita preprocessing");
    prove_prepared(run, config, preprocessing, &[])
}

fn prepare_advice() -> (PreparedGuest, Vec<u8>) {
    let inputs = postcard::to_stdvec(&12u64).expect("serialize inputs");
    let untrusted_advice = postcard::to_stdvec(&5u64).expect("serialize untrusted advice");
    let trusted_advice = postcard::to_stdvec(&7u64).expect("serialize trusted advice");
    let run = prepare_guest(
        Program::new("advice-consumer-guest"),
        &inputs,
        &untrusted_advice,
        &trusted_advice,
    );
    (run, trusted_advice)
}

fn generate_advice() -> AkitaFixtureCase {
    let (run, trusted_advice) = prepare_advice();
    let config = derive_config(&run);
    let preprocessing = preprocessing::preprocess_full_with_advice(
        &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
        run.program_preprocessing.clone(),
        &config,
        true,
        true,
    )
    .expect("Akita advice preprocessing");
    prove_prepared(run, config, preprocessing, &trusted_advice)
}

fn generate_committed_muldiv() -> AkitaFixtureCase {
    let run = prepare_muldiv();
    let config = derive_config(&run);
    let preprocessing = preprocessing::preprocess_committed(
        &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
        run.program_preprocessing.clone(),
        &config,
    )
    .expect("committed Akita preprocessing");
    prove_prepared(run, config, preprocessing, &[])
}

fn derive_config(run: &PreparedGuest) -> ProverConfig {
    ProverConfig::derive_from_dimensions::<AkitaField>(
        run.trace.dimensions,
        &run.program_preprocessing.memory_layout,
        run.program_preprocessing.ram.min_bytecode_address,
        run.program_preprocessing.ram.bytecode_words.len(),
        MAX_PADDED_TRACE_LENGTH,
    )
    .expect("derive Akita prover config")
}

fn prove_prepared(
    run: PreparedGuest,
    config: ProverConfig,
    preprocessing: AkitaProverPreprocessing,
    trusted_advice: &[u8],
) -> AkitaFixtureCase {
    let program_preprocessing = preprocessing
        .program_arc()
        .expect("full program retained by prover preprocessing");
    let public_io = run.trace.device.clone();
    let has_trusted_advice = !trusted_advice.is_empty();
    let witness = fixture_witness(
        &run.program,
        &program_preprocessing,
        run.trace,
        &config,
        has_trusted_advice,
    );
    let trusted = has_trusted_advice.then(|| {
        preprocessing::commit_trusted_advice(&preprocessing, trusted_advice)
            .expect("trusted advice commitment")
    });
    let proof = akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
        JoltBackend::optimized().with_witness(&witness),
        &preprocessing,
        &config,
        trusted.as_ref(),
        &public_io,
    )
    .expect("prove Akita verifier fixture");
    AkitaFixtureCase {
        preprocessing: preprocessing.verifier,
        public_io,
        proof,
        trusted_advice_commitment: trusted.map(|object| object.commitment),
    }
}

#[cfg(feature = "field-inline")]
pub fn akita_field_inline_eqpoly_case() -> &'static AkitaFixtureCase {
    static CASE: OnceLock<AkitaFixtureCase> = OnceLock::new();
    CASE.get_or_init(|| field_inline::generate_eqpoly(None))
}

#[cfg(feature = "field-inline")]
pub fn akita_committed_field_inline_eqpoly_case() -> &'static AkitaFixtureCase {
    static CASE: OnceLock<AkitaFixtureCase> = OnceLock::new();
    CASE.get_or_init(|| field_inline::generate_eqpoly(Some(AkitaChunkProfile::new(1, 0))))
}

#[cfg(feature = "field-inline")]
mod field_inline {
    use std::sync::Arc;

    use common::jolt_device::{MemoryConfig, MemoryLayout};
    use jolt_akita::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme};
    use jolt_host::{JoltProgramSource, Program};
    use jolt_program::execution::{ExecutionBackend, JoltProgram, TraceInputs, TraceOutput};
    use jolt_program::preprocess::JoltProgramPreprocessing;
    use jolt_prover::akita::preprocessing::AkitaVc;
    use jolt_prover::JoltBackend;
    use jolt_prover::{akita, ProverConfig};
    use jolt_transcript::{Keccak, ProverState};
    use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};
    use tracer::execution_backend::TracerBackend;

    use super::AkitaFixtureCase;

    const MAX_PADDED_TRACE_LENGTH: usize = 1 << 16;
    const EQ_PAIRS: [[u64; 2]; 4] = [
        [u64::MAX, u64::MAX - 1],
        [u64::MAX - 2, 2],
        [11, 13],
        [u64::MAX - 3, 9],
    ];

    /// `eq(r, x) = Π_i (r_i·x_i + (1 − r_i)(1 − x_i))` over the Akita axis's
    /// proof field, pinned as four canonical little-endian u64 limbs (the
    /// 16-byte fp128 form fills the low two; the guest Horner-recomposes them
    /// in whatever field it proves over).
    fn eqpoly_inputs() -> Vec<u8> {
        jolt_host::field_inline::eqpoly_inputs::<AkitaField>(EQ_PAIRS)
            .expect("field-ops input encoding")
    }

    fn trace_modular(
        program: &JoltProgram,
        memory_layout: &MemoryLayout,
        inputs: &[u8],
    ) -> TraceOutput {
        let memory_config = MemoryConfig {
            max_untrusted_advice_size: memory_layout.max_untrusted_advice_size,
            max_trusted_advice_size: memory_layout.max_trusted_advice_size,
            max_input_size: memory_layout.max_input_size,
            max_output_size: memory_layout.max_output_size,
            stack_size: memory_layout.stack_size,
            heap_size: memory_layout.heap_size,
            program_size: Some(memory_layout.program_size),
        };
        TracerBackend::new()
            .trace(
                program,
                TraceInputs {
                    inputs: inputs.to_vec(),
                    untrusted_advice: Vec::new(),
                    trusted_advice: Vec::new(),
                    memory_config,
                    advice_tape: None,
                },
            )
            .expect("modular trace")
    }

    pub(super) fn generate_eqpoly(
        committed_profile: Option<AkitaChunkProfile>,
    ) -> AkitaFixtureCase {
        let inputs = eqpoly_inputs();
        let mut program = Program::new("field-ops-guest");
        program.enable_field_inline();
        let (_, _, _, io_device) = program.trace(&inputs, &[], &[]);
        let jolt_program = Arc::new(
            program
                .build_jolt_program()
                .expect("build field-inline program"),
        );
        let program_preprocessing = JoltProgramPreprocessing::new(
            jolt_program.expanded_bytecode.clone(),
            jolt_program.memory_init.clone(),
            io_device.memory_layout.clone(),
            jolt_program.entry_address,
            MAX_PADDED_TRACE_LENGTH,
            program.instruction_profile(),
        )
        .expect("field-inline preprocessing");
        let memory_layout = io_device.memory_layout.clone();
        let trace_output = trace_modular(&jolt_program, &memory_layout, &inputs);
        let public_io = trace_output.device.clone();

        let mut config = ProverConfig::derive_from_dimensions::<AkitaField>(
            trace_output.dimensions,
            &memory_layout,
            program_preprocessing.ram.min_bytecode_address,
            program_preprocessing.ram.bytecode_words.len(),
            MAX_PADDED_TRACE_LENGTH,
        )
        .expect("derive config");
        let log_t = config.trace_length.ilog2() as usize;
        let preprocess = if let Some(profile) = committed_profile {
            config.akita_chunk_profile = profile;
            akita::preprocessing::preprocess_committed
        } else {
            akita::preprocessing::preprocess_full
        };
        let prover_preprocessing = preprocess(
            &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
            program_preprocessing,
            &config,
        )
        .expect("field-inline Akita preprocessing");

        let program_preprocessing = prover_preprocessing
            .program_arc()
            .expect("full program preprocessing");
        let witness = TraceBackend::try_new(
            JoltVmWitnessConfig::new(log_t, config.ram_K, config.one_hot_config),
            JoltVmWitnessInputs::new(&jolt_program, &program_preprocessing, trace_output),
        )
        .expect("trace witness")
        .with_field_inline()
        .expect("field-inline witness view");
        let proof = akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
            JoltBackend::optimized().with_witness(&witness),
            &prover_preprocessing,
            &config,
            None,
            &public_io,
        )
        .expect("Akita field-inline prove");
        AkitaFixtureCase {
            preprocessing: prover_preprocessing.verifier,
            public_io,
            proof,
            trusted_advice_commitment: None,
        }
    }
}

#[cfg(all(feature = "zk", not(feature = "field-inline")))]
pub mod whiteout {
    use akita_params::zk::AkitaZkConfig;
    use common::jolt_device::JoltDevice;
    use jolt_akita::{
        zk::{AkitaZkScheduleArtifacts, AkitaZkVerifierSetup, CompletionMode, DEFAULT_CUT_LEVEL},
        AkitaChunkProfile, AkitaCommitment, AkitaScheduleArtifacts,
    };
    use jolt_prover::akita::{
        preprocessing::AkitaVerifierPreprocessing,
        zk::{self, AkitaZkFinalGroup, AkitaZkJoltProof, AkitaZkOpening, AkitaZkSetup},
    };
    use jolt_verifier::{stages::zk::akita_zk::PadSchedule, ProofTranscriptConfig, VerifierError};
    use rand_core::OsRng;

    use super::{derive_config, fixture_witness, prepare_advice, prepare_muldiv};

    pub enum Guest {
        Muldiv,
        CommittedAdvice,
    }

    pub struct WhiteoutCase {
        pub preprocessing: AkitaVerifierPreprocessing,
        pub verifier: AkitaZkVerifierSetup,
        pub schedule: PadSchedule,
        pub public_io: JoltDevice,
        pub proof: AkitaZkJoltProof,
        trusted: Option<AkitaCommitment>,
    }

    impl WhiteoutCase {
        pub fn verify(&self, io: &JoltDevice) -> Result<(), VerifierError> {
            zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                &self.preprocessing,
                &self.verifier,
                &self.proof,
                io,
                self.trusted.as_ref(),
            )
        }
    }

    impl Guest {
        pub fn prove(self) -> WhiteoutCase {
            let (run, trusted_bytes, mode) = match self {
                Self::Muldiv => (prepare_muldiv(), None, CompletionMode::Offload),
                Self::CommittedAdvice => {
                    let (run, bytes) = prepare_advice();
                    (run, Some(bytes), CompletionMode::Direct)
                }
            };
            let config = derive_config(&run);
            let artifacts = AkitaZkScheduleArtifacts::shared_from_default_directory(
                AkitaZkConfig::new(DEFAULT_CUT_LEVEL, 7, 256).expect("Whiteout parameters"),
                mode,
            )
            .expect("Whiteout schedules");
            let group = AkitaZkFinalGroup::OneHotK16;
            let prover = AkitaZkSetup::from_zk_schedule_artifacts(group, artifacts.clone());
            let verifier = AkitaZkVerifierSetup::from_zk_schedule_artifacts(group, artifacts);
            let mut public_io = run.trace.device.clone();
            let advice = (
                !public_io.untrusted_advice.is_empty(),
                trusted_bytes.is_some(),
            );
            let preprocess = match self {
                Self::Muldiv => zk::preprocess_full,
                Self::CommittedAdvice => zk::preprocess_committed,
            };
            let prep = preprocess(
                &AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(
                    8, 2,
                )),
                &prover,
                run.program_preprocessing,
                &config,
                advice.0,
                advice.1,
            )
            .expect("Whiteout preprocessing");
            let trusted = trusted_bytes.map(|bytes| {
                zk::commit_trusted_advice(&prover, &prep, &config, advice.0, &bytes)
                    .expect("Whiteout trusted advice")
            });
            let witness = fixture_witness(
                &run.program,
                &prep.program_arc().expect("full program"),
                run.trace,
                &config,
                advice.1,
            );
            let proof = zk::prove(
                witness,
                &prep,
                &prover,
                &config,
                trusted.as_ref(),
                &public_io,
                &mut OsRng,
            )
            .expect("Whiteout proof");
            public_io.untrusted_advice.clear();
            public_io.trusted_advice.clear();
            let schedule = zk::prepare_verifier(
                &prep.verifier,
                &verifier,
                ProofTranscriptConfig {
                    rw_config: config.rw_config,
                    one_hot_config: config.one_hot_config,
                    trace_polynomial_order: config.trace_polynomial_order,
                },
                config.trace_length,
                config.ram_K,
                advice,
            )
            .expect("prepare Whiteout verifier");
            WhiteoutCase {
                preprocessing: prep.verifier,
                verifier,
                schedule,
                public_io,
                proof,
                trusted: trusted.map(|object| object.commitment),
            }
        }
    }
}
