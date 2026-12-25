#![cfg(all(
    feature = "akita",
    feature = "prover-fixtures",
    not(feature = "field-inline")
))]
#![expect(
    clippy::expect_used,
    reason = "the test fails at the first fixture or proof error"
)]

mod support;

extern crate jolt_inlines_keccak256;
extern crate jolt_inlines_ntt;
extern crate jolt_inlines_p256;
extern crate jolt_inlines_sha2;

#[path = "akita_zk/benchmark.rs"]
mod benchmark;
#[path = "akita_zk/mdoc.rs"]
mod mdoc;
#[cfg(feature = "zk")]
#[path = "akita_zk/schedule_cases.rs"]
mod schedule_cases;
#[cfg(feature = "zk")]
#[path = "akita_zk/tail.rs"]
mod tail;

use std::sync::Arc;

use common::jolt_device::JoltDevice;
use jolt_akita::{AkitaChunkProfile, AkitaField, AkitaScheduleArtifacts, AkitaScheme};
use jolt_prover::{
    akita::{
        self,
        preprocessing::{preprocess_full_with_advice, AkitaProverPreprocessing, AkitaVc},
    },
    JoltBackend, ProverConfig,
};
use jolt_transcript::{Keccak, ProverState};
use jolt_verifier::JoltProof;
use jolt_witness::{JoltVmWitnessConfig, JoltWitnessPlane};
use support::{GuestCase, PreparedGuest};

#[cfg(feature = "zk")]
use {
    akita_params::zk::AkitaZkConfig,
    jolt_akita::zk::{
        AkitaZkScheduleArtifacts, AkitaZkVerifierSetup, CompletionMode, DEFAULT_CUT_LEVEL,
    },
    jolt_field::One,
    jolt_prover::{
        akita::preprocessing::AkitaVerifierPreprocessing,
        akita::witness::AdviceObject,
        akita::zk::{self, AkitaZkFinalGroup, AkitaZkJoltProof, AkitaZkOpening, AkitaZkSetup},
        PreprocessingError,
    },
    jolt_verifier::{
        stages::zk::akita_zk::{AkitaZkContext, PadSchedule},
        ProofTranscriptConfig, VerifierError, ZkConfig,
    },
    jolt_witness::{JoltVmWitnessInputs, TraceBackend},
    rand_core::OsRng,
};

fn prepare(name: &'static str, inputs: Vec<u8>, output: Vec<u8>) -> PreparedGuest {
    support::prepare(&GuestCase {
        inputs,
        expected_output: Some(output),
        ..GuestCase::new(name)
    })
}

fn config(run: &PreparedGuest) -> ProverConfig {
    ProverConfig::derive_from_dimensions::<AkitaField>(
        run.trace.dimensions,
        &run.preprocessing.memory_layout,
        run.preprocessing.ram.min_bytecode_address,
        run.preprocessing.ram.bytecode_words.len(),
        run.preprocessing.max_padded_trace_length,
    )
    .expect("derive config")
}

fn clear_schedules() -> Arc<AkitaScheduleArtifacts> {
    AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2))
}

fn preprocess(run: &PreparedGuest, config: &ProverConfig) -> AkitaProverPreprocessing {
    preprocess_full_with_advice(
        &clear_schedules(),
        run.preprocessing.clone(),
        config,
        !run.trace.device.untrusted_advice.is_empty(),
        false,
    )
    .expect("Akita preprocessing")
}

fn muldiv() -> PreparedGuest {
    prepare(
        "muldiv-guest",
        postcard::to_stdvec(&[9u32, 5, 3]).expect("encode muldiv input"),
        postcard::to_stdvec(&15u32).expect("encode muldiv output"),
    )
}

fn fibonacci(n: u32, max_trace_length: usize) -> PreparedGuest {
    let (mut a, mut b) = (0u128, 1u128);
    for _ in 1..n {
        (a, b) = (b, a.wrapping_add(b));
    }
    support::prepare(&GuestCase {
        inputs: postcard::to_stdvec(&n).expect("encode Fibonacci input"),
        expected_output: Some(postcard::to_stdvec(&b).expect("encode Fibonacci output")),
        max_padded_trace_length: Some(max_trace_length),
        ..GuestCase::new("fibonacci-guest")
    })
}

fn sha2() -> PreparedGuest {
    use sha2::{Digest, Sha256};

    let input = [5u8; 32];
    let output: [u8; 32] = Sha256::digest(input).into();
    support::prepare(&GuestCase {
        inputs: postcard::to_stdvec(input.as_slice()).expect("encode SHA-2 input"),
        expected_output: Some(postcard::to_stdvec(&output).expect("encode SHA-2 output")),
        max_padded_trace_length: Some(1 << 16),
        ..GuestCase::new("sha2-guest")
    })
}

fn sha2_chain() -> PreparedGuest {
    use sha2::{Digest, Sha256};

    let input = [5u8; 32];
    let iterations = 200u32;
    let output = (0..iterations).fold(input, |hash, _| Sha256::digest(hash).into());
    support::prepare(&GuestCase {
        inputs: postcard::to_stdvec(&(input, iterations)).expect("encode SHA-2 chain input"),
        expected_output: Some(postcard::to_stdvec(&output).expect("encode SHA-2 chain output")),
        max_padded_trace_length: Some(1 << 22),
        ..GuestCase::new("sha2-chain-guest")
    })
}

fn witness_config(config: &ProverConfig, io: &JoltDevice) -> JoltVmWitnessConfig {
    JoltVmWitnessConfig::new(
        config.trace_length.ilog2() as usize,
        config.ram_K,
        config.one_hot_config,
    )
    .include_untrusted_advice(!io.untrusted_advice.is_empty())
    .include_trusted_advice(!io.trusted_advice.is_empty())
}

fn prove_clear(
    witness: impl JoltWitnessPlane<AkitaField>,
    prep: &AkitaProverPreprocessing,
    config: &ProverConfig,
    io: &JoltDevice,
) -> JoltProof<AkitaScheme, AkitaVc> {
    akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
        JoltBackend::optimized().with_witness(witness),
        prep,
        config,
        None,
        io,
    )
    .expect("prove clear Akita guest")
}

/// The cut level to prove at, from `JOLT_ZK_CUT`; the bundle must hold rows
/// at that cut level.
#[cfg(feature = "zk")]
fn schedule_cut() -> u32 {
    std::env::var("JOLT_ZK_CUT").map_or(DEFAULT_CUT_LEVEL, |cut| {
        cut.parse().expect("integer cut level")
    })
}

#[cfg(feature = "zk")]
fn completion_mode() -> CompletionMode {
    use std::env::VarError;

    match std::env::var("JOLT_ZK_OFFLOAD_TAIL").as_deref() {
        Ok("1") => Some(CompletionMode::Offload),
        Ok("0") | Err(VarError::NotPresent) => Some(CompletionMode::Direct),
        _ => None,
    }
    .expect("JOLT_ZK_OFFLOAD_TAIL must be 0 or 1")
}

#[cfg(feature = "zk")]
fn schedule_bundle(config: &ProverConfig) -> (AkitaZkFinalGroup, Arc<AkitaZkScheduleArtifacts>) {
    let group = match config.one_hot_config.committed_chunk_bits() {
        4 => AkitaZkFinalGroup::OneHotK16,
        8 => AkitaZkFinalGroup::OneHotK256,
        bits => unreachable!("invalid Akita chunk width {bits}"),
    };
    let config = AkitaZkConfig::new(schedule_cut(), 7, 256).expect("Akita ZK configuration");
    let artifacts =
        AkitaZkScheduleArtifacts::shared_from_default_directory(config, completion_mode())
            .expect("Akita ZK artifacts");
    (group, artifacts)
}

#[cfg(feature = "zk")]
fn setup(config: &ProverConfig) -> AkitaZkSetup {
    let (group, artifacts) = schedule_bundle(config);
    AkitaZkSetup::from_zk_schedule_artifacts(group, artifacts)
}

#[cfg(feature = "zk")]
fn verifier_setup(config: &ProverConfig) -> AkitaZkVerifierSetup {
    let (group, artifacts) = schedule_bundle(config);
    AkitaZkVerifierSetup::from_zk_schedule_artifacts(group, artifacts)
}

#[cfg(feature = "zk")]
fn prepare_verifier(
    preprocessing: &AkitaVerifierPreprocessing,
    setup: &AkitaZkVerifierSetup,
    config: &ProverConfig,
    advice: (bool, bool),
) -> Result<PadSchedule, VerifierError> {
    zk::prepare_verifier(
        preprocessing,
        setup,
        ProofTranscriptConfig {
            rw_config: config.rw_config,
            one_hot_config: config.one_hot_config,
            trace_polynomial_order: config.trace_polynomial_order,
        },
        config.trace_length,
        config.ram_K,
        advice,
    )
}

#[cfg(feature = "zk")]
fn preprocess_akita_zk(
    run: &PreparedGuest,
    config: &ProverConfig,
    setup: &AkitaZkSetup,
) -> AkitaProverPreprocessing {
    zk::preprocess_full(
        &clear_schedules(),
        setup,
        run.preprocessing.clone(),
        config,
        !run.trace.device.untrusted_advice.is_empty(),
        false,
    )
    .expect("Akita ZK prover preprocessing")
}

#[cfg(feature = "zk")]
fn prove(
    run: PreparedGuest,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaZkSetup,
    config: &ProverConfig,
    trusted: Option<&AdviceObject<AkitaScheme>>,
) -> (AkitaZkJoltProof, JoltDevice) {
    let io = run.trace.device.clone();
    let program = preprocessing.program_arc().expect("full program");
    let witness = TraceBackend::new(
        witness_config(config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let proof = zk::prove(
        witness,
        preprocessing,
        setup,
        config,
        trusted,
        &io,
        &mut OsRng,
    )
    .expect("prove Whiteout guest");
    (proof, io)
}

#[cfg(feature = "zk")]
#[test]
fn akita_zk_verifier_rejects_clear_payload() {
    use jolt_transcript::VerifierState;
    use jolt_verifier::{config::JOLT_VERIFIER_CONFIG, verify};

    let run = muldiv();
    let config = config(&run);
    let preprocessing = preprocess(&run, &config);
    let io = run.trace.device.clone();
    let program = preprocessing.program_arc().expect("full program");
    let witness = TraceBackend::new(
        witness_config(&config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let mut proof = prove_clear(witness, &preprocessing, &config, &io);
    let verify_clear = |proof: &JoltProof<AkitaScheme, AkitaVc>| {
        verify::<AkitaField, AkitaScheme, AkitaVc, VerifierState<'_, Keccak>>(
            &preprocessing.verifier,
            &io,
            proof,
            None,
        )
    };
    assert!(matches!(
        verify_clear(&proof),
        Err(VerifierError::ProtocolConfigMismatch { .. })
    ));
    proof.protocol = JOLT_VERIFIER_CONFIG;
    assert!(matches!(
        verify_clear(&proof),
        Err(VerifierError::ProtocolAxisUnimplemented {
            axis: "zero knowledge",
            ..
        })
    ));
}

#[cfg(feature = "zk")]
#[test]
fn akita_zk_muldiv_rejects_tampering() {
    support::with_zk_stack(|| {
        let run = muldiv();
        let config = config(&run);
        let prover_setup = setup(&config);
        let preprocessing = preprocess_akita_zk(&run, &config, &prover_setup);
        let setup = verifier_setup(&config);
        let preprocess_invalid = |invalid: &ProverConfig| {
            zk::preprocess_full(
                &clear_schedules(),
                &prover_setup,
                run.preprocessing.clone(),
                invalid,
                false,
                false,
            )
        };
        let mut invalid = config;
        invalid.trace_length = 0;
        assert!(matches!(
            preprocess_invalid(&invalid),
            Err(PreprocessingError::Verifier(
                VerifierError::InvalidTraceLength { got: 0, .. }
            ))
        ));
        assert!(matches!(
            prepare_verifier(&preprocessing.verifier, &setup, &invalid, (false, false)),
            Err(VerifierError::InvalidTraceLength { got: 0, .. })
        ));
        invalid = config;
        invalid.ram_K = 0;
        assert!(matches!(
            preprocess_invalid(&invalid),
            Err(PreprocessingError::Verifier(VerifierError::InvalidRamK {
                got: 0,
                ..
            }))
        ));
        assert!(matches!(
            prepare_verifier(&preprocessing.verifier, &setup, &invalid, (false, false)),
            Err(VerifierError::InvalidRamK { got: 0, .. })
        ));
        let (proof, io) = prove(run, &preprocessing, &prover_setup, &config, None);
        let verify = |proof: &AkitaZkJoltProof, io| {
            zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                &preprocessing.verifier,
                &setup,
                proof,
                io,
                None,
            )
        };
        assert!(verify(&proof, &io).is_err(), "unprepared verifier");
        let prepared_layout =
            prepare_verifier(&preprocessing.verifier, &setup, &config, (false, false))
                .expect("prepare verifier pad schedule");
        let context = AkitaZkContext::new(&preprocessing.verifier, &proof.statement, &io, None)
            .expect("Whiteout verification context");
        let shape = setup
            .prepare_shape(&context.groups.shape())
            .expect("opening shape");
        let proof_layout = context
            .pad_layout::<AkitaZkOpening>(&shape)
            .expect("proof pad schedule");
        assert_eq!(prepared_layout.layout, proof_layout.layout);
        assert_eq!(
            prepared_layout.prefix_auxiliary,
            proof_layout.prefix_auxiliary
        );
        verify(&proof, &io).expect("verify Whiteout muldiv");
        for mode in [ZkConfig::Transparent, ZkConfig::BlindFold] {
            let mut changed = proof.clone();
            changed.statement.protocol.zk = mode;
            assert!(matches!(
                verify(&changed, &io),
                Err(VerifierError::ProtocolConfigMismatch { .. })
            ));
        }
        let encoded = postcard::to_stdvec(&proof).expect("serialize proof");
        let decoded = postcard::from_bytes(&encoded).expect("deserialize proof");
        verify(&decoded, &io).expect("verify decoded Whiteout proof");

        for (name, offset) in [("run salt", 0), ("pad commitment", 32)] {
            let mut changed = proof.clone();
            changed.narg[offset] ^= 1;
            assert!(verify(&changed, &io).is_err(), "{name}");
        }
        let mut changed = proof.clone();
        changed.narg.push(0);
        assert!(verify(&changed, &io).is_err(), "trailing NARG data");
        let mut changed = proof.clone();
        changed.statement.trace_length /= 2;
        assert!(verify(&changed, &io).is_err(), "header trace length");
        let mut other_io = io.clone();
        other_io.panic = !io.panic;
        assert!(verify(&proof, &other_io).is_err(), "panic flag");
        let mut other_io = io.clone();
        other_io.outputs[0] ^= 1;
        assert!(verify(&proof, &other_io).is_err(), "public output");
        let mut changed = proof.clone();
        let _ = changed.masked_messages.values.pop();
        assert!(verify(&changed, &io).is_err(), "truncated tape");
        let mut changed = proof.clone();
        changed.masked_messages.values.push(AkitaField::one());
        assert!(verify(&changed, &io).is_err(), "extra masked message");
        let count = proof.masked_messages.values.len();
        for index in [0, count / 4, count / 2, 3 * count / 4, count - 1] {
            let mut changed = proof.clone();
            changed.masked_messages.values[index] += AkitaField::one();
            assert!(
                verify(&changed, &io).is_err(),
                "masked tape at index {index}"
            );
        }

        let frames = tail::decode(&proof, &preprocessing, &prover_setup, &io);
        for (name, changed) in frames.tampered(&proof) {
            assert!(verify(&changed, &io).is_err(), "{name}");
        }
    });
}

#[cfg(feature = "zk")]
fn advice(low: u64) -> PreparedGuest {
    let high = 0x1020_3040_5060_7080u64;
    support::prepare(&GuestCase {
        func: Some("rounded_advice"),
        max_untrusted_advice_size: Some(12),
        untrusted_advice: [low.to_le_bytes(), high.to_le_bytes()].concat(),
        expected_output: Some(postcard::to_stdvec(&high).expect("encode advice guest output")),
        ..GuestCase::new("memory-ops-guest")
    })
}

#[cfg(feature = "zk")]
#[test]
fn akita_zk_private_advice_marginals() {
    use jolt_field::CanonicalBytes;
    use std::collections::BTreeSet;

    support::with_zk_stack(|| {
        let run = advice(17);
        let shape = config(&run);
        let setup = setup(&shape);
        let preprocessing = preprocess_akita_zk(&run, &shape, &setup);
        let verifier = verifier_setup(&shape);
        let _ = prepare_verifier(&preprocessing.verifier, &verifier, &shape, (true, false))
            .expect("prepare advice verifier");
        let mut public_statement = None;
        let mut run_salts = BTreeSet::new();
        let mut pad_frames = BTreeSet::new();
        let mut projection_responses = BTreeSet::new();
        let mut bins = [(0u32, 0u32); 2];
        for (group, private) in [17, 99991].into_iter().enumerate() {
            for repetition in 0..2 {
                let run = advice(private);
                assert_eq!(config(&run), shape);
                let (proof, mut io) = prove(run, &preprocessing, &setup, &shape, None);
                io.untrusted_advice.clear();
                let public = (
                    io.inputs.clone(),
                    io.outputs.clone(),
                    io.memory_layout.clone(),
                    io.panic,
                );
                assert_eq!(
                    &public,
                    public_statement.get_or_insert_with(|| public.clone())
                );
                zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                    &preprocessing.verifier,
                    &verifier,
                    &proof,
                    &io,
                    None,
                )
                .expect("verify Whiteout advice");
                if group == 0 && repetition == 0 {
                    let mut changed = proof.clone();
                    let index = tail::staged_advice_slot(&proof, &preprocessing, &setup, &io);
                    changed.masked_messages.values[index] += AkitaField::one();
                    assert!(
                        zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                            &preprocessing.verifier,
                            &verifier,
                            &changed,
                            &io,
                            None,
                        )
                        .is_err(),
                        "the Stage 4 staged advice claim must be bound"
                    );
                }
                let frames = tail::decode(&proof, &preprocessing, &setup, &io);
                assert!(run_salts.insert(proof.narg[..32].to_vec()));
                assert!(pad_frames.insert(proof.narg[32..32 + frames.pad_len].to_vec()));
                assert!(projection_responses.insert(frames.proof.completion.packed_projection));
                for value in &proof.masked_messages.values {
                    let mut bytes = [0; AkitaField::NUM_BYTES];
                    value.to_bytes_le(&mut bytes);
                    bins[group].0 += u32::from(bytes[0] & 1);
                    bins[group].1 += 1;
                }
            }
        }
        let [(a, n), (b, m)] = bins;
        assert_eq!(
            n, m,
            "the observable tape must have witness-independent length"
        );
        assert!(
            a.abs_diff(n / 2) < n / 10 && b.abs_diff(m / 2) < m / 10,
            "low bits of masked evaluations were imbalanced: {bins:?}"
        );
        assert!(
            a.abs_diff(b) < n / 10,
            "private-input groups differ: {bins:?}"
        );
    });
}

#[cfg(feature = "zk")]
fn committed_advice() -> PreparedGuest {
    let encode = |value: u64| postcard::to_stdvec(&value).expect("encode guest data");
    support::prepare(&GuestCase {
        inputs: encode(12),
        expected_output: Some(encode(26)),
        trusted_advice: encode(7),
        untrusted_advice: encode(5),
        ..GuestCase::new("advice-consumer-guest")
    })
}

#[cfg(feature = "zk")]
#[test]
fn akita_zk_committed_program_and_trusted_advice() {
    support::with_zk_stack(|| {
        let run = committed_advice();
        let config = config(&run);
        let setup = setup(&config);
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let preprocessing = zk::preprocess_committed(
            &schedules,
            &setup,
            run.preprocessing.clone(),
            &config,
            true,
            true,
        )
        .expect("preprocess committed program for Whiteout");
        let trusted = zk::commit_trusted_advice(
            &setup,
            &preprocessing,
            &config,
            true,
            &run.trace.device.trusted_advice,
        )
        .expect("commit Whiteout trusted advice");
        let (proof, mut io) = prove(run, &preprocessing, &setup, &config, Some(&trusted));
        io.untrusted_advice.clear();
        io.trusted_advice.clear();
        let verifier = verifier_setup(&config);
        let _ = prepare_verifier(&preprocessing.verifier, &verifier, &config, (true, true))
            .expect("prepare committed-program verifier");
        zk::verify_akita_zk::<_, _, AkitaZkOpening>(
            &preprocessing.verifier,
            &verifier,
            &proof,
            &io,
            Some(&trusted.commitment),
        )
        .expect("verify committed program and trusted advice");
        assert!(
            zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                &preprocessing.verifier,
                &verifier,
                &proof,
                &io,
                None,
            )
            .is_err(),
            "missing trusted advice commitment"
        );
    });
}
