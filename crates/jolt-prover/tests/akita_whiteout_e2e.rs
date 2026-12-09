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

#[path = "akita_whiteout/benchmark.rs"]
mod benchmark;
#[cfg(feature = "zk")]
#[path = "akita_whiteout/schedule_cases.rs"]
mod schedule_cases;
#[cfg(feature = "zk")]
#[path = "akita_whiteout/tail.rs"]
mod tail;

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
    akita_params::whiteout::WhiteoutConfig,
    jolt_akita::whiteout::AkitaZkScheduleArtifacts,
    jolt_field::One,
    jolt_prover::{
        akita::whiteout::{
            self, AkitaWhiteoutFinalGroup, AkitaWhiteoutOpening, AkitaWhiteoutSetup,
            WhiteoutJoltProof,
        },
        akita::witness::AdviceObject,
    },
    jolt_verifier::VerifierError,
    jolt_witness::{JoltVmWitnessInputs, TraceBackend},
    rand_core::OsRng,
    std::sync::{Arc, LazyLock},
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

fn clear_schedules() -> std::sync::Arc<AkitaScheduleArtifacts> {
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

#[cfg(feature = "zk")]
fn setup(config: &ProverConfig) -> AkitaWhiteoutSetup {
    let group = match config.one_hot_config.committed_chunk_bits() {
        4 => AkitaWhiteoutFinalGroup::OneHotK16,
        8 => AkitaWhiteoutFinalGroup::OneHotK256,
        bits => unreachable!("invalid Akita chunk width {bits}"),
    };
    const ALPHA: u32 = 24;
    let Ok(alpha) = std::env::var("JOLT_ZK_ALPHA") else {
        static ARTIFACTS: LazyLock<Arc<AkitaZkScheduleArtifacts>> = LazyLock::new(|| {
            let config = WhiteoutConfig::new(3, 7, ALPHA, 256).expect("Akita ZK configuration");
            Arc::new(
                AkitaZkScheduleArtifacts::from_default_directory(config)
                    .expect("Akita ZK artifacts"),
            )
        });
        return AkitaWhiteoutSetup::from_zk_schedule_artifacts(group, Arc::clone(&ARTIFACTS));
    };
    let alpha = alpha.parse().expect("integer alpha");
    let cut = std::env::var("JOLT_ZK_CUT").map_or_else(
        |_| {
            if config.trace_length >= (1 << 14) {
                3
            } else {
                2
            }
        },
        |value| value.parse().expect("integer cut"),
    );
    AkitaWhiteoutSetup::new_on_demand(
        group,
        WhiteoutConfig::new(cut, 7, alpha, 256).expect("Whiteout parameters"),
    )
    .expect("Whiteout setup")
}

#[cfg(feature = "zk")]
fn preprocess_whiteout(
    run: &PreparedGuest,
    config: &ProverConfig,
    setup: &AkitaWhiteoutSetup,
) -> AkitaProverPreprocessing {
    whiteout::preprocess_full(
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
    setup: &AkitaWhiteoutSetup,
    config: &ProverConfig,
    trusted: Option<&AdviceObject<AkitaScheme>>,
) -> (WhiteoutJoltProof, JoltDevice) {
    let io = run.trace.device.clone();
    let program = preprocessing.program_arc().expect("full program");
    let witness = TraceBackend::new(
        witness_config(config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let proof = whiteout::prove(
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
fn whiteout_verifier_rejects_clear_payload() {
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
    proof.protocol = JOLT_VERIFIER_CONFIG;
    let result = verify::<AkitaField, AkitaScheme, AkitaVc, VerifierState<'_, Keccak>>(
        &preprocessing.verifier,
        &io,
        &proof,
        None,
    );
    assert!(matches!(
        result,
        Err(VerifierError::ProtocolAxisUnimplemented {
            axis: "zero knowledge",
            ..
        })
    ));
}

#[cfg(feature = "zk")]
#[test]
fn whiteout_muldiv_rejects_tampering() {
    support::with_zk_stack(|| {
        let run = muldiv();
        let config = config(&run);
        let prover_setup = setup(&config);
        let preprocessing = preprocess_whiteout(&run, &config, &prover_setup);
        let (proof, io) = prove(run, &preprocessing, &prover_setup, &config, None);
        let setup = setup(&config);
        let verify = |proof: &WhiteoutJoltProof, io| {
            whiteout::verify_whiteout::<_, _, AkitaWhiteoutOpening>(
                &preprocessing.verifier,
                &setup,
                proof,
                io,
                None,
            )
        };
        assert!(verify(&proof, &io).is_err(), "unprepared verifier");
        let prepared_layout =
            whiteout::prepare_verifier(&preprocessing.verifier, &setup, &config, false, false)
                .expect("prepare verifier pad schedule");
        let context = jolt_verifier::stages::zk::whiteout::WhiteoutContext::new(
            &preprocessing.verifier,
            &proof.statement,
            &io,
            None,
        )
        .expect("Whiteout verification context");
        let shape = setup
            .prepare_shape(&context.groups.shape())
            .expect("opening shape");
        let proof_layout = context
            .pad_layout::<AkitaWhiteoutOpening>(&shape)
            .expect("proof pad schedule");
        assert_eq!(prepared_layout.layout, proof_layout.layout);
        assert_eq!(
            prepared_layout.prefix_auxiliary,
            proof_layout.prefix_auxiliary
        );
        verify(&proof, &io).expect("verify Whiteout muldiv");
        let encoded = postcard::to_stdvec(&proof).expect("serialize proof");
        let decoded = postcard::from_bytes(&encoded).expect("deserialize proof");
        verify(&decoded, &io).expect("verify decoded Whiteout proof");

        let mut changed = proof.clone();
        changed.narg[0] ^= 1;
        assert!(verify(&changed, &io).is_err(), "pad commitment");
        let mut changed = proof.clone();
        changed.narg.push(0);
        assert!(verify(&changed, &io).is_err(), "trailing NARG data");
        let mut changed = proof.clone();
        changed.statement.trace_length /= 2;
        assert!(verify(&changed, &io).is_err(), "header trace length");
        let mut other_io = io.clone();
        other_io.outputs[0] ^= 1;
        assert!(verify(&proof, &other_io).is_err(), "public output");
        let mut changed = proof.clone();
        let _ = changed.masked_messages.values.pop();
        assert!(verify(&changed, &io).is_err(), "truncated tape");
        let count = proof.masked_messages.values.len();
        for index in [0, count / 4, count / 2, 3 * count / 4, count - 1] {
            let mut changed = proof.clone();
            changed.masked_messages.values[index] += AkitaField::one();
            assert!(
                verify(&changed, &io).is_err(),
                "masked tape at index {index}"
            );
        }

        let frames = tail::decode(&proof, &preprocessing, &setup, &io);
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
fn whiteout_private_advice_marginals() {
    use jolt_field::CanonicalBytes;
    use std::collections::BTreeSet;

    support::with_zk_stack(|| {
        let run = advice(17);
        let shape = config(&run);
        let setup = setup(&shape);
        let preprocessing = preprocess_whiteout(&run, &shape, &setup);
        let mut public_statement = None;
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
                whiteout::verify_whiteout::<_, _, AkitaWhiteoutOpening>(
                    &preprocessing.verifier,
                    &setup,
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
                        whiteout::verify_whiteout::<_, _, AkitaWhiteoutOpening>(
                            &preprocessing.verifier,
                            &setup,
                            &changed,
                            &io,
                            None,
                        )
                        .is_err(),
                        "the Stage 4 staged advice claim must be bound"
                    );
                }
                let frames = tail::decode(&proof, &preprocessing, &setup, &io);
                assert!(pad_frames.insert(proof.narg[..frames.pad_len].to_vec()));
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
fn whiteout_committed_program_and_trusted_advice() {
    support::with_zk_stack(|| {
        let run = committed_advice();
        let config = config(&run);
        let setup = setup(&config);
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let preprocessing = whiteout::preprocess_committed(
            &schedules,
            &setup,
            run.preprocessing.clone(),
            &config,
            true,
            true,
        )
        .expect("preprocess committed program for Whiteout");
        let trusted = whiteout::commit_trusted_advice(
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
        whiteout::verify_whiteout::<_, _, AkitaWhiteoutOpening>(
            &preprocessing.verifier,
            &setup,
            &proof,
            &io,
            Some(&trusted.commitment),
        )
        .expect("verify committed program and trusted advice");
    });
}
