use std::{env, fs, sync::Arc};

use jolt_akita::zk::AkitaZkSetup;
use jolt_akita::zk::{ZkScheduleCase, ZkScheduleGroup};
use jolt_claims::protocols::jolt::JoltRelationId;
use jolt_verifier::{
    config::MIN_PADDED_TRACE_LENGTH,
    stages::{formula_dimensions_from_parts, zk::akita_zk::GroupPlans},
    JoltVerifierPreprocessing, ProgramPreprocessing, ProofTranscriptConfig,
};

use super::{
    advice, committed_advice, config, fibonacci, muldiv, sha2, sha2_chain, zk, AkitaChunkProfile,
    AkitaField, AkitaScheduleArtifacts, AkitaZkConfig, PreparedGuest, ProverConfig,
};

#[test]
#[ignore = "offline input for gen_zk_schedules"]
fn collect_zk_schedule_cases() {
    let path =
        env::var_os("JOLT_ZK_SCHEDULE_CASES").expect("destination for public schedule inputs");
    let max_log_t = env::var("JOLT_ZK_SCHEDULE_MAX_LOG_T").map_or(24, |value| {
        value.parse().expect("maximum Fibonacci trace exponent")
    });
    let cuts = schedule_cuts();
    super::support::with_zk_stack(move || {
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let mut cases = Vec::new();
        let fib = fibonacci(10, 1 << max_log_t);
        let mut fib_config = config(&fib);
        // These PCS rows cover synthetic K=256 openings below the Jolt trace floor.
        for log_t in 8..MIN_PADDED_TRACE_LENGTH.ilog2() {
            fib_config.trace_length = 1 << log_t;
            for cut in cuts_for(fib_config.trace_length, &cuts) {
                cases.push(collect(
                    &schedules,
                    &fib,
                    fib_config,
                    ZkScheduleGroup::OneHotK256,
                    cut,
                    false,
                ));
            }
        }
        for log_t in MIN_PADDED_TRACE_LENGTH.ilog2()..=max_log_t {
            let config = ProverConfig::from_padded_dimensions::<AkitaField>(
                1 << log_t,
                config(&fib).ram_K,
                1 << max_log_t,
            )
            .expect("Fibonacci pad replay configuration");
            for group in [ZkScheduleGroup::OneHotK16, ZkScheduleGroup::OneHotK256] {
                for cut in cuts_for(config.trace_length, &cuts) {
                    cases.push(collect(&schedules, &fib, config, group, cut, false));
                }
            }
        }
        for run in [muldiv(), advice(17), sha2(), sha2_chain()] {
            for cut in cuts_for(config(&run).trace_length, &cuts) {
                cases.push(collect(
                    &schedules,
                    &run,
                    config(&run),
                    ZkScheduleGroup::OneHotK16,
                    cut,
                    false,
                ));
            }
        }
        let run = committed_advice();
        for cut in cuts_for(config(&run).trace_length, &cuts) {
            cases.push(collect(
                &schedules,
                &run,
                config(&run),
                ZkScheduleGroup::OneHotK16,
                cut,
                true,
            ));
        }
        fs::write(
            path,
            serde_json::to_vec(&cases).expect("serialize public shapes"),
        )
        .expect("record public shapes");
    });
}

/// The cut levels to plan from `2^14` cycles, from `JOLT_ZK_SCHEDULE_CUTS`
/// (comma-separated, default `2,3`).
fn schedule_cuts() -> Vec<u32> {
    env::var("JOLT_ZK_SCHEDULE_CUTS").map_or_else(
        |_| vec![2, 3],
        |cuts| {
            cuts.split(',')
                .map(|cut| cut.trim().parse().expect("integer cut level"))
                .collect()
        },
    )
}

/// Traces below `2^14` cycles get a row at cut level 2 only.
fn cuts_for(trace_length: usize, cuts: &[u32]) -> Vec<u32> {
    if trace_length < (1 << 14) {
        vec![2]
    } else {
        cuts.to_vec()
    }
}

/// Records the mDOC presentation's opening shapes, for the ECDSA guest or for
/// the ML-DSA-44 guest that `JOLT_BENCH_WORKLOAD` selects (`mdoc_mldsa` or
/// `mdoc_mldsa_plain`). The packaged bundle does not include them, so the
/// mDOC benchmark runs against a separate bundle:
/// copy the clear `.aks` files into a directory, run `gen_zk_schedules` on
/// this test's output with that directory, and point
/// `JOLT_AKITA_SCHEDULE_DIR` at it (see `examples/mdoc-verify/README.md`).
#[test]
#[ignore = "offline input for gen_zk_schedules"]
fn collect_mdoc_zk_schedule_cases() {
    let path =
        env::var_os("JOLT_ZK_SCHEDULE_CASES").expect("destination for public schedule inputs");
    let cuts = schedule_cuts();
    super::support::with_zk_stack(move || {
        let schedules =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let run = match env::var("JOLT_BENCH_WORKLOAD").as_deref() {
            Err(_) | Ok("mdoc") => super::mdoc::mdoc(),
            Ok("mdoc_mldsa") => super::mdoc::mdoc_mldsa(),
            Ok("mdoc_mldsa_plain") => super::mdoc::mdoc_mldsa_plain(),
            Ok(other) => panic!("no mDOC workload {other}"),
        };
        let mut cases = Vec::new();
        for group in [ZkScheduleGroup::OneHotK16, ZkScheduleGroup::OneHotK256] {
            for cut in cuts_for(config(&run).trace_length, &cuts) {
                cases.push(collect(&schedules, &run, config(&run), group, cut, false));
            }
        }
        fs::write(
            path,
            serde_json::to_vec(&cases).expect("serialize public shapes"),
        )
        .expect("record public shapes");
    });
}

fn collect(
    schedules: &Arc<AkitaScheduleArtifacts>,
    run: &PreparedGuest,
    mut config: ProverConfig,
    group: ZkScheduleGroup,
    cut: u32,
    committed: bool,
) -> ZkScheduleCase {
    if matches!(group, ZkScheduleGroup::OneHotK256) {
        config.one_hot_config.log_k_chunk = 8;
    }
    let advice = (
        !run.trace.device.untrusted_advice.is_empty(),
        !run.trace.device.trusted_advice.is_empty(),
    );
    let program = &run.preprocessing;
    let plans = GroupPlans::from_shape(
        &ProofTranscriptConfig {
            rw_config: config.rw_config,
            one_hot_config: config.one_hot_config,
            trace_polynomial_order: config.trace_polynomial_order,
        },
        &formula_dimensions_from_parts(
            config.one_hot_config,
            config.trace_length.ilog2() as usize,
            program.bytecode.code_size,
            config.ram_K,
            JoltRelationId::HammingWeightClaimReduction,
        )
        .expect("Jolt opening dimensions"),
        &program.memory_layout,
        advice,
        committed.then_some((program.bytecode.code_size, program.ram.bytecode_words.len())),
    )
    .expect("Jolt opening groups");
    let shape = plans.shape();
    if config.trace_length < MIN_PADDED_TRACE_LENGTH {
        return ZkScheduleCase::opening_only(group, cut, &shape);
    }
    let setup = AkitaZkSetup::new_on_demand(
        group.into(),
        AkitaZkConfig::new(cut, 7, 256).expect("Akita ZK configuration"),
    )
    .expect("offline setup");
    let verifier = if committed {
        zk::preprocess_committed(
            schedules,
            &setup,
            program.clone(),
            &config,
            advice.0,
            advice.1,
        )
        .expect("committed pad replay preprocessing")
        .verifier
    } else {
        let (_, verifier_setup) = setup
            .prepare_shape(&shape)
            .expect("Akita ZK opening shape")
            .witness_setup(Arc::clone(schedules), plans.trace.layout_digest())
            .expect("Akita ZK verifier setup");
        JoltVerifierPreprocessing::new(
            ProgramPreprocessing::Full(Arc::new(program.clone())),
            verifier_setup,
            None,
        )
        .expect("pad replay preprocessing")
    };
    let schedule = {
        let opening = setup.prepare_shape(&shape).expect("Akita ZK opening shape");
        let config_fields = ProofTranscriptConfig {
            rw_config: config.rw_config,
            one_hot_config: config.one_hot_config,
            trace_polynomial_order: config.trace_polynomial_order,
        };
        jolt_verifier::stages::zk::akita_zk::count_pad_schedule(
            &verifier,
            &plans,
            config_fields,
            config.trace_length,
            config.ram_K,
            advice,
            opening.verifier_shape(),
        )
    }
    .map_err(|error| {
        format!(
            "pad replay at {group:?} T={} cut={cut}: {error:?}",
            config.trace_length
        )
    })
    .expect("count Jolt Akita ZK pads");
    ZkScheduleCase::from_layout(group, cut, &shape, &schedule.layout)
}
