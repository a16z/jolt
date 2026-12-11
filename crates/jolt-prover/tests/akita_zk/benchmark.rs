#![expect(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "the ignored benchmark reports measurements on stdout"
)]

use std::{
    collections::BTreeMap,
    env,
    fmt::Debug,
    io::{BufRead, BufReader},
    num::NonZeroUsize,
    process::{self, Command, Stdio},
    sync::{Arc, Mutex},
    time::Instant,
};

use jolt_akita::verifier_pool;
use jolt_witness::{JoltVmWitnessInputs, TraceBackend};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

#[cfg(not(feature = "zk"))]
use super::preprocess;
#[cfg(not(feature = "zk"))]
use super::prove_clear;
use super::{config, fibonacci, muldiv, sha2, sha2_chain, witness_config};
#[cfg(feature = "zk")]
use super::{prepare_verifier, setup, tail, verifier_setup, zk, AkitaZkOpening, OsRng};

#[derive(Default)]
struct Timings {
    spans: Vec<(&'static str, Option<Instant>)>,
    ns: BTreeMap<&'static str, u64>,
    finished: bool,
}

#[derive(Clone)]
struct Measurements(Arc<Mutex<Timings>>, bool);

impl Subscriber for Measurements {
    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        (meta.is_event()
            || meta.name().starts_with("prove_stage")
            || meta.name().starts_with("akita_stage")
            || meta.name().starts_with("akita_zk_")
            || meta.name().starts_with("trace_onehot")
            || meta.name().starts_with("TraceOneHotColumn")
            || meta.name() == "release_retained_memory")
            && !self.0.lock().expect("timings lock").finished
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let mut state = self.0.lock().expect("timings lock");
        state.spans.push((attrs.metadata().name(), None));
        Id::from_u64(state.spans.len() as u64)
    }

    fn record(&self, _: &Id, _: &Record<'_>) {}

    fn record_follows_from(&self, _: &Id, _: &Id) {}

    fn event(&self, event: &Event<'_>) {
        let mut state = self.0.lock().expect("timings lock");
        event.record(&mut NumericFields(&mut state.ns));
    }

    fn enter(&self, id: &Id) {
        let mut state = self.0.lock().expect("timings lock");
        let (name, started) = &mut state.spans[id.into_u64() as usize - 1];
        if self.1 {
            eprintln!("phase_enter={name} pid={}", process::id());
        }
        *started = Some(Instant::now());
    }

    fn exit(&self, id: &Id) {
        let mut state = self.0.lock().expect("timings lock");
        let (name, started) = &mut state.spans[id.into_u64() as usize - 1];
        let (name, time) = (*name, started.take().expect("paired span").elapsed());
        *state.ns.entry(name).or_default() += time.as_nanos() as u64;
        if self.1 {
            eprintln!("phase_exit={name} pid={}", process::id());
        }
    }
}

struct NumericFields<'a>(&'a mut BTreeMap<&'static str, u64>);

impl Visit for NumericFields<'_> {
    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}

    fn record_u64(&mut self, field: &Field, value: u64) {
        if field.name().ends_with("_ns") || field.name() == "sigma_attempts" {
            let _ = self.0.insert(field.name(), value);
        }
    }
}

// Run the same command with akita,prover-fixtures or akita,zk,prover-fixtures:
// cargo nextest run --release -p jolt-prover --features <features> --test akita_zk_e2e --run-ignored ignored-only --no-capture -E "test(clear_vs_akita_zk)"
#[test]
#[ignore = "release benchmark, spawns one fresh measured process per workload"]
fn clear_vs_akita_zk() {
    const CHILD_WORKLOAD: &str = "JOLT_AKITA_ZK_BENCH_CHILD";
    if let Ok(name) = env::var(CHILD_WORKLOAD) {
        #[cfg(feature = "zk")]
        super::support::with_zk_stack(move || measure(&name));
        #[cfg(not(feature = "zk"))]
        measure(&name);
        return;
    }
    let binary = env::current_exe().expect("benchmark executable");
    let workloads = env::var("JOLT_BENCH_WORKLOAD").unwrap_or_else(|_| {
        "fib20000,fib80000,fib160000,fib320000,fib640000,fib1280000,sha2,sha2_chain".into()
    });
    let threads = env::var_os("JOLT_BENCH_THREADS");
    for name in workloads.split(',').map(str::trim) {
        let mut command = Command::new("/usr/bin/time");
        let _ = command
            .args(if cfg!(target_os = "macos") {
                ["-l"]
            } else {
                ["-v"]
            })
            .arg(&binary)
            .args([
                "--exact",
                "benchmark::clear_vs_akita_zk",
                "--ignored",
                "--nocapture",
            ])
            .env_remove("RAYON_NUM_THREADS")
            .env(CHILD_WORKLOAD, name);
        if let Some(threads) = &threads {
            let _ = command.env("RAYON_NUM_THREADS", threads);
        }
        let mut child = command
            .stderr(Stdio::piped())
            .spawn()
            .expect("launch benchmark");
        let stderr = child.stderr.take().expect("benchmark stderr pipe");
        let mut rss = None;
        for line in BufReader::new(stderr).lines() {
            let line = line.expect("read benchmark stderr");
            eprintln!("{line}");
            rss = rss.or_else(|| {
                if let Some((bytes, _)) = line.trim().split_once("  maximum resident set size") {
                    bytes.trim().parse::<u64>().ok()
                } else if let Some((_, kib)) =
                    line.split_once("Maximum resident set size (kbytes):")
                {
                    kib.trim().parse::<u64>().ok()?.checked_mul(1024)
                } else {
                    None
                }
            });
        }
        let status = child.wait().expect("wait for benchmark");
        if let Some(rss) = rss {
            println!(
                "{name} peak_rss_bytes={rss} peak_rss_mib={:.3}",
                rss as f64 / (1024.0 * 1024.0)
            );
        }
        assert!(status.success(), "{name}: {status}");
        assert!(rss.is_some(), "{name}: time did not report peak RSS");
    }
}

#[cfg(feature = "zk")]
#[test]
#[ignore = "checks large-domain O6 benchmark schedule admission without long guest executions"]
fn akita_zk_benchmark_schedule_admission() {
    use super::{AkitaField, ProverConfig};

    super::support::with_zk_stack(|| {
        let run = fibonacci(10, 1 << 26);
        let ram_size = config(&run).ram_K;
        let schedules = super::clear_schedules();
        let mut all_admitted = true;
        for log_trace_length in 24..=26 {
            for log_k_chunk in [4, 8] {
                let mut config = ProverConfig::from_padded_dimensions::<AkitaField>(
                    1 << log_trace_length,
                    ram_size,
                    1 << 26,
                )
                .expect("benchmark trace dimensions");
                config.one_hot_config.log_k_chunk = log_k_chunk;
                let prover = setup(&config);
                let result = zk::preprocess_full(
                    &schedules,
                    &prover,
                    run.preprocessing.clone(),
                    &config,
                    false,
                    false,
                )
                .map_err(|error| error.to_string())
                .and_then(|preprocessing| {
                    drop(prover);
                    drop(preprocessing.pcs_setup);
                    prepare_verifier(
                        &preprocessing.verifier,
                        &verifier_setup(&config),
                        &config,
                        (false, false),
                    )
                    .map(|_| ())
                    .map_err(|error| error.to_string())
                });
                let k = 1 << log_k_chunk;
                match result {
                    Ok(()) => println!("T=2^{log_trace_length} OneHotK{k}: admitted"),
                    Err(error) => {
                        all_admitted = false;
                        println!("T=2^{log_trace_length} OneHotK{k}: {error}");
                    }
                }
            }
        }
        assert!(all_admitted, "missing benchmark schedule coverage");
    });
}

#[expect(
    clippy::panic,
    reason = "fail the benchmark on an invalid workload selector"
)]
fn measure(name: &str) {
    let memory_phases = env::var_os("JOLT_BENCH_MEMORY_PHASES").is_some();
    let phase = |phase| {
        if memory_phases {
            eprintln!("phase={phase} pid={}", process::id());
        }
    };
    phase("guest_trace");
    let run = match name {
        "muldiv" => muldiv(),
        "fib1500" => fibonacci(1500, 1 << 16),
        "fib5800" => fibonacci(5800, 1 << 16),
        "fib10" => fibonacci(10, 1 << 16),
        "fib20000" => fibonacci(20_000, 1 << 18),
        "fib80000" => fibonacci(80_000, 1 << 20),
        "fib160000" => fibonacci(160_000, 1 << 21),
        "fib320000" => fibonacci(320_000, 1 << 22),
        "fib640000" => fibonacci(640_000, 1 << 23),
        "fib1280000" => fibonacci(1_280_000, 1 << 24),
        "fib2560000" => fibonacci(2_560_000, 1 << 25),
        "fib5120000" => fibonacci(5_120_000, 1 << 26),
        "sha2" => sha2(),
        "sha2_chain" => sha2_chain(),
        _ => panic!("unknown benchmark workload {name}"),
    };
    let config = config(&run);
    #[cfg(feature = "zk")]
    let config = {
        let mut config = config;
        if env::var_os("JOLT_ZK_BENCH_K256").is_some() {
            config.one_hot_config.log_k_chunk = 8;
        }
        config
    };
    println!("{name} trace_length={}", config.trace_length);
    phase("prover_preprocessing");
    let prep_start = Instant::now();
    #[cfg(not(feature = "zk"))]
    let prep = preprocess(&run, &config);
    #[cfg(feature = "zk")]
    let prover_setup = setup(&config);
    #[cfg(feature = "zk")]
    let prep = zk::preprocess_full(
        &super::clear_schedules(),
        &prover_setup,
        run.preprocessing.clone(),
        &config,
        false,
        false,
    )
    .expect("Akita ZK prover preprocessing");
    let prep_ms = prep_start.elapsed().as_secs_f64() * 1e3;
    let io = run.trace.device.clone();
    let program = prep.program_arc().expect("prover program");
    phase("witness");
    let witness_start = Instant::now();
    let witness = TraceBackend::new(
        witness_config(&config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let witness_ms = witness_start.elapsed().as_secs_f64() * 1e3;
    let timings = Measurements(Arc::default(), memory_phases);
    // Each workload runs in its own process, and Akita emits spans from worker threads.
    tracing::subscriber::set_global_default(timings.clone()).expect("benchmark tracing subscriber");
    phase("prove");
    let prove_start = Instant::now();
    #[cfg(feature = "zk")]
    let proof = zk::prove(
        &witness,
        &prep,
        &prover_setup,
        &config,
        None,
        &io,
        &mut OsRng,
    )
    .expect("benchmark Akita ZK prove");
    #[cfg(not(feature = "zk"))]
    let proof = prove_clear(&witness, &prep, &config, &io);
    let prove_ms = prove_start.elapsed().as_secs_f64() * 1e3;
    timings.0.lock().expect("timings lock").finished = true;
    tracing::callsite::rebuild_interest_cache();
    phase("proof_size");
    let bytes = postcard::to_stdvec(&proof)
        .expect("encode benchmark proof")
        .len();
    drop(witness);
    #[cfg(feature = "zk")]
    let tail_sizes = {
        let frames = tail::decode(&proof, &prep, &prover_setup, &io);
        let sizes = (
            frames.pad_len,
            frames.tail_offset - frames.pad_len,
            proof.narg.len() - frames.tail_offset,
            frames.proof.completion.opening_proof.proof_bytes.len(),
            postcard::to_stdvec(&proof.masked_messages)
                .expect("encode masked tape")
                .len(),
        );
        drop(prover_setup);
        sizes
    };
    drop(prep.pcs_setup);
    let verifier_prep = prep.verifier;

    #[cfg(feature = "parallel")]
    println!("{name} rayon_threads={}", rayon::current_num_threads());
    phase("verifier_preprocessing");
    #[cfg(feature = "zk")]
    let (verifier_setup, verifier_preprocess_cold_ms, verifier_preprocess_warm_ms) = {
        let cold_start = Instant::now();
        let setup = verifier_setup(&config);
        let prepare = || {
            prepare_verifier(&verifier_prep, &setup, &config, (false, false))
                .expect("Akita ZK verifier preprocessing")
        };
        let _ = prepare();
        let cold_ms = cold_start.elapsed().as_secs_f64() * 1e3;
        let warm_start = Instant::now();
        let _ = prepare();
        let warm_ms = warm_start.elapsed().as_secs_f64() * 1e3;
        (setup, cold_ms, warm_ms)
    };
    #[cfg(not(feature = "zk"))]
    let (verifier_prep, verifier_preprocess_cold_ms, verifier_preprocess_warm_ms) = {
        use jolt_verifier::JoltVerifierPreprocessing;

        let program = verifier_prep.program.clone();
        let pcs_setup = verifier_prep.pcs_setup.clone();
        let prepare = |program, pcs_setup| {
            JoltVerifierPreprocessing::new(program, pcs_setup, None)
                .expect("clear Akita verifier preprocessing")
        };
        let cold_start = Instant::now();
        let cold = prepare(verifier_prep.program, verifier_prep.pcs_setup);
        let cold_ms = cold_start.elapsed().as_secs_f64() * 1e3;
        let warm_start = Instant::now();
        let warm = prepare(program, pcs_setup);
        let warm_ms = warm_start.elapsed().as_secs_f64() * 1e3;
        drop(warm);
        (cold, cold_ms, warm_ms)
    };
    let iterations = env::var("JOLT_BENCH_VERIFY_ITERS").map_or(5, |value| {
        value
            .parse::<NonZeroUsize>()
            .expect("positive verify iteration count")
            .get()
    });
    let pools = [
        NonZeroUsize::MIN,
        NonZeroUsize::new(10).expect("10 is positive"),
        NonZeroUsize::new(16).expect("16 is positive"),
    ]
    .map(|threads| verifier_pool(threads).expect("build verifier timing pool"));
    let verify = || {
        let verify_start = Instant::now();
        let mut phase_start = verify_start;
        let mut phases = BTreeMap::new();
        let observe = |phase| {
            let now = Instant::now();
            let _ = phases.insert(phase, now.duration_since(phase_start).as_nanos());
            phase_start = now;
        };
        #[cfg(feature = "zk")]
        {
            use jolt_akita::zk::measure_verification;
            use jolt_verifier::stages::zk::akita_zk::verify_akita_zk_observed;

            let (result, tail) = measure_verification(|| {
                verify_akita_zk_observed::<_, _, AkitaZkOpening>(
                    &verifier_prep,
                    &verifier_setup,
                    &proof,
                    &io,
                    None,
                    observe,
                )
            });
            result.expect("benchmark Akita ZK verify");
            phases.extend(
                [
                    ("tail_pad_check", tail.pad_check),
                    ("tail_masked_prefix", tail.masked_prefix),
                    ("tail_sigma", tail.sigma_verify),
                    ("tail_projection", tail.projection),
                    ("tail_product_sumcheck", tail.product_sumcheck),
                    ("tail_fused_sumcheck", tail.fused_sumcheck),
                    ("tail_matrix_scan", tail.matrix_scan),
                    ("tail_pad_adjoint", tail.pad_adjoint_eval),
                    ("tail_completion_opening", tail.completion_opening),
                ]
                .map(|(name, ns)| (name, u128::from(ns))),
            );
        }
        #[cfg(not(feature = "zk"))]
        {
            use jolt_akita::{AkitaField, AkitaScheme};
            use jolt_prover::akita::preprocessing::AkitaVc;
            use jolt_transcript::{Keccak, VerifierState};
            jolt_verifier::verifier::verify_akita_observed::<
                AkitaField,
                AkitaScheme,
                AkitaVc,
                VerifierState<'_, Keccak>,
            >(
                &verifier_prep,
                &io,
                &proof,
                None,
                &mut Default::default(),
                observe,
            )
            .expect("benchmark clear verify");
        }
        (verify_start.elapsed().as_nanos(), phases)
    };
    let mut results = pools.each_ref().map(|_| BTreeMap::<&str, Vec<u128>>::new());
    phase("verify");
    for pool in &pools {
        let _ = pool.install(verify);
    }
    for iteration in 0..iterations {
        let first = iteration % pools.len();
        for offset in 0..pools.len() {
            let index = (first + offset) % pools.len();
            let (total, phases) = pools[index].install(verify);
            let samples = &mut results[index];
            samples.entry("total").or_default().push(total);
            #[cfg(feature = "zk")]
            {
                let prefix_ns = [
                    "stages_replay",
                    "verify_claims",
                    "masked_prefix_akita",
                    "finish_relation",
                ]
                .into_iter()
                .map(|phase| phases[phase])
                .sum();
                samples
                    .entry("stages_and_masked_prefix")
                    .or_default()
                    .push(prefix_ns);
            }
            for (phase, duration) in phases {
                samples.entry(phase).or_default().push(duration);
            }
        }
    }
    for (pool, samples) in pools.iter().zip(results.iter_mut()) {
        let threads = pool.current_num_threads();
        for (phase, values) in samples {
            values.sort_unstable();
            let min = values[0] as f64 / 1e6;
            let median =
                (values[(values.len() - 1) / 2] as f64 + values[values.len() / 2] as f64) / 2e6;
            println!("{name} Verify {threads}T verify_threads={threads} verify_iterations={iterations} phase={phase} min_ms={min:.3} median_ms={median:.3}");
        }
    }
    println!("{name} T={} proof_bytes={bytes} prover_preprocess_ms={prep_ms:.3} verifier_preprocess_ms={verifier_preprocess_cold_ms:.3} verifier_preprocess_cold_ms={verifier_preprocess_cold_ms:.3} verifier_preprocess_warm_ms={verifier_preprocess_warm_ms:.3} witness_ms={witness_ms:.3} warm_prove_ms={prove_ms:.3}", config.trace_length);
    let timings = timings.0.lock().expect("timings lock");
    assert!(!timings.ns.contains_key("akita_zk_shape_setup"));
    assert!(!timings.ns.contains_key("akita_zk_tail_setup"));
    println!(
        "{name} shape_ms=0.0 tail_setup_ms=0.0 prover_breakdown_ns={:?}",
        timings.ns
    );
    #[cfg(feature = "zk")]
    {
        let (pad, prefix, tail, completion, tape) = tail_sizes;
        println!("{name} pad_bytes={pad} masked_prefix_bytes={prefix} tail_bytes={tail} completion_opening_bytes={completion} masked_tape_bytes={tape}");
    }
    #[cfg(not(feature = "zk"))]
    println!(
        "{name} opening_narg_bytes={} stages_bytes={} claims_bytes={}",
        proof.narg.len(),
        postcard::to_stdvec(&proof.stages)
            .expect("encode clear stages")
            .len(),
        postcard::to_stdvec(&proof.claims)
            .expect("encode clear claims")
            .len()
    );
}
