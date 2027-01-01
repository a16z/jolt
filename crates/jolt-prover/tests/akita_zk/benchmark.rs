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
use serde_json::{json, Value};
use tracing::{
    field::{Field, Visit},
    span::{Attributes, Id, Record},
    Event, Metadata, Subscriber,
};

#[cfg(feature = "zk")]
use super::{
    completion_mode, prepare_verifier, setup, tail, verifier_setup, zk, AkitaVerifierPreprocessing,
    AkitaZkContext, AkitaZkJoltProof, AkitaZkOpening, AkitaZkVerifierSetup, CompletionMode,
    JoltDevice, OsRng,
};
use super::{config, fibonacci, mdoc, muldiv, sha2, sha2_chain, witness_config};
#[cfg(not(feature = "zk"))]
use super::{preprocess, prove_clear};
#[cfg(feature = "zk")]
use {jolt_akita::zk::AkitaZkVerifierShape, jolt_zk::masking::PadLayout};

#[derive(Default)]
struct Timings {
    spans: Vec<(&'static str, Option<Instant>)>,
    ns: Phases,
    nested: BTreeMap<String, u64>,
    finished: bool,
}

#[derive(Clone)]
struct Measurements(Arc<Mutex<Timings>>, bool);

impl Subscriber for Measurements {
    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        (meta.fields().field("sigma_ns").is_some()
            || meta.name().starts_with("prove_stage")
            || matches!(
                meta.name(),
                "akita_stage0" | "akita_stage8" | "akita_catalog_setup" | "akita_schedule_lookup"
            )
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
        event.record(&mut NumericFields(&mut state.nested));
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
        // The outer stage remains entered on the caller while Rayon workers emit spans.
        let ns = time.as_nanos() as u64;
        if let Some((parent, _)) = state.spans.iter().find(|(_, start)| start.is_some()) {
            let path = format!("{parent}/{name}");
            *state.nested.entry(path).or_default() += ns;
        } else {
            *state.ns.entry(name).or_default() += ns;
        }
        if self.1 {
            eprintln!("phase_exit={name} pid={}", process::id());
        }
    }
}

struct NumericFields<'a>(&'a mut BTreeMap<String, u64>);

impl Visit for NumericFields<'_> {
    fn record_debug(&mut self, _: &Field, _: &dyn Debug) {}

    fn record_u64(&mut self, field: &Field, value: u64) {
        let key = field.name();
        let parent = match key {
            "sigma_ns" => "akita_zk_tail",
            "sigma_coins_worker_ns" | "sigma_cdt_worker_ns" | "sigma_exp_worker_ns" => {
                "akita_zk_tail/sigma/gaussian"
            }
            _ if key.starts_with("sigma_") => "akita_zk_tail/sigma",
            _ if key.ends_with("_ns") => "akita_zk_tail/completion",
            _ => return,
        };
        let _ = self
            .0
            .insert(format!("{parent}/{}", key.trim_end_matches("_ns")), value);
    }
}

type Phases = BTreeMap<&'static str, u64>;

#[derive(Default)]
struct Samples(BTreeMap<String, Vec<u64>>);

impl Samples {
    fn record(&mut self, total: u64, phases: Phases, nested: BTreeMap<String, u64>) {
        let remainder = total
            .checked_sub(phases.values().sum())
            .expect("overlapping phases");
        for (name, ns) in phases
            .into_iter()
            .chain([("unattributed", remainder), ("total", total)])
            .map(|(name, ns)| (name.to_owned(), ns))
            .chain(nested)
        {
            self.0.entry(name).or_default().push(ns);
        }
    }

    fn report(self, label: &str, iterations: usize) -> Value {
        let mut report = json!({"iterations": iterations, "phases": {}, "nested": {}});
        println!("{label} iterations={iterations}");
        for (path, mut values) in self.0 {
            assert_eq!(values.len(), iterations, "missing sample for {path}");
            values.sort_unstable();
            let scale = if path.ends_with("attempts") { 1.0 } else { 1e6 };
            let min = values[0] as f64 / scale;
            let median = (values[(iterations - 1) / 2] as f64 + values[iterations / 2] as f64)
                / (2.0 * scale);
            let unit = if path.ends_with("attempts") {
                "count"
            } else {
                "ms"
            };
            let indent = "  ".repeat(path.matches('/').count());
            println!("{indent}{path} min_{unit}={min:.3} median_{unit}={median:.3}");
            let stats = json!({format!("min_{unit}"):min, format!("median_{unit}"):median});
            if path == "total" {
                report["total"] = stats;
            } else {
                let section = if path.contains('/') {
                    "nested"
                } else {
                    "phases"
                };
                report[section][path] = stats;
            }
        }
        report
    }
}

fn iterations(key: &str, default: usize) -> usize {
    env::var(key).map_or(default, |value| {
        value
            .parse::<NonZeroUsize>()
            .expect("positive iteration count")
            .get()
    })
}

// The feature builds are separate binaries. Pass the clear run's stdout to the ZK run.
fn compare(report: &mut Value) {
    let Some(path) = env::var_os("JOLT_BENCH_CLEAR_LOG") else {
        println!("ZK-minus-clear unavailable without JOLT_BENCH_CLEAR_LOG");
        return;
    };
    let log = std::fs::read_to_string(path).expect("read clear benchmark log");
    let clear = log
        .lines()
        .filter_map(|line| line.strip_prefix("BENCH_JSON "))
        .map(|line| serde_json::from_str::<Value>(line).expect("clear benchmark JSON"))
        .find(|row| {
            row["mode"] == "clear"
                && [
                    "workload",
                    "cycles",
                    "trace_length",
                    "chunk_bits",
                    "threads",
                ]
                .iter()
                .all(|key| row[*key] == report[*key])
        })
        .expect("matching clear benchmark");
    for (threads, zk) in report["verify"]
        .as_object_mut()
        .expect("verification results")
    {
        let baseline = &clear["verify"][threads.as_str()];
        assert_eq!(zk["iterations"], baseline["iterations"]);
        for metric in ["min_ms", "median_ms"] {
            let delta = zk["total"][metric].as_f64().expect("ZK time")
                - baseline["total"][metric].as_f64().expect("clear time");
            println!("Verify {threads}T ZK-minus-clear {metric}={delta:+.3}");
            zk["zk_minus_clear"][metric] = json!(delta);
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
        let mut report = None;
        let mut rss = None;
        for line in BufReader::new(stderr).lines() {
            let line = line.expect("read benchmark stderr");
            if let Some(data) = line.strip_prefix("BENCH_CHILD ") {
                report = Some(serde_json::from_str::<Value>(data).expect("benchmark JSON"));
                continue;
            }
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
        let mut report = report.expect("child measurements");
        report["peak_rss_bytes"] = json!(rss.expect("time did not report peak RSS"));
        if cfg!(feature = "zk") {
            compare(&mut report);
        }
        println!("BENCH_JSON {report}");
    }
}

#[cfg(feature = "zk")]
#[test]
#[ignore = "checks large-domain benchmark schedule admission without long guest executions"]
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

#[cfg(feature = "zk")]
fn verified_cut(
    prep: &AkitaVerifierPreprocessing,
    verifier: &AkitaZkVerifierSetup,
    proof: &AkitaZkJoltProof,
    io: &JoltDevice,
) -> u32 {
    let context =
        AkitaZkContext::new(prep, &proof.statement, io, None).expect("verified benchmark context");
    let shape = verifier
        .prepare_shape(&context.groups.shape())
        .expect("verified opening");
    let schedule = context
        .pad_layout::<AkitaZkOpening>(&shape)
        .expect("verified pad layout");
    selected_cut(&shape, &schedule.layout)
}

#[cfg(feature = "zk")]
fn selected_cut(shape: &AkitaZkVerifierShape, layout: &PadLayout) -> u32 {
    use jolt_transcript::Encoding;

    // TailContext encodes the selected geometry after the bridge and tagged manifest.
    // A single-row shape can select a different cut from the bundle request.
    let manifest = shape
        .manifest_digest()
        .expect("benchmark schedule manifest");
    let context = shape.tail_context([0; 32], layout);
    let encoded = context.encode();
    let (cut, _) = encoded
        .as_ref()
        .strip_prefix(&[0; 32])
        .and_then(|bytes| bytes.strip_prefix(&[1]))
        .and_then(|bytes| bytes.strip_prefix(&manifest))
        .and_then(|bytes| bytes.split_first_chunk::<8>())
        .expect("Akita ZK tail context with manifest and cut");
    u32::try_from(u64::from_le_bytes(*cut)).expect("cut level")
}

#[cfg(feature = "zk")]
#[test]
fn benchmark_reports_selected_cut() {
    use super::{
        AkitaScheduleArtifacts, AkitaZkConfig, AkitaZkFinalGroup, AkitaZkScheduleArtifacts,
    };
    use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PrecommittedShape};

    let layout = PadLayout::new(0, 0).expect("empty layout");
    for (log_t, requested, expected) in [(13, 3, 2), (14, 2, 2), (14, 3, 3)] {
        let bundle = AkitaZkScheduleArtifacts::shared_from_directory(
            &AkitaScheduleArtifacts::packaged_directory(),
            AkitaZkConfig::new(requested, 7, 256).expect("benchmark configuration"),
            CompletionMode::Direct,
        )
        .expect("packaged schedules");
        let row = bundle
            .k256
            .rows()
            .find(|row| row.profiles().final_group.group.num_vars() == log_t + 8)
            .expect("Fibonacci opening");
        let profiles = row.profiles();
        let groups = MaskedOpeningShape {
            num_vars: profiles.final_group.group.num_vars(),
            num_polys: profiles.final_group.group.num_polynomials(),
            precommitted: profiles
                .precommitteds
                .iter()
                .map(|profile| PrecommittedShape {
                    num_vars: profile.group.num_vars(),
                    source: DenseSource::Bounded,
                })
                .collect(),
        };
        let verifier =
            AkitaZkVerifierSetup::from_zk_schedule_artifacts(AkitaZkFinalGroup::OneHotK256, bundle);
        let shape = verifier.prepare_shape(&groups).expect("prepared opening");
        assert_eq!(selected_cut(&shape, &layout), expected);
    }
}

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
        "fib10240000" => fibonacci(10_240_000, 1 << 27),
        "fib20480000" => fibonacci(20_480_000, 1 << 28),
        "sha2" => sha2(),
        "sha2_chain" => sha2_chain(),
        _ => mdoc::workload(name),
    };
    let mut config = config(&run);
    if env::var_os("JOLT_BENCH_K256")
        .or_else(|| env::var_os("JOLT_ZK_BENCH_K256"))
        .is_some()
    {
        config.one_hot_config.log_k_chunk = 8;
    }
    let cycles = run.trace.dimensions.trace_length;
    let mode = if cfg!(feature = "zk") { "zk" } else { "clear" };
    let bits = config.one_hot_config.committed_chunk_bits();
    let threads = rayon::current_num_threads();
    let prove_iters = iterations("JOLT_BENCH_PROVE_ITERS", 3);
    let verify_iters = iterations("JOLT_BENCH_VERIFY_ITERS", 5);
    println!(
        "{name} mode={mode} trace_length={} cycles={} chunk_bits={bits} K={} threads={threads}",
        config.trace_length,
        cycles,
        1usize << bits
    );
    let timings = Measurements(Arc::default(), memory_phases);
    tracing::subscriber::set_global_default(timings.clone()).expect("benchmark tracing subscriber");
    let take = || std::mem::take(&mut *timings.0.lock().expect("timings lock"));
    phase("prover_preprocessing");
    let prep_start = Instant::now();
    #[cfg(not(feature = "zk"))]
    let prep = preprocess(&run, &config);
    #[cfg(feature = "zk")]
    let prover_setup = tracing::info_span!("akita_zk_catalog_load").in_scope(|| setup(&config));
    // The private-advice flag sizes the committed advice groups. The verifier
    // receives it as a public shape bit, never the advice itself.
    #[cfg(feature = "zk")]
    let untrusted_advice = !run.trace.device.untrusted_advice.is_empty();
    #[cfg(feature = "zk")]
    let prep = super::preprocess_akita_zk(&run, &config, &prover_setup);
    let prep_ms = prep_start.elapsed().as_secs_f64() * 1e3;
    let setup = take();
    let setup_ns = json!({"phases":setup.ns,"nested":setup.nested});
    let io = run.trace.device.clone();
    let program = prep.program_arc().expect("prover program");
    phase("witness");
    let witness_start = Instant::now();
    let witness = TraceBackend::new(
        witness_config(&config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let witness_ms = witness_start.elapsed().as_secs_f64() * 1e3;
    let prove = || {
        #[cfg(feature = "zk")]
        return zk::prove(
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
        prove_clear(&witness, &prep, &config, &io)
    };
    phase("warmup");
    drop(prove());
    let _ = take();
    phase("prove");
    let mut samples = Samples::default();
    let mut timed = || {
        let start = Instant::now();
        let proof = prove();
        let total = start.elapsed().as_nanos() as u64;
        let sample = take();
        assert!(!sample.ns.contains_key("akita_zk_shape_setup"));
        assert!(!sample.ns.contains_key("akita_zk_tail_setup"));
        samples.record(total, sample.ns, sample.nested);
        proof
    };
    for _ in 1..prove_iters {
        drop(timed());
    }
    let proof = timed();
    let prove_report = samples.report("Prove", prove_iters);
    timings.0.lock().expect("timings lock").finished = true;
    tracing::callsite::rebuild_interest_cache();
    // The verifier sees the public input and output, never the advice.
    let mut io = io;
    io.untrusted_advice.clear();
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
            frames.tail_offset - 32 - frames.pad_len,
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

    phase("verifier_preprocessing");
    #[cfg(feature = "zk")]
    let (verifier_setup, verifier_preprocess_cold_ms, verifier_preprocess_warm_ms) = {
        let cold_start = Instant::now();
        let setup = verifier_setup(&config);
        let prepare = || {
            prepare_verifier(&verifier_prep, &setup, &config, (untrusted_advice, false))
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
    let mut counts = vec![1, threads];
    counts.dedup();
    let pools: Vec<_> = counts
        .into_iter()
        .map(|count| {
            verifier_pool(NonZeroUsize::new(count).expect("positive pool size"))
                .expect("build verifier timing pool")
        })
        .collect();
    let verify = || {
        let verify_start = Instant::now();
        let mut phase_start = verify_start;
        let mut phases = BTreeMap::new();
        let observe = |phase| {
            let now = Instant::now();
            let _ = phases.insert(phase, now.duration_since(phase_start).as_nanos() as u64);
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
            let total = verify_start.elapsed().as_nanos() as u64;
            let nested = BTreeMap::from(
                [
                    ("stages_replay/pad_check", tail.pad_check),
                    ("masked_prefix_akita/replay", tail.masked_prefix),
                    ("akita_zk_tail/sigma", tail.sigma_verify),
                    ("akita_zk_tail/projection", tail.projection),
                    ("akita_zk_tail/product_sumcheck", tail.product_sumcheck),
                    ("akita_zk_tail/fused_sumcheck", tail.fused_sumcheck),
                    ("akita_zk_tail/fused_sumcheck/matrix_scan", tail.matrix_scan),
                    (
                        "akita_zk_tail/fused_sumcheck/pad_adjoint",
                        tail.pad_adjoint_eval,
                    ),
                    ("akita_zk_tail/completion_opening", tail.completion_opening),
                ]
                .map(|(key, ns)| (key.to_owned(), ns)),
            );
            (total, phases, nested)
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
            (
                verify_start.elapsed().as_nanos() as u64,
                phases,
                BTreeMap::new(),
            )
        }
    };
    let mut results: Vec<_> = pools.iter().map(|_| Samples::default()).collect();
    phase("verify");
    for pool in &pools {
        let _ = pool.install(verify);
    }
    for iteration in 0..verify_iters {
        for offset in 0..pools.len() {
            let index = (iteration + offset) % pools.len();
            let (total, phases, nested) = pools[index].install(verify);
            results[index].record(total, phases, nested);
        }
    }
    let mut verify_report = json!({});
    for (pool, samples) in pools.iter().zip(results) {
        let count = pool.current_num_threads();
        verify_report[count.to_string()] =
            samples.report(&format!("Verify {count}T"), verify_iters);
    }
    #[cfg(feature = "zk")]
    let sizes = {
        let (pad, prefix, tail, completion, tape) = tail_sizes;
        json!({"run_salt":32,"pad":pad,"masked_prefix":prefix,"tail":tail,"completion_opening":completion,"masked_tape":tape})
    };
    #[cfg(not(feature = "zk"))]
    let sizes = json!({"opening_narg":proof.narg.len(),"stages":postcard::to_stdvec(&proof.stages).expect("encode clear stages").len(),"claims":postcard::to_stdvec(&proof.claims).expect("encode clear claims").len()});
    println!("{name} proof_bytes={bytes} sizes_bytes={sizes} prover_preprocess_ms={prep_ms:.3} verifier_preprocess_cold_ms={verifier_preprocess_cold_ms:.3} verifier_preprocess_warm_ms={verifier_preprocess_warm_ms:.3} witness_ms={witness_ms:.3}");
    println!("  setup_nested_ns={setup_ns}");
    #[cfg(feature = "zk")]
    let variant = json!({
        "cut": verified_cut(&verifier_prep, &verifier_setup, &proof, &io),
        "offload": matches!(completion_mode(), CompletionMode::Offload),
    });
    #[cfg(not(feature = "zk"))]
    let variant = Value::Null;
    let report = json!({
        "variant": variant, "mode": mode, "workload": name, "threads": threads,
        "cycles": cycles, "trace_length": config.trace_length, "chunk_bits": bits,
        "prove":prove_report,"verify":verify_report,"proof_bytes":bytes,"sizes_bytes":sizes,
        "prover_preprocess_ms":prep_ms,"setup_nested_ns":setup_ns,"witness_ms":witness_ms,
        "verifier_preprocess_cold_ms":verifier_preprocess_cold_ms,"verifier_preprocess_warm_ms":verifier_preprocess_warm_ms
    });
    eprintln!("BENCH_CHILD {report}");
}

/// Measure the same serialized samples as the benchmark, without running timers.
#[cfg(feature = "zk")]
#[test]
#[ignore = "prove and verify the Fibonacci size grid"]
fn fibonacci_proof_sizes() {
    super::support::with_zk_stack(|| {
        for (log_t, n) in [(20, 80_000), (22, 320_000), (24, 1_280_000)] {
            let run = fibonacci(n, 1 << log_t);
            let config = config(&run);
            assert_eq!(config.trace_length, 1 << log_t);
            let prover = setup(&config);
            let prep = super::preprocess_akita_zk(&run, &config, &prover);
            let (proof, io) = super::prove(run, &prep, &prover, &config, None);
            let frames = tail::decode(&proof, &prep, &prover, &io);
            let verifier = verifier_setup(&config);
            let _schedule = prepare_verifier(&prep.verifier, &verifier, &config, (false, false))
                .expect("prepare independent verifier");
            zk::verify_akita_zk::<_, _, AkitaZkOpening>(
                &prep.verifier,
                &verifier,
                &proof,
                &io,
                None,
            )
            .expect("verify Fibonacci proof");
            let c = &frames.proof.completion;
            let wire = bincode::config::standard();
            let sigma =
                bincode::serde::encode_to_vec(&frames.proof.sigma, wire).expect("encode sigma");
            let product =
                bincode::serde::encode_to_vec(&c.product_sumcheck, wire).expect("encode product");
            let fused =
                bincode::serde::encode_to_vec(&c.fused_sumcheck, wire).expect("encode fused");
            println!(
                "GRID {}",
                json!({
                    "log_t":log_t,"cut":verified_cut(&prep.verifier, &verifier, &proof, &io),
                    "offload":matches!(completion_mode(), CompletionMode::Offload),
                    "chunk_bits":config.one_hot_config.committed_chunk_bits(),
                    "proof":postcard::to_stdvec(&proof).expect("serialize proof").len(),
                    "preprocessing":postcard::to_stdvec(&prep.verifier).expect("serialize preprocessing").len(),
                    "pcs_setup":postcard::to_stdvec(&prep.verifier.pcs_setup).expect("serialize setup").len(),
                    "pad":frames.pad_len,"tail":proof.narg.len()-frames.tail_offset,
                    "opening":c.opening_proof.proof_bytes.len(),"projection":c.packed_projection.len(),
                    "cm_z":c.root_commitment.cm_z_bytes.len(),"cm_aux":c.root_commitment.cm_aux_bytes.len(),
                    "sigma":sigma.len(),"product":product.len(),"fused":fused.len(),
                    "product_rounds":c.product_sumcheck.as_ref().map_or(0,|(_,p)|p.round_polys.len()),
                    "fused_rounds":c.fused_sumcheck.round_polys.len()
                })
            );
        }
    });
}
