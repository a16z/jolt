#![expect(
    clippy::print_stdout,
    reason = "the ignored benchmark reports measurements on stdout"
)]

use std::{
    collections::BTreeMap,
    env,
    fmt::Debug,
    process::Command,
    sync::{Arc, Mutex},
    time::Instant,
};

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
use super::{config, fibonacci, muldiv, witness_config};
#[cfg(feature = "zk")]
use super::{setup, tail, whiteout, AkitaWhiteoutOpening, OsRng};

#[derive(Default)]
struct Timings {
    spans: Vec<(&'static str, Option<Instant>)>,
    ns: BTreeMap<&'static str, u64>,
}

#[derive(Clone, Default)]
struct Measurements(Arc<Mutex<Timings>>);

impl Subscriber for Measurements {
    fn enabled(&self, meta: &Metadata<'_>) -> bool {
        meta.is_event()
            || meta.name().starts_with("prove_stage")
            || meta.name().starts_with("akita_stage")
            || meta.name().starts_with("whiteout_")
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
        self.0.lock().expect("timings lock").spans[id.into_u64() as usize - 1].1 =
            Some(Instant::now());
    }

    fn exit(&self, id: &Id) {
        let mut state = self.0.lock().expect("timings lock");
        let (name, started) = &mut state.spans[id.into_u64() as usize - 1];
        let (name, time) = (*name, started.take().expect("paired span").elapsed());
        *state.ns.entry(name).or_default() += time.as_nanos() as u64;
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
// cargo nextest run --release -p jolt-prover --features <features> --test akita_whiteout_e2e --run-ignored ignored-only --no-capture -E "test(clear_vs_whiteout)"
#[test]
#[ignore = "release benchmark, spawns one fresh measured process per workload"]
fn clear_vs_whiteout() {
    const CHILD_WORKLOAD: &str = "JOLT_WHITEOUT_BENCH_CHILD";
    if let Ok(name) = env::var(CHILD_WORKLOAD) {
        if name == "fib320000" {
            cap_rss();
        }
        #[cfg(feature = "zk")]
        super::support::with_zk_stack(move || measure(&name));
        #[cfg(not(feature = "zk"))]
        measure(&name);
        return;
    }
    let binary = env::current_exe().expect("benchmark executable");
    let workloads = env::var("JOLT_BENCH_WORKLOAD")
        .unwrap_or_else(|_| "muldiv,fib1500,fib5800,fib20000".into());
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
                "benchmark::clear_vs_whiteout",
                "--ignored",
                "--nocapture",
            ])
            .env_remove("RAYON_NUM_THREADS")
            .env(CHILD_WORKLOAD, name);
        if let Some(threads) = &threads {
            let _ = command.env("RAYON_NUM_THREADS", threads);
        }
        let output = command.output().expect("launch benchmark");
        print!("{}", String::from_utf8_lossy(&output.stdout));
        let stats = String::from_utf8_lossy(&output.stderr);
        let rss_limit = output.status.code() == Some(75);
        assert!(
            output.status.success() || rss_limit,
            "{name}: {}\n{stats}",
            output.status
        );
        if rss_limit {
            println!("{name} stopped at the 20 GiB RSS limit");
        }
        for line in stats.lines().filter(|line| {
            line.contains("maximum resident set size") || line.contains("Maximum resident set size")
        }) {
            println!("{name} {line}");
        }
    }
}

fn cap_rss() {
    let pid = std::process::id().to_string();
    let _ = std::thread::spawn(move || loop {
        if let Ok(sample) = Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
        {
            let rss = String::from_utf8_lossy(&sample.stdout);
            if let Ok(kib) = rss.trim().parse::<u64>() {
                if kib >= 20 * 1024 * 1024 {
                    println!("peak_rss_mib={:.1} at memory guard", kib as f64 / 1024.0);
                    std::process::exit(75);
                }
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(200));
    });
}

#[expect(
    clippy::panic,
    reason = "fail the benchmark on an invalid workload selector"
)]
fn measure(name: &str) {
    let run = match name {
        "muldiv" => muldiv(),
        "fib1500" => fibonacci(1500, 1 << 16),
        "fib5800" => fibonacci(5800, 1 << 16),
        "fib10" => fibonacci(10, 1 << 16),
        "fib20000" => fibonacci(20_000, 1 << 18),
        "fib80000" => fibonacci(80_000, 1 << 20),
        "fib160000" => fibonacci(160_000, 1 << 21),
        "fib320000" => fibonacci(320_000, 1 << 22),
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
    let prep_start = Instant::now();
    #[cfg(not(feature = "zk"))]
    let prep = preprocess(&run, &config);
    #[cfg(feature = "zk")]
    let prover_setup = setup(&config);
    #[cfg(feature = "zk")]
    let prep = whiteout::preprocess_full(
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
    let witness_start = Instant::now();
    let witness = TraceBackend::new(
        witness_config(&config, &io),
        JoltVmWitnessInputs::new(&run.program, &program, run.trace),
    );
    let witness_ms = witness_start.elapsed().as_secs_f64() * 1e3;
    let timings = Measurements::default();
    let prove_start = Instant::now();
    let proof = tracing::subscriber::with_default(timings.clone(), || {
        #[cfg(feature = "zk")]
        {
            whiteout::prove(
                &witness,
                &prep,
                &prover_setup,
                &config,
                None,
                &io,
                &mut OsRng,
            )
            .expect("benchmark Whiteout prove")
        }
        #[cfg(not(feature = "zk"))]
        prove_clear(&witness, &prep, &config, &io)
    });
    let prove_ms = prove_start.elapsed().as_secs_f64() * 1e3;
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
    let verify_prep_start = Instant::now();
    #[cfg(feature = "zk")]
    let verifier_setup = {
        let setup = setup(&config);
        let _ = whiteout::prepare_verifier(&verifier_prep, &setup, &config, false, false)
            .expect("Akita ZK verifier preprocessing");
        setup
    };
    #[cfg(not(feature = "zk"))]
    use jolt_verifier::JoltVerifierPreprocessing;
    #[cfg(not(feature = "zk"))]
    let verifier_prep =
        JoltVerifierPreprocessing::new(verifier_prep.program, verifier_prep.pcs_setup, None)
            .expect("clear Akita verifier preprocessing");
    let verifier_preprocess_ms = verify_prep_start.elapsed().as_secs_f64() * 1e3;
    let verify_start = Instant::now();
    let mut phase_start = verify_start;
    let mut verify_breakdown = BTreeMap::new();
    let observe = |phase| {
        let now = Instant::now();
        let _ = verify_breakdown.insert(phase, now.duration_since(phase_start).as_nanos());
        phase_start = now;
    };
    #[cfg(feature = "zk")]
    jolt_verifier::stages::zk::whiteout::verify_whiteout_observed::<_, _, AkitaWhiteoutOpening>(
        &verifier_prep,
        &verifier_setup,
        &proof,
        &io,
        None,
        observe,
    )
    .expect("benchmark Whiteout verify");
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
    let verify_ms = verify_start.elapsed().as_secs_f64() * 1e3;
    println!("{name} verifier_breakdown_ns={verify_breakdown:?}");
    println!("{name} T={} proof_bytes={bytes} prover_preprocess_ms={prep_ms:.3} verifier_preprocess_ms={verifier_preprocess_ms:.3} witness_ms={witness_ms:.3} warm_prove_ms={prove_ms:.3} verify_ms={verify_ms:.3}", config.trace_length);
    let timings = timings.0.lock().expect("timings lock");
    assert!(!timings.ns.contains_key("whiteout_shape_setup"));
    assert!(!timings.ns.contains_key("whiteout_tail_setup"));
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
