#![expect(
    clippy::print_stdout,
    reason = "the ignored benchmark reports measurements on stdout"
)]

use std::{
    collections::BTreeMap,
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

use super::{config, fibonacci, muldiv, preprocess, witness_config};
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
// cargo test --release -p jolt-prover --features <features> --test akita_whiteout_e2e -- --ignored --nocapture
#[test]
#[ignore = "release benchmark, spawns one fresh measured process per workload"]
fn clear_vs_whiteout() {
    const WORKLOAD: &str = "JOLT_WHITEOUT_BENCH_WORKLOAD";
    if let Ok(name) = std::env::var(WORKLOAD) {
        #[cfg(feature = "zk")]
        super::support::with_zk_stack(move || measure(&name));
        #[cfg(not(feature = "zk"))]
        measure(&name);
        return;
    }
    let binary = std::env::current_exe().expect("benchmark executable");
    for name in ["muldiv", "fib1500", "fib5800", "fib20000"] {
        let output = Command::new("/usr/bin/time")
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
            .env("RAYON_NUM_THREADS", "1")
            .env(WORKLOAD, name)
            .output()
            .expect("launch benchmark");
        print!("{}", String::from_utf8_lossy(&output.stdout));
        let stats = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{name}: {stats}");
        for line in stats.lines().filter(|line| {
            line.contains("maximum resident set size") || line.contains("Maximum resident set size")
        }) {
            println!("{name} {line}");
        }
    }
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
        "fib20000" => fibonacci(20_000, 1 << 18),
        _ => panic!("unknown benchmark workload {name}"),
    };
    let config = config(&run);
    let prep_start = Instant::now();
    let prep = preprocess(&run, &config);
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
    #[cfg(feature = "zk")]
    let setup = setup(&config);
    let prove_start = Instant::now();
    let proof = tracing::subscriber::with_default(timings.clone(), || {
        #[cfg(feature = "zk")]
        {
            whiteout::prove(&witness, &prep, &setup, &config, None, &io, &mut OsRng)
                .expect("benchmark Whiteout prove")
        }
        #[cfg(not(feature = "zk"))]
        {
            use jolt_akita::{AkitaField, AkitaScheme};
            use jolt_prover::{akita, akita::preprocessing::AkitaVc, JoltBackend};
            use jolt_transcript::{Keccak, ProverState};
            akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
                JoltBackend::optimized().with_witness(&witness),
                &prep,
                &config,
                None,
                &io,
            )
            .expect("benchmark clear prove")
        }
    });
    let prove_ms = prove_start.elapsed().as_secs_f64() * 1e3;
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
        &prep.verifier,
        &setup,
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
            &prep.verifier,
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
    let bytes = postcard::to_stdvec(&proof)
        .expect("encode benchmark proof")
        .len();
    println!("{name} T={} proof_bytes={bytes} preprocessing_ms={prep_ms:.3} witness_ms={witness_ms:.3} prove_ms={prove_ms:.3} verify_ms={verify_ms:.3}", config.trace_length);
    println!(
        "{name} prover_breakdown_ns={:?}",
        timings.0.lock().expect("timings lock").ns
    );
    #[cfg(feature = "zk")]
    {
        let frames = tail::decode(&proof, &prep, &setup, &io);
        println!("{name} pad_bytes={} masked_prefix_bytes={} tail_bytes={} completion_opening_bytes={} masked_tape_bytes={}",
            frames.pad_len, frames.tail_offset - frames.pad_len, proof.narg.len() - frames.tail_offset,
            frames.proof.completion.opening_proof.proof_bytes.len(),
            postcard::to_stdvec(&proof.masked_messages).expect("encode masked tape").len());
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
