//! E2e smoke test for the profile harness: one in-process fibonacci run
//! must emit both telemetry artifacts, the summary must parse through the
//! strict schema structs, and every current taxonomy label that fires on all
//! proves must be present in the trace — so a silent span rename fails CI
//! rather than drifting.
//!
//! Scale 2^13 — fibonacci's minimum guest scale. Label coverage is
//! scale-independent. With clear Akita the same run drives
//! the Akita prover and asserts its presence set (and the `_akita`-suffixed
//! artifact names); compiled with `bls12-381` it asserts the
//! `_bls12_381`-suffixed names.
//!
//! The Whiteout job checks that the CLI rejects profiling before guest work.
//! The artifact test runs locally because the reference RAM kernels retain
//! ~18 GiB regardless of trace length (`ram_K` is priced off the guest's
//! default 32 MB heap, not the trace), which exceeds hosted-runner memory.
//! Hook up a dedicated `rust.yml` job with the guest toolchain and jolt CLI
//! once an optimized backend fits runner memory.
//!
//! Run explicitly (needs the guest toolchain, like the byte-diff harness):
//! `cargo nextest run -p jolt-prover --features profiling -E 'binary(profiling_smoke)'`
//! (add `akita` or `bls12-381` to the features for that arm)
//!
//! The `gpu` module proves through the optimized backend with the CUDA overlay
//! and also needs a CUDA device and toolkit. `scripts/cuda-e2e.sh` runs it,
//! locally and in CI's Tesla T4 job.

#![cfg(feature = "profiling")]
#![cfg_attr(
    not(all(feature = "akita", feature = "zk")),
    expect(clippy::unwrap_used, clippy::expect_used)
)]

#[cfg(all(feature = "akita", feature = "zk"))]
use std::io::Result;

#[cfg(all(feature = "akita", feature = "zk"))]
#[test]
fn whiteout_profile_exits_with_clear_build_instructions() -> Result<()> {
    use std::process::Command;

    let output = Command::new(env!("CARGO_BIN_EXE_jolt-prover"))
        .args(["profile", "--name", "fibonacci"])
        .output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("omit zk"), "{stderr}");
    Ok(())
}

#[cfg(all(feature = "akita", not(feature = "zk")))]
use jolt_akita::AkitaChunkProfile;
#[cfg(not(all(feature = "akita", feature = "zk")))]
use jolt_profiling::summary::ProfileSummary;
#[cfg(not(all(feature = "akita", feature = "zk")))]
use jolt_prover::profile::{BackendKind, OutputFormat, ProfileArgs, Workload};

#[cfg(not(all(feature = "akita", feature = "zk")))]
fn fibonacci() -> ProfileArgs {
    ProfileArgs {
        name: Workload::Fibonacci,
        scale: Some(13),
        format: OutputFormat::Chrome,
        backend: BackendKind::Reference,
        #[cfg(feature = "cuda")]
        cuda: Default::default(),
        streaming: None,
        guest_elf: None,
        input_file: None,
        result_json: None,
        #[cfg(feature = "akita")]
        akita_chunk_profile: AkitaChunkProfile::new(1, 0),
        memory_budget: None,
    }
}

#[cfg(not(all(feature = "akita", feature = "zk")))]
#[test]
fn profile_run_emits_conformant_artifacts() {
    use jolt_profiling::taxonomy::{self, CONFIG_DERIVATION_SPAN, ROOT_SPAN, TAXONOMY_VERSION};
    use serde_json::Value;

    let artifacts = jolt_prover::profile::run(&fibonacci()).unwrap();
    let trace_path = artifacts.trace_path.expect("trace path");
    let summary_path = artifacts.summary_path.expect("summary path");
    let stem = if cfg!(feature = "akita") {
        "modular_fibonacci_akita_13"
    } else if cfg!(feature = "bls12-381") {
        "modular_fibonacci_bls12_381_13"
    } else {
        "modular_fibonacci_13"
    };
    assert_eq!(trace_path.file_name().unwrap(), "trace.json");
    assert_eq!(summary_path.file_name().unwrap(), "summary.json");
    assert_eq!(summary_path.parent(), trace_path.parent());
    let run_dir = trace_path.parent().unwrap();
    let dir_name = run_dir.file_name().unwrap().to_str().unwrap();
    let (timestamp, rest) = dir_name.split_at(15);
    assert_eq!(rest, format!("_{stem}"), "run dir: {dir_name}");
    assert!(
        timestamp.chars().enumerate().all(|(i, c)| if i == 8 {
            c == '-'
        } else {
            c.is_ascii_digit()
        }),
        "timestamp prefix: {timestamp}"
    );
    assert_eq!(
        std::fs::canonicalize(format!("benchmark-runs/latest_{stem}")).unwrap(),
        std::fs::canonicalize(run_dir).unwrap(),
        "latest link resolves to this run"
    );

    // Both artifacts exist and parse; the summary parses through the strict
    // (`deny_unknown_fields`) schema structs — the instance-level validation
    // against the checked-in JSON Schema, which a fixture test keeps in sync
    // with those structs.
    let trace: Vec<Value> =
        serde_json::from_str(&std::fs::read_to_string(&trace_path).unwrap()).unwrap();
    let summary: ProfileSummary =
        serde_json::from_str(&std::fs::read_to_string(&summary_path).unwrap()).unwrap();

    // Every always-present current taxonomy label fired, for the mode this
    // prover was compiled in — the `zk` feature swaps the uni-skip and
    // stage-8 opening seams for their committed siblings, and the `akita`
    // feature swaps the commitment seams for the Akita set. (The advice
    // seams are exempt: fibonacci exercises no advice.)
    let mode = if cfg!(feature = "akita") {
        taxonomy::ProverMode::Akita
    } else if cfg!(feature = "zk") {
        taxonomy::ProverMode::Zk
    } else {
        taxonomy::ProverMode::Clear
    };
    let emitted: std::collections::HashSet<&str> = trace
        .iter()
        .filter(|e| e.get("ph").and_then(Value::as_str) == Some("B"))
        .filter_map(|e| e.get("name").and_then(Value::as_str))
        .collect();
    let labels = taxonomy::always_present_spans(mode);
    #[cfg(feature = "field-inline")]
    let labels: Vec<_> = labels
        .into_iter()
        .chain(taxonomy::field_inline_spans(mode).iter().copied())
        .collect();
    let missing: Vec<&str> = labels
        .into_iter()
        .filter(|label| !emitted.contains(label))
        .collect();
    assert!(
        missing.is_empty(),
        "missing taxonomy-v{} labels: {missing:?}",
        TAXONOMY_VERSION
    );

    // Configuration belongs to this harness's prelude, outside the prove span.
    let span_time = |label: &str, phase: &str| {
        trace
            .iter()
            .find(|event| {
                event.get("name").and_then(Value::as_str) == Some(label)
                    && event.get("ph").and_then(Value::as_str) == Some(phase)
            })
            .and_then(|event| event.get("ts").and_then(Value::as_f64))
            .expect("profile prelude and prove spans have begin/end timestamps")
    };
    let config_start = span_time(CONFIG_DERIVATION_SPAN, "B");
    let config_end = span_time(CONFIG_DERIVATION_SPAN, "E");
    assert!(config_start <= config_end);
    assert!(config_end <= span_time(ROOT_SPAN, "B"));
    assert!(summary.spans.contains_key(CONFIG_DERIVATION_SPAN));
    assert!(!emitted.contains("ProverConfig::derive_compact"));
    assert_eq!(summary.taxonomy_version, TAXONOMY_VERSION);

    let root = summary.root.expect("root summary");
    assert_eq!(root.label, ROOT_SPAN);
    assert!(root.wall_time_ns > 0);
    assert!(root.dark_time_fraction >= 0.0 && root.dark_time_fraction <= 1.0);
    assert_eq!(summary.stages.len(), taxonomy::STAGE_SPANS.len());
    assert!(summary.stages.iter().all(|s| s.rss_open_gib.is_some()));
    assert_eq!(summary.run.workload, "fibonacci");
    assert_eq!(summary.run.scale_log2, 13);
    assert!(summary.peak_rss_gib.is_some());
    assert!(summary.peak_footprint_gib.is_some());
    assert!(summary.kernels.iter().any(|record| {
        record.span == "RegistersClaimReduction::prepare"
            && record.kernel.contains("NaiveSumcheckProver")
    }));

    assert!(trace.iter().all(|e| {
        e.get("args")
            .and_then(Value::as_object)
            .is_none_or(|args| !args.keys().any(|k| k.starts_with("counters.")))
    }));
}

#[cfg(all(feature = "cuda", not(all(feature = "akita", feature = "zk"))))]
mod gpu {
    use jolt_profiling::summary::KernelRecord;

    use super::*;

    fn pilot(summary: &ProfileSummary) -> &KernelRecord {
        summary
            .kernels
            .iter()
            .find(|record| record.span == "RegistersClaimReduction::prepare")
            .unwrap()
    }

    #[test]
    fn admitted_run_records_the_cuda_scanner_and_its_transfers() {
        let mut args = fibonacci();
        args.backend = BackendKind::Cuda;
        // Runs of one workload, scale and backend share a lock and artifact
        // names, and nextest runs this test beside the decline test.
        args.scale = Some(14);
        let summary = jolt_prover::profile::run(&args).unwrap().summary.unwrap();
        let pilot = pilot(&summary);
        assert!(pilot.kernel.contains("CudaRegistersScanner"));
        assert_eq!(pilot.declined, None);
        let transfers = summary.transfers.unwrap();
        assert!(transfers.trace_bytes > 0);
        assert!(transfers.host_to_device.bytes >= transfers.trace_bytes);
        assert!(transfers.trace_upload_gbps.is_some());
    }

    #[test]
    fn capacity_decline_records_the_cpu_scanner() {
        let mut args = fibonacci();
        args.backend = BackendKind::Cuda;
        args.cuda.cuda_reserve = Some(u64::MAX);
        let summary = jolt_prover::profile::run(&args).unwrap().summary.unwrap();
        let pilot = pilot(&summary);
        assert!(pilot.kernel.contains("CpuRegistersScanner"));
        assert!(pilot.declined.as_deref().unwrap().starts_with("Capacity"));
        assert_eq!(pilot.gang_size, Some(1));
        assert!(pilot.plan_bytes.unwrap() > 0);
        assert_eq!(summary.devices.len(), 1);
        #[cfg(not(feature = "field-inline"))]
        {
            let record = |slot| {
                summary
                    .kernels
                    .iter()
                    .find(|entry| entry.span == slot)
                    .unwrap()
            };
            let front = record("SpartanOuterUniskip::prepare");
            let tail = record("OuterRemainder::prepare");
            assert!(front.kernel.contains("OptimizedOuterUniskip"));
            assert!(tail.kernel.contains("OuterRemainderKernel"));
            assert!(front.declined.as_deref().unwrap().starts_with("Capacity"));
            assert_eq!(tail.declined, front.declined);
            assert_eq!(tail.plan_bytes, front.plan_bytes);
        }
        assert!(summary.transfers.is_none());
    }
}
