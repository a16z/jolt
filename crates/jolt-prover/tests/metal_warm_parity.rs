#![cfg(all(feature = "profiling", feature = "metal", target_os = "macos"))]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use jolt_akita::AkitaChunkProfile;
use jolt_prover::profile::{self, BackendKind, OutputFormat, PrepareArgs, ProfileArgs, Workload};
use serde_json::Value;

type TestResult<T = ()> = Result<T, Box<dyn Error + Send + Sync>>;

struct TempDir {
    path: PathBuf,
    previous_cwd: Option<PathBuf>,
}

impl TempDir {
    fn new(prefix: &str) -> TestResult<Self> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self {
            path,
            previous_cwd: None,
        })
    }
    fn enter(&mut self) -> TestResult {
        self.previous_cwd = Some(std::env::current_dir()?);
        std::env::set_current_dir(&self.path)?;
        Ok(())
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Some(prev) = self.previous_cwd.take() {
            let _ = std::env::set_current_dir(prev);
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn prepare_guest(
    base: &Path,
    guest_target_dir: &Path,
    label: &str,
    name: Workload,
    operations: &[u32],
) -> TestResult<(PathBuf, Vec<PathBuf>)> {
    let out = base.join(label);
    fs::create_dir_all(&out)?;
    profile::prepare(&PrepareArgs {
        name,
        operations: operations.to_vec(),
        guest_target_dir: guest_target_dir.to_path_buf(),
        out: out.clone(),
    });
    let inputs = operations
        .iter()
        .map(|n| out.join(format!("input-{n}.bin")))
        .collect();
    Ok((out.join("guest.elf"), inputs))
}

fn prove_fresh(
    work_dir: &Path,
    workload: Workload,
    backend: BackendKind,
    scale: u32,
    elf: &Path,
    input: &Path,
    proof_out: &Path,
) -> TestResult<Vec<u8>> {
    let status = Command::new(env!("CARGO_BIN_EXE_jolt-prover"))
        .current_dir(work_dir)
        .args([
            "profile",
            "--name",
            workload.as_str(),
            "--scale",
            &scale.to_string(),
            "--format",
            "none",
            "--backend",
            backend.as_str(),
            "--guest-elf",
        ])
        .arg(elf)
        .args(["--input-file"])
        .arg(input)
        .args(["--proof-out"])
        .arg(proof_out)
        .args(["--result-json"])
        .arg(proof_out.with_extension("json"))
        .status()?;
    if !status.success() {
        return Err(format!(
            "fresh proof failed for {} 2^{scale}: {status}",
            workload.as_str()
        )
        .into());
    }
    Ok(fs::read(proof_out)?)
}

fn metal_args(
    name: Workload,
    scale: u32,
    elf: &Path,
    input: &Path,
    proof_out: PathBuf,
) -> ProfileArgs {
    ProfileArgs {
        name,
        scale: Some(scale),
        format: OutputFormat::None,
        backend: BackendKind::Metal,
        streaming: None,
        guest_elf: Some(elf.to_path_buf()),
        input_file: Some(input.to_path_buf()),
        result_json: None,
        proof_out: Some(proof_out),
        warmup: None,
        warmup_guest_elf: None,
        warmup_input_file: None,
        akita_chunk_profile: AkitaChunkProfile::new(1, 0),
        memory_budget: None,
    }
}

#[test]
fn warm_metal_sequence_matches_fresh_process_proofs_byte_for_byte() -> TestResult {
    let mut work = TempDir::new("jolt-metal-warm-parity")?;
    let refs = work.path.join("refs");
    let fresh = work.path.join("fresh");
    fs::create_dir_all(&fresh)?;
    let target =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/metal-warm-parity-guests");

    let (sha2_elf, sha2_in) = prepare_guest(&refs, &target, "sha2", Workload::Sha2Chain, &[34])?;
    let (fib_elf, fib_in) =
        prepare_guest(&refs, &target, "fib", Workload::Fibonacci, &[9_800, 4_900])?;

    let fresh_sha2_17 = prove_fresh(
        &fresh,
        Workload::Sha2Chain,
        BackendKind::Metal,
        17,
        &sha2_elf,
        &sha2_in[0],
        &fresh.join("s17.proof"),
    )?;
    let fresh_fib_17 = prove_fresh(
        &fresh,
        Workload::Fibonacci,
        BackendKind::Metal,
        17,
        &fib_elf,
        &fib_in[0],
        &fresh.join("f17.proof"),
    )?;
    let fresh_fib_16 = prove_fresh(
        &fresh,
        Workload::Fibonacci,
        BackendKind::Metal,
        16,
        &fib_elf,
        &fib_in[1],
        &fresh.join("f16.proof"),
    )?;

    work.enter()?;
    let p1 = work.path.join("inproc-s17.proof");
    let _ = profile::run(&metal_args(
        Workload::Sha2Chain,
        17,
        &sha2_elf,
        &sha2_in[0],
        p1.clone(),
    ))?;
    assert_eq!(fs::read(&p1)?, fresh_sha2_17);

    let p2 = work.path.join("inproc-f17.proof");
    let mut seq = metal_args(Workload::Fibonacci, 17, &fib_elf, &fib_in[0], p2.clone());
    seq.warmup = Some(Workload::Sha2Chain);
    seq.warmup_guest_elf = Some(sha2_elf);
    seq.warmup_input_file = Some(sha2_in[0].clone());
    seq.result_json = Some(work.path.join("warm-17.json"));
    let _ = profile::run(&seq)?;
    assert_eq!(fs::read(&p2)?, fresh_fib_17);

    let p3 = work.path.join("inproc-f16.proof");
    let _ = profile::run(&metal_args(
        Workload::Fibonacci,
        16,
        &fib_elf,
        &fib_in[1],
        p3.clone(),
    ))?;
    assert_eq!(fs::read(&p3)?, fresh_fib_16);
    Ok(())
}

#[test]
fn metal_stage2_openings_match_cpu_at_an_odd_trace_log() -> TestResult {
    let work = TempDir::new("jolt-metal-odd-stage2")?;
    let target =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/metal-odd-stage2-guest");
    let (elf, inputs) = prepare_guest(&work.path, &target, "fib", Workload::Fibonacci, &[160_001])?;
    let metal_path = work.path.join("metal.proof");
    let metal = prove_fresh(
        &work.path,
        Workload::Fibonacci,
        BackendKind::Metal,
        21,
        &elf,
        &inputs[0],
        &metal_path,
    )?;
    let summary: Value = serde_json::from_slice(&fs::read(metal_path.with_extension("json"))?)?;
    assert_eq!(summary["padded_trace_rows"].as_u64(), Some(1 << 21));
    assert_ne!(
        summary["trace_rows"].as_u64().ok_or("missing trace_rows")? % (1 << 11),
        0
    );
    let cpu = prove_fresh(
        &work.path,
        Workload::Fibonacci,
        BackendKind::Optimized,
        21,
        &elf,
        &inputs[0],
        &work.path.join("cpu.proof"),
    )?;
    assert_eq!(metal, cpu);
    Ok(())
}
