//! The profile harness behind the `profiling` feature: one documented
//! command proves a named workload on the modular stack and emits both
//! telemetry artifacts from the same span stream —
//! one per-run directory `benchmark-runs/{timestamp}_{trace_name}/` (with a
//! `latest_{trace_name}` symlink flipped to it on success) holding
//! `trace.json` (Perfetto UI / `trace_processor` SQL) and `summary.json`
//! (machine-queryable aggregates for `jolt-eval` and `jq`) — the directory
//! name carries the run identity, so the files inside use fixed names.
//!
//! ```text
//! cargo run --release -p jolt-prover --features profiling -- \
//!     profile --name fibonacci --format chrome
//! ```
//!
//! Pipeline: guest compile/decode, modular preprocessing and trace
//! (`TracerBackend`), derived `ProverConfig`, `TraceBackend` witness, the
//! compiled protocol's prove over the selected backend — `dory::prove` over
//! BN254 by default or over BLS12-381 on the `bls12-381` build, or
//! `akita::prove` on the Akita build (BLS12-381 and Akita artifact names gain
//! a `_bls12_381` or `_akita` suffix so the protocols' runs never collide) —
//! and a full `jolt_verifier::verify` as the correctness gate. PCS setup, prove, and
//! verifier latency under explicit host-parallel and single-threaded
//! pools are measured separately. With a prebuilt ELF and fixed input file,
//! `--result-json` also reports the interval through proof serialization,
//! including tracing, program preprocessing, and PCS setup.
//! Compilation stays outside that end-to-end interval.

#![expect(
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "profile harness: fail loudly and report to stdout"
)]

use std::error::Error;
use std::fs;
use std::hash::{DefaultHasher, Hasher};
use std::io::{Result, Write as _};
#[cfg(not(feature = "akita"))]
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::result::Result as StdResult;
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::ValueEnum;
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_akita::AkitaProverSetup;
#[cfg(feature = "akita")]
use jolt_akita::{AkitaChunkProfile, AkitaField};
use jolt_field::JoltField;
use jolt_host::memory::Allocatable;
use jolt_host::{GuestElf, JoltProgramSource, Program};
// Keep the inline libraries linked so their host-side registrations reach the tracer.
use jolt_inlines_keccak256 as _;
use jolt_inlines_secp256k1 as _;
use jolt_inlines_sha2 as _;
use jolt_kernels::optimized::StreamingFamilies;
#[cfg(feature = "cuda")]
use jolt_kernels_cuda::{CudaBackend, CudaConfig, Policy};
#[cfg(feature = "cuda")]
use jolt_profiling::summary::DeviceSummary;
use jolt_profiling::summary::{finalize_trace, ProfileSummary, SummaryContext};
use jolt_profiling::{
    format_memory_size, report_stage_boundaries, setup_tracing_with_trace_path, PeakMemory,
    TracingFormat, BYTES_PER_GIB,
};
use jolt_program::execution::{JoltProgram, TraceOutput};
use jolt_program::preprocess::JoltProgramPreprocessing;
#[cfg(feature = "field-inline")]
use jolt_riscv::RV64IMAC_JOLT_FIELD_INLINE;
#[cfg(not(feature = "akita"))]
type ProofField = DoryField;
#[cfg(feature = "akita")]
type ProofField = AkitaField;
#[cfg(not(feature = "akita"))]
use jolt_transcript::{Keccak, ProverState, VerifierState};
use jolt_witness::{JoltVmWitnessConfig, JoltVmWitnessInputs, TraceBackend};
#[cfg(any(not(feature = "akita"), all(feature = "metal", target_os = "macos")))]
use rayon::ThreadPoolBuilder;
use serde_json::Value;
use tracer::execution_backend::TracerBackend;

#[cfg(not(feature = "akita"))]
use crate::dory::{Curve, DoryCurveScheme, DoryField, DoryVc};
use crate::JoltBackend;
use crate::JoltSharedPreprocessing;
use crate::MemoryBudget;
use crate::ProverConfig;
use crate::ProverError;

// Empirically measured RV64IMAC cycles per operation. These values keep
// current benchmark scales comparable with prior results.
const CYCLES_PER_SHA256: f64 = 3396.0;
const CYCLES_PER_SHA3: f64 = 4330.0;
const CYCLES_PER_BTREEMAP_OP: f64 = 1550.0;
const CYCLES_PER_FIBONACCI_UNIT: f64 = 12.0;
const SAFETY_MARGIN: f64 = 0.9;
#[cfg(all(feature = "metal", target_os = "macos"))]
const RAYON_WORKER_STACK_BYTES: usize = 64 << 20;
const LEGACY_TIMINGS_HEADER: &str = "benchmark_name,scale,prover_time_s,trace_length,proving_hz,proof_size,proof_size_compressed,backend";
const TIMINGS_HEADER: &str = "benchmark_name,scale,prover_time_s,trace_length,proving_hz,proof_size,proof_size_compressed,backend,setup_time_s,verifier_parallel_time_s,verifier_single_thread_time_s,verifier_parallel_threads";

fn scale_to_target_ops(target_cycles: usize, cycles_per_op: f64) -> u32 {
    std::cmp::max(1, (target_cycles as f64 / cycles_per_op) as u32)
}

/// The compiled protocol's artifact-name suffix: one compiled harness proves
/// exactly one protocol, and the Akita and BLS12-381 Dory runs must never
/// collide with the BN254 Dory runs' trace names, `latest_` links, or CSV rows
/// (the BN254 Dory names stay unsuffixed — they are the paths existing
/// consumers key on).
#[cfg(not(any(feature = "akita", feature = "bls12-381")))]
const PROTOCOL_SUFFIX: &str = "";
#[cfg(all(feature = "bls12-381", not(feature = "akita")))]
const PROTOCOL_SUFFIX: &str = "_bls12_381";
#[cfg(feature = "akita")]
const PROTOCOL_SUFFIX: &str = "_akita";

/// The compiled protocol's name: `dory` (BN254 Dory), `dory-bls12-381`, or
/// `akita`. It is `run.protocol` in `summary.json`, `pcs` in `--result-json`,
/// and the `--protocol` value `scripts/benchmark_summary.py` selects its rows
/// by. `scripts/bench/run.py` accepts only `dory` and `akita` suite cases, so
/// BLS12-381 runs are local only.
#[cfg(not(any(feature = "akita", feature = "bls12-381")))]
const PROTOCOL: &str = "dory";
#[cfg(all(feature = "bls12-381", not(feature = "akita")))]
const PROTOCOL: &str = "dory-bls12-381";
#[cfg(feature = "akita")]
const PROTOCOL: &str = "akita";

/// The run identity `modular_{workload}{protocol}_{scale}{backend}` — the
/// trace-name stem shared by the run directory, the `latest_` link (which
/// the sweep's resume check reads), and the artifact lock. The BN254 reference
/// Dory names stay bare `modular_{workload}_{scale}` — the deterministic
/// paths `jolt-eval` telemetry reads; BLS12-381 Dory writes
/// `modular_{workload}_bls12_381_{scale}`.
fn trace_name(workload: Workload, scale: u32, backend: BackendKind) -> String {
    format!(
        "modular_{}{PROTOCOL_SUFFIX}_{scale}{}",
        workload.as_str().replace('-', "_"),
        backend.trace_suffix()
    )
}

/// Profiling workloads. The secp256k1 batch uses explicit operation counts
/// from `scripts/bench/suites.json`, not the telemetry specification's scales.
#[derive(Debug, Copy, Clone, PartialEq, Eq, ValueEnum)]
pub enum Workload {
    Fibonacci,
    Sha2Chain,
    Sha3Chain,
    #[value(name = "btreemap")]
    BTreeMap,
    Secp256k1Batch,
    /// The eq-MLE field-inline guest (`examples/field-ops`): the workload
    /// that exercises the field-inline columns and kernels. Fixed-size (its input does
    /// not scale), so it is not in the default sweep list.
    #[cfg(feature = "field-inline")]
    #[value(name = "field-ops")]
    FieldOps,
}

impl Workload {
    /// The canonical workload name.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fibonacci => "fibonacci",
            Self::Sha2Chain => "sha2-chain",
            Self::Sha3Chain => "sha3-chain",
            Self::BTreeMap => "btreemap",
            Self::Secp256k1Batch => "secp256k1-batch",
            #[cfg(feature = "field-inline")]
            Self::FieldOps => "field-ops",
        }
    }

    fn program(self) -> Program {
        match self {
            Self::Secp256k1Batch => {
                let mut program = Program::new("secp256k1-ecdsa-verify-guest");
                program.add_guest_feature("batch-bench");
                program.set_func("verify_batch");
                program
            }
            _ => Program::new(&format!("{}-guest", self.as_str())),
        }
    }

    /// Whether the guest uses the field-inline SDK surface (and so needs the
    /// `field-inline` guest feature besides the field-inline instruction profile).
    #[cfg(feature = "field-inline")]
    const fn uses_field_inline(self) -> bool {
        matches!(self, Self::FieldOps)
    }

    /// Default log2 trace length when `--scale` is omitted.
    pub const fn default_scale(self) -> u32 {
        match self {
            Self::Fibonacci => 16,
            Self::Sha2Chain => 22,
            Self::Sha3Chain => 22,
            Self::BTreeMap => 20,
            Self::Secp256k1Batch => 20,
            #[cfg(feature = "field-inline")]
            Self::FieldOps => 16,
        }
    }

    fn input(self, target: usize) -> Vec<u8> {
        let cycles_per_op = match self {
            Self::Fibonacci => CYCLES_PER_FIBONACCI_UNIT,
            Self::Sha2Chain => CYCLES_PER_SHA256,
            Self::Sha3Chain => CYCLES_PER_SHA3,
            Self::BTreeMap => CYCLES_PER_BTREEMAP_OP,
            Self::Secp256k1Batch => return self.input_for_operations(1),
            #[cfg(feature = "field-inline")]
            Self::FieldOps => return eqpoly_inputs(),
        };
        self.input_for_operations(scale_to_target_ops(target, cycles_per_op))
    }

    fn input_for_operations(self, operations: u32) -> Vec<u8> {
        match self {
            Self::Fibonacci | Self::BTreeMap => {
                postcard::to_stdvec(&operations).expect("serialize input")
            }
            Self::Sha2Chain | Self::Sha3Chain => [
                postcard::to_stdvec(&[5u8; 32]).expect("serialize input"),
                postcard::to_stdvec(&operations).expect("serialize input"),
            ]
            .concat(),
            Self::Secp256k1Batch => prepare::secp256k1_inputs(operations),
            #[cfg(feature = "field-inline")]
            Self::FieldOps => eqpoly_inputs(),
        }
    }
}

/// The eq-MLE guest's inputs: the `(r_i, x_i)` pairs and the expected
/// `eq(r, x) = Π_i (r_i·x_i + (1 − r_i)(1 − x_i))`, pinned in the compiled
/// protocol's proof field as four canonical little-endian u64 limbs (the
/// guest Horner-recomposes them in whatever field it proves over; a 16-byte
/// field fills the low two limbs). The same shape the field-inline e2e and verifier
/// fixture generators feed the guest.
#[cfg(feature = "field-inline")]
fn eqpoly_inputs() -> Vec<u8> {
    const EQ_PAIRS: [[u64; 2]; 4] = [[3, 5], [7, 2], [11, 13], [1, 9]];
    jolt_host::field_inline::eqpoly_inputs::<ProofField>(EQ_PAIRS)
        .expect("field-ops input encoding")
}

/// Subscriber stack selector.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq)]
pub enum OutputFormat {
    /// Console span-close timings only; no artifacts.
    Default,
    /// Full stack: chrome trace + summary.json + monitor counters — the
    /// format `jolt-eval` invokes.
    Chrome,
    /// No subscriber at all; times `prove()` with `std::time::Instant` — the
    /// overhead-budget baseline.
    None,
}

impl OutputFormat {
    /// The clap value name, for the sweep's self-exec.
    const fn as_cli_str(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Chrome => "chrome",
            Self::None => "none",
        }
    }
}

// jolt-kernels-cuda builds its device kernels for BN254's scalar field on the
// Dory path, so `CudaBackend::install` cannot take a BLS12-381 backend.
#[cfg(all(feature = "cuda", feature = "bls12-381"))]
compile_error!("the profile harness cannot combine the `bls12-381` and `cuda` features");

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Default, clap::Args)]
pub struct CudaArgs {
    /// Comma-separated CUDA ordinals in worker order (default 0).
    #[arg(long, value_delimiter = ',')]
    pub gpus: Option<Vec<u32>>,
    /// Fail when a CUDA slot declines a request.
    #[arg(long)]
    pub cuda_strict: bool,
    /// Bytes to leave free per device at admission.
    #[arg(long)]
    pub cuda_reserve: Option<u64>,
}

#[cfg(feature = "cuda")]
impl CudaArgs {
    fn backend(&self) -> ProfileResult<CudaBackend> {
        let mut config = CudaConfig::default();
        if let Some(devices) = &self.gpus {
            config.devices.clone_from(devices);
        }
        if self.cuda_strict {
            config.policy = Policy::Strict;
        }
        if let Some(bytes) = self.cuda_reserve {
            config.reserve_bytes = bytes;
        }
        let backend = CudaBackend::new(config)?;
        for device in backend.descriptors() {
            let descriptor = DeviceSummary {
                ordinal: device.ordinal,
                name: device.name.clone(),
                compute_capability: device.compute_capability.to_string(),
                sm_count: device.sm_count,
                total_memory: device.total_memory,
                pci: device.pci.to_string(),
                memory_pools_supported: device.memory_pools_supported,
                driver_version: device.driver_version.to_string(),
            };
            tracing::info!(cuda_device = %serde_json::to_string(&descriptor)?, "cuda_device");
        }
        Ok(backend)
    }
}

/// Prover backend selector. `reference` is the naive test oracle (absolute
/// numbers provisional, attribution meaningful relatively); `optimized` is
/// the performance tier, slotting into the same instrumented seams.
#[derive(Debug, Clone, Copy, ValueEnum, PartialEq)]
pub enum BackendKind {
    Reference,
    Optimized,
    #[cfg(feature = "cuda")]
    Cuda,
    /// Apple GPU kernels over the optimized tier (Akita only).
    #[cfg(all(feature = "metal", target_os = "macos"))]
    Metal,
}

impl BackendKind {
    /// The canonical name — the `run.backend` value telemetry consumers key
    /// on, and the CSV identity column. Adding a backend variant forces an
    /// arm here, which keeps the summary metadata honest without a
    /// hand-maintained string elsewhere.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Optimized => "optimized",
            #[cfg(feature = "cuda")]
            Self::Cuda => "cuda",
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => "metal",
        }
    }

    /// Whether `--result-json` accepts this backend: the performance tiers.
    fn reports_result_json(self) -> bool {
        match self {
            Self::Reference => false,
            Self::Optimized => true,
            #[cfg(feature = "cuda")]
            Self::Cuda => false,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => true,
        }
    }

    /// Artifact-name suffix: reference keeps the bare `modular_{name}_{scale}`
    /// identity (the deterministic path `jolt-eval` telemetry reads);
    /// optimized runs get their own artifact set next to it.
    const fn trace_suffix(self) -> &'static str {
        match self {
            Self::Reference => "",
            Self::Optimized => "_optimized",
            #[cfg(feature = "cuda")]
            Self::Cuda => "_cuda",
            #[cfg(all(feature = "metal", target_os = "macos"))]
            Self::Metal => "_metal",
        }
    }
}

#[cfg(feature = "akita")]
fn parse_akita_chunk_profile(value: &str) -> StdResult<AkitaChunkProfile, String> {
    let (chunks, levels) = value
        .strip_prefix('w')
        .and_then(|value| value.split_once('r'))
        .ok_or("expected w<chunks>r<levels>, for example w2r3")?;
    let profile = AkitaChunkProfile::new(
        chunks.parse().map_err(|_| "invalid Akita chunk count")?,
        levels
            .parse()
            .map_err(|_| "invalid Akita chunked fold count")?,
    );
    profile
        .witness_cfg()
        .validate()
        .map_err(|error| error.to_string())?;
    Ok(profile)
}

/// `profile` subcommand arguments.
#[derive(Clone, Debug, clap::Args)]
pub struct ProfileArgs {
    /// Workload to prove.
    #[clap(long, value_enum)]
    pub name: Workload,

    /// log2 of the max (padded) trace length; per-workload default when
    /// omitted (fibonacci 16, sha2-chain 22, sha3-chain 22, btreemap 20, field-ops 16).
    #[clap(long)]
    pub scale: Option<u32>,

    #[clap(long, value_enum, default_value = "chrome")]
    pub format: OutputFormat,

    #[clap(long, value_enum, default_value = "reference")]
    pub backend: BackendKind,

    #[cfg(feature = "cuda")]
    #[clap(flatten)]
    pub cuda: CudaArgs,

    /// Comma-separated streaming kernel families: instruction-input, spartan, ram,
    /// registers, instruction-rows. An `akita` build also accepts ring-switch: the
    /// Akita opening transforms the setup-matrix rows of its ring-switch relations
    /// as it reads them instead of caching their NTT form, which lowers the
    /// opening's memory and costs time on large traces.
    /// Requires the optimized or CUDA backend. Uses row recomputation or sparse RAM events,
    /// not a process-memory limit. Cannot be combined with --memory-budget:
    /// its reservations price only eager kernels.
    #[clap(long, value_parser = parse_streaming_selection, conflicts_with = "memory_budget")]
    pub streaming: Option<StreamingSelection>,

    /// Prebuilt guest ELF; bypasses guest compilation in this process.
    #[clap(long)]
    pub guest_elf: Option<PathBuf>,

    /// Exact postcard input bytes, prepared separately from measurement.
    #[clap(long)]
    pub input_file: Option<PathBuf>,

    /// Full-resolution metrics, written only after both verifications pass.
    #[clap(long, requires_all = ["guest_elf", "input_file"])]
    pub result_json: Option<PathBuf>,

    /// Write the verified proof in bincode wire format. With `--warmup`,
    /// writes only the timed proof.
    #[clap(long, value_name = "PATH")]
    pub proof_out: Option<PathBuf>,

    /// Verify a different workload in this process before measuring --name.
    #[clap(long, value_enum, requires_all = ["warmup_guest_elf", "warmup_input_file", "result_json"])]
    pub warmup: Option<Workload>,

    /// Prebuilt ELF for --warmup.
    #[clap(long, requires = "warmup")]
    pub warmup_guest_elf: Option<PathBuf>,

    /// Exact postcard input bytes for --warmup.
    #[clap(long, requires = "warmup")]
    pub warmup_input_file: Option<PathBuf>,

    /// Akita witness geometry as w<chunks>r<levels>, for example w2r3.
    #[cfg(feature = "akita")]
    #[clap(long, value_parser = parse_akita_chunk_profile, default_value = "w1r0")]
    pub akita_chunk_profile: AkitaChunkProfile,

    /// Memory budget: bytes as an integer with an optional binary suffix
    /// (KiB, MiB, GiB or TiB; e.g. 32GiB), or `auto`. Requires `--backend
    /// optimized`. `auto` is read from the host after tracing: what it can
    /// still give this process (the smaller of `MemAvailable` and each cgroup
    /// v2 `memory.max` on its path less that cgroup's usage other than file
    /// cache) plus the buffers the process already holds and reserves below.
    /// A host whose limits cannot be read fails an `auto` run.
    /// The profile reserves against the budget in turn and returns an
    /// error at the first reservation that does not fit. After tracing and
    /// before PCS setup, it reserves the input, the trace output, the program
    /// and program preprocessing buffers, the public-I/O clone's request,
    /// and the optimized prover's named eager tables. Under Akita it also
    /// reserves the one-hot setup's flat public matrix before allocating it.
    /// Under Akita every budget fails for multi-chunk or field-inline setups,
    /// which the matrix check does not price. Passing does not mean the whole
    /// proof fits, and the budget does not cap process memory.
    #[clap(long, value_parser = parse_memory_budget)]
    pub memory_budget: Option<MemoryBudgetArg>,
}

/// `--memory-budget`'s value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryBudgetArg {
    Bytes(MemoryBudget),
    /// What the host can still give the process when the run reads it
    /// ([`Allocatable::read`]), beside the owners the run already holds.
    Auto,
}

/// `--memory-budget`: `auto`, or bytes, optionally scaled by a binary suffix.
fn parse_memory_budget(value: &str) -> StdResult<MemoryBudgetArg, String> {
    if value == "auto" {
        return Ok(MemoryBudgetArg::Auto);
    }
    let (digits, shift) = [("KiB", 10), ("MiB", 20), ("GiB", 30), ("TiB", 40)]
        .into_iter()
        .find_map(|(suffix, shift)| value.strip_suffix(suffix).map(|digits| (digits, shift)))
        .unwrap_or((value, 0));
    digits
        .parse::<usize>()
        .ok()
        .and_then(|count| count.checked_mul(1usize.checked_shl(shift)?))
        .map(|bytes| MemoryBudgetArg::Bytes(MemoryBudget::from_bytes(bytes)))
        .ok_or_else(|| {
            format!(
                "expected auto, or bytes with an optional KiB, MiB, GiB or TiB suffix, got {value:?}"
            )
        })
}

/// `--streaming`'s value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamingSelection {
    /// The kernel families the backend installs.
    pub families: StreamingFamilies,
    /// Whether the Akita prover setup streams its openings' ring-switch NTT
    /// operations ([`jolt_akita::AkitaProverSetup::with_streamed_ring_switch`]).
    #[cfg(feature = "akita")]
    pub ring_switch: bool,
}

fn parse_streaming_selection(value: &str) -> StdResult<StreamingSelection, String> {
    let mut selection = StreamingSelection::default();
    let families = &mut selection.families;
    for family in value.split(',') {
        match family {
            "instruction-input" => families.instruction_input = true,
            "spartan" => families.spartan = true,
            "ram" => families.ram = true,
            "registers" => families.registers = true,
            "instruction-rows" => families.instruction_rows = true,
            #[cfg(feature = "akita")]
            "ring-switch" => selection.ring_switch = true,
            _ => {
                let expected = if cfg!(feature = "akita") {
                    "instruction-input, spartan, ram, registers, instruction-rows or ring-switch"
                } else {
                    "instruction-input, spartan, ram, registers or instruction-rows"
                };
                return Err(format!("unknown family {family:?}; expected {expected}"));
            }
        }
    }
    Ok(selection)
}

impl ProfileArgs {
    fn streaming_families(&self) -> Vec<String> {
        let selection = self.streaming.unwrap_or_default();
        let mut names = Vec::new();
        if selection.families.instruction_input {
            names.push("instruction-input".to_string());
        }
        if selection.families.spartan {
            names.push("spartan".to_string());
        }
        if selection.families.ram {
            names.push("ram".to_string());
        }
        if selection.families.registers {
            names.push("registers".to_string());
        }
        if selection.families.instruction_rows {
            names.push("instruction-rows".to_string());
        }
        #[cfg(feature = "akita")]
        if selection.ring_switch {
            names.push("ring-switch".to_string());
        }
        names
    }

    fn streaming_suffix(&self) -> String {
        let names = self.streaming_families();
        if names.is_empty() {
            String::new()
        } else {
            format!("_streaming_{}", names.join("_").replace('-', "_"))
        }
    }

    #[cfg(feature = "akita")]
    fn chunk_profile_suffix(&self) -> String {
        match self.akita_chunk_profile {
            AkitaChunkProfile {
                chunks: 1,
                levels: 0,
            } => String::new(),
            profile => format!("_w{}r{}", profile.chunks, profile.levels),
        }
    }

    fn workload_name(&self) -> String {
        let name = self.name.as_str().to_string();
        #[cfg(feature = "akita")]
        let name = format!("{name}{}", self.chunk_profile_suffix());
        format!("{name}{}", self.streaming_suffix())
    }

    fn benchmark_name(&self) -> String {
        let name = format!("{}{PROTOCOL_SUFFIX}", self.name.as_str());
        #[cfg(feature = "akita")]
        let name = format!("{name}{}", self.chunk_profile_suffix());
        format!("{name}{}{}", self.streaming_suffix(), self.warmup_suffix())
    }

    fn trace_name(&self, scale: u32) -> String {
        let name = trace_name(self.name, scale, self.backend);
        #[cfg(feature = "akita")]
        let name = format!("{name}{}", self.chunk_profile_suffix());
        format!("{name}{}{}", self.streaming_suffix(), self.warmup_suffix())
    }

    fn warmup_suffix(&self) -> String {
        self.warmup.map_or_else(String::new, |warmup| {
            format!("_after_{}", warmup.as_str().replace('-', "_"))
        })
    }
}

/// `benchmark` subcommand arguments: a multi-scale sweep over the workload
/// table, one `profile` subprocess per (workload, scale) — the port of the
/// retired `scripts/jolt_benchmarks.sh` (subprocess-per-run keeps the global
/// tracing subscriber and the per-run `getrusage` peak RSS correct).
#[derive(Debug, clap::Args)]
pub struct BenchmarkArgs {
    /// Workloads to sweep (comma-separated; default: all four).
    #[clap(long, value_enum, value_delimiter = ',')]
    pub benchmarks: Option<Vec<Workload>>,

    /// Smallest log2 trace length in the sweep.
    #[clap(long, default_value_t = 18)]
    pub min_scale: u32,

    /// Largest log2 trace length in the sweep (inclusive).
    #[clap(long, default_value_t = 21)]
    pub max_scale: u32,

    /// Skip (workload, scale) pairs whose `latest_` link already exists
    /// (i.e. some run of that pair completed).
    #[clap(long)]
    pub resume: bool,

    #[clap(long, value_enum, default_value = "chrome")]
    pub format: OutputFormat,

    #[clap(long, value_enum, default_value = "reference")]
    pub backend: BackendKind,
}

/// Artifact paths of one profile run (`None` unless `--format chrome`).
#[derive(Debug, Default)]
pub struct ProfileArtifacts {
    pub trace_path: Option<PathBuf>,
    pub summary_path: Option<PathBuf>,
    pub summary: Option<ProfileSummary>,
}

/// Largest supported `--scale`: keeps `1usize << scale` (and the derived
/// Dory variable counts) far from shift overflow; 2^40 rows is already
/// orders of magnitude past any provable trace.
const MAX_SCALE: u32 = 40;

fn validate_scale(scale: u32) {
    assert!(
        (1..=MAX_SCALE).contains(&scale),
        "--scale {scale} out of range: expected a log2 trace length in 1..={MAX_SCALE}"
    );
}

/// Exclusive-run guard: `benchmark-runs/{trace_name}.lock`, created with
/// `create_new` and removed on drop. Two concurrent runs of the same
/// (workload, scale) would race on the trace/summary/CSV artifact paths and
/// corrupt them silently; failing loudly is the honest alternative for a
/// deterministic-path harness.
struct RunLock(PathBuf);

impl RunLock {
    fn acquire(trace_name: &str) -> Self {
        fs::create_dir_all("benchmark-runs").expect("create benchmark-runs directory");
        let path = PathBuf::from(format!("benchmark-runs/{trace_name}.lock"));
        match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(_) => Self(path),
            Err(e) => panic!(
                "another profile run for {trace_name} appears active ({}: {e}); \
                 if no run is alive, delete the stale lock file",
                path.display()
            ),
        }
    }
}

impl Drop for RunLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// A profile run's outcome; the errors are the ones [`run`] documents.
type ProfileResult<T> = StdResult<T, Box<dyn Error + Send + Sync>>;

/// Runs one profile invocation end to end. The bin's `main` is a thin
/// wrapper over this so the smoke test can call it in-process.
///
/// # Errors
///
/// Returns a `--memory-budget` below what its checks reserve
/// ([`ProverError::MemoryBudgetExceeded`](crate::ProverError::MemoryBudgetExceeded)),
/// a host whose limits `--memory-budget auto` cannot read
/// ([`MemoryDiscoveryError`](jolt_host::memory::MemoryDiscoveryError)),
/// a failed prove and, under Akita, a PCS setup failure, such as a budgeted
/// setup shape the matrix limit does not price.
/// With `--backend cuda` it also returns a backend that cannot be built and,
/// from the prove, a Strict decline or a device failure; the CUDA flags
/// without that backend are an error.
/// Streaming selections cannot be combined with the reference backend or
/// with a memory budget, whose reservations price only eager kernels.
///
/// # Panics
///
/// Panics on any other pipeline failure (harness semantics), if `--scale` is out
/// of range, if another run of the same (workload, scale) holds the
/// artifact lock, and if called twice in one process with a
/// subscriber-installing format (the global tracing subscriber can only be
/// set once).
pub fn run(args: &ProfileArgs) -> ProfileResult<ProfileArtifacts> {
    #[cfg(feature = "cuda")]
    if args.backend != BackendKind::Cuda
        && (args.cuda.gpus.is_some() || args.cuda.cuda_strict || args.cuda.cuda_reserve.is_some())
    {
        return Err("--gpus, --cuda-strict and --cuda-reserve require --backend cuda".into());
    }
    if args.streaming.is_some() {
        if args.memory_budget.is_some() {
            return Err("--streaming cannot be combined with --memory-budget: streaming kernels are not priced".into());
        }
        if args.backend == BackendKind::Reference {
            return Err("--streaming cannot be combined with --backend reference".into());
        }
    }
    assert!(
        args.memory_budget.is_none() || args.backend == BackendKind::Optimized,
        "--memory-budget checks the optimized prover's reservation; pass --backend optimized"
    );
    let scale = args.scale.unwrap_or_else(|| args.name.default_scale());
    validate_scale(scale);
    let trace_name = args.trace_name(scale);
    let _run_lock = RunLock::acquire(&trace_name);

    // One directory per run — benchmark-runs/{timestamp}_{trace_name}/ —
    // holding every artifact the run produces; `latest_{trace_name}` is
    // flipped to it on success (the stable path consumers read, so history
    // accumulates without breaking deterministic paths).
    let run_dir = PathBuf::from(format!(
        "benchmark-runs/{}_{trace_name}",
        chrono::Utc::now().format("%Y%m%d-%H%M%S")
    ));
    fs::create_dir_all(&run_dir).expect("create run directory");

    // Per-batch heap snapshots (allocative feature): opt in before the
    // prove so the cfg-gated hooks inside `prove()` see the prefix.
    #[cfg(feature = "allocative")]
    jolt_profiling::set_flamegraph_prefix(format!("{}/", run_dir.display()));

    let trace_path = run_dir.join("trace.json");
    let guards = match args.format {
        OutputFormat::None => None,
        OutputFormat::Default => Some(setup_tracing_with_trace_path(
            &[TracingFormat::Default],
            &trace_path,
        )),
        OutputFormat::Chrome => Some(setup_tracing_with_trace_path(
            &[TracingFormat::Chrome],
            &trace_path,
        )),
    };

    run_workload(args, scale, &run_dir)?;

    // The workload's high-water mark, sampled before the flush-time trace
    // parse/rewrite below can inflate it with tooling allocations.
    let peak = PeakMemory::sample();

    // The prover drops its session in the background, and a resident device
    // trace reports its transfer totals from that drop.
    jolt_kernels::mem::wait_for_background_work();

    // Dropping the guards flushes the chrome trace; only then can the
    // flush-time pipeline parse it.
    drop(guards);

    if args.format != OutputFormat::Chrome {
        report_stage_boundaries();
        update_latest_link(&trace_name, &run_dir);
        return Ok(ProfileArtifacts::default());
    }

    let ctx = SummaryContext {
        workload: args.workload_name(),
        scale_log2: scale,
        backend: args.backend.as_str().to_string(),
        protocol: PROTOCOL.to_string(),
        streaming_families: args.streaming_families(),
    };
    let (summary_file, summary) =
        finalize_trace(&trace_path, &ctx, peak).expect("finalize chrome trace");

    if let Some(root) = &summary.root {
        let instructions = root.instructions.map_or_else(String::new, |count| {
            format!(", {:.3}G instructions", count as f64 / 1e9)
        });
        println!(
            "modular {} (2^{scale}): root span {:.2}s, dark time {:.1}%{instructions}",
            args.name.as_str(),
            root.wall_time_ns as f64 / 1e9,
            root.dark_time_fraction * 100.0,
        );
    }
    update_latest_link(&trace_name, &run_dir);
    println!(
        "Run:     {} (-> benchmark-runs/latest_{trace_name})",
        run_dir.display()
    );
    println!("Trace:   {}", trace_path.display());
    println!("Summary: {}", summary_file.display());

    Ok(ProfileArtifacts {
        trace_path: Some(trace_path),
        summary_path: Some(summary_file),
        summary: Some(summary),
    })
}

/// Points `benchmark-runs/latest_{trace_name}` at this run's directory —
/// the stable path `jolt-eval` and the documented `jq` queries read.
/// Flipped only after the run's artifacts are complete; `jolt-eval` removes
/// the link before spawning a run, so a failed candidate can never expose a
/// previous run's artifacts.
fn update_latest_link(trace_name: &str, run_dir: &Path) {
    let link = PathBuf::from(format!("benchmark-runs/latest_{trace_name}"));
    let _ = fs::remove_file(&link);
    let target = run_dir.file_name().expect("run directory has a name");
    #[cfg(unix)]
    if let Err(e) = std::os::unix::fs::symlink(target, &link) {
        eprintln!("warning: could not update {}: {e}", link.display());
    }
    // Non-unix: no symlink; consumers fall back to globbing the newest
    // {timestamp}_{trace_name} directory (timestamps sort lexicographically).
    #[cfg(not(unix))]
    let _ = target;
}

/// Runs the multi-scale benchmark sweep: one `profile` subprocess (this same
/// executable) per (workload, scale), continuing past failures. Returns
/// `true` when every run succeeded.
///
/// Results accumulate in `benchmark-runs/modular_timings.csv`;
/// render them with `scripts/benchmark_summary.py`,
/// `scripts/plot_benchmarks.py`, and `scripts/plot_memory_usage.py`.
pub fn run_sweep(args: &BenchmarkArgs) -> bool {
    validate_scale(args.min_scale);
    validate_scale(args.max_scale);
    let workloads = args.benchmarks.clone().unwrap_or_else(|| {
        vec![
            Workload::Fibonacci,
            Workload::Sha2Chain,
            Workload::Sha3Chain,
            Workload::BTreeMap,
        ]
    });
    let exe = std::env::current_exe().expect("resolve current executable");
    let backend = args.backend.as_str();

    let mut completed = 0u32;
    let mut skipped = 0u32;
    let mut failed: Vec<String> = Vec::new();

    for scale in args.min_scale..=args.max_scale {
        println!("=== Running benchmarks at scale 2^{scale} ===");
        for &workload in &workloads {
            let name = workload.as_str();
            // A completed run flips the `latest_` link, so its presence is
            // the resume marker (dangling links read as absent).
            let latest_link = format!(
                "benchmark-runs/latest_{}",
                trace_name(workload, scale, args.backend)
            );
            if args.resume && std::path::Path::new(&latest_link).exists() {
                println!("  ⏭ Skipping {name} (found {latest_link})");
                skipped += 1;
                continue;
            }

            let scale_arg = scale.to_string();
            let command_line = format!(
                "{} profile --name {name} --scale {scale_arg} --format {} --backend {backend}",
                exe.display(),
                args.format.as_cli_str(),
            );
            let status = std::process::Command::new(&exe)
                .args([
                    "profile",
                    "--name",
                    name,
                    "--scale",
                    &scale_arg,
                    "--format",
                    args.format.as_cli_str(),
                    "--backend",
                    backend,
                ])
                .status();
            match status {
                Ok(status) if status.success() => completed += 1,
                Ok(status) => {
                    eprintln!("  ❌ FAILED ({status}): {command_line}");
                    failed.push(command_line);
                }
                Err(e) => {
                    eprintln!("  ❌ FAILED to spawn ({e}): {command_line}");
                    failed.push(command_line);
                }
            }
        }
        println!();
    }

    println!("================================================");
    println!("Benchmark sweep summary:");
    println!("  ✓ Completed: {completed}");
    if skipped > 0 {
        println!("  ⏭ Skipped: {skipped}");
    }
    if !failed.is_empty() {
        println!("  ❌ Failed: {}", failed.len());
        for command_line in &failed {
            println!("     {command_line}");
        }
    }
    println!();
    println!("Render results with:");
    println!("  python3 scripts/benchmark_summary.py --protocol {PROTOCOL} --backend {backend}");
    println!("  python3 scripts/plot_benchmarks.py --backend {backend}");
    println!("  python3 scripts/plot_memory_usage.py");

    failed.is_empty()
}

struct ProvenRun {
    duration: Duration,
    e2e_duration: Duration,
    setup_duration: Duration,
    verifier_parallel: VerificationRun,
    verifier_single_threaded: VerificationRun,
    proof_size: usize,
    padded_trace_rows: usize,
    public_output: Vec<u8>,
}

struct VerificationRun {
    duration: Duration,
    threads: usize,
}

#[derive(Clone, Copy)]
enum VerificationMode {
    Parallel,
    SingleThreaded,
}

impl VerificationRun {
    fn seconds(&self) -> f64 {
        self.duration.as_secs_f64()
    }
}

fn measure_verifier(
    mode: VerificationMode,
    threads: usize,
    verify: impl FnOnce(),
) -> VerificationRun {
    let span = match mode {
        VerificationMode::Parallel => tracing::info_span!("profile_verifier_parallel", threads),
        VerificationMode::SingleThreaded => {
            tracing::info_span!("profile_verifier_single_threaded", threads)
        }
    };
    let _guard = span.enter();
    let now = Instant::now();
    verify();
    let duration = now.elapsed();
    tracing::info!(
        wall_time_s = duration.as_secs_f64(),
        "verifier profile complete"
    );
    VerificationRun { duration, threads }
}

fn migrate_legacy_timings_csv(path: &Path) -> Result<()> {
    if !path.exists() {
        return Ok(());
    }
    let contents = fs::read_to_string(path)?;
    let Some((header, rows)) = contents.split_once('\n') else {
        return Ok(());
    };
    if header != LEGACY_TIMINGS_HEADER {
        return Ok(());
    }
    let mut migrated = String::with_capacity(contents.len() + TIMINGS_HEADER.len());
    migrated.push_str(TIMINGS_HEADER);
    migrated.push('\n');
    for row in rows.lines().filter(|row| !row.is_empty()) {
        migrated.push_str(row);
        migrated.push_str(",,,,");
        migrated.push('\n');
    }
    fs::write(path, migrated)
}

/// The budget of a run the host can still give `allocatable` bytes: those
/// bytes plus the owners the run holds when its budget checks start, since the
/// host's reading no longer includes them and the checks reserve each at this
/// size: an input buffer of `input_capacity` bytes, the trace output with its
/// trace, the program and its preprocessing. A sum past `usize` is the largest
/// budget, which no reservation exceeds.
fn automatic_budget(
    allocatable: u64,
    input_capacity: usize,
    trace: &TraceOutput,
    program: &JoltProgram,
    preprocessing: &JoltProgramPreprocessing,
) -> MemoryBudget {
    MemoryBudget::from_bytes(
        [
            usize::try_from(allocatable).unwrap_or(usize::MAX),
            input_capacity,
            trace.heap_bytes(),
            program.heap_bytes(),
            preprocessing.heap_bytes(),
        ]
        .into_iter()
        .fold(0, usize::saturating_add),
    )
}

fn reserve_profile_owners<F: JoltField>(
    mut budget: MemoryBudget,
    trace: &TraceOutput,
    program: &JoltProgram,
    preprocessing: &JoltProgramPreprocessing,
) -> StdResult<MemoryBudget, ProverError<F>> {
    // The eager check owns the trace reservation. The public-I/O clone that
    // follows PCS setup requests the device buffers' lengths, not capacities.
    let device = &trace.device;
    for bytes in [
        trace.heap_bytes() - trace.trace.heap_bytes(),
        program.heap_bytes(),
        preprocessing.heap_bytes(),
        device.inputs.len(),
        device.trusted_advice.len(),
        device.untrusted_advice.len(),
        device.outputs.len(),
    ] {
        budget = budget.reserve::<F>(bytes)?;
    }
    Ok(budget)
}

fn prove_profile_workload(
    args: &ProfileArgs,
    scale: u32,
    fixed: Option<(Instant, GuestElf, Vec<u8>)>,
) -> ProfileResult<(ProvenRun, usize)> {
    let workload = args.name;
    let backend = args.backend;
    let bench_name = workload.as_str();
    let backend_label = backend.as_str();
    let max_trace_length = 1usize << scale;
    let bench_target = (max_trace_length as f64 * SAFETY_MARGIN) as usize;
    tracing::info!("Running modular {bench_name} profile at scale 2^{scale}");
    let (e2e_start, elf, input) = if let Some((start, elf, input)) = fixed {
        (start, Some(elf), input)
    } else {
        let start = Instant::now();
        let input = args.input_file.as_ref().map_or_else(
            || workload.input(bench_target),
            |path| fs::read(path).expect("read fixed guest input"),
        );
        let elf = args
            .guest_elf
            .as_ref()
            .map(|path| GuestElf::read(path.clone()).expect("read prebuilt guest ELF"));
        (start, elf, input)
    };

    let mut program = workload.program();
    program.elf = elf;
    #[cfg(feature = "field-inline")]
    if workload.uses_field_inline() {
        program.enable_field_inline();
    }
    #[cfg(feature = "field-inline")]
    program.set_instruction_profile(RV64IMAC_JOLT_FIELD_INLINE);
    // Reuse the execution trace for sizing, memory layout, and proving. A
    // preliminary legacy trace duplicates execution and can leave large
    // allocator-retained buffers in the measured process.
    let trace_output = program
        .trace_with_backend(&mut TracerBackend::new(), &input, &[], &[])
        .expect("modular trace");
    let trace_length = trace_output.trace.proof_len();
    assert!(
        trace_length.next_power_of_two() <= max_trace_length,
        "Trace is longer than expected"
    );
    let memory_layout = trace_output.device.memory_layout.clone();
    let jolt_program = Arc::new(program.build_jolt_program().expect("build Jolt program"));
    let program_preprocessing = JoltProgramPreprocessing::new(
        jolt_program.expanded_bytecode.clone(),
        jolt_program.memory_init.clone(),
        memory_layout.clone(),
        jolt_program.entry_address,
        max_trace_length,
        program.instruction_profile(),
    )
    .expect("program preprocessing");

    assert!(!trace_output.device.panic, "benchmark guest panicked");
    let memory_budget = args
        .memory_budget
        .map(|request| -> ProfileResult<MemoryBudget> {
            let budget = match request {
                MemoryBudgetArg::Bytes(budget) => budget,
                MemoryBudgetArg::Auto => {
                    let allocatable = Allocatable::read()?;
                    let budget = automatic_budget(
                        allocatable.bytes,
                        input.capacity(),
                        &trace_output,
                        &jolt_program,
                        &program_preprocessing,
                    );
                    println!(
                        "modular {bench_name} (2^{scale}, {backend_label}): Memory budget auto: {} bytes, the host's {allocatable} plus the run's live owners",
                        budget.bytes(),
                    );
                    budget
                }
            };
            Ok(budget.reserve::<ProofField>(input.capacity())?)
        })
        .transpose()?;
    let run = prove_workload(
        &jolt_program,
        program_preprocessing,
        trace_output,
        args,
        e2e_start,
        memory_budget,
    )?;
    Ok((run, trace_length))
}

fn measurement(args: &ProfileArgs, scale: u32, run: &ProvenRun, trace_length: usize) -> Value {
    serde_json::json!({
        "workload": args.name.as_str(),
        "pcs": PROTOCOL,
        "backend": args.backend.as_str(),
        "streaming_families": args.streaming_families(),
        "scale_log2": scale,
        "e2e_s": run.e2e_duration.as_secs_f64(),
        "prove_s": run.duration.as_secs_f64(),
        "setup_s": run.setup_duration.as_secs_f64(),
        "verify_s": run.verifier_parallel.seconds(),
        "verify_single_s": run.verifier_single_threaded.seconds(),
        "proof_bytes": run.proof_size,
        "public_output": &run.public_output,
        "trace_rows": trace_length,
        "padded_trace_rows": run.padded_trace_rows,
    })
}

fn workload_fingerprint(bytes: &[u8]) -> u64 {
    let mut hash = DefaultHasher::new();
    hash.write(bytes);
    hash.finish()
}

struct WarmProvenRun {
    measured: (ProvenRun, usize),
    warmup: Value,
}

fn prove_with_warmup(
    args: &ProfileArgs,
    scale: u32,
    warmup: Workload,
) -> ProfileResult<WarmProvenRun> {
    let (Some(elf), Some(input), Some(warmup_elf), Some(warmup_input), Some(_)) = (
        &args.guest_elf,
        &args.input_file,
        &args.warmup_guest_elf,
        &args.warmup_input_file,
        &args.result_json,
    ) else {
        return Err("--warmup requires both guests' ELFs and inputs and --result-json".into());
    };
    let mut warmup_args = args.clone();
    warmup_args.name = warmup;
    warmup_args.proof_out = None;
    let warmup_start = Instant::now();
    let warmup_elf = GuestElf::read(warmup_elf.clone())?;
    let warmup_input = fs::read(warmup_input)?;
    let warmup_elf_id = workload_fingerprint(warmup_elf.bytes());
    let warmup_input_id = workload_fingerprint(&warmup_input);
    let warmup_metrics = {
        let (run, rows) = prove_profile_workload(
            &warmup_args,
            scale,
            Some((warmup_start, warmup_elf, warmup_input)),
        )?;
        measurement(&warmup_args, scale, &run, rows)
    };

    let e2e_start = Instant::now();
    let elf = GuestElf::read(elf.clone())?;
    let input = fs::read(input)?;
    if args.name == warmup || workload_fingerprint(elf.bytes()) == warmup_elf_id {
        return Err("consecutive proofs must use different workloads and guest ELFs".into());
    }
    if workload_fingerprint(&input) == warmup_input_id {
        return Err("each proof must use fresh input bytes".into());
    }
    let measured = prove_profile_workload(args, scale, Some((e2e_start, elf, input)))?;
    Ok(WarmProvenRun {
        measured,
        warmup: warmup_metrics,
    })
}

fn run_workload(args: &ProfileArgs, scale: u32, run_dir: &Path) -> ProfileResult<()> {
    // A rayon worker waiting in a nested `join` runs stolen jobs on its own
    // stack, and Metal proofs nest deeply enough to overflow the default
    // 2 MiB worker stacks. The larger stacks are reserved address space,
    // committed only as they are touched.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    if let Err(error) = ThreadPoolBuilder::new()
        .stack_size(RAYON_WORKER_STACK_BYTES)
        .thread_name(|index| format!("jolt-rayon-{index}"))
        .build_global()
    {
        tracing::warn!(%error, "the global Rayon pool was already built with default stacks");
    }

    if args.result_json.is_some() {
        assert!(args.backend.reports_result_json());
        assert_eq!(args.format, OutputFormat::None);
        assert!(args.guest_elf.is_some() && args.input_file.is_some());
    }
    let ((run, trace_length), warmup) = if let Some(warmup) = args.warmup {
        let run = prove_with_warmup(args, scale, warmup)?;
        (run.measured, Some(run.warmup))
    } else {
        (prove_profile_workload(args, scale, None)?, None)
    };
    let (duration, proof_size) = (run.duration, run.proof_size);
    let bench_name = args.name.as_str();
    let backend_label = args.backend.as_str();
    if let Some(path) = &args.result_json {
        let mut metrics = measurement(args, scale, &run, trace_length);
        if let Some(warmup) = warmup {
            metrics["warmup"] = warmup;
        }
        fs::write(
            path,
            serde_json::to_vec(&metrics).expect("encode measurement"),
        )
        .expect("write measurement");
    }

    let proving_hz = trace_length as f64 / duration.as_secs_f64();
    let padded_proving_hz = run.padded_trace_rows as f64 / duration.as_secs_f64();
    println!(
        "modular {} (2^{}, {backend_label}): Prover completed in {:.2}s ({:.1} kHz / padded {:.1} kHz)",
        bench_name,
        scale,
        duration.as_secs_f64(),
        proving_hz / 1000.0,
        padded_proving_hz / 1000.0,
    );
    println!("modular {bench_name} (2^{scale}, {backend_label}): Proof size {proof_size} bytes");
    println!(
        "modular {bench_name} (2^{scale}, {backend_label}): PCS setup {:.3}s",
        run.setup_duration.as_secs_f64(),
    );
    println!(
        "modular {bench_name} (2^{scale}, {backend_label}): Verifier {:.3}ms parallel ({} threads), {:.3}ms single-threaded",
        run.verifier_parallel.seconds() * 1e3,
        run.verifier_parallel.threads,
        run.verifier_single_threaded.seconds() * 1e3,
    );
    let peak = PeakMemory::sample();
    for (label, bytes) in [
        ("Peak RSS", peak.rss_bytes),
        ("Peak footprint", peak.footprint_bytes),
    ] {
        if let Some(bytes) = bytes {
            println!(
                "modular {bench_name} (2^{scale}, {backend_label}): {label} {}",
                format_memory_size(bytes as f64 / BYTES_PER_GIB),
            );
        }
    }

    // Keep the historical columns first; setup and verifier measurements follow.
    // With no compressed encoding, field 7 repeats the raw proof size.
    let summary_line = format!(
        "{},{},{:.2},{},{:.2},{},{},{backend_label},{:.6},{:.6},{:.6},{}\n",
        args.benchmark_name(),
        scale,
        duration.as_secs_f64(),
        run.padded_trace_rows,
        padded_proving_hz,
        proof_size,
        proof_size,
        run.setup_duration.as_secs_f64(),
        run.verifier_parallel.seconds(),
        run.verifier_single_threaded.seconds(),
        run.verifier_parallel.threads,
    );
    let individual_file = run_dir.join("timings.csv");
    if let Err(e) = fs::write(&individual_file, &summary_line) {
        eprintln!(
            "Failed to write individual result file {}: {e}",
            individual_file.display()
        );
    }
    // Header on creation: the summary/plot scripts read this by column name.
    // Cross-run by nature, so it lives at the benchmark-runs root rather
    // than inside any run directory.
    let consolidated = Path::new("benchmark-runs/modular_timings.csv");
    if let Err(e) = migrate_legacy_timings_csv(consolidated) {
        eprintln!("Failed to migrate consolidated timing CSV: {e}");
    }
    let line = if consolidated.exists() {
        summary_line
    } else {
        format!("{TIMINGS_HEADER}\n{summary_line}")
    };
    if let Err(e) = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(consolidated)
        .and_then(|mut f| f.write_all(line.as_bytes()))
    {
        eprintln!("Failed to write consolidated timing: {e}");
    }
    Ok(())
}

#[cfg(not(feature = "akita"))]
fn prove_workload(
    jolt_program: &Arc<JoltProgram>,
    program_preprocessing: JoltProgramPreprocessing,
    trace_output: TraceOutput,
    args: &ProfileArgs,
    e2e_start: Instant,
    memory_budget: Option<MemoryBudget>,
) -> ProfileResult<ProvenRun> {
    let memory_layout = program_preprocessing.memory_layout.clone();
    let max_trace_length = program_preprocessing.max_padded_trace_length;

    let config = ProverConfig::derive_from_dimensions::<DoryField>(
        trace_output.dimensions,
        &memory_layout,
        program_preprocessing.ram.min_bytecode_address,
        program_preprocessing.ram.bytecode_words.len(),
        max_trace_length,
    )
    .expect("derive config");
    if let Some(budget) = memory_budget {
        let budget = reserve_profile_owners::<DoryField>(
            budget,
            &trace_output,
            jolt_program,
            &program_preprocessing,
        )?;
        let _ = budget.check_known_eager::<DoryField>(&config, &trace_output.trace)?;
    }
    let shared_preprocessing =
        JoltSharedPreprocessing::new(program_preprocessing).expect("shared preprocessing");
    let setup_span = tracing::info_span!("profile_pcs_setup", protocol = PROTOCOL);
    let setup_guard = setup_span.enter();
    let setup_now = Instant::now();
    let prover_preprocessing =
        crate::dory::from_shared::<Curve>(shared_preprocessing).expect("Dory preprocessing");
    let setup_duration = setup_now.elapsed();
    drop(setup_guard);
    let program_preprocessing = prover_preprocessing
        .program_arc()
        .expect("full program preprocessing");
    let public_io = trace_output.device.clone();
    let witness = Arc::new(profile_witness(
        JoltVmWitnessConfig::new(
            config.trace_length.ilog2() as usize,
            config.ram_K,
            config.one_hot_config,
        ),
        JoltVmWitnessInputs::new(jolt_program, &program_preprocessing, trace_output),
    ));

    // Measured window: the full modular prove; with --warmup, also backend
    // construction before it and teardown after it. In cold mode the
    // `jolt_prover::prove` root span covers exactly this interval (`Instant`
    // is the `--format none` no-subscriber baseline).
    let warm_start = args.warmup.is_some().then(Instant::now);
    let backend = match args.backend {
        BackendKind::Reference => JoltBackend::<DoryField, DoryCurveScheme>::reference(),
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => args.cuda.backend()?.install(
            JoltBackend::<DoryField, DoryCurveScheme>::optimized()
                .with_streaming(args.streaming.unwrap_or_default().families),
        ),
        BackendKind::Optimized => JoltBackend::<DoryField, DoryCurveScheme>::optimized()
            .with_streaming(args.streaming.unwrap_or_default().families),
    };
    let now = warm_start.unwrap_or_else(Instant::now);
    let proof = crate::dory::prove::<DoryField, DoryCurveScheme, DoryVc, ProverState<Keccak>>(
        backend.with_witness(&witness),
        &prover_preprocessing,
        &config,
        None,
        &public_io,
    )?;
    if args.warmup.is_some() {
        drop(backend);
        drop(witness);
        drop(prover_preprocessing.pcs_setup);
        jolt_kernels::mem::wait_for_background_work();
    }
    let duration = now.elapsed();

    let proof_wire = bincode::serde::encode_to_vec(&proof, bincode::config::standard())
        .expect("serialize proof");
    let proof_size = proof_wire.len();
    let e2e_duration = e2e_start.elapsed();

    let parallel_threads = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let parallel_pool = ThreadPoolBuilder::new()
        .num_threads(parallel_threads)
        .thread_name(|index| format!("jolt-verify-parallel-{index}"))
        .build()
        .expect("parallel verifier pool must build");
    let single_threaded_pool = ThreadPoolBuilder::new()
        .num_threads(1)
        .thread_name(|_| "jolt-verify-single".to_string())
        .build()
        .expect("single-threaded verifier pool must build");
    let verify = || {
        jolt_verifier::verify::<DoryField, DoryCurveScheme, DoryVc, VerifierState<'_, Keccak>>(
            &prover_preprocessing.verifier,
            &public_io,
            &proof,
            None,
        )
        .expect("modular proof verifies");
    };
    let verifier_parallel = parallel_pool
        .install(|| measure_verifier(VerificationMode::Parallel, parallel_threads, verify));
    let verifier_single_threaded = single_threaded_pool
        .install(|| measure_verifier(VerificationMode::SingleThreaded, 1, verify));

    if let Some(path) = &args.proof_out {
        fs::write(path, &proof_wire)?;
    }

    Ok(ProvenRun {
        duration,
        e2e_duration,
        setup_duration,
        verifier_parallel,
        verifier_single_threaded,
        proof_size,
        padded_trace_rows: config.trace_length,
        public_output: public_io.outputs,
    })
}

#[cfg(feature = "akita")]
fn prove_workload(
    jolt_program: &Arc<JoltProgram>,
    program_preprocessing: JoltProgramPreprocessing,
    trace_output: TraceOutput,
    args: &ProfileArgs,
    e2e_start: Instant,
    memory_budget: Option<MemoryBudget>,
) -> ProfileResult<ProvenRun> {
    use crate::akita::preprocessing::AkitaVc;
    use crate::JoltProverPreprocessing;
    use jolt_akita::{AkitaScheduleArtifacts, AkitaScheme};
    use jolt_openings::{CommitmentScheme, OpeningsError};
    use jolt_transcript::{Keccak, ProverState, VerifierState};
    use jolt_verifier::{JoltVerifierPreprocessing, ProgramPreprocessing};

    #[cfg(all(feature = "metal", target_os = "macos"))]
    if args.backend == BackendKind::Metal {
        jolt_akita::enable_metal_pcs();
    }
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let cold_metal = if args.warmup.is_none() && args.backend == BackendKind::Metal {
        Some(JoltBackend::metal_for_trace(
            trace_output.trace.proof_len().next_power_of_two(),
        )?)
    } else {
        None
    };

    let memory_layout = program_preprocessing.memory_layout.clone();
    let max_trace_length = program_preprocessing.max_padded_trace_length;

    let mut config = ProverConfig::derive_from_dimensions::<AkitaField>(
        trace_output.dimensions,
        &memory_layout,
        program_preprocessing.ram.min_bytecode_address,
        program_preprocessing.ram.bytecode_words.len(),
        max_trace_length,
    )
    .expect("derive config");
    config.akita_chunk_profile = args.akita_chunk_profile;
    let budget = memory_budget
        .map(|budget| {
            reserve_profile_owners::<AkitaField>(
                budget,
                &trace_output,
                jolt_program,
                &program_preprocessing,
            )?
            .check_known_eager::<AkitaField>(&config, &trace_output.trace)
        })
        .transpose()?;
    let schedule_artifacts =
        AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
    let params = crate::akita::preprocessing::grouped_setup_params(
        &schedule_artifacts,
        &program_preprocessing,
        &config,
        false,
        false,
        &[],
    )
    .expect("Akita setup parameters");
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let bytecode_len = program_preprocessing.bytecode.code_size;
    let shared = JoltSharedPreprocessing::new(program_preprocessing).expect("shared preprocessing");
    let setup_span = tracing::info_span!("profile_pcs_setup", protocol = PROTOCOL);
    let setup_guard = setup_span.enter();
    let setup_now = Instant::now();
    let (pcs_setup, verifier_setup) = match budget {
        Some(budget) => {
            match AkitaScheme::setup_with_matrix_byte_limit(params, budget.remaining()) {
                Err(OpeningsError::SetupExceedsBudget { required, .. }) => {
                    return Err(budget
                        .reserve::<AkitaField>(required)
                        .expect_err("the matrix exceeds the remaining budget")
                        .into());
                }
                setup => setup?,
            }
        }
        None => AkitaScheme::setup(params)?,
    };
    let pcs_setup = if args.streaming.unwrap_or_default().ring_switch {
        pcs_setup.with_streamed_ring_switch()?
    } else {
        pcs_setup
    };
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let pcs_setup = if cold_metal.is_some() {
        prepare_metal_pcs(pcs_setup, &config, bytecode_len)
    } else {
        pcs_setup
    };
    let setup_duration = setup_now.elapsed();
    drop(setup_guard);
    let prover_preprocessing = JoltProverPreprocessing::<AkitaScheme, AkitaVc> {
        verifier: JoltVerifierPreprocessing::new(
            ProgramPreprocessing::Full(shared.program),
            verifier_setup,
            None,
        )
        .expect("Akita verifier preprocessing"),
        pcs_setup,
        committed_program: None,
    };
    let program_preprocessing = prover_preprocessing
        .program_arc()
        .expect("full program preprocessing");

    let public_io = trace_output.device.clone();
    let witness = profile_witness(
        JoltVmWitnessConfig::new(
            config.trace_length.ilog2() as usize,
            config.ram_K,
            config.one_hot_config,
        ),
        JoltVmWitnessInputs::new(jolt_program, &program_preprocessing, trace_output),
    );
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let mut prover_preprocessing = prover_preprocessing;
    // Measured window: the full Akita prove; with --warmup, also backend
    // construction (for Metal, with setup preparation) and teardown. In cold
    // mode the `jolt_prover::prove` root span covers exactly this interval
    // (`Instant` is the `--format none` baseline).
    let warm_start = args.warmup.is_some().then(Instant::now);
    let backend = match args.backend {
        BackendKind::Reference => JoltBackend::reference(),
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => args.cuda.backend()?.install(
            JoltBackend::optimized().with_streaming(args.streaming.unwrap_or_default().families),
        ),
        BackendKind::Optimized => {
            JoltBackend::optimized().with_streaming(args.streaming.unwrap_or_default().families)
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        BackendKind::Metal => {
            if let Some(backend) = cold_metal {
                backend
            } else {
                let backend = JoltBackend::metal_for_trace(config.trace_length)?;
                prover_preprocessing.pcs_setup =
                    prepare_metal_pcs(prover_preprocessing.pcs_setup, &config, bytecode_len);
                backend
            }
        }
    };
    let now = warm_start.unwrap_or_else(Instant::now);
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let mut retained_witness = None;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let context = if args.warmup.is_some() && args.backend == BackendKind::Metal {
        backend
            .with_witness(witness)
            .release_witness_before_opening()
    } else {
        backend.with_witness(&*retained_witness.insert(witness))
    };
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    let context = backend.with_witness(&witness);
    let proof = crate::akita::prove::<AkitaField, AkitaScheme, AkitaVc, ProverState<Keccak>>(
        context,
        &prover_preprocessing,
        &config,
        None,
        &public_io,
    )?;
    #[cfg(all(feature = "metal", target_os = "macos"))]
    let witness = retained_witness;
    if args.warmup.is_some() {
        drop(witness);
        drop(prover_preprocessing.pcs_setup);
        jolt_kernels::mem::wait_for_background_work();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        backend.wait_for_pending_metal_commands()?;
        drop(backend);
    }
    let duration = now.elapsed();

    // Akita's opening is the argument string's suffix, after the stage 1-7
    // prover messages.
    let argument_string_size = proof.narg.len();
    let proof_wire = bincode::serde::encode_to_vec(&proof, bincode::config::standard())
        .expect("serialize Akita proof");
    let proof_size = proof_wire.len();
    let e2e_duration = e2e_start.elapsed();
    tracing::info!(
        argument_string_size,
        jolt_proof_wire_size = proof_size,
        "Akita proof sizes"
    );

    let verify = || {
        jolt_verifier::verify::<AkitaField, AkitaScheme, AkitaVc, VerifierState<'_, Keccak>>(
            &prover_preprocessing.verifier,
            &public_io,
            &proof,
            None,
        )
        .expect("modular Akita proof verifies");
    };
    let parallel_threads = jolt_akita::host_parallel_verifier_threads();
    let verifier_parallel = jolt_akita::with_host_parallel_verifier_backend(|| {
        measure_verifier(VerificationMode::Parallel, parallel_threads, verify)
    });
    let verifier_single_threaded = jolt_akita::with_single_threaded_verifier_backend(|| {
        measure_verifier(VerificationMode::SingleThreaded, 1, verify)
    });

    if let Some(path) = &args.proof_out {
        fs::write(path, &proof_wire)?;
    }

    Ok(ProvenRun {
        duration,
        e2e_duration,
        setup_duration,
        verifier_parallel,
        verifier_single_threaded,
        proof_size,
        padded_trace_rows: config.trace_length,
        public_output: public_io.outputs,
    })
}

#[cfg(all(feature = "metal", target_os = "macos"))]
fn prepare_metal_pcs(
    setup: AkitaProverSetup,
    config: &ProverConfig,
    bytecode_len: usize,
) -> AkitaProverSetup {
    use jolt_akita::AkitaScheme;
    use jolt_claims::protocols::jolt::lattice::increments::FusedIncLayout;

    let setup = setup.with_resident_ntt_caches();
    AkitaScheme::predict_bounded_object_profile(
        &setup,
        FusedIncLayout::new(config.trace_length.ilog2() as usize).num_vars(),
    );
    if let Ok((shape, _, _)) = crate::akita::one_hot_trace_setup_shape(config, bytecode_len) {
        AkitaScheme::prepare_trace_commit_matrix(&setup, config.trace_length, shape.num_polys);
    }
    setup
}

fn profile_witness(config: JoltVmWitnessConfig, inputs: JoltVmWitnessInputs) -> TraceBackend {
    let witness = TraceBackend::try_new(config, inputs).expect("trace witness");
    #[cfg(feature = "field-inline")]
    let witness = witness.with_field_inline().expect("field-inline witness");
    witness
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
#[path = "profile/tests.rs"]
mod tests;

mod prepare;
pub use prepare::{prepare, PrepareArgs};
