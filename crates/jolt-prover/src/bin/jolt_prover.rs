//! The modular prover's profile CLI (`required-features = ["profiling"]`).
//!
//! ```text
//! cargo run --release -p jolt-prover --features profiling -- \
//!     profile --name fibonacci --format chrome
//! ```
//!
//! `main` is a thin wrapper over [`jolt_prover::profile::run`] so the
//! profiling smoke test can drive the same entry point in-process.

use clap::{Parser, Subcommand};
use jolt_prover::profile::{BenchmarkArgs, PrepareArgs, ProfileArgs};
#[cfg(all(feature = "metal", target_os = "macos"))]
use mimalloc::MiMalloc;

#[derive(Parser)]
#[command(name = "jolt-prover", about = "Modular Jolt prover telemetry harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Build a guest and serialize fixed inputs without executing a proof.
    Prepare(PrepareArgs),
    /// Prove a named workload and emit the telemetry artifacts.
    Profile(ProfileArgs),
    /// Sweep workloads across scales (one `profile` subprocess per run),
    /// accumulating benchmark-runs/results/modular_timings.csv.
    Benchmark(BenchmarkArgs),
}

/// Metal builds keep freed blocks in mimalloc instead of returning them to
/// macOS so large per-stage buffers do not repeatedly incur OS zero-page faults.
#[cfg(all(feature = "metal", target_os = "macos"))]
#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

#[cfg(all(feature = "metal", target_os = "macos"))]
include!(concat!(env!("OUT_DIR"), "/mimalloc_options.rs"));

#[cfg(all(feature = "metal", target_os = "macos"))]
fn configure_metal_allocator() {
    use std::ffi::{c_int, c_long};

    extern "C" {
        fn mi_option_get(option: c_int) -> c_long;
        fn mi_option_set_default(option: c_int, value: c_long);
    }

    // SAFETY: called once at single-threaded process startup before any
    // worker threads exist; `MI_OPTION_PURGE_DELAY` and both signatures are
    // verified against the linked `mimalloc.h` in `build.rs`.
    // `mi_option_get` parses all case-insensitive and legacy mimalloc
    // environment overrides first so `mi_option_set_default` leaves any
    // user-configured value untouched.
    unsafe {
        let _ = mi_option_get(MI_OPTION_PURGE_DELAY);
        mi_option_set_default(MI_OPTION_PURGE_DELAY, -1);
    }
    jolt_kernels::mem::disable_retained_memory_purge();
}

#[expect(
    clippy::print_stderr,
    reason = "the CLI reports a rejected run on stderr"
)]
fn main() {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    configure_metal_allocator();
    let cli = Cli::parse();
    match cli.command {
        Command::Prepare(args) => jolt_prover::profile::prepare(&args),
        Command::Profile(args) => {
            if let Err(error) = jolt_prover::profile::run(&args) {
                eprintln!("error: {error}");
                std::process::exit(1);
            }
        }
        Command::Benchmark(args) => {
            if !jolt_prover::profile::run_sweep(&args) {
                std::process::exit(1);
            }
        }
    }
}
