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

/// Places the largest host allocations in a region reserved by
/// `JOLT_HOST_ARENA_GIB`; without that variable it is the system allocator.
/// `JOLT_HOST_ARENA_TOUCH=0` reserves the region without faulting it in, so
/// its pages are paid for by their first use inside a proof.
#[cfg(unix)]
#[global_allocator]
static ALLOCATOR: jolt_kernels::mem::retained::RetainedLarge =
    jolt_kernels::mem::retained::RetainedLarge;

#[derive(Parser)]
#[command(name = "jolt-prover", about = "Modular Jolt prover telemetry harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

/// Default size of the retained host region.
#[cfg(unix)]
const HOST_REGION_GIB: usize = 12;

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

#[expect(
    clippy::print_stderr,
    reason = "the CLI reports a rejected run on stderr"
)]
fn main() {
    // The retained region for the prover's largest host tables. Its pages
    // are untouched until a proof uses them and it keeps freed pages only
    // below its own peak, so it costs address space, not memory.
    // `JOLT_HOST_ARENA_GIB` sets its size (0 for none);
    // `JOLT_HOST_ARENA_TOUCH=1` faults every page in at startup.
    #[cfg(unix)]
    {
        let gib = std::env::var("JOLT_HOST_ARENA_GIB")
            .ok()
            .and_then(|value| value.parse::<usize>().ok())
            .unwrap_or(HOST_REGION_GIB);
        let touch = std::env::var("JOLT_HOST_ARENA_TOUCH").as_deref() == Ok("1");
        let _reserved = jolt_kernels::mem::retained::RetainedLarge::reserve(gib << 30, touch);
    }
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
