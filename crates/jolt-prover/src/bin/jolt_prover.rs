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
use jolt_prover::profile::{BackendKind, BenchmarkArgs, PrepareArgs, ProfileArgs};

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
    if matches!(&cli.command, Command::Profile(args) if args.backend == BackendKind::Optimized) {
        join_global_pool();
    }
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

/// Makes the main thread a worker of the global pool, which it would
/// otherwise enter from outside: every short parallel pass of a stage would
/// be handed to a sleeping worker and waited for, where a worker starts on
/// it at once and shares out the rest.
///
/// A pool of one thread is left alone. Its only worker would be the main
/// thread, which runs pool jobs only while it waits inside the pool, and a
/// helper thread the proof joins could then never get its own passes run.
fn join_global_pool() {
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .filter(|&threads| threads != 0)
        .or_else(|| std::thread::available_parallelism().ok().map(usize::from));
    if threads.is_some_and(|threads| threads > 1) {
        // Fails only if the pool already exists: the proof then enters it
        // from outside as before.
        let _built = rayon::ThreadPoolBuilder::new()
            .use_current_thread()
            .build_global();
    }
}
