#![cfg_attr(not(feature = "std"), no_std)]

#[cfg(not(feature = "std"))]
extern crate alloc;
extern crate core;

use itertools::Itertools;
use std::{path::PathBuf, vec};
use tracing::{error, info};

#[cfg(not(feature = "std"))]
use alloc::{boxed::Box, vec::Vec};

use common::{self, jolt_device::MemoryConfig};
use emulator::{cpu, default_terminal::DefaultTerminal};
use instruction::{Cycle, Instruction};
use jolt_program::execution::TraceError;
use jolt_riscv::RV64IMAC_JOLT;
use parallel::TwoPassConfig;

pub mod emulator;
pub mod execution_backend;
pub mod instruction;
mod jolt_cycle_adapter;
pub mod parallel;
pub mod trace_row;
pub mod utils;

pub use common::jolt_device::JoltDevice;
pub use cpu::{advice_tape_read, advice_tape_write, AdviceTape, HaltKind};
pub use execution_backend::TracerBackend;
pub use instruction::inline::{
    list_registered_inlines, InlineAdviceContext, InlineAdviceError, InlineRegistration,
    TracerInlineExpansionProvider,
};
pub use jolt_riscv::InlineExtension;
pub use trace_row::cycle_to_trace_row;

use crate::emulator::{
    io_gap::IoGapMemory,
    memory::{Memory, MemoryData},
    Emulator,
};

/// Initial trace capacity, in rows (`JOLT_TRACER_CAPACITY_ROWS` overrides —
/// the same knob the parallel path uses): the default covers the standard
/// 2^23-cycle proving scale without Vec regrowth (each doubling past the
/// hundreds of MB memcpys the whole trace). Reserved address space is only
/// faulted in as rows are pushed.
fn trace_capacity_reserve() -> usize {
    env_rows("JOLT_TRACER_CAPACITY_ROWS", parallel::DEFAULT_CAPACITY_ROWS)
}

fn env_rows(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|value| value.parse().ok())
        .filter(|&rows| rows > 0)
        .unwrap_or(default)
}

/// Executes a RISC-V program to completion and materializes its execution
/// trace.
///
/// Returns:
/// * `LazyTraceIterator` — an unexecuted iterator over the same program,
///   observing the pristine pre-execution state (the streaming-commitment
///   prover re-executes the program through it)
/// * `Vec<Cycle>` — the complete execution trace
/// * `Memory` — final guest RAM state (without the I/O gap)
/// * `JoltDevice` — final I/O device state
/// * `AdviceTape` — the populated advice tape
///
/// Tracing is serial by default. Setting `TRACER_PARALLEL=<workers>` opts
/// into two-pass parallel tracing (bit-identical output); see [`parallel`].
///
/// Panics if the run does not end at a halt instruction
/// ([`TraceError::EndedWithoutHalt`]).
#[tracing::instrument(skip_all)]
#[expect(
    clippy::expect_used,
    reason = "the infallible trace API panics when a run does not end at a halt; TracerBackend returns TraceError::EndedWithoutHalt"
)]
pub fn trace(
    elf_contents: &[u8],
    elf_path: Option<&PathBuf>,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    advice_tape: Option<AdviceTape>,
) -> (
    LazyTraceIterator,
    Vec<Cycle>,
    Memory,
    JoltDevice,
    AdviceTape,
) {
    let mut emulator = create_emulator(
        elf_contents,
        elf_path,
        inputs,
        untrusted_advice,
        trusted_advice,
        memory_config,
        advice_tape,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    // The returned iterator must observe the pristine pre-execution state:
    // the streaming-commitment prover re-executes the program from it.
    let lazy_trace_iter = LazyTraceIterator::new(CheckpointingTracer::new(emulator.clone()));

    let trace: Vec<Cycle> = match parallel_config_from_env() {
        Some(config) => {
            let (trace, finished) = parallel::run_two_pass(emulator, &config);
            emulator = finished;
            trace
        }
        None => {
            // Drive the emulator straight into the output vec, bypassing the
            // lazy iterator's per-cycle buffer/reverse/pop round-trip.
            // Termination matches the lazy path: stop on the first step that
            // emits no rows (after a halt or a PC stall, or a trap that
            // produced no trace); `finish_emulator` accepts only a halt.
            let mut trace: Vec<Cycle> = Vec::with_capacity(trace_capacity_reserve());
            loop {
                let rows_before = trace.len();
                step_emulator(&mut emulator, Some(&mut trace));
                if trace.len() == rows_before {
                    break;
                }
            }
            trace
        }
    };

    let (advice_tape_result, final_memory_state, _, jolt_device) =
        finish_emulator(emulator).expect("a guest run must end at a halt instruction");
    (
        lazy_trace_iter,
        trace,
        final_memory_state,
        jolt_device,
        advice_tape_result,
    )
}

/// Shared teardown for every execution path (eager [`trace`], execute-only
/// [`execute`], and the chunked fast pass). A Jolt run must end at a halt
/// instruction; a run that stopped anywhere else returns
/// [`TraceError::EndedWithoutHalt`]. Reports a panic halt (log + backtrace),
/// then extracts the advice tape, final RAM, I/O gap, and device.
pub(crate) fn finish_emulator(
    mut emulator: Emulator,
) -> Result<(AdviceTape, Memory, IoGapMemory, JoltDevice), TraceError> {
    let cpu = emulator.get_cpu();
    let Some(halt) = cpu.halted() else {
        return Err(TraceError::EndedWithoutHalt { pc: cpu.read_pc() });
    };
    if halt == HaltKind::Panic {
        report_panic_halt(&emulator);
    }

    let advice_tape = emulator.take_advice_tape();
    let jolt_device = emulator.take_jolt_device();
    let mmu = &mut emulator.get_mut_cpu().mmu;
    let final_memory = mmu.memory.memory.take_memory();
    let io_gap = std::mem::take(&mut mmu.io_gap);
    Ok((advice_tape, final_memory, io_gap, jolt_device))
}

/// Logs a run that ended at Jolt's failure halt, with the guest backtrace.
fn report_panic_halt(emulator: &Emulator) {
    error!(
        "Guest program halted at ebreak (abnormal end) after {} cycles.",
        emulator.get_cpu().trace_len
    );
    utils::panic::display_panic_backtrace(emulator);
}

/// Executes a RISC-V program to completion without materializing trace rows
/// (the emulator's execute-only path). Returns the trace row count (the
/// number of rows [`trace`] would have produced), the final `JoltDevice`,
/// and the populated advice tape.
///
/// This is the fast first-pass seam for two-pass parallel tracing: the CPU
/// state it produces is bit-identical to trace mode at every tick boundary
/// (instructions whose trace path expands a virtual sequence walk the same
/// cached sequence, just without row emission).
///
/// Termination is the same as [`trace`]: both stop at a halt, a PC stall, or
/// a tick that emits no rows (observed here as a zero `trace_len` delta), and
/// both panic unless the run stopped at a halt.
#[tracing::instrument(skip_all)]
#[expect(
    clippy::expect_used,
    reason = "the infallible execute API panics when a run does not end at a halt; TracerBackend's chunked execute returns TraceError::EndedWithoutHalt"
)]
pub fn execute(
    elf_contents: &[u8],
    elf_path: Option<&PathBuf>,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    advice_tape: Option<AdviceTape>,
) -> (usize, JoltDevice, AdviceTape) {
    let mut emulator = create_emulator(
        elf_contents,
        elf_path,
        inputs,
        untrusted_advice,
        trusted_advice,
        memory_config,
        advice_tape,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    while emulator.get_cpu().halted().is_none() && !emulator.get_cpu().has_stalled() {
        let rows = emulator.get_cpu().trace_len;
        emulator.tick(None);
        if emulator.get_cpu().trace_len == rows {
            break;
        }
    }

    let executed = emulator.get_cpu().trace_len;
    let (advice_tape_result, _, _, jolt_device) =
        finish_emulator(emulator).expect("a guest run must end at a halt instruction");
    (executed, jolt_device, advice_tape_result)
}

use crate::utils::trace_writer::{TraceBatchCollector, TraceWriter, TraceWriterConfig};

pub fn trace_to_file(
    elf_contents: &[u8],
    elf_path: Option<&PathBuf>,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    out_path: &PathBuf,
) -> (Memory, JoltDevice) {
    let config = TraceWriterConfig::default();

    let writer =
        TraceWriter::<Cycle>::new(out_path, config).expect("Failed to create trace writer");
    let mut collector = TraceBatchCollector::new(writer);
    let mut lazy = trace_lazy(
        elf_contents,
        elf_path,
        inputs,
        untrusted_advice,
        trusted_advice,
        memory_config,
        None,
    );

    for cycle in &mut lazy {
        collector.push(cycle);
    }

    let total = collector
        .finalize()
        .expect("Failed to finalize trace writer");

    info!("trace length: {total} cycles");

    let final_mem = lazy.lazy_tracer.final_memory_state.take().unwrap();
    (final_mem, lazy.lazy_tracer.get_jolt_device())
}

#[tracing::instrument(skip_all)]
pub fn trace_lazy(
    elf_contents: &[u8],
    elf_path: Option<&PathBuf>,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    advice_tape: Option<AdviceTape>,
) -> LazyTraceIterator {
    let emulator = create_emulator(
        elf_contents,
        elf_path,
        inputs,
        untrusted_advice,
        trusted_advice,
        memory_config,
        advice_tape,
    )
    .unwrap_or_else(|error| panic!("{error}"));
    LazyTraceIterator::new(CheckpointingTracer::new(emulator))
}

#[tracing::instrument(skip_all)]
pub fn trace_checkpoints(
    elf_contents: &[u8],
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    checkpoint_interval: usize,
) -> (Vec<Checkpoint>, JoltDevice) {
    let mut emulator_trace_iter =
        GeneralizedLazyTraceIter::new(CheckpointingTracer::new(setup_emulator(
            elf_contents,
            inputs,
            untrusted_advice,
            trusted_advice,
            memory_config,
        )));
    emulator_trace_iter.lazy_tracer.start_saving_checkpoints();
    let mut checkpoints = Vec::new();

    loop {
        emulator_trace_iter = emulator_trace_iter.dropping(checkpoint_interval);
        let chkpt = emulator_trace_iter.lazy_tracer.save_checkpoint();
        checkpoints.push(chkpt);
        if emulator_trace_iter.lazy_tracer.has_terminated() {
            break;
        }
    }
    (
        checkpoints,
        emulator_trace_iter.lazy_tracer.get_jolt_device(),
    )
}

/// Opt-in parallel tracing: `TRACER_PARALLEL=<workers>` (unset, 0, 1, or
/// unparsable = serial — a single worker would only re-trace what pass-1
/// already executed); `JOLT_TRACER_CHUNK_ROWS` overrides the default chunk
/// size and `JOLT_TRACER_CAPACITY_ROWS` the up-front output reservation.
pub(crate) fn parallel_config_from_env() -> Option<TwoPassConfig> {
    let workers: usize = std::env::var("TRACER_PARALLEL").ok()?.parse().ok()?;
    if workers <= 1 {
        return None;
    }
    Some(TwoPassConfig {
        workers,
        chunk_rows: env_rows("JOLT_TRACER_CHUNK_ROWS", parallel::DEFAULT_CHUNK_ROWS),
        capacity_rows: env_rows("JOLT_TRACER_CAPACITY_ROWS", parallel::DEFAULT_CAPACITY_ROWS),
    })
}

fn step_emulator(emulator: &mut Emulator, trace: Option<&mut Vec<Cycle>>) {
    let cpu = emulator.get_cpu();
    if cpu.halted().is_none() && !cpu.has_stalled() {
        emulator.tick(trace);
    }
}

#[tracing::instrument(skip_all)]
fn setup_emulator(
    elf_contents: &[u8],
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
) -> Emulator {
    create_emulator(
        elf_contents,
        None,
        inputs,
        untrusted_advice,
        trusted_advice,
        memory_config,
        None,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

#[tracing::instrument(skip_all)]
/// Sets up a ready-to-run emulator for a guest program, with access to the
/// elf-path for symbol loading and de-mangling.
///
/// Public seam for drivers that need to tick the emulator themselves
/// (mode-equivalence gates, two-pass parallel tracing).
///
/// Returns [`TraceError::MemoryLayout`] when the I/O does not fit the layout,
/// and the errors of [`Emulator::protect_code`].
///
/// # Panics
///
/// [`Emulator::setup_program`] still panics on an ELF it cannot load.
pub fn create_emulator(
    elf_contents: &[u8],
    elf_path: Option<&PathBuf>,
    inputs: &[u8],
    untrusted_advice: &[u8],
    trusted_advice: &[u8],
    memory_config: &MemoryConfig,
    advice_tape: Option<AdviceTape>,
) -> Result<Emulator, TraceError> {
    let term = DefaultTerminal::default();
    let mut emulator = Emulator::new(Box::new(term));
    if let Some(tape) = advice_tape {
        emulator.set_advice_tape(tape);
    }

    let jolt_device =
        JoltDevice::try_with_io(memory_config, inputs, trusted_advice, untrusted_advice)?;
    emulator.get_mut_cpu().get_mut_mmu().jolt_device = Some(jolt_device);
    if let Some(elf_path) = elf_path {
        emulator.set_elf_path(elf_path);
    }
    emulator.setup_program(elf_contents);
    emulator.protect_code(elf_contents)?;
    Ok(emulator)
}

pub trait LazyTracer {
    fn has_terminated(&self) -> bool;

    fn has_panicked(&self) -> bool;

    /// Returns whether the next execution of [`LazyTracer::lazy_step_cycle`] will emulate a new
    /// instruction or return the next [`Cycle`] in the last executed instruction.
    fn at_tick_boundary(&self) -> bool;

    /// Print a backtrace, assuming the program has panicked.
    fn print_panic_log(&self);

    /// Get the next [`Cycle`] in the program execution. If the program is at a tick boundary, this
    /// emulates the next instruction. Otherwise, it returns the next cycle within the last
    /// executed instruction.
    fn lazy_step_cycle(&mut self) -> Option<Cycle>;

    fn get_jolt_device(self) -> JoltDevice;
}

/// An iterator that lazily generates execution traces from a RISC-V emulator checkpoint.
///
/// This iterator produces instruction traces one at a time, executing the emulator
/// as needed rather than generating the entire trace upfront. It buffers traces
/// in `current_traces` since some instructions generate multiple trace entries.
/// When the `current_traces` buffer is exhausted, it executes another emulator tick
/// to generate more.
#[derive(Clone, Debug)]
pub struct GeneralizedLazyTraceIter<T> {
    pub lazy_tracer: T,
}

pub type LazyTraceIterator = GeneralizedLazyTraceIter<CheckpointingTracer>;

unsafe impl<T: Send> Send for GeneralizedLazyTraceIter<T> {}

impl<T: LazyTracer> Iterator for GeneralizedLazyTraceIter<T> {
    type Item = Cycle;

    fn next(&mut self) -> Option<Self::Item> {
        if self.lazy_tracer.has_terminated() {
            return None;
        }

        let res = self.lazy_tracer.lazy_step_cycle();

        if res.is_none() && self.lazy_tracer.has_panicked() {
            self.lazy_tracer.print_panic_log();
        }

        res
    }
}

impl<T> GeneralizedLazyTraceIter<T> {
    pub fn new(lazy_tracer: T) -> Self {
        Self { lazy_tracer }
    }
}

#[derive(Clone, Debug)]
pub struct Checkpoint {
    emulator_state: Emulator,
    current_traces: Vec<Cycle>,
    trace_steps_remaining: usize,
    cycle_count: usize,
}

// SAFETY: Checkpoint contains only owned data and can be safely sent between threads
unsafe impl Send for Checkpoint {}

impl Checkpoint {
    pub(crate) fn new_with_empty_memory(
        emulator_state: &Emulator,
        current_traces: &[Cycle],
        cycle_count: usize,
    ) -> Self {
        Self {
            emulator_state: emulator_state.save_state_with_empty_memory(),
            current_traces: current_traces.to_vec(),
            trace_steps_remaining: 0,
            cycle_count,
        }
    }

    pub(crate) fn set_memory_state(&mut self, data: MemoryData, cycles_remaining: usize) {
        self.trace_steps_remaining = cycles_remaining;
        self.emulator_state
            .get_mut_cpu()
            .get_mut_mmu()
            .memory
            .memory
            .data = data;
    }
}

impl LazyTracer for Checkpoint {
    fn has_terminated(&self) -> bool {
        self.trace_steps_remaining == 0
    }

    fn has_panicked(&self) -> bool {
        self.emulator_state.get_cpu().halted() == Some(HaltKind::Panic)
    }

    fn at_tick_boundary(&self) -> bool {
        self.current_traces.is_empty()
    }

    fn print_panic_log(&self) {
        report_panic_halt(&self.emulator_state);
    }

    fn lazy_step_cycle(&mut self) -> Option<Cycle> {
        if !self.current_traces.is_empty() {
            self.trace_steps_remaining -= 1;
            return self.current_traces.pop();
        }

        self.cycle_count += 1;

        step_emulator(&mut self.emulator_state, Some(&mut self.current_traces));
        if self.current_traces.is_empty() {
            None
        } else {
            self.trace_steps_remaining -= 1;
            self.current_traces.reverse();
            self.current_traces.pop()
        }
    }

    fn get_jolt_device(mut self) -> JoltDevice {
        self.emulator_state.take_jolt_device()
    }
}

/// A tracer that uses a `Vec<u64>` memory backend but additionally stores the initial value of
/// each memory access to a [`Checkpoint`], which can be saved and replayed from.
#[derive(Clone, Debug)]
pub struct CheckpointingTracer {
    emulator_state: Emulator,
    current_traces: Vec<Cycle>,
    trace_steps_since_last_checkpoint: usize,
    cycle_count: usize,
    finished: bool,
    saved_processor_state: Option<Checkpoint>,
    pub(crate) final_memory_state: Option<Memory>,
}

impl CheckpointingTracer {
    pub fn new(emulator_state: Emulator) -> Self {
        Self {
            emulator_state,
            current_traces: vec![],
            trace_steps_since_last_checkpoint: 0,
            cycle_count: 0,
            finished: false,
            saved_processor_state: None,
            final_memory_state: None,
        }
    }

    /// Start recording memory accesses so that checkpoints can be saved using
    /// [`CheckpointingTracer::save_checkpoint`].
    pub fn start_saving_checkpoints(&mut self) {
        self.saved_processor_state = Some(Checkpoint::new_with_empty_memory(
            &self.emulator_state,
            &self.current_traces,
            self.cycle_count,
        ));
        let mmu = self.emulator_state.get_mut_cpu().get_mut_mmu();
        mmu.memory.memory.data.start_saving_checkpoints();
        // Replay needs every executed instruction's text bytes present in the
        // chunk's first-touch memory image, so each interval must start with
        // an empty decode cache (a cache hit skips the recorded fetch). The
        // cache is cleared again at every save_checkpoint; within an interval
        // it works normally.
        mmu.decode_cache.clear_entries();
    }

    /// Save the recorded memory traces to a new [`Checkpoint`] and reset the hashmap to which
    /// they're recorded. The chunk of the trace that has been executed since the last call to
    /// [`CheckpointingTracer::save_checkpoint`] or
    /// [`CheckpointingTracer::start_saving_checkpoints`] can be replayed from the resulting
    /// [`Checkpoint`].
    pub fn save_checkpoint(&mut self) -> Checkpoint {
        assert!(self
            .emulator_state
            .get_cpu()
            .mmu
            .memory
            .memory
            .data
            .is_saving_checkpoints());

        let mut new_processor_state = Checkpoint::new_with_empty_memory(
            &self.emulator_state,
            &self.current_traces,
            self.cycle_count,
        );
        core::mem::swap(
            self.saved_processor_state.as_mut().unwrap(),
            &mut new_processor_state,
        );

        let mmu = self.emulator_state.get_mut_cpu().get_mut_mmu();
        let data = mmu.memory.memory.data.save_checkpoint();
        // The next interval's first-touch map must see each PC's first fetch
        // re-recorded (see start_saving_checkpoints).
        mmu.decode_cache.clear_entries();
        new_processor_state.set_memory_state(data, self.trace_steps_since_last_checkpoint);
        self.trace_steps_since_last_checkpoint = 0;

        new_processor_state
    }

    /// Take ownership of the advice tape from the emulator, replacing it with an empty one
    pub fn take_advice_tape(&mut self) -> AdviceTape {
        self.emulator_state.take_advice_tape()
    }
}

impl LazyTracer for CheckpointingTracer {
    fn has_terminated(&self) -> bool {
        self.finished
    }

    fn has_panicked(&self) -> bool {
        self.emulator_state.get_cpu().halted() == Some(HaltKind::Panic)
    }

    fn at_tick_boundary(&self) -> bool {
        self.current_traces.is_empty()
    }

    fn print_panic_log(&self) {
        report_panic_halt(&self.emulator_state);
    }

    fn lazy_step_cycle(&mut self) -> Option<Cycle> {
        if !self.current_traces.is_empty() {
            self.trace_steps_since_last_checkpoint += 1;
            return self.current_traces.pop();
        }

        self.cycle_count += 1;

        step_emulator(&mut self.emulator_state, Some(&mut self.current_traces));
        if self.current_traces.is_empty() {
            self.finished = true;
            let emulator = &mut self.emulator_state;
            let cpu = emulator.get_mut_cpu();
            // The iterator API is infallible, so a run that stopped short of
            // a halt panics here, as `trace` does.
            if cpu.halted().is_none() {
                panic!("{}", TraceError::EndedWithoutHalt { pc: cpu.read_pc() });
            }
            // When checkpoint saving is active, the caller still saves one
            // final checkpoint after termination, which snapshots the live
            // memory's capacity — clone instead of emptying it.
            let memory = &mut cpu.mmu.memory.memory;
            self.final_memory_state = Some(if memory.data.is_saving_checkpoints() {
                memory.clone()
            } else {
                memory.take_memory()
            });
            None
        } else {
            self.trace_steps_since_last_checkpoint += 1;
            self.current_traces.reverse();
            self.current_traces.pop()
        }
    }

    fn get_jolt_device(mut self) -> JoltDevice {
        self.emulator_state.take_jolt_device()
    }
}

#[tracing::instrument(skip_all)]
pub fn decode(elf: &[u8]) -> (Vec<Instruction>, Vec<(u64, u8)>, u64, u64) {
    let obj = object::File::parse(elf).unwrap();
    if matches!(&obj, object::File::Elf32(_)) {
        panic!("tracer only supports RV64 ELF inputs");
    }

    let image = jolt_program::image::decode_elf(elf, RV64IMAC_JOLT)
        .expect("jolt-program ELF64 decoding failed");
    let instructions = image
        .instructions
        .into_iter()
        .map(|instruction| {
            Instruction::try_from_source_instruction(instruction)
                .expect("jolt-program image decoder produced an unknown tracer row")
        })
        .collect();
    (
        instructions,
        image.memory_init,
        image.program_end,
        image.entry_address,
    )
}

#[cfg(test)]
pub(crate) mod test_utils {
    /// Build the muldiv guest and return the ELF bytes.
    /// Mirrors the pattern used by `jolt_host::Program::build()`.
    pub(crate) fn build_muldiv_guest() -> Vec<u8> {
        let guest = "muldiv-guest";
        let func = "muldiv";
        let target_dir = std::env::temp_dir()
            .join("jolt-guest-targets")
            .join(format!("{guest}-{func}"))
            .to_string_lossy()
            .into_owned();

        let output = std::process::Command::new("jolt")
            .args([
                "build",
                "-p",
                guest,
                "--stack-size",
                &common::constants::DEFAULT_STACK_SIZE.to_string(),
                "--heap-size",
                "32768",
                "--",
                "--release",
                "--target-dir",
                &target_dir,
                "--features",
                "guest",
            ])
            .env("JOLT_FUNC_NAME", func)
            // The riscv guest must not inherit host coverage instrumentation:
            // cargo-llvm-cov injects `-C instrument-coverage` via RUSTC_WRAPPER
            // (and older versions via RUSTFLAGS), which fails the cross-compile
            // (no profiler_builtins for the guest target).
            .env_remove("RUSTFLAGS")
            .env_remove("CARGO_ENCODED_RUSTFLAGS")
            .env_remove("LLVM_PROFILE_FILE")
            .env_remove("RUSTC_WRAPPER")
            .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER")
            .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS")
            .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES")
            .output()
            .expect("failed to run jolt CLI — install with: cargo install --path .");

        if !output.status.success() {
            panic!(
                "failed to build muldiv guest:\n{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }

        let elf_path = format!("{target_dir}/riscv64imac-unknown-none-elf/release/{guest}");
        std::fs::read(&elf_path).unwrap_or_else(|e| panic!("failed to read ELF at {elf_path}: {e}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::build_muldiv_guest;
    use common::jolt_device::{MemoryConfig, MemoryLayoutError};
    use jolt_riscv::JOLT_SUCCESS_WORD;

    fn minimal_elf() -> Vec<u8> {
        vec![
            0x7f, 0x45, 0x4c, 0x46, 0x02, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x02, 0x00, 0xf3, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x40, 0x00,
            0x38, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        ]
    }

    fn minimal_elf32() -> Vec<u8> {
        let mut elf = vec![0; 52];
        elf[0..4].copy_from_slice(b"\x7fELF");
        elf[4] = 1; // ELFCLASS32
        elf[5] = 1; // little endian
        elf[6] = 1; // current ELF version
        elf[16..18].copy_from_slice(&2u16.to_le_bytes()); // executable
        elf[18..20].copy_from_slice(&243u16.to_le_bytes()); // RISC-V
        elf[20..24].copy_from_slice(&1u32.to_le_bytes());
        elf[40..42].copy_from_slice(&52u16.to_le_bytes());
        elf[42..44].copy_from_slice(&32u16.to_le_bytes());
        elf[46..48].copy_from_slice(&40u16.to_le_bytes());
        elf
    }

    #[test]
    #[should_panic(expected = "tracer only supports RV64 ELF inputs")]
    fn decode_rejects_elf32() {
        decode(&minimal_elf32());
    }

    fn io_setup_error(
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
        memory_config: &MemoryConfig,
    ) -> MemoryLayoutError {
        match create_emulator(
            &minimal_elf(),
            None,
            inputs,
            untrusted_advice,
            trusted_advice,
            memory_config,
            None,
        ) {
            Err(TraceError::MemoryLayout(error)) => error,
            Err(error) => panic!("expected a memory layout error, got {error}"),
            Ok(_) => panic!("expected a memory layout error, got an emulator"),
        }
    }

    #[test]
    fn rejects_trusted_advice_over_max() {
        let memory_config = MemoryConfig {
            program_size: Some(1024),
            max_trusted_advice_size: 2048,
            ..Default::default()
        };
        assert_eq!(
            io_setup_error(b"[]", &[], &[0u8; 4096], &memory_config),
            MemoryLayoutError::IoTooLong {
                region: "Trusted advice",
                len: 4096,
                max: 2048,
            }
        );
    }

    #[test]
    fn rejects_input_over_max() {
        let memory_config = MemoryConfig {
            program_size: Some(1024),
            max_input_size: 64,
            ..Default::default()
        };
        assert_eq!(
            io_setup_error(&[0u8; 128], &[], &[], &memory_config),
            MemoryLayoutError::IoTooLong {
                region: "Input",
                len: 128,
                max: 64,
            }
        );
    }

    #[test]
    fn rejects_untrusted_advice_over_max() {
        let memory_config = MemoryConfig {
            program_size: Some(1024),
            max_untrusted_advice_size: 128,
            ..Default::default()
        };
        assert_eq!(
            io_setup_error(b"[]", &[0u8; 256], &[], &memory_config),
            MemoryLayoutError::IoTooLong {
                region: "Untrusted advice",
                len: 256,
                max: 128,
            }
        );
    }

    const INPUTS: [u8; 6] = [0xbd, 0xaa, 0xde, 0x5, 0x11, 0x5c];

    #[test]
    fn test_checkpoints() {
        let elf = build_muldiv_guest();
        let n = 50;
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let (_, execution_trace, _, _, _) =
            trace(&elf, None, &INPUTS, &[], &[], &memory_config, None);
        let (checkpoints, _) = trace_checkpoints(&elf, &INPUTS, &[], &[], &memory_config, n);
        assert!(
            !execution_trace.is_empty(),
            "execution trace should not be empty"
        );
        assert_eq!(checkpoints.len(), execution_trace.len().div_ceil(n));

        let trace_chunk = execution_trace
            .chunks(n)
            .map(|x| x.to_vec())
            .collect::<Vec<_>>();
        for (i, checkpoint) in checkpoints.into_iter().enumerate() {
            let ti: Vec<Cycle> = GeneralizedLazyTraceIter::new(checkpoint).collect();
            assert_eq!(trace_chunk[i], ti);
        }
    }

    use crate::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

    /// addi x1, x0, 1 ; addi x2, x1, 2 ; jolt.success
    fn tiny_guest_elf() -> Vec<u8> {
        build_elf64(
            &[0x0010_0093, 0x0020_8113, JOLT_SUCCESS_WORD],
            &[],
            StrtabOrder::GnuLd,
        )
    }

    fn tiny_guest_config(elf: &[u8]) -> MemoryConfig {
        MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        }
    }

    #[test]
    fn code_preserving_stores_agree_in_eager_lazy_and_parallel_replay() {
        // auipc x1, 0; ld x2, 0(x1); sd x2, 0(x1) (same value); jolt.success
        let words = [0x0000_0097, 0x0000_b103, 0x0020_b023, JOLT_SUCCESS_WORD];
        let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
        let config = tiny_guest_config(&elf);
        let (lazy, eager, _, _, _) = trace(&elf, None, &[], &[], &[], &config, None);
        assert_eq!(lazy.collect::<Vec<_>>(), eager);
        let emulator =
            create_emulator(&elf, None, &[], &[], &[], &config, None).expect("emulator setup");
        let (parallel, _) = parallel::run_two_pass(
            emulator,
            &TwoPassConfig {
                workers: 2,
                chunk_rows: 1,
                capacity_rows: 128,
            },
        );
        assert_eq!(parallel, eager);
    }

    #[test]
    fn replay_workers_reject_code_changes_before_a_later_restoration() {
        use crate::parallel::{ChunkCheckpoint, ChunkWorker, SnapshotPool};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        // Preserve the old code doubleword in x2, try to zero it, then restore it.
        let elf = build_elf64(
            &[
                0x0000_0097,
                0x0000_b103,
                0x0000_b023,
                0x0020_b023,
                JOLT_SUCCESS_WORD,
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        let config = tiny_guest_config(&elf);
        let mut emulator =
            create_emulator(&elf, None, &[], &[], &[], &config, None).expect("emulator setup");
        emulator.tick(None);
        emulator.tick(None);
        let checkpoint = ChunkCheckpoint::capture(&emulator);
        let mut worker = ChunkWorker::new(&emulator);
        let mut pool = SnapshotPool::new();
        let image = pool.capture(&emulator.get_cpu().mmu.memory.memory);
        worker.install_chunk(&checkpoint, image);
        assert!(catch_unwind(AssertUnwindSafe(|| worker.run_ticks(1, &mut Vec::new()))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| emulator.tick(None))).is_err());
    }

    #[test]
    fn interpreter_and_replay_reject_fetches_inside_a_decoded_instruction() {
        use crate::parallel::{ChunkCheckpoint, ChunkWorker, SnapshotPool};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        // auipc x1, 0; jalr x0, 10(x1); addi x0, x2, 0; jolt.success. The jump
        // lands on the addi's upper halfword, which decodes as c.nop.
        let elf = build_elf64(
            &[0x0000_0097, 0x00a0_8067, 0x0001_0013, JOLT_SUCCESS_WORD],
            &[],
            StrtabOrder::GnuLd,
        );
        let config = tiny_guest_config(&elf);
        let mut emulator =
            create_emulator(&elf, None, &[], &[], &[], &config, None).expect("emulator setup");
        emulator.tick(None);
        emulator.tick(None);
        let checkpoint = ChunkCheckpoint::capture(&emulator);
        let mut worker = ChunkWorker::new(&emulator);
        let mut pool = SnapshotPool::new();
        let image = pool.capture(&emulator.get_cpu().mmu.memory.memory);
        worker.install_chunk(&checkpoint, image);
        assert!(catch_unwind(AssertUnwindSafe(|| worker.run_ticks(1, &mut Vec::new()))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| emulator.tick(None))).is_err());
    }

    #[test]
    fn replay_workers_enforce_value_preservation_in_layout_regions() {
        use crate::parallel::{ChunkCheckpoint, ChunkWorker, SnapshotPool};
        use std::panic::{catch_unwind, AssertUnwindSafe};

        let elf = build_elf64(&[0x0020_b023, JOLT_SUCCESS_WORD], &[], StrtabOrder::GnuLd);
        let config = tiny_guest_config(&elf);
        for region in 0..4 {
            for changed in [false, true] {
                let mut emulator = create_emulator(&elf, None, &[], &[], &[], &config, None)
                    .expect("emulator setup");
                let layout = &emulator
                    .get_cpu()
                    .mmu
                    .jolt_device
                    .as_ref()
                    .unwrap()
                    .memory_layout;
                let address = [
                    layout.input_start,
                    layout.trusted_advice_start,
                    layout.untrusted_advice_start,
                    layout.stack_end,
                ][region];
                emulator.get_mut_cpu().x[1] = address as i64;
                emulator.get_mut_cpu().x[2] = i64::from(changed);
                let checkpoint = ChunkCheckpoint::capture(&emulator);
                let mut worker = ChunkWorker::new(&emulator);
                let mut pool = SnapshotPool::new();
                let image = pool.capture(&emulator.get_cpu().mmu.memory.memory);
                worker.install_chunk(&checkpoint, image);
                let replay =
                    catch_unwind(AssertUnwindSafe(|| worker.run_ticks(1, &mut Vec::new())));
                let interpreted = catch_unwind(AssertUnwindSafe(|| emulator.tick(None)));
                assert_eq!(replay.is_err(), changed);
                assert_eq!(interpreted.is_err(), changed);
                assert_eq!(
                    emulator
                        .get_mut_cpu()
                        .mmu
                        .load_doubleword(address)
                        .unwrap()
                        .0,
                    0
                );
            }
        }
    }

    #[test]
    fn replay_workers_accept_value_preserving_sc_on_code_and_canary() {
        use crate::parallel::{ChunkCheckpoint, ChunkWorker, SnapshotPool};

        for word in [false, true] {
            for success in [false, true] {
                let sc = if word { 0x1820_a1af } else { 0x1820_b1af };
                let lr = if word { 0x1000_a22f } else { 0x1000_b22f };
                let words = if success {
                    vec![lr, sc, JOLT_SUCCESS_WORD]
                } else {
                    vec![sc, JOLT_SUCCESS_WORD]
                };
                let elf = build_elf64(&words, &[], StrtabOrder::GnuLd);
                let config = tiny_guest_config(&elf);
                for canary in [false, true] {
                    let mut emulator = create_emulator(&elf, None, &[], &[], &[], &config, None)
                        .expect("emulator setup");
                    let address = if canary {
                        emulator
                            .get_cpu()
                            .mmu
                            .jolt_device
                            .as_ref()
                            .unwrap()
                            .memory_layout
                            .stack_end
                    } else {
                        emulator.get_cpu().read_pc()
                    };
                    let old = emulator
                        .get_mut_cpu()
                        .mmu
                        .load_doubleword(address)
                        .unwrap()
                        .0;
                    emulator.get_mut_cpu().x[1] = address as i64;
                    emulator.get_mut_cpu().x[2] = if success { old as i64 } else { 1 };
                    if success {
                        emulator.tick(None);
                    }
                    let checkpoint = ChunkCheckpoint::capture(&emulator);
                    let mut worker = ChunkWorker::new(&emulator);
                    let mut pool = SnapshotPool::new();
                    let image = pool.capture(&emulator.get_cpu().mmu.memory.memory);
                    worker.install_chunk(&checkpoint, image);
                    worker.run_ticks(1, &mut Vec::new());
                    emulator.tick(None);
                    assert_eq!(worker.cpu().x[3], i64::from(!success));
                    assert_eq!(emulator.get_cpu().x[3], i64::from(!success));
                    assert_eq!(
                        emulator
                            .get_mut_cpu()
                            .mmu
                            .load_doubleword(address)
                            .unwrap()
                            .0,
                        old
                    );
                }
            }
        }
    }

    #[test]
    fn trace_of_a_tiny_guest_captures_register_semantics_and_replays() {
        let elf = tiny_guest_elf();
        let memory_config = tiny_guest_config(&elf);
        let (lazy, cycles, final_memory, device, _) =
            trace(&elf, None, &[], &[], &[], &memory_config, None);

        assert_eq!(cycles.len(), 3, "two ADDIs and the halt");
        assert!(matches!(cycles[2], Cycle::JoltSuccess(_)));
        assert_eq!(cycles[0].rd_write(), Some((1, 0, 1)));
        assert_eq!(cycles[1].rs1_read(), Some((1, 1)));
        assert_eq!(cycles[1].rd_write(), Some((2, 0, 3)));

        assert!(!device.panic);
        assert!(device.outputs.is_empty());
        assert!(!final_memory.materialized_nonzero_bytes().is_empty());

        let replayed: Vec<Cycle> = lazy.collect();
        assert_eq!(replayed, cycles);
    }

    #[test]
    /// Execute-mode CPU state must be bit-identical to trace-mode state at
    /// every tick boundary (foundation of two-pass parallel tracing: pass-1
    /// runs execute-mode and its checkpoints seed trace-mode chunk replays).
    fn test_execute_trace_state_lockstep() {
        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let mut em_trace = setup_emulator(&elf, &INPUTS, &[], &[], &memory_config);
        let mut em_exec = setup_emulator(&elf, &INPUTS, &[], &[], &memory_config);

        let mut rows: Vec<Cycle> = Vec::new();
        let mut tick_idx: usize = 0;
        loop {
            let pc = em_trace.get_cpu().read_pc();
            assert_eq!(pc, em_exec.get_cpu().read_pc(), "pc at tick {tick_idx}");
            if em_trace.get_cpu().has_stalled() {
                break;
            }
            rows.clear();
            em_trace.tick(Some(&mut rows));
            em_exec.tick(None);
            assert!(!rows.is_empty(), "zero-row tick at {tick_idx}");
            if let Some(diff) = em_trace.get_cpu().arch_state_diff(em_exec.get_cpu()) {
                panic!("state diverged at tick {tick_idx}: {diff}");
            }
            tick_idx += 1;
        }
        assert!(tick_idx > 0, "program did not execute");
        // trace_len is row-uniform across modes (execute mode counts
        // suppressed rows).
        assert_eq!(em_trace.get_cpu().trace_len, em_exec.get_cpu().trace_len);
        assert_eq!(
            em_trace
                .get_cpu()
                .mmu
                .memory
                .memory
                .materialized_nonzero_bytes(),
            em_exec
                .get_cpu()
                .mmu
                .memory
                .memory
                .materialized_nonzero_bytes(),
            "final memory diverged"
        );
    }

    fn serial_reference(elf: &[u8], memory_config: &MemoryConfig) -> (Vec<Cycle>, Vec<usize>) {
        let mut emulator = setup_emulator(elf, &INPUTS, &[], &[], memory_config);
        let mut rows: Vec<Cycle> = Vec::new();
        let mut rows_per_tick: Vec<usize> = Vec::new();
        while !emulator.get_cpu().has_stalled() {
            let before = rows.len();
            emulator.tick(Some(&mut rows));
            if rows.len() == before {
                break;
            }
            rows_per_tick.push(rows.len() - before);
        }
        (rows, rows_per_tick)
    }

    #[test]
    fn test_chunk_capture_replay() {
        use crate::parallel::{ChunkWorker, PassOne, SnapshotPool};

        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let (all_rows, rows_per_tick) = serial_reference(&elf, &memory_config);
        let total_ticks = rows_per_tick.len();
        assert!(total_ticks > 150, "muldiv should run a few hundred ticks");
        let row_offset = |tick: usize| rows_per_tick[..tick].iter().sum::<usize>();

        let cases = [
            (0usize, 40usize),
            (7, 64),
            (100, 100),
            (total_ticks - 25, 25),
        ];
        for (n, m) in cases {
            let mut pass1 = PassOne::new(setup_emulator(&elf, &INPUTS, &[], &[], &memory_config));
            for _ in 0..n {
                assert!(pass1.step(), "pass-1 ended before tick {n}");
            }
            let checkpoint = pass1.checkpoint();
            let mut pool = SnapshotPool::new();
            let image = pool.capture(&pass1.emulator().get_cpu().mmu.memory.memory);

            let mut worker = ChunkWorker::new(pass1.emulator());
            let _previous = worker.install_chunk(&checkpoint, image);
            let mut rows: Vec<Cycle> = Vec::new();
            worker.run_ticks(m, &mut rows);

            let expected = &all_rows[row_offset(n)..row_offset(n + m)];
            assert_eq!(
                rows.as_slice(),
                expected,
                "rows differ for chunk N={n} M={m}"
            );
        }
    }

    #[test]
    fn test_chunked_replay_reconstructs_full_trace() {
        use crate::parallel::{ChunkCheckpoint, ChunkWorker, PassOne, SnapshotPool};

        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let (all_rows, rows_per_tick) = serial_reference(&elf, &memory_config);
        let total_ticks = rows_per_tick.len();

        for chunk_ticks in [1usize, 29, 97, total_ticks + 5] {
            let mut pass1 = PassOne::new(setup_emulator(&elf, &INPUTS, &[], &[], &memory_config));
            let mut pool = SnapshotPool::new();
            let mut chunks: Vec<(ChunkCheckpoint, usize)> = Vec::new();
            let mut images: Vec<Vec<u64>> = Vec::new();
            loop {
                let checkpoint = pass1.checkpoint();
                let image = pool.capture(&pass1.emulator().get_cpu().mmu.memory.memory);
                let mut ticks = 0;
                while ticks < chunk_ticks && pass1.step() {
                    ticks += 1;
                }
                if ticks > 0 {
                    chunks.push((checkpoint, ticks));
                    images.push(image);
                } else {
                    pool.put(image);
                }
                if pass1.is_done() {
                    break;
                }
            }
            assert_eq!(
                chunks.iter().map(|(_, t)| t).sum::<usize>(),
                total_ticks,
                "chunk tick counts must cover the program"
            );

            let mut worker = ChunkWorker::new(pass1.emulator());
            let mut replayed: Vec<Cycle> = Vec::new();
            // Images move into the worker, as in `run_two_pass`: a clone
            // copies, and so commits, the whole RAM backing once per chunk.
            for (idx, ((checkpoint, ticks), image)) in chunks.iter().zip(images).enumerate() {
                let previous = worker.install_chunk(checkpoint, image);
                pool.put(previous);
                worker.run_ticks(*ticks, &mut replayed);
                if let Some((next, _)) = chunks.get(idx + 1) {
                    if let Some(diff) = next.diff_vs_cpu(worker.cpu()) {
                        panic!("boundary mismatch after chunk {idx} (size {chunk_ticks}): {diff}");
                    }
                }
            }
            assert_eq!(
                replayed, all_rows,
                "replayed rows differ at chunk size {chunk_ticks}"
            );
        }
    }

    #[test]
    fn test_run_two_pass_matches_serial() {
        use crate::parallel::{run_two_pass, TwoPassConfig};

        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let (serial_rows, _) = serial_reference(&elf, &memory_config);

        // capacity_rows=100 forces the overflow fallback path on muldiv's
        // 473 rows (windowed prefix, then copy-assembled suffix).
        for (workers, chunk_rows, capacity_rows) in [
            (1usize, 64usize, 1usize << 24),
            (4, 64, 1 << 24),
            (4, 128, 1 << 24),
            (4, 1 << 21, 1 << 24),
            (4, 64, 100),
            (4, 64, 1),
        ] {
            let emulator = setup_emulator(&elf, &INPUTS, &[], &[], &memory_config);
            let (rows, finished) = run_two_pass(
                emulator,
                &TwoPassConfig {
                    workers,
                    chunk_rows,
                    capacity_rows,
                },
            );
            assert_eq!(
                rows, serial_rows,
                "two-pass rows differ (workers={workers}, chunk_rows={chunk_rows}, capacity_rows={capacity_rows})"
            );
            assert_eq!(finished.get_cpu().trace_len, serial_rows.len());
        }
    }

    /// Replay workers must apply a chunk's advice-tape appends: every
    /// chunk-boundary state check compares the worker's tape with pass-1's.
    #[test]
    fn test_run_two_pass_replays_advice_writes() {
        use crate::parallel::{run_two_pass, TwoPassConfig};

        // a0 = JOLT_ADVICE_WRITE_CALL_ID (lui + addi), a1 = auipc's own pc,
        // a2 = 4, VirtualHostIO, j . — appends the auipc word, never reads.
        let elf = build_elf64(
            &[
                0x00ad_c537,
                0xabe5_0513,
                0x0000_0597,
                0x0040_0613,
                0x0000_205b,
                0x0000_006f,
            ],
            &[],
            StrtabOrder::GnuLd,
        );
        let memory_config = tiny_guest_config(&elf);
        let (serial_rows, _) = serial_reference(&elf, &memory_config);

        // One tick per chunk: the write's chunk ends mid-trace and every later
        // chunk starts from the appended bytes.
        let (rows, mut finished) = run_two_pass(
            setup_emulator(&elf, &INPUTS, &[], &[], &memory_config),
            &TwoPassConfig {
                workers: 2,
                chunk_rows: 1,
                capacity_rows: 1 << 24,
            },
        );
        assert_eq!(rows, serial_rows);
        assert_eq!(
            finished.take_advice_tape().into_bytes(),
            0x0000_0597u32.to_le_bytes()
        );
    }

    #[test]
    /// A replay divergence must fail the trace call promptly and loudly.
    /// Regression test for the all-workers-dead hang: with a systematic
    /// row-count divergence (fault-injected), every worker panics on its
    /// first chunk; a blocking `send` on the full job queue would then hang
    /// pass-1 forever instead of propagating the panic.
    fn test_worker_divergence_panics_instead_of_hanging() {
        use crate::parallel::{run_two_pass, TwoPassConfig, TEST_CORRUPT_ROW_COUNTS};
        use std::sync::atomic::Ordering;
        use std::sync::mpsc;
        use std::time::Duration;

        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let emulator = setup_emulator(&elf, &INPUTS, &[], &[], &memory_config);
        TEST_CORRUPT_ROW_COUNTS.store(true, Ordering::Relaxed);

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_two_pass(
                    emulator,
                    &TwoPassConfig {
                        workers: 1,
                        chunk_rows: 64,
                        capacity_rows: 1 << 24,
                    },
                )
            }));
            let _ = done_tx.send(result.is_err());
        });

        match done_rx.recv_timeout(Duration::from_secs(60)) {
            Ok(panicked) => assert!(panicked, "a corrupted chunk row count must panic the trace"),
            Err(_) => {
                panic!("two-pass trace hung on worker divergence instead of panicking")
            }
        }
    }

    /// A count-preserving replay divergence must trip the boundary-state
    /// verification. Fault injection corrupts one worker register after
    /// replay (row counts stay equal), so only the boundary check can catch
    /// it; without it the trace would be assembled silently.
    fn boundary_divergence_panics(workers: usize) {
        use crate::parallel::{run_two_pass, TwoPassConfig, TEST_CORRUPT_BOUNDARY_STATE};
        use std::sync::atomic::Ordering;
        use std::sync::mpsc;
        use std::time::Duration;

        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let emulator = setup_emulator(&elf, &INPUTS, &[], &[], &memory_config);
        TEST_CORRUPT_BOUNDARY_STATE.store(true, Ordering::Relaxed);

        let (done_tx, done_rx) = mpsc::channel();
        std::thread::spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                run_two_pass(
                    emulator,
                    &TwoPassConfig {
                        workers,
                        chunk_rows: 64,
                        capacity_rows: 1 << 24,
                    },
                )
            }));
            let _ = done_tx.send(result.is_err());
        });

        match done_rx.recv_timeout(Duration::from_secs(60)) {
            Ok(panicked) => assert!(
                panicked,
                "a count-preserving state divergence must panic the trace"
            ),
            Err(_) => {
                panic!("two-pass trace hung on boundary divergence instead of panicking")
            }
        }
    }

    #[test]
    fn test_boundary_divergence_panics() {
        boundary_divergence_panics(1);
    }

    /// Multi-worker variant: the first tripped worker panics while its
    /// siblings may be blocked awaiting end boundaries pass-1 will never
    /// publish (its own boundary assert fires first) — the interleaving that
    /// hangs without the pass-1-side panic guard and the polling wait.
    #[test]
    fn test_boundary_divergence_panics_multiworker() {
        boundary_divergence_panics(4);
    }
}
