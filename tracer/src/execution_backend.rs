use std::mem::MaybeUninit;
use std::{path::PathBuf, sync::Arc};

use jolt_program::execution::{
    ChunkedExecutionBackend, ExecutionBackend, ExecutionDimensions, ExecutionSummary, JoltProgram,
    RamAddressBounds, TraceData, TraceError, TraceInputs, TraceOutput,
};
use jolt_program::preprocess::BytecodePreprocessing;
#[cfg(feature = "field-inline")]
use jolt_program::{execution::FieldEvent, field_inline::FieldInlineTraceData};
use jolt_riscv::{CircuitFlags, JoltTraceRow};
use rayon::prelude::*;

use common::jolt_device::JoltDevice;

use crate::emulator::cpu::AdviceTape;
use crate::emulator::decode_cache::DecodeCache;
use crate::emulator::io_gap::final_memory_image;
use crate::emulator::mmu::CodeGuard;
use crate::emulator::Emulator;
use crate::instruction::Cycle;
#[cfg(feature = "field-inline")]
use crate::instruction::RISCVCycle;
use crate::parallel::{ChunkCheckpoint, ChunkWorker, PassOne, SnapshotPool};
use crate::trace_row::cycle_to_trace_row;

#[derive(Default, Debug, Clone)]
pub struct TracerBackend {
    pub elf_path: Option<PathBuf>,
}

impl TracerBackend {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_elf_path(elf_path: PathBuf) -> Self {
        Self {
            elf_path: Some(elf_path),
        }
    }

    /// [`ExecutionBackend::trace`] with an explicit bound on the cycles the
    /// serial tracer buffers between conversions to rows. The trait method
    /// passes [`SERIAL_CHUNK_CYCLES`]; tests pass smaller bounds so that a
    /// short guest's trace spans several conversions.
    fn trace_in_chunks(
        &self,
        program: &JoltProgram,
        inputs: TraceInputs,
        chunk_cycles: usize,
    ) -> Result<TraceOutput, TraceError> {
        let bytecode = BytecodePreprocessing::preprocess(
            program.expanded_bytecode.clone(),
            program.entry_address,
            program.profile,
        )?;
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes);
        }
        let _span = tracing::info_span!("trace").entered();
        let mut emulator = crate::create_emulator(
            program.elf_bytes(),
            self.elf_path.as_ref(),
            &inputs.inputs,
            &inputs.untrusted_advice,
            &inputs.trusted_advice,
            &inputs.memory_config,
            inputs.advice_tape.map(AdviceTape::from_bytes),
        );
        let ((data, dimensions), (advice_tape, final_memory, io_gap, device)) =
            if let Some(config) = crate::parallel_config_from_env() {
                let (chunks, finished) = crate::parallel::run_two_pass_chunks(emulator, &config);
                let finished = crate::finish_emulator(finished)?;
                let chunks = std::iter::once(chunks.prefix)
                    .chain(chunks.suffix)
                    .collect();
                (collect_owned_chunks(chunks, &bytecode)?, finished)
            } else {
                let mut batches = Vec::new();
                let mut ring: [Vec<Cycle>; SERIAL_BUFFERS] = Default::default();
                // Start small. If the guest continues, finish the same chunk
                // so the first buffer stays in the rotation at full size.
                let first = chunk_cycles.min(SERIAL_PROBE_CYCLES);
                let mut ended = fill_cycles(&mut emulator, &mut ring[0], first);
                if !ended && ring[0].len() < chunk_cycles {
                    ended = fill_cycles(&mut emulator, &mut ring[0], chunk_cycles);
                }
                let mut rows = Vec::with_capacity(if ended {
                    ring[0].len()
                } else {
                    crate::trace_capacity_reserve()
                });
                // `ring[0]` is the buffer filled last. Each round converts it on
                // the pool while this thread fills `ring[1]`, the buffer whose
                // conversion lies furthest back.
                while !ring[0].is_empty() {
                    let (full, rested) = ring.split_at_mut(1);
                    let mut converted = Ok(());
                    rayon::in_place_scope(|scope| {
                        scope.spawn(|_| {
                            converted = append_rows(&mut rows, &mut batches, &full[0], &bytecode);
                        });
                        ended = ended || fill_cycles(&mut emulator, &mut rested[0], chunk_cycles);
                    });
                    converted?;
                    ring[0].clear();
                    ring.rotate_left(1);
                }
                // `TraceData::heap_bytes` counts the rows at capacity, and the
                // prover's memory budget reserves that many bytes.
                rows.shrink_to_fit();
                let finished = crate::finish_emulator(emulator)?;
                (finish_rows(rows, batches)?, finished)
            };
        Ok(TraceOutput::with_dimensions(
            dimensions,
            Arc::new(data),
            device,
            Some(final_memory_image(
                &io_gap,
                final_memory.materialized_nonzero_bytes(),
            )),
            Some(advice_tape.into_bytes()),
        ))
    }
}

impl ExecutionBackend for TracerBackend {
    type Trace = Arc<TraceData>;

    fn trace(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput, TraceError> {
        self.trace_in_chunks(program, inputs, SERIAL_CHUNK_CYCLES)
    }
}

const PARALLEL_ROW_CONVERSION_THRESHOLD: usize = 1 << 14;

/// About 18 MiB with the inline allowance and 96-byte cycles.
const SERIAL_PROBE_CYCLES: usize = 1 << 17;

/// Cycles the serial tracer buffers before their conversion to rows starts
/// (96 MiB of [`Cycle`]s). Smaller chunks start conversion sooner and
/// leave fewer rows to convert after the emulator stops.
const SERIAL_CHUNK_CYCLES: usize = 1 << 20;

/// Buffers of [`SERIAL_CHUNK_CYCLES`] cycles the serial tracer rotates through,
/// so that the rows and about 576 MiB of cycles are resident instead of the
/// whole run's cycles.
///
/// One reused buffer would hold less, but the emulator is slow to refill a
/// buffer while caches still hold it from the conversion. On an EPYC 9354P
/// (eight L3 domains, 288 MiB of cache) with huge pages behind the heap, the
/// emulator took 0.80 s for 37 million cycles when it refilled one 2^22-cycle
/// buffer after each conversion, and 0.37 s when that buffer's cache lines
/// were flushed (CLFLUSH) in between. With 4 KiB pages the one buffer still
/// beat converting the whole run at once, because fresh memory costs a page
/// fault per page; with huge pages it lost. With six buffers, four other
/// buffers are converted between a buffer's conversion and its refill.
/// At 96 MiB each, those four buffers still span 384 MiB.
const SERIAL_BUFFERS: usize = 6;

/// Fill up to the bound, completing the last instruction. Return true
/// on a step with no rows or a halt right at the boundary.
fn fill_cycles(emulator: &mut Emulator, cycles: &mut Vec<Cycle>, bound: usize) -> bool {
    // The step crossing the bound can emit a whole inline sequence
    // (up to u16::MAX rows, see stamp_inline_sequence in jolt-program).
    cycles.reserve_exact(bound + usize::from(u16::MAX) - cycles.len());
    while cycles.len() < bound {
        let buffered = cycles.len();
        crate::step_emulator(emulator, Some(cycles));
        if cycles.len() == buffered {
            return true;
        }
    }
    emulator.get_cpu().halted().is_some()
}

struct ConvertedChunk {
    bounds: RamAddressBounds,
    #[cfg(feature = "field-inline")]
    fields: Vec<FieldEvent>,
}

/// Converts `cycles` into rows appended to `rows`, whose length on entry is
/// the absolute index of the first cycle (field events record it).
fn append_rows(
    rows: &mut Vec<JoltTraceRow>,
    batches: &mut Vec<ConvertedChunk>,
    cycles: &[Cycle],
    bytecode: &BytecodePreprocessing,
) -> Result<(), TraceError> {
    let parallel = cycles.len() > PARALLEL_ROW_CONVERSION_THRESHOLD;
    let _span = tracing::info_span!(
        "trace_rows_from_cycles",
        cycles = cycles.len(),
        mode = if parallel { "parallel" } else { "serial" }
    )
    .entered();
    let start = rows.len();
    rows.reserve(cycles.len());
    let slots = &mut rows.spare_capacity_mut()[..cycles.len()];
    if parallel {
        let converted = slots
            .par_chunks_mut(PARALLEL_ROW_CONVERSION_THRESHOLD)
            .zip(cycles.par_chunks(PARALLEL_ROW_CONVERSION_THRESHOLD))
            .enumerate()
            .map(|(batch, (slots, cycles))| {
                fill_rows(
                    start + batch * PARALLEL_ROW_CONVERSION_THRESHOLD,
                    slots,
                    cycles,
                    bytecode,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        batches.extend(converted);
    } else {
        batches.push(fill_rows(start, slots, cycles, bytecode)?);
    }
    // SAFETY: successful workers initialized every slot. JoltTraceRow is Copy,
    // so partially written rows need no cleanup on error or unwinding.
    unsafe { rows.set_len(start + cycles.len()) };
    Ok(())
}

fn collect_rows(
    cycles: &[Cycle],
    bytecode: &BytecodePreprocessing,
) -> Result<(TraceData, ExecutionDimensions), TraceError> {
    let mut rows = Vec::with_capacity(cycles.len());
    let mut batches = Vec::new();
    append_rows(&mut rows, &mut batches, cycles, bytecode)?;
    finish_rows(rows, batches)
}

fn fill_rows(
    batch_start: usize,
    slots: &mut [MaybeUninit<JoltTraceRow>],
    cycles: &[Cycle],
    bytecode: &BytecodePreprocessing,
) -> Result<ConvertedChunk, TraceError> {
    #[cfg(not(feature = "field-inline"))]
    let _ = batch_start;
    let mut chunk = ConvertedChunk {
        bounds: RamAddressBounds::default(),
        #[cfg(feature = "field-inline")]
        fields: Vec::new(),
    };
    for (offset, (slot, cycle)) in slots.iter_mut().zip(cycles).enumerate() {
        #[cfg(not(feature = "field-inline"))]
        let _ = offset;
        let row = cycle_to_trace_row(cycle, bytecode)?;
        chunk.bounds.observe(row.ram_address());
        slot.write(row);
        #[cfg(feature = "field-inline")]
        if let Some(data) = cycle.field_inline_trace() {
            chunk.fields.push(FieldEvent {
                cycle: batch_start + offset,
                data,
            });
        }
    }
    Ok::<_, TraceError>(chunk)
}

fn finish_rows(
    rows: Vec<JoltTraceRow>,
    batches: Vec<ConvertedChunk>,
) -> Result<(TraceData, ExecutionDimensions), TraceError> {
    let ram_bounds = batches
        .iter()
        .fold(RamAddressBounds::default(), |bounds, batch| {
            bounds.merge(batch.bounds)
        });
    #[cfg(not(feature = "field-inline"))]
    let data = TraceData::new(rows);
    #[cfg(feature = "field-inline")]
    let data = {
        let mut fields = Vec::with_capacity(batches.iter().map(|batch| batch.fields.len()).sum());
        for batch in batches {
            fields.extend(batch.fields);
        }
        TraceData::from_parts(rows, fields)?
    };
    let dimensions = ExecutionDimensions {
        trace_length: data.proof_len(),
        ends_in_halt: data
            .proof_rows()
            .last()
            .is_some_and(|row| row.circuit_flags().get(CircuitFlags::Halt)),
        ram_bounds,
    };
    Ok((data, dimensions))
}

fn collect_owned_chunks(
    chunks: Vec<Vec<Cycle>>,
    bytecode: &BytecodePreprocessing,
) -> Result<(TraceData, ExecutionDimensions), TraceError> {
    if let [cycles] = chunks.as_slice() {
        return collect_rows(cycles, bytecode);
    }
    let len = chunks.iter().map(Vec::len).sum();
    let _span =
        tracing::info_span!("trace_rows_from_cycles", cycles = len, mode = "parallel").entered();
    let mut rows = Vec::<JoltTraceRow>::with_capacity(len);
    let mut spare = &mut rows.spare_capacity_mut()[..len];
    let mut offset = 0;
    let windows: Vec<_> = chunks
        .into_iter()
        .map(|cycles| {
            let start = offset;
            offset += cycles.len();
            let (window, rest) = core::mem::take(&mut spare).split_at_mut(cycles.len());
            spare = rest;
            (start, window, cycles)
        })
        .collect();
    let converted = windows
        .into_par_iter()
        .map(|(start, slots, cycles)| {
            slots
                .par_chunks_mut(PARALLEL_ROW_CONVERSION_THRESHOLD)
                .zip(cycles.par_chunks(PARALLEL_ROW_CONVERSION_THRESHOLD))
                .enumerate()
                .map(|(batch, (slots, cycles))| {
                    fill_rows(
                        start + batch * PARALLEL_ROW_CONVERSION_THRESHOLD,
                        slots,
                        cycles,
                        bytecode,
                    )
                })
                .collect::<Result<Vec<_>, TraceError>>()
        })
        .collect::<Result<Vec<_>, TraceError>>()?;
    // SAFETY: the disjoint output windows cover len slots; each successful batch initialized its window.
    unsafe { rows.set_len(len) };
    finish_rows(rows, converted.into_iter().flatten().collect())
}

/// A resume point for the chunked-execution contract, built on the two-pass
/// parallel machinery (PR #1717): a tick-boundary checkpoint and memory
/// image — captured together at the same boundary and shared, via `Arc`,
/// by every chunk that resumes there — plus this chunk's row window
/// relative to that boundary.
pub struct TracerChunkCheckpoint {
    boundary: Arc<ChunkCheckpoint>,
    /// Full-size flat-memory image at the same boundary (SnapshotPool
    /// layout).
    image: Arc<Vec<u64>>,
    seed: Arc<WorkerSeed>,
    skip_rows: usize,
    take_rows: usize,
}

struct WorkerSeed {
    device: Option<JoltDevice>,
    decode: DecodeCache,
    code_guard: Option<CodeGuard>,
    bytecode: BytecodePreprocessing,
}

/// Boundary checkpoints are captured at chunk-mark crossings, but at most
/// one per this many rows: each carries a full-size memory image, so denser
/// capture (e.g. a small chunk size over a long trace) would blow up
/// memory. `skip_rows` absorbs the gap; per-chunk replay cost stays bounded
/// by spacing + chunk_size + one tick's rows.
const MIN_BOUNDARY_SPACING_ROWS: usize = 1 << 16;

impl TracerBackend {
    /// [`ChunkedExecutionBackend::execute`] with an explicit boundary
    /// spacing floor. The trait method passes [`MIN_BOUNDARY_SPACING_ROWS`];
    /// tests pass a tighter floor to exercise multi-boundary selection on
    /// guests whose whole trace is shorter than the production floor.
    fn execute_chunked(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
        chunk_size: usize,
        min_boundary_spacing: usize,
    ) -> Result<ExecutionSummary<TracerChunkCheckpoint>, TraceError> {
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes);
        }
        if chunk_size == 0 {
            return Err(TraceError::Backend("chunk_size must be nonzero"));
        }

        let bytecode = BytecodePreprocessing::preprocess(
            program.expanded_bytecode.clone(),
            program.entry_address,
            program.profile,
        )?;
        let emulator = crate::create_emulator(
            program.elf_bytes(),
            self.elf_path.as_ref(),
            &inputs.inputs,
            &inputs.untrusted_advice,
            &inputs.trusted_advice,
            &inputs.memory_config,
            inputs.advice_tape.map(AdviceTape::from_bytes),
        );
        let seed = Arc::new(WorkerSeed {
            device: emulator.get_cpu().mmu.jolt_device.clone(),
            decode: emulator
                .get_cpu()
                .mmu
                .decode_cache
                .snapshot_with_empty_entries(),
            code_guard: emulator.get_cpu().mmu.code_guard.clone(),
            bytecode,
        });

        struct Boundary {
            checkpoint: Arc<ChunkCheckpoint>,
            image: Arc<Vec<u64>>,
            rows: usize,
        }

        let mut pool = SnapshotPool::new();
        let mut pass = PassOne::new(emulator);
        let capture = |pass: &PassOne, pool: &mut SnapshotPool| Boundary {
            checkpoint: Arc::new(pass.checkpoint()),
            image: Arc::new(pool.capture(&pass.emulator().get_cpu().mmu.memory.memory)),
            rows: pass.rows(),
        };

        let mut boundaries = vec![capture(&pass, &mut pool)];
        let mut next_mark = chunk_size;
        while pass.step() {
            if pass.rows() >= next_mark {
                #[expect(clippy::expect_used)]
                let last_rows = boundaries.last().expect("initial checkpoint present").rows;
                if pass.rows() - last_rows >= min_boundary_spacing {
                    boundaries.push(capture(&pass, &mut pool));
                }
                next_mark = (pass.rows() / chunk_size + 1) * chunk_size;
            }
        }
        let trace_len = pass.rows();

        let mut checkpoints = Vec::with_capacity(trace_len.div_ceil(chunk_size));
        let mut boundary_index = 0;
        for chunk in 0..trace_len.div_ceil(chunk_size) {
            let mark = chunk * chunk_size;
            while boundary_index + 1 < boundaries.len()
                && boundaries[boundary_index + 1].rows <= mark
            {
                boundary_index += 1;
            }
            let boundary = &boundaries[boundary_index];
            checkpoints.push(TracerChunkCheckpoint {
                boundary: Arc::clone(&boundary.checkpoint),
                image: Arc::clone(&boundary.image),
                seed: Arc::clone(&seed),
                skip_rows: mark - boundary.rows,
                take_rows: chunk_size.min(trace_len - mark),
            });
        }

        let (advice_tape, final_memory, io_gap, device) =
            crate::finish_emulator(pass.into_emulator())?;

        Ok(ExecutionSummary {
            checkpoints,
            trace_len,
            device,
            final_memory: Some(final_memory_image(
                &io_gap,
                final_memory.materialized_nonzero_bytes(),
            )),
            advice_tape: Some(advice_tape.into_bytes()),
        })
    }
}

impl ChunkedExecutionBackend for TracerBackend {
    type Checkpoint = TracerChunkCheckpoint;

    fn execute(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
        chunk_size: usize,
    ) -> Result<ExecutionSummary<Self::Checkpoint>, TraceError> {
        self.execute_chunked(program, inputs, chunk_size, MIN_BOUNDARY_SPACING_ROWS)
    }

    fn replay_chunk(&self, checkpoint: &Self::Checkpoint) -> Result<TraceData, TraceError> {
        let mut worker = ChunkWorker::from_seed(
            checkpoint.seed.device.clone(),
            checkpoint.seed.decode.clone(),
            checkpoint.seed.code_guard.clone(),
        );
        let _previous =
            worker.install_chunk(&checkpoint.boundary, checkpoint.image.as_ref().clone());

        let needed = checkpoint.skip_rows + checkpoint.take_rows;
        let mut cycles: Vec<Cycle> = Vec::with_capacity(needed + 64);
        while cycles.len() < needed {
            let before = cycles.len();
            worker.run_ticks(1, &mut cycles);
            if cycles.len() == before {
                // A zero-row tick (trap/WFI) before the window is complete:
                // fail instead of spinning forever. This detects stalls
                // only — a replay that diverges while still emitting rows
                // is not caught here. run_two_pass's per-chunk row-count
                // and boundary-state tripwires don't transfer to
                // row-aligned contract checkpoints (no expected tick count
                // exists for a window ending mid-tick, and no boundary
                // state is captured at arbitrary marks); count- and
                // value-level fidelity is instead enforced by the
                // chunk-composition equivalence tests (invariant 3 of
                // specs/x86-tracer-backend.md).
                return Err(TraceError::Backend(
                    "chunk replay stalled before completing its row window",
                ));
            }
        }

        collect_rows(
            &cycles[checkpoint.skip_rows..needed],
            &checkpoint.seed.bytecode,
        )
        .map(|(data, _)| data)
    }
}

#[cfg(feature = "field-inline")]
impl Cycle {
    pub fn field_inline_trace(&self) -> Option<FieldInlineTraceData> {
        let register_state = match self {
            Self::FIELD_ADD(RISCVCycle { register_state, .. })
            | Self::FIELD_SUB(RISCVCycle { register_state, .. })
            | Self::FIELD_MUL(RISCVCycle { register_state, .. })
            | Self::FIELD_INV(RISCVCycle { register_state, .. })
            | Self::FIELD_ASSERT_EQ(RISCVCycle { register_state, .. })
            | Self::FIELD_ASSERT_ZERO(RISCVCycle { register_state, .. })
            | Self::FIELD_LOAD_ACCUMULATE_FROM_REGISTER(RISCVCycle { register_state, .. })
            | Self::FIELD_LOAD_ACCUMULATE_FROM_MEMORY(RISCVCycle { register_state, .. })
            | Self::FIELD_LOAD_IMM(RISCVCycle { register_state, .. })
            | Self::FIELD_ADVICE_LIMB(RISCVCycle { register_state, .. }) => register_state,
            _ => return None,
        };
        Some(register_state.to_field_inline_trace())
    }
}

#[cfg(test)]
mod chunked_tests {
    use super::*;
    use crate::test_utils::build_muldiv_guest;
    use common::jolt_device::MemoryConfig;
    use jolt_program::execution::build_jolt_program;

    const INPUTS: [u8; 6] = [0xbd, 0xaa, 0xde, 0x5, 0x11, 0x5c];

    fn muldiv_setup() -> (JoltProgram, TraceInputs) {
        let elf = build_muldiv_guest();
        let memory_config = MemoryConfig {
            program_size: Some(elf.len() as u64),
            ..Default::default()
        };
        let program = build_jolt_program(&elf).expect("failed to build Jolt program");
        let inputs = TraceInputs::new(INPUTS.to_vec(), Vec::new(), Vec::new(), memory_config);
        (program, inputs)
    }

    #[test]
    fn eager_and_replay_reject_bytecode_mismatches() {
        let (mut program, inputs) = muldiv_setup();
        let mut backend = TracerBackend::new();
        let eager = backend
            .trace(&program, inputs.clone())
            .expect("eager trace failed");
        let executed = eager.trace.rows()[0].instruction();
        let instruction = program
            .expanded_bytecode
            .iter_mut()
            .find(|instruction| **instruction == executed)
            .expect("executed instruction in program");
        instruction.operands.imm ^= 1;
        assert!(matches!(
            backend.trace(&program, inputs.clone()),
            Err(TraceError::BytecodeInstructionMismatch { .. })
        ));
        let summary = backend
            .execute(&program, inputs, 100)
            .expect("execute failed");
        assert!(matches!(
            backend.replay_chunk(&summary.checkpoints[0]),
            Err(TraceError::BytecodeInstructionMismatch { .. })
        ));
    }

    /// Invariant 3 of `specs/x86-tracer-backend.md` for the reference backend:
    /// the concatenation of `replay_chunk` outputs equals the eager `trace()`
    /// row stream for every chunk size, including degenerate ones, regardless
    /// of replay order.
    #[test]
    fn chunked_execution_composes_to_eager_trace() {
        let (program, inputs) = muldiv_setup();
        let mut backend = TracerBackend::new();
        let eager = backend
            .trace(&program, inputs.clone())
            .expect("eager trace failed");
        let eager_rows = eager.trace.rows();
        assert!(!eager_rows.is_empty());

        // Chunk size 1 forces checkpoint marks inside multi-row expansions.
        // Spacing = chunk_size keeps boundary checkpoints dense enough to
        // exercise multi-boundary selection on a trace shorter than the
        // production floor (the floor itself is covered below).
        for chunk_size in [1usize, 100, 1 << 18, eager_rows.len() + 1] {
            let mut backend = TracerBackend::new();
            let summary = backend
                .execute_chunked(&program, inputs.clone(), chunk_size, chunk_size)
                .expect("execute failed");

            assert_eq!(
                summary.trace_len,
                eager_rows.len(),
                "chunk_size {chunk_size}"
            );
            assert_eq!(
                summary.checkpoints.len(),
                eager_rows.len().div_ceil(chunk_size),
                "chunk_size {chunk_size}"
            );
            assert_eq!(summary.device, eager.device, "chunk_size {chunk_size}");
            assert_eq!(
                summary.final_memory, eager.final_memory,
                "chunk_size {chunk_size}"
            );
            assert_eq!(
                summary.advice_tape, eager.advice_tape,
                "chunk_size {chunk_size}"
            );

            // Replay in reverse order to exercise order-independence.
            let mut replayed: Vec<Vec<JoltTraceRow>> = summary
                .checkpoints
                .iter()
                .rev()
                .map(|checkpoint| {
                    backend
                        .replay_chunk(checkpoint)
                        .expect("replay failed")
                        .rows()
                        .to_vec()
                })
                .collect();
            replayed.reverse();

            let last = replayed.len() - 1;
            for (i, rows) in replayed.iter().enumerate() {
                if i < last {
                    assert_eq!(rows.len(), chunk_size, "chunk_size {chunk_size}, chunk {i}");
                }
            }
            let concat: Vec<JoltTraceRow> = replayed.into_iter().flatten().collect();
            assert_eq!(concat.as_slice(), eager_rows, "chunk_size {chunk_size}");
        }
    }

    /// The serial tracer converts a cycle buffer to rows each time one
    /// reaches the chunk bound, and fills the next of its buffers. Every
    /// bound, from one that converts after each tick to one the whole run
    /// stays under, yields the rows, dimensions and exact-capacity row buffer
    /// of one conversion of the whole trace.
    #[test]
    fn serial_tracing_composes_across_conversion_chunks() {
        let (program, inputs) = muldiv_setup();
        let bytecode = BytecodePreprocessing::preprocess(
            program.expanded_bytecode.clone(),
            program.entry_address,
            program.profile,
        )
        .expect("bytecode preprocessing failed");
        let (_, cycles, _, _, _) = crate::trace(
            program.elf_bytes(),
            None,
            &inputs.inputs,
            &inputs.untrusted_advice,
            &inputs.trusted_advice,
            &inputs.memory_config,
            None,
        );
        let (whole, dimensions) = collect_rows(&cycles, &bytecode).expect("conversion failed");
        assert!(cycles.len() > 100);

        let backend = TracerBackend::new();
        for chunk_cycles in [1, 100, cycles.len(), cycles.len() + 1] {
            let output = backend
                .trace_in_chunks(&program, inputs.clone(), chunk_cycles)
                .expect("trace failed");
            assert_eq!(
                output.trace.rows(),
                whole.rows(),
                "chunk_cycles {chunk_cycles}"
            );
            assert_eq!(output.dimensions, dimensions, "chunk_cycles {chunk_cycles}");
            assert_eq!(
                output.trace.heap_bytes(),
                size_of_val(whole.rows()),
                "chunk_cycles {chunk_cycles}"
            );
        }
    }

    /// The public trait method applies the production spacing floor: the
    /// muldiv trace is shorter than [`MIN_BOUNDARY_SPACING_ROWS`], so every
    /// chunk resumes from the single initial checkpoint and `skip_rows`
    /// grows to nearly the whole trace for the last chunk.
    #[test]
    fn default_spacing_floor_replays_through_large_skips() {
        let (program, inputs) = muldiv_setup();
        let mut backend = TracerBackend::new();
        let eager = backend
            .trace(&program, inputs.clone())
            .expect("eager trace failed");
        let eager_rows = eager.trace.rows();

        const CHUNK_SIZE: usize = 100;
        assert!(eager_rows.len() > CHUNK_SIZE);
        assert!(
            eager_rows.len() < MIN_BOUNDARY_SPACING_ROWS,
            "muldiv trace grew past the floor; this test no longer exercises single-boundary skips"
        );

        let summary = backend
            .execute(&program, inputs, CHUNK_SIZE)
            .expect("execute failed");
        assert_eq!(summary.trace_len, eager_rows.len());

        let first = backend
            .replay_chunk(&summary.checkpoints[0])
            .expect("replay failed")
            .rows()
            .to_vec();
        assert_eq!(first.as_slice(), &eager_rows[..CHUNK_SIZE]);

        let last_mark = (summary.checkpoints.len() - 1) * CHUNK_SIZE;
        let last = backend
            .replay_chunk(summary.checkpoints.last().expect("nonempty trace"))
            .expect("replay failed")
            .rows()
            .to_vec();
        assert_eq!(last.as_slice(), &eager_rows[last_mark..]);
    }

    /// Advice-tape plumbing: a seeded tape reaches the emulator and the
    /// populated tape is captured on output, for both the eager and the
    /// chunked path (muldiv never consumes the tape, so it round-trips
    /// unchanged).
    #[test]
    fn advice_tape_seeds_and_captures() {
        let (program, inputs) = muldiv_setup();
        let seeded = vec![1u8, 2, 3, 4, 5];
        let inputs = inputs.with_advice_tape(Some(seeded.clone()));

        let mut backend = TracerBackend::new();
        let output = backend
            .trace(&program, inputs.clone())
            .expect("eager trace failed");
        assert_eq!(output.advice_tape, Some(seeded.clone()));

        let summary = backend
            .execute(&program, inputs, 100)
            .expect("execute failed");
        assert_eq!(summary.advice_tape, Some(seeded));
    }
}

#[cfg(test)]
#[cfg_attr(feature = "field-inline", expect(clippy::unwrap_used))]
mod tests {
    use super::*;
    use crate::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};
    use crate::parallel::{run_two_pass, TwoPassConfig};
    use crate::{GeneralizedLazyTraceIter, LazyTracer};
    use common::constants::RAM_START_ADDRESS;
    use common::jolt_device::MemoryConfig;
    use jolt_program::execution::{TraceError, TraceInputs};
    use jolt_riscv::{JoltInstructionKind, RamAccess, JOLT_SUCCESS_WORD};
    use std::collections::BTreeMap;

    #[cfg(feature = "field-inline")]
    use crate::{
        emulator::{cpu::Cpu, default_terminal::DefaultTerminal},
        instruction::Instruction,
    };

    /// A program of `text` words at 0x8000_0000, with inputs that size its
    /// memory to the ELF.
    fn tiny_program(text: &[u32]) -> (Vec<u8>, JoltProgram, TraceInputs) {
        let elf = build_elf64(text, &[], StrtabOrder::GnuLd);
        let program = jolt_program::build_jolt_program(&elf).expect("prepare program");
        let inputs = TraceInputs {
            memory_config: MemoryConfig {
                program_size: Some(elf.len() as u64),
                ..Default::default()
            },
            ..Default::default()
        };
        (elf, program, inputs)
    }

    #[test]
    #[expect(clippy::expect_used, reason = "test-only assertions")]
    fn tracer_backend_traces_a_guest_elf_into_jolt_rows() {
        // addi x1, x0, 1 ; addi x2, x1, 2 ; jolt.success
        let (_, program, inputs) = tiny_program(&[0x0010_0093, 0x0020_8113, JOLT_SUCCESS_WORD]);

        let mut backend = TracerBackend::new();
        let output = backend.trace(&program, inputs).expect("trace succeeds");

        let rows = output.trace.rows();
        assert_eq!(rows.len(), 3, "two ADDIs and the halt");
        assert_eq!(
            rows[2].instruction().instruction_kind,
            JoltInstructionKind::JoltSuccess
        );
        let rd = rows[0].registers().rd.expect("first ADDI writes rd");
        assert_eq!((rd.register, rd.pre_value, rd.post_value), (1, 0, 1));
        let rs1 = rows[1].registers().rs1.expect("second ADDI reads rs1");
        assert_eq!((rs1.register, rs1.value), (1, 1));
        let rd = rows[1].registers().rd.expect("second ADDI writes rd");
        assert_eq!((rd.register, rd.pre_value, rd.post_value), (2, 0, 3));

        let image = output.final_memory.expect("memory image present");
        assert!(!image.bytes.is_empty());
        assert!(!output.device.panic);
    }

    /// Every driver ends a run at its halt row, claims a panic exactly for a
    /// failure halt, and rejects a run that stops at a PC stall instead.
    #[test]
    fn jolt_runs_end_at_halts() {
        // addi x1, x0, 1, then jolt.success, ebreak, or c.ebreak and c.nop.
        for (halt, kind, is_compressed) in [
            (JOLT_SUCCESS_WORD, JoltInstructionKind::JoltSuccess, false),
            (0x0010_0073, JoltInstructionKind::JoltPanic, false),
            (0x0001_9002, JoltInstructionKind::JoltPanic, true),
        ] {
            let panics = kind == JoltInstructionKind::JoltPanic;
            let (elf, program, inputs) = tiny_program(&[0x0010_0093, halt]);
            let mut backend = TracerBackend::new();
            let eager = backend
                .trace(&program, inputs.clone())
                .expect("eager trace");
            let rows = eager.trace.rows();
            let last = rows.last().expect("nonempty trace").instruction();
            assert_eq!(
                (last.instruction_kind, last.is_compressed),
                (kind, is_compressed)
            );
            assert_eq!(eager.device.panic, panics);

            // The halt row starts the second chunk, then ends the first.
            for chunk_size in [1, 2] {
                let summary = backend
                    .execute(&program, inputs.clone(), chunk_size)
                    .expect("chunked execute");
                assert_eq!(summary.device.panic, panics);
                let replayed: Vec<JoltTraceRow> = summary
                    .checkpoints
                    .iter()
                    .flat_map(|checkpoint| {
                        backend
                            .replay_chunk(checkpoint)
                            .expect("replay")
                            .rows()
                            .to_vec()
                    })
                    .collect();
                assert_eq!(replayed, rows);
            }

            let emulator =
                crate::create_emulator(&elf, None, &[], &[], &[], &inputs.memory_config, None);
            let config = TwoPassConfig {
                workers: 2,
                chunk_rows: 1,
                capacity_rows: 64,
            };
            let (_, _, _, device) = crate::finish_emulator(run_two_pass(emulator, &config).1)
                .expect("two-pass run ends at the halt");
            assert_eq!(device.panic, panics);

            let mut lazy =
                crate::trace_lazy(&elf, None, &[], &[], &[], &inputs.memory_config, None);
            assert_eq!(lazy.by_ref().count(), rows.len());
            assert_eq!(lazy.lazy_tracer.get_jolt_device().panic, panics);
        }

        // addi x1, x0, 1, then j . or beq x0, x0, 0: a PC stall, not a halt.
        for stall in [0x0000_006f, 0x0000_0063] {
            let (elf, program, inputs) = tiny_program(&[0x0010_0093, stall]);
            let mut backend = TracerBackend::new();
            assert!(matches!(
                backend.trace(&program, inputs.clone()),
                Err(TraceError::EndedWithoutHalt { pc: 0x8000_0004 })
            ));
            assert!(matches!(
                backend.execute(&program, inputs.clone(), 1),
                Err(TraceError::EndedWithoutHalt { pc: 0x8000_0004 })
            ));
            let emulator =
                crate::create_emulator(&elf, None, &[], &[], &[], &inputs.memory_config, None);
            let config = TwoPassConfig {
                workers: 2,
                chunk_rows: 1,
                capacity_rows: 64,
            };
            assert!(matches!(
                crate::finish_emulator(run_two_pass(emulator, &config).1),
                Err(TraceError::EndedWithoutHalt { pc: 0x8000_0004 })
            ));
            // The infallible lazy iterator panics with the same error.
            let panic = std::panic::catch_unwind(|| {
                crate::trace_lazy(&elf, None, &[], &[], &[], &inputs.memory_config, None).count()
            })
            .expect_err("the lazy iterator must reject a stall");
            assert_eq!(
                panic.downcast_ref::<String>(),
                Some(&TraceError::EndedWithoutHalt { pc: 0x8000_0004 }.to_string())
            );
        }
    }

    /// The I/O gap and the heap padding are zero-initialized read/write memory
    /// under every driver. With one-row chunks and checkpoints, a store and
    /// its reload replay from different resume points, which must carry the
    /// stored values; the final image keys them by absolute address.
    #[test]
    fn padding_words_are_read_write_under_every_driver() {
        /// `ld rd, offset(x1)`.
        fn ld(rd: u32, offset: i32) -> u32 {
            (((offset as u32) & 0xfff) << 20) | (1 << 15) | (0b011 << 12) | (rd << 7) | 0x03
        }
        /// `sd` (`funct3` 3) or `sb` (`funct3` 0) `rs2, offset(x1)`.
        fn store(funct3: u32, rs2: u32, offset: i32) -> u32 {
            let imm = (offset as u32) & 0xfff;
            ((imm >> 5) << 25)
                | (rs2 << 20)
                | (1 << 15)
                | (funct3 << 12)
                | ((imm & 0x1f) << 7)
                | 0x23
        }
        /// `addi rd, x0, imm`.
        fn li(rd: u32, imm: i32) -> u32 {
            (((imm as u32) & 0xfff) << 20) | (rd << 7) | 0x13
        }

        // `io_end` is RAM_START_ADDRESS - 32 and `heap_end` RAM_START_ADDRESS
        // + 1216; the 1280 bytes from the lowest address, RAM_START_ADDRESS -
        // 64, pad to a 256-word domain ending at RAM_START_ADDRESS + 1984.
        let memory_config = MemoryConfig {
            max_input_size: 16,
            max_output_size: 16,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 0,
            heap_size: 64,
            program_size: Some(1024),
        };
        // The first and last gap words, then the first and last padding words.
        let offsets = [-32, -8, 1216, 1976];
        // `auipc x1, 0` sets x1 to RAM_START_ADDRESS. Each word is loaded,
        // stored and reloaded; then `sb` merges x2's low byte, 0xb8, into the
        // second byte of the first gap word, which is reloaded.
        let mut text = vec![0x0000_0097];
        for offset in offsets {
            text.extend([
                ld(3, offset),
                li(2, offset),
                store(3, 2, offset),
                ld(3, offset),
            ]);
        }
        text.extend([store(0, 2, -31), ld(3, -32), JOLT_SUCCESS_WORD]);
        let elf = build_elf64(&text, &[], StrtabOrder::GnuLd);
        let address = |offset: i32| RAM_START_ADDRESS.wrapping_add_signed(offset.into());
        let gap_word = 0xffff_ffff_ffff_b8e0;
        let mut expected_loads = Vec::new();
        for offset in offsets {
            expected_loads.extend([(address(offset), 0), (address(offset), offset as u64)]);
        }
        expected_loads.push((address(-32), gap_word));

        let (lazy, cycles, _, _, _) = crate::trace(&elf, None, &[], &[], &[], &memory_config, None);
        assert_eq!(lazy.collect::<Vec<_>>(), cycles);
        let (checkpoints, _) = crate::trace_checkpoints(&elf, &[], &[], &[], &memory_config, 1);
        let resumed: Vec<Cycle> = checkpoints
            .into_iter()
            .flat_map(GeneralizedLazyTraceIter::new)
            .collect();
        assert_eq!(resumed, cycles);
        let emulator = crate::create_emulator(&elf, None, &[], &[], &[], &memory_config, None);
        let config = TwoPassConfig {
            workers: 2,
            chunk_rows: 1,
            capacity_rows: 128,
        };
        assert_eq!(run_two_pass(emulator, &config).0, cycles);

        let program = jolt_program::build_jolt_program(&elf).expect("prepare program");
        let inputs = TraceInputs {
            memory_config,
            ..Default::default()
        };
        let mut backend = TracerBackend::new();
        let eager = backend.trace(&program, inputs.clone()).expect("trace");
        let rows = eager.trace.rows();
        let loads: Vec<(u64, u64)> = rows
            .iter()
            .filter(|row| row.instruction().instruction_kind == JoltInstructionKind::LD)
            .filter_map(|row| match row.ram_access() {
                RamAccess::Read(read) => Some((read.address, read.value)),
                RamAccess::Write(_) | RamAccess::NoOp => None,
            })
            .collect();
        assert_eq!(loads, expected_loads);

        let summary = backend
            .execute_chunked(&program, inputs, 1, 1)
            .expect("chunked execute");
        let replayed: Vec<JoltTraceRow> = summary
            .checkpoints
            .iter()
            .flat_map(|checkpoint| {
                backend
                    .replay_chunk(checkpoint)
                    .expect("replay")
                    .rows()
                    .to_vec()
            })
            .collect();
        assert_eq!(replayed, rows);
        assert_eq!(summary.final_memory, eager.final_memory);

        let image = eager.final_memory.expect("final memory").bytes;
        assert!(image.windows(2).all(|pair| pair[0].0 < pair[1].0));
        let image: BTreeMap<u64, u8> = image.into_iter().collect();
        let word = |address: u64| {
            u64::from_le_bytes(std::array::from_fn(|byte| {
                image.get(&(address + byte as u64)).copied().unwrap_or(0)
            }))
        };
        for (offset, value) in [
            (-32, gap_word),
            (-8, -8i64 as u64),
            (1216, 1216),
            (1976, 1976),
        ] {
            assert_eq!(word(address(offset)), value, "offset {offset}");
        }
    }

    #[test]
    fn tracer_backend_rejects_programs_without_elf_bytes() {
        let program = JoltProgram::from_elf_bytes(Vec::new());
        let mut backend = TracerBackend::with_elf_path(PathBuf::from("/nonexistent"));
        assert!(matches!(
            backend.trace(&program, TraceInputs::default()),
            Err(TraceError::MissingElfBytes)
        ));
    }
    #[cfg(feature = "field-inline")]
    use jolt_riscv::{FieldInlineOp, FIELD_INLINE_OPCODE, RV64IMAC_JOLT_FIELD_INLINE};

    #[cfg(feature = "field-inline")]
    fn field_inline_word(op: FieldInlineOp, rd: u8, rs1: u8, rs2_or_imm: u16) -> u32 {
        let base =
            u32::from(FIELD_INLINE_OPCODE) | (u32::from(rd) << 7) | (u32::from(op.funct3()) << 12);
        match op.funct7() {
            Some(funct7) => {
                base | (u32::from(rs1) << 15)
                    | (u32::from(rs2_or_imm & 0x1f) << 20)
                    | (u32::from(funct7) << 25)
            }
            None => base | (u32::from(rs2_or_imm & 0x0fff) << 20),
        }
    }

    #[cfg(feature = "field-inline")]
    #[test]
    fn parallel_collection_preserves_sparse_field_event_positions() {
        let mut cpu = Cpu::new(Box::new(DefaultTerminal::default()));
        cpu.write_register(5, 11);
        let instruction = Instruction::decode(
            field_inline_word(FieldInlineOp::LoadAccumulateFromRegister, 2, 5, 0),
            0x8000_0000,
            false,
        )
        .unwrap();
        let bytecode = BytecodePreprocessing::preprocess(
            vec![instruction.try_jolt_instruction_row().unwrap()],
            0x8000_0000,
            RV64IMAC_JOLT_FIELD_INLINE,
        )
        .unwrap();
        let positions = [
            0,
            PARALLEL_ROW_CONVERSION_THRESHOLD - 1,
            PARALLEL_ROW_CONVERSION_THRESHOLD,
            2 * PARALLEL_ROW_CONVERSION_THRESHOLD,
        ];
        let mut trace = vec![Cycle::NoOp; 2 * PARALLEL_ROW_CONVERSION_THRESHOLD + 1];
        for position in positions {
            let mut captured = Vec::new();
            instruction.trace(&mut cpu, Some(&mut captured));
            trace[position] = captured[0];
        }
        // Appended pieces: a serial one at index 0, a parallel one and a
        // serial one at later indices.
        let (head, rest) = trace.split_at(1);
        let (middle, tail) = rest.split_at(rest.len() - 1);
        let mut appended_rows = Vec::new();
        let mut appended_batches = Vec::new();
        for cycles in [head, middle, tail] {
            append_rows(&mut appended_rows, &mut appended_batches, cycles, &bytecode).unwrap();
        }
        for (data, _) in [
            collect_rows(&trace, &bytecode).unwrap(),
            collect_owned_chunks(
                trace
                    .chunks(PARALLEL_ROW_CONVERSION_THRESHOLD - 1)
                    .map(<[Cycle]>::to_vec)
                    .collect(),
                &bytecode,
            )
            .unwrap(),
            finish_rows(appended_rows, appended_batches).unwrap(),
        ] {
            assert_eq!(data.len(), trace.len());
            let event_cycles: Vec<_> = data
                .field_events()
                .iter()
                .map(|event| event.cycle)
                .collect();
            assert_eq!(event_cycles, positions);
            for (cycle, (row, captured)) in data.rows().iter().zip(&trace).enumerate() {
                if let Some(payload) = data.field_inline(cycle) {
                    assert_eq!(*payload, captured.field_inline_trace().unwrap());
                    assert_eq!(row.pc(), 1);
                } else {
                    assert_eq!(*row, JoltTraceRow::default());
                }
            }
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod conversion_tests {
    use super::*;
    use crate::instruction::{ld::LD, sd::SD, RISCVCycle};
    use jolt_riscv::{RamRead, RamWrite, RV64IMAC_JOLT};

    #[test]
    fn conversion_preserves_rows_and_reduces_bounds() {
        for length in [8, PARALLEL_ROW_CONVERSION_THRESHOLD + 1] {
            for (read, write) in [
                (0, 0),
                (0, u64::MAX),
                (u64::MAX, 0),
                (0x8000_2000, 0x8000_1000),
            ] {
                let mut cycles = vec![Cycle::NoOp; length];
                cycles[1] = Cycle::LD(RISCVCycle {
                    instruction: LD {
                        address: 0x8000_0000,
                        ..Default::default()
                    },
                    ram_access: RamRead {
                        address: read,
                        value: 0,
                    },
                    ..Default::default()
                });
                cycles[2] = Cycle::SD(RISCVCycle {
                    instruction: SD {
                        address: 0x8000_0004,
                        ..Default::default()
                    },
                    ram_access: RamWrite {
                        address: write,
                        pre_value: 0,
                        post_value: 0,
                    },
                    ..Default::default()
                });
                let instructions = cycles[1..3]
                    .iter()
                    .map(|cycle| cycle.instruction().try_jolt_instruction_row().unwrap())
                    .collect::<Vec<_>>();
                let bytecode =
                    BytecodePreprocessing::preprocess(instructions, 0x8000_0000, RV64IMAC_JOLT)
                        .unwrap();
                let owned_chunks = vec![Vec::new(), cycles[..2].to_vec(), cycles[2..].to_vec()];
                for (data, dimensions) in [
                    collect_rows(&cycles, &bytecode).unwrap(),
                    collect_owned_chunks(owned_chunks, &bytecode).unwrap(),
                ] {
                    assert_eq!(data.len(), length);
                    assert_eq!(data.rows()[1].ram_address(), read);
                    assert_eq!(data.rows()[2].ram_address(), write);
                    assert!(data.rows()[3..]
                        .iter()
                        .all(|row| *row == JoltTraceRow::default()));
                    assert_eq!(dimensions.trace_length, 3);
                    assert!(!dimensions.ends_in_halt);
                    assert_eq!(
                        dimensions.ram_bounds.min().map(|address| address.get()),
                        [read, write]
                            .into_iter()
                            .filter(|address| *address != 0)
                            .min()
                    );
                    assert_eq!(
                        dimensions.ram_bounds.max().map(|address| address.get()),
                        [read, write]
                            .into_iter()
                            .filter(|address| *address != 0)
                            .max()
                    );
                }
                let mut mismatched_bytecode = bytecode.clone();
                mismatched_bytecode.bytecode[1].operands.imm = 8;
                assert!(matches!(
                    collect_rows(&cycles, &mismatched_bytecode),
                    Err(TraceError::BytecodeInstructionMismatch { pc: 1, .. })
                ));
                assert!(matches!(
                    collect_owned_chunks(
                        cycles.chunks(2).map(<[Cycle]>::to_vec).collect(),
                        &mismatched_bytecode
                    ),
                    Err(TraceError::BytecodeInstructionMismatch { pc: 1, .. })
                ));
                let empty_bytecode =
                    BytecodePreprocessing::preprocess(Vec::new(), 0x8000_0000, RV64IMAC_JOLT)
                        .unwrap();
                assert!(matches!(
                    collect_rows(&cycles, &empty_bytecode),
                    Err(TraceError::MissingBytecodePc { .. })
                ));
            }
        }
    }
}
