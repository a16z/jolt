mod compile;
#[doc(hidden)]
pub mod harness;
mod helpers;
mod memory;
mod seed;
mod state;

use std::sync::Arc;

use common::jolt_device::JoltDevice;
use jolt_program::execution::{
    ChunkedExecutionBackend, ExecutionBackend, ExecutionDimensions, ExecutionSummary, JoltProgram,
    MemoryImage, TraceData, TraceError, TraceInputs, TraceOutput,
};
use jolt_program::preprocess::BytecodePCMapper;
use jolt_riscv::{
    CircuitFlags, JoltInstructionKind, JoltInstructionRow, JoltTraceRow, RamAccess, RamRead,
    RamWrite, RegisterRead, RegisterState, RegisterWrite,
};
use tracer::emulator::io_gap::{final_memory_image, IoGapMemory};

use compile::CompiledProgram;
use memory::MemoryPlane;
use seed::Replay;
use state::{ExitReason, GuestState, HostContext, MachineExit, Observation};

/// AOT x86-64 transpiling execution backend.
///
/// Compiles a [`JoltProgram`]'s expanded bytecode to native code on first use
/// and caches the artifact keyed by the program's identity, so repeated
/// traces and chunk replays reuse it. Retains the last eager trace to recycle
/// its allocation on the next call when no other owner still needs it.
/// Drop the backend to release the cached storage.
pub struct X86TracerBackend {
    cache: Option<CachedProgram>,
    previous: Option<Arc<TraceData>>,
    /// Minimum target spacing between checkpoint snapshots in [`Self::execute`]
    /// (each carries a memory image; `skip_rows` covers the gap to the
    /// chunk mark). Production default is [`MIN_SPACING_ROWS`]; tests lower it
    /// to force the pause/resume machinery on small guests.
    min_checkpoint_spacing_rows: usize,
}

const MIN_SPACING_ROWS: usize = 1 << 16;

impl Default for X86TracerBackend {
    fn default() -> Self {
        Self {
            cache: None,
            previous: None,
            min_checkpoint_spacing_rows: MIN_SPACING_ROWS,
        }
    }
}

struct CachedProgram {
    fingerprint: u64,
    compiled: Arc<CompiledProgram>,
}

impl CachedProgram {
    /// Cheap, stable identity for the compile cache.
    ///
    /// The compiled artifact is a function of the expanded bytecode, which
    /// `build_jolt_program*` derives deterministically from the ELF, the
    /// instruction profile, and the linked inline registry (fixed at link
    /// time). Hashing millions of rows per trace call would cost more than
    /// the compile it saves, so the key is FNV-1a over the ELF bytes plus the
    /// profile and two cheap bytecode guards (length, entry) that also
    /// separate hand-assembled `from_parts` programs sharing an ELF.
    fn fingerprint(program: &JoltProgram) -> u64 {
        let mut hash = Self::fnv_extend(0xcbf2_9ce4_8422_2325, program.elf_bytes());
        // Domain-separated so source and inline extension lists cannot alias.
        for &extension in program.profile.source_extensions {
            hash = Self::fnv_extend(hash, &[b'S', extension as u8]);
        }
        for &extension in program.profile.inline_extensions {
            hash = Self::fnv_extend(hash, &[b'I', extension as u8]);
        }
        hash = Self::fnv_extend(
            hash,
            &(program.expanded_bytecode.len() as u64).to_le_bytes(),
        );
        hash = Self::fnv_extend(hash, &program.entry_address.to_le_bytes());
        hash
    }

    fn fnv_extend(mut hash: u64, bytes: &[u8]) -> u64 {
        for &byte in bytes {
            hash ^= byte as u64;
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        hash
    }
}

/// Final state after a halt or PC stall. Jolt callers must validate it with
/// [`Self::require_halt`]; ACT4 determines the result through `tohost`.
pub struct RunOutput {
    pub trace_len: usize,
    pub device: JoltDevice,
    pub final_memory: MemoryImage,
    pub advice_tape: Vec<u8>,
    exit: MachineExit,
}

impl RunOutput {
    /// Accepts success and panic halts, rejecting a PC stall with
    /// [`TraceError::EndedWithoutHalt`].
    pub fn require_halt(self) -> Result<Self, TraceError> {
        self.exit.require_halt()?;
        Ok(self)
    }
}

impl X86TracerBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Override the minimum checkpoint spacing (rows). Test seam: production
    /// keeps the default, tests shrink it so small guests exercise the
    /// pause/resume path (`Paused` exits, multi-boundary selection, boundary
    /// restore) that real spacing only reaches past 2^16 rows.
    #[doc(hidden)]
    pub fn set_min_checkpoint_spacing_rows(&mut self, rows: usize) {
        self.min_checkpoint_spacing_rows = rows.max(1);
    }

    fn compiled(&mut self, program: &JoltProgram) -> Result<Arc<CompiledProgram>, TraceError> {
        let fingerprint = CachedProgram::fingerprint(program);
        if let Some(cached) = &self.cache {
            if cached.fingerprint == fingerprint {
                return Ok(Arc::clone(&cached.compiled));
            }
        }
        let compiled = Arc::new(CompiledProgram::compile(program)?);
        self.previous = None;
        self.cache = Some(CachedProgram {
            fingerprint,
            compiled: Arc::clone(&compiled),
        });
        Ok(compiled)
    }

    /// Runs without materializing trace rows until a halt or PC stall.
    /// Requires ELF bytes to identify the program in the compile cache.
    /// Jolt callers must use [`RunOutput::require_halt`]; the ACT4 runner
    /// (`jolt-emu-x86`) reports through `tohost`.
    pub fn run_machine(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<RunOutput, TraceError> {
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes);
        }
        let compiled = self.compiled(program)?;
        Self::with_machine(program, inputs, &compiled, |guest| compiled.run(guest))
            .map(|(run, ())| run)
    }

    fn with_machine<T>(
        program: &JoltProgram,
        inputs: TraceInputs,
        compiled: &CompiledProgram,
        run: impl FnOnce(&mut GuestState) -> Result<T, TraceError>,
    ) -> Result<(RunOutput, T), TraceError> {
        let device = JoltDevice::try_with_io(
            &inputs.memory_config,
            &inputs.inputs,
            &inputs.trusted_advice,
            &inputs.untrusted_advice,
        )?;

        let mut plane = MemoryPlane::for_layout(&device.memory_layout)?;
        plane.init_from_image(&program.memory_init)?;

        let mut host = HostContext {
            device,
            io_gap: IoGapMemory::default(),
            advice_tape: inputs.advice_tape.unwrap_or_default(),
            advice_cursor: 0,
            helper_error: None,
        };

        let mut guest = Box::new(GuestState {
            x: [0; common::constants::REGISTER_COUNT as usize],
            pc: program.entry_address,
            trace_len: 0,
            exit: ExitReason::Running as u64,
            fault_addr: 0,
            mem_base: plane.base() as u64,
            mem_size: plane.size() as u64,
            high_water: GuestState::initial_high_water(
                &host.device.memory_layout,
                compiled.code_end(),
                &plane,
            ),
            host: &raw mut host,
            advice_slots: [0; crate::native::state::ADVICE_SLOTS],
            advice_jobs: compiled.advice_jobs_ptr(),
            row_limit: u64::MAX,
            obs_cursor: core::ptr::null_mut(),
            obs_end: core::ptr::null_mut(),
            seed_cursor: core::ptr::null_mut(),
            seed_end: core::ptr::null_mut(),
            canary_offset: GuestState::canary_offset(&host.device.memory_layout),
        });

        let output = run(&mut guest)?;
        let exit = guest.check_exit(&mut host, &plane)?;

        Ok((
            RunOutput {
                trace_len: guest.trace_len as usize,
                device: host.device,
                final_memory: final_memory_image(
                    &host.io_gap,
                    plane.materialized_nonzero_bytes(guest.high_water),
                ),
                advice_tape: host.advice_tape,
                exit,
            },
            output,
        ))
    }
}

impl ExecutionBackend for X86TracerBackend {
    type Trace = Arc<TraceData>;

    /// Execute once and replay completed windows into disjoint output slices.
    fn trace(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
    ) -> Result<TraceOutput, TraceError> {
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes);
        }
        let compiled = self.compiled(program)?;
        let mut rows = self
            .previous
            .take()
            .and_then(Arc::into_inner)
            .map(TraceData::into_rows)
            .unwrap_or_default();
        rows.clear();
        let replay = Replay::new(&compiled, &program.expanded_bytecode);
        let (run, ram_bounds) = Self::with_machine(program, inputs, &compiled, |guest| {
            replay.record(guest, &mut rows)
        })?;
        let run = run.require_halt()?;
        if rows.len() != run.trace_len {
            return Err(TraceError::Backend("seed replay length mismatch"));
        }
        // The prover's memory budget reads capacity through
        // `TraceData::heap_bytes`, and spare capacity holds rows of an earlier,
        // longer trace. Release a recycled buffer over twice this trace's size.
        if rows.capacity() / 2 > rows.len() {
            rows.shrink_to_fit();
        }
        let data = Arc::new(TraceData::new(rows));
        self.previous = Some(Arc::clone(&data));
        let dimensions = ExecutionDimensions {
            trace_length: data.proof_len(),
            ends_in_halt: data
                .proof_rows()
                .last()
                .is_some_and(|row| row.circuit_flags().get(CircuitFlags::Halt)),
            ram_bounds,
        };
        Ok(TraceOutput::with_dimensions(
            dimensions,
            data,
            run.device,
            Some(run.final_memory),
            Some(run.advice_tape),
        ))
    }
}

impl Observation {
    fn row(
        &self,
        bytecode: &[JoltInstructionRow],
        pc_map: &BytecodePCMapper,
    ) -> Result<(JoltTraceRow, u64), TraceError> {
        let row = bytecode
            .get(self.row_index as usize)
            .ok_or(TraceError::Backend("observation row index out of range"))?;
        let pc = pc_map
            .get_instruction_pc(row)
            .ok_or(TraceError::MissingBytecodePc {
                address: row.address as u64,
                virtual_sequence_remaining: row.virtual_sequence_remaining,
            })?;
        let pc = u32::try_from(pc).map_err(|_| TraceError::BytecodePcTooWide { pc })?;
        let operands = row.integer_operands();
        let access = self.ram_access(row.instruction_kind);
        let address = match access {
            RamAccess::Read(read) => read.address,
            RamAccess::Write(write) => write.address,
            RamAccess::NoOp => 0,
        };
        let trace_row = JoltTraceRow::new(
            *row,
            RegisterState {
                rs1: Self::register_read(operands.rs1, self.rs1),
                rs2: Self::register_read(operands.rs2, self.rs2),
                rd: operands.rd.map(|register| RegisterWrite {
                    register,
                    // x0 reads as zero on both sides of a write.
                    pre_value: if register == 0 { 0 } else { self.rd_pre },
                    post_value: if register == 0 { 0 } else { self.rd_post },
                }),
            },
            access,
            pc,
        )?;
        Ok((trace_row, address))
    }

    fn register_read(register: Option<u8>, value: u64) -> Option<RegisterRead> {
        register.map(|register| RegisterRead {
            register,
            value: if register == 0 { 0 } else { value },
        })
    }

    /// Which RAM access a row records is a static property of its kind: the
    /// `Load`/`Store` circuit flag, which `JoltTraceRow::new` checks against
    /// the access.
    fn ram_access(&self, kind: JoltInstructionKind) -> RamAccess {
        match kind {
            JoltInstructionKind::LD
            | JoltInstructionKind::VirtualLoadB
            | JoltInstructionKind::VirtualLoadH
            | JoltInstructionKind::VirtualLoadW => RamAccess::Read(RamRead {
                address: self.ram_address,
                value: self.ram_pre,
            }),
            JoltInstructionKind::SD
            | JoltInstructionKind::VirtualStoreB
            | JoltInstructionKind::VirtualStoreH
            | JoltInstructionKind::VirtualStoreW => RamAccess::Write(RamWrite {
                address: self.ram_address,
                pre_value: self.ram_pre,
                post_value: self.ram_post,
            }),
            _ => RamAccess::NoOp,
        }
    }
}

/// A resume point for the chunked contract: the guest state at a group
/// boundary plus the memory image needed to replay from it.
///
/// The spec's preferred design is an access-value log (replay answers reads
/// from the log, needing no image). This implementation snapshots the memory
/// plane instead, which is the same tradeoff #1717's parallel machinery
/// makes: correctness first, and the image is what makes a chunk replayable
/// with no dependence on any other chunk. The `Checkpoint` associated type
/// is deliberately opaque, so switching to logs later changes nothing for
/// consumers.
pub struct X86Checkpoint {
    compiled: Arc<CompiledProgram>,
    /// The program's expanded bytecode, shared with every checkpoint: row
    /// reassembly needs the static half of each row.
    bytecode: Arc<Vec<JoltInstructionRow>>,
    /// The resume state, shared by every chunk that resumes from it. A
    /// boundary image spans the RAM the guest has reached (tens of MB for a
    /// large heap), so sharing is not an optimization but a requirement: one
    /// image per chunk would exhaust memory at small chunk sizes.
    boundary: Arc<Boundary>,
    /// Rows to discard after resuming (the boundary may precede the mark).
    skip_rows: usize,
    take_rows: usize,
}

impl X86Checkpoint {
    /// Rows this checkpoint discards between its boundary and the chunk mark.
    /// Test seam: lets the chunk-composition tests assert that checkpoints
    /// resume from nearby boundaries (i.e. that pausing actually happened)
    /// rather than replaying the whole prefix.
    #[doc(hidden)]
    pub fn skip_rows(&self) -> usize {
        self.skip_rows
    }
}

struct Boundary {
    registers: [u64; common::constants::REGISTER_COUNT as usize],
    pc: u64,
    /// The plane below the guest's high-water mark; the rest is zero.
    memory: Vec<u8>,
    memory_config: common::jolt_device::MemoryConfig,
    device_inputs: Vec<u8>,
    device_trusted_advice: Vec<u8>,
    device_untrusted_advice: Vec<u8>,
    device_outputs: Vec<u8>,
    io_gap: IoGapMemory,
    advice_tape: Vec<u8>,
    advice_cursor: usize,
}

impl Boundary {
    fn capture(
        guest: &GuestState,
        host: &HostContext,
        plane: &MemoryPlane,
        memory_config: common::jolt_device::MemoryConfig,
    ) -> Arc<Self> {
        Arc::new(Self {
            registers: guest.x,
            pc: guest.pc,
            memory: plane.snapshot(guest.high_water),
            memory_config,
            device_inputs: host.device.inputs.clone(),
            device_trusted_advice: host.device.trusted_advice.clone(),
            device_untrusted_advice: host.device.untrusted_advice.clone(),
            device_outputs: host.device.outputs.clone(),
            io_gap: host.io_gap.clone(),
            advice_tape: host.advice_tape.clone(),
            advice_cursor: host.advice_cursor,
        })
    }

    fn restore_device(&self) -> JoltDevice {
        let mut device = JoltDevice::new(&self.memory_config);
        device.inputs.clone_from(&self.device_inputs);
        device
            .trusted_advice
            .clone_from(&self.device_trusted_advice);
        device
            .untrusted_advice
            .clone_from(&self.device_untrusted_advice);
        device.outputs.clone_from(&self.device_outputs);
        device
    }
}

// Checkpoints are Send + Sync by construction: every field is owned data or
// an Arc to an immutable artifact (the compiled code, the bytecode, the
// boundary snapshot), so the auto traits apply — no unsafe impls, which would
// silently vouch for a future non-thread-safe field. This assertion keeps the
// property from regressing, since parallel chunk replay depends on it.
const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<X86Checkpoint>();
};

impl ChunkedExecutionBackend for X86TracerBackend {
    type Checkpoint = X86Checkpoint;

    /// Fast pass with checkpoint capture: run in row-bounded increments,
    /// pausing at a group boundary at most `max_group_rows - 1` rows before
    /// each spacing mark and snapshotting the state there. When a group is
    /// longer than the spacing, each pause instead comes at least one spacing
    /// after the previous one.
    fn execute(
        &mut self,
        program: &JoltProgram,
        inputs: TraceInputs,
        chunk_size: usize,
    ) -> Result<ExecutionSummary<Self::Checkpoint>, TraceError> {
        if program.elf_bytes().is_empty() {
            return Err(TraceError::MissingElfBytes);
        }
        if chunk_size == 0 {
            return Err(TraceError::Backend("chunk_size must be nonzero"));
        }
        let compiled = self.compiled(program)?;

        let device = JoltDevice::try_with_io(
            &inputs.memory_config,
            &inputs.inputs,
            &inputs.trusted_advice,
            &inputs.untrusted_advice,
        )?;

        let mut plane = MemoryPlane::for_layout(&device.memory_layout)?;
        plane.init_from_image(&program.memory_init)?;

        let mut host = HostContext {
            device,
            io_gap: IoGapMemory::default(),
            advice_tape: inputs.advice_tape.unwrap_or_default(),
            advice_cursor: 0,
            helper_error: None,
        };
        let mut guest = Box::new(GuestState {
            x: [0; common::constants::REGISTER_COUNT as usize],
            pc: program.entry_address,
            trace_len: 0,
            exit: ExitReason::Running as u64,
            fault_addr: 0,
            mem_base: plane.base() as u64,
            mem_size: plane.size() as u64,
            high_water: GuestState::initial_high_water(
                &host.device.memory_layout,
                compiled.code_end(),
                &plane,
            ),
            host: &raw mut host,
            advice_slots: [0; crate::native::state::ADVICE_SLOTS],
            advice_jobs: compiled.advice_jobs_ptr(),
            row_limit: 0,
            obs_cursor: core::ptr::null_mut(),
            obs_end: core::ptr::null_mut(),
            seed_cursor: core::ptr::null_mut(),
            seed_end: core::ptr::null_mut(),
            canary_offset: GuestState::canary_offset(&host.device.memory_layout),
        });

        let mut boundaries: Vec<(usize, Arc<Boundary>)> = Vec::new();
        let bytecode = Arc::new(program.expanded_bytecode.clone());
        let max_group_rows = compiled.max_group_rows;
        boundaries.push((
            0,
            Boundary::capture(&guest, &host, &plane, inputs.memory_config),
        ));

        // A group can overshoot a pause by at most its length minus one.
        // Aim that far before each absolute mark. Measuring from the last
        // pause accumulates drift and can force almost a whole chunk of replay.
        let spacing = chunk_size.max(self.min_checkpoint_spacing_rows);
        loop {
            guest.row_limit = if max_group_rows <= spacing {
                boundaries.len().saturating_mul(spacing) - (max_group_rows - 1)
            } else {
                (guest.trace_len as usize).saturating_add(spacing)
            } as u64;
            compiled.run_pausable(&mut guest)?;
            if guest.exit == ExitReason::Paused as u64 {
                guest.exit = ExitReason::Running as u64;
                boundaries.push((
                    guest.trace_len as usize,
                    Boundary::capture(&guest, &host, &plane, inputs.memory_config),
                ));
                continue;
            }
            guest.check_exit(&mut host, &plane)?.require_halt()?;
            break;
        }
        let trace_len = guest.trace_len as usize;

        let mut checkpoints = Vec::with_capacity(trace_len.div_ceil(chunk_size));
        let mut index = 0usize;
        for chunk in 0..trace_len.div_ceil(chunk_size) {
            let mark = chunk * chunk_size;
            while index + 1 < boundaries.len() && boundaries[index + 1].0 <= mark {
                index += 1;
            }
            let (rows_before, boundary) = &boundaries[index];
            checkpoints.push(X86Checkpoint {
                compiled: Arc::clone(&compiled),
                bytecode: Arc::clone(&bytecode),
                boundary: Arc::clone(boundary),
                skip_rows: mark - rows_before,
                take_rows: chunk_size.min(trace_len - mark),
            });
        }

        Ok(ExecutionSummary {
            checkpoints,
            trace_len,
            device: host.device,
            final_memory: Some(final_memory_image(
                &host.io_gap,
                plane.materialized_nonzero_bytes(guest.high_water),
            )),
            advice_tape: Some(host.advice_tape),
        })
    }

    /// Replay one chunk in record mode from its checkpoint, discarding the
    /// leading rows the boundary precedes and keeping exactly this chunk's.
    fn replay_chunk(&self, checkpoint: &Self::Checkpoint) -> Result<TraceData, TraceError> {
        let boundary = &checkpoint.boundary;
        let device = boundary.restore_device();

        let mut plane = MemoryPlane::for_layout(&device.memory_layout)?;
        let high_water = plane.restore(&boundary.memory);

        let mut host = HostContext {
            device,
            io_gap: boundary.io_gap.clone(),
            advice_tape: boundary.advice_tape.clone(),
            advice_cursor: boundary.advice_cursor,
            helper_error: None,
        };

        let needed = checkpoint.skip_rows + checkpoint.take_rows;
        // Slack for the overshoot: the row budget is checked at group starts,
        // so a replay stops at the first boundary at or past `needed`.
        let mut observations =
            vec![Observation::default(); needed + checkpoint.compiled.max_group_rows + 1];
        let obs_start = observations.as_mut_ptr();
        // SAFETY: one past the end of the allocation; compared, never read.
        let obs_end = unsafe { obs_start.add(observations.len()) };

        let mut guest = Box::new(GuestState {
            x: boundary.registers,
            pc: boundary.pc,
            trace_len: 0,
            exit: ExitReason::Running as u64,
            fault_addr: 0,
            mem_base: plane.base() as u64,
            mem_size: plane.size() as u64,
            high_water,
            host: &raw mut host,
            advice_slots: [0; crate::native::state::ADVICE_SLOTS],
            advice_jobs: checkpoint.compiled.advice_jobs_ptr(),
            row_limit: needed as u64,
            obs_cursor: obs_start,
            obs_end,
            seed_cursor: core::ptr::null_mut(),
            seed_end: core::ptr::null_mut(),
            canary_offset: GuestState::canary_offset(&host.device.memory_layout),
        });

        checkpoint.compiled.run_record_pausable(&mut guest)?;
        if guest.exit != ExitReason::Paused as u64 {
            guest.check_exit(&mut host, &plane)?.require_halt()?;
        }

        let recorded =
            (guest.obs_cursor as usize - obs_start as usize) / core::mem::size_of::<Observation>();
        if recorded < needed {
            return Err(TraceError::Backend(
                "chunk replay produced fewer rows than the chunk window",
            ));
        }
        observations.truncate(needed);
        let mut rows = observations
            .into_iter()
            .skip(checkpoint.skip_rows)
            .map(|o| {
                o.row(&checkpoint.bytecode, checkpoint.compiled.pc_map())
                    .map(|(row, _)| row)
            })
            .collect::<Result<Vec<_>, _>>()?;
        // The in-place conversion keeps the buffer sized for the skipped prefix
        // and the overshoot slack; release it so a retained chunk holds only
        // its own rows.
        rows.shrink_to_fit();
        Ok(TraceData::new(rows))
    }
}

#[cfg(test)]
#[expect(clippy::expect_used)]
mod tests {
    use super::*;
    use jolt_riscv::{
        Flags, JoltInstruction, NormalizedOperands, RV64IMAC_JOLT, RV64IMAC_JOLT_ALL_INLINES,
    };

    fn program_with_profile(profile: jolt_riscv::JoltInstructionProfile) -> JoltProgram {
        let terminal = JoltInstructionRow {
            instruction_kind: JoltInstructionKind::BEQ,
            address: 0x8000_1000,
            operands: NormalizedOperands {
                rs1: Some(0),
                rs2: Some(0),
                rd: None,
                imm: 0,
            },
            virtual_sequence_remaining: None,
            is_first_in_sequence: true,
            is_compressed: false,
        };
        JoltProgram::from_parts_with_profile(
            Vec::new(),
            vec![terminal],
            Vec::new(),
            0x8000_0400,
            0x8000_1000,
            profile,
        )
    }

    /// `JoltTraceRow::new` rejects a row whose RAM access disagrees with its
    /// `Load`/`Store` circuit flag, so the kind list must match the flags.
    #[test]
    fn ram_access_matches_memory_circuit_flags() {
        let observation = Observation::default();
        for &kind in JoltInstructionKind::ALL {
            let flags = JoltInstruction::from(JoltInstructionRow {
                instruction_kind: kind,
                ..JoltInstructionRow::default()
            })
            .circuit_flags();
            let expected = (flags[CircuitFlags::Load], flags[CircuitFlags::Store]);
            let actual = match observation.ram_access(kind) {
                RamAccess::Read(_) => (true, false),
                RamAccess::Write(_) => (false, true),
                RamAccess::NoOp => (false, false),
            };
            assert_eq!(actual, expected, "{kind:?}");
        }
    }

    /// Same ELF under a different instruction profile expands to different
    /// bytecode, so it must miss the compile cache and recompile.
    #[test]
    fn cache_recompiles_when_only_the_profile_differs() {
        let base = program_with_profile(RV64IMAC_JOLT);
        let mut inlines = base.clone();
        inlines.profile = RV64IMAC_JOLT_ALL_INLINES;
        assert_ne!(
            CachedProgram::fingerprint(&base),
            CachedProgram::fingerprint(&inlines),
            "profile must be part of the cache key"
        );

        let mut backend = X86TracerBackend::new();
        let first = backend.compiled(&base).expect("compile failed");
        let second = backend.compiled(&inlines).expect("compile failed");
        assert!(
            !Arc::ptr_eq(&first, &second),
            "same-ELF program with a different profile reused the cached artifact"
        );
        let third = backend.compiled(&inlines).expect("compile failed");
        assert!(Arc::ptr_eq(&second, &third));
    }

    /// Hand-assembled programs share an (empty) ELF; the bytecode guards must
    /// still separate them.
    #[test]
    fn cache_key_separates_programs_sharing_an_elf() {
        let one = program_with_profile(RV64IMAC_JOLT);
        let mut two = one.clone();
        two.expanded_bytecode
            .extend_from_slice(&one.expanded_bytecode);
        assert_ne!(
            CachedProgram::fingerprint(&one),
            CachedProgram::fingerprint(&two)
        );

        let mut entry = one.clone();
        entry.entry_address += 4;
        assert_ne!(
            CachedProgram::fingerprint(&one),
            CachedProgram::fingerprint(&entry)
        );
    }
}
