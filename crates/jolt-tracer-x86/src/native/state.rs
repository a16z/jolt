//! Guest state plane shared between generated code and Rust helpers.
//!
//! Generated code addresses this struct through a pinned register with
//! hardcoded field offsets, so the layout is `repr(C)` and offsets are
//! asserted at compile time.

use common::constants::{RAM_START_ADDRESS, REGISTER_COUNT, STACK_CANARY_SIZE};
use common::jolt_device::{JoltDevice, MemoryLayout};
use jolt_program::execution::TraceError;
use jolt_program::expand::{expand_instruction_with_provider, ExpansionAllocator};
use jolt_riscv::{JoltInstructionRow, RV64IMAC_JOLT_ALL_INLINES};
use tracer::emulator::io_gap::IoGapMemory;
use tracer::instruction::{uncompress_instruction, Instruction};
use tracer::{HaltKind, TracerInlineExpansionProvider};

use super::memory::MemoryPlane;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum ExitReason {
    /// Still running (initial value; never observed on return).
    Running = 0,
    /// A PC stall: a jump or taken branch to its own address that a re-run
    /// repeats (`JoltInstructionRow::self_jump_repeats`). Machine-level runs
    /// (`run_machine`) accept it; Jolt runs reject it.
    Stalled = 1,
    /// Guest RAM access at or past the end of the RAM domain, where the
    /// memory plane ends.
    FaultOutOfBounds = 2,
    /// Indirect jump to an address that is not a compiled group start.
    FaultBadJumpTarget = 3,
    /// A host helper reported an error (e.g. device access violation).
    FaultHelper = 4,
    /// An observing body ran out of observation slots, which are sized from
    /// a row count an earlier execution established, so the two diverged.
    FaultObservationOverflow = 5,
    /// Paused at a group boundary having reached `row_limit`; `pc` holds the
    /// resume point, so calling the body again continues the execution.
    Paused = 6,
    /// A `Success` row (`jolt.success`) ended the run.
    HaltedSuccess = 7,
    /// A `Panic` row (EBREAK's lowering) ended the run.
    HaltedPanic = 8,
    /// Sequential execution reached `pc`, an address with no bytecode row.
    FaultMissingRow = 9,
    /// Log overflow, underflow, or a replay that would need a host helper.
    FaultSeedLog = 10,
}

/// Where a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MachineExit {
    Halted(HaltKind),
    Stalled { pc: u64 },
}

impl MachineExit {
    /// A Jolt run must end at a halt instruction.
    pub(crate) fn require_halt(self) -> Result<(), TraceError> {
        match self {
            Self::Halted(_) => Ok(()),
            Self::Stalled { pc } => Err(TraceError::EndedWithoutHalt { pc }),
        }
    }
}

/// State shared with generated code. Field offsets are load-bearing.
#[repr(C)]
pub struct GuestState {
    /// All 128 guest registers (32 architectural + 96 virtual), by index.
    pub x: [u64; REGISTER_COUNT as usize],
    /// Guest PC (source address of the current group). Written by generated
    /// code only at indirect control flow and on exit.
    pub pc: u64,
    /// Trace rows executed so far.
    pub trace_len: u64,
    /// [`ExitReason`] as a raw u64 (written by generated code).
    pub exit: u64,
    /// Faulting guest address when `exit` is a fault.
    pub fault_addr: u64,
    /// Host base of the guest RAM plane (also pinned in a register; stored
    /// here so helpers can reconstruct it from `&mut GuestState` alone).
    pub mem_base: u64,
    /// Size in bytes of the RAM plane.
    pub mem_size: u64,
    /// Plane offset below which generated loads and stores access the plane
    /// directly; the slow helpers serve and raise it. It is doubleword
    /// aligned and at most `mem_size`, and every plane byte at or past it is
    /// zero, so snapshots and the final image read only the prefix below it.
    pub high_water: u64,
    pub host: *mut HostContext,
    /// Runtime advice values for the group being executed, filled by the
    /// group's advice helper and read by its `VirtualAdvice` rows in order.
    pub advice_slots: [u64; ADVICE_SLOTS],
    /// Per-program advice-job table (borrowed from the compiled artifact);
    /// generated code passes a job index, helpers dereference it.
    pub advice_jobs: *const AdviceJob,
    /// Pausable bodies read this on entry and pause once `trace_len` reaches
    /// it, at the next group boundary (the only place a resumable PC is
    /// statically known). The non-pausable fast body ignores it.
    pub row_limit: u64,
    /// Record and replay bodies: next observation slot, bumped per emitted row.
    pub obs_cursor: *mut Observation,
    /// Record and replay bodies: one past the last writable slot.
    pub obs_end: *mut Observation,
    /// Offset of the stack canary from the start of the RAM plane. Generated
    /// stores preserve every doubleword overlapping the canary byte range.
    pub canary_offset: u64,
    /// Seed and replay bodies: the next seed-log entry. Generated code keeps
    /// it in a pinned register while it runs and publishes it here on exit.
    /// Null for the other bodies, which never read it.
    pub seed_cursor: *mut u64,
    /// Seed and replay bodies: one past the last usable seed-log entry.
    pub seed_end: *mut u64,
}

/// Granularity of a raise of [`GuestState::high_water`]: a guest reaching
/// fresh RAM takes one slow-path call per granule.
const HIGH_WATER_GRANULE: u64 = 1 << 16;

impl GuestState {
    pub fn canary_offset(layout: &MemoryLayout) -> u64 {
        layout.stack_end - RAM_START_ADDRESS
    }

    /// The high-water mark a run starts from: past the canary, the code
    /// region ending at plane offset `code_end`, and every byte `plane` was
    /// initialized with. Generated stores guard the canary and the code
    /// region on the fast path only, so neither may lie at or past the mark.
    pub fn initial_high_water(layout: &MemoryLayout, code_end: u64, plane: &MemoryPlane) -> u64 {
        let canary_end = Self::canary_offset(layout) + STACK_CANARY_SIZE;
        canary_end
            .max(code_end)
            .max(plane.image_end())
            .next_multiple_of(8)
            .min(plane.size() as u64)
    }

    /// Raises `high_water` past plane offset `end`, in whole granules, up to
    /// the end of the plane.
    pub(crate) fn raise_high_water(&mut self, end: u64) {
        if end > self.high_water {
            self.high_water = end.next_multiple_of(HIGH_WATER_GRANULE).min(self.mem_size);
        }
    }

    /// Classifies the exit. A halt also sets the device's public panic bit,
    /// which claims a failure halt (EBREAK); no guest memory backs it.
    #[expect(clippy::print_stderr)]
    pub(crate) fn check_exit(
        &self,
        host: &mut HostContext,
        plane: &MemoryPlane,
    ) -> Result<MachineExit, TraceError> {
        match self.exit {
            e if e == ExitReason::HaltedSuccess as u64 => {
                host.device.panic = false;
                Ok(MachineExit::Halted(HaltKind::Success))
            }
            e if e == ExitReason::HaltedPanic as u64 => {
                host.device.panic = true;
                Ok(MachineExit::Halted(HaltKind::Panic))
            }
            e if e == ExitReason::Stalled as u64 => Ok(MachineExit::Stalled { pc: self.pc }),
            e if e == ExitReason::FaultOutOfBounds as u64 => {
                Err(TraceError::Backend("guest RAM access out of bounds"))
            }
            e if e == ExitReason::FaultBadJumpTarget as u64 => Err(TraceError::Backend(
                "indirect jump to a non-compiled address",
            )),
            e if e == ExitReason::FaultMissingRow as u64 => Err(TraceError::MissingBytecodePc {
                address: self.pc,
                virtual_sequence_remaining: plane
                    .word_at(self.pc)
                    .and_then(|word| first_row_sequence_position(word, self.pc)),
            }),
            e if e == ExitReason::FaultObservationOverflow as u64 => Err(TraceError::Backend(
                "record pass overflowed the observation buffer (row-count divergence)",
            )),
            e if e == ExitReason::FaultSeedLog as u64 => Err(TraceError::Backend(
                "seed pass overflowed its log window (row-count divergence)",
            )),
            _ => {
                if let Some(message) = host.helper_error.take() {
                    eprintln!("jolt-tracer-x86 helper error: {message}");
                }
                Err(TraceError::Backend("host helper reported an error"))
            }
        }
    }
}

/// The sequence position the interpreter reports for a missing row at
/// `address`: that of the first row it traces for the instruction it decodes
/// from `word`, the 32 bits it fetches there. `None` is also the answer for a
/// word the interpreter cannot decode or expand, where it panics.
fn first_row_sequence_position(word: u32, address: u64) -> Option<u16> {
    let is_compressed = word & 0x3 != 0x3;
    let word = if is_compressed {
        uncompress_instruction(word & 0xffff)
    } else {
        word
    };
    let source = Instruction::decode(word, address, is_compressed)
        .ok()?
        .source_instruction();
    // Not `Instruction::inline_sequence`: it runs this expansion and panics
    // where the expansion fails.
    let rows = expand_instruction_with_provider(
        &source,
        &mut ExpansionAllocator::new(),
        &mut TracerInlineExpansionProvider::new(),
        RV64IMAC_JOLT_ALL_INLINES,
    )
    .ok()?;
    JoltInstructionRow::from(*rows.first()?).virtual_sequence_remaining
}

/// One row's dynamic values, written by the record and replay bodies.
/// Rust adds static bytecode fields and validates the final `JoltTraceRow`.
/// The 64-byte size keeps cursor bumps cheap.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct Observation {
    pub row_index: u64,
    pub rs1: u64,
    pub rs2: u64,
    pub rd_pre: u64,
    pub rd_post: u64,
    pub ram_address: u64,
    pub ram_pre: u64,
    pub ram_post: u64,
}

pub const OBSERVATION_SIZE: i32 = core::mem::size_of::<Observation>() as i32;

pub const OBS_ROW_INDEX: i32 = 0;
pub const OBS_RS1: i32 = 8;
pub const OBS_RS2: i32 = 16;
pub const OBS_RD_PRE: i32 = 24;
pub const OBS_RD_POST: i32 = 32;
pub const OBS_RAM_ADDRESS: i32 = 40;
pub const OBS_RAM_PRE: i32 = 48;
pub const OBS_RAM_POST: i32 = 56;

const _: () = {
    assert!(OBSERVATION_SIZE == 64);
    assert!(core::mem::offset_of!(Observation, row_index) == OBS_ROW_INDEX as usize);
    assert!(core::mem::offset_of!(Observation, rs1) == OBS_RS1 as usize);
    assert!(core::mem::offset_of!(Observation, rs2) == OBS_RS2 as usize);
    assert!(core::mem::offset_of!(Observation, rd_pre) == OBS_RD_PRE as usize);
    assert!(core::mem::offset_of!(Observation, rd_post) == OBS_RD_POST as usize);
    assert!(core::mem::offset_of!(Observation, ram_address) == OBS_RAM_ADDRESS as usize);
    assert!(core::mem::offset_of!(Observation, ram_pre) == OBS_RAM_PRE as usize);
    assert!(core::mem::offset_of!(Observation, ram_post) == OBS_RAM_POST as usize);
};

/// Maximum runtime advice values one source-instruction group can need
/// (largest today: the modular-division inlines at 8).
pub const ADVICE_SLOTS: usize = 16;

/// One group's advice computation, resolved at compile time.
pub struct AdviceJob {
    pub compute: AdviceCompute,
    /// Number of `VirtualAdvice` rows in the job's group, i.e. how many
    /// values the computation must provide. Patched in once the group's rows
    /// have been emitted; the runtime helper checks the provided count
    /// against it so a short advice vector fails loudly instead of leaving
    /// stale slots to be read (the interpreter panics on the same mismatch).
    pub advice_rows: usize,
}

/// How a group's advice values are computed.
pub enum AdviceCompute {
    /// DIV/REM family: `code` selects the variant's formula.
    Div { code: u8, rs1: u8, rs2: u8 },
    /// A registered inline's `build_advice`, called through
    /// [`InlineAdviceContext`](tracer::InlineAdviceContext).
    Inline {
        registration: &'static tracer::InlineRegistration,
        operands: tracer::instruction::format::format_inline::FormatInline,
    },
}

pub const OFF_X: i32 = 0;
pub const OFF_PC: i32 = (REGISTER_COUNT as i32) * 8;
pub const OFF_TRACE_LEN: i32 = OFF_PC + 8;
pub const OFF_EXIT: i32 = OFF_TRACE_LEN + 8;
pub const OFF_FAULT_ADDR: i32 = OFF_EXIT + 8;
pub const OFF_MEM_BASE: i32 = OFF_FAULT_ADDR + 8;
pub const OFF_MEM_SIZE: i32 = OFF_MEM_BASE + 8;
pub const OFF_HIGH_WATER: i32 = OFF_MEM_SIZE + 8;
pub const OFF_HOST: i32 = OFF_HIGH_WATER + 8;
pub const OFF_ADVICE_SLOTS: i32 = OFF_HOST + 8;
pub const OFF_ADVICE_JOBS: i32 = OFF_ADVICE_SLOTS + (ADVICE_SLOTS as i32) * 8;
pub const OFF_ROW_LIMIT: i32 = OFF_ADVICE_JOBS + 8;
pub const OFF_OBS_CURSOR: i32 = OFF_ROW_LIMIT + 8;
pub const OFF_OBS_END: i32 = OFF_OBS_CURSOR + 8;
pub const OFF_CANARY_OFFSET: i32 = OFF_OBS_END + 8;
pub const OFF_SEED_CURSOR: i32 = OFF_CANARY_OFFSET + 8;
pub const OFF_SEED_END: i32 = OFF_SEED_CURSOR + 8;

const _: () = {
    assert!(core::mem::offset_of!(GuestState, x) == OFF_X as usize);
    assert!(core::mem::offset_of!(GuestState, pc) == OFF_PC as usize);
    assert!(core::mem::offset_of!(GuestState, trace_len) == OFF_TRACE_LEN as usize);
    assert!(core::mem::offset_of!(GuestState, exit) == OFF_EXIT as usize);
    assert!(core::mem::offset_of!(GuestState, fault_addr) == OFF_FAULT_ADDR as usize);
    assert!(core::mem::offset_of!(GuestState, mem_base) == OFF_MEM_BASE as usize);
    assert!(core::mem::offset_of!(GuestState, mem_size) == OFF_MEM_SIZE as usize);
    assert!(core::mem::offset_of!(GuestState, high_water) == OFF_HIGH_WATER as usize);
    assert!(core::mem::offset_of!(GuestState, host) == OFF_HOST as usize);
    assert!(core::mem::offset_of!(GuestState, advice_slots) == OFF_ADVICE_SLOTS as usize);
    assert!(core::mem::offset_of!(GuestState, advice_jobs) == OFF_ADVICE_JOBS as usize);
    assert!(core::mem::offset_of!(GuestState, row_limit) == OFF_ROW_LIMIT as usize);
    assert!(core::mem::offset_of!(GuestState, obs_cursor) == OFF_OBS_CURSOR as usize);
    assert!(core::mem::offset_of!(GuestState, obs_end) == OFF_OBS_END as usize);
    assert!(core::mem::offset_of!(GuestState, canary_offset) == OFF_CANARY_OFFSET as usize);
    assert!(core::mem::offset_of!(GuestState, seed_cursor) == OFF_SEED_CURSOR as usize);
    assert!(core::mem::offset_of!(GuestState, seed_end) == OFF_SEED_END as usize);
};

#[inline]
pub const fn advice_slot_offset(slot: usize) -> i32 {
    OFF_ADVICE_SLOTS + (slot as i32) * 8
}

#[inline]
pub const fn reg_offset(register: u8) -> i32 {
    OFF_X + (register as i32) * 8
}

/// Host-side context reachable from helper calls. Not addressed by generated
/// code directly (only through `extern "C"` helpers), so layout is free.
pub struct HostContext {
    pub device: JoltDevice,
    /// The I/O gap `[io_end, RAM_START_ADDRESS)` between the device's I/O
    /// segments and RAM.
    pub io_gap: IoGapMemory,
    /// Runtime advice tape bytes (append-only; reads go through the cursor).
    pub advice_tape: Vec<u8>,
    /// Read cursor into `advice_tape` (advice-load kinds).
    pub advice_cursor: usize,
    /// Set when a helper encounters an unrecoverable condition; carries the
    /// message surfaced in the resulting `TraceError`.
    pub helper_error: Option<String>,
}
