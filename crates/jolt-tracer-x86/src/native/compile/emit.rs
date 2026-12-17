//! Per-row-kind x86-64 templates.
//!
//! Semantics source of truth: the tracer's exec implementations
//! (`tracer/src/instruction/*.rs`); every template must reproduce them
//! bit-for-bit. Key interpreter facts baked in here:
//! - registers are semantically `i64`, stored as raw 64-bit values;
//! - the interpreter pre-increments PC before exec, so link values are
//!   `address + (2 if compressed else 4)` and straight-line code never
//!   maintains PC;
//! - branch/`Jal` targets are `address + imm` (imm is a relative offset);
//! - `Jalr` targets are `(x[rs1] + imm) & !1`;
//! - the virtual right shifts take their shift amount from
//!   `imm.trailing_zeros()` (the immediate is a bitmask, not a shift);
//! - a halt row (`Success` from `jolt.success`, `Panic` from `EBREAK`) writes
//!   its link and exits at its own address (`ExitReason::HaltedSuccess`,
//!   `ExitReason::HaltedPanic`); a jump or taken branch whose target is its
//!   own address executes once and exits as a PC stall
//!   (`ExitReason::Stalled`), unless re-running it would leave
//!   (`JoltInstructionRow::self_jump_repeats`).
//!
//! Seed execution logs one word for each load, store (the overwritten
//! word), and advice row. Replay reconstructs the same rows from the
//! starting registers and this log, without guest memory or host calls.

use common::constants::STACK_CANARY_SIZE;
use dynasmrt::{dynasm, x64::Rq, AssemblyOffset, DynasmApi, DynasmLabelApi};
use jolt_program::execution::TraceError;
use jolt_riscv::{JoltInstructionKind, JoltInstructionRow};

use super::super::helpers;
use super::super::state::{
    advice_slot_offset, reg_offset, ExitReason, OBSERVATION_SIZE, OBS_RAM_ADDRESS, OBS_RAM_POST,
    OBS_RAM_PRE, OBS_RD_POST, OBS_RD_PRE, OBS_ROW_INDEX, OBS_RS1, OBS_RS2, OFF_CANARY_OFFSET,
    OFF_EXIT, OFF_FAULT_ADDR, OFF_HIGH_WATER, OFF_MEM_BASE, OFF_OBS_CURSOR, OFF_OBS_END, OFF_PC,
    OFF_ROW_LIMIT, OFF_SEED_CURSOR, OFF_SEED_END, OFF_TRACE_LEN,
};
use super::emitter::{EmitOutcome, RowEmitter};
use super::{EmitMode, Emitter};

pub struct DynasmEmitter;

impl RowEmitter for DynasmEmitter {
    fn emit_row(
        &self,
        cx: &mut Emitter,
        row: &JoltInstructionRow,
    ) -> Result<EmitOutcome, TraceError> {
        Self::emit_row_template(cx, row)
    }

    fn emit_advice_compute(&self, cx: &mut Emitter, job_index: usize) {
        cx.emit_advice_compute(job_index);
    }
}

const RAX: Rq = Rq::RAX;
const RCX: Rq = Rq::RCX;
const RDX: Rq = Rq::RDX;
const R8: Rq = Rq::R8;

const RAM_START: u64 = common::constants::RAM_START_ADDRESS;

impl Emitter {
    fn load_reg(&mut self, gpr: Rq, reg: Option<u8>) {
        match reg {
            None | Some(0) => dynasm!(self.ops ; .arch x64 ; xor Rq(gpr), Rq(gpr)),
            Some(r) => dynasm!(self.ops ; .arch x64 ; mov Rq(gpr), QWORD [r12 + reg_offset(r)]),
        }
    }

    fn store_rd(&mut self, gpr: Rq, rd: Option<u8>) {
        if let Some(r) = rd {
            if r != 0 {
                dynasm!(self.ops ; .arch x64 ; mov QWORD [r12 + reg_offset(r)], Rq(gpr));
            }
        }
    }

    /// Apply a binary op with the guest register `reg` as the second operand,
    /// reading it straight from the state plane (`op rax, [state+off]`) instead
    /// of loading it into a scratch register first. Saves one instruction and one
    /// register per ALU row, the most frequent shape in the bytecode.
    fn alu_reg_operand(&mut self, op: AluRR, dst: Rq, reg: Option<u8>) {
        let Some(r) = reg.filter(|r| *r != 0) else {
            match op {
                AluRR::Add | AluRR::Sub | AluRR::Or | AluRR::Xor => {}
                AluRR::And | AluRR::Mul => {
                    dynasm!(self.ops ; .arch x64 ; xor Rq(dst), Rq(dst));
                }
            }
            return;
        };
        let offset = reg_offset(r);
        match op {
            AluRR::Add => dynasm!(self.ops ; .arch x64 ; add Rq(dst), QWORD [r12 + offset]),
            AluRR::Sub => dynasm!(self.ops ; .arch x64 ; sub Rq(dst), QWORD [r12 + offset]),
            AluRR::And => dynasm!(self.ops ; .arch x64 ; and Rq(dst), QWORD [r12 + offset]),
            AluRR::Or => dynasm!(self.ops ; .arch x64 ; or Rq(dst), QWORD [r12 + offset]),
            AluRR::Xor => dynasm!(self.ops ; .arch x64 ; xor Rq(dst), QWORD [r12 + offset]),
            AluRR::Mul => dynasm!(self.ops ; .arch x64 ; imul Rq(dst), QWORD [r12 + offset]),
        }
    }

    fn cmp_reg_operand(&mut self, dst: Rq, reg: Option<u8>) {
        if let Some(r) = reg.filter(|r| *r != 0) {
            dynasm!(self.ops ; .arch x64 ; cmp Rq(dst), QWORD [r12 + reg_offset(r)]);
        } else {
            dynasm!(self.ops ; .arch x64 ; cmp Rq(dst), 0);
        }
    }

    fn load_imm(&mut self, gpr: Rq, value: i64) {
        if let Ok(v) = i32::try_from(value) {
            dynasm!(self.ops ; .arch x64 ; mov Rq(gpr), v);
        } else {
            dynasm!(self.ops ; .arch x64 ; mov Rq(gpr), QWORD value);
        }
    }

    /// Call a sysv64 helper: rdi = state, rsi/rdx = args (already set by caller
    /// emission). Syncs trace_len before the call and checks the exit flag after.
    ///
    /// Replay has no host context. A reachable helper would mean it took
    /// a failure branch that seed execution never took.
    fn call_helper(&mut self, f: usize) {
        if self.mode == EmitMode::Replay {
            dynasm!(self.ops ; .arch x64 ; jmp ->seed_overflow);
            return;
        }
        dynasm!(self.ops
            ; .arch x64
            ; mov QWORD [r12 + OFF_TRACE_LEN], r14
            ; mov rdi, r12
            ; mov rax, QWORD f as i64
            ; call rax
            ; cmp QWORD [r12 + OFF_EXIT], 0
            ; jne ->exit
        );
    }

    /// Publish `address` as the PC and `reason` as the exit, then leave. A row
    /// that exits this way is already counted (r14 was incremented at row
    /// start).
    fn exit_at(&mut self, address: u64, reason: ExitReason) {
        dynasm!(self.ops
            ; .arch x64
            ; mov rcx, QWORD address as i64
            ; mov QWORD [r12 + OFF_PC], rcx
            ; mov QWORD [r12 + OFF_EXIT], reason as u64 as i32
            ; jmp ->exit
        );
    }

    /// Indirect dispatch on the guest address in rax (clobbers rcx, rdx).
    fn dispatch(&mut self) {
        let span = self.text_span as i32;
        dynasm!(self.ops
            ; .arch x64
            ; mov rcx, rax
            ; mov rdx, QWORD self.text_base as i64
            ; sub rcx, rdx
            ; cmp rcx, span
            ; jae ->bad_jump
            ; mov rdx, QWORD [r15 + rcx * 4]
            ; jmp rdx
        );
    }

    /// The log cursor lives in callee-saved rbx. Only flags are clobbered.
    fn seed_append(&mut self, gpr: Rq) {
        dynasm!(self.ops
            ; .arch x64
            ; cmp rbx, QWORD [r12 + OFF_SEED_END]
            ; jae ->seed_overflow
            ; mov QWORD [rbx], Rq(gpr)
            ; add rbx, 8
        );
    }

    fn seed_take(&mut self, gpr: Rq) {
        dynasm!(self.ops
            ; .arch x64
            ; cmp rbx, QWORD [r12 + OFF_SEED_END]
            ; jae ->seed_overflow
            ; mov Rq(gpr), QWORD [rbx]
            ; add rbx, 8
        );
    }
}

pub(super) struct Stubs {
    pub(super) bad_jump: AssemblyOffset,
}

impl Emitter {
    pub(super) fn emit_prologue(&mut self) -> AssemblyOffset {
        let entry = self.ops.offset();
        dynasm!(self.ops
            ; .arch x64
            ; push r12
            ; push r13
            ; push r14
            ; push r15
        );
        if self.mode.uses_seed_log() {
            dynasm!(self.ops ; .arch x64 ; push rbx);
        }
        if self.pausable {
            dynasm!(self.ops ; .arch x64 ; push rbp);
        }
        if self.frame_is_padded() {
            dynasm!(self.ops ; .arch x64 ; sub rsp, 8);
        }
        dynasm!(self.ops
            ; .arch x64
            ; mov r12, rdi
            ; mov r13, QWORD [r12 + OFF_MEM_BASE]
            ; mov r14, QWORD [r12 + OFF_TRACE_LEN]
            ; mov r15, rsi
        );
        if self.mode.uses_seed_log() {
            dynasm!(self.ops ; .arch x64 ; mov rbx, QWORD [r12 + OFF_SEED_CURSOR]);
        }
        if self.pausable {
            // The limit is fixed for the length of one call: neither generated
            // code nor any helper writes `GuestState::row_limit`.
            dynasm!(self.ops ; .arch x64 ; mov rbp, QWORD [r12 + OFF_ROW_LIMIT]);
        }
        dynasm!(self.ops ; .arch x64 ; mov rax, QWORD [r12 + OFF_PC]);
        self.dispatch();
        entry
    }

    /// SysV requires 16-byte alignment at calls. The return address needs
    /// padding when the four fixed pushes plus optional rbx and rbp are even.
    fn frame_is_padded(&self) -> bool {
        self.mode.uses_seed_log() == self.pausable
    }

    /// Leave only the compare and untaken branch between groups.
    pub(super) fn emit_group_pause_check(&mut self, address: u64) {
        let stub = self.ops.new_dynamic_label();
        dynasm!(self.ops
            ; .arch x64
            ; cmp r14, rbp
            ; jae =>stub
        );
        self.pause_stubs.push((stub, address));
    }

    /// The out-of-line halves of the pause checks: each loads its group's
    /// address and joins the shared `->pause` exit.
    pub(super) fn emit_pause_stubs(&mut self) {
        for (stub, address) in core::mem::take(&mut self.pause_stubs) {
            dynasm!(self.ops
                ; .arch x64
                ; =>stub
                ; mov rax, QWORD address as i64
                ; jmp ->pause
            );
        }
    }

    /// Closes the group whose final row is `last`. Generated code runs straight
    /// on into whatever is emitted next, which is the instruction after `last`
    /// only when `next_group` starts at that instruction's address. Otherwise
    /// that address has no bytecode row, and execution reaching it stops
    /// there, where the interpreter's row lookup fails.
    ///
    /// "No bytecode row" relies on rows arriving in address order, which holds
    /// by construction in `jolt_program::image::decode_elf` and is not checked
    /// here.
    pub(super) fn emit_fallthrough(&mut self, last: &JoltInstructionRow, next_group: Option<u64>) {
        let successor = link_value(last) as u64;
        if next_group != Some(successor) {
            self.exit_at(successor, ExitReason::FaultMissingRow);
        }
    }

    /// Static branch and jump targets without a compiled group fault when
    /// taken, like a dispatched jump to the same address.
    pub(super) fn emit_unmapped_target_stubs(&mut self) {
        for (&address, &label) in &self.labels {
            if self.ops.labels().resolve_dynamic(label).is_err() {
                dynasm!(self.ops
                    ; .arch x64
                    ; =>label
                    ; mov rax, QWORD address as i64
                    ; jmp ->bad_jump
                );
            }
        }
    }

    pub(super) fn emit_stubs(&mut self) -> Stubs {
        dynasm!(self.ops
            ; .arch x64
            // A pause stub arrives with its group's address in rax.
            ; ->pause:
            ; mov QWORD [r12 + OFF_PC], rax
            ; mov QWORD [r12 + OFF_EXIT], ExitReason::Paused as u64 as i32
            ; jmp ->exit
            ; ->obs_overflow:
            ; mov QWORD [r12 + OFF_EXIT], ExitReason::FaultObservationOverflow as u64 as i32
            ; jmp ->exit
            ; ->seed_overflow:
            ; mov QWORD [r12 + OFF_EXIT], ExitReason::FaultSeedLog as u64 as i32
            ; jmp ->exit
        );
        let bad_jump = self.ops.offset();
        dynasm!(self.ops
            ; .arch x64
            ; ->bad_jump:
            ; mov QWORD [r12 + OFF_FAULT_ADDR], rax
            ; mov QWORD [r12 + OFF_EXIT], ExitReason::FaultBadJumpTarget as u64 as i32
            ; ->exit:
            ; mov QWORD [r12 + OFF_TRACE_LEN], r14
        );
        if self.frame_is_padded() {
            dynasm!(self.ops ; .arch x64 ; add rsp, 8);
        }
        if self.pausable {
            dynasm!(self.ops ; .arch x64 ; pop rbp);
        }
        if self.mode.uses_seed_log() {
            dynasm!(self.ops
                ; .arch x64
                ; mov QWORD [r12 + OFF_SEED_CURSOR], rbx
                ; pop rbx
            );
        }
        dynasm!(self.ops
            ; .arch x64
            ; pop r15
            ; pop r14
            ; pop r13
            ; pop r12
            ; ret
        );
        Stubs { bad_jump }
    }
}

enum AluRR {
    Add,
    Sub,
    And,
    Or,
    Xor,
    Mul,
}

impl DynasmEmitter {
    fn emit_alu_rr(e: &mut Emitter, row: &JoltInstructionRow, op: AluRR) {
        e.load_reg(RAX, row.operands.rs1);
        e.alu_reg_operand(op, RAX, row.operands.rs2);
        e.store_rd(RAX, row.operands.rd);
    }

    /// Word (RV64 `*W`) variant: the 64-bit op's low 32 bits, sign-extended.
    fn emit_alu_rr_w(e: &mut Emitter, row: &JoltInstructionRow, op: AluRR) {
        e.load_reg(RAX, row.operands.rs1);
        e.alu_reg_operand(op, RAX, row.operands.rs2);
        dynasm!(e.ops ; .arch x64 ; movsxd rax, eax);
        e.store_rd(RAX, row.operands.rd);
    }

    fn emit_alu_ri(e: &mut Emitter, row: &JoltInstructionRow, op: AluRR) {
        e.load_reg(RAX, row.operands.rs1);
        e.load_imm(RCX, row.operands.imm as i64);
        match op {
            AluRR::Add => dynasm!(e.ops ; .arch x64 ; add rax, rcx),
            AluRR::And => dynasm!(e.ops ; .arch x64 ; and rax, rcx),
            AluRR::Or => dynasm!(e.ops ; .arch x64 ; or rax, rcx),
            AluRR::Xor => dynasm!(e.ops ; .arch x64 ; xor rax, rcx),
            AluRR::Mul => dynasm!(e.ops ; .arch x64 ; imul rax, rcx),
            AluRR::Sub => unreachable!("no reg-imm subtract in the row set"),
        }
        e.store_rd(RAX, row.operands.rd);
    }

    /// Word (RV64 `*W`) variant: the 64-bit op's low 32 bits, sign-extended.
    fn emit_alu_ri_w(e: &mut Emitter, row: &JoltInstructionRow, op: AluRR) {
        e.load_reg(RAX, row.operands.rs1);
        e.load_imm(RCX, row.operands.imm as i64);
        match op {
            AluRR::Add => dynasm!(e.ops ; .arch x64 ; add rax, rcx),
            AluRR::Mul => dynasm!(e.ops ; .arch x64 ; imul rax, rcx),
            AluRR::And | AluRR::Or | AluRR::Xor | AluRR::Sub => {
                unreachable!("no reg-imm word variant in the row set")
            }
        }
        dynasm!(e.ops ; .arch x64 ; movsxd rax, eax);
        e.store_rd(RAX, row.operands.rd);
    }
}

enum Cc {
    Eq,
    Ne,
    LtSigned,
    GeSigned,
    LtUnsigned,
    GeUnsigned,
}

impl DynasmEmitter {
    /// A halt row writes its link and ends the run at its own address.
    fn emit_halt(e: &mut Emitter, row: &JoltInstructionRow, reason: ExitReason) {
        e.load_imm(RAX, link_value(row));
        e.store_rd(RAX, row.operands.rd);
        e.exit_at(row.address as u64, reason);
    }

    fn emit_branch(e: &mut Emitter, row: &JoltInstructionRow, cc: Cc) {
        let address = row.address as u64;
        let target = (row.address as i64).wrapping_add(row.operands.imm as i64) as u64;
        e.load_reg(RAX, row.operands.rs1);
        e.cmp_reg_operand(RAX, row.operands.rs2);
        if target == address {
            // A taken branch to itself is a PC stall. Invert: skip the stall
            // exit when not taken.
            match cc {
                Cc::Eq => dynasm!(e.ops ; .arch x64 ; jne >fall),
                Cc::Ne => dynasm!(e.ops ; .arch x64 ; je >fall),
                Cc::LtSigned => dynasm!(e.ops ; .arch x64 ; jge >fall),
                Cc::GeSigned => dynasm!(e.ops ; .arch x64 ; jl >fall),
                Cc::LtUnsigned => dynasm!(e.ops ; .arch x64 ; jae >fall),
                Cc::GeUnsigned => dynasm!(e.ops ; .arch x64 ; jb >fall),
            }
            e.exit_at(address, ExitReason::Stalled);
            dynasm!(e.ops ; .arch x64 ; fall:);
        } else {
            let label = e.label_for(target);
            match cc {
                Cc::Eq => dynasm!(e.ops ; .arch x64 ; je =>label),
                Cc::Ne => dynasm!(e.ops ; .arch x64 ; jne =>label),
                Cc::LtSigned => dynasm!(e.ops ; .arch x64 ; jl =>label),
                Cc::GeSigned => dynasm!(e.ops ; .arch x64 ; jge =>label),
                Cc::LtUnsigned => dynasm!(e.ops ; .arch x64 ; jb =>label),
                Cc::GeUnsigned => dynasm!(e.ops ; .arch x64 ; jae =>label),
            }
        }
    }
}

impl Emitter {
    fn set_cc_less(&mut self, signed: bool, rd: Option<u8>) {
        if signed {
            dynasm!(self.ops ; .arch x64 ; setl al);
        } else {
            dynasm!(self.ops ; .arch x64 ; setb al);
        }
        dynasm!(self.ops ; .arch x64 ; movzx rax, al);
        self.store_rd(RAX, rd);
    }
}

fn link_value(row: &JoltInstructionRow) -> i64 {
    row.address as i64 + if row.is_compressed { 2 } else { 4 }
}

/// Alignment class of a floor-addressed row (`VirtualLoad*`/`VirtualStore*`).
#[derive(Clone, Copy)]
enum FloorAlignment {
    Byte,
    Halfword,
    Word,
}

impl FloorAlignment {
    /// The effective-address bits that must be zero, and the `assert_failed`
    /// code reported when they are not.
    fn check(self) -> Option<(i8, u64)> {
        match self {
            Self::Byte => None,
            Self::Halfword => Some((1, 0)),
            Self::Word => Some((3, 1)),
        }
    }
}

impl DynasmEmitter {
    /// `Ld`: fast path hits the RAM plane below its high-water mark; device,
    /// I/O-gap, unaligned and higher RAM addresses funnel to the slow helper.
    /// Clobbers rax/rcx/rdx (+ helper scratch on the cold path).
    fn emit_load_doubleword(e: &mut Emitter, row: &JoltInstructionRow) {
        // EA = (x[rs1] as u64).wrapping_add(imm as i32 as u64) — exact cast chain.
        let offset = row.operands.imm as i32;
        e.load_reg(RAX, row.operands.rs1);
        dynasm!(e.ops ; .arch x64 ; add rax, offset);
        Self::emit_load_at(e, row);
    }

    /// `VirtualLoad*`: loads the doubleword containing the effective
    /// address after the alignment check.
    fn emit_floor_load(e: &mut Emitter, row: &JoltInstructionRow, alignment: FloorAlignment) {
        Self::emit_floor_address(e, row, alignment);
        Self::emit_load_at(e, row);
    }

    /// Loads the doubleword at the address in rax into `rd`.
    fn emit_load_at(e: &mut Emitter, row: &JoltInstructionRow) {
        if e.mode.observes() {
            // The address is 8-aligned on the success path, so it is the
            // doubleword address the reference records.
            e.obs_reload();
            dynasm!(e.ops ; .arch x64 ; mov QWORD [r10 + OBS_RAM_ADDRESS], rax);
        }
        if e.mode == EmitMode::Replay {
            e.seed_take(RAX);
            e.obs_reload();
            dynasm!(e.ops ; .arch x64 ; mov QWORD [r10 + OBS_RAM_PRE], rax);
            e.store_rd(RAX, row.operands.rd);
            return;
        }
        dynasm!(e.ops
            ; .arch x64
            ; mov rcx, rax
            ; mov rdx, QWORD RAM_START as i64
            ; sub rcx, rdx
            ; mov rdx, QWORD [r12 + OFF_HIGH_WATER]
            ; cmp rcx, rdx
            ; jae >slow
            ; test al, 7
            ; jnz >slow
            ; mov rax, QWORD [r13 + rcx]
            ; jmp >done
            ; slow:
            ; mov rsi, rax
        );
        e.call_helper(helpers::slow_load_doubleword as *const () as usize);
        dynasm!(e.ops ; .arch x64 ; done:);
        if e.mode == EmitMode::Seed {
            e.seed_append(RAX);
        }
        if e.mode == EmitMode::Record {
            // The reference records the whole doubleword read, whichever path
            // produced it.
            e.obs_reload();
            dynasm!(e.ops ; .arch x64 ; mov QWORD [r10 + OBS_RAM_PRE], rax);
        }
        e.store_rd(RAX, row.operands.rd);
    }

    fn emit_store_doubleword(e: &mut Emitter, row: &JoltInstructionRow) {
        // EA = x[rs1].wrapping_add(imm) as u64 — imm used as full i64 here.
        e.load_reg(RAX, row.operands.rs1);
        e.load_imm(RCX, row.operands.imm as i64);
        dynasm!(e.ops ; .arch x64 ; add rax, rcx);
        Self::emit_store_at(e, row);
    }

    /// `VirtualStore*`: stores `rs2` to the doubleword containing the
    /// effective address after the alignment check.
    fn emit_floor_store(e: &mut Emitter, row: &JoltInstructionRow, alignment: FloorAlignment) {
        Self::emit_floor_address(e, row, alignment);
        Self::emit_store_at(e, row);
    }

    /// Stores `rs2` to the doubleword at the address in rax.
    fn emit_store_at(e: &mut Emitter, row: &JoltInstructionRow) {
        e.load_reg(RDX, row.operands.rs2);
        if e.mode.observes() {
            // The reference records the doubleword address and the stored
            // value; the pre-value is captured on whichever path performs the
            // write (the fast path below, or the slow or protected-word
            // helper).
            e.obs_reload();
            dynasm!(e.ops
                ; .arch x64
                ; mov QWORD [r10 + OBS_RAM_ADDRESS], rax
                ; mov QWORD [r10 + OBS_RAM_POST], rdx
            );
        }
        if e.mode == EmitMode::Replay {
            e.seed_take(R8);
            dynasm!(e.ops ; .arch x64 ; mov QWORD [r10 + OBS_RAM_PRE], r8);
            return;
        }
        dynasm!(e.ops
            ; .arch x64
            ; mov rcx, rax
            ; mov rsi, QWORD RAM_START as i64
            ; sub rcx, rsi
            ; mov rsi, QWORD [r12 + OFF_HIGH_WATER]
            ; cmp rcx, rsi
            ; jae >slow
            ; test al, 7
            ; jnz >slow
            // Protect every overlapping doubleword even when the program size
            // leaves the canary byte range unaligned.
            ; mov rsi, rcx
            ; add rsi, 7
            ; sub rsi, QWORD [r12 + OFF_CANARY_OFFSET]
            ; cmp rsi, (STACK_CANARY_SIZE + 7) as i32
            ; jb >protected_word
        );
        // The code region compiles to one two-bound comparison in the existing
        // store path; only a protected-word hit calls Rust.
        if !e.code_region.is_empty() {
            let length = (e.code_region.len() as u64 * 8) as i64;
            let start = (e.code_region.start as u64 * 8) as i64;
            dynasm!(e.ops
                ; .arch x64
                ; mov rsi, rcx
                ; mov r8, QWORD start
                ; sub rsi, r8
                ; mov r8, QWORD length
                ; cmp rsi, r8
                ; jb >protected_word
            );
        }
        if e.mode == EmitMode::Record {
            e.obs_reload();
            dynasm!(e.ops
                ; .arch x64
                ; mov r8, QWORD [r13 + rcx]
                ; mov QWORD [r10 + OBS_RAM_PRE], r8
            );
        }
        if e.mode == EmitMode::Seed {
            dynasm!(e.ops ; .arch x64 ; mov r8, QWORD [r13 + rcx]);
            e.seed_append(R8);
        }
        dynasm!(e.ops
            ; .arch x64
            ; mov QWORD [r13 + rcx], rdx
            ; jmp >done
            ; slow:
            ; mov rsi, rax
            // value already in rdx (helper arg 3)
        );
        e.call_helper(helpers::slow_store_doubleword as *const () as usize);
        if e.mode == EmitMode::Seed {
            e.seed_append(RAX);
        }
        dynasm!(e.ops
            ; .arch x64
            ; jmp >done
            ; protected_word:
            ; mov rsi, rax
        );
        e.call_helper(helpers::protected_store_doubleword as *const () as usize);
        if e.mode == EmitMode::Seed {
            e.seed_append(RAX);
        }
        dynasm!(e.ops ; .arch x64 ; done:);
    }

    /// Leaves the address of the doubleword containing `x[rs1] + imm` in rax,
    /// first failing like the reference's floor rows when the effective
    /// address is misaligned for `alignment`.
    fn emit_floor_address(e: &mut Emitter, row: &JoltInstructionRow, alignment: FloorAlignment) {
        // EA = (x[rs1] as u64).wrapping_add(imm as u64), the full i64 offset.
        e.load_reg(RAX, row.operands.rs1);
        e.load_imm(RCX, row.operands.imm as i64);
        dynasm!(e.ops ; .arch x64 ; add rax, rcx);
        if let Some((mask, code)) = alignment.check() {
            dynasm!(e.ops
                ; .arch x64
                ; test al, mask
                ; jz >aligned
                ; mov rsi, code as i32
                ; mov rdx, rax
            );
            e.call_helper(helpers::assert_failed as *const () as usize);
            dynasm!(e.ops ; .arch x64 ; aligned:);
        }
        dynasm!(e.ops ; .arch x64 ; and rax, -8);
    }

    /// Leaves a store-data shifter's effective address `x[rs2] + imm` in rcx.
    fn emit_shift_data_address(e: &mut Emitter, row: &JoltInstructionRow) {
        e.load_reg(RCX, row.operands.rs2);
        e.load_imm(RAX, row.operands.imm as i64);
        dynasm!(e.ops ; .arch x64 ; add rcx, rax);
    }
}

impl Emitter {
    /// Load the low 32 bits of a guest register, zero-extended (32-bit mov).
    fn load_reg32(&mut self, gpr: Rq, reg: Option<u8>) {
        match reg {
            None | Some(0) => dynasm!(self.ops ; .arch x64 ; xor Rd(gpr), Rd(gpr)),
            Some(r) => dynasm!(self.ops ; .arch x64 ; mov Rd(gpr), DWORD [r12 + reg_offset(r)]),
        }
    }
}

impl DynasmEmitter {
    fn emit_xor_rot(e: &mut Emitter, row: &JoltInstructionRow, n: i8) {
        e.load_reg(RAX, row.operands.rs1);
        e.load_reg(RCX, row.operands.rs2);
        dynasm!(e.ops ; .arch x64 ; xor rax, rcx ; ror rax, n);
        e.store_rd(RAX, row.operands.rd);
    }

    /// `((x[rs1] as u32) ^ (x[rs2] as u32)).rotate_right(n)`, zero-extended.
    fn emit_xor_rotw(e: &mut Emitter, row: &JoltInstructionRow, n: i8) {
        e.load_reg32(RAX, row.operands.rs1);
        e.load_reg32(RCX, row.operands.rs2);
        dynasm!(e.ops ; .arch x64 ; xor eax, ecx ; ror eax, n);
        e.store_rd(RAX, row.operands.rd);
    }
}

impl Emitter {
    pub(super) fn emit_advice_compute(&mut self, job_index: usize) {
        if self.mode == EmitMode::Replay {
            return;
        }
        dynasm!(self.ops ; .arch x64 ; mov rsi, job_index as i32);
        self.call_helper(helpers::advice_compute as *const () as usize);
    }

    /// Record mode: load the observation cursor into r10 and bounds-check it.
    /// Kept live only within one row's emission (helper calls clobber r10).
    fn obs_open(&mut self, row_index: usize) {
        dynasm!(self.ops
            ; .arch x64
            ; mov r10, QWORD [r12 + OFF_OBS_CURSOR]
            ; cmp r10, QWORD [r12 + OFF_OBS_END]
            ; jae ->obs_overflow
            ; mov rax, QWORD row_index as i64
            ; mov QWORD [r10 + OBS_ROW_INDEX], rax
        );
    }

    /// Reload the cursor into r10. Every capture site does this: a row whose
    /// template calls a helper has had r10 clobbered (caller-saved), and the
    /// cursor is only advanced by `obs_close`, so the reload always lands on the
    /// same slot.
    fn obs_reload(&mut self) {
        dynasm!(self.ops ; .arch x64 ; mov r10, QWORD [r12 + OFF_OBS_CURSOR]);
    }

    fn obs_close(&mut self) {
        dynasm!(self.ops
            ; .arch x64
            ; mov r10, QWORD [r12 + OFF_OBS_CURSOR]
            ; add r10, OBSERVATION_SIZE
            ; mov QWORD [r12 + OFF_OBS_CURSOR], r10
        );
    }

    fn obs_registers_pre(&mut self, row: &JoltInstructionRow) {
        self.obs_reload();
        for (slot, register) in [
            (OBS_RS1, row.operands.rs1),
            (OBS_RS2, row.operands.rs2),
            (OBS_RD_PRE, row.operands.rd),
        ] {
            match register {
                // x0 reads as zero, matching normalize_register_value.
                None | Some(0) => dynasm!(self.ops
                    ; .arch x64
                    ; xor rax, rax
                    ; mov QWORD [r10 + slot], rax
                ),
                Some(r) => dynasm!(self.ops
                    ; .arch x64
                    ; mov rax, QWORD [r12 + reg_offset(r)]
                    ; mov QWORD [r10 + slot], rax
                ),
            }
        }
    }

    /// Record mode: store a statically known rd post-value (control-flow rows
    /// write their observation before transferring, so their post-value must be
    /// known without executing the template; for Jal/Jalr it is the link).
    fn obs_rd_post_static(&mut self, row: &JoltInstructionRow, value: i64) {
        self.obs_reload();
        let value = match row.operands.rd {
            None | Some(0) => 0,
            Some(_) => value,
        };
        dynasm!(self.ops
            ; .arch x64
            ; mov rax, QWORD value
            ; mov QWORD [r10 + OBS_RD_POST], rax
        );
    }

    fn obs_rd_post(&mut self, row: &JoltInstructionRow) {
        self.obs_reload();
        match row.operands.rd {
            None | Some(0) => dynasm!(self.ops
                ; .arch x64
                ; xor rax, rax
                ; mov QWORD [r10 + OBS_RD_POST], rax
            ),
            Some(r) => dynasm!(self.ops
                ; .arch x64
                ; mov rax, QWORD [r12 + reg_offset(r)]
                ; mov QWORD [r10 + OBS_RD_POST], rax
            ),
        }
    }
}

impl DynasmEmitter {
    fn emit_row_template(
        e: &mut Emitter,
        row: &JoltInstructionRow,
    ) -> Result<EmitOutcome, TraceError> {
        use JoltInstructionKind as K;

        // Decline before any bytes are emitted: `EmitterSet` requires a
        // declining emitter to leave the assembly untouched (it asserts the
        // offset), so the next emitter in the set can claim the row cleanly.
        if matches!(row.instruction_kind, K::Noop(_)) {
            return Ok(EmitOutcome::Unsupported);
        }

        // Field-inline rows need the interpreter's field unit; this backend
        // deliberately does not implement them. Decline before the row prelude
        // or observations so another emitter can safely handle them.
        #[cfg(feature = "field-inline")]
        if matches!(
            row.instruction_kind,
            K::FieldAdd(_)
                | K::FieldSub(_)
                | K::FieldMul(_)
                | K::FieldInv(_)
                | K::FieldAssertEq(_)
                | K::FieldLoadAccumulateFromRegister(_)
                | K::FieldAssertZero(_)
                | K::FieldLoadImm(_)
                | K::FieldLoadAccumulateFromMemory(_)
                | K::FieldAdviceLimb(_)
        ) {
            return Ok(EmitOutcome::Unsupported);
        }

        dynasm!(e.ops ; .arch x64 ; inc r14);

        // Record mode brackets each row's template with value capture. Rows that
        // transfer control never reach code emitted after their template, so
        // theirs is written up front: branches have no destination, and Jal/Jalr
        // post-values are the statically known link.
        let record = e.mode.observes();
        let transfers_control = matches!(
            row.instruction_kind,
            K::Beq(_)
                | K::Bne(_)
                | K::Blt(_)
                | K::Bge(_)
                | K::BltU(_)
                | K::BgeU(_)
                | K::Jal(_)
                | K::Jalr(_)
                | K::Success(_)
                | K::Panic(_)
        );
        if record {
            e.obs_open(e.row_index);
            e.obs_registers_pre(row);
            if transfers_control {
                let link = match row.instruction_kind {
                    K::Jal(_) | K::Jalr(_) | K::Success(_) | K::Panic(_) => link_value(row),
                    _ => 0,
                };
                e.obs_rd_post_static(row, link);
                e.obs_close();
            }
        }

        match &row.instruction_kind {
            K::Add(_) => Self::emit_alu_rr(e, row, AluRR::Add),
            K::Sub(_) => Self::emit_alu_rr(e, row, AluRR::Sub),
            K::And(_) => Self::emit_alu_rr(e, row, AluRR::And),
            K::Or(_) => Self::emit_alu_rr(e, row, AluRR::Or),
            K::Xor(_) => Self::emit_alu_rr(e, row, AluRR::Xor),
            K::Mul(_) => Self::emit_alu_rr(e, row, AluRR::Mul),
            K::AddW(_) => Self::emit_alu_rr_w(e, row, AluRR::Add),
            K::SubW(_) => Self::emit_alu_rr_w(e, row, AluRR::Sub),
            K::MulW(_) => Self::emit_alu_rr_w(e, row, AluRR::Mul),
            K::AddiW(_) => Self::emit_alu_ri_w(e, row, AluRR::Add),
            K::MulIW(_) => Self::emit_alu_ri_w(e, row, AluRR::Mul),
            K::Addi(_) => Self::emit_alu_ri(e, row, AluRR::Add),
            K::AndI(_) => Self::emit_alu_ri(e, row, AluRR::And),
            K::OrI(_) => Self::emit_alu_ri(e, row, AluRR::Or),
            K::XorI(_) => Self::emit_alu_ri(e, row, AluRR::Xor),
            K::MulI(_) => Self::emit_alu_ri(e, row, AluRR::Mul),

            K::MulHU(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops ; .arch x64 ; mul rcx);
                e.store_rd(RDX, row.operands.rd);
            }

            K::SltU(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.cmp_reg_operand(RAX, row.operands.rs2);
                e.set_cc_less(false, row.operands.rd);
            }
            K::SltI(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_imm(RCX, row.operands.imm as i64);
                dynasm!(e.ops ; .arch x64 ; cmp rax, rcx);
                e.set_cc_less(true, row.operands.rd);
            }
            K::SltIU(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_imm(RCX, row.operands.imm as i64);
                dynasm!(e.ops ; .arch x64 ; cmp rax, rcx);
                e.set_cc_less(false, row.operands.rd);
            }

            K::Lui(_) => {
                e.load_imm(RAX, row.operands.imm as i64);
                e.store_rd(RAX, row.operands.rd);
            }
            K::Auipc(_) => {
                let value = (row.address as i64).wrapping_add(row.operands.imm as i64);
                e.load_imm(RAX, value);
                e.store_rd(RAX, row.operands.rd);
            }

            K::Pow2(_) => {
                // rd = 1 << (x[rs1] % 64); shl's cl masking is exactly mod 64.
                e.load_reg(RCX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; mov eax, 1 ; shl rax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualShiftRightBitmask(_) => {
                e.load_reg(RCX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; mov rax, -1 ; shl rax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualShiftRightBitmaskW(_) => {
                // rd = (1 << 32) - (1 << (x[rs1] & 31)) — bits [31:shift] set.
                // 32-bit shl masks cl mod 32 and zero-extends into rax.
                e.load_reg(RCX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; mov eax, -1 ; shl eax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSignExtendWord(_) => {
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; movsxd rax, eax);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualZeroExtendWord(_) => {
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; mov eax, eax);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSrai(_) => {
                // Shift amount = imm.trailing_zeros() (imm is a bitmask);
                // wrapping_shr semantics = mod 64.
                let shift = ((row.operands.imm as u64).trailing_zeros() % 64) as i8;
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; sar rax, shift);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSrli(_) => {
                let shift = ((row.operands.imm as u64).trailing_zeros() % 64) as i8;
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; shr rax, shift);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSrl(_) => {
                // Shift = x[rs2].trailing_zeros(); tzcnt(0) = 64 → shr masks to
                // 0, matching wrapping_shr(64). Requires BMI1 (checked once).
                e.load_reg(RCX, row.operands.rs2);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; tzcnt rcx, rcx ; shr rax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSrlw(_) => {
                // rd = sext32((x[rs1] as u32) >> tz(x[rs2])); the W bitmask
                // producer guarantees tz(x[rs2]) ≤ 31, within shr's cl mod 32.
                e.load_reg(RCX, row.operands.rs2);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; tzcnt rcx, rcx ; shr eax, cl ; movsxd rax, eax);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSraw(_) => {
                e.load_reg(RCX, row.operands.rs2);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; tzcnt rcx, rcx ; sar eax, cl ; movsxd rax, eax);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSrliw(_) => {
                let shift = (row.operands.imm as u64).trailing_zeros();
                // x86 masks shift counts modulo 32, so fold empty word masks here.
                if shift < 32 {
                    e.load_reg(RAX, row.operands.rs1);
                    dynasm!(e.ops ; .arch x64 ; shr eax, shift as i8 ; movsxd rax, eax);
                } else {
                    dynasm!(e.ops ; .arch x64 ; xor eax, eax);
                }
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSraiw(_) => {
                let shift = ((row.operands.imm as u64).trailing_zeros() % 32) as i8;
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; sar eax, shift ; movsxd rax, eax);
                e.store_rd(RAX, row.operands.rd);
            }
            K::WindowMaskW(_) => {
                e.load_reg(RCX, row.operands.rs1);
                e.load_imm(RAX, row.operands.imm as i64);
                dynasm!(e.ops
                    ; .arch x64
                    ; add rcx, rax
                    ; and ecx, 4
                    ; shl ecx, 3
                    ; mov eax, -1
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::WindowMaskB(_) => {
                e.load_reg(RCX, row.operands.rs1);
                e.load_imm(RAX, row.operands.imm as i64);
                dynasm!(e.ops
                    ; .arch x64
                    ; add rcx, rax
                    ; and ecx, 7
                    ; shl ecx, 3
                    ; mov eax, 0xFF
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::WindowMaskH(_) => {
                // rd = 0xFFFF << (8 * ((x[rs1] + imm) & 6)): byte mask of the
                // addressed halfword's lane within its containing doubleword.
                // Bit 0 is ignored; the sequence's floor-addressed rows reject
                // an odd address.
                e.load_reg(RCX, row.operands.rs1);
                e.load_imm(RAX, row.operands.imm as i64);
                dynasm!(e.ops
                    ; .arch x64
                    ; add rcx, rax
                    ; and ecx, 6
                    ; shl ecx, 3
                    ; mov eax, 0xFFFF
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::ShiftDataB(_) => {
                // rd = (x[rs1] & 0xFF) << (8 * (ea & 7)): the store byte moved
                // into its lane within the containing doubleword (rs1 holds
                // the store value, ea = x[rs2] + imm).
                Self::emit_shift_data_address(e, row);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops
                    ; .arch x64
                    ; and ecx, 7
                    ; shl ecx, 3
                    ; movzx eax, al
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::ShiftDataH(_) => {
                // rd = (x[rs1] & 0xFFFF) << (8 * (ea & 6)): the store halfword
                // moved into its lane. Bit 0 of the address is ignored; the
                // sequence's floor-addressed rows reject an odd address.
                Self::emit_shift_data_address(e, row);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops
                    ; .arch x64
                    ; and ecx, 6
                    ; shl ecx, 3
                    ; movzx eax, ax
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::ShiftDataW(_) => {
                // rd = (x[rs1] & 0xFFFFFFFF) << (8 * (ea & 4)): the store word
                // moved into its lane. Bits 0-1 of the address are ignored;
                // the sequence's floor-addressed rows reject a misaligned one.
                Self::emit_shift_data_address(e, row);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops
                    ; .arch x64
                    ; and ecx, 4
                    ; shl ecx, 3
                    ; mov eax, eax
                    ; shl rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::Pext(_) => {
                // rd = pext(x[rs1], x[rs2]), zero-extended. Requires BMI2
                // (checked once).
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops ; .arch x64 ; pext rax, rax, rcx);
                e.store_rd(RAX, row.operands.rd);
            }
            K::PextSigned(_) => {
                // rd = pext(x[rs1], x[rs2]) sign-extended by the extracted
                // window's top bit: shift the pc packed bits to the top, then
                // arithmetic-shift back down. cl = -pc ≡ 64-pc (mod 64), so
                // pc = 0 shifts the zero pext by 0 and pc = 64 is the
                // identity, both matching the reference. Requires
                // BMI2/POPCNT (checked once).
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; pext rax, rax, rcx
                    ; popcnt rcx, rcx
                    ; neg ecx
                    ; shl rax, cl
                    ; sar rax, cl
                );
                e.store_rd(RAX, row.operands.rd);
            }

            K::Beq(_) => Self::emit_branch(e, row, Cc::Eq),
            K::Bne(_) => Self::emit_branch(e, row, Cc::Ne),
            K::Blt(_) => Self::emit_branch(e, row, Cc::LtSigned),
            K::Bge(_) => Self::emit_branch(e, row, Cc::GeSigned),
            K::BltU(_) => Self::emit_branch(e, row, Cc::LtUnsigned),
            K::BgeU(_) => Self::emit_branch(e, row, Cc::GeUnsigned),

            K::Jal(_) => {
                e.load_imm(RAX, link_value(row));
                e.store_rd(RAX, row.operands.rd);
                let target = (row.address as i64).wrapping_add(row.operands.imm as i64) as u64;
                if target == row.address as u64 {
                    e.exit_at(target, ExitReason::Stalled);
                } else {
                    let label = e.label_for(target);
                    dynasm!(e.ops ; .arch x64 ; jmp =>label);
                }
            }
            K::Jalr(_) => {
                // target = (x[rs1] + imm) & !1, computed before the link write
                // (rs1 may alias rd).
                e.load_reg(RAX, row.operands.rs1);
                e.load_imm(RCX, row.operands.imm as i64);
                dynasm!(e.ops ; .arch x64 ; add rax, rcx ; and rax, -2);
                e.load_imm(RCX, link_value(row));
                e.store_rd(RCX, row.operands.rd);
                if row.self_jump_repeats() {
                    dynasm!(e.ops ; .arch x64 ; mov rcx, QWORD row.address as i64 ; cmp rax, rcx ; jne >go);
                    e.exit_at(row.address as u64, ExitReason::Stalled);
                    dynasm!(e.ops ; .arch x64 ; go:);
                }
                e.dispatch();
            }
            K::Success(_) => Self::emit_halt(e, row, ExitReason::HaltedSuccess),
            K::Panic(_) => Self::emit_halt(e, row, ExitReason::HaltedPanic),

            K::Ld(_) => Self::emit_load_doubleword(e, row),
            K::Sd(_) => Self::emit_store_doubleword(e, row),
            K::LoadB(_) => Self::emit_floor_load(e, row, FloorAlignment::Byte),
            K::LoadH(_) => Self::emit_floor_load(e, row, FloorAlignment::Halfword),
            K::LoadW(_) => Self::emit_floor_load(e, row, FloorAlignment::Word),
            K::StoreB(_) => Self::emit_floor_store(e, row, FloorAlignment::Byte),
            K::StoreH(_) => Self::emit_floor_store(e, row, FloorAlignment::Halfword),
            K::StoreW(_) => Self::emit_floor_store(e, row, FloorAlignment::Word),

            K::AssertLte(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; cmp rax, rcx
                    ; jbe >ok
                    ; mov rsi, 2
                    ; mov rdx, rax
                );
                e.call_helper(helpers::assert_failed as *const () as usize);
                dynasm!(e.ops ; .arch x64 ; ok:);
            }

            K::Slt(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.cmp_reg_operand(RAX, row.operands.rs2);
                e.set_cc_less(true, row.operands.rd);
            }
            K::Andn(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops ; .arch x64 ; not rcx ; and rax, rcx);
                e.store_rd(RAX, row.operands.rd);
            }
            K::Pow2I(_) => {
                let value = 1i64 << ((row.operands.imm as u64) % 64);
                e.load_imm(RAX, value);
                e.store_rd(RAX, row.operands.rd);
            }
            K::Pow2IW(_) => {
                let value = 1i64 << ((row.operands.imm as u64) % 32);
                e.load_imm(RAX, value);
                e.store_rd(RAX, row.operands.rd);
            }
            K::Pow2W(_) => {
                e.load_reg(RCX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; and ecx, 31 ; mov eax, 1 ; shl rax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::MovSign(_) => {
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; sar rax, 63);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualRev8W(_) => {
                // Byte-reverse each 32-bit half independently: bswap swaps all 8
                // bytes (including the halves); ror 32 swaps the halves back.
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; bswap rax ; ror rax, 32);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualRotri(_) => {
                let shift = (((row.operands.imm as u64).trailing_zeros()) % 64) as i8;
                e.load_reg(RAX, row.operands.rs1);
                if shift != 0 {
                    dynasm!(e.ops ; .arch x64 ; ror rax, shift);
                }
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualRotriw(_) => {
                // 32-bit rotate, result zero-extended (NOT sign-extended);
                // shift = tz(imm).min(32), and a u32 rotate by 32 is the identity.
                let shift = ((row.operands.imm as u64).trailing_zeros().min(32) & 31) as i8;
                e.load_reg32(RAX, row.operands.rs1);
                if shift != 0 {
                    dynasm!(e.ops ; .arch x64 ; ror eax, shift);
                }
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualShiftRightBitmaski(_) => {
                let shift = (row.operands.imm as u64) % 64;
                let value = (((1u128 << (64 - shift)) - 1) << shift) as u64 as i64;
                e.load_imm(RAX, value);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualSra(_) => {
                // Arithmetic sibling of VirtualSrl: shift = tz(x[rs2]), tzcnt(0)=64
                // -> sar masks to 0, matching wrapping_shr(64).
                e.load_reg(RCX, row.operands.rs2);
                e.load_reg(RAX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; tzcnt rcx, rcx ; sar rax, cl);
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualXorRot32(_) => Self::emit_xor_rot(e, row, 32),
            K::VirtualXorRot24(_) => Self::emit_xor_rot(e, row, 24),
            K::VirtualXorRot16(_) => Self::emit_xor_rot(e, row, 16),
            K::VirtualXorRot63(_) => Self::emit_xor_rot(e, row, 63),
            K::VirtualXorRot2(_) => Self::emit_xor_rot(e, row, 2),
            K::VirtualXorRot61(_) => Self::emit_xor_rot(e, row, 61),
            K::VirtualXorRotW16(_) => Self::emit_xor_rotw(e, row, 16),
            K::VirtualXorRotW12(_) => Self::emit_xor_rotw(e, row, 12),
            K::VirtualXorRotW8(_) => Self::emit_xor_rotw(e, row, 8),
            K::VirtualXorRotW7(_) => Self::emit_xor_rotw(e, row, 7),
            K::VirtualXorRotW22(_) => Self::emit_xor_rotw(e, row, 22),
            K::VirtualXorRotW19(_) => Self::emit_xor_rotw(e, row, 19),
            K::VirtualXorRotW6(_) => Self::emit_xor_rotw(e, row, 6),
            K::VirtualXorRotL1(_) => {
                // Keccak theta-D: `x[rs1] ^ x[rs2].rotate_left(1)` — the rotation
                // applies to rs2 before the xor, unlike the (a ^ b).ror(n) family.
                e.load_reg(RAX, row.operands.rs2);
                e.load_reg(RCX, row.operands.rs1);
                dynasm!(e.ops ; .arch x64 ; rol rax, 1 ; xor rax, rcx);
                e.store_rd(RAX, row.operands.rd);
            }
            K::AssertEq(_) => {
                // imm == 0: hard assert. imm != 0: "spoil" mode, warn-and-continue
                // in the interpreter; a no-op here (registers unaffected).
                if row.operands.imm == 0 {
                    e.load_reg(RAX, row.operands.rs1);
                    e.load_reg(RCX, row.operands.rs2);
                    dynasm!(e.ops
                        ; .arch x64
                        ; cmp rax, rcx
                        ; je >ok
                        ; mov rsi, 3
                        ; mov rdx, rax
                    );
                    e.call_helper(helpers::assert_failed as *const () as usize);
                    dynasm!(e.ops ; .arch x64 ; ok:);
                }
            }
            K::AssertValidDiv0(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; test rax, rax
                    ; jnz >ok
                    ; cmp rcx, -1
                    ; je >ok
                    ; mov rsi, 4
                    ; mov rdx, rcx
                );
                e.call_helper(helpers::assert_failed as *const () as usize);
                dynasm!(e.ops ; .arch x64 ; ok:);
            }
            K::AssertValidUnsignedRemainder(_) => {
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; test rcx, rcx
                    ; jz >ok
                    ; cmp rax, rcx
                    ; jb >ok
                    ; mov rsi, 5
                    ; mov rdx, rax
                );
                e.call_helper(helpers::assert_failed as *const () as usize);
                dynasm!(e.ops ; .arch x64 ; ok:);
            }
            K::AssertMulUNoOverflow(_) => {
                // (x[rs1] as u64) * (x[rs2] as u64) must not overflow: unsigned
                // mul leaves the high half in rdx.
                e.load_reg(RAX, row.operands.rs1);
                e.load_reg(RCX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; mul rcx
                    ; test rdx, rdx
                    ; jz >ok
                    ; mov rsi, 6
                    ; mov rdx, rax
                );
                e.call_helper(helpers::assert_failed as *const () as usize);
                dynasm!(e.ops ; .arch x64 ; ok:);
            }
            K::VirtualNegateIf(_) => {
                e.load_reg(RCX, row.operands.rs1);
                e.load_reg(RAX, row.operands.rs2);
                dynasm!(e.ops
                    ; .arch x64
                    ; mov rdx, rax
                    ; neg rdx
                    ; test rcx, rcx
                    ; cmovs rax, rdx
                );
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualAdviceLoad(_) => {
                // num_bytes is a static row immediate (1, 2, 4 or 8); the helper
                // errors on tape exhaustion (interpreter panics there).
                if e.mode == EmitMode::Replay {
                    e.seed_take(RAX);
                } else {
                    let num_bytes = (row.operands.imm as u64) as i32;
                    dynasm!(e.ops ; .arch x64 ; mov rsi, num_bytes);
                    e.call_helper(helpers::advice_read as *const () as usize);
                    if e.mode == EmitMode::Seed {
                        e.seed_append(RAX);
                    }
                }
                e.store_rd(RAX, row.operands.rd);
            }
            K::VirtualAdvice(_) => {
                // The value comes from this group's advice slots, filled before
                // the group's first row ran; slots are consumed in row order.
                // A group without an advice computation has no values to read
                // (the slots still hold a previous group's), so refuse at
                // compile time rather than emit a stale-slot read.
                if !e.advice_ready {
                    return Err(TraceError::Backend(
                        "VirtualAdvice row in a group without an advice computation",
                    ));
                }
                let slot = e.advice_slot;
                if slot >= super::super::state::ADVICE_SLOTS {
                    return Err(TraceError::Backend(
                        "too many VirtualAdvice rows in one group",
                    ));
                }
                e.advice_slot += 1;
                if e.mode == EmitMode::Replay {
                    e.seed_take(RAX);
                } else {
                    dynasm!(e.ops ; .arch x64 ; mov rax, QWORD [r12 + advice_slot_offset(slot)]);
                    if e.mode == EmitMode::Seed {
                        e.seed_append(RAX);
                    }
                }
                e.store_rd(RAX, row.operands.rd);
            }

            K::Fence(_) => {}

            K::VirtualHostIO(_) => {
                // A host call writes no register and has no RAM-access row;
                // what it appends to the tape reaches later rows only through
                // `VirtualAdviceLoad`, which replay answers from the log.
                if e.mode != EmitMode::Replay {
                    e.call_helper(helpers::host_io as *const () as usize);
                }
            }

            // Every other final kind is implemented above; `Noop` never appears
            // in executable bytecode and was declined before any emission (the
            // early return above), so this arm only completes the match.
            K::Noop(_) => return Ok(EmitOutcome::Unsupported),
            // Declined before any emission above. Keep these variants explicit
            // so new instruction kinds still require an emitter decision.
            #[cfg(feature = "field-inline")]
            K::FieldAdd(_)
            | K::FieldSub(_)
            | K::FieldMul(_)
            | K::FieldInv(_)
            | K::FieldAssertEq(_)
            | K::FieldLoadAccumulateFromRegister(_)
            | K::FieldAssertZero(_)
            | K::FieldLoadImm(_)
            | K::FieldLoadAccumulateFromMemory(_)
            | K::FieldAdviceLimb(_) => return Ok(EmitOutcome::Unsupported),
        }
        if record && !transfers_control {
            e.obs_rd_post(row);
            e.obs_close();
        }
        Ok(EmitOutcome::Emitted)
    }
}
