//! Safety properties of the generated code (spec AC11 / invariant 6).

#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
#![expect(clippy::expect_used, clippy::panic)]

use common::constants::{RAM_START_ADDRESS, REGISTER_COUNT, STACK_CANARY_SIZE};
use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};
use jolt_platform::JOLT_ADVICE_WRITE_CALL_ID;
use jolt_program::execution::{
    ChunkedExecutionBackend, ExecutionBackend, JoltProgram, TraceError, TraceInputs,
};
use jolt_program::expand::{expand_instruction, ExpansionAllocator};
use jolt_riscv::instructions::{VirtualAdviceLoad, VirtualHostIO};
use jolt_riscv::{
    JoltInstructionKind as Kind, JoltInstructionRow, NormalizedOperands, RamAccess, RamWrite,
    RV64IMAC_JOLT,
};
use jolt_tracer_x86::harness::{
    compile_program, memory_config, run_program, single_row_program, terminal_row, ExitReason,
    Outcome, SCRATCH_START, TEST_ADDR,
};
use jolt_tracer_x86::{RunOutput, X86TracerBackend};
use tracer::instruction::Instruction;

const REGS: usize = REGISTER_COUNT as usize;

fn row(kind: Kind, rs1: Option<u8>, rd: Option<u8>, imm: i128) -> JoltInstructionRow {
    JoltInstructionRow {
        instruction_kind: kind,
        address: TEST_ADDR as usize,
        operands: NormalizedOperands {
            rs1,
            rs2: None,
            rd,
            imm,
        },
        virtual_sequence_remaining: None,
        is_first_in_sequence: true,
        is_compressed: false,
    }
}

#[test]
fn rejects_register_offsets_outside_the_guest_register_file() {
    for (rs1, rs2, rd) in [
        (REGISTER_COUNT, 2, 3),
        (1, REGISTER_COUNT, 3),
        (1, 2, REGISTER_COUNT),
    ] {
        let mut add = row(Kind::ADD, Some(rs1), Some(rd), 0);
        add.operands.rs2 = Some(rs2);
        assert!(matches!(
            compile_program(&single_row_program(add)),
            Err(TraceError::Backend("integer register index out of range"))
        ));
    }
}

/// The mapping holding generated code must be executable and not writable.
/// dynasm-rs assembles into a read-write mapping and flips it to read-execute
/// on finalize; this asserts the flip actually happened in the running
/// process rather than trusting the library.
#[test]
fn generated_code_mapping_is_not_writable() {
    let program = single_row_program(row(Kind::ADDI, Some(1), Some(2), 7));
    // The artifact must stay alive: dropping it unmaps the very region whose
    // permissions we are asserting.
    let compiled = compile_program(&program).expect("compile failed");
    let address = compiled.code_address();

    let maps = std::fs::read_to_string("/proc/self/maps").expect("cannot read /proc/self/maps");
    let mut found = None;
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let Some(range) = fields.next() else { continue };
        let Some(perms) = fields.next() else { continue };
        let Some((start, end)) = range.split_once('-') else {
            continue;
        };
        let (Ok(start), Ok(end)) = (
            usize::from_str_radix(start, 16),
            usize::from_str_radix(end, 16),
        ) else {
            continue;
        };
        if (start..end).contains(&address) {
            found = Some(perms.to_string());
            break;
        }
    }

    let perms = found.unwrap_or_else(|| {
        panic!("no /proc/self/maps entry contains the generated code at {address:#x}")
    });
    assert!(
        perms.contains('x'),
        "generated code mapping is not executable: {perms}"
    );
    assert!(
        !perms.contains('w'),
        "generated code mapping is writable and executable (W^X violated): {perms}"
    );
}

/// The end of the harness layout's RAM domain, where the memory plane ends,
/// and an address far past it, still in the RAM region so it is not routed
/// to the device helpers: the bounds check is what must catch both.
fn out_of_bounds_addresses() -> [u64; 2] {
    let ram_size = MemoryLayout::new(&memory_config())
        .ram_size()
        .expect("RAM size");
    [
        RAM_START_ADDRESS + ram_size,
        RAM_START_ADDRESS + (1u64 << 40),
    ]
}

/// A load at or past the end of the RAM domain must produce the defined
/// out-of-bounds exit, not a host segfault.
#[test]
fn out_of_bounds_load_reports_a_fault() {
    let program = single_row_program(row(Kind::LD, Some(1), Some(2), 0));
    for address in out_of_bounds_addresses() {
        let mut pre = [0u64; REGS];
        pre[1] = address;
        let outcome = run_program(&program, &pre, &[], &[]).expect("run should not error");
        assert_eq!(
            outcome.exit,
            ExitReason::FaultOutOfBounds as u64,
            "expected the out-of-bounds exit reason, got {} ({:?})",
            outcome.exit,
            outcome.helper_error
        );
        assert_eq!(
            outcome.fault_addr, address,
            "the faulting guest address should be reported"
        );
    }
}

/// A store there must likewise be caught rather than corrupting host memory.
#[test]
fn out_of_bounds_store_reports_a_fault() {
    let mut store = row(Kind::SD, Some(1), None, 0);
    store.operands.rs2 = Some(3);
    let program = single_row_program(store);
    for address in out_of_bounds_addresses() {
        let mut pre = [0u64; REGS];
        pre[1] = address;
        pre[3] = 0xdead_beef;
        let outcome = run_program(&program, &pre, &[], &[]).expect("run should not error");
        assert_eq!(
            outcome.exit,
            ExitReason::FaultOutOfBounds as u64,
            "expected the out-of-bounds exit reason, got {} ({:?})",
            outcome.exit,
            outcome.helper_error
        );
        assert_eq!(outcome.fault_addr, address);
    }
}

/// Run a single `SD` of `0xdead_beef` to `address` in the harness layout.
fn store_to(address: u64) -> Outcome {
    let mut store = row(Kind::SD, Some(1), None, 0);
    store.operands.rs2 = Some(3);
    let program = single_row_program(store);
    let mut pre = [0u64; REGS];
    pre[1] = address;
    pre[3] = 0xdead_beef;
    run_program(&program, &pre, &[], &[]).expect("run should not error")
}

fn harness_stack_end() -> u64 {
    JoltDevice::new(&memory_config()).memory_layout.stack_end
}

/// A value-changing store into the canary must fault before mutation.
#[test]
fn store_into_stack_canary_reports_a_fault() {
    let stack_end = harness_stack_end();
    let last_doubleword = stack_end + STACK_CANARY_SIZE - 8;
    for address in [stack_end, stack_end + 8, last_doubleword] {
        let outcome = store_to(address);
        assert_eq!(
            outcome.exit,
            ExitReason::FaultHelper as u64,
            "store to {address:#x}: expected the helper-fault exit reason, got {} ({:?})",
            outcome.exit,
            outcome.helper_error
        );
        let message = outcome.helper_error.expect("a helper error message");
        assert!(
            message.contains("Stack overflow")
                && message.contains("stack canary region")
                && message.contains(&format!("{address:#X}")),
            "unexpected helper error: {message}"
        );
    }
}

/// The doublewords on either side of the canary are ordinary RAM: the check
/// must not reject the top of the program image or the bottom of the stack.
#[test]
fn stores_next_to_stack_canary_succeed() {
    let stack_end = harness_stack_end();
    for address in [stack_end - 8, stack_end + STACK_CANARY_SIZE] {
        let outcome = store_to(address);
        assert_eq!(
            outcome.exit,
            ExitReason::HaltedSuccess as u64,
            "store to {address:#x}: expected the terminal halt, got {} ({:?})",
            outcome.exit,
            outcome.helper_error
        );
    }
}

/// An aligned address inside the text span but between compiled group starts
/// must take the jump-table filler path and report the bad target.
#[test]
fn in_range_unmapped_jump_reports_bad_target() {
    let program = single_row_program(row(Kind::JALR, Some(1), None, 0));
    let mut pre = [0u64; REGS];
    pre[1] = TEST_ADDR + 2;

    let outcome = run_program(&program, &pre, &[], &[]).expect("run should not error");
    assert_eq!(
        outcome.exit,
        ExitReason::FaultBadJumpTarget as u64,
        "expected the bad-jump exit reason, got {} ({:?})",
        outcome.exit,
        outcome.helper_error
    );
    assert_eq!(outcome.fault_addr, TEST_ADDR + 2);
}

/// A static branch whose target has no compiled group must compile: it
/// executes normally when not taken and reports the bad target when taken.
#[test]
fn static_branch_to_unmapped_target_faults_only_when_taken() {
    let target = TEST_ADDR + 12;
    let program = single_row_program(row(Kind::BEQ, Some(1), None, (target - TEST_ADDR).into()));
    for (x1, exit) in [
        (1, ExitReason::HaltedSuccess),
        (0, ExitReason::FaultBadJumpTarget),
    ] {
        let mut pre = [0u64; REGS];
        pre[1] = x1;
        let outcome = run_program(&program, &pre, &[], &[]).expect("run should not error");
        assert_eq!(
            outcome.exit, exit as u64,
            "x1 = {x1}: unexpected exit reason ({:?})",
            outcome.helper_error
        );
        if exit == ExitReason::FaultBadJumpTarget {
            assert_eq!(outcome.fault_addr, target);
        }
    }
}

#[test]
fn code_stores_accept_the_old_value_and_reject_changes() {
    let mut store = row(Kind::SD, Some(1), None, 0);
    store.operands.rs2 = Some(3);
    let program = single_row_program(store);
    let mut pre = [0u64; REGS];
    pre[1] = TEST_ADDR;
    // The synthetic harness initializes this word to zero.
    let unchanged = run_program(&program, &pre, &[], &[]).expect("run unchanged code store");
    assert_eq!(unchanged.exit, ExitReason::HaltedSuccess as u64);
    pre[3] = 1;
    let changed = run_program(&program, &pre, &[], &[]).expect("run changed code store");
    assert_eq!(changed.exit, ExitReason::FaultHelper as u64);
    assert!(changed
        .helper_error
        .expect("code-store error")
        .contains("protected doubleword"));
}

#[test]
fn slow_load_rejects_addresses_below_the_lowest_mapped_word() {
    let program = single_row_program(row(Kind::LD, Some(1), Some(2), 0));
    let mut pre = [0u64; REGS];
    let lowest = JoltDevice::new(&memory_config())
        .memory_layout
        .get_lowest_address();
    pre[1] = lowest;
    let accepted = run_program(&program, &pre, &[], &[]).expect("run lowest load");
    assert_eq!(accepted.exit, ExitReason::HaltedSuccess as u64);
    assert_eq!(accepted.regs[2], 0);
    for address in [0, lowest - 8] {
        pre[1] = address;
        let rejected = run_program(&program, &pre, &[], &[]).expect("run low load");
        assert_eq!(rejected.exit, ExitReason::FaultHelper as u64);
        assert!(rejected
            .helper_error
            .expect("low-load error")
            .contains("I/O underflow"));
    }
}

/// Every load kind reads zero from an untouched word at either end of the
/// I/O gap and at the last word of the RAM domain.
#[test]
fn loads_read_zero_from_untouched_gap_and_padding_words() {
    let layout = MemoryLayout::new(&memory_config());
    let domain_end = RAM_START_ADDRESS + layout.ram_size().expect("RAM size");
    for kind in [
        Kind::LD,
        Kind::VirtualLoadB,
        Kind::VirtualLoadH,
        Kind::VirtualLoadW,
    ] {
        let program = single_row_program(row(kind, Some(1), Some(2), 0));
        for address in [layout.io_end, RAM_START_ADDRESS - 8, domain_end - 8] {
            let mut pre = [0u64; REGS];
            pre[1] = address;
            pre[2] = u64::MAX;
            let outcome = run_program(&program, &pre, &[], &[]).expect("run load");
            assert_eq!(
                outcome.exit,
                ExitReason::HaltedSuccess as u64,
                "{kind:?} at {address:#x}: {:?}",
                outcome.helper_error
            );
            assert_eq!(outcome.regs[2], 0, "{kind:?} at {address:#x}");
        }
    }
}

/// A store below `lowest_address` fails with the interpreter's message for
/// the same store.
#[test]
fn device_stores_below_the_lowest_mapped_word_fault() {
    let address = JoltDevice::new(&memory_config())
        .memory_layout
        .get_lowest_address()
        - 8;
    let outcome = store_to(address);
    assert_eq!(
        outcome.exit,
        ExitReason::FaultHelper as u64,
        "expected the helper-fault exit reason, got {} ({:?})",
        outcome.exit,
        outcome.helper_error
    );
    let message = outcome.helper_error.expect("a helper error message");
    assert!(
        message.contains(&format!(
            "Illegal device store: Unknown memory mapping: {address:#X}"
        )),
        "unexpected helper error: {message}"
    );
}

/// Host calls read what the guest stored in the I/O gap, including its last
/// bytes and a range continuing into RAM.
#[test]
fn host_calls_read_values_stored_in_the_io_gap() {
    const VALUE: u64 = 0x8877_6655_4433_2211;
    let mut store = row(Kind::SD, Some(1), None, 0);
    store.operands.rs2 = Some(3);
    let mut host_io = row(Kind::VirtualHostIO(VirtualHostIO(())), None, None, 0);
    host_io.address += 4;
    let program = JoltProgram::from_parts(
        Vec::new(),
        vec![store, host_io, terminal_row(TEST_ADDR + 8)],
        Vec::new(),
        RAM_START_ADDRESS + 1024,
        TEST_ADDR,
    );
    for (ptr, tape) in [
        (RAM_START_ADDRESS - 8, VALUE.to_le_bytes().to_vec()),
        (
            RAM_START_ADDRESS - 4,
            [0x55, 0x66, 0x77, 0x88, 0, 0, 0, 0].to_vec(),
        ),
    ] {
        let mut pre = [0u64; REGS];
        pre[1] = RAM_START_ADDRESS - 8;
        pre[3] = VALUE;
        pre[10] = u64::from(JOLT_ADVICE_WRITE_CALL_ID);
        pre[11] = ptr;
        pre[12] = 8;
        let outcome = run_program(&program, &pre, &[], &[]).expect("run host read");
        assert_eq!(
            outcome.exit,
            ExitReason::HaltedSuccess as u64,
            "{:?}",
            outcome.helper_error
        );
        assert_eq!(outcome.advice_tape, tape, "range at {ptr:#x}");
    }
}

#[test]
fn advice_write_follows_guest_load_bounds() {
    let layout = JoltDevice::new(&memory_config()).memory_layout;
    let domain_end = RAM_START_ADDRESS + layout.ram_size().expect("RAM size");
    let program = single_row_program(row(Kind::VirtualHostIO(VirtualHostIO(())), None, None, 0));
    for (address, tape) in [
        (layout.get_lowest_address() - 1, None),
        (layout.get_lowest_address(), Some(0)),
        (layout.io_end, Some(0)),
        (RAM_START_ADDRESS - 1, Some(0)),
        (SCRATCH_START, Some(0xab)),
        (layout.heap_end, Some(0)),
        (domain_end - 1, Some(0)),
        (domain_end, None),
    ] {
        let mut pre = [0u64; REGS];
        pre[10] = u64::from(JOLT_ADVICE_WRITE_CALL_ID);
        pre[11] = address;
        pre[12] = 1;
        let outcome = run_program(&program, &pre, &[0xab], &[]).expect("run advice write");
        assert_eq!(
            outcome.exit,
            ExitReason::HaltedSuccess as u64,
            "address {address:#x}: {:?}",
            outcome.helper_error
        );
        assert_eq!(
            outcome.advice_tape,
            Vec::from_iter(tape),
            "address {address:#x}"
        );
    }
}

#[test]
fn layout_region_stores_accept_the_old_value_and_reject_changes() {
    let layout = JoltDevice::new(&memory_config()).memory_layout;
    let mut store = row(Kind::SD, Some(1), None, 0);
    store.operands.rs2 = Some(3);
    let program = single_row_program(store);
    for address in [
        layout.input_start,
        layout.trusted_advice_start,
        layout.untrusted_advice_start,
        layout.stack_end,
    ] {
        for changed in [false, true] {
            let mut pre = [0u64; REGS];
            pre[1] = address;
            pre[3] = u64::from(changed);
            let outcome = run_program(&program, &pre, &[], &[]).expect("run protected store");
            assert_eq!(
                outcome.exit,
                (if changed {
                    ExitReason::FaultHelper
                } else {
                    ExitReason::HaltedSuccess
                }) as u64,
                "{:?}",
                outcome.helper_error
            );
            if changed {
                assert!(outcome
                    .helper_error
                    .expect("protected-store error")
                    .contains("protected doubleword"));
            }
        }
    }
}

/// Stores `value` to the doubleword at `RAM_START_ADDRESS + offset`, then
/// loads it back.
fn word_program(config: &MemoryConfig, offset: i64, value: u64) -> JoltProgram {
    let mut store = row(Kind::SD, Some(1), None, offset.into());
    store.operands.rs2 = Some(3);
    let mut rows = vec![
        row(Kind::AUIPC, None, Some(1), 0),
        row(Kind::ADDI, Some(0), Some(3), value.into()),
        store,
        row(Kind::LD, Some(1), Some(2), offset.into()),
    ];
    for (i, row) in rows.iter_mut().enumerate() {
        row.address = RAM_START_ADDRESS as usize + 4 * i;
    }
    rows.push(terminal_row(RAM_START_ADDRESS + 4 * rows.len() as u64));
    JoltProgram::from_parts(
        minimal_elf(RAM_START_ADDRESS),
        rows,
        Vec::new(),
        RAM_START_ADDRESS + config.program_size.expect("program size"),
        RAM_START_ADDRESS,
    )
}

#[test]
fn final_partial_canary_word_accepts_only_unchanged_stores() {
    let config = MemoryConfig {
        program_size: Some(1025),
        stack_size: 0,
        heap_size: 0,
        ..Default::default()
    };
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config);
    let mut backend = X86TracerBackend::new();
    let unchanged = word_program(&config, 1152, 0);
    let trace = backend
        .trace(&unchanged, inputs.clone())
        .expect("unchanged canary word");
    assert_eq!(
        trace.trace.rows()[3]
            .registers()
            .rd
            .expect("load result")
            .post_value,
        0
    );
    let summary = backend
        .execute(&unchanged, inputs.clone(), 1)
        .expect("checkpoint canary word");
    assert_eq!(summary.checkpoints.len(), trace.trace.rows().len());
    for (checkpoint, expected) in summary.checkpoints.iter().zip(trace.trace.rows()) {
        let replay = backend
            .replay_chunk(checkpoint)
            .expect("replay canary word");
        assert_eq!(replay.rows(), std::slice::from_ref(expected));
    }
    for value in [1, 256] {
        let changed = word_program(&config, 1152, value);
        assert!(matches!(
            X86TracerBackend::new().run_machine(&changed, inputs.clone()),
            Err(TraceError::Backend("host helper reported an error"))
        ));
    }
}

/// Both ends of the I/O gap and both ends of the heap padding read as zero
/// until stored, then keep the stored value through fast runs, records and
/// one-row checkpoint replays. The RAM domain ends right after the padding.
#[test]
fn io_gap_and_heap_padding_words_survive_checkpoints() {
    let config = MemoryConfig {
        program_size: Some(1025),
        stack_size: 0,
        heap_size: 8,
        ..Default::default()
    };
    // The 33936 bytes from the lowest address, RAM_START_ADDRESS - 32768, to
    // `heap_end` pad to an 8192-word domain ending at RAM_START_ADDRESS +
    // 32768.
    let layout = MemoryLayout::new(&config);
    assert_eq!(
        (layout.io_end, layout.heap_end),
        (RAM_START_ADDRESS - 16384, RAM_START_ADDRESS + 1168)
    );
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), config);
    for offset in [-16384, -8, 1168, 32760] {
        let address = RAM_START_ADDRESS.wrapping_add_signed(offset);
        let program = word_program(&config, offset, 256);
        let mut backend = X86TracerBackend::new();
        backend.set_min_checkpoint_spacing_rows(1);
        let trace = backend.trace(&program, inputs.clone()).expect("trace");
        let rows = trace.trace.rows();
        assert_eq!(
            rows[2].ram_access(),
            RamAccess::Write(RamWrite {
                address,
                pre_value: 0,
                post_value: 256,
            }),
            "offset {offset}"
        );
        assert_eq!(
            rows[3].registers().rd.expect("load result").post_value,
            256,
            "offset {offset}"
        );
        let final_memory = trace.final_memory.expect("final memory");
        assert!(
            final_memory.bytes.contains(&(address + 1, 1)),
            "offset {offset}"
        );
        let machine = backend
            .run_machine(&program, inputs.clone())
            .and_then(RunOutput::require_halt)
            .expect("machine run");
        assert_eq!(machine.final_memory, final_memory, "offset {offset}");
        let summary = backend
            .execute(&program, inputs.clone(), 1)
            .expect("checkpoints");
        assert_eq!(summary.checkpoints.len(), rows.len());
        for (checkpoint, expected) in summary.checkpoints.iter().zip(rows) {
            let replay = backend.replay_chunk(checkpoint).expect("replay");
            assert_eq!(
                replay.rows(),
                std::slice::from_ref(expected),
                "offset {offset}"
            );
        }
    }
    assert!(matches!(
        X86TracerBackend::new().run_machine(&word_program(&config, 32768, 256), inputs),
        Err(TraceError::Backend("guest RAM access out of bounds"))
    ));
}

#[test]
fn conditional_stores_preserve_code_and_canary_words() {
    let layout = JoltDevice::new(&memory_config()).memory_layout;
    for address in [TEST_ADDR, layout.stack_end] {
        for word in [false, true] {
            for success in [false, true] {
                let funct3 = if word { 2 } else { 3 };
                let mut words = Vec::new();
                if success {
                    words.push(0x1000_822f | (funct3 << 12));
                }
                words.push(0x1820_82af | (funct3 << 12));
                words.push(0x0000_b303); // ld x6, 0(x1)
                let mut rows = Vec::new();
                let mut allocator = ExpansionAllocator::new();
                for (i, instruction) in words.iter().enumerate() {
                    let source = Instruction::decode(*instruction, TEST_ADDR + 4 * i as u64, false)
                        .expect("valid conditional-store instruction");
                    rows.extend(
                        expand_instruction(
                            &source.source_instruction(),
                            &mut allocator,
                            RV64IMAC_JOLT,
                        )
                        .expect("conditional store expands")
                        .into_iter()
                        .map(JoltInstructionRow::from),
                    );
                }
                rows.push(terminal_row(TEST_ADDR + 4 * words.len() as u64));
                let program = JoltProgram::from_parts(
                    Vec::new(),
                    rows,
                    Vec::new(),
                    RAM_START_ADDRESS + 1024,
                    TEST_ADDR,
                );
                let mut pre = [0u64; REGS];
                pre[1] = address;
                pre[2] = u64::from(!success);
                let outcome = run_program(&program, &pre, &[], &[]).expect("run conditional store");
                assert_eq!(
                    outcome.exit,
                    ExitReason::HaltedSuccess as u64,
                    "{:?}",
                    outcome.helper_error
                );
                assert_eq!(outcome.regs[5], u64::from(!success));
                assert_eq!(outcome.regs[6], 0);
            }
        }
    }
}

#[test]
fn run_machine_rejects_programs_without_elf_bytes() {
    let program = single_row_program(terminal_row(TEST_ADDR));
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory_config());
    assert!(matches!(
        X86TracerBackend::new().run_machine(&program, inputs),
        Err(TraceError::MissingElfBytes)
    ));
}

#[test]
fn run_machine_accepts_stalls_until_halt_is_required() {
    for kind in [Kind::JoltSuccess, Kind::JoltPanic, Kind::BEQ] {
        let terminal = if kind == Kind::BEQ {
            let mut branch = row(kind, Some(0), None, 0);
            branch.operands.rs2 = Some(0);
            branch
        } else {
            let mut halt = terminal_row(TEST_ADDR);
            halt.instruction_kind = kind;
            halt
        };
        let program = JoltProgram::from_parts(
            minimal_elf(TEST_ADDR),
            vec![terminal],
            Vec::new(),
            RAM_START_ADDRESS + 1024,
            TEST_ADDR,
        );
        let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory_config());
        let output = X86TracerBackend::new()
            .run_machine(&program, inputs)
            .expect("machine run");
        assert_eq!(output.trace_len, 1);
        if kind == Kind::BEQ {
            assert!(matches!(
                output.require_halt(),
                Err(TraceError::EndedWithoutHalt { pc: TEST_ADDR })
            ));
        } else {
            assert_eq!(output.require_halt().expect("halted run").trace_len, 1);
        }
    }
}

#[test]
fn tracing_rejects_a_stall() {
    let mut stall = row(Kind::BEQ, Some(0), None, 0);
    stall.operands.rs2 = Some(0);
    let program = JoltProgram::from_parts(
        minimal_elf(TEST_ADDR),
        vec![stall],
        Vec::new(),
        RAM_START_ADDRESS + 1024,
        TEST_ADDR,
    );
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory_config());
    let mut backend = X86TracerBackend::new();
    assert!(matches!(
        backend.trace(&program, inputs.clone()),
        Err(TraceError::EndedWithoutHalt { pc: TEST_ADDR })
    ));
    assert!(matches!(
        backend.execute(&program, inputs, 1),
        Err(TraceError::EndedWithoutHalt { pc: TEST_ADDR })
    ));
}

/// Eager tracing answers advice-tape reads from the seed log: each load's
/// destination holds the tape's next little-endian bytes.
#[test]
fn tracing_replays_advice_tape_reads() {
    let mut rows = Vec::new();
    for (i, bytes) in [1, 2, 4, 8].into_iter().enumerate() {
        let mut load = row(
            Kind::VirtualAdviceLoad(VirtualAdviceLoad(())),
            None,
            Some(5 + i as u8),
            bytes,
        );
        load.address += 4 * i;
        rows.push(load);
    }
    rows.push(terminal_row(TEST_ADDR + 16));
    let program = JoltProgram::from_parts(
        minimal_elf(TEST_ADDR),
        rows,
        Vec::new(),
        RAM_START_ADDRESS + 1024,
        TEST_ADDR,
    );
    let tape: Vec<u8> = (1..=15).collect();
    let inputs = TraceInputs::new(Vec::new(), Vec::new(), Vec::new(), memory_config())
        .with_advice_tape(Some(tape.clone()));
    let output = X86TracerBackend::new()
        .trace(&program, inputs)
        .expect("trace advice reads");
    let loaded: Vec<u64> = output.trace.rows()[..4]
        .iter()
        .map(|load| load.registers().rd.expect("advice load result").post_value)
        .collect();
    assert_eq!(loaded, [0x01, 0x0302, 0x0706_0504, 0x0f0e_0d0c_0b0a_0908]);
    assert_eq!(output.advice_tape, Some(tape));
}

fn minimal_elf(entry: u64) -> Vec<u8> {
    // Source recovery parses this sectionless ELF; execution uses the rows above.
    let mut elf = vec![0; 64];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..18].copy_from_slice(&2u16.to_le_bytes());
    elf[18..20].copy_from_slice(&243u16.to_le_bytes());
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&entry.to_le_bytes());
    elf[52..54].copy_from_slice(&64u16.to_le_bytes());
    elf[54..56].copy_from_slice(&56u16.to_le_bytes());
    elf[58..60].copy_from_slice(&64u16.to_le_bytes());
    elf
}
