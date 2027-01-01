#![cfg(all(target_arch = "x86_64", target_os = "linux"))]
#![expect(clippy::unwrap_used, clippy::expect_used)]

use jolt_program::execution::ExecutionBackend;

// Link inline registrations for the inline-bearing guests.
use jolt_inlines_keccak256 as _;
use jolt_inlines_sha2 as _;
use jolt_program::preprocess::BytecodePreprocessing;
use jolt_riscv::JoltInstructionKind;
use jolt_tracer_x86::{RunOutput, X86TracerBackend};
use tracer::TracerBackend;

mod common;
use common::setup;

fn assert_machine_run_matches(package: &str, func: &str, input: Vec<u8>, panics: bool) {
    // Pin the reference to serial mode (the tracer env-dispatches to the
    // parallel pipeline).
    std::env::remove_var("TRACER_PARALLEL");
    let Some((program, inputs)) = setup(package, func, input) else {
        return;
    };

    let reference = TracerBackend::new()
        .trace(&program, inputs.clone())
        .expect("reference trace failed");
    assert_eq!(
        reference.device.panic, panics,
        "{package}: reference panic flag"
    );
    let reference_rows = reference.trace.rows();

    let mut backend = X86TracerBackend::new();
    let fast = backend
        .run_machine(&program, inputs)
        .and_then(RunOutput::require_halt)
        .expect("x86 fast run failed");

    assert_eq!(fast.trace_len, reference_rows.len(), "{package}: row count");
    assert_eq!(
        fast.device.outputs, reference.device.outputs,
        "{package}: outputs"
    );
    assert_eq!(
        fast.device.panic, reference.device.panic,
        "{package}: panic flag"
    );
    assert_eq!(
        Some(fast.final_memory),
        reference.final_memory,
        "{package}: final memory"
    );
    assert_eq!(
        Some(fast.advice_tape),
        reference.advice_tape,
        "{package}: advice tape"
    );
}

/// Record mode: the full `JoltTraceRow` stream must be identical to the
/// reference interpreter's, row for row. This is the strongest equivalence
/// statement the backend can make (spec invariant 1) and what proof
/// byte-equality rests on.
fn assert_record_matches(package: &str, func: &str, input: Vec<u8>, panics: bool) {
    std::env::remove_var("TRACER_PARALLEL");
    let Some((program, inputs)) = setup(package, func, input) else {
        return;
    };

    let reference = TracerBackend::new()
        .trace(&program, inputs.clone())
        .expect("reference trace failed");
    assert_eq!(
        reference.device.panic, panics,
        "{package}: reference panic flag"
    );
    let halt = if panics {
        JoltInstructionKind::JoltPanic
    } else {
        JoltInstructionKind::JoltSuccess
    };
    assert_eq!(
        reference
            .trace
            .proof_rows()
            .last()
            .map(|row| row.instruction().instruction_kind),
        Some(halt),
        "{package}: reference run must end at its halt"
    );
    let expected = reference.trace.rows();

    let mut backend = X86TracerBackend::new();
    let actual_output = backend
        .trace(&program, inputs)
        .expect("x86 record trace failed");
    assert_eq!(
        actual_output.advice_tape, reference.advice_tape,
        "{package}: advice tape"
    );
    let actual = actual_output.trace.rows();
    let bytecode = BytecodePreprocessing::preprocess(
        program.expanded_bytecode.clone(),
        program.entry_address,
        program.profile,
    )
    .expect("preprocess trace bytecode");

    assert_eq!(
        actual_output.dimensions, reference.dimensions,
        "{package}: execution dimensions"
    );
    assert_eq!(actual.len(), expected.len(), "{package}: row count");
    for (index, (got, want)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(
            got, want,
            "{package}: row {index} diverged\n  got:  {got:?}\n  want: {want:?}"
        );
        assert_eq!(
            bytecode.bytecode.get(usize::try_from(got.pc()).unwrap()),
            Some(&got.instruction()),
            "{package}: row {index} has the wrong bytecode PC",
        );
    }
    assert_eq!(
        actual_output.device.outputs, reference.device.outputs,
        "{package}: outputs"
    );
    assert_eq!(
        actual_output.device.panic, reference.device.panic,
        "{package}: panic flag"
    );
    assert_eq!(
        actual_output.final_memory, reference.final_memory,
        "{package}: final memory"
    );
}

#[test]
fn fibonacci_record_matches_reference() {
    assert_record_matches(
        "fibonacci-guest",
        "fib",
        postcard::to_stdvec(&50u32).unwrap(),
        false,
    );
}

#[test]
fn muldiv_record_matches_reference() {
    // DIV/REM advice groups plus RAM traffic.
    let mut input = postcard::to_stdvec(&7u32).unwrap();
    input.extend(postcard::to_stdvec(&11u32).unwrap());
    input.extend(postcard::to_stdvec(&3u32).unwrap());
    assert_record_matches("muldiv-guest", "muldiv", input, false);
}

/// A guest panic ends at EBREAK's `Panic` row: the only real guest that runs
/// the JIT's panic halt.
#[test]
fn panic_halt_record_matches_reference() {
    assert_record_matches(
        "memory-ops-guest",
        "panic_halt",
        postcard::to_stdvec(&true).unwrap(),
        true,
    );
}

#[test]
fn sha2_chain_record_matches_reference() {
    let mut input = postcard::to_stdvec(&[5u8; 32]).unwrap();
    input.append(&mut postcard::to_stdvec(&2u32).unwrap());
    assert_record_matches("sha2-chain-guest", "sha2_chain", input, false);
}

#[test]
fn growing_replay_preserves_live_traces() {
    let Some((program, mut inputs)) = setup("sha2-chain-guest", "sha2_chain", Vec::new()) else {
        return;
    };
    let mut backend = X86TracerBackend::new();
    let mut held = None;
    for hashes in [128u32, 260, 131] {
        inputs.inputs = postcard::to_stdvec(&([5u8; 32], hashes)).unwrap();
        let reference = TracerBackend::new()
            .trace(&program, inputs.clone())
            .unwrap();
        let actual = backend.trace(&program, inputs.clone()).unwrap();
        assert_eq!(actual.dimensions, reference.dimensions);
        assert_eq!(actual.final_memory, reference.final_memory);
        assert_eq!(actual.advice_tape, reference.advice_tape);
        assert_eq!(actual.device.outputs, reference.device.outputs);
        assert!(actual.trace.rows().iter().eq(reference.trace.rows()));
        if hashes == 260 {
            held = Some((actual.trace, reference.trace));
        }
    }
    let (actual, reference) = held.unwrap();
    assert!(actual.rows().iter().eq(reference.rows()));
}

#[test]
#[ignore = "scale test: several GB of trace rows"]
fn fibonacci_scale_record_matches_reference() {
    assert_record_matches(
        "fibonacci-guest",
        "fib",
        postcard::to_stdvec(&400_000_u32).unwrap(),
        false,
    );
}

#[test]
#[ignore = "scale test: several GB of trace rows"]
fn sha2_chain_scale_record_matches_reference() {
    let mut input = postcard::to_stdvec(&[5u8; 32]).unwrap();
    input.append(&mut postcard::to_stdvec(&256u32).unwrap());
    assert_record_matches("sha2-chain-guest", "sha2_chain", input, false);
}

#[test]
fn fibonacci_machine_run_matches_reference() {
    assert_machine_run_matches(
        "fibonacci-guest",
        "fib",
        postcard::to_stdvec(&100u32).unwrap(),
        false,
    );
}

#[test]
fn panic_halt_machine_run_matches_reference() {
    assert_machine_run_matches(
        "memory-ops-guest",
        "panic_halt",
        postcard::to_stdvec(&true).unwrap(),
        true,
    );
}

#[test]
fn sha2_chain_machine_run_matches_reference() {
    let mut input = postcard::to_stdvec(&[5u8; 32]).unwrap();
    input.append(&mut postcard::to_stdvec(&8u32).unwrap());
    assert_machine_run_matches("sha2-chain-guest", "sha2_chain", input, false);
}

#[test]
fn sha3_chain_machine_run_matches_reference() {
    let mut input = postcard::to_stdvec(&[5u8; 32]).unwrap();
    input.append(&mut postcard::to_stdvec(&4u32).unwrap());
    assert_machine_run_matches("sha3-chain-guest", "sha3_chain", input, false);
}

#[test]
fn muldiv_machine_run_matches_reference() {
    // Exercises the DIV/REM advice groups (VirtualAdvice slots).
    assert_machine_run_matches(
        "muldiv-guest",
        "muldiv",
        vec![0xbd, 0xaa, 0xde, 0x5, 0x11, 0x5c],
        false,
    );
}

#[test]
fn btreemap_machine_run_matches_reference() {
    assert_machine_run_matches(
        "btreemap-guest",
        "btreemap",
        postcard::to_stdvec(&20u32).unwrap(),
        false,
    );
}
