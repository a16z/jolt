#![expect(
    clippy::indexing_slicing,
    reason = "fixture indices are in the 128-register domain"
)]

use std::any::type_name;

use jolt_claims::protocols::jolt::geometry::dimensions::{TraceDimensions, REGISTER_ADDRESS_BITS};
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial, ReadWriteDimensions};
use jolt_claims::NoChallenges;
use jolt_field::Ring;
use jolt_kernels::__device::RegisterDestinations;
use jolt_kernels::optimized::registers_val_evaluation::OptimizedRegistersValEvaluation;
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_riscv::{
    JoltInstructionKind as Kind, JoltInstructionRow, JoltTraceRow, NormalizedOperands,
    RegisterRead, RegisterState, RegisterWrite,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage4::registers_read_write_checking::{
    RegistersReadWriteChallenges, RegistersReadWriteChecking, RegistersReadWriteInputClaims,
};
use jolt_verifier::stages::stage5::registers_val_evaluation::{
    RegistersValEvaluation, RegistersValEvaluationInputClaims,
};
use jolt_witness::{JoltWitnessOracle, TraceBackend};

use super::{cap_dense_rows, check_rounds, trace_backend};
use crate::reg_rw::{CudaRegisterScanner, RegRw};
use crate::value::RegVal;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

fn register_rows(len: usize) -> Vec<JoltTraceRow> {
    let mut state = [0; 128];
    (0..len)
        .map(|t| {
            #[cfg(feature = "field-inline")]
            if t == 13 {
                let instruction = JoltInstructionRow {
                    instruction_kind: Kind::FIELD_ADD,
                    address: 0x8000_0000,
                    operands: NormalizedOperands {
                        rs1: Some(1),
                        rs2: Some(2),
                        rd: Some(3),
                        ..Default::default()
                    },
                    ..Default::default()
                };
                return JoltTraceRow::new(instruction, Default::default(), Default::default(), 1)
                    .unwrap();
            }
            if t % 13 == 0 {
                return JoltTraceRow::default();
            }
            let dst = if t % 3 == 1 { 127 } else { t % 11 };
            let first = if t >= 128 {
                t % 128
            } else if t % 2 == 1 {
                dst
            } else {
                127
            };
            let second = if t % 5 == 1 { first } else { (t + 3) % 11 };
            let read = |i: usize| {
                Some(RegisterRead {
                    register: i as u8,
                    value: state[i],
                })
            };
            let write = (t % 7 != 0).then_some(RegisterWrite {
                register: dst as u8,
                pre_value: state[dst],
                post_value: u64::MAX.wrapping_sub((t as u64).wrapping_mul(0x1823_4056_1234_5679)),
            });
            let regs = RegisterState {
                rs1: read(first),
                rs2: read(second),
                rd: write,
            };
            if let Some(w) = write {
                state[dst] = w.post_value;
            }
            let instruction = JoltInstructionRow {
                instruction_kind: Kind::ADD,
                address: 0x8000_0000,
                operands: NormalizedOperands {
                    rs1: Some(first as u8),
                    rs2: Some(second as u8),
                    rd: write.map(|w| w.register),
                    ..Default::default()
                },
                ..Default::default()
            };
            JoltTraceRow::new(instruction, regs, Default::default(), 1).unwrap()
        })
        .collect()
}

fn invalid_destination(log_t: usize) -> TraceBackend {
    let invalid = JoltInstructionRow {
        instruction_kind: Kind::ADDI,
        address: 0x8000_0000,
        operands: NormalizedOperands {
            rd: Some(200),
            ..Default::default()
        },
        ..Default::default()
    };
    trace_backend(
        log_t,
        vec![JoltTraceRow::new(invalid, Default::default(), Default::default(), 1).unwrap()],
        Default::default(),
    )
}

#[test]
fn register_window_binds_and_operand_openings_match_reference() {
    for (log_t, physical, workers) in [(12, 2651, 1), (9, 307, 4)] {
        let witness = trace_backend(log_t, register_rows(physical), Default::default());
        let relation = RegistersReadWriteChecking::new(ReadWriteDimensions::new(
            log_t,
            REGISTER_ADDRESS_BITS,
            log_t,
            REGISTER_ADDRESS_BITS,
        ));
        // A zero coordinate makes the host request q(1). At 2^12 cycles,
        // rounds 0, 2, 6 and 10 reach the mask, prefix, window and sample scans.
        let point: Vec<_> = (0..log_t)
            .rev()
            .map(|i| match i {
                2 | 6 | 10 => Scalar::from_u64(0),
                _ => Scalar::from_u64(i as u64 * 71),
            })
            .collect();
        let evaluate = |id| {
            let table =
                JoltWitnessOracle::<Scalar>::oracle_table(&witness, JoltPolynomialId::Virtual(id))
                    .unwrap();
            Polynomial::new(table).evaluate(&point)
        };
        let claims = RegistersReadWriteInputClaims {
            rd_write_value: evaluate(JoltVirtualPolynomial::RdWriteValue),
            rs1_value: evaluate(JoltVirtualPolynomial::Rs1Value),
            rs2_value: evaluate(JoltVirtualPolynomial::Rs2Value),
        };
        let points = RegistersReadWriteInputClaims {
            rd_write_value: point.clone(),
            rs1_value: point.clone(),
            rs2_value: point,
        };
        let challenges = RegistersReadWriteChallenges {
            gamma: Scalar::from_u64(0xe725_8ab2_2abf_77bd),
        };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let claim = relation.input_claim(&claims, &challenges).unwrap();
        let mut backend = CudaBackend::new(CudaConfig {
            devices: vec![0; workers],
            policy: Policy::Strict,
            debug_poison: true,
            ..Default::default()
        })
        .unwrap();
        let slot = backend.slot(RegRw, Box::new(ReferenceBackend));
        assert!(matches!(
            slot.prepare(
                &mut ProofSession::default(),
                &invalid_destination(log_t),
                inputs()
            ),
            Err(KernelError::InvariantViolation { .. })
        ));
        let mut session = ProofSession::default();
        let mut actual = slot.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual
            .implementation()
            .contains(type_name::<CudaRegisterScanner>()));
        assert!(actual.prove_round(Some(claim), 1, claim).is_err());
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
        assert!(session
            .state::<Box<dyn RegisterDestinations<Scalar>>>()
            .is_some());
        if workers == 4 {
            // The small shards exercise the optimized host's deferred download.
            backend.config.policy = Policy::Fallback;
        }
        check_register_value(&backend, &mut session, &witness, log_t);
        assert!(session
            .state::<Box<dyn RegisterDestinations<Scalar>>>()
            .is_none());
    }
}

#[test]
fn register_value_reads_rows_without_a_device_handoff() {
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let log_t = 10;
    let witness = trace_backend(log_t, register_rows(307), Default::default());
    check_register_value(&backend, &mut ProofSession::default(), &witness, log_t);
}

#[test]
fn register_value_tables_deferred_to_width_64_match_reference() {
    // The first worker's 2^14 cycles store 256-row tables at prefix width 64.
    cap_dense_rows(256);
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let log_t = 15;
    let witness = trace_backend(log_t, register_rows((1 << 14) + 4093), Default::default());
    check_register_value(&backend, &mut ProofSession::default(), &witness, log_t);
}

fn check_register_value(
    backend: &CudaBackend,
    session: &mut ProofSession,
    witness: &TraceBackend,
    log_t: usize,
) {
    let relation = RegistersValEvaluation::new(TraceDimensions::new(log_t));
    let point: Vec<_> = (0..REGISTER_ADDRESS_BITS + log_t)
        .map(|j| Scalar::from_u64(71 * j as u64 + 13))
        .collect();
    let table = JoltWitnessOracle::<Scalar>::oracle_table(
        witness,
        JoltPolynomialId::Virtual(JoltVirtualPolynomial::RegistersVal),
    )
    .unwrap();
    let claims = RegistersValEvaluationInputClaims {
        registers_val: Polynomial::new(table).evaluate(&point),
    };
    let points = RegistersValEvaluationInputClaims {
        registers_val: point,
    };
    let challenges = NoChallenges::default();
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let slot = backend.slot(RegVal, Box::new(OptimizedRegistersValEvaluation));
    if session
        .state::<Box<dyn RegisterDestinations<Scalar>>>()
        .is_none()
    {
        assert!(matches!(
            slot.prepare(
                &mut ProofSession::default(),
                &invalid_destination(log_t),
                inputs()
            ),
            Err(KernelError::InvariantViolation { .. })
        ));
    }
    let claim = relation.input_claim(&claims, &challenges).unwrap();
    let mut actual = slot.prepare(session, witness, inputs()).unwrap();
    assert_eq!(
        actual.implementation().contains("CudaValueScanner"),
        backend.config.policy == Policy::Strict
    );
    if backend.config.policy == Policy::Strict {
        assert!(actual.prove_round(Some(claim), 1, claim).is_err());
    }
    let mut expected = ReferenceBackend
        .prepare(&mut ProofSession::default(), witness, inputs())
        .unwrap();
    check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
}
