#![expect(
    clippy::indexing_slicing,
    reason = "fixture indices are in the 128-register domain"
)]

use std::any::type_name;

use jolt_claims::protocols::jolt::geometry::dimensions::REGISTER_ADDRESS_BITS;
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial, ReadWriteDimensions};
use jolt_field::Ring;
use jolt_kernels::__device::RegisterDestinations;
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
use jolt_witness::JoltWitnessOracle;

use super::{check_rounds, trace_backend};
use crate::reg_rw::{CudaRegisterScanner, RegRw};
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn register_window_binds_and_operand_openings_match_reference() {
    let log_t = 9;
    let mut state = [0; 128];
    let rows: Vec<_> = (0..307)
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
            // Four workers get different packed widths and an empty shard.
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
        .collect();
    let destinations: Vec<_> = rows.iter().map(JoltTraceRow::rd_index).collect();
    let witness = trace_backend(log_t, rows, Default::default());
    let relation = RegistersReadWriteChecking::new(ReadWriteDimensions::new(
        log_t,
        REGISTER_ADDRESS_BITS,
        log_t,
        REGISTER_ADDRESS_BITS,
    ));
    let point: Vec<_> = (0..log_t)
        .rev()
        .map(|i| Scalar::from_u64(i as u64 * 71))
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
    for workers in [1, 4] {
        let backend = CudaBackend::new(CudaConfig {
            devices: vec![0; workers],
            policy: Policy::Strict,
            debug_poison: true,
            ..Default::default()
        })
        .unwrap();
        let slot = backend.slot(RegRw, Box::new(ReferenceBackend));
        let invalid = JoltInstructionRow {
            instruction_kind: Kind::ADDI,
            address: 0x8000_0000,
            operands: NormalizedOperands {
                rs1: Some(200),
                ..Default::default()
            },
            ..Default::default()
        };
        let bad = trace_backend(
            log_t,
            vec![JoltTraceRow::new(invalid, Default::default(), Default::default(), 1).unwrap()],
            Default::default(),
        );
        assert!(matches!(
            slot.prepare(&mut ProofSession::default(), &bad, inputs()),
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
        let rd = session
            .take::<Box<dyn RegisterDestinations<Scalar>>>()
            .unwrap();
        assert_eq!(rd.download(1 << log_t).unwrap(), destinations);
    }
}
