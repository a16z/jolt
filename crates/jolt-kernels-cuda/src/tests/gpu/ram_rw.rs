use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial, ReadWriteDimensions};
use jolt_field::Ring;
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_program::preprocess::BytecodePreprocessing;
use jolt_riscv::{
    CircuitFlags, JoltInstructionKind as Kind, JoltInstructionRow, JoltTraceRow,
    NormalizedOperands, RamWrite, RegisterRead, RegisterState,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::ram_read_write_checking::{
    RamReadWriteChallenges, RamReadWriteChecking, RamReadWriteInputClaims,
};
use jolt_witness::{JoltWitnessOracle, RowSource};

use super::{check_rounds, trace_backend};
use crate::ram_rw::RamRw;
use crate::resident::ResidentTrace;
use crate::slot::PlanContext;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

pub(super) fn store(word: u64, pre_value: u64, post_value: u64) -> JoltTraceRow {
    let address = 0x1000 + word * 8;
    let instruction = JoltInstructionRow {
        instruction_kind: Kind::SD,
        address: 0x8000_0000,
        operands: NormalizedOperands {
            rs1: Some(1),
            rs2: Some(2),
            ..Default::default()
        },
        ..Default::default()
    };
    let registers = RegisterState {
        rs1: Some(RegisterRead {
            register: 1,
            value: address,
        }),
        rs2: Some(RegisterRead {
            register: 2,
            value: post_value,
        }),
        ..Default::default()
    };
    JoltTraceRow::new(
        instruction,
        registers,
        RamWrite {
            address,
            pre_value,
            post_value,
        }
        .into(),
        1,
    )
    .unwrap()
}

#[test]
fn sparse_ram_binds_and_gather_match_reference() {
    let log_t = 8;
    let log_k = 6;
    let rows = (0..141)
        .map(|i| match i {
            0 => store(0, 0, u64::MAX),
            1 => store(0, u64::MAX, 7),
            2 => store(2, 0, 0),
            3 => store(4, 0, 23),
            32 => store(63, 0, 3),
            63 => store(4, 23, 12),
            64 => store(4, 12, 0),
            129 => store(0, 7, 0),
            140 => store(63, 3, 0),
            _ => JoltTraceRow::default(),
        })
        .collect();
    let witness = trace_backend(log_t, rows, BytecodePreprocessing::default());
    let tau: Vec<_> = (0..log_t)
        .rev()
        .map(|i| Scalar::from_u64(i as u64 * 7))
        .collect();
    let evaluate = |id| {
        let table =
            JoltWitnessOracle::<Scalar>::oracle_table(&witness, JoltPolynomialId::Virtual(id))
                .unwrap();
        Polynomial::new(table).evaluate(&tau)
    };
    let claims = RamReadWriteInputClaims {
        ram_read_value: evaluate(JoltVirtualPolynomial::RamReadValue),
        ram_write_value: evaluate(JoltVirtualPolynomial::RamWriteValue),
        load: evaluate(JoltVirtualPolynomial::OpFlags(CircuitFlags::Load)),
        store: evaluate(JoltVirtualPolynomial::OpFlags(CircuitFlags::Store)),
    };
    let relation = RamReadWriteChecking::new(
        ReadWriteDimensions::new(log_t, log_k, log_t, log_k),
        log_k,
        tau,
        vec![(2, 4), (7, 8)],
    );
    let challenges = RamReadWriteChallenges {
        gamma: Scalar::from_u64(31),
    };
    let points = Default::default();
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    for devices in [vec![0], vec![0, 0, 0, 0]] {
        let backend = CudaBackend::new(CudaConfig {
            devices,
            policy: Policy::Strict,
            debug_poison: true,
            ..Default::default()
        })
        .unwrap();
        let slot = backend.slot(RamRw, Box::new(ReferenceBackend));
        let invalid = trace_backend(
            log_t,
            vec![store(1 << log_k, 0, 0)],
            BytecodePreprocessing::default(),
        );
        assert!(matches!(
            slot.prepare(&mut ProofSession::default(), &invalid, inputs()),
            Err(KernelError::InvariantViolation { .. })
        ));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        let mut session = ProofSession::default();
        if backend.descriptors().len() == 4 {
            let plan = PlanContext {
                workers: 4,
                rows: witness.random_access().unwrap(),
                ram_counts: None,
                lookup: false,
                hot: false,
            }
            .trace(0)
            .unwrap();
            let trace = ResidentTrace::acquire(&backend.runtime, &mut session, plan).unwrap();
            assert_eq!(trace.ram_counts().unwrap(), &[6, 1, 2, 0]);
        }
        let mut actual = slot.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains("CudaRamReadWrite"));
        let claim = relation.input_claim(&claims, &challenges).unwrap();
        assert!(actual.prove_round(Some(claim), 0, claim).is_err());
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, claim);
    }
}
