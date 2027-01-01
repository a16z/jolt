use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
use jolt_claims::protocols::jolt::geometry::ram::RamValCheckInit;
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_field::{Ring, Zero};
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_program::preprocess::BytecodePreprocessing;
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage4::ram_val_check::{
    RamValCheck, RamValCheckChallenges, RamValCheckInputClaims,
};
use jolt_witness::JoltWitnessOracle;

use super::ram_rw::store;
use super::{cap_dense_rows, check_rounds, trace_backend};
use crate::{CudaBackend, CudaConfig, Policy, RamVal, Scalar};

#[test]
fn ram_value_binds_odd_prefixes_across_shards() {
    check_ram_value();
}

#[test]
fn ram_value_tables_deferred_to_width_64_match_reference() {
    // The first worker's 2^14 cycles store 256-row tables at prefix width 64.
    cap_dense_rows(256);
    check_ram_value();
}

fn check_ram_value() {
    let log_t = 15;
    let log_k = 6;
    let relation = RamValCheck::new(
        TraceDimensions::new(log_t),
        log_k,
        RamValCheckInit::full(Scalar::zero()),
    );
    let rows = (0..16863)
        .map(|j| match j {
            0 => store(0, 0, u64::MAX),
            1 => store(2, 0, 13),
            23 => store(2, 13, 0),
            16383 => store(63, 0, 11),
            16384 => store(0, u64::MAX, 0),
            16862 => store(63, 11, 0),
            _ => JoltTraceRow::default(),
        })
        .collect();
    let witness = trace_backend(log_t, rows, BytecodePreprocessing::default());
    let point = |n| {
        (0..n)
            .map(|i| Scalar::from_u64(101 + 7 * i as u64))
            .collect::<Vec<_>>()
    };
    let points = RamValCheckInputClaims {
        ram_val: point(log_k + log_t),
        ram_val_final: point(log_k),
        ..Default::default()
    };
    let val = JoltWitnessOracle::<Scalar>::oracle_table(
        &witness,
        JoltPolynomialId::Virtual(JoltVirtualPolynomial::RamVal),
    )
    .unwrap();
    let claims = RamValCheckInputClaims {
        ram_val: Polynomial::new(val).evaluate(&points.ram_val),
        ..Default::default()
    };
    let challenges = RamValCheckChallenges {
        gamma: Scalar::from_u64(31),
    };
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(RamVal, Box::new(ReferenceBackend));
    let invalid = trace_backend(
        log_t,
        vec![store(1 << log_k, 0, 0)],
        BytecodePreprocessing::default(),
    );
    assert!(matches!(
        slot.prepare(&mut ProofSession::default(), &invalid, inputs()),
        Err(KernelError::InvariantViolation { .. })
    ));
    let mut actual = slot
        .prepare(&mut ProofSession::default(), &witness, inputs())
        .unwrap();
    assert!(actual.implementation().contains("CudaValueScanner"));
    let mut expected = ReferenceBackend
        .prepare(&mut ProofSession::default(), &witness, inputs())
        .unwrap();
    check_rounds(
        actual.as_mut(),
        expected.as_mut(),
        &claims,
        relation.input_claim(&claims, &challenges).unwrap(),
    );
}
