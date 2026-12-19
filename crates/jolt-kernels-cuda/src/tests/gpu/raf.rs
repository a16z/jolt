use jolt_claims::protocols::jolt::geometry::dimensions::ReadWriteDimensions;
use jolt_claims::protocols::jolt::geometry::ram::RamRafEvaluationDimensions;
use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
use jolt_claims::NoChallenges;
use jolt_field::{Ring, Zero};
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage2::ram_raf_evaluation::{
    RamRafEvaluation, RamRafEvaluationInputClaims,
};
use jolt_witness::JoltWitnessOracle;

use super::{check_rounds, fixture_with_addresses};
use crate::{CudaBackend, CudaConfig, Policy, Raf, Scalar};

#[test]
fn ram_raf_matches_reference_with_collisions_across_shards() {
    let log_t = 11;
    let tau: Vec<_> = (0..log_t)
        .map(|i| Scalar::from_u64(u64::MAX - 39 * i as u64))
        .collect();
    let dimensions = ReadWriteDimensions::new(log_t, 6, 9, 3);
    let relation = RamRafEvaluation::new(
        dimensions,
        RamRafEvaluationDimensions::try_from(dimensions).unwrap(),
        6,
        0x1000,
        tau.clone(),
    );
    let points = Default::default();
    let challenges = NoChallenges::default();
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(Raf, Box::new(ReferenceBackend));
    // With 1003 physical rows the second worker's shard has no live rows.
    for physical in [1003, 1733] {
        let witness = fixture_with_addresses(log_t, physical, |i| match i % 7 {
            0 => 0,
            1 => 0x1000 + (i as u64 % 64) * 8,
            _ => 0x1000 + 63 * 8,
        });
        let table = JoltWitnessOracle::<Scalar>::oracle_table(
            &witness,
            JoltPolynomialId::Virtual(JoltVirtualPolynomial::RamAddress),
        )
        .unwrap();
        let claims = RamRafEvaluationInputClaims {
            ram_address: Polynomial::new(table).evaluate(&tau),
        };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut actual = slot
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert!(actual.implementation().contains("CudaRafScanner"));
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

    let invalid = fixture_with_addresses(log_t, 1025, |i| {
        0x1000 + if i == 1024 { 1 << 40 } else { 0 }
    });
    let claims = RamRafEvaluationInputClaims {
        ram_address: Scalar::zero(),
    };
    assert!(matches!(
        slot.prepare(
            &mut ProofSession::default(),
            &invalid,
            ProverInputs {
                relation: &relation,
                claims: &claims,
                points: &points,
                challenges: &challenges,
            },
        ),
        Err(KernelError::InvariantViolation { .. })
    ));
}
