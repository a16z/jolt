use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_field::{Ring, Zero};
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_verifier::stages::stage6a::booleanity::{
    BooleanityAddressPhase, BooleanityAddressPhaseChallenges,
};

use super::{check_rounds, fixture_with_addresses};
use crate::{BooleanityAddress, CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn booleanity_address_matches_reference_with_cold_rows_and_shard_padding() {
    let log_t = 11;
    let layout = JoltRaPolynomialLayout::new(32, 1, 2).unwrap();
    let point = |seed, len| {
        (0..len)
            .map(|i| Scalar::from_u64(seed + 19 * i as u64))
            .collect()
    };
    let relation = BooleanityAddressPhase::new(
        BooleanityDimensions::new(layout, log_t, 4),
        point(900, 4),
        point(300, log_t),
    );
    let challenges = BooleanityAddressPhaseChallenges {
        reference_address: point(700, 4),
        gamma: Scalar::from_u64(37),
    };
    let claims = Default::default();
    let points = Default::default();
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        challenges: &challenges,
        points: &points,
    };
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(BooleanityAddress, Box::new(ReferenceBackend));
    let invalid = fixture_with_addresses(log_t, 1025, |i| if i == 1024 { 0x1200 } else { 0 });
    assert!(matches!(
        slot.prepare(&mut ProofSession::default(), &invalid, inputs()),
        Err(KernelError::InvariantViolation { .. })
    ));
    for live in [937, 1913] {
        let witness = fixture_with_addresses(log_t, live, |i| match i % 7 {
            0 => 0,
            _ => 0x1000 + (i as u64 % 64) * 8,
        });
        let mut actual = slot
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        assert!(actual.implementation().contains("CudaBooleanity"));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, Scalar::zero());
    }
}
