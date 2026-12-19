use jolt_claims::protocols::jolt::geometry::booleanity::BooleanityDimensions;
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_field::{Ring, Zero};
use jolt_kernels::{KernelError, PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage6a::booleanity::{
    BooleanityAddressPhase, BooleanityAddressPhaseChallenges,
};

use jolt_verifier::stages::stage6b::booleanity::{
    Booleanity, BooleanityCyclePhaseChallenges, BooleanityInputClaims,
};

use super::{cap_dense_rows, check_rounds, fixture_with_addresses, round_challenge};
use crate::{BooleanityAddress, BooleanityCycle, CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn booleanity_phases_match_reference_with_cold_rows_and_shard_padding() {
    check_booleanity(&[(11, 937, 0, 300), (14, 9217, 37, 0)]);
}

#[test]
fn booleanity_tables_deferred_to_fused_width_32_match_reference() {
    // 512-row tables move materialization from width 16 to a fused bind
    // at width 32 for 2^15 cycles per worker.
    cap_dense_rows(512);
    check_booleanity(&[(16, (1 << 15) + 4099, 37, 0)]);
}

fn check_booleanity(cases: &[(usize, usize, u64, u64)]) {
    let layout = JoltRaPolynomialLayout::new(32, 1, 2).unwrap();
    let point = |seed, len| {
        (0..len)
            .map(|i| Scalar::from_u64(seed + 19 * i as u64))
            .collect()
    };
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0, 0],
        policy: Policy::Strict,
        debug_poison: true,
        ..Default::default()
    })
    .unwrap();
    let slot = backend.slot(BooleanityAddress, Box::new(ReferenceBackend));
    let cycle = backend.slot(BooleanityCycle, Box::new(ReferenceBackend));
    for &(log_t, live, gamma, seed) in cases {
        let relation = BooleanityAddressPhase::new(
            BooleanityDimensions::new(layout, log_t, 4),
            point(900, 4),
            point(seed, log_t),
        );
        let challenges = BooleanityAddressPhaseChallenges {
            reference_address: point(700, 4),
            gamma: Scalar::from_u64(gamma),
        };
        let claims = Default::default();
        let points = Default::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            challenges: &challenges,
            points: &points,
        };
        if seed == 0 {
            let load = (1usize << (log_t - 1)).next_multiple_of(3);
            let invalid =
                fixture_with_addresses(log_t, load + 1, |i| if i == load { 0x1200 } else { 0 });
            assert!(matches!(
                slot.prepare(&mut ProofSession::default(), &invalid, inputs()),
                Err(KernelError::InvariantViolation { .. })
            ));
        }
        let witness = fixture_with_addresses(log_t, live, |i| match i % 7 {
            0 => 0,
            _ => 0x1000 + (i as u64 % 64) * 8,
        });
        let mut session = ProofSession::default();
        let mut actual = slot.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains("CudaHistogram"));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(actual.as_mut(), expected.as_mut(), &claims, Scalar::zero());

        let point: Vec<_> = (0..actual.num_rounds()).map(round_challenge).collect();
        let r_address = relation
            .derive_opening_points(&point, &points)
            .unwrap()
            .intermediate;
        let claims = BooleanityInputClaims {
            address_phase: expected.output_claims(&claims).unwrap().intermediate,
        };
        let points = BooleanityInputClaims {
            address_phase: r_address.clone(),
        };
        let relation = Booleanity::new(
            relation.dimensions(),
            r_address,
            challenges.reference_address,
            relation.reference_cycle(),
        );
        let challenges = BooleanityCyclePhaseChallenges {
            gamma: challenges.gamma,
        };
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        if gamma == 0 {
            session = ProofSession::default();
        }
        let mut actual = cycle.prepare(&mut session, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains("CudaBooleanityCycle"));
        let mut expected = ReferenceBackend
            .prepare(&mut ProofSession::default(), &witness, inputs())
            .unwrap();
        check_rounds(
            actual.as_mut(),
            expected.as_mut(),
            &claims,
            claims.address_phase,
        );
        let point: Vec<_> = (0..actual.num_rounds()).map(round_challenge).collect();
        let outputs = relation.derive_opening_points(&point, &points).unwrap();
        actual
            .validate_derived_tables(&relation, &points, &outputs, &challenges)
            .unwrap();
    }
}
