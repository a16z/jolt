use std::any::type_name;

use jolt_claims::protocols::composed::r1cs::SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE;
use jolt_claims::protocols::jolt::geometry::spartan::SpartanOuterDimensions;
use jolt_claims::NoChallenges;
use jolt_field::Ring;
use jolt_kernels::reference::spartan_outer::ReferenceOuterRemainder;
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::lagrange::centered_domain_start;
use jolt_verifier::stages::stage1::outer_remainder::{
    outer_remainder_input_values_from_uniskip_output, OuterRemainder,
};

use super::cap_dense_rows;
use crate::outer::CudaOuter;
use crate::tests::fixture;
use crate::{CudaBackend, CudaConfig, Policy, Scalar};

#[test]
fn outer_front_rounds_and_openings_match_reference() {
    // At 2^14 cycles the inner table is as wide as a 128-thread uni-skip
    // block, which takes outer_uniskip's shared outer factor branch. 2^10
    // cycles leave 512 per worker, below the Fp128 cached first bind.
    check_outer(
        2,
        &[
            (11, 1003, 0),
            (11, 1733, 167),
            (10, 1003, 167),
            (14, 9001, 167),
        ],
    );
}

#[test]
fn outer_tables_deferred_to_width_64_match_reference() {
    // 4096-row tables write at prefix width 64 for 2^18 cycles. At 2048
    // rows, spare could not hold the width-64 prefix coefficients.
    cap_dense_rows(4096);
    check_outer(1, &[(18, 200_003, 167)]);
}

fn check_outer(workers: usize, cases: &[(usize, usize, u64)]) {
    let backend = CudaBackend::new(CudaConfig {
        devices: vec![0; workers],
        policy: Policy::Strict,
        ..Default::default()
    })
    .unwrap();
    let (front, remainder) = backend.paired::<CudaOuter>(
        Box::new(ReferenceBackend),
        Box::new(ReferenceOuterRemainder),
    );
    let reference: &dyn UniskipKernel<Scalar, OuterRemainder<Scalar>> = &ReferenceBackend;
    // These extraction fixtures satisfy the pair of RAM-address constraints
    // at the first base node, but need not satisfy the complete R1CS.
    let r = Scalar::from_i64(centered_domain_start(SPARTAN_OUTER_UNISKIP_DOMAIN_SIZE).unwrap());
    for &(log_t, physical, low) in cases {
        let mut tau: Vec<_> = (0..log_t + 2)
            .map(|i| Scalar::from_u64(13 * i as u64 + 37))
            .collect();
        *tau.get_mut(log_t - 1).unwrap() = Scalar::from_u64(low);
        let relation = OuterRemainder::new(SpartanOuterDimensions::rv64(log_t), tau.clone(), r);
        let witness = fixture(log_t, physical);
        let mut cpu = ProofSession::default();
        let mut gpu = ProofSession::default();
        reference.prepare(&mut cpu, log_t, &tau, &witness).unwrap();
        front.prepare(&mut gpu, log_t, &tau, &witness).unwrap();
        let poly = reference.first_round_poly(&mut cpu, &[], &()).unwrap();
        assert_eq!(front.first_round_poly(&mut gpu, &[], &()).unwrap(), poly);
        let mut claim = poly.evaluate(r);
        let claims = outer_remainder_input_values_from_uniskip_output(claim);
        let points = Default::default();
        let challenges = NoChallenges::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &challenges,
        };
        let mut expected = ReferenceOuterRemainder
            .prepare(&mut cpu, &witness, inputs())
            .unwrap();
        let mut actual = remainder.prepare(&mut gpu, &witness, inputs()).unwrap();
        assert!(actual.implementation().contains(type_name::<CudaOuter>()));
        let mut bind = None;
        for round in 0..=log_t {
            let poly = expected.prove_round(bind, round, claim).unwrap();
            assert_eq!(
                actual.prove_round(bind, round, claim).unwrap(),
                poly,
                "round {round}"
            );
            let challenge = Scalar::from_u64(11 * round as u64 + 29);
            claim = poly.evaluate(challenge);
            bind = Some(challenge);
        }
        expected.finish_rounds(bind.unwrap()).unwrap();
        actual.finish_rounds(bind.unwrap()).unwrap();
        assert_eq!(
            actual.output_claims(&claims).unwrap(),
            expected.output_claims(&claims).unwrap()
        );
    }
}
