use super::{check_rounds, fixture};
use crate::{CudaBackend, CudaConfig, Inc, Policy, Scalar};
use jolt_claims::protocols::jolt::geometry::claim_reductions::increments::{
    ram_inc_reduced, rd_inc_reduced,
};
use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
use jolt_field::Ring;
use jolt_kernels::{PrepareKernel, ProofSession, ProverInputs, ReferenceBackend};
use jolt_poly::Polynomial;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage6b::inc_claim_reduction::{
    IncClaimReduction, IncClaimReductionChallenges, IncClaimReductionInputClaims,
};
use jolt_witness::JoltWitnessOracle;

#[test]
fn increment_rounds_match_reference_with_signed_deltas_and_shard_padding() {
    // Two workers at 2^15 give each Q tile two rows.
    let log_t = 15;
    let witness = fixture(log_t, 17333);
    let point = |seed| {
        (0..log_t)
            .map(|i| Scalar::from_u64((i as u64 + 1) * seed))
            .collect::<Vec<_>>()
    };
    let relation = IncClaimReduction::new(
        TraceDimensions::new(log_t),
        point(3),
        point(5),
        point(7),
        point(11),
    );
    let [a, b, c, d] = relation.cycle_points();
    let table =
        |id| Polynomial::new(JoltWitnessOracle::<Scalar>::oracle_table(&witness, id).unwrap());
    let ram = table(ram_inc_reduced().polynomial_id());
    let rd = table(rd_inc_reduced().polynomial_id());
    let claims = IncClaimReductionInputClaims {
        ram_inc_read_write: ram.evaluate(a),
        ram_inc_val_check: ram.evaluate(b),
        rd_inc_read_write: rd.evaluate(c),
        rd_inc_val_evaluation: rd.evaluate(d),
    };
    let challenges = IncClaimReductionChallenges {
        gamma: Scalar::from_u64(29),
    };
    let points = Default::default();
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
    let mut actual = backend
        .slot(Inc, Box::new(ReferenceBackend))
        .prepare(&mut ProofSession::default(), &witness, inputs())
        .unwrap();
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
