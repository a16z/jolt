use super::*;
use crate::optimized::parity::{probe_input_claim, synthetic_point_for};
use crate::optimized::registers_read_write::test_support::{
    assert_kernel_parity_with_session, assert_prepared_kernel_parity,
};
use crate::optimized::testing::{fixture_lowest_address, FixtureShape};
use crate::reference::views::cycle_fold;
use crate::ReferenceBackend;
use jolt_claims::protocols::jolt::geometry::ram::{
    ram_ra_raf_evaluation, RamRafEvaluationDimensions,
};
use jolt_claims::protocols::jolt::relations::ram::RamRafEvaluationInputClaims;
use jolt_claims::NoChallenges;
use jolt_verifier::stages::stage2::ram_read_write_checking::{
    RamReadWriteChallenges, RamReadWriteInputClaims,
};

/// Extend the existing captured-increment oracle: prepare both stage2 members,
/// then drive RW through native/bounded/hot traversal and CPU address handoff.
pub(crate) fn check_stage2(
    session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<F>,
    shape: FixtureShape,
) {
    let mut slot = MetalRamReadWrite::new().unwrap();
    slot.min_prefix = 1;
    let mut tau = synthetic_point_for::<F>(shape.log_t, 17);
    tau[shape.log_t - 1] = F::zero();
    tau[shape.log_t - 2] = F::one();
    let mut binds = synthetic_point_for::<F>(shape.log_t + shape.log_k(), 71);
    binds[0] = F::zero();
    binds[1] = F::one();
    let dims = ReadWriteDimensions::new(shape.log_t, shape.log_k(), shape.log_t, shape.log_k());
    let relation = RamReadWriteChecking::<F>::new(dims, shape.log_k(), tau);
    let claims = RamReadWriteInputClaims {
        ram_read_value: F::zero(),
        ram_write_value: F::zero(),
    };
    let points = RamReadWriteInputClaims::<Vec<F>>::default();
    let challenges = RamReadWriteChallenges {
        gamma: F::from_u64(47),
    };
    let inputs = || ProverInputs {
        relation: &relation,
        claims: &claims,
        points: &points,
        challenges: &challenges,
    };
    let mut reference = ReferenceBackend
        .prepare(&mut ProofSession::default(), witness, inputs())
        .unwrap();
    let initial = probe_input_claim(reference.as_mut());
    let resident = slot.prepare(session, witness, inputs()).unwrap();
    let source = session
        .state::<RafSource>()
        .expect("force resident RAM preparation");
    let released = source.plane.clone();
    {
        let plane = source.plane.upgrade().unwrap();
        let address = plane.lock().unwrap();
        assert_eq!(address.bound, 0);
        let (cold, bounded, hot) = address.route_counts();
        assert!(cold > 0 && bounded > 0 && hot > 0);
    }
    assert!(session.state::<SparseSource>().is_some());

    // RAF receives a different point and consumes the immutable plane before RW binds.
    let raf_tau = synthetic_point_for::<F>(shape.log_t, 83);
    let raf = RamRafEvaluation::<F>::new(
        dims,
        RamRafEvaluationDimensions::try_from(dims).unwrap(),
        shape.log_k(),
        fixture_lowest_address(),
        raf_tau.clone(),
    );
    let raf_claims = RamRafEvaluationInputClaims {
        ram_address: F::zero(),
    };
    let raf_points = RamRafEvaluationInputClaims::<Vec<F>>::default();
    let raf_challenges = NoChallenges::default();
    let folded =
        cycle_fold::<F>(witness, ram_ra_raf_evaluation(), shape.log_k(), &raf_tau).unwrap();
    let claim = folded
        .iter()
        .enumerate()
        .map(|(k, value)| F::from_u64(8 * k as u64 + fixture_lowest_address()) * *value)
        .sum();
    assert_kernel_parity_with_session(
        session,
        &slot.raf(),
        witness,
        &raf,
        &raf_claims,
        &raf_points,
        &raf_challenges,
        claim,
        &synthetic_point_for::<F>(shape.log_k(), 89),
    );
    assert!(session.state::<RafSource>().is_none());
    assert_prepared_kernel_parity(
        reference,
        resident,
        &relation,
        &claims,
        &points,
        &challenges,
        initial,
        &binds,
    );
    assert!(released.upgrade().is_none());
}
