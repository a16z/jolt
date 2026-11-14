#![expect(clippy::unwrap_used, reason = "independent reference oracle")]
use super::super::tests::true_input_claim;
use super::*;
use crate::optimized::native_operands::{ForClaimReduction, ForInput};
use crate::optimized::registers_read_write::test_support::structured_fixture;
use crate::optimized::spartan_product::metal::MetalProductUniskip;
use crate::reference::spartan_outer::ReferenceOuterRemainder;
use crate::ReferenceBackend;
use jolt_claims::NoChallenges;
use jolt_field::One;
use jolt_verifier::stages::stage1::outer_remainder::outer_remainder_input_values_from_uniskip_output;
use jolt_witness::{collect_bundles, RowSource};

#[test]
fn shared_outer_source_matches_reference_and_hands_off() {
    let product = MetalProductUniskip::new().unwrap();
    let mut slot = product.outer().unwrap();
    let gpu = Arc::get_mut(&mut slot.0).unwrap();
    gpu.min_prefix = 1;
    gpu.reduce_rows = 3;
    let log_t = 10;
    let mut tau: Vec<_> = (0..log_t + 2)
        .map(|i| F::from_u64(29 + 13 * i as u64))
        .collect();
    tau[log_t] = F::one();
    tau[log_t - 1] = F::zero();
    structured_fixture(771).with_plane(log_t, |witness| {
        let mut reference_session = ProofSession::default();
        <ReferenceBackend as UniskipKernel<F, OuterRemainder<F>>>::prepare(
            &ReferenceBackend,
            &mut reference_session,
            log_t,
            &tau,
            witness,
        )
        .unwrap();
        let mut session = ProofSession::default();
        let prepared = slot
            .early_capture()
            .prepare(witness, log_t)
            .unwrap()
            .capture()
            .unwrap()
            .unwrap();
        let identity = witness.random_access().unwrap();
        assert!(prepared
            .validate(&slot.0, &identity, 1 << (log_t + 1))
            .is_err());
        structured_fixture(1).with_plane(log_t, |other| {
            assert!(prepared
                .validate(&slot.0, &other.random_access().unwrap(), 1 << log_t)
                .is_err());
        });
        let prepared_source = Arc::downgrade(&prepared.source.shared);
        session.park(prepared);
        slot.prepare(&mut session, log_t, &tau, witness).unwrap();
        assert!(session.state::<PreparedOuterSource>().is_none());
        assert!(Arc::ptr_eq(
            &prepared_source.upgrade().unwrap(),
            &session.state::<ForProduct>().unwrap().0
        ));
        assert!(session
            .state::<SpartanOuterCarry<F>>()
            .unwrap()
            .compute
            .is_some());
        let shared = &session.state::<ForProduct>().unwrap().0;
        // At most256 rows per category group: this prefix requires multiple
        // three-group reduction tiles without a trace-sized test fixture.
        assert!(shared.core.lock().unwrap().prefix > 3 * 256);
        let weak_shared = Arc::downgrade(shared);
        let reference_uniskip =
            <ReferenceBackend as UniskipKernel<F, OuterRemainder<F>>>::first_round_poly(
                &ReferenceBackend,
                &mut reference_session,
                &[],
                &(),
            )
            .unwrap();
        assert_eq!(
            slot.first_round_poly(&mut session, &[], &()).unwrap(),
            reference_uniskip
        );
        let r0 = F::from_u64(9173);
        let rows = collect_bundles::<SpartanOuterRow>(witness, 1 << log_t).unwrap();
        let previous = true_input_claim(&rows, &tau, r0, log_t);
        let relation = OuterRemainder::new(SpartanOuterDimensions::rv64(log_t), tau.clone(), r0);
        let claims = outer_remainder_input_values_from_uniskip_output(previous);
        let points = SumcheckInputPoints::<F, OuterRemainder<F>>::default();
        let no_challenges = NoChallenges::<F>::default();
        let inputs = || ProverInputs {
            relation: &relation,
            claims: &claims,
            points: &points,
            challenges: &no_challenges,
        };
        let mut reference = ReferenceOuterRemainder
            .prepare(&mut reference_session, witness, inputs())
            .unwrap();
        let mut metal = OuterRemainderKernel::prepare(session.take().unwrap(), &inputs()).unwrap();
        assert!(matches!(metal.columns, PrefixProducts::Device(_)));
        let challenges: Vec<_> = (0..=log_t)
            .map(|i| F::from_u64(if i < 2 { i as u64 } else { 523 + 17 * i as u64 }))
            .collect();
        let mut previous = previous;
        for (round, &challenge) in challenges.iter().enumerate() {
            let bind = (round > 0).then(|| challenges[round - 1]);
            let expected = reference.prove_round(bind, round, previous).unwrap();
            assert_eq!(
                metal.prove_round(bind, round, previous).unwrap(),
                expected,
                "round {round}"
            );
            previous = expected.evaluate(challenge);
        }
        reference.finish_rounds(challenges[log_t]).unwrap();
        metal.finish_rounds(challenges[log_t]).unwrap();
        assert!(matches!(metal.columns, PrefixProducts::Cpu { .. }));
        assert_eq!(
            metal.output_claims(&claims).unwrap(),
            reference.output_claims(&claims).unwrap()
        );
        drop(metal);
        drop(reference);
        let shared = weak_shared.upgrade().unwrap();
        product
            .prepare(&mut session, log_t, &tau[..log_t], witness)
            .unwrap();
        assert!(session.state::<ForProduct>().is_none());
        assert!(Arc::ptr_eq(
            &shared,
            &session.state::<ForClaimReduction>().unwrap().0
        ));
        assert!(Arc::ptr_eq(
            &shared.core,
            &session.state::<ForInput>().unwrap().0
        ));
        drop(shared);
        drop(session);
        assert!(weak_shared.upgrade().is_none());
        let capability = slot.early_capture();
        drop(slot);
        assert!(capability.prepare(witness, log_t).is_none());
    });
}

#[test]
fn shift_prefix_sums_from_outer_rows_match_reference() {
    use crate::optimized::registers_read_write::test_support::assert_kernel_parity_with_session;
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::{JoltPolynomialId, JoltVirtualPolynomial};
    use jolt_poly::EqPlusOnePolynomial;
    use jolt_riscv::InstructionFlags;
    use jolt_verifier::stages::stage3::spartan_shift::{
        SpartanShift, SpartanShiftChallenges, SpartanShiftInputClaims,
    };
    use jolt_witness::JoltWitnessOracle;

    let product = MetalProductUniskip::new().unwrap();
    let mut slot = product.outer().unwrap();
    Arc::get_mut(&mut slot.0).unwrap().min_prefix = 1;
    let shift_slot = slot.shift().unwrap();
    let log_t = 10;
    let mut tau: Vec<_> = (0..log_t + 2)
        .map(|i| F::from_u64(29 + 13 * i as u64))
        .collect();
    tau[log_t] = F::one();
    tau[log_t - 1] = F::zero();
    let point = |seed: u64| -> Vec<F> {
        (0..log_t)
            .map(|i| F::from_u64(seed + 1009 * (i as u64 + 1) * (i as u64 + 3)))
            .collect()
    };
    structured_fixture(771).with_plane(log_t, |witness| {
        let mut session = ProofSession::default();
        slot.prepare(&mut session, log_t, &tau, witness).unwrap();
        assert!(session.state::<shift::ForShift>().is_some());

        let (r_outer, r_product) = (point(0x07E5), point(0xFACE));
        let gamma = F::from_u64(0x5EED_0F0F_1234_5678);
        let relation = SpartanShift::<F>::new(
            TraceDimensions::new(log_t),
            r_outer.clone(),
            r_product.clone(),
        );
        let table = |polynomial: JoltVirtualPolynomial| -> Vec<F> {
            JoltWitnessOracle::<F>::oracle_table(witness, JoltPolynomialId::Virtual(polynomial))
                .unwrap()
        };
        let unexpanded_pc = table(JoltVirtualPolynomial::UnexpandedPC);
        let pc = table(JoltVirtualPolynomial::PC);
        let is_virtual = table(JoltVirtualPolynomial::OpFlags(
            CircuitFlags::VirtualInstruction,
        ));
        let is_first = table(JoltVirtualPolynomial::OpFlags(
            CircuitFlags::IsFirstInSequence,
        ));
        let is_noop = table(JoltVirtualPolynomial::InstructionFlags(
            InstructionFlags::IsNoop,
        ));
        let eq1_outer = EqPlusOnePolynomial::evals(&r_outer, None).1;
        let eq1_product = EqPlusOnePolynomial::evals(&r_product, None).1;
        let (gamma_2, gamma_3) = (gamma * gamma, gamma * gamma * gamma);
        let gamma_4 = gamma_3 * gamma;
        let input_claim: F = (0..1usize << log_t)
            .map(|j| {
                eq1_outer[j]
                    * (unexpanded_pc[j]
                        + gamma * pc[j]
                        + gamma_2 * is_virtual[j]
                        + gamma_3 * is_first[j])
                    + gamma_4 * eq1_product[j] * (F::one() - is_noop[j])
            })
            .sum();
        assert_kernel_parity_with_session(
            &mut session,
            &shift_slot,
            witness,
            &relation,
            &SpartanShiftInputClaims::default(),
            &SpartanShiftInputClaims::<Vec<F>>::default(),
            &SpartanShiftChallenges { gamma },
            input_claim,
            &point(0xC0DE),
        );
        // One dispatch for the prefix–suffix sums and one for the dense folds.
        assert_eq!(shift_slot.dispatches(), 2);
        assert!(session.state::<shift::ForShift>().is_none());
    });
}
