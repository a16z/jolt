#![expect(clippy::unwrap_used, reason = "schedule tests require valid fixtures")]

use jolt_field::{Prime64Offset59, Ring};
use jolt_poly::CompressedPoly;
use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};

use crate::{BooleanHypercube, CompressedSumcheckProof, SumcheckVerifier};

use super::{DegreeSchedule, MemberDegrees};
use crate::SumcheckError;

type F = Prime64Offset59;

fn member(offset: usize, round_degrees: &[usize]) -> MemberDegrees {
    MemberDegrees {
        offset,
        degree: round_degrees.iter().copied().max().unwrap_or(1),
        round_degrees: round_degrees.to_vec(),
    }
}

#[test]
fn each_round_takes_the_largest_active_member_degree() {
    let schedule = DegreeSchedule::batched::<F>(
        6,
        [
            member(0, &[2, 2, 2, 2, 10, 10]),
            member(3, &[3, 3, 3]),
            member(1, &[1]),
        ],
    )
    .unwrap();
    assert_eq!(schedule.degrees(), &[2, 2, 2, 3, 10, 10]);
}

#[test]
fn rounds_without_an_active_member_have_degree_one() {
    let schedule = DegreeSchedule::batched::<F>(4, [member(0, &[3]), member(3, &[2])]).unwrap();
    assert_eq!(schedule.degrees(), &[3, 1, 1, 2]);
}

#[test]
fn members_outside_the_batch_are_rejected() {
    assert!(matches!(
        DegreeSchedule::batched::<F>(3, [member(2, &[1, 1])]),
        Err(SumcheckError::BatchMemberWindowOutOfRange {
            member: 0,
            offset: 2,
            rounds: 2,
            max_num_vars: 3
        })
    ));
    assert!(matches!(
        DegreeSchedule::batched::<F>(3, [member(usize::MAX, &[1])]),
        Err(SumcheckError::BatchMemberWindowOverflow { member: 0, .. })
    ));
}

#[test]
fn a_round_above_the_member_bound_is_rejected() {
    let mut above = member(0, &[2, 3]);
    above.degree = 2;
    assert!(matches!(
        DegreeSchedule::batched::<F>(2, [above]),
        Err(SumcheckError::MemberRoundDegreeAboveBound {
            member: 0,
            round: 1,
            got: 3,
            max: 2
        })
    ));
}

#[test]
fn validation_rejects_zero_and_unrepresentable_degrees() {
    assert!(matches!(
        DegreeSchedule::uniform(2, 0).validate::<F>(),
        Err(SumcheckError::ZeroBatchDegree { max_num_vars: 2 })
    ));
    assert!(matches!(
        DegreeSchedule::uniform(1, usize::MAX).validate::<F>(),
        Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
    ));
    assert!(DegreeSchedule::uniform(0, 0).validate::<F>().is_ok());
}

#[test]
fn scheduled_verifier_rejects_a_round_above_its_bound_before_absorbing() {
    let degrees = DegreeSchedule::batched::<F>(2, [member(0, &[2, 1])]).unwrap();
    let round = CompressedPoly::new(vec![F::from_u64(1), F::from_u64(2)]);
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![round; 2],
        pow_nonces: Vec::new(),
    };
    let tag = protocol_tag(b"scheduled-round-degree");
    let transcript = || prover_transcript::<Blake2b512>(&tag, b"");
    let mut verifier = transcript();
    assert!(matches!(
        SumcheckVerifier::verify_compressed_scheduled(
            F::from_u64(0),
            &degrees,
            &proof,
            BooleanHypercube,
            &mut verifier,
        ),
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
    assert_eq!(
        verifier.verifier_message::<[u8; 32]>(),
        transcript().verifier_message::<[u8; 32]>()
    );
}

#[cfg(feature = "prover")]
mod proving {
    use jolt_field::{One, F128};
    use jolt_poly::{UnivariatePoly, UnivariatePolynomial};
    use jolt_transcript::ProverState;

    use super::{member, protocol_tag, prover_transcript, Blake2b512, DegreeSchedule};
    use crate::{
        prove_batch, round_pow_bits, BatchMember, BatchPrelude, BooleanHypercube,
        ClearSumcheckRecorder, CompressedSumcheckProof, ProveRounds, ProvedBatch, SequentialRounds,
        SumcheckClaim, SumcheckError, SumcheckRecorder, SumcheckVerifier,
    };

    type F = F128;
    type T = ProverState<Blake2b512>;

    struct LinearMember(usize);

    impl ProveRounds<F> for LinearMember {
        fn num_rounds(&self) -> usize {
            self.0
        }

        fn prove_round(
            &mut self,
            _bind: Option<F>,
            _round: usize,
            previous_claim: F,
        ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
            Ok(UnivariatePoly::new(vec![F::one(), previous_claim]))
        }

        fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
            Ok(())
        }
    }

    fn transcript() -> T {
        prover_transcript::<Blake2b512>(&protocol_tag(b"clear-degree-schedule"), b"")
    }

    fn prove(degrees: DegreeSchedule) -> (ProvedBatch<F>, CompressedSumcheckProof<F>) {
        let rounds = degrees.num_rounds();
        let prelude = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: F::one(),
                coefficient: F::one(),
                rounds,
                offset: 0,
            }],
            degrees,
        )
        .unwrap();
        let mut member = LinearMember(rounds);
        let mut recorder = ClearSumcheckRecorder::<F>::new();
        let mut transcript = transcript();
        let proved = prove_batch(
            &prelude,
            &mut [&mut member],
            &mut SequentialRounds,
            &mut recorder,
            &mut transcript,
        )
        .unwrap();
        let proof = recorder.finish(&[], &mut transcript).unwrap().proof;
        (proved, proof)
    }

    #[test]
    fn uniform_schedule_preserves_legacy_proof_bytes_and_grinding() {
        let (rounds, bound) = (2, 3);
        let (scheduled, proof) = prove(DegreeSchedule::uniform(rounds, bound));
        let mut recorder = ClearSumcheckRecorder::<F>::new();
        let mut legacy_transcript = transcript();
        let first = UnivariatePoly::new(vec![F::one(), F::one()]);
        let first_challenge = recorder
            .absorb_round(&first, bound, &mut legacy_transcript)
            .unwrap();
        let second = UnivariatePoly::new(vec![F::one(), first.evaluate(first_challenge)]);
        let second_challenge = recorder
            .absorb_round(&second, bound, &mut legacy_transcript)
            .unwrap();
        let legacy = recorder.finish(&[], &mut legacy_transcript).unwrap().proof;

        let config = bincode::config::standard();
        assert_eq!(
            bincode::serde::encode_to_vec(&proof, config).unwrap(),
            bincode::serde::encode_to_vec(&legacy, config).unwrap(),
        );
        assert_eq!(proof.pow_nonces.len(), rounds);
        assert_eq!(scheduled.challenges, [first_challenge, second_challenge]);
        let reduced = SumcheckVerifier::verify_compressed(
            &SumcheckClaim::new(rounds, bound, F::one()),
            &proof,
            BooleanHypercube,
            &mut transcript(),
        )
        .unwrap();
        assert_eq!(reduced.value, second.evaluate(second_challenge));
    }

    #[test]
    fn nonuniform_schedule_uses_nonces_only_for_rounds_with_positive_difficulty() {
        let degrees = DegreeSchedule::batched::<F>(3, [member(0, &[1, 3, 1])]).unwrap();
        assert_eq!(round_pow_bits::<F, T>(1).unwrap(), 0);
        assert!(round_pow_bits::<F, T>(3).unwrap() > 0);
        let (proved, mut proof) = prove(degrees.clone());
        let widths: Vec<_> = proof
            .round_polynomials
            .iter()
            .map(|poly| poly.degree())
            .collect();
        assert_eq!(widths, [1, 3, 1]);
        assert_eq!(proof.pow_nonces.len(), 1);
        let reduced = SumcheckVerifier::verify_compressed_scheduled(
            F::one(),
            &degrees,
            &proof,
            BooleanHypercube,
            &mut transcript(),
        )
        .unwrap();
        assert_eq!(reduced.point.as_slice(), proved.challenges);
        assert_eq!(reduced.value, proved.final_claim);

        proof.pow_nonces.clear();
        assert!(matches!(
            SumcheckVerifier::verify_compressed_scheduled(
                F::one(),
                &degrees,
                &proof,
                BooleanHypercube,
                &mut transcript(),
            ),
            Err(SumcheckError::WrongNumberOfPowNonces {
                expected: 1,
                got: 0
            })
        ));
    }
}
