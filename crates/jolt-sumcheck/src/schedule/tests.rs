#![expect(clippy::unwrap_used, reason = "schedule tests require valid fixtures")]

use jolt_field::{Prime64Offset59, Ring, F128};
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
    assert!(schedule.degrees().eq([2, 2, 2, 3, 10, 10]));
}

#[test]
fn inactive_member_bounds_follow_the_padding_rule() {
    let members = [member(0, &[3]), member(3, &[2])];
    let constant_extension = DegreeSchedule::batched::<F>(4, members.clone()).unwrap();
    assert!(constant_extension.degrees().eq([3, 0, 0, 2]));
    assert!(constant_extension
        .into_compressed_widths()
        .degrees()
        .eq([3, 1, 1, 2]));
    let zero_extension = DegreeSchedule::batched::<F128>(4, members).unwrap();
    assert!(zero_extension.degrees().eq([3, 1, 1, 2]));
}

#[test]
fn batched_schedule_rejects_unrepresentable_round_storage() {
    assert!(matches!(
        DegreeSchedule::batched::<F>(usize::MAX, []),
        Err(SumcheckError::ScheduleAllocationFailed { rounds: usize::MAX })
    ));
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
fn scheduled_verifier_rejects_zero_degree_before_absorbing() {
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(vec![F::from_u64(1)]); 2],
        pow_nonces: Vec::new(),
    };
    let tag = protocol_tag(b"scheduled-zero-degree");
    let transcript = || prover_transcript::<Blake2b512>(&tag, b"");
    let mut verifier = transcript();
    assert!(matches!(
        SumcheckVerifier::verify_compressed_scheduled(
            F::from_u64(0),
            &DegreeSchedule::uniform(2, 0),
            &proof,
            BooleanHypercube,
            &mut verifier,
        ),
        Err(SumcheckError::ZeroBatchDegree { max_num_vars: 2 })
    ));
    assert_eq!(
        verifier.verifier_message::<[u8; 32]>(),
        transcript().verifier_message::<[u8; 32]>()
    );
}

#[test]
fn validation_rejects_unrepresentable_degrees() {
    assert!(matches!(
        DegreeSchedule::uniform(1, usize::MAX).validate::<F>(),
        Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
    ));
    assert!(DegreeSchedule::uniform(0, 0).validate::<F>().is_ok());
}

#[test]
fn empty_compressed_proof_accepts_only_without_nonces() {
    use jolt_field::F64;

    use crate::{RoundEncoding, SumcheckClaim};

    let claimed_sum = F64::from_u64(1);
    let claim = SumcheckClaim::new(0, 1, claimed_sum);
    let schedule = DegreeSchedule::uniform(0, 1).with_round_encoding(RoundEncoding::ScheduledWidth);
    let mut proof = CompressedSumcheckProof {
        round_polynomials: Vec::new(),
        pow_nonces: Vec::new(),
    };
    let tag = protocol_tag(b"empty-schedule-pow");
    let transcript = || prover_transcript::<Blake2b512>(&tag, b"");
    let verify = |proof: &CompressedSumcheckProof<F64>| {
        [
            SumcheckVerifier::verify_compressed(&claim, proof, BooleanHypercube, &mut transcript()),
            SumcheckVerifier::verify_compressed_scheduled(
                claimed_sum,
                &schedule,
                proof,
                BooleanHypercube,
                &mut transcript(),
            ),
        ]
    };
    for reduction in verify(&proof) {
        let reduction = reduction.unwrap();
        assert!(reduction.point.is_empty());
        assert_eq!(reduction.value, claimed_sum);
    }
    proof.pow_nonces.push(0);
    for reduction in verify(&proof) {
        assert!(matches!(
            reduction,
            Err(SumcheckError::WrongNumberOfPowNonces {
                expected: 0,
                got: 1,
            })
        ));
    }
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

#[test]
fn scheduled_verifier_rejects_a_short_nonuniform_round_before_absorbing() {
    let degrees = DegreeSchedule::batched::<F>(2, [member(0, &[1, 2])]).unwrap();
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(vec![F::from_u64(1)]); 2],
        pow_nonces: Vec::new(),
    };
    let tag = protocol_tag(b"scheduled-short-round");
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
        Err(SumcheckError::WrongRoundWidth {
            round: 1,
            expected: 2,
            got: 1,
        })
    ));
    assert_eq!(
        verifier.verifier_message::<[u8; 32]>(),
        transcript().verifier_message::<[u8; 32]>()
    );
}

#[cfg(feature = "prover")]
mod proving {
    use jolt_field::{One, Zero, F128};
    use jolt_poly::{CompressedPoly, UnivariatePoly, UnivariatePolynomial};
    use jolt_transcript::{FieldTranscript, ProverState, ProverTranscript, Transcript};

    use super::{
        member, protocol_tag, prover_transcript, Blake2b512, DegreeSchedule, MemberDegrees,
    };
    use crate::{
        append_compressed_round, prove_batch, round_pow_bits, BatchMember, BatchPrelude,
        BooleanHypercube, ClearSumcheckRecorder, CompressedSumcheckProof, ProveRounds, ProvedBatch,
        SequentialRounds, SumcheckClaim, SumcheckError, SumcheckRecorder, SumcheckVerifier,
    };

    type F = F128;
    type T = ProverState<Blake2b512>;

    struct TestMember {
        rounds: usize,
        first_quadratic: Option<F>,
    }

    impl ProveRounds<F> for TestMember {
        fn num_rounds(&self) -> usize {
            self.rounds
        }

        fn prove_round(
            &mut self,
            _bind: Option<F>,
            round: usize,
            previous_claim: F,
        ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
            let coefficients = match (round, self.first_quadratic) {
                (0, Some(quadratic)) => vec![F::one(), previous_claim - quadratic, quadratic],
                _ => vec![F::one(), previous_claim],
            };
            Ok(UnivariatePoly::new(coefficients))
        }

        fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
            Ok(())
        }
    }

    fn transcript() -> T {
        prover_transcript::<Blake2b512>(&protocol_tag(b"clear-degree-schedule"), b"")
    }

    fn prove(degrees: DegreeSchedule) -> (ProvedBatch<F>, CompressedSumcheckProof<F>) {
        prove_with_first_quadratic(degrees, None, &mut transcript()).unwrap()
    }

    fn prove_with_first_quadratic(
        degrees: DegreeSchedule,
        first_quadratic: Option<F>,
        transcript: &mut T,
    ) -> Result<(ProvedBatch<F>, CompressedSumcheckProof<F>), SumcheckError<F>> {
        let rounds = degrees.num_rounds();
        let prelude = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: F::one(),
                coefficient: F::one(),
                rounds,
                offset: 0,
            }],
            degrees,
        )?;
        let mut member = TestMember {
            rounds,
            first_quadratic,
        };
        let mut recorder = ClearSumcheckRecorder::<F>::new();
        let proved = prove_batch(
            &prelude,
            &mut [&mut member],
            &mut SequentialRounds,
            &mut recorder,
            transcript,
        )?;
        let proof = recorder.finish(&[], transcript)?.proof;
        Ok((proved, proof))
    }

    #[test]
    fn default_scheduler_preserves_batch_proof_bytes() {
        let nonuniform = DegreeSchedule::batched::<F>(3, [member(0, &[1, 3, 1])]).unwrap();
        // Serialized by the batch prover before grouped scheduling.
        let uniform_bytes = [
            2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 2, 2, 0,
        ];
        let nonuniform_bytes = [
            3, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 5,
        ];
        for (degrees, expected) in [
            (DegreeSchedule::uniform(2, 3), uniform_bytes.as_slice()),
            (nonuniform, nonuniform_bytes.as_slice()),
        ] {
            let (_, proof) = prove(degrees);
            let bytes = bincode::serde::encode_to_vec(&proof, bincode::config::standard()).unwrap();
            assert_eq!(bytes, expected);
        }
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
        assert_eq!(
            SumcheckVerifier::verify_compressed_scheduled(
                F::one(),
                &DegreeSchedule::uniform(rounds, bound),
                &proof,
                BooleanHypercube,
                &mut transcript(),
            )
            .unwrap(),
            reduced
        );
    }

    #[test]
    fn batch_prover_accepts_zero_and_rejects_nonzero_above_the_round_bound() {
        for degrees in [
            DegreeSchedule::batched::<F>(
                1,
                [MemberDegrees {
                    offset: 0,
                    degree: 2,
                    round_degrees: vec![1],
                }],
            )
            .unwrap(),
            DegreeSchedule::batched::<F>(2, [member(0, &[1, 2])]).unwrap(),
        ] {
            let (proved, proof) =
                prove_with_first_quadratic(degrees.clone(), Some(F::zero()), &mut transcript())
                    .unwrap();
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

            let mut rejected = transcript();
            assert!(matches!(
                prove_with_first_quadratic(degrees, Some(F::one()), &mut rejected),
                Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
            ));
            assert_eq!(
                rejected.verifier_message::<[u8; 32]>(),
                transcript().verifier_message::<[u8; 32]>()
            );
        }
    }

    #[test]
    fn scheduled_verifier_accepts_a_nonce_only_at_the_lower_positive_difficulty() {
        let (high, low) = (8, 2);
        let high_bits = round_pow_bits::<F, T>(high).unwrap();
        let low_bits = round_pow_bits::<F, T>(low).unwrap();
        assert!(0 < low_bits && low_bits < high_bits);

        let degrees = DegreeSchedule::batched::<F>(2, [member(0, &[high, low])]).unwrap();
        let high_poly = CompressedPoly::new(vec![F::one(); high]);
        let low_poly = CompressedPoly::new(vec![F::one(); low]);
        let mut initial = transcript();
        append_compressed_round(&mut initial, high_poly.coeffs_except_linear_term());
        let high_nonce = initial.public_grind(high_bits).unwrap().unwrap();
        let first: F = initial.challenge().unwrap();

        let before_last = || {
            let mut replay = transcript();
            append_compressed_round(&mut replay, high_poly.coeffs_except_linear_term());
            replay
                .check_public_grind(high_bits, Some(high_nonce))
                .unwrap();
            let _: F = replay.challenge().unwrap();
            append_compressed_round(&mut replay, low_poly.coeffs_except_linear_term());
            replay
        };
        let low_nonce = (0..u64::MAX)
            .find(|&nonce| {
                before_last()
                    .check_public_grind(low_bits, Some(nonce))
                    .is_ok()
                    && before_last()
                        .check_public_grind(high_bits, Some(nonce))
                        .is_err()
            })
            .unwrap();
        let proof = CompressedSumcheckProof {
            round_polynomials: vec![high_poly, low_poly],
            pow_nonces: vec![high_nonce, low_nonce],
        };
        let reduced = SumcheckVerifier::verify_compressed_scheduled(
            F::one(),
            &degrees,
            &proof,
            BooleanHypercube,
            &mut transcript(),
        )
        .unwrap();
        assert!(reduced.point.as_slice().starts_with(&[first]));
        assert!(matches!(
            SumcheckVerifier::verify_compressed(
                &SumcheckClaim::new(2, high, F::one()),
                &proof,
                BooleanHypercube,
                &mut transcript(),
            ),
            Err(SumcheckError::ProofOfWorkRejected { round: 1 })
        ));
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
