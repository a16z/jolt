#![expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::wildcard_enum_match_arm,
    clippy::indexing_slicing,
    reason = "tests may panic on assertion failures, index directly, and match errors with catch-all arms"
)]

use jolt_crypto::{Bn254, Bn254G1, JoltGroup, Pedersen, PedersenSetup, VectorCommitment};
use jolt_field::{Field, Fr, Prime128Offset6A23801F, Prime32Offset99, Ring, Zero};
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_transcript::{
    prover_transcript, Blake2b512, Encoding, FieldTranscript, PrivateChannel, ProverState,
    ProverTranscript, Transcript,
};
use rand_core::OsRng;

use crate::claim::{EvaluationClaim, SumcheckClaim, SumcheckStatement};
use crate::committed::{
    CommittedOutputClaims, CommittedRound, CommittedRoundWitness, CommittedSumcheckConsistency,
    CommittedSumcheckProof, VerifiedCommittedRound,
};
use crate::error::SumcheckError;
use crate::proof::{ClearProof, ClearSumcheckProof, CompressedSumcheckProof, SumcheckProof};
use crate::round_proof::{append_compressed_round, ClearRound, RoundMessage};
use crate::schedule::{DegreeSchedule, MemberDegrees};
use crate::verifier::SumcheckVerifier;
use crate::{
    round_pow_bits, BatchedCommittedSumcheckConsistency, BooleanHypercube, CenteredIntegerDomain,
    RoundEncoding, SumcheckDomain,
};

type F = Fr;
/// BN254 challenges need no proof of work, so the proof-of-work tests run
/// over Akita's field, whose rounds grind.
type P = Prime128Offset6A23801F;
type PT = ProverState<Blake2b512>;

fn pow_bits(degree: usize) -> u32 {
    round_pow_bits::<F, ProverState<Blake2b512>>(degree).unwrap()
}

/// Replays the verifier's round loop on `transcript` — absorb, proof of work,
/// challenge — and returns the nonces it grinds at the difficulty for `degree`.
fn grind_rounds<R: RoundMessage>(
    rounds: &[R],
    degree: usize,
    transcript: &mut ProverState<Blake2b512>,
) -> Vec<u64> {
    rounds
        .iter()
        .filter_map(|round| {
            round.append_to_transcript(transcript);
            let nonce = transcript.public_grind(pow_bits(degree)).unwrap();
            let _challenge: F = transcript.challenge().unwrap();
            nonce
        })
        .collect()
}

fn honest_prove<E: Field + Encoding, T: FieldTranscript<E> + ProverTranscript>(
    evals: &[E],
    num_vars: usize,
    transcript: &mut T,
) -> ClearSumcheckProof<E> {
    let mut buf = evals.to_vec();
    let mut round_polys = Vec::with_capacity(num_vars);
    let mut pow_nonces = Vec::new();

    for _round in 0..num_vars {
        let half = buf.len() / 2;

        let mut eval_0 = E::from_u64(0);
        let mut eval_1 = E::from_u64(0);
        for i in 0..half {
            eval_0 += buf[i];
            eval_1 += buf[i + half];
        }

        let c0 = eval_0;
        let c1 = eval_1 - eval_0;
        let round_poly = UnivariatePoly::new(vec![c0, c1]);

        // Absorb through the same path the verifier uses.
        <UnivariatePoly<E> as RoundMessage>::append_to_transcript(&round_poly, transcript);
        pow_nonces.extend(
            transcript
                .public_grind(round_pow_bits::<E, T>(1).unwrap())
                .unwrap(),
        );

        let r: E = transcript.challenge().unwrap();
        round_polys.push(round_poly);

        for i in 0..half {
            buf[i] = buf[i] + r * (buf[i + half] - buf[i]);
        }
        buf.truncate(half);
    }

    ClearSumcheckProof {
        round_polynomials: round_polys,
        pow_nonces,
    }
}

fn honest_prove_compressed<E: Field + Encoding, T: FieldTranscript<E> + ProverTranscript>(
    evals: &[E],
    num_vars: usize,
    transcript: &mut T,
) -> CompressedSumcheckProof<E> {
    let mut buf = evals.to_vec();
    let mut round_polynomials = Vec::with_capacity(num_vars);
    let mut pow_nonces = Vec::new();

    for _round in 0..num_vars {
        let half = buf.len() / 2;

        let mut eval_0 = E::from_u64(0);
        let mut eval_1 = E::from_u64(0);
        for i in 0..half {
            eval_0 += buf[i];
            eval_1 += buf[i + half];
        }

        let compressed = UnivariatePoly::new(vec![eval_0, eval_1 - eval_0]).compress();
        append_compressed_round(transcript, compressed.coeffs_except_linear_term());
        pow_nonces.extend(
            transcript
                .public_grind(round_pow_bits::<E, T>(1).unwrap())
                .unwrap(),
        );

        let r: E = transcript.challenge().unwrap();
        round_polynomials.push(compressed);

        for i in 0..half {
            buf[i] = buf[i] + r * (buf[i + half] - buf[i]);
        }
        buf.truncate(half);
    }

    CompressedSumcheckProof {
        round_polynomials,
        pow_nonces,
    }
}

fn compute_sum<E: Ring>(evals: &[E]) -> E {
    evals.iter().copied().sum()
}

#[test]
fn verify_valid_degree1_proof() {
    let evals: Vec<F> = (1..=8).map(F::from_u64).collect();
    let sum = compute_sum(&evals);
    let num_vars = 3;

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let proof = honest_prove(&evals, num_vars, &mut prover_state);

    let claim = SumcheckClaim {
        num_vars,
        degree: 1,
        claimed_sum: sum,
    };

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &proof.round_polynomials,
        &proof.pow_nonces,
        BooleanHypercube,
        &mut verifier_transcript,
    );
    assert!(result.is_ok(), "verification failed: {:?}", result.err());

    let EvaluationClaim {
        point: challenges,
        value: final_eval,
    } = result.unwrap();
    assert_eq!(challenges.len(), num_vars);

    // Verify the final evaluation matches direct evaluation at the challenge point.
    // evaluate_and_consume binds variables in order, matching the sumcheck bind order.
    let poly = jolt_poly::Polynomial::new(evals);
    let expected = poly.evaluate_and_consume(&challenges);
    assert_eq!(final_eval, expected);
}

#[test]
fn centered_integer_domain_verifies_round_sum() {
    let round_poly = UnivariatePoly::new(vec![F::from_u64(2), F::from_u64(3), F::from_u64(5)]);
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 2,
        claimed_sum: F::from_u64(16),
    };

    let pow_nonces = grind_rounds(
        std::slice::from_ref(&round_poly),
        2,
        &mut prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
            b"",
        ),
    );
    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
        b"",
    );
    let result = SumcheckVerifier::verify(
        &claim,
        std::slice::from_ref(&round_poly),
        &pow_nonces,
        CenteredIntegerDomain::new(3),
        &mut transcript,
    )
    .unwrap();

    assert_eq!(result.point.len(), 1);
    assert_eq!(result.value, round_poly.evaluate(result.point[0]));
}

#[test]
fn centered_integer_domain_uses_core_even_window_convention() {
    let round_poly = UnivariatePoly::new(vec![F::from_u64(0), F::from_u64(1)]);
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_i64(2),
    };

    let pow_nonces = grind_rounds(
        std::slice::from_ref(&round_poly),
        1,
        &mut prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
            b"",
        ),
    );
    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
        b"",
    );
    let result = SumcheckVerifier::verify(
        &claim,
        &[round_poly],
        &pow_nonces,
        CenteredIntegerDomain::new(4),
        &mut transcript,
    );

    assert!(result.is_ok(), "verification failed: {:?}", result.err());
}

#[test]
fn centered_integer_domain_rejects_wrong_sum() {
    let round_poly = UnivariatePoly::new(vec![F::from_u64(0), F::from_u64(1)]);
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_u64(3),
    };

    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
        b"",
    );
    let result = SumcheckVerifier::verify(
        &claim,
        &[round_poly],
        &[],
        CenteredIntegerDomain::new(4),
        &mut transcript,
    );

    assert!(matches!(
        result,
        Err(SumcheckError::RoundCheckFailed {
            round: 0,
            expected,
            actual,
        }) if expected == F::from_u64(3) && actual == F::from_i64(2)
    ));
}

#[test]
fn centered_integer_domain_rejects_empty_domain() {
    let round_poly = UnivariatePoly::new(vec![F::from_u64(0), F::from_u64(1)]);
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_u64(0),
    };

    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-integer-domain-test"),
        b"",
    );
    let result = SumcheckVerifier::verify(
        &claim,
        &[round_poly],
        &[],
        CenteredIntegerDomain::new(0),
        &mut transcript,
    );

    assert!(matches!(
        result,
        Err(SumcheckError::InvalidIntegerDomain { domain_size: 0 })
    ));
}

#[test]
fn oversized_integer_domain_is_rejected_without_a_full_scan() {
    let domain_size = i64::MAX as usize;
    let result: Result<Vec<Fr>, _> =
        CenteredIntegerDomain::new(domain_size).round_sum_coefficients(3);
    assert!(matches!(
        result,
        Err(SumcheckError::InvalidIntegerDomain { domain_size: size }) if size == domain_size
    ));
}

#[test]
fn centered_integer_domain_exposes_power_sums() {
    let domain = CenteredIntegerDomain::new(4);

    assert_eq!(domain.start().unwrap(), -1);
    assert_eq!(domain.power_sums(4).unwrap(), vec![4, 2, 6, 8]);
    assert_eq!(
        <CenteredIntegerDomain as SumcheckDomain<F>>::round_sum_coefficients(&domain, 3).unwrap(),
        vec![
            F::from_u64(4),
            F::from_u64(2),
            F::from_u64(6),
            F::from_u64(8)
        ]
    );
}

#[test]
fn verify_round_check_failure() {
    let evals: Vec<F> = (1..=8).map(F::from_u64).collect();
    let sum = compute_sum(&evals);

    let mut pt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let mut proof = honest_prove(&evals, 3, &mut pt);

    let bad_coeffs = vec![F::from_u64(999), F::from_u64(1)];
    proof.round_polynomials[0] = UnivariatePoly::new(bad_coeffs);

    let claim = SumcheckClaim {
        num_vars: 3,
        degree: 1,
        claimed_sum: sum,
    };

    let mut vt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &proof.round_polynomials,
        &proof.pow_nonces,
        BooleanHypercube,
        &mut vt,
    );
    assert!(result.is_err());
    match result.unwrap_err() {
        SumcheckError::RoundCheckFailed { round, .. } => assert_eq!(round, 0),
        other => panic!("expected RoundCheckFailed, got {other:?}"),
    }
}

#[test]
fn verify_wrong_num_rounds() {
    let evals: Vec<F> = (1..=8).map(F::from_u64).collect();
    let sum = compute_sum(&evals);

    let mut pt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let mut proof = honest_prove(&evals, 3, &mut pt);

    let _ = proof.round_polynomials.pop();

    let claim = SumcheckClaim {
        num_vars: 3,
        degree: 1,
        claimed_sum: sum,
    };

    let mut vt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &proof.round_polynomials,
        &proof.pow_nonces,
        BooleanHypercube,
        &mut vt,
    );
    match result.unwrap_err() {
        SumcheckError::WrongNumberOfRounds { expected, got } => {
            assert_eq!(expected, 3);
            assert_eq!(got, 2);
        }
        other => panic!("expected WrongNumberOfRounds, got {other:?}"),
    }
}

#[test]
fn verify_degree_exceeded() {
    let evals: Vec<F> = (1..=4).map(F::from_u64).collect();
    let sum = compute_sum(&evals);

    let mut pt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let mut proof = honest_prove(&evals, 2, &mut pt);

    proof.round_polynomials[0] =
        UnivariatePoly::new(vec![sum, F::from_u64(1), F::from_u64(0), F::from_u64(1)]);

    let claim = SumcheckClaim {
        num_vars: 2,
        degree: 1,
        claimed_sum: sum,
    };

    let mut vt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &proof.round_polynomials,
        &proof.pow_nonces,
        BooleanHypercube,
        &mut vt,
    );
    match result.unwrap_err() {
        SumcheckError::DegreeBoundExceeded { got, max } => {
            assert_eq!(max, 1);
            assert!(got > 1);
        }
        other => panic!("expected DegreeBoundExceeded, got {other:?}"),
    }
}

#[test]
fn clear_round_absorbs_count_word_then_coefficients() {
    let poly = UnivariatePoly::new(vec![F::from_u64(5), F::from_u64(3)]);

    let mut t1 =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    <UnivariatePoly<F> as RoundMessage>::append_to_transcript(&poly, &mut t1);
    let c1: F = t1.challenge().unwrap();

    let mut t2 =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    t2.append(&2u64);
    for coeff in poly.coefficients() {
        t2.append(&coeff);
    }
    let c2: F = t2.challenge().unwrap();

    assert_eq!(
        c1, c2,
        "a round must absorb its coefficient count, then its coefficients"
    );
}

#[test]
fn clear_round_binds_the_coefficient_count() {
    let short = UnivariatePoly::new(vec![F::from_u64(5), F::from_u64(3)]);
    let long = UnivariatePoly::new(vec![F::from_u64(5), F::from_u64(3), F::from_u64(0)]);
    let draw = |poly: &UnivariatePoly<F>| -> F {
        let mut transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
        <UnivariatePoly<F> as RoundMessage>::append_to_transcript(poly, &mut transcript);
        transcript.challenge().unwrap()
    };

    assert_ne!(draw(&short), draw(&long));
}

/// A compressed round absorbs one count word, then `[c0, c2, c3]` as one
/// message zero-padded to a word. For 4-byte coefficients that is 12 bytes and
/// 4 zeros, so the next message starts on a word boundary; for BN254 there is
/// no padding.
fn check_compressed_round_layout<E: Field + Encoding>() {
    let poly = UnivariatePoly::new((1..=4).map(|i| E::from_u64(i * 1000 + 7)).collect());
    let coeffs = poly.coefficients();
    let mut layout = 3u64.to_le_bytes().to_vec();
    for c in [coeffs[0], coeffs[2], coeffs[3]] {
        layout.extend_from_slice(c.encode().as_ref());
    }
    layout.resize(layout.len().next_multiple_of(8), 0);
    let next = 0x0123_4567_89ab_cdef_u64;
    let transcript =
        || prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");

    let mut absorbed = transcript();
    append_compressed_round(&mut absorbed, poly.compress().coeffs_except_linear_term());
    absorbed.append(&next);
    let mut expected = transcript();
    for byte in &layout {
        expected.public_message(byte);
    }
    expected.public_message(&next);

    assert_eq!(
        absorbed.verifier_message::<[u8; 32]>(),
        expected.verifier_message::<[u8; 32]>()
    );
}

#[test]
fn compressed_round_layout_pads_four_byte_and_bn254_coefficients() {
    assert_eq!(Prime32Offset99::from_u64(1).encode().as_ref().len(), 4);
    check_compressed_round_layout::<Prime32Offset99>();
    check_compressed_round_layout::<F>();
}

#[test]
fn owned_compressed_verify_accepts_an_honest_proof() {
    let evals: Vec<F> = (1..=8).map(F::from_u64).collect();
    let num_vars = 3;
    let sum = compute_sum(&evals);

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let compressed_proof = honest_prove_compressed(&evals, num_vars, &mut prover_state);
    let claim = SumcheckClaim {
        num_vars,
        degree: 1,
        claimed_sum: sum,
    };

    let mut owned_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let owned = compressed_proof
        .verify(&claim, BooleanHypercube, &mut owned_transcript)
        .unwrap();

    let poly = jolt_poly::Polynomial::new(evals);
    assert_eq!(owned.value, poly.evaluate_and_consume(&owned.point));
}

#[test]
fn owned_compressed_verify_rejects_wrong_round_count() {
    let proof = CompressedSumcheckProof {
        round_polynomials: Vec::new(),
        pow_nonces: Vec::new(),
    };
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_u64(0),
    };

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = proof.verify(&claim, BooleanHypercube, &mut transcript);

    assert!(matches!(
        result,
        Err(SumcheckError::WrongNumberOfRounds {
            expected: 1,
            got: 0,
        })
    ));
}

#[test]
fn owned_compressed_verify_rejects_degree_bound_exceeded() {
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(vec![F::from_u64(1), F::from_u64(2)])],
        pow_nonces: Vec::new(),
    };
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_u64(3),
    };

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = proof.verify(&claim, BooleanHypercube, &mut transcript);

    assert!(matches!(
        result,
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
}

#[test]
fn owned_compressed_verify_rejects_empty_round_polynomial() {
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(Vec::new())],
        pow_nonces: Vec::new(),
    };
    let claim = SumcheckClaim {
        num_vars: 1,
        degree: 1,
        claimed_sum: F::from_u64(0),
    };

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = proof.verify(&claim, BooleanHypercube, &mut transcript);

    assert!(matches!(
        result,
        Err(SumcheckError::CompressedPolynomialTooShort { round: 0, got: 0 })
    ));
}

#[test]
fn sumcheck_proof_verify_dispatches_full_clear() {
    let round_poly = UnivariatePoly::new(vec![F::from_u64(2), F::from_u64(3)]);
    let pow_nonces = grind_rounds(
        std::slice::from_ref(&round_poly),
        1,
        &mut prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"sumcheck-proof-dispatch"),
            b"",
        ),
    );
    let proof = SumcheckProof::<F, F>::Clear(ClearProof::Full(ClearSumcheckProof {
        round_polynomials: vec![round_poly],
        pow_nonces,
    }));
    let claim = SumcheckClaim::new(1, 1, F::from_u64(7));

    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-proof-dispatch"),
        b"",
    );
    let reduction = proof
        .verify(&claim, BooleanHypercube, &mut transcript)
        .unwrap();

    assert_eq!(reduction.point.len(), 1);
}

#[test]
fn sumcheck_proof_verify_rejects_wrong_clear_encoding() {
    let proof = SumcheckProof::<F, F>::Clear(ClearProof::Compressed(CompressedSumcheckProof {
        round_polynomials: Vec::new(),
        pow_nonces: Vec::new(),
    }));
    let claim = SumcheckClaim::new(1, 1, F::from_u64(0));

    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-proof-dispatch"),
        b"",
    );
    let result = proof.verify(&claim, BooleanHypercube, &mut transcript);

    assert!(matches!(
        result,
        Err(SumcheckError::WrongProofEncoding {
            expected: "full clear",
            got: "compressed clear",
        })
    ));
}

#[test]
fn sumcheck_proof_verify_rejects_committed_encoding() {
    let proof = SumcheckProof::<F, F>::Committed(CommittedSumcheckProof {
        rounds: vec![CommittedRound {
            commitment: F::from_u64(11),
            degree: 1,
        }],
        output_claims: CommittedOutputClaims {
            commitments: vec![F::from_u64(21)],
        },
    });
    let claim = SumcheckClaim::new(1, 1, F::from_u64(0));

    let mut transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"sumcheck-proof-dispatch"),
        b"",
    );
    let result = proof.verify(&claim, BooleanHypercube, &mut transcript);

    assert!(matches!(
        result,
        Err(SumcheckError::WrongProofEncoding {
            expected: "full clear",
            got: "committed",
        })
    ));
}

fn batched_consistency_with_challenges(
    challenges: &[F],
    max_num_vars: usize,
) -> BatchedCommittedSumcheckConsistency<F, F> {
    BatchedCommittedSumcheckConsistency {
        consistency: CommittedSumcheckConsistency {
            rounds: challenges
                .iter()
                .enumerate()
                .map(|(index, &challenge)| VerifiedCommittedRound {
                    commitment: F::from_u64(50 + index as u64),
                    degree: 1,
                    challenge,
                })
                .collect(),
        },
        batching_coefficients: vec![F::from_u64(7)],
        max_num_vars,
        max_degree: 1,
    }
}

#[test]
fn batched_try_round_offset_rejects_instance_wider_than_batch() {
    let challenges: Vec<F> = (101..=103).map(F::from_u64).collect();
    let batched = batched_consistency_with_challenges(&challenges, 3);

    assert!(matches!(
        batched.try_round_offset(4),
        Err(SumcheckError::BatchedPointOutOfRange {
            offset: 0,
            num_vars: 4,
            total: 3
        })
    ));
    assert_eq!(batched.try_round_offset(3).unwrap(), 0);
}

#[test]
fn batched_instance_points_are_challenge_suffixes_for_mixed_arities() {
    let challenges: Vec<F> = (201..=204).map(F::from_u64).collect();
    let batched = batched_consistency_with_challenges(&challenges, 4);

    // Tail-aligned members of a mixed-arity batch (4, 2, and 1 rounds) get
    // dummy rounds front-loaded, so each point is a challenge suffix.
    assert_eq!(batched.try_round_offset(4).unwrap(), 0);
    assert_eq!(batched.try_round_offset(2).unwrap(), 2);
    assert_eq!(batched.try_round_offset(1).unwrap(), 3);
    assert_eq!(batched.try_instance_point(4).unwrap(), challenges);
    assert_eq!(
        batched.try_instance_point(2).unwrap(),
        challenges[2..].to_vec()
    );
    assert_eq!(
        batched.try_instance_point(1).unwrap(),
        challenges[3..].to_vec()
    );
    assert_eq!(
        batched.try_instance_point_at(0, 2).unwrap(),
        challenges[..2].to_vec()
    );
    assert_eq!(
        batched.try_instance_point_at(1, 2).unwrap(),
        challenges[1..3].to_vec()
    );
}

#[test]
fn batched_instance_point_at_rejects_windows_past_recorded_challenges() {
    let challenges: Vec<F> = (301..=303).map(F::from_u64).collect();
    let batched = batched_consistency_with_challenges(&challenges, 3);

    assert!(matches!(
        batched.try_instance_point_at(2, 2),
        Err(SumcheckError::BatchedPointOutOfRange {
            offset: 2,
            num_vars: 2,
            total: 3
        })
    ));
    assert!(matches!(
        batched.try_instance_point_at(4, 1),
        Err(SumcheckError::BatchedPointOutOfRange {
            offset: 4,
            num_vars: 1,
            total: 3
        })
    ));
    assert!(matches!(
        batched.try_instance_point_at(usize::MAX - 1, 2),
        Err(SumcheckError::BatchedPointRangeOverflow {
            offset,
            num_vars: 2
        }) if offset == usize::MAX - 1
    ));
    assert_eq!(
        batched.try_instance_point_at(3, 0).unwrap(),
        Vec::<F>::new()
    );
}

#[test]
fn batched_instance_point_rejects_declared_width_exceeding_recorded_rounds() {
    // Adversarial mismatch: the batch declares five rounds but the proof only
    // recorded three. The suffix offset is computed from the declared width,
    // so the lookup must fail against the recorded challenge count.
    let challenges: Vec<F> = (401..=403).map(F::from_u64).collect();
    let batched = batched_consistency_with_challenges(&challenges, 5);

    assert_eq!(batched.try_round_offset(1).unwrap(), 4);
    assert!(matches!(
        batched.try_instance_point(1),
        Err(SumcheckError::BatchedPointOutOfRange {
            offset: 4,
            num_vars: 1,
            total: 3
        })
    ));
}

#[test]
fn committed_rounds_check_transcript_and_return_public_data() {
    let rounds = vec![
        CommittedRound {
            commitment: F::from_u64(11),
            degree: 1,
        },
        CommittedRound {
            commitment: F::from_u64(12),
            degree: 2,
        },
        CommittedRound {
            commitment: F::from_u64(13),
            degree: 0,
        },
    ];

    let mut manual =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");
    let mut expected_challenges: Vec<F> = Vec::new();
    for round in &rounds {
        manual.append(&(round.degree as u64));
        manual.append(&round.commitment);
        expected_challenges.push(manual.challenge().unwrap());
    }

    let mut verifier =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");
    let consistency = SumcheckVerifier::verify_committed_round_consistency::<F, _, _>(
        SumcheckStatement::new(3, 2),
        &rounds,
        &mut verifier,
    )
    .unwrap();

    assert_eq!(consistency.challenges(), expected_challenges);
    assert_eq!(consistency.round_degrees(), vec![1, 2, 0]);
    assert_eq!(
        consistency.round_commitments(),
        rounds
            .iter()
            .map(|round| round.commitment)
            .collect::<Vec<_>>()
    );
    assert_eq!(
        verifier.verifier_message::<[u8; 32]>(),
        manual.verifier_message::<[u8; 32]>()
    );
}

#[test]
fn committed_rounds_reject_wrong_round_count() {
    let rounds = vec![CommittedRound {
        commitment: F::from_u64(11),
        degree: 1,
    }];
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");

    let result = SumcheckVerifier::verify_committed_round_consistency::<F, _, _>(
        SumcheckStatement::new(2, 1),
        &rounds,
        &mut transcript,
    );

    assert!(matches!(
        result,
        Err(SumcheckError::WrongNumberOfRounds {
            expected: 2,
            got: 1
        })
    ));
}

#[test]
fn committed_rounds_reject_degree_bound_before_absorbing() {
    let rounds = vec![CommittedRound {
        commitment: F::from_u64(11),
        degree: 3,
    }];
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");
    let mut untouched =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");

    let result = SumcheckVerifier::verify_committed_round_consistency::<F, _, _>(
        SumcheckStatement::new(1, 2),
        &rounds,
        &mut transcript,
    );

    assert!(matches!(
        result,
        Err(SumcheckError::DegreeBoundExceeded { got: 3, max: 2 })
    ));
    assert_eq!(
        transcript.verifier_message::<[u8; 32]>(),
        untouched.verifier_message::<[u8; 32]>()
    );
}

#[test]
fn scheduled_committed_proof_rejects_first_round_above_its_bound() {
    let degrees = DegreeSchedule::batched::<F>(
        2,
        [MemberDegrees {
            offset: 0,
            degree: 3,
            round_degrees: vec![1, 3],
        }],
    )
    .unwrap();
    let proof = SumcheckProof::<F, _>::Committed(CommittedSumcheckProof {
        rounds: vec![
            CommittedRound {
                commitment: F::from_u64(11),
                degree: 2,
            },
            CommittedRound {
                commitment: F::from_u64(12),
                degree: 1,
            },
        ],
        output_claims: CommittedOutputClaims::default(),
    });
    let tag = jolt_transcript::protocol_tag(b"committed-sumcheck");
    let transcript = || prover_transcript::<Blake2b512>(&tag, b"");
    let mut verifier = transcript();

    assert!(matches!(
        proof.verify_committed_consistency_scheduled(&degrees, &mut verifier),
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
    assert_eq!(
        verifier.verifier_message::<[u8; 32]>(),
        transcript().verifier_message::<[u8; 32]>()
    );
}

#[test]
fn committed_output_claims_absorb_count_then_commitments() {
    let output_claims = CommittedOutputClaims {
        commitments: vec![F::from_u64(3), F::from_u64(5), F::from_u64(8)],
    };

    let mut actual =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-output"), b"");
    actual.append(&output_claims);

    let mut expected =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-output"), b"");
    expected.append(&3u64);
    for commitment in &output_claims.commitments {
        expected.append(&commitment);
    }

    assert_eq!(
        actual.verifier_message::<[u8; 32]>(),
        expected.verifier_message::<[u8; 32]>()
    );
    let actual: F = actual.challenge().unwrap();
    let expected: F = expected.challenge().unwrap();
    assert_eq!(actual, expected);
}

#[test]
fn committed_output_claims_bind_the_split_point() {
    let claims = |values: &[u64]| CommittedOutputClaims {
        commitments: values.iter().map(|&v| F::from_u64(v)).collect::<Vec<_>>(),
    };
    let challenge_after = |first: &[u64], second: &[u64]| -> F {
        let mut transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"committed-output"),
            b"",
        );
        transcript.append(&claims(first));
        transcript.append(&claims(second));
        transcript.challenge().unwrap()
    };

    assert_ne!(
        challenge_after(&[3, 5], &[8]),
        challenge_after(&[3], &[5, 8])
    );
}

#[test]
fn committed_proof_checks_rounds_then_output_claims() {
    let proof = CommittedSumcheckProof {
        rounds: vec![
            CommittedRound {
                commitment: F::from_u64(11),
                degree: 1,
            },
            CommittedRound {
                commitment: F::from_u64(12),
                degree: 2,
            },
        ],
        output_claims: CommittedOutputClaims {
            commitments: vec![F::from_u64(21), F::from_u64(34)],
        },
    };

    let tag = jolt_transcript::protocol_tag(b"committed-proof");
    let transcript = || prover_transcript::<Blake2b512>(&tag, b"");
    let mut manual = transcript();
    let mut expected_challenges: Vec<F> = Vec::new();
    for round in &proof.rounds {
        manual.append(&(round.degree as u64));
        manual.append(&round.commitment);
        expected_challenges.push(manual.challenge().unwrap());
    }
    manual.append(&(proof.output_claims.commitments.len() as u64));
    for commitment in &proof.output_claims.commitments {
        manual.append(&commitment);
    }
    let expected_next = manual.verifier_message::<[u8; 32]>();

    let mut verifier = transcript();
    let consistency: CommittedSumcheckConsistency<F, F> = proof
        .verify_committed_consistency(SumcheckStatement::new(2, 2), &mut verifier)
        .unwrap();

    assert_eq!(consistency.challenges(), expected_challenges);
    assert_eq!(consistency.round_degrees(), vec![1, 2]);
    assert_eq!(verifier.verifier_message::<[u8; 32]>(), expected_next);

    let degrees = DegreeSchedule::batched::<F>(
        2,
        [MemberDegrees {
            offset: 0,
            degree: 2,
            round_degrees: vec![1, 2],
        }],
    )
    .unwrap();
    let mut scheduled_verifier = transcript();
    let scheduled = SumcheckProof::<F, _>::Committed(proof)
        .verify_committed_consistency_scheduled(&degrees, &mut scheduled_verifier)
        .unwrap();
    assert_eq!(scheduled.challenges(), expected_challenges);
    assert_eq!(scheduled.round_degrees(), vec![1, 2]);
    assert_eq!(
        scheduled_verifier.verifier_message::<[u8; 32]>(),
        expected_next
    );
}

#[test]
fn committed_round_witness_commits_with_generic_vector_commitment() {
    type VC = Pedersen<Bn254G1>;

    let generator = Bn254::g1_generator();
    let setup = PedersenSetup::new(
        vec![
            generator,
            generator.scalar_mul(&F::from_u64(2)),
            generator.scalar_mul(&F::from_u64(3)),
        ],
        generator.scalar_mul(&F::from_u64(99)),
    );
    let witness = CommittedRoundWitness {
        coefficients: vec![F::from_u64(4), F::from_u64(5), F::from_u64(6)],
        blinding: F::from_u64(7),
    };

    let round = witness.commit::<VC>(&setup).unwrap();

    assert_eq!(round.degree, 2);
    assert!(VC::verify(
        &setup,
        &round.commitment,
        &witness.coefficients,
        &witness.blinding
    ));
    assert!(!VC::verify(
        &setup,
        &round.commitment,
        &witness.coefficients,
        &(witness.blinding + F::from_u64(1))
    ));
}

#[test]
fn committed_round_witness_rejects_empty_coefficients() {
    type VC = Pedersen<Bn254G1>;

    let generator = Bn254::g1_generator();
    let setup = PedersenSetup::new(vec![generator], generator.scalar_mul(&F::from_u64(99)));
    let witness = CommittedRoundWitness {
        coefficients: Vec::new(),
        blinding: F::from_u64(7),
    };

    let result = witness.commit::<VC>(&setup);

    assert!(matches!(result, Err(SumcheckError::EmptyRoundCoefficients)));
}

struct MockClearRound {
    fixed_sum: F,
}

impl RoundMessage for MockClearRound {
    fn degree(&self) -> usize {
        0
    }

    fn append_to_transcript<T: Transcript>(&self, transcript: &mut T) {
        transcript.append(&F::from_u64(42));
    }
}

impl ClearRound<F> for MockClearRound {
    fn evaluate(&self, _challenge: F) -> F {
        self.fixed_sum
    }

    fn coefficient_linear_combination(&self, coefficients: &[F]) -> F {
        self.fixed_sum * coefficients[0]
    }
}

#[test]
fn verify_accepts_custom_clear_round_messages() {
    let fixed = F::from_u64(0);
    let round_proofs = [
        MockClearRound { fixed_sum: fixed },
        MockClearRound { fixed_sum: fixed },
        MockClearRound { fixed_sum: fixed },
    ];

    let claim = SumcheckClaim {
        num_vars: 3,
        degree: 1,
        claimed_sum: F::from_u64(0),
    };

    let pow_nonces = grind_rounds(
        &round_proofs,
        1,
        &mut prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b""),
    );
    let mut vt =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &round_proofs,
        &pow_nonces,
        BooleanHypercube,
        &mut vt,
    );
    assert!(
        result.is_ok(),
        "mock verifier should accept: {:?}",
        result.err()
    );

    let EvaluationClaim {
        point: challenges,
        value: final_eval,
    } = result.unwrap();
    assert_eq!(challenges.len(), 3);
    assert_eq!(final_eval, fixed);
}

#[test]
#[should_panic(expected = "degree >= 1")]
fn sumcheck_claim_new_rejects_degree_zero() {
    let _ = SumcheckClaim::<Fr>::new(3, 0, Fr::from_u64(0));
}

#[test]
#[should_panic(expected = "degree >= 1")]
fn sumcheck_statement_new_rejects_degree_zero() {
    let _ = SumcheckStatement::new(3, 0);
}

/// Drive an honest degree-1 sumcheck through the clear recorder and check the
/// assembled proof against `verify_compressed_scheduled` on a twin transcript:
/// the recorder's writes (claim absorb, compressed round polys, opening-claim
/// absorb) must be byte-identical to what the verifier reads back, and the
/// verifier's reduction must land on the prover's bound value.
#[test]
fn clear_recorder_roundtrip_matches_compressed_verifier() {
    use crate::recorder::{ClearSumcheckRecorder, SumcheckRecorder};

    let num_vars = 3;
    let evals: Vec<F> = (0..1u64 << num_vars)
        .map(|i| F::from_u64(3 * i + 7))
        .collect();
    let claimed_sum = compute_sum(&evals);

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"recorder-test"), b"");
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    recorder.absorb_input_claims(&[claimed_sum], &mut prover_state);

    let mut buf = evals;
    for _round in 0..num_vars {
        let half = buf.len() / 2;
        let eval_0: F = buf[..half].iter().copied().sum();
        let eval_1: F = buf[half..].iter().copied().sum();
        let round_poly = UnivariatePoly::new(vec![eval_0, eval_1 - eval_0]);

        let r = recorder
            .absorb_round(&round_poly, 1, &mut prover_state)
            .unwrap();

        for i in 0..half {
            buf[i] = buf[i] + r * (buf[i + half] - buf[i]);
        }
        buf.truncate(half);
    }
    let final_eval = buf[0];
    let recorded = recorder.finish(&[final_eval], &mut prover_state).unwrap();

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"recorder-test"), b"");
    verifier_transcript.append(&claimed_sum);
    let reduction = SumcheckProof::<F, Bn254G1>::from(recorded.proof)
        .verify_compressed_scheduled(
            &DegreeSchedule::uniform(num_vars, 1),
            claimed_sum,
            &mut verifier_transcript,
        )
        .unwrap();
    verifier_transcript.append(&reduction.value);

    assert_eq!(reduction.value, final_eval);
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
}

/// A minimal dense multilinear [`ProveRounds`](crate::prover::ProveRounds)
/// member (HighToLow binding), constructible with a prescribed total sum —
/// the engine tests' stand-in for a real kernel-backed batch member.
pub(crate) struct DenseMember {
    evals: Vec<F>,
    num_rounds: usize,
}

impl DenseMember {
    pub(crate) fn with_sum(num_rounds: usize, sum: F, seed: u64) -> Self {
        let size = 1u64 << num_rounds;
        let mut evals: Vec<F> = (0..size).map(|i| F::from_u64(seed + 31 * i + 11)).collect();
        let current: F = evals.iter().copied().sum();
        evals[0] += sum - current;
        Self { evals, num_rounds }
    }

    fn final_eval(&self) -> F {
        self.evals[0]
    }
}

impl DenseMember {
    fn bind(&mut self, challenge: F) {
        let half = self.evals.len() / 2;
        for i in 0..half {
            self.evals[i] = self.evals[i] + challenge * (self.evals[i + half] - self.evals[i]);
        }
        self.evals.truncate(half);
    }
}

impl crate::prover::ProveRounds<F> for DenseMember {
    fn num_rounds(&self) -> usize {
        self.num_rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        _round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        let half = self.evals.len() / 2;
        let eval_0: F = self.evals[..half].iter().copied().sum();
        let eval_1: F = self.evals[half..].iter().copied().sum();
        assert_eq!(eval_0 + eval_1, previous_claim);
        Ok(UnivariatePoly::new(vec![eval_0, eval_1 - eval_0]))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        Ok(())
    }
}

fn pedersen_setup(capacity: u64) -> PedersenSetup<Bn254G1> {
    let generator = Bn254::g1_generator();
    let generators = (2..2 + capacity)
        .map(|k| generator.scalar_mul(&F::from_u64(k)))
        .collect();
    PedersenSetup::new(generators, generator.scalar_mul(&F::from_u64(99)))
}

/// A clear batch with a zero-width round must return `ZeroBatchDegree`.
#[test]
fn prove_batch_rejects_zero_max_degree() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::ClearSumcheckRecorder;
    use crate::DegreeSchedule;

    let sum = F::from_u64(42);
    let mut member = DenseMember::with_sum(2, sum, 7);
    let prelude = BatchPrelude {
        members: vec![BatchMember {
            input_claim: sum,
            coefficient: F::from_u64(1),
            rounds: 2,
            offset: 0,
        }],
        claimed_sum: sum,
        max_num_vars: 2,
        max_degree: 0,
        degrees: DegreeSchedule::uniform(2, 0),
    };
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut member];
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"zero-degree-batch"), b"");
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    let result = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut transcript,
    );
    assert!(matches!(
        result,
        Err(SumcheckError::ZeroBatchDegree { max_num_vars: 2 })
    ));
}

/// Twin-transcript lock for the batched engine, padding included: a
/// 3-round and a 1-round member proved through `prove_batch` with the clear
/// recorder must be byte-identical to the verifier's head-replica +
/// `verify_compressed_scheduled` + opening-claim absorbs, and the reduction must
/// land on the prover's final claim and challenges.
#[test]
fn prove_batch_clear_twin_matches_compressed_verifier_with_padding() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::{ClearSumcheckRecorder, SumcheckRecorder};
    use jolt_field::Ring;

    let sum_long = F::from_u64(1234);
    let sum_short = F::from_u64(777);
    let mut long = DenseMember::with_sum(3, sum_long, 5);
    let mut short = DenseMember::with_sum(1, sum_short, 91);

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"prove-batch-twin"), b"");
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    recorder.absorb_input_claims(&[sum_long, sum_short], &mut prover_state);
    let coeff_long: F = prover_state.challenge().unwrap();
    let coeff_short: F = prover_state.challenge().unwrap();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![
            BatchMember {
                input_claim: sum_long,
                coefficient: coeff_long,
                rounds: 3,
                offset: 0,
            },
            BatchMember {
                input_claim: sum_short,
                coefficient: coeff_short,
                rounds: 1,
                offset: 2,
            },
        ],
        DegreeSchedule::uniform(3, 1),
    )
    .unwrap();
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut long, &mut short];
    let proved = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut prover_state,
    )
    .unwrap();
    assert_eq!(
        proved.member_claims,
        vec![long.final_eval(), short.final_eval()]
    );
    let recorded = recorder
        .finish(&proved.member_claims, &mut prover_state)
        .unwrap();
    assert!(recorded.committed_witness.is_none());

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"prove-batch-twin"), b"");
    verifier_transcript.append(&sum_long);
    verifier_transcript.append(&sum_short);
    let verifier_coeff_long: F = verifier_transcript.challenge().unwrap();
    let verifier_coeff_short: F = verifier_transcript.challenge().unwrap();
    assert_eq!(
        (verifier_coeff_long, verifier_coeff_short),
        (coeff_long, coeff_short)
    );

    let claimed_sum =
        verifier_coeff_long * sum_long + verifier_coeff_short * sum_short.mul_pow_2(2);
    assert_eq!(claimed_sum, prelude.claimed_sum);
    let reduction = SumcheckProof::<F, Bn254G1>::from(recorded.proof)
        .verify_compressed_scheduled(
            &DegreeSchedule::uniform(3, 1),
            claimed_sum,
            &mut verifier_transcript,
        )
        .unwrap();
    for value in &proved.member_claims {
        verifier_transcript.append(value);
    }

    assert_eq!(reduction.value, proved.final_claim);
    assert_eq!(reduction.point.as_slice(), proved.challenges.as_slice());
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
}

/// Twin-transcript lock for a head-aligned member: a 1-round member at
/// `offset: 0` is active in the batch's FIRST round and then halves through
/// the trailing dummy rounds. Its kernel must emit at the dummy-round padding
/// scale (the table sums to `2^(max − rounds) · input_claim`), so its final
/// batch claim is the fully-bound value with the padding halved back out.
#[test]
fn prove_batch_clear_twin_head_aligned_member() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::{ClearSumcheckRecorder, SumcheckRecorder};
    use jolt_field::{Field, Ring};

    let sum_long = F::from_u64(1234);
    let sum_short = F::from_u64(777);
    let mut long = DenseMember::with_sum(3, sum_long, 5);
    // The head-aligned kernel's table carries the 2^(3 - 1) padding scale.
    let mut short = DenseMember::with_sum(1, sum_short.mul_pow_2(2), 91);

    let mut prover_state = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"prove-batch-head-twin"),
        b"",
    );
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    recorder.absorb_input_claims(&[sum_long, sum_short], &mut prover_state);
    let coeff_long: F = prover_state.challenge().unwrap();
    let coeff_short: F = prover_state.challenge().unwrap();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![
            BatchMember {
                input_claim: sum_long,
                coefficient: coeff_long,
                rounds: 3,
                offset: 0,
            },
            BatchMember {
                input_claim: sum_short,
                coefficient: coeff_short,
                rounds: 1,
                offset: 0,
            },
        ],
        DegreeSchedule::uniform(3, 1),
    )
    .unwrap();
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut long, &mut short];
    let proved = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut prover_state,
    )
    .unwrap();
    let quarter = F::from_u64(4).inverse().unwrap();
    assert_eq!(
        proved.member_claims,
        vec![long.final_eval(), short.final_eval() * quarter]
    );
    let recorded = recorder
        .finish(&proved.member_claims, &mut prover_state)
        .unwrap();

    // Verifier twin: the claimed sum is position-independent — identical to
    // the tail-aligned layout's.
    let mut verifier_transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"prove-batch-head-twin"),
        b"",
    );
    verifier_transcript.append(&sum_long);
    verifier_transcript.append(&sum_short);
    let verifier_coeff_long: F = verifier_transcript.challenge().unwrap();
    let verifier_coeff_short: F = verifier_transcript.challenge().unwrap();
    let claimed_sum =
        verifier_coeff_long * sum_long + verifier_coeff_short * sum_short.mul_pow_2(2);
    assert_eq!(claimed_sum, prelude.claimed_sum);
    let reduction = SumcheckProof::<F, Bn254G1>::from(recorded.proof)
        .verify_compressed_scheduled(
            &DegreeSchedule::uniform(3, 1),
            claimed_sum,
            &mut verifier_transcript,
        )
        .unwrap();
    for value in &proved.member_claims {
        verifier_transcript.append(value);
    }

    assert_eq!(reduction.value, proved.final_claim);
    assert_eq!(reduction.point.as_slice(), proved.challenges.as_slice());
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
}

/// The committed twin of the batched engine: the same members proved through
/// the committed recorder must be byte-identical to
/// `verify_committed_consistency_dims` (coefficient draws included — no claim
/// scalars are absorbed on either side), and the retained witness must open
/// every round commitment.
#[test]
fn prove_batch_committed_twin_matches_committed_consistency() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::{CommittedSumcheckRecorder, SumcheckRecorder};

    type VC = Pedersen<Bn254G1>;
    let setup = pedersen_setup(4);

    let sum_long = F::from_u64(4242);
    let sum_short = F::from_u64(1717);
    let mut long = DenseMember::with_sum(3, sum_long, 23);
    let mut short = DenseMember::with_sum(1, sum_short, 57);

    let mut prover_state = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"prove-batch-zk-twin"),
        b"",
    );
    let mut recorder = CommittedSumcheckRecorder::<F, VC, _>::new(&setup, OsRng).unwrap();
    recorder.absorb_input_claims(&[sum_long, sum_short], &mut prover_state);
    let coeff_long: F = prover_state.challenge().unwrap();
    let coeff_short: F = prover_state.challenge().unwrap();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![
            BatchMember {
                input_claim: sum_long,
                coefficient: coeff_long,
                rounds: 3,
                offset: 0,
            },
            BatchMember {
                input_claim: sum_short,
                coefficient: coeff_short,
                rounds: 1,
                offset: 2,
            },
        ],
        DegreeSchedule::uniform(3, 1),
    )
    .unwrap();
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut long, &mut short];
    let proved = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut prover_state,
    )
    .unwrap();
    let recorded = recorder
        .finish(&proved.member_claims, &mut prover_state)
        .unwrap();

    // Verifier twin: the committed path absorbs no claim scalars — only the
    // coefficient squeezes and the commitments the proof carries.
    let mut verifier_transcript = prover_transcript::<Blake2b512>(
        &jolt_transcript::protocol_tag(b"prove-batch-zk-twin"),
        b"",
    );
    let _coeff_long: F = verifier_transcript.challenge().unwrap();
    let _coeff_short: F = verifier_transcript.challenge().unwrap();
    let consistency = recorded
        .proof
        .verify_committed_consistency_dims(3, 1, &mut verifier_transcript)
        .unwrap();

    assert_eq!(consistency.challenges(), proved.challenges);
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );

    let witness = recorded.committed_witness.unwrap();
    let committed = recorded.proof.as_committed().unwrap();
    assert_eq!(witness.round_coefficients.len(), committed.rounds.len());
    for ((round, coefficients), blinding) in committed
        .rounds
        .iter()
        .zip(&witness.round_coefficients)
        .zip(&witness.round_blindings)
    {
        assert!(VC::verify(
            &setup,
            &round.commitment,
            coefficients,
            blinding
        ));
    }
    for ((commitment, row), blinding) in committed
        .output_claims
        .commitments
        .iter()
        .zip(&witness.output_claim_rows)
        .zip(&witness.output_claim_blindings)
    {
        assert!(VC::verify(&setup, commitment, row, blinding));
    }
    assert_eq!(witness.output_claim_rows.concat(), proved.member_claims,);
}

#[test]
fn batch_prover_records_a_degree_zero_committed_round() {
    use crate::{
        prove_batch, BatchMember, BatchPrelude, CommittedSumcheckRecorder, RoundEncoding,
        SequentialRounds, SumcheckRecorder,
    };

    let constant = F::from_u64(7);
    let transcript = || {
        prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"constant-committed-round"),
            b"",
        )
    };
    let setup = pedersen_setup(1);
    for encoding in [RoundEncoding::CountPrefixed, RoundEncoding::ScheduledWidth] {
        let degrees = DegreeSchedule::uniform(1, 0).with_round_encoding(encoding);
        let prelude = BatchPrelude::try_new_scheduled(
            vec![BatchMember {
                input_claim: constant + constant,
                coefficient: F::from_u64(1),
                rounds: 1,
                offset: 0,
            }],
            degrees.clone(),
        )
        .unwrap();
        let mut member = DenseMember {
            evals: vec![constant; 2],
            num_rounds: 1,
        };
        let mut prover = transcript();
        let mut recorder =
            CommittedSumcheckRecorder::<F, Pedersen<Bn254G1>, _>::new(&setup, OsRng).unwrap();
        let proved = prove_batch(
            &prelude,
            &mut [&mut member],
            &mut SequentialRounds,
            &mut recorder,
            &mut prover,
        )
        .unwrap();
        let recorded = recorder.finish(&[], &mut prover).unwrap();
        assert_eq!(
            recorded.committed_witness.unwrap().round_coefficients,
            [vec![constant]]
        );
        let verified = recorded
            .proof
            .verify_committed_consistency_scheduled(&degrees, &mut transcript())
            .unwrap();
        assert_eq!(verified.challenges(), proved.challenges);
        assert_eq!(proved.final_claim, constant);
    }
}

/// Twin-transcript lock for the clear uni-skip prover against the verify
/// choreography `jolt-verifier`'s `uniskip::verify_clear` performs: full
/// round poly with its count word, challenge, then the output claim before
/// any later draw.
#[test]
fn prove_uniskip_clear_twin_matches_uniskip_verify() {
    use crate::prover::prove_uniskip_clear;
    use crate::CenteredIntegerDomain;

    let degree = 3;
    let domain_size = 4;
    let poly = UnivariatePoly::new(vec![
        F::from_u64(3),
        F::from_u64(1),
        F::from_u64(4),
        F::from_u64(1),
    ]);
    let domain = CenteredIntegerDomain::new(domain_size);
    let coefficients = domain.round_sum_coefficients(degree).unwrap();
    let input_claim =
        <UnivariatePoly<F> as ClearRound<F>>::coefficient_linear_combination(&poly, &coefficients);

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"uniskip-twin"), b"");
    let proved =
        prove_uniskip_clear::<F, _>(poly, input_claim, degree, domain_size, &mut prover_state)
            .unwrap();

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"uniskip-twin"), b"");
    let reduction = SumcheckProof::<F, Bn254G1>::from(proved.proof)
        .verify(
            &SumcheckClaim::new(1, degree, input_claim),
            domain,
            &mut verifier_transcript,
        )
        .unwrap();
    assert_eq!(reduction.value, proved.output_claim);
    verifier_transcript.append(&proved.output_claim);

    assert_eq!(reduction.point.as_slice(), &[proved.challenge]);
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
}

/// The committed uni-skip twin: `prove_uniskip_committed` must be
/// byte-identical to `verify_committed_consistency` (the transcript path of
/// `uniskip::verify_zk` — its commitment-count check is transcript-pure), and
/// the witness must open the round and output-claim commitments.
#[test]
fn prove_uniskip_committed_twin_matches_committed_consistency() {
    use crate::prover::prove_uniskip_committed;
    use crate::CenteredIntegerDomain;

    type VC = Pedersen<Bn254G1>;
    let setup = pedersen_setup(4);

    let degree = 3;
    let domain_size = 4;
    let poly = UnivariatePoly::new(vec![
        F::from_u64(2),
        F::from_u64(7),
        F::from_u64(1),
        F::from_u64(8),
    ]);
    let domain = CenteredIntegerDomain::new(domain_size);
    let coefficients = domain.round_sum_coefficients(degree).unwrap();
    let input_claim =
        <UnivariatePoly<F> as ClearRound<F>>::coefficient_linear_combination(&poly, &coefficients);

    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"uniskip-zk-twin"), b"");
    let proved = prove_uniskip_committed::<F, VC, _, _>(
        poly,
        input_claim,
        degree,
        domain_size,
        &setup,
        OsRng,
        &mut prover_state,
    )
    .unwrap();

    let mut verifier_transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"uniskip-zk-twin"), b"");
    let consistency = proved
        .proof
        .verify_committed_consistency(SumcheckStatement::new(1, degree), &mut verifier_transcript)
        .unwrap();

    assert_eq!(consistency.challenges(), vec![proved.challenge]);
    assert_eq!(
        prover_state.verifier_message::<[u8; 32]>(),
        verifier_transcript.verifier_message::<[u8; 32]>()
    );
    assert_eq!(
        proved.witness.output_claim_rows.concat(),
        vec![proved.output_claim],
    );
}

/// The nonces are a plain list after the rounds: an empty one costs one
/// byte, and nonces past `u32` round-trip.
#[test]
fn clear_proof_nonces_are_a_plain_list() {
    let config = bincode::config::standard();
    let evals: Vec<F> = (1..=8).map(F::from_u64).collect();
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let mut proof = honest_prove(&evals, 3, &mut transcript);
    assert_eq!(proof.pow_nonces, [] as [u64; 0]);
    let wire = bincode::serde::encode_to_vec(&proof, config).unwrap();
    let rounds_only = bincode::serde::encode_to_vec(&proof.round_polynomials, config).unwrap();
    assert_eq!(wire, [rounds_only.as_slice(), &[0]].concat());

    proof.pow_nonces = vec![0, u64::from(u32::MAX), 1 << 32, u64::MAX];
    let wire = bincode::serde::encode_to_vec(&proof, config).unwrap();
    let (decoded, read): (ClearSumcheckProof<F>, usize) =
        bincode::serde::decode_from_slice(&wire, config).unwrap();
    assert_eq!((decoded, read), (proof, wire.len()));
}

/// Replays rounds `0..round` with their honest nonces on a transcript for
/// `session`, absorbs `rounds[round]`, and returns the first nonce that fails
/// that round's proof of work.
fn failing_nonce<R>(
    rounds: &[R],
    append: impl Fn(&R, &mut PT),
    nonces: &[u64],
    round: usize,
    degree: usize,
    session: &[u8],
) -> u64 {
    let bits = round_pow_bits::<P, PT>(degree).unwrap();
    let probe = || {
        let mut transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(session), b"");
        for (message, &nonce) in rounds[..round].iter().zip(nonces) {
            append(message, &mut transcript);
            transcript.check_public_grind(bits, Some(nonce)).unwrap();
            let _challenge: P = transcript.challenge().unwrap();
        }
        append(&rounds[round], &mut transcript);
        transcript
    };
    (0..u64::MAX)
        .find(|&nonce| probe().check_public_grind(bits, Some(nonce)).is_err())
        .unwrap()
}

#[test]
fn clear_verify_rejects_wrong_pow_nonce() {
    let evals: Vec<P> = (1..=8).map(P::from_u64).collect();
    let claim = SumcheckClaim::new(3, 1, compute_sum(&evals));
    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let mut proof = honest_prove(&evals, 3, &mut prover_state);
    proof.pow_nonces[1] = failing_nonce(
        &proof.round_polynomials,
        |poly, transcript| poly.append_to_transcript(transcript),
        &proof.pow_nonces,
        1,
        1,
        b"sumcheck-test",
    );

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let result = SumcheckVerifier::verify(
        &claim,
        &proof.round_polynomials,
        &proof.pow_nonces,
        BooleanHypercube,
        &mut transcript,
    );

    assert!(matches!(
        result,
        Err(SumcheckError::ProofOfWorkRejected { round: 1 })
    ));
}

#[test]
fn clear_verify_rejects_dropped_and_extra_pow_nonces() {
    let evals: Vec<P> = (1..=8).map(P::from_u64).collect();
    let claim = SumcheckClaim::new(3, 1, compute_sum(&evals));
    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let proof = honest_prove(&evals, 3, &mut prover_state);
    let dropped = &proof.pow_nonces[..2];
    let extra = [proof.pow_nonces.as_slice(), &[0]].concat();

    for (nonces, got) in [(dropped, 2), (extra.as_slice(), 4)] {
        let mut transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
        let mut untouched =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
        let result = SumcheckVerifier::verify(
            &claim,
            &proof.round_polynomials,
            nonces,
            BooleanHypercube,
            &mut transcript,
        );

        assert!(matches!(
            result,
            Err(SumcheckError::WrongNumberOfPowNonces { expected: 3, got: actual }) if actual == got
        ));
        assert_eq!(
            transcript.verifier_message::<[u8; 32]>(),
            untouched.verifier_message::<[u8; 32]>()
        );
    }
}

#[test]
fn compressed_verify_rejects_wrong_and_dropped_pow_nonces() {
    let evals: Vec<P> = (1..=8).map(P::from_u64).collect();
    let claim = SumcheckClaim::new(3, 1, compute_sum(&evals));
    let mut prover_state =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    let compressed_proof = honest_prove_compressed(&evals, 3, &mut prover_state);

    let mut wrong = compressed_proof.clone();
    wrong.pow_nonces[2] = failing_nonce(
        &compressed_proof.round_polynomials,
        |poly, transcript| append_compressed_round(transcript, poly.coeffs_except_linear_term()),
        &compressed_proof.pow_nonces,
        2,
        1,
        b"sumcheck-test",
    );
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    assert!(matches!(
        wrong.verify(&claim, BooleanHypercube, &mut transcript),
        Err(SumcheckError::ProofOfWorkRejected { round: 2 })
    ));

    let mut dropped = compressed_proof;
    dropped.pow_nonces.clear();
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"sumcheck-test"), b"");
    assert!(matches!(
        dropped.verify(&claim, BooleanHypercube, &mut transcript),
        Err(SumcheckError::WrongNumberOfPowNonces {
            expected: 3,
            got: 0
        })
    ));
}

/// Committed proofs carry no nonces, so the committed path refuses a
/// challenge set whose rounds would need proof of work.
#[test]
fn committed_rounds_reject_a_challenge_set_that_needs_pow() {
    let rounds = vec![CommittedRound {
        commitment: P::from_u64(11),
        degree: 2,
    }];
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"committed-sumcheck"), b"");
    assert!(matches!(
        SumcheckVerifier::verify_committed_round_consistency::<P, _, _>(
            SumcheckStatement::new(1, 2),
            &rounds,
            &mut transcript,
        ),
        Err(SumcheckError::NeedsProofOfWork)
    ));
}

/// Each scheduled round's proof of work is priced at its own degree.
/// `prove_batch` proves a batch whose last round is scheduled at a lower
/// degree than the first two; that round's nonce is then replaced by one
/// built to pass its own difficulty and fail the batch maximum's. The
/// scheduled verifier accepts it. The independent replay absorbs only the
/// fixed-width coefficients and checks that the nonce fails at the higher
/// difficulty.
#[test]
fn scheduled_rounds_grind_at_their_own_degree() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::{ClearSumcheckRecorder, SumcheckRecorder};

    /// A multilinear table over Akita's field, bound high to low: a batch member
    /// whose rounds are linear, whatever degree the batch schedules them at.
    struct LinearMember(Vec<P>);

    impl ProveRounds<P> for LinearMember {
        fn num_rounds(&self) -> usize {
            self.0.len().trailing_zeros() as usize
        }

        fn prove_round(
            &mut self,
            bind: Option<P>,
            _round: usize,
            _previous_claim: P,
        ) -> Result<UnivariatePoly<P>, SumcheckError<P>> {
            if let Some(challenge) = bind {
                self.finish_rounds(challenge)?;
            }
            let half = self.0.len() / 2;
            let eval_0: P = self.0[..half].iter().copied().sum();
            let eval_1: P = self.0[half..].iter().copied().sum();
            Ok(UnivariatePoly::new(vec![eval_0, eval_1 - eval_0]))
        }

        fn finish_rounds(&mut self, bind: P) -> Result<(), SumcheckError<P>> {
            let half = self.0.len() / 2;
            for i in 0..half {
                self.0[i] = self.0[i] + bind * (self.0[i + half] - self.0[i]);
            }
            self.0.truncate(half);
            Ok(())
        }
    }

    let (low, high) = (2, 8);
    let (low_bits, high_bits) = (
        round_pow_bits::<P, PT>(low).unwrap(),
        round_pow_bits::<P, PT>(high).unwrap(),
    );
    assert!(0 < low_bits && low_bits < high_bits);

    let table: Vec<P> = (1..=8).map(P::from_u64).collect();
    let claimed_sum = compute_sum(&table);
    let degrees = DegreeSchedule::batched::<P>(
        3,
        [MemberDegrees {
            offset: 0,
            degree: high,
            round_degrees: vec![high, high, low],
        }],
    )
    .unwrap()
    .with_round_encoding(RoundEncoding::ScheduledWidth);
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: claimed_sum,
            coefficient: P::from_u64(1),
            rounds: 3,
            offset: 0,
        }],
        degrees.clone(),
    )
    .unwrap();
    let session = jolt_transcript::protocol_tag(b"scheduled-pow");
    let mut member = LinearMember(table);
    let mut members: Vec<&mut dyn ProveRounds<P>> = vec![&mut member];
    let mut recorder = ClearSumcheckRecorder::<P>::new();
    let proved = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut recorder,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    assert_eq!(proved.challenges.len(), 3);
    let mut proof = recorder
        .finish(&[], &mut prover_transcript::<Blake2b512>(&session, b""))
        .unwrap()
        .proof;
    assert_eq!(proof.pow_nonces.len(), 3);

    for (poly, width) in proof.round_polynomials.iter().zip([8, 8, 2]) {
        let sent = poly.coeffs_except_linear_term();
        assert_eq!(sent.len(), width);
        assert!(sent[1..].iter().all(|c| c.is_zero()));
    }

    let before_last = || {
        let mut transcript = prover_transcript::<Blake2b512>(&session, b"");
        for (round, poly) in proof.round_polynomials.iter().enumerate() {
            transcript.append_private(poly.coeffs_except_linear_term());
            if round == 2 {
                return transcript;
            }
            transcript
                .check_public_grind(high_bits, Some(proof.pow_nonces[round]))
                .unwrap();
            let challenge: P = transcript.challenge().unwrap();
            assert_eq!(challenge, proved.challenges[round]);
        }
        unreachable!("the proof has three rounds")
    };
    before_last()
        .check_public_grind(low_bits, Some(proof.pow_nonces[2]))
        .unwrap();
    let nonce = (0..u64::MAX)
        .find(|&nonce| {
            before_last()
                .check_public_grind(low_bits, Some(nonce))
                .is_ok()
                && before_last()
                    .check_public_grind(high_bits, Some(nonce))
                    .is_err()
        })
        .unwrap();

    let mut replay = before_last();
    replay.check_public_grind(low_bits, Some(nonce)).unwrap();
    let final_challenge: P = replay.challenge().unwrap();
    proof.pow_nonces[2] = nonce;

    let reduction = SumcheckVerifier::verify_compressed_scheduled(
        claimed_sum,
        &degrees,
        &proof,
        BooleanHypercube,
        &mut prover_transcript::<Blake2b512>(&session, b""),
    )
    .unwrap();
    assert_eq!(
        reduction.point.as_slice(),
        &[proved.challenges[0], proved.challenges[1], final_challenge],
    );
}

#[test]
fn scheduled_verify_rejects_wrong_width_before_absorbing_any_round() {
    let constant = F::from_u64(1);
    let degrees = DegreeSchedule::batched::<F>(
        3,
        [MemberDegrees {
            offset: 0,
            degree: 3,
            round_degrees: vec![3, 2, 1],
        }],
    )
    .unwrap()
    .with_round_encoding(RoundEncoding::ScheduledWidth);
    let session = jolt_transcript::protocol_tag(b"scheduled-width");
    for got in [0, 1, 3] {
        let proof = CompressedSumcheckProof {
            round_polynomials: vec![
                CompressedPoly::new(vec![constant; 3]),
                CompressedPoly::new(vec![F::zero(); got]),
                CompressedPoly::new(vec![constant]),
            ],
            pow_nonces: Vec::new(),
        };
        let mut transcript = prover_transcript::<Blake2b512>(&session, b"");
        let mut untouched = prover_transcript::<Blake2b512>(&session, b"");
        let result = SumcheckVerifier::verify_compressed_scheduled(
            F::zero(),
            &degrees,
            &proof,
            BooleanHypercube,
            &mut transcript,
        );
        assert!(matches!(
            (got, result),
            (
                0,
                Err(SumcheckError::CompressedPolynomialTooShort { round: 1, got: 0 })
            ) | (
                1,
                Err(SumcheckError::WrongRoundWidth {
                    round: 1,
                    expected: 2,
                    got: 1
                })
            ) | (
                3,
                Err(SumcheckError::DegreeBoundExceeded { got: 3, max: 2 })
            )
        ));
        assert_eq!(
            transcript.verifier_message::<[u8; 32]>(),
            untouched.verifier_message::<[u8; 32]>()
        );
    }
}

#[test]
fn scheduled_verify_rejects_a_zero_degree_schedule() {
    let proof = CompressedSumcheckProof {
        round_polynomials: vec![CompressedPoly::new(vec![F::from_u64(1)]); 2],
        pow_nonces: Vec::new(),
    };
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"scheduled-degree"), b"");
    let mut untouched =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"scheduled-degree"), b"");
    assert!(matches!(
        SumcheckVerifier::verify_compressed_scheduled(
            F::from_u64(0),
            &DegreeSchedule::uniform(2, 0),
            &proof,
            BooleanHypercube,
            &mut transcript,
        ),
        Err(SumcheckError::ZeroBatchDegree { max_num_vars: 2 })
    ));
    assert_eq!(
        transcript.verifier_message::<[u8; 32]>(),
        untouched.verifier_message::<[u8; 32]>()
    );
}

#[test]
fn prove_batch_rejects_a_member_above_its_round_degree() {
    use crate::batch::{BatchMember, BatchPrelude};
    use crate::prover::{prove_batch, ProveRounds, SequentialRounds};
    use crate::recorder::ClearSumcheckRecorder;

    struct Quadratic;
    impl ProveRounds<F> for Quadratic {
        fn num_rounds(&self) -> usize {
            1
        }

        fn prove_round(
            &mut self,
            _bind: Option<F>,
            _round: usize,
            previous_claim: F,
        ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
            // s(X) = c0 + X^2 with s(0) + s(1) = previous_claim.
            let c0 = (previous_claim - F::from_u64(1)) * F::from_u64(2).inverse().unwrap();
            Ok(UnivariatePoly::new(vec![
                c0,
                F::from_u64(0),
                F::from_u64(1),
            ]))
        }

        fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
            Ok(())
        }
    }

    let claim = F::from_u64(9);
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: claim,
            coefficient: F::from_u64(1),
            rounds: 1,
            offset: 0,
        }],
        DegreeSchedule::uniform(1, 1),
    )
    .unwrap();
    let mut member = Quadratic;
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut member];
    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"round-degree"), b"");
    let mut untouched =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"round-degree"), b"");
    assert!(matches!(
        prove_batch(
            &prelude,
            &mut members,
            &mut SequentialRounds,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut transcript,
        ),
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
    assert_eq!(
        transcript.verifier_message::<[u8; 32]>(),
        untouched.verifier_message::<[u8; 32]>()
    );
}
