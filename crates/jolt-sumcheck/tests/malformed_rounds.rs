#![expect(
    clippy::unwrap_used,
    reason = "tests require successful transcript draws"
)]

use std::iter::{once, Once};

use jolt_field::{CanonicalEncoding, Field, Fr, One, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{
    BooleanHypercube, CompressedRoundSource, CompressedSumcheckProof, DegreeSchedule,
    RoundEncoding, SumcheckError, SumcheckVerifier,
};
use jolt_transcript::{protocol_tag, verifier_transcript, FieldTranscript, Keccak, VerifierState};

const SESSION: [u8; 32] = protocol_tag(b"jolt/sumcheck/malformed");
const STATEMENT: &[u8; 8] = b"sumcheck";

struct RoundSlices<'a, F>(&'a [&'a [F]]);

impl<F: Field> CompressedRoundSource<F> for RoundSlices<'_, F> {
    fn rounds<'a>(&'a self) -> impl ExactSizeIterator<Item = &'a [F]>
    where
        F: 'a,
    {
        self.0.iter().copied()
    }
}

#[test]
fn one_round_poly() {
    let seed = include_bytes!("../fuzz/seeds/sumcheck_verifier/one-round-poly");
    let sum = Fr::from_bytes_le_reduced(&seed[2..34]);
    let constant = Fr::from_bytes_le_reduced(&seed[35..67]);
    let quadratic = Fr::from_bytes_le_reduced(&seed[67..99]);
    let linear = Fr::from_bytes_le_reduced(&[
        0xec, 0x94, 0x4b, 0x91, 0xc2, 0x23, 0x4b, 0xaf, 0x7b, 0x4d, 0x01, 0xf9, 0x55, 0x65, 0x2d,
        0x8c, 0xb3, 0x47, 0x1c, 0xd3, 0xf6, 0x92, 0x93, 0x21, 0xef, 0xe1, 0x87, 0x11, 0xbd, 0x74,
        0xc3, 0x0d,
    ]);
    let schedule = DegreeSchedule::uniform(1, 2).with_round_encoding(RoundEncoding::ScheduledWidth);
    let mut transcript = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let reduction = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        sum,
        &schedule,
        RoundSlices(&[&[constant, quadratic]]),
        &[],
        &mut transcript,
    )
    .unwrap();
    let [point] = <[Fr; 1]>::try_from(reduction.point.as_slice()).unwrap();
    assert_eq!(
        reduction.value,
        constant + point * (linear + point * quadratic)
    );
}

fn assert_rejected_without_absorb(
    widths: &[usize],
    nonce_count: usize,
    schedule: &DegreeSchedule,
    check_error: impl Fn(&SumcheckError<F128>) -> bool,
) {
    let proof = CompressedSumcheckProof {
        round_polynomials: widths
            .iter()
            .map(|&width| CompressedPoly::new(vec![F128::one(); width]))
            .collect(),
        pow_nonces: vec![0; nonce_count],
    };
    let mut untouched = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let expected: F128 = untouched.challenge().unwrap();

    let error = SumcheckVerifier::validate_compressed_scheduled::<F128, VerifierState<'_, Keccak>>(
        schedule, &proof,
    )
    .unwrap_err();
    assert!(check_error(&error), "{error:?}");

    let mut owned = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let error = SumcheckVerifier::verify_compressed_scheduled(
        F128::one(),
        schedule,
        &proof,
        BooleanHypercube,
        &mut owned,
    )
    .unwrap_err();
    assert!(check_error(&error), "{error:?}");
    let following: F128 = owned.challenge().unwrap();
    assert_eq!(following, expected);

    let rounds = proof
        .round_polynomials
        .iter()
        .map(CompressedPoly::coeffs_except_linear_term)
        .collect::<Vec<_>>();
    let mut borrowed = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let error = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        F128::one(),
        schedule,
        RoundSlices(&rounds),
        &proof.pow_nonces,
        &mut borrowed,
    )
    .unwrap_err();
    assert!(check_error(&error), "{error:?}");
    let following: F128 = borrowed.challenge().unwrap();
    assert_eq!(following, expected);
}

#[test]
fn malformed_compressed_rounds_return_errors_before_absorption() {
    let schedule = DegreeSchedule::uniform(3, 2).with_round_encoding(RoundEncoding::ScheduledWidth);
    assert_rejected_without_absorb(&[2, 2], 3, &schedule, |error| {
        matches!(
            error,
            SumcheckError::WrongNumberOfRounds {
                expected: 3,
                got: 2
            }
        )
    });
    assert_rejected_without_absorb(&[2, 2, 1], 3, &schedule, |error| {
        matches!(
            error,
            SumcheckError::WrongRoundWidth {
                round: 2,
                expected: 2,
                got: 1
            }
        )
    });
    assert_rejected_without_absorb(&[2, 2, 0], 3, &schedule, |error| {
        matches!(
            error,
            SumcheckError::CompressedPolynomialTooShort { round: 2, got: 0 }
        )
    });
    assert_rejected_without_absorb(&[2, 2, 3], 3, &schedule, |error| {
        matches!(error, SumcheckError::DegreeBoundExceeded { max: 2, got: 3 })
    });
    for count in [2, 4] {
        assert_rejected_without_absorb(&[2, 2, 2], count, &schedule, |error| {
            matches!(error,
            SumcheckError::WrongNumberOfPowNonces { expected: 3, got } if *got == count)
        });
    }
}

#[test]
fn borrowed_verification_rejects_arbitrary_invalid_geometry() {
    let mut word = 0x21a1_f4d1_37a2_fbc9u64;
    for _ in 0..128 {
        word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let sample = word as usize;
        let many_rounds = DegreeSchedule::uniform(sample.max(2), 1)
            .with_round_encoding(RoundEncoding::ScheduledWidth);
        assert_rejected_without_absorb(&[1], 0, &many_rounds, |error| {
            matches!(error,
            SumcheckError::WrongNumberOfRounds { expected, got: 1 } if *expected == sample.max(2))
        });
    }

    let zero = DegreeSchedule::uniform(1, 0).with_round_encoding(RoundEncoding::ScheduledWidth);
    assert_rejected_without_absorb(&[1], 0, &zero, |error| {
        matches!(error, SumcheckError::ZeroBatchDegree { max_num_vars: 1 })
    });
    let overflow =
        DegreeSchedule::uniform(1, usize::MAX).with_round_encoding(RoundEncoding::ScheduledWidth);
    assert_rejected_without_absorb(&[1], 0, &overflow, |error| {
        matches!(error, SumcheckError::DegreeOverflow { degree: usize::MAX })
    });
}

#[test]
fn borrowed_verification_checks_the_actual_round_count() {
    struct ExtraRound;

    struct UnderstatedRounds<'a>(Once<&'a [F128]>);

    impl<'a> Iterator for UnderstatedRounds<'a> {
        type Item = &'a [F128];

        fn next(&mut self) -> Option<Self::Item> {
            self.0.next()
        }

        fn size_hint(&self) -> (usize, Option<usize>) {
            (0, Some(0))
        }
    }

    impl ExactSizeIterator for UnderstatedRounds<'_> {}

    impl CompressedRoundSource<F128> for ExtraRound {
        fn rounds<'a>(&'a self) -> impl ExactSizeIterator<Item = &'a [F128]>
        where
            F128: 'a,
        {
            static COEFFICIENTS: [F128; 1] = [F128::from_raw(1)];
            UnderstatedRounds(once(COEFFICIENTS.as_slice()))
        }
    }

    let schedule = DegreeSchedule::uniform(0, 1).with_round_encoding(RoundEncoding::ScheduledWidth);
    let mut transcript = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let err = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        F128::one(),
        &schedule,
        ExtraRound,
        &[],
        &mut transcript,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        SumcheckError::WrongNumberOfRounds {
            expected: 0,
            got: 1
        }
    ));
    let mut untouched = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let following: F128 = transcript.challenge().unwrap();
    let expected: F128 = untouched.challenge().unwrap();
    assert_eq!(following, expected);
}
