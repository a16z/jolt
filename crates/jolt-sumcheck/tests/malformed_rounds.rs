#![expect(
    clippy::unwrap_used,
    reason = "tests require successful transcript draws"
)]

use jolt_field::{CanonicalEncoding, Fr, One, F128};
use jolt_poly::CompressedPoly;
use jolt_sumcheck::{
    BooleanHypercube, CompressedSumcheckProof, DegreeSchedule, RoundEncoding, SumcheckError,
    SumcheckVerifier,
};
use jolt_transcript::{protocol_tag, verifier_transcript, FieldTranscript, Keccak, VerifierState};

const SESSION: [u8; 32] = protocol_tag(b"jolt/sumcheck/malformed");
const STATEMENT: &[u8; 8] = b"sumcheck";

#[test]
fn one_round_poly() {
    let sum = Fr::from_bytes_le_reduced(&[
        0x21, 0x46, 0x6b, 0x90, 0xb5, 0xda, 0x04, 0x29, 0x4f, 0x74, 0x99, 0xbe, 0xe3, 0x0d, 0x32,
        0x57, 0x7d, 0xa2, 0xc7, 0xec, 0x16, 0x3b, 0x60, 0x85, 0xab, 0xd0, 0xf5, 0x1f, 0x44, 0x69,
        0x8e, 0xb3,
    ]);
    let constant = Fr::from_bytes_le_reduced(&[
        0x2c, 0x51, 0x76, 0x9b, 0xc0, 0xe5, 0x0f, 0x34, 0x5a, 0x7f, 0xa4, 0xc9, 0xee, 0x18, 0x3d,
        0x62, 0x88, 0xad, 0xd2, 0xf7, 0x21, 0x46, 0x6b, 0x90, 0xb6, 0xdb, 0x05, 0x2a, 0x4f, 0x74,
        0x99, 0xbe,
    ]);
    let quadratic = Fr::from_bytes_le_reduced(&[
        0xe4, 0x0e, 0x33, 0x58, 0x7d, 0xa2, 0xc7, 0xec, 0x17, 0x3c, 0x61, 0x86, 0xab, 0xd0, 0xf5,
        0x1f, 0x45, 0x6a, 0x8f, 0xb4, 0xd9, 0x03, 0x28, 0x4d, 0x73, 0x98, 0xbd, 0xe2, 0x0c, 0x31,
        0x56, 0x7b,
    ]);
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
        &[&[constant, quadratic]],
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
        &rounds,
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
fn borrowed_verification_rejects_invalid_geometry() {
    let many_rounds =
        DegreeSchedule::uniform(usize::MAX, 1).with_round_encoding(RoundEncoding::ScheduledWidth);
    assert_rejected_without_absorb(&[1], 0, &many_rounds, |error| {
        matches!(
            error,
            SumcheckError::WrongNumberOfRounds {
                expected: usize::MAX,
                got: 1,
            }
        )
    });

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
    let schedule = DegreeSchedule::uniform(0, 1).with_round_encoding(RoundEncoding::ScheduledWidth);
    let mut transcript = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let err = SumcheckVerifier::verify_compressed_scheduled_borrowed(
        F128::one(),
        &schedule,
        &[&[F128::one()]],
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
