#![cfg(feature = "prover")]
#![expect(
    clippy::unwrap_used,
    reason = "tests require successful rounds and transcript draws"
)]

use jolt_field::{Fr, Ring, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    round_pow_bits, BooleanHypercube, ClearSumcheckRecorder, DegreeSchedule, RoundEncoding,
    SumcheckError, SumcheckRecorder, SumcheckVerifier,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, FieldTranscript, Keccak, PrivateChannel,
    RegrindingTranscript, ShapeTranscript, Transcript, VerifierState,
};

const SESSION: [u8; 32] = protocol_tag(b"jolt/sumcheck/recorder");

#[test]
fn default_recorder_rejects_a_round_above_its_bound_before_absorbing() {
    let poly = UnivariatePoly::new([7, 11, 13].map(Fr::from_u64).to_vec());
    let fresh = || prover_transcript::<Keccak>(&SESSION, &0u64);
    let mut transcript = fresh();
    assert!(matches!(
        ClearSumcheckRecorder::new().absorb_round(&poly, 1, &mut transcript),
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
    assert_eq!(
        FieldTranscript::<Fr>::challenge(&mut transcript).unwrap(),
        FieldTranscript::<Fr>::challenge(&mut fresh()).unwrap(),
    );
}

#[test]
fn scheduled_recorder_pads_the_stored_coefficients() {
    let poly = UnivariatePoly::new([7, 11, 13].map(Fr::from_u64).to_vec());
    let mut transcript = prover_transcript::<Keccak>(&SESSION, &0u64);
    let mut recorder = ClearSumcheckRecorder::new();
    let _challenge = recorder
        .absorb_round_with_encoding(&poly, 4, RoundEncoding::ScheduledWidth, &mut transcript)
        .unwrap();
    let proof = recorder.finish(&[], &mut transcript).unwrap().proof;
    assert_eq!(
        proof.round_polynomials[0].coeffs_except_linear_term(),
        &[7, 13, 0, 0].map(Fr::from_u64),
    );
}

#[test]
fn scheduled_recorder_checks_arbitrary_widths_before_absorption() {
    let mut sample = 37u64;
    for _ in 0..64 {
        sample = sample
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        let degree = 2 + (sample % 16) as usize;
        let mut padded = vec![Fr::zero(); degree + 2];
        padded[degree] = Fr::from_u64(sample);
        let poly = UnivariatePoly::new(padded);
        let mut transcript = prover_transcript::<Keccak>(&SESSION, &sample);
        let mut recorder = ClearSumcheckRecorder::new();

        let mut try_round = |width| {
            recorder.absorb_round_with_encoding(
                &poly,
                width,
                RoundEncoding::ScheduledWidth,
                &mut transcript,
            )
        };
        assert!(matches!(try_round(0), Err(SumcheckError::ZeroDegreeBound)));
        assert!(
            matches!(try_round(degree - 1), Err(SumcheckError::DegreeBoundExceeded { got, max })
            if got == degree && max == degree - 1)
        );
        assert!(matches!(
            try_round(usize::MAX),
            Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
        ));
        let too_large = usize::MAX - 1 - (sample % 4096) as usize;
        assert!(
            matches!(try_round(too_large), Err(SumcheckError::RoundWidthAllocationFailed { width })
            if width == too_large)
        );

        let mut untouched = prover_transcript::<Keccak>(&SESSION, &sample);
        let expected: Fr = untouched.challenge().unwrap();
        let following: Fr = transcript.challenge().unwrap();
        assert_eq!(following, expected);
        let _challenge = recorder
            .absorb_round_with_encoding(
                &poly,
                degree,
                RoundEncoding::ScheduledWidth,
                &mut transcript,
            )
            .unwrap();
    }
}

#[test]
fn replay_round_preserves_a_later_valid_nonce() {
    let statement = 17u64;
    let coefficients = [7, 11, 13, 0].map(F128::from_u64);
    let poly = UnivariatePoly::new(coefficients.to_vec());
    let degree = 3;
    let encoding = RoundEncoding::ScheduledWidth;
    let bits = round_pow_bits::<F128, VerifierState<'_, Keccak>>(degree).unwrap();
    assert!(bits > 0);

    let candidate_passes = |nonce| {
        let mut transcript = verifier_transcript::<Keccak>(&SESSION, &statement, &[]);
        transcript.append_private(&[coefficients[0], coefficients[2], coefficients[3]]);
        transcript
            .check_submitted_public_grind(bits, Some(nonce))
            .is_ok()
    };
    let mut passing = (0..128).filter(|&nonce| candidate_passes(nonce));
    let least = passing.next().unwrap();
    let submitted = passing.next().unwrap();
    assert!(submitted > least);

    let mut transcript =
        RegrindingTranscript::new(prover_transcript::<Keccak>(&SESSION, &statement));
    let mut recorder = ClearSumcheckRecorder::new();
    let challenge = recorder
        .replay_round(&poly, degree, encoding, Some(submitted), &mut transcript)
        .unwrap();
    let proof = recorder
        .finish(&[], &mut transcript.into_inner())
        .unwrap()
        .proof;
    assert_eq!(proof.pow_nonces, [submitted]);

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, &statement, &[]);
    let schedule = DegreeSchedule::uniform(1, degree).with_round_encoding(encoding);
    let claimed_sum = coefficients[1] + coefficients[2] + coefficients[3];
    let reduced = SumcheckVerifier::verify_compressed_scheduled(
        claimed_sum,
        &schedule,
        &proof,
        BooleanHypercube,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(reduced.point.as_slice(), [challenge]);
    assert_eq!(reduced.value, poly.evaluate(challenge));

    let rejected = (0..128).find(|&nonce| !candidate_passes(nonce)).unwrap();
    for nonce in [None, Some(rejected), Some(u64::MAX)] {
        let mut transcript =
            RegrindingTranscript::new(prover_transcript::<Keccak>(&SESSION, &statement));
        let result = ClearSumcheckRecorder::new().replay_round(
            &poly,
            degree,
            encoding,
            nonce,
            &mut transcript,
        );
        assert!(matches!(
            result,
            Err(SumcheckError::ProofOfWorkRejected { round: 0 })
        ));
    }
}

#[test]
fn replay_round_rejects_an_extra_nonce_during_shape_replay() {
    let poly = UnivariatePoly::new([7, 11].map(Fr::from_u64).to_vec());
    let result = ClearSumcheckRecorder::new().replay_round(
        &poly,
        1,
        RoundEncoding::ScheduledWidth,
        Some(0),
        &mut ShapeTranscript::<Keccak>::new(),
    );
    assert!(matches!(
        result,
        Err(SumcheckError::ProofOfWorkRejected { round: 0 })
    ));
}

#[test]
fn replay_round_checks_public_widths() {
    let poly = UnivariatePoly::new([7, 11, 13].map(Fr::from_u64).to_vec());
    for encoding in [RoundEncoding::CountPrefixed, RoundEncoding::ScheduledWidth] {
        let replay = |width| {
            let mut transcript = prover_transcript::<Keccak>(&SESSION, &0u64);
            ClearSumcheckRecorder::new().replay_round(&poly, width, encoding, None, &mut transcript)
        };
        assert!(matches!(replay(0), Err(SumcheckError::ZeroDegreeBound)));
        assert!(matches!(
            replay(1),
            Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
        ));
        assert!(replay(4).is_ok());
        assert!(matches!(
            replay(usize::MAX),
            Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
        ));
        if encoding == RoundEncoding::ScheduledWidth {
            let oversized = usize::MAX - 1;
            assert!(matches!(
                replay(oversized),
                Err(SumcheckError::RoundWidthAllocationFailed { width }) if width == oversized
            ));
        }
    }
}
