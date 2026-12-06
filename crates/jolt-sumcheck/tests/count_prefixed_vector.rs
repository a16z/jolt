#![cfg(feature = "prover")]
#![expect(clippy::unwrap_used, reason = "known-answer test")]

use std::fmt::Write;

use jolt_field::{Field, Fr, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    BooleanHypercube, ClearSumcheckRecorder, SumcheckClaim, SumcheckRecorder, SumcheckVerifier,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, ChallengeCodec, Encoding, Keccak,
};
use serde::Serialize;

const SESSION: [u8; 32] = protocol_tag(b"jolt/sumcheck/vector");
const STATEMENT: &[u8; 22] = b"three-variable product";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

fn check_vector<F: Field + ChallengeCodec + Encoding + Serialize>(expected: [&str; 5]) {
    let mut prover = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    let mut recorder = ClearSumcheckRecorder::new();
    let factors = [vec![1, 3], vec![3, 4, 7], vec![5, 7]]
        .map(|coeffs| UnivariatePoly::new(coeffs.into_iter().map(F::from_u64).collect()));
    let sums = factors
        .each_ref()
        .map(|p| p.evaluate(F::zero()) + p.evaluate(F::one()));
    let claimed_sum = sums.iter().copied().product();
    let mut prefix = F::one();
    let challenges = factors
        .each_ref()
        .into_iter()
        .enumerate()
        .map(|(round, factor)| {
            let scale: F = prefix * sums.iter().skip(round + 1).copied().product::<F>();
            let poly =
                UnivariatePoly::new(factor.coefficients().iter().map(|&c| c * scale).collect());
            let challenge = recorder.absorb_round(&poly, 4, &mut prover).unwrap();
            prefix *= factor.evaluate(challenge);
            challenge
        })
        .collect::<Vec<_>>();
    let proof = recorder.finish(&[prefix], &mut prover).unwrap().proof;
    let claim = SumcheckClaim {
        num_vars: factors.len(),
        degree: 4,
        claimed_sum,
    };
    let mut verifier = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let reduced =
        SumcheckVerifier::verify_compressed(&claim, &proof, BooleanHypercube, &mut verifier)
            .unwrap();
    assert_eq!(reduced.point.as_slice(), challenges);
    assert_eq!(reduced.value, prefix);

    let actual = std::iter::once(hex(&bincode::serde::encode_to_vec(
        &proof,
        bincode::config::standard(),
    )
    .unwrap()))
    .chain(std::iter::once(hex(prover.narg_string())))
    .chain(
        challenges
            .iter()
            .map(|challenge| hex(challenge.encode().as_ref())),
    )
    .collect::<Vec<_>>();
    assert_eq!(actual, expected);
}

#[test]
fn count_prefixed_encoding_matches_base_vector() {
    check_vector::<F128>([
        concat!(
            "03010100000000000000000000000000000002b67a591277881539ebfc35a6a8ed",
            "505fb67a591277881539ebfc35a6a8ed505f01a2e8ed9e4097da2bdf5467cbf1c22f7f03040a06",
        ),
        "",
        "b77a591277881539ebfc35a6a8ed505f",
        "04e5d938489807e945d3411c15508649",
        "1a1871e256b049e10722b77456bba574",
    ]);
    check_vector::<Fr>([
        concat!(
            "030121010000000000000000000000000000000000000000000000000000000000",
            "00024fa27f5bed65dc039424ca7d6684b3f4f2b8a82bdf9d2fb5da7bb2b233e4e50a",
            "b87ad4da4df1b6477eda99a781e7e682c23c099076aea9be45963aaba74f4c0901",
            "14ffa88d671fbc8c01d0f12a2246381541da90bccc1c480a848ed095a4e9cf2700",
        ),
        "",
        "c4b58bc8ddbe8a501eafb537717bf196d2ae83d186330b9955dac5363afd9902",
        "ba6409e650a89de6ae9e974aa34ef80905c7963c92cc30123a621847ba4ee705",
        "eff76c72f53cbed8dedfd92a28c4891a475e9b6ed795798fa206b9e32df0811e",
    ]);
}
