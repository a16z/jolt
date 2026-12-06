#![cfg(feature = "prover")]
#![expect(clippy::unwrap_used, reason = "known-answer test")]

use std::fmt::Write;

use jolt_field::{Field, Fr, One, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, BatchMember, BatchPrelude, BooleanHypercube, ClearSumcheckRecorder,
    DegreeSchedule, MemberDegrees, ProveRounds, RoundEncoding, SequentialRounds, SumcheckError,
    SumcheckRecorder, SumcheckVerifier,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, ChallengeCodec, Encoding, Keccak,
};
use serde::Serialize;

const SESSION: [u8; 32] = protocol_tag(b"jolt/sumcheck/vector");
const STATEMENT: &[u8; 22] = b"three-variable product";
const BOUNDS: [usize; 3] = [1, 4, 2];

struct Product<F: Field> {
    factors: [UnivariatePoly<F>; 3],
    sums: [F; 3],
    partial_evaluation: F,
}

impl<F: Field> Product<F> {
    fn new() -> Self {
        let factors = [vec![1, 3], vec![3, 4, 7], vec![5, 7]]
            .map(|coeffs| UnivariatePoly::new(coeffs.into_iter().map(F::from_u64).collect()));
        let sums = factors
            .each_ref()
            .map(|p| p.evaluate(F::zero()) + p.evaluate(F::one()));
        Self {
            factors,
            sums,
            partial_evaluation: F::one(),
        }
    }

    fn bind(&mut self, round: usize, challenge: F) {
        self.partial_evaluation *= self.factors[round].evaluate(challenge);
    }
}

impl<F: Field> ProveRounds<F> for Product<F> {
    fn num_rounds(&self) -> usize {
        self.factors.len()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        _previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(round - 1, challenge);
        }
        let scale =
            self.partial_evaluation * self.sums.iter().skip(round + 1).copied().product::<F>();
        Ok(UnivariatePoly::new(
            self.factors[round]
                .coefficients()
                .iter()
                .map(|&coefficient| coefficient * scale)
                .collect(),
        ))
    }

    fn finish_rounds(&mut self, challenge: F) -> Result<(), SumcheckError<F>> {
        self.bind(self.factors.len() - 1, challenge);
        Ok(())
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

fn prove_and_verify<F: Field + ChallengeCodec + Encoding + Serialize>(
    encoding: RoundEncoding,
    nonce_count: usize,
) -> Vec<String> {
    let schedule = DegreeSchedule::batched::<F>(
        BOUNDS.len(),
        [MemberDegrees {
            offset: 0,
            degree: 4,
            round_degrees: BOUNDS.to_vec(),
        }],
    )
    .unwrap()
    .with_round_encoding(encoding)
    .into_compressed_widths();
    let mut product = Product::new();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            rounds: BOUNDS.len(),
            offset: 0,
            input_claim: product.sums.into_iter().product(),
            coefficient: F::one(),
        }],
        schedule,
    )
    .unwrap();
    let mut prover = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    let mut recorder = ClearSumcheckRecorder::new();
    let proved = prove_batch(
        &prelude,
        &mut [&mut product],
        &mut SequentialRounds,
        &mut recorder,
        &mut prover,
    )
    .unwrap();
    let proof = recorder
        .finish(&[product.partial_evaluation], &mut prover)
        .unwrap()
        .proof;
    let mut verifier = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    let reduced = SumcheckVerifier::verify_compressed_scheduled(
        prelude.claimed_sum,
        prelude.degree_schedule(),
        &proof,
        BooleanHypercube,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(reduced.point.as_slice(), proved.challenges);
    assert_eq!(
        reduced.value,
        product
            .factors
            .iter()
            .zip(reduced.point.as_slice())
            .map(|(factor, &point)| factor.evaluate(point))
            .product(),
    );
    assert_eq!(proof.pow_nonces.len(), nonce_count);

    std::iter::once(hex(&bincode::serde::encode_to_vec(
        &proof,
        bincode::config::standard(),
    )
    .unwrap()))
    .chain(std::iter::once(hex(prover.narg_string())))
    .chain(
        proved
            .challenges
            .iter()
            .map(|challenge| hex(challenge.encode().as_ref())),
    )
    .collect()
}

/// The scheduled-width reference values cover the full proof and all three
/// challenges, including the effect of two proof-of-work nonces over F128.
#[test]
fn scheduled_width_encoding_matches_reference_vector() {
    assert_eq!(
        prove_and_verify::<F128>(RoundEncoding::ScheduledWidth, 2),
        [
            concat!(
                "03010100000000000000000000000000000004a79a843b22ca125f709d584feb8a9f2ca7",
                "9a843b22ca125f709d584feb8a9f2c000000000000000000000000000000000000000000",
                "000000000000000000000002557a2f668745310e74ae2efcedb871c20000000000000000",
                "0000000000000000020301",
            ),
            "",
            "a69a843b22ca125f709d584feb8a9f2c",
            "9517cfc703eddead00dedfcf61497a8f",
            "e42a9b52463ca7842e18521aed4444fc",
        ]
    );
    assert_eq!(
        prove_and_verify::<Fr>(RoundEncoding::ScheduledWidth, 0),
        [
            concat!(
                "030121010000000000000000000000000000000000000000000000000000000000000430",
                "477cf1d012c9c636ecd77f1eb6257514f5d9b3eb5566905daef97314d57a22c45077f3cc",
                "39fd1fbe3bab3291c812315e1b504cddc083b0a216af374133ee0f000000000000000000",
                "000000000000000000000000000000000000000000000000000000000000000000000000",
                "0000000000000000000000000000000000000002dfcd6b4260a0e79bfe725ff3f02a1a67",
                "87931ddafa98e8f4a133171e73d6ca060000000000000000000000000000000000000000",
                "00000000000000000000000000",
            ),
            "",
            "2a5ee401623a97255d3d7d57206b5f5a4c5a8339e682b048ccc16d7d55cd6509",
            "f78135b18865065a4a45b8d3925eabc3d27dbf83fc18d05b5b45b813c31f9b14",
            "a1d893a77c40b1a2cf8ae70f07b63fb62863a9fd89914898d0d8bfd0e92d6a26",
        ]
    );
}

#[test]
fn protocols_with_different_round_encodings_can_share_a_process() {
    let count_prefixed = prove_and_verify::<F128>(RoundEncoding::CountPrefixed, 2);
    let scheduled_width = prove_and_verify::<F128>(RoundEncoding::ScheduledWidth, 2);
    assert_ne!(count_prefixed[2..], scheduled_width[2..]);
    assert_eq!(
        prove_and_verify::<F128>(RoundEncoding::CountPrefixed, 2),
        count_prefixed,
    );
}

#[test]
fn oversized_batch_round_returns_a_typed_error() {
    let schedule = DegreeSchedule::uniform(BOUNDS.len(), usize::MAX - 1)
        .with_round_encoding(RoundEncoding::ScheduledWidth);
    let mut product = Product::<Fr>::new();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            rounds: BOUNDS.len(),
            offset: 0,
            input_claim: product.sums.into_iter().product(),
            coefficient: Fr::one(),
        }],
        schedule,
    )
    .unwrap();
    let mut prover = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    let result = prove_batch(
        &prelude,
        &mut [&mut product],
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::new(),
        &mut prover,
    );
    assert!(matches!(
        result,
        Err(SumcheckError::RoundWidthAllocationFailed { width: usize::MAX })
    ));
}
