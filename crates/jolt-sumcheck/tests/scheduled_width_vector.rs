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
    KeepChallenges, ProverTranscript, ScriptedTranscript, TranscriptEvent,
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
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        if let Some(challenge) = bind {
            self.bind(round - 1, challenge);
        }
        let scale = previous_claim * self.sums[round].inverse().unwrap();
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
    offset: usize,
    num_rounds: usize,
) -> (Vec<String>, Vec<String>) {
    let schedule = DegreeSchedule::batched::<F>(
        num_rounds,
        [MemberDegrees {
            windows: vec![(offset, BOUNDS.to_vec())],
            degree: 4,
        }],
    )
    .unwrap()
    .with_round_encoding(encoding)
    .into_compressed_widths();
    let mut product = Product::new();
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            windows: vec![(offset, BOUNDS.len())],
            input_claim: product.sums.into_iter().product(),
            coefficient: F::one(),
        }],
        schedule,
    )
    .unwrap();
    let native = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    let mut prover = ScriptedTranscript::scripted_by(native, KeepChallenges);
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
            .zip(&reduced.point.as_slice()[offset..offset + BOUNDS.len()])
            .map(|(factor, &point)| factor.evaluate(point))
            .product::<F>()
            * prelude.member_output_scale(0, &proved.challenges).unwrap(),
    );
    assert_eq!(proof.pow_nonces.len(), nonce_count);

    let proof_vector = std::iter::once(hex(&bincode::serde::encode_to_vec(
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
    .collect();
    let absorbs = prover
        .events()
        .iter()
        .filter_map(|event| match event {
            TranscriptEvent::Absorb(bytes) => Some(hex(bytes)),
            TranscriptEvent::Squeeze(_) | TranscriptEvent::Challenges(_) => None,
        })
        .collect();
    (proof_vector, absorbs)
}

/// The scheduled-width reference values cover the full proof and all three
/// challenges, including the effect of two proof-of-work nonces over F128.
#[test]
fn scheduled_width_encoding_matches_reference_vector() {
    assert_eq!(
        prove_and_verify::<F128>(RoundEncoding::ScheduledWidth, 2, 0, 3).0,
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
        prove_and_verify::<Fr>(RoundEncoding::ScheduledWidth, 0, 0, 3).0,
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
    let count_prefixed = prove_and_verify::<F128>(RoundEncoding::CountPrefixed, 2, 0, 3).0;
    let scheduled_width = prove_and_verify::<F128>(RoundEncoding::ScheduledWidth, 2, 0, 3).0;
    assert_ne!(count_prefixed[2..], scheduled_width[2..]);
    assert_eq!(
        prove_and_verify::<F128>(RoundEncoding::CountPrefixed, 2, 0, 3).0,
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
            windows: vec![(0, BOUNDS.len())],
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

#[test]
fn padded_single_window_matches_reference_vector() {
    let binary = prove_and_verify::<F128>(RoundEncoding::ScheduledWidth, 2, 1, 5).1;
    let prime = prove_and_verify::<Fr>(RoundEncoding::ScheduledWidth, 0, 1, 5).1;
    assert_eq!(binary, [
        "01000000000000000000000000000000",
        "a79a843b22ca125f709d584feb8a9f2c",
        "61d22b2fea544687ae2ada920830496461d22b2fea544687ae2ada92083049640000000000000000000000000000000000000000000000000000000000000000",
        "0500000000000000",
        "6f8b8a8cc45a0f67bade96fb510d9a4500000000000000000000000000000000",
        "0300000000000000",
        "28599b2a728a2f011e78f1af1e917920",
        "b95cc661adb2b4f9689f24bba886fac5",
    ]);
    assert_eq!(prime, [
        "4a0b000000000000000000000000000000000000000000000000000000000000",
        "4202000000000000000000000000000000000000000000000000000000000000",
        "217b3b2fdda3b31f537217deae654a817e7d55f985faf6c74175c89ceb3c29054d1fe0180429a3f4c10a8c5bed97ad2d277ac745e39d95d2ee667e187be30a0c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
        "94d7758fcde4350162614be1b489a7d6c9051446cd0a5069136647374d27332f0000000000000000000000000000000000000000000000000000000000000000",
        "e9122e978bb865c2b3d5252db5d78d558e02eb44c0e2a5fab02d284fbbc3f121",
        "e9122e978bb865c2b3d5252db5d78d558e02eb44c0e2a5fab02d284fbbc3f121",
    ]);
}

fn gapped_window_matches_cube<F: Field + ChallengeCodec + Encoding>(idle_degree: usize) {
    let mut product = Product::<F>::new();
    let schedule = DegreeSchedule::batched::<F>(
        6,
        [MemberDegrees {
            degree: 4,
            windows: vec![(1, vec![1]), (3, vec![4, 2])],
        }],
    )
    .unwrap();
    assert!(schedule
        .degrees()
        .eq([idle_degree, 1, idle_degree, 4, 2, idle_degree]));
    let coefficient = F::from_u64(11);
    let prelude = BatchPrelude::try_new_scheduled(
        vec![BatchMember {
            input_claim: product.sums.into_iter().product(),
            coefficient,
            windows: vec![(1, 1), (3, 2)],
        }],
        schedule.into_compressed_widths(),
    )
    .unwrap();
    let scale = |point: &[F]| {
        if idle_degree == 1 {
            (F::one() - point[0]) * (F::one() - point[2]) * (F::one() - point[5])
        } else {
            F::one()
        }
    };
    let evaluate = |product: &Product<F>, point: &[F]| {
        product.factors[0].evaluate(point[1])
            * product.factors[1].evaluate(point[3])
            * product.factors[2].evaluate(point[4])
    };
    let cube_sum = (0..64)
        .map(|vertex| {
            let point: [F; 6] = std::array::from_fn(|round| F::from_u64((vertex >> round) & 1));
            evaluate(&product, &point) * scale(&point)
        })
        .sum::<F>();
    assert_eq!(prelude.claimed_sum, coefficient * cube_sum);
    let proved = prove_batch(
        &prelude,
        &mut [&mut product],
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::new(),
        &mut prover_transcript::<Keccak>(&SESSION, STATEMENT),
    )
    .unwrap();
    let point = &proved.challenges;
    assert_eq!(
        prelude
            .instance_point(0, product.num_rounds(), point)
            .unwrap(),
        [point[1], point[3], point[4]]
    );
    assert_eq!(prelude.member_output_scale(0, point).unwrap(), scale(point));
    assert!(prelude
        .member_output_scales(point)
        .unwrap()
        .eq([scale(point)]));
    let native = evaluate(&product, point);
    assert_eq!(product.partial_evaluation, native);
    let expected = native * scale(point);
    assert_eq!(proved.member_claims, [expected]);
    assert_eq!(proved.final_claim, coefficient * expected);
}

#[test]
fn opening_point_rejects_windows_with_wrong_arity() {
    let product = Product::<Fr>::new();
    let prelude = BatchPrelude::try_new(
        vec![BatchMember {
            input_claim: product.sums.into_iter().product(),
            coefficient: Fr::one(),
            windows: vec![(0, 1), (2, 1)],
        }],
        4,
        4,
    )
    .unwrap();
    assert!(matches!(
        prelude.instance_point(0, product.num_rounds(), &[Fr::one(); 4]),
        Err(SumcheckError::BatchMemberRoundsMismatch {
            member: 0,
            expected: 2,
            got: 3
        })
    ));
}

#[test]
fn gapped_windows_match_cube_and_output_scale_under_both_padding_rules() {
    gapped_window_matches_cube::<F128>(1);
    gapped_window_matches_cube::<Fr>(0);
}
