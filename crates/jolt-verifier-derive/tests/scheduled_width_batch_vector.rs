#![expect(clippy::unwrap_used, reason = "known-answer test")]
#![expect(
    unexpected_cfgs,
    reason = "the derive emits an allocative gate for crates that define the feature"
)]

use std::fmt::Write;

use jolt_claims::protocols::jolt::geometry::dimensions::{TraceDimensions, REGISTER_ADDRESS_BITS};
use jolt_claims::protocols::jolt::relations::registers::ValEvaluation;
use jolt_claims::protocols::jolt::JoltDerivedId;
use jolt_claims::NoChallenges;
use jolt_field::{JoltField, One, Zero, F128};
use jolt_poly::{EvaluationClaim, UnivariatePoly};
use jolt_sumcheck::{
    prove_batch, ClearSumcheckRecorder, CompressedSumcheckProof, ProveRounds, RecordedSumcheck,
    RoundEncoding, SequentialRounds, SumcheckError, SumcheckProof, SumcheckRecorder,
};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, Encoding, FieldTranscript, Keccak,
    ProverTranscript, Transcript, VerificationError,
};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage5::registers_val_evaluation::{
    RegistersValEvaluation, RegistersValEvaluationInputClaims, RegistersValEvaluationOutputClaims,
};
use jolt_verifier::VerifierError;
use jolt_verifier_derive::SumcheckBatch;

const SESSION: [u8; 32] = protocol_tag(b"jolt/batch/vector");
const STATEMENT: [u8; 26] = *b"mixed register evaluations";

#[derive(Clone)]
struct VectorMember<F: JoltField> {
    relation: RegistersValEvaluation<F>,
    degree: usize,
    point_length: Option<usize>,
}

impl<F: JoltField> VectorMember<F> {
    fn new(rounds: usize, degree: usize) -> Self {
        Self {
            relation: RegistersValEvaluation::new(TraceDimensions::new(rounds)),
            degree,
            point_length: None,
        }
    }
}

impl<F: JoltField> ConcreteSumcheck<F> for VectorMember<F> {
    type Symbolic = ValEvaluation;

    fn symbolic(&self) -> &Self::Symbolic {
        self.relation.symbolic()
    }

    fn degree(&self) -> usize {
        self.degree
    }

    fn instance_point<'a>(&self, batch_point: &'a [F]) -> Result<&'a [F], VerifierError> {
        if let Some(length) = self.point_length {
            return Ok(batch_point.get(..length).unwrap());
        }
        self.relation.instance_point(batch_point)
    }

    fn derive_opening_points(
        &self,
        point: &[F],
        inputs: &RegistersValEvaluationInputClaims<Vec<F>>,
    ) -> Result<RegistersValEvaluationOutputClaims<Vec<F>>, VerifierError> {
        self.relation.derive_opening_points(point, inputs)
    }

    fn derive_output_term(
        &self,
        id: &JoltDerivedId,
        inputs: &RegistersValEvaluationInputClaims<Vec<F>>,
        outputs: &RegistersValEvaluationOutputClaims<Vec<F>>,
        challenges: &NoChallenges<F>,
    ) -> Result<F, VerifierError> {
        self.relation
            .derive_output_term(id, inputs, outputs, challenges)
    }
}

#[derive(SumcheckBatch)]
#[sumcheck_batch(round_encoding = "scheduled_width")]
struct ScheduledWidthSumchecks<F: JoltField> {
    long: VectorMember<F>,
    short: Option<VectorMember<F>>,
}

struct LinearProduct(usize);

impl ProveRounds<F128> for LinearProduct {
    fn num_rounds(&self) -> usize {
        self.0
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        // Summing each remaining factor (1 - x) over the Boolean domain gives one.
        Ok(UnivariatePoly::new(vec![previous_claim, -previous_claim]))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Ok(())
    }
}

#[derive(Default)]
struct CoefficientRecorder {
    clear: ClearSumcheckRecorder<F128>,
    coefficients: Vec<F128>,
}

impl SumcheckRecorder<F128> for CoefficientRecorder {
    type Proof = CompressedSumcheckProof<F128>;

    fn absorb_input_claims<T: Transcript>(&mut self, claims: &[F128], transcript: &mut T) {
        self.clear.absorb_input_claims(claims, transcript);
    }

    fn draw_batching_coefficient<T: FieldTranscript<F128>>(
        &mut self,
        transcript: &mut T,
    ) -> Result<F128, VerificationError> {
        let coefficient = self.clear.draw_batching_coefficient(transcript)?;
        self.coefficients.push(coefficient);
        Ok(coefficient)
    }

    fn absorb_round<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        poly: &UnivariatePoly<F128>,
        degree: usize,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>> {
        self.clear.absorb_round(poly, degree, transcript)
    }

    fn absorb_round_with_encoding<T: FieldTranscript<F128> + ProverTranscript>(
        &mut self,
        poly: &UnivariatePoly<F128>,
        degree: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F128, SumcheckError<F128>> {
        self.clear
            .absorb_round_with_encoding(poly, degree, encoding, transcript)
    }

    fn finish<T: FieldTranscript<F128> + ProverTranscript>(
        self,
        claims: &[F128],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F128, Self::Proof>, SumcheckError<F128>> {
        self.clear.finish(claims, transcript)
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

fn batch() -> ScheduledWidthSumchecks<F128> {
    ScheduledWidthSumchecks {
        long: VectorMember::<F128>::new(2, 1),
        short: Some(VectorMember::new(1, 4)),
    }
}

fn claims() -> (
    ScheduledWidthInputClaims<F128>,
    ScheduledWidthInputPoints<F128>,
    ScheduledWidthOutputClaims<F128>,
) {
    let inputs = ScheduledWidthInputClaims {
        long: RegistersValEvaluationInputClaims {
            registers_val: F128::one(),
        },
        short: Some(RegistersValEvaluationInputClaims {
            registers_val: F128::one(),
        }),
    };
    let input_point = |rounds| {
        let mut registers_val = vec![F128::zero(); REGISTER_ADDRESS_BITS + rounds - 1];
        registers_val.push(F128::one());
        RegistersValEvaluationInputClaims { registers_val }
    };
    let input_points = ScheduledWidthInputPoints {
        long: input_point(2usize),
        short: Some(input_point(1usize)),
    };
    let openings = RegistersValEvaluationOutputClaims {
        rd_inc: F128::one(),
        rd_wa: F128::one(),
    };
    let outputs = ScheduledWidthOutputClaims {
        long: openings.clone(),
        short: Some(openings),
    };

    (inputs, input_points, outputs)
}

/// The scheduled-width reference values cover the proof and every field draw.
#[test]
fn batch_derive_scheduled_width_matches_reference_vector() {
    let batch = batch();
    let (inputs, input_points, outputs) = claims();
    let mut prover = prover_transcript::<Keccak>(&SESSION, &STATEMENT);
    let challenges = batch.draw_challenges(&mut prover).unwrap();
    let mut recorder = CoefficientRecorder::default();
    let (prelude, coefficients) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, &mut prover)
        .unwrap();
    assert_eq!(
        recorder.coefficients,
        [coefficients.long, coefficients.short.unwrap()]
    );
    let proved = prove_batch(
        &prelude,
        &mut [&mut LinearProduct(2), &mut LinearProduct(1)],
        &mut SequentialRounds,
        &mut recorder,
        &mut prover,
    )
    .unwrap();
    let proof = recorder
        .finish(&batch.opening_values(&outputs), &mut prover)
        .unwrap()
        .proof;
    let proof_bytes = bincode::serde::encode_to_vec(&proof, bincode::config::standard()).unwrap();

    assert_eq!(proof.pow_nonces, [0]);
    let proof = SumcheckProof::<_, u64>::from(proof);
    let mut verifier = verifier_transcript::<Keccak>(&SESSION, &STATEMENT, prover.narg_string());
    let verifier_challenges = batch.draw_challenges(&mut verifier).unwrap();
    let output_points = batch
        .verify_clear_with(
            &inputs,
            &input_points,
            &verifier_challenges,
            &outputs,
            |degrees, claimed_sum, transcript| {
                assert_eq!(degrees.round_encoding(), RoundEncoding::ScheduledWidth);
                assert_eq!(degrees.degrees().collect::<Vec<_>>(), [1, 4]);
                proof.verify_compressed_scheduled(degrees, claimed_sum, transcript)
            },
            &mut verifier,
            1,
        )
        .unwrap();
    assert_eq!(
        output_points,
        batch
            .derive_opening_points(&proved.challenges, &input_points)
            .unwrap()
    );

    let draws = [coefficients.long, coefficients.short.unwrap()]
        .into_iter()
        .chain(proved.challenges)
        .map(|value| hex(value.encode().as_ref()))
        .collect::<Vec<_>>();
    assert_eq!(
        hex(&proof_bytes),
        concat!(
            "0201e9b2862b39bce2704934e54a32fbf11e046876725bcabb866c6c8ad3256195226100",
            "000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000100",
        )
    );
    assert_eq!(prover.narg_string(), []);
    assert_eq!(
        draws,
        [
            "a4eeffc334563793a3d53d547ebc2143",
            "4d5c79e80dead5e3eae1d81e4c47d05d",
            "ad74372ba4467b9ce5edfb2c79541081",
            "7514d7fcbca0ad6ffc7f6b032aaca6c2",
        ]
    );
}

#[test]
fn opening_points_reject_wrong_member_point_lengths() {
    let (_, input_points, _) = claims();
    let mut batch = batch();
    let point = [F128::one(); 2];
    for length in 0..=point.len() {
        batch.short.as_mut().unwrap().point_length = Some(length);
        let result = batch.derive_opening_points(&point, &input_points);
        if length == 1 {
            assert!(result.is_ok());
        } else {
            assert!(matches!(
                result,
                Err(VerifierError::StageClaimSumcheckFailed { stage, .. })
                    if stage == "ScheduledWidth"
            ));
        }
    }
}

#[test]
fn clear_callback_rejects_wrong_batch_point_lengths() {
    let batch = batch();
    let (inputs, input_points, outputs) = claims();
    for length in [0, 1, 3, 7, 31] {
        let mut transcript = verifier_transcript::<Keccak>(&SESSION, &STATEMENT, &[]);
        let challenges = batch.draw_challenges(&mut transcript).unwrap();
        let result = batch.verify_clear_with(
            &inputs,
            &input_points,
            &challenges,
            &outputs,
            |_, _, _| {
                Ok(EvaluationClaim::new(
                    vec![F128::zero(); length],
                    F128::zero(),
                ))
            },
            &mut transcript,
            1,
        );
        assert!(matches!(
            result,
            Err(VerifierError::StageClaimSumcheckFailed { stage, .. })
                if stage == "ScheduledWidth"
        ));
    }
}
