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
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    prove_batch, ClearSumcheckRecorder, ProveRounds, SequentialRounds, SumcheckError,
    SumcheckProof, SumcheckRecorder,
};
use jolt_transcript::{protocol_tag, prover_transcript, verifier_transcript, Encoding, Keccak};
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
}

impl<F: JoltField> VectorMember<F> {
    fn new(rounds: usize, degree: usize) -> Self {
        Self {
            relation: RegistersValEvaluation::new(TraceDimensions::new(rounds)),
            degree,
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
struct CountPrefixedSumchecks<F: JoltField> {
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

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut out, byte| {
        write!(out, "{byte:02x}").unwrap();
        out
    })
}

#[test]
fn batch_derive_count_prefixed_matches_base_vector() {
    let batch = CountPrefixedSumchecks {
        long: VectorMember::<F128>::new(2, 1),
        short: Some(VectorMember::new(1, 4)),
    };
    let inputs = CountPrefixedInputClaims {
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
    let input_points = CountPrefixedInputPoints {
        long: input_point(2usize),
        short: Some(input_point(1usize)),
    };
    let openings = RegistersValEvaluationOutputClaims {
        rd_inc: F128::one(),
        rd_wa: F128::one(),
    };
    let outputs = CountPrefixedOutputClaims {
        long: openings.clone(),
        short: Some(openings),
    };

    let mut prover = prover_transcript::<Keccak>(&SESSION, &STATEMENT);
    let challenges = batch.draw_challenges(&mut prover).unwrap();
    let mut recorder = ClearSumcheckRecorder::new();
    let (prelude, coefficients) = batch
        .begin_batch(&inputs, &challenges, &mut recorder, &mut prover)
        .unwrap();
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

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, &STATEMENT, prover.narg_string());
    let verifier_challenges = batch.draw_challenges(&mut verifier).unwrap();
    let output_points = batch
        .verify_clear(
            &inputs,
            &input_points,
            &verifier_challenges,
            &outputs,
            &SumcheckProof::<_, u64>::from(proof),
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
            "0201e9b2862b39bce2704934e54a32fbf11e046f2a871c2495502fa020c7da9548f7b100",
            "000000000000000000000000000000000000000000000000000000000000000000000000",
            "00000000000000000000000104",
        )
    );
    assert!(prover.narg_string().is_empty());
    assert_eq!(
        draws,
        [
            "a4eeffc334563793a3d53d547ebc2143",
            "4d5c79e80dead5e3eae1d81e4c47d05d",
            "6ef9cd7697c94c49523f824e26000961",
            "2670534042493f6fded5d266e97f4672",
        ]
    );
}
