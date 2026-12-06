#![expect(
    clippy::panic,
    clippy::unwrap_used,
    reason = "tests may panic on assertion failures"
)]

use jolt_field::{Field, Fr, JoltField, One, Ring, F128, F64};
use jolt_poly::{CompressedPoly, Polynomial, UnivariatePoly};
use jolt_sumcheck::{
    prove_batch, prove_uniskip_clear, round_pow_bits, BatchMember, BatchPrelude, BooleanHypercube,
    CenteredIntegerDomain, ClearProof, ClearSumcheckRecorder, CompressedSumcheckProof,
    DegreeSchedule, EvaluationClaim, MemberDegrees, ProveRounds, ProvedBatch, RoundMessage,
    SequentialRounds, SumcheckClaim, SumcheckDomain, SumcheckDomainSpec, SumcheckError,
    SumcheckProof, SumcheckRecorder, SumcheckVerifier,
};
use jolt_transcript::{
    prover_transcript, Blake2b512, ChallengeCodec, Encoding, FieldTranscript, PrivateChannel,
    ProverState, ProverTranscript, ScriptedTranscript,
};

const LABEL: &[u8] = b"binary-sumcheck";

trait BinaryField: JoltField + Encoding + ChallengeCodec {
    /// The hashing transcript these tests run over this field.
    type HashTranscript: FieldTranscript<Self> + ProverTranscript;

    fn hash_transcript() -> Self::HashTranscript;

    fn sample(seed: u64) -> Self;
}

fn sample_word(seed: u64) -> u64 {
    let mut word = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    word = (word ^ (word >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    word = (word ^ (word >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    word ^ (word >> 31)
}

impl BinaryField for F128 {
    type HashTranscript = ProverState<Blake2b512>;

    fn hash_transcript() -> Self::HashTranscript {
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(LABEL), b"")
    }

    fn sample(seed: u64) -> Self {
        Self::from_raw(
            u128::from(sample_word(seed)) | (u128::from(sample_word(seed.wrapping_add(1))) << 64),
        )
    }
}

// `F64` challenges carry 64 bits, which no supported proof of work lifts to
// the 128-bit target, so a priced transcript rejects every round; the `F64`
// tests check sumcheck algebra, not Fiat-Shamir security.
impl BinaryField for F64 {
    type HashTranscript = ScriptedTranscript<ProverState<Blake2b512>, Self>;

    fn hash_transcript() -> Self::HashTranscript {
        ScriptedTranscript::new(prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(LABEL),
            b"",
        ))
    }

    fn sample(seed: u64) -> Self {
        Self::from_raw(sample_word(seed))
    }
}

#[derive(Clone)]
struct DenseProduct<F> {
    factors: Vec<Vec<F>>,
    rounds: usize,
}

impl<F: BinaryField> DenseProduct<F> {
    fn sampled(rounds: usize, degree: usize, seed: u64) -> Self {
        Self {
            factors: (0..degree)
                .map(|factor| {
                    (0..1 << rounds)
                        .map(|index| F::sample(seed + 37 * factor as u64 + index as u64))
                        .collect()
                })
                .collect(),
            rounds,
        }
    }
}

impl<F: JoltField> DenseProduct<F> {
    fn claimed_sum(&self) -> F {
        (0..self.factors[0].len())
            .map(|index| {
                self.factors
                    .iter()
                    .map(|factor| factor[index])
                    .product::<F>()
            })
            .sum()
    }

    fn evaluate(&self, point: &[F]) -> F {
        self.factors
            .iter()
            .map(|factor| Polynomial::new(factor.clone()).evaluate_and_consume(point))
            .product()
    }

    fn bind(&mut self, challenge: F) {
        for factor in &mut self.factors {
            let half = factor.len() / 2;
            for index in 0..half {
                let low = factor[index];
                let high = factor[index + half];
                factor[index] = low + challenge * (high - low);
            }
            factor.truncate(half);
        }
    }

    fn round_polynomial(&self) -> UnivariatePoly<F> {
        let half = self.factors[0].len() / 2;
        let mut sum = vec![F::zero(); self.factors.len() + 1];
        for index in 0..half {
            let mut product = vec![F::one()];
            for factor in &self.factors {
                let constant = factor[index];
                let linear = factor[index + half] - constant;
                let mut next = vec![F::zero(); product.len() + 1];
                for (power, coefficient) in product.into_iter().enumerate() {
                    next[power] += coefficient * constant;
                    next[power + 1] += coefficient * linear;
                }
                product = next;
            }
            for (coefficient, term) in sum.iter_mut().zip(product) {
                *coefficient += term;
            }
        }
        UnivariatePoly::new(sum)
    }
}

impl<F: JoltField> ProveRounds<F> for DenseProduct<F> {
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        assert_eq!(bind.is_none(), round == 0);
        if let Some(challenge) = bind {
            self.bind(challenge);
        }
        assert_eq!(self.factors[0].len(), 1 << (self.rounds - round));
        assert_eq!(self.claimed_sum(), previous_claim);
        Ok(self.round_polynomial())
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.bind(bind);
        assert!(self.factors.iter().all(|factor| factor.len() == 1));
        Ok(())
    }
}

struct BatchFixture<F: Field> {
    prelude: BatchPrelude<F>,
    proved: ProvedBatch<F>,
    proof: SumcheckProof<F, ()>,
    transcript_state: F,
}

impl<F: JoltField + Encoding> BatchFixture<F> {
    fn prove<T: FieldTranscript<F> + ProverTranscript>(
        original: &[DenseProduct<F>],
        offsets: &[usize],
        max_num_vars: usize,
        max_degree: usize,
        mut transcript: T,
    ) -> Self {
        let mut recorder = ClearSumcheckRecorder::<F>::new();
        let claims: Vec<_> = original.iter().map(DenseProduct::claimed_sum).collect();
        recorder.absorb_input_claims(&claims, &mut transcript);
        let members = original
            .iter()
            .zip(offsets)
            .zip(claims)
            .map(|((member, &offset), input_claim)| BatchMember {
                input_claim,
                coefficient: transcript.challenge().unwrap(),
                rounds: member.rounds,
                offset,
            })
            .collect();
        let prelude =
            BatchPrelude::try_new(members, DegreeSchedule::uniform(max_num_vars, max_degree))
                .unwrap();
        let expected_sum: F = prelude
            .members
            .iter()
            .map(|member| member.coefficient * member.input_claim)
            .sum();
        assert_eq!(prelude.claimed_sum, expected_sum);
        let mut products = original.to_vec();
        let mut members: Vec<&mut dyn ProveRounds<F>> = products
            .iter_mut()
            .map(|member| member as &mut dyn ProveRounds<F>)
            .collect();
        let proved = prove_batch(
            &prelude,
            &mut members,
            &mut SequentialRounds,
            &mut recorder,
            &mut transcript,
        )
        .unwrap();
        let recorded = recorder
            .finish(&proved.member_claims, &mut transcript)
            .unwrap();
        Self {
            prelude,
            proved,
            proof: recorded.proof.into(),
            transcript_state: transcript.challenge().unwrap(),
        }
    }

    fn replay_head<T: FieldTranscript<F>>(&self, transcript: &mut T) {
        for member in &self.prelude.members {
            transcript.append(&member.input_claim);
        }
        for member in &self.prelude.members {
            assert_eq!(transcript.challenge().unwrap(), member.coefficient);
        }
    }

    fn verify<T: FieldTranscript<F>>(&self, mut transcript: T) -> EvaluationClaim<F> {
        self.replay_head(&mut transcript);
        let reduced = self
            .proof
            .verify_compressed_scheduled(
                &self.prelude.degrees,
                self.prelude.claimed_sum,
                &mut transcript,
            )
            .unwrap();
        for claim in &self.proved.member_claims {
            transcript.append(claim);
        }
        assert_eq!(reduced.point.as_slice(), self.proved.challenges);
        assert_eq!(reduced.value, self.proved.final_claim);
        assert_eq!(transcript.challenge().unwrap(), self.transcript_state);
        reduced
    }

    fn check_output_scales(&self, original: &[DenseProduct<F>]) {
        let point = &self.proved.challenges;
        for (index, (member, product)) in self.prelude.members.iter().zip(original).enumerate() {
            let native = product.evaluate(&point[member.offset..member.offset + member.rounds]);
            assert_eq!(
                self.proved.member_claims[index],
                self.prelude.member_output_scale(index, point).unwrap() * native,
            );
        }
        assert_eq!(
            self.proved.final_claim,
            self.prelude
                .members
                .iter()
                .zip(&self.proved.member_claims)
                .map(|(member, &claim)| member.coefficient * claim)
                .sum::<F>()
        );
    }
}

fn single_members<F: BinaryField>() {
    for degree in 1..=3 {
        let products = [DenseProduct::<F>::sampled(4, degree, 11)];
        let script = vec![
            F::one(),
            F::sample(1001),
            F::sample(1002),
            F::sample(1003),
            F::sample(1004),
        ];
        let fixture = BatchFixture::prove(
            &products,
            &[0],
            4,
            degree,
            ScriptedTranscript::with_script(
                prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(LABEL), b""),
                script.clone(),
            ),
        );
        let reduced = fixture.verify(ScriptedTranscript::with_script(
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(LABEL), b""),
            script,
        ));
        assert_eq!(
            fixture.prelude.members[0].input_claim,
            products[0].claimed_sum()
        );
        let expected = products[0].evaluate(reduced.point.as_slice());
        assert_eq!(fixture.proved.member_claims[0], expected);
        assert_eq!(fixture.proved.final_claim, expected);
        assert_eq!(reduced.value, expected);
        fixture.check_output_scales(&products);
    }
}

fn mixed_linear_members<F: BinaryField>() {
    let products = [
        DenseProduct::<F>::sampled(4, 1, 100),
        DenseProduct::<F>::sampled(2, 1, 200),
        DenseProduct::<F>::sampled(2, 1, 300),
        DenseProduct::<F>::sampled(2, 1, 400),
    ];
    let fixture = BatchFixture::prove(&products, &[0, 2, 0, 1], 4, 1, F::hash_transcript());
    let _ = fixture.verify(F::hash_transcript());
    for (member, indices) in [(1, [0, 1, 2, 3]), (2, [0, 4, 8, 12]), (3, [0, 2, 4, 6])] {
        let mut extended = vec![F::zero(); 16];
        for (&value, index) in products[member].factors[0].iter().zip(indices) {
            extended[index] = value;
        }
        assert_eq!(
            fixture.proved.member_claims[member],
            Polynomial::new(extended).evaluate_and_consume(&fixture.proved.challenges),
        );
    }
    fixture.check_output_scales(&products);
}

fn mixed_quadratic_members<F: BinaryField>() {
    let products = [
        DenseProduct::<F>::sampled(4, 2, 100),
        DenseProduct::<F>::sampled(2, 2, 200),
        DenseProduct::<F>::sampled(2, 2, 300),
    ];
    let fixture = BatchFixture::prove(&products, &[0, 2, 1], 4, 2, F::hash_transcript());
    let _ = fixture.verify(F::hash_transcript());
    let r = &fixture.proved.challenges;
    assert_eq!(
        fixture.proved.member_claims[1],
        products[1].evaluate(&r[2..4]) * (F::one() - r[0]) * (F::one() - r[1])
    );
    assert_eq!(
        fixture.proved.member_claims[2],
        products[2].evaluate(&r[1..3]) * (F::one() - r[0]) * (F::one() - r[3])
    );
    fixture.check_output_scales(&products);
}

fn zero_native_claim<F: BinaryField>() {
    let u = F::sample(79);
    assert!(!u.is_zero());
    let products = [
        DenseProduct::<F>::sampled(2, 1, 100),
        DenseProduct {
            factors: vec![vec![u, u]],
            rounds: 1,
        },
    ];
    let fixture = BatchFixture::prove(&products, &[0, 1], 2, 1, F::hash_transcript());
    assert_eq!(fixture.prelude.members[1].input_claim, F::zero());
    assert_eq!(
        fixture.proved.member_claims[1],
        u * (F::one() - fixture.proved.challenges[0])
    );
    assert!(!fixture.proved.member_claims[1].is_zero());
    let _ = fixture.verify(F::hash_transcript());
    fixture.check_output_scales(&products);
}

fn zero_padding_factor<F: BinaryField>() {
    for (offset, challenges) in [(1, [F::one(), F::sample(6)]), (0, [F::sample(6), F::one()])] {
        let products = [DenseProduct::<F>::sampled(1, 2, 200)];
        let script = vec![F::sample(19), challenges[0], challenges[1]];
        let fixture = BatchFixture::prove(
            &products,
            &[offset],
            2,
            2,
            ScriptedTranscript::with_script(
                prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(LABEL), b""),
                script.clone(),
            ),
        );
        assert_eq!(fixture.proved.challenges, challenges);
        assert_eq!(
            fixture.prelude.member_output_scale(0, &challenges).unwrap(),
            F::zero()
        );
        assert_eq!(fixture.proved.member_claims, vec![F::zero()]);
        assert_eq!(fixture.proved.final_claim, F::zero());
        let _ = fixture.verify(ScriptedTranscript::with_script(
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(LABEL), b""),
            script,
        ));
        fixture.check_output_scales(&products);
    }
}

fn rejection<F: BinaryField>() {
    let products = [
        DenseProduct::<F>::sampled(4, 2, 31),
        DenseProduct::<F>::sampled(2, 2, 97),
    ];
    let fixture = BatchFixture::prove(&products, &[0, 1], 4, 2, F::hash_transcript());
    let mut changed_prelude = fixture.prelude.clone();
    changed_prelude.claimed_sum += F::one();
    let mut members = products.clone();
    let mut references: Vec<&mut dyn ProveRounds<F>> = members
        .iter_mut()
        .map(|member| member as &mut dyn ProveRounds<F>)
        .collect();
    let mut transcript = F::hash_transcript();
    fixture.replay_head(&mut transcript);
    assert!(matches!(
        prove_batch(
            &changed_prelude,
            &mut references,
            &mut SequentialRounds,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut transcript
        ),
        Err(SumcheckError::RoundCheckFailed { round: 0, .. }),
    ));

    let mut altered = fixture.proof.clone();
    let SumcheckProof::Clear(ClearProof::Compressed(proof)) = &mut altered else {
        panic!("expected a compressed proof")
    };
    let round = proof.round_polynomials.last_mut().unwrap();
    let mut coefficients = round.coeffs_except_linear_term().to_vec();
    coefficients[0] += F::one();
    *round = CompressedPoly::new(coefficients);
    // The honest nonces were ground against the untampered rounds; regrind so
    // the round loop reaches the final oracle check under test.
    let mut transcript = F::hash_transcript();
    fixture.replay_head(&mut transcript);
    proof.pow_nonces = proof
        .round_polynomials
        .iter()
        .filter_map(|round| {
            transcript.append_private(round.coeffs_except_linear_term());
            let bits = round_pow_bits::<F, F::HashTranscript>(2).unwrap();
            let nonce = transcript.public_grind(bits).unwrap();
            let _ = transcript.challenge().unwrap();
            nonce
        })
        .collect();
    let mut transcript = F::hash_transcript();
    fixture.replay_head(&mut transcript);
    let reduced = altered
        .verify_compressed_scheduled(
            &DegreeSchedule::uniform(4, 2),
            fixture.prelude.claimed_sum,
            &mut transcript,
        )
        .unwrap();
    let expected: F = fixture
        .prelude
        .members
        .iter()
        .zip(&products)
        .enumerate()
        .map(|(index, (member, product))| {
            member.coefficient
                * fixture
                    .prelude
                    .member_output_scale(index, reduced.point.as_slice())
                    .unwrap()
                * product.evaluate(
                    &reduced.point.as_slice()[member.offset..member.offset + member.rounds],
                )
        })
        .sum();
    assert_ne!(reduced.value, expected);

    let mut missing_round = fixture.proof.clone();
    let SumcheckProof::Clear(ClearProof::Compressed(proof)) = &mut missing_round else {
        panic!("expected a compressed proof")
    };
    let _ = proof.round_polynomials.pop().unwrap();
    let mut transcript = F::hash_transcript();
    fixture.replay_head(&mut transcript);
    let mut untouched = F::hash_transcript();
    fixture.replay_head(&mut untouched);
    assert!(matches!(
        missing_round.verify_compressed_scheduled(
            &DegreeSchedule::uniform(4, 2),
            fixture.prelude.claimed_sum,
            &mut transcript
        ),
        Err(SumcheckError::WrongNumberOfRounds {
            expected: 4,
            got: 3
        })
    ));
    assert_eq!(
        transcript.challenge().unwrap(),
        untouched.challenge().unwrap()
    );
}

fn uncompressed<F: BinaryField>() {
    let original = DenseProduct::<F>::sampled(4, 3, 27);
    let input_claim = original.claimed_sum();
    let mut member = original.clone();
    let mut prover = F::hash_transcript();
    let mut previous_claim = input_claim;
    let mut bind = None;
    let mut rounds = Vec::new();
    let mut challenges = Vec::new();
    let mut pow_nonces = Vec::new();
    for round in 0..4 {
        let polynomial = member.prove_round(bind, round, previous_claim).unwrap();
        polynomial.append_to_transcript(&mut prover);
        let bits = round_pow_bits::<F, F::HashTranscript>(3).unwrap();
        pow_nonces.extend(prover.public_grind(bits).unwrap());
        let challenge = prover.challenge().unwrap();
        previous_claim = polynomial.evaluate(challenge);
        bind = Some(challenge);
        challenges.push(challenge);
        rounds.push(polynomial);
    }
    member.finish_rounds(bind.unwrap()).unwrap();
    let mut verifier = F::hash_transcript();
    let reduced = SumcheckVerifier::verify(
        &SumcheckClaim::new(4, 3, input_claim),
        &rounds,
        &pow_nonces,
        BooleanHypercube,
        &mut verifier,
    )
    .unwrap();
    assert_eq!(reduced.point.as_slice(), challenges);
    assert_eq!(reduced.value, original.evaluate(&challenges));
    assert_eq!(reduced.value, previous_claim);
    assert_eq!(prover.challenge().unwrap(), verifier.challenge().unwrap());
}

fn output_scale_errors<F: BinaryField>() {
    let member = BatchMember {
        input_claim: F::sample(17),
        coefficient: F::sample(28),
        rounds: 2,
        offset: 1,
    };
    let prelude =
        BatchPrelude::try_new(vec![member.clone()], DegreeSchedule::uniform(4, 1)).unwrap();
    assert!(matches!(
        prelude.member_output_scale(1, &[F::sample(7); 4]),
        Err(SumcheckError::RoundMemberIndexOutOfRange {
            member: 1,
            members: 1
        })
    ));
    assert!(matches!(
        prelude.member_output_scale(0, &[F::sample(7); 3]),
        Err(SumcheckError::WrongNumberOfRounds {
            expected: 4,
            got: 3
        })
    ));
    let mut invalid = prelude.clone();
    invalid.members[0].offset = 3;
    assert!(matches!(
        invalid.member_output_scale(0, &[F::sample(7); 4]),
        Err(SumcheckError::BatchMemberWindowOutOfRange { member: 0, .. })
    ));
    invalid = prelude.clone();
    invalid.degrees = DegreeSchedule::uniform(1, 2);
    assert!(matches!(
        invalid.member_output_scale(0, &[F::sample(7)]),
        Err(SumcheckError::BatchMemberRoundsOutOfRange { member: 0, .. })
    ));
    invalid = prelude.clone();
    invalid.degrees = DegreeSchedule::uniform(4, 0);
    assert!(matches!(
        invalid.member_output_scale(0, &[F::sample(7); 4]),
        Err(SumcheckError::ZeroBatchDegree {
            max_num_vars: 4,
            round: 0
        })
    ));
    invalid = prelude;
    invalid.degrees = DegreeSchedule::uniform(258, 2);
    assert!(matches!(
        invalid.member_output_scale(0, &[F::sample(7); 258]),
        Err(SumcheckError::BatchPaddingExponentOutOfRange {
            member: 0,
            exponent: 256
        })
    ));
    assert!(matches!(
        BatchPrelude::try_new(vec![member], DegreeSchedule::uniform(258, 1)),
        Err(SumcheckError::BatchPaddingExponentOutOfRange {
            member: 0,
            exponent: 256
        })
    ));
}

fn integer_domains<F: BinaryField>() {
    for (domain_size, degree) in [(3, 2), (4, 127)] {
        let result: Result<Vec<F>, _> =
            CenteredIntegerDomain::new(domain_size).round_sum_coefficients(degree);
        assert!(
            matches!(result, Err(SumcheckError::IntegerDomainNotDistinct { domain_size: size }) if size == domain_size)
        );
    }
    let coefficients: Vec<F> = CenteredIntegerDomain::new(2)
        .round_sum_coefficients(2)
        .unwrap();
    assert_eq!(coefficients, vec![F::zero(), F::one(), F::one()]);
    let invalid: Result<Vec<F>, _> = CenteredIntegerDomain::new(0).round_sum_coefficients(2);
    assert!(matches!(
        invalid,
        Err(SumcheckError::InvalidIntegerDomain { domain_size: 0 })
    ));
    let spec: Result<Vec<F>, _> = SumcheckDomainSpec::centered_integer(3).round_sum_coefficients(2);
    assert!(matches!(
        spec,
        Err(SumcheckError::IntegerDomainNotDistinct { domain_size: 3 })
    ));
    let polynomial = UnivariatePoly::new(vec![F::sample(1), F::sample(2), F::sample(3)]);
    assert!(matches!(
        CenteredIntegerDomain::new(3).check_round_sum(0, F::sample(4), &polynomial),
        Err(SumcheckError::IntegerDomainNotDistinct { domain_size: 3 })
    ));
    let mut transcript = F::hash_transcript();
    let mut untouched = F::hash_transcript();
    assert!(matches!(
        prove_uniskip_clear::<F, _>(polynomial.clone(), F::sample(4), 2, 3, &mut transcript),
        Err(SumcheckError::IntegerDomainNotDistinct { domain_size: 3 })
    ));
    assert!(matches!(
        prove_uniskip_clear::<F, _>(polynomial, F::sample(4), 1, 3, &mut transcript),
        Err(SumcheckError::DegreeBoundExceeded { got: 2, max: 1 })
    ));
    assert_eq!(
        transcript.challenge().unwrap(),
        untouched.challenge().unwrap()
    );
}

macro_rules! binary_tests {
    ($module:ident, $field:ty) => {
        mod $module {
            use super::*;
            #[test]
            fn single_member_degrees_one_through_three() {
                single_members::<$field>();
            }
            #[test]
            fn mixed_lengths_degree_one() {
                mixed_linear_members::<$field>();
            }
            #[test]
            fn mixed_lengths_degree_two() {
                mixed_quadratic_members::<$field>();
            }
            #[test]
            fn zero_native_claim_after_leading_padding() {
                zero_native_claim::<$field>();
            }
            #[test]
            fn zero_padding_factor_in_engine_and_output_scale() {
                zero_padding_factor::<$field>();
            }
            #[test]
            fn incorrect_claim_coefficient_and_round_count() {
                rejection::<$field>();
            }
            #[test]
            fn full_coefficient_rounds() {
                uncompressed::<$field>();
            }
            #[test]
            fn output_scale_rejects_invalid_requests() {
                output_scale_errors::<$field>();
            }
            #[test]
            fn integer_domain_rejection_before_transcript_absorption() {
                integer_domains::<$field>();
            }
        }
    };
}

binary_tests!(f128, F128);
binary_tests!(f64, F64);

#[test]
fn scheduled_pow_skips_zero_difficulty_round() {
    let schedule = DegreeSchedule::batched::<F128>(
        3,
        [MemberDegrees {
            offset: 0,
            degree: 4,
            round_degrees: vec![2, 1, 4],
        }],
    )
    .unwrap();
    let mut proof = CompressedSumcheckProof {
        round_polynomials: [2, 1, 4]
            .into_iter()
            .map(|width| CompressedPoly::new((1..=width).map(F128::sample).collect()))
            .collect(),
        pow_nonces: Vec::new(),
    };
    let mut prover = F128::hash_transcript();
    let mut challenges: Vec<F128> = Vec::new();
    for (round, bits) in proof.round_polynomials.iter().zip([1, 0, 2]) {
        prover.append_private(round.coeffs_except_linear_term());
        proof.pow_nonces.extend(prover.public_grind(bits).unwrap());
        challenges.push(prover.challenge().unwrap());
    }
    assert_eq!(proof.pow_nonces.len(), 2);

    let verify = |proof: &CompressedSumcheckProof<F128>, transcript: &mut _| {
        SumcheckVerifier::verify_compressed_scheduled(
            F128::one(),
            &schedule,
            proof,
            BooleanHypercube,
            transcript,
        )
    };
    let reduced = verify(&proof, &mut F128::hash_transcript()).unwrap();
    assert_eq!(reduced.point.as_slice(), challenges);

    let mut wrong_second = proof.clone();
    wrong_second.pow_nonces[1] = u64::MAX;
    assert!(matches!(
        verify(&wrong_second, &mut F128::hash_transcript()),
        Err(SumcheckError::ProofOfWorkRejected { round: 2 })
    ));

    let untouched: F128 = F128::hash_transcript().challenge().unwrap();
    let missing = proof.pow_nonces[..1].to_vec();
    let extra = [proof.pow_nonces.as_slice(), &[0]].concat();
    for nonces in [missing, extra] {
        let len = nonces.len();
        proof.pow_nonces = nonces;
        let mut transcript = F128::hash_transcript();
        assert!(matches!(
            verify(&proof, &mut transcript),
            Err(SumcheckError::WrongNumberOfPowNonces { expected: 2, got }) if got == len
        ));
        let challenge: F128 = transcript.challenge().unwrap();
        assert_eq!(challenge, untouched);
    }
}

#[test]
fn odd_characteristic_output_scales_are_one() {
    let members = [2, 0]
        .into_iter()
        .map(|offset| BatchMember {
            input_claim: Fr::from_u64(11),
            coefficient: Fr::from_u64(7),
            rounds: 2,
            offset,
        })
        .collect();
    let prelude = BatchPrelude::try_new(members, DegreeSchedule::uniform(4, 1)).unwrap();
    for member in 0..2 {
        assert_eq!(
            prelude
                .member_output_scale(
                    member,
                    &[Fr::from_u64(3), Fr::one(), Fr::from_u64(5), Fr::from_u64(7)]
                )
                .unwrap(),
            Fr::one()
        );
    }
}
