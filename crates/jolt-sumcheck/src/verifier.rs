use std::slice::Iter;

use jolt_field::Field;
use jolt_poly::{eval_round_wire, CompressedPoly, WireFormat};
use jolt_transcript::{require_no_pow, Encoding, FieldTranscript};

use crate::claim::{EvaluationClaim, SumcheckClaim, SumcheckStatement};
use crate::committed::{
    CommittedRound, CommittedSumcheckConsistency, CommittedSumcheckProof, VerifiedCommittedRound,
};
use crate::domain::{BooleanHypercube, SumcheckDomain};
use crate::error::SumcheckError;
use crate::pow::RoundNonces;
use crate::proof::CompressedSumcheckProof;
use crate::round_proof::{ClearRound, RoundEncoding, RoundMessage};
use crate::schedule::DegreeSchedule;

pub struct SumcheckVerifier;

/// Lends compressed coefficients already stored in a proof or a borrowed view
/// of it, so verification can check their widths without copying field values.
pub trait CompressedRoundSource<F: Field> {
    /// Yields the actual coefficient slices in round order for shape
    /// validation and transcript replay.
    fn rounds<'a>(&'a self) -> impl ExactSizeIterator<Item = &'a [F]>
    where
        F: 'a;
}

impl<F: Field> CompressedRoundSource<F> for Iter<'_, CompressedPoly<F>> {
    fn rounds<'a>(&'a self) -> impl ExactSizeIterator<Item = &'a [F]>
    where
        F: 'a,
    {
        self.clone().map(CompressedPoly::coeffs_except_linear_term)
    }
}

impl SumcheckVerifier {
    /// Verifies a sumcheck proof.
    ///
    /// For each round $i = 0, \ldots, n-1$:
    /// 1. The degree bound is enforced against `claim.degree`.
    /// 2. The round sum is checked against the running sum in `domain`.
    /// 3. The round message is absorbed into the transcript.
    /// 4. The round's proof-of-work nonce from `pow_nonces` is checked
    ///    (one per round when the difficulty for `claim.degree` is positive,
    ///    none otherwise).
    /// 5. A challenge $r_i$ is squeezed from the transcript.
    /// 6. The running sum is updated to the round polynomial at $r_i$.
    ///
    /// On success, returns an [`EvaluationClaim`] `{ point: r, value: v }`
    /// where `v` is the final evaluation and `r = (r_1, ..., r_n)` is the
    /// challenge vector.
    ///
    /// # Errors
    ///
    /// Returns [`SumcheckError`] if any round check fails, a degree bound
    /// is exceeded, a proof-of-work nonce is missing or wrong, or the proof
    /// has the wrong number of rounds or nonces.
    ///
    /// # Soundness
    ///
    /// When `claim.num_vars == 0`, this function performs no transcript
    /// interaction and no checks: it returns
    /// `EvaluationClaim { point: Point::default(), value: claim.claimed_sum }`.
    /// Sumcheck trivially reduces to a single oracle query at that point,
    /// so the caller MUST verify `claim.claimed_sum` against the
    /// commitment/oracle layer to retain soundness.
    #[tracing::instrument(skip_all, name = "SumcheckVerifier::verify")]
    pub fn verify<F, T, R, D>(
        claim: &SumcheckClaim<F>,
        round_proofs: &[R],
        pow_nonces: &[u64],
        domain: D,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        R: ClearRound<F>,
        D: SumcheckDomain<F>,
    {
        if round_proofs.len() != claim.num_vars {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: claim.num_vars,
                got: round_proofs.len(),
            });
        }
        let pow = RoundNonces::new::<F, T>(claim.degree, claim.num_vars, pow_nonces)?;

        let mut running_sum = claim.claimed_sum;
        let mut challenges = Vec::with_capacity(claim.num_vars);

        for (round, round_proof) in round_proofs.iter().enumerate() {
            if round_proof.degree() > claim.degree {
                return Err(SumcheckError::DegreeBoundExceeded {
                    got: round_proof.degree(),
                    max: claim.degree,
                });
            }
            domain.check_round_sum(round, running_sum, round_proof)?;
            round_proof.append_to_transcript(transcript);
            pow.check(round, transcript)?;
            let r: F = transcript.challenge()?;
            running_sum = round_proof.evaluate(r);
            challenges.push(r);
        }

        Ok(EvaluationClaim::new(challenges, running_sum))
    }

    #[tracing::instrument(skip_all, name = "SumcheckVerifier::verify_compressed")]
    pub fn verify_compressed<F, T>(
        claim: &SumcheckClaim<F>,
        proof: &CompressedSumcheckProof<F>,
        domain: BooleanHypercube,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field + Encoding,
        T: FieldTranscript<F>,
    {
        let BooleanHypercube = domain;
        Self::check_round_count(claim.num_vars, proof.round_polynomials.len())?;
        let pow = RoundNonces::new::<F, T>(claim.degree, claim.num_vars, &proof.pow_nonces)?;
        Self::reduce_compressed(
            claim.claimed_sum,
            std::iter::repeat_n(claim.degree, claim.num_vars),
            proof
                .round_polynomials
                .iter()
                .map(CompressedPoly::coeffs_except_linear_term),
            pow,
            RoundEncoding::CountPrefixed,
            transcript,
        )
    }

    /// Verifies compressed Boolean-hypercube rounds using the public degree
    /// schedule for the width checks and proof-of-work pricing. For a uniform
    /// count-prefixed schedule, the prover can choose each width up to the bound.
    /// Non-uniform schedules and the scheduled-width encoding require exactly
    /// the scheduled widths. The latter omits the coefficient count from each
    /// transcript absorb.
    ///
    /// Convert raw bounds with [`DegreeSchedule::into_compressed_widths`]
    /// before calling this method. A zero bound in a nonempty schedule returns
    /// [`SumcheckError::ZeroBatchDegree`]. A one-coefficient clear round still
    /// reconstructs the omitted linear term from the running sum.
    ///
    /// The caller must check the returned [`EvaluationClaim`] against the
    /// polynomial oracle, even for an empty batch. See
    /// [`crate::BatchPrelude::member_output_scale`] for the batched oracle.
    pub fn verify_compressed_scheduled<F, T>(
        claimed_sum: F,
        degrees: &DegreeSchedule,
        proof: &CompressedSumcheckProof<F>,
        domain: BooleanHypercube,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field + Encoding,
        T: FieldTranscript<F>,
    {
        let BooleanHypercube = domain;
        Self::verify_compressed_schedule(
            claimed_sum,
            degrees,
            proof
                .round_polynomials
                .iter()
                .map(CompressedPoly::coeffs_except_linear_term),
            &proof.pow_nonces,
            transcript,
        )
    }

    /// Checks the round count, coefficient widths and nonce count of a
    /// compressed proof before the caller starts transcript replay.
    pub fn validate_compressed_scheduled<F, T>(
        degrees: &DegreeSchedule,
        proof: &CompressedSumcheckProof<F>,
    ) -> Result<(), SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
    {
        Self::compressed_nonces::<F, T>(
            degrees,
            proof.round_polynomials.iter().rounds(),
            &proof.pow_nonces,
            true,
        )
        .map(|_| ())
    }

    /// Verifies compressed rounds over the Boolean hypercube directly from
    /// borrowed coefficient slices. With scheduled widths, every coefficient
    /// width and the nonce count must match before the first transcript write.
    /// The caller must discharge the returned evaluation against its oracle.
    pub fn verify_compressed_scheduled_borrowed<F, T>(
        claimed_sum: F,
        degrees: &DegreeSchedule,
        source: impl CompressedRoundSource<F>,
        pow_nonces: &[u64],
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field + Encoding,
        T: FieldTranscript<F>,
    {
        let mut rounds = source.rounds();
        let expected = degrees.num_rounds();
        Self::check_round_count(expected, rounds.len())?;
        let mut coefficients = Vec::new();
        coefficients
            .try_reserve_exact(expected)
            .map_err(|_| SumcheckError::ScheduleAllocationFailed { rounds: expected })?;
        coefficients.extend(rounds.by_ref().take(expected));
        if rounds.next().is_some() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected,
                got: expected.saturating_add(1),
            });
        }
        Self::verify_compressed_schedule(
            claimed_sum,
            degrees,
            coefficients.iter().copied(),
            pow_nonces,
            transcript,
        )
    }

    fn verify_compressed_schedule<'a, F, T>(
        claimed_sum: F,
        degrees: &DegreeSchedule,
        rounds: impl ExactSizeIterator<Item = &'a [F]> + Clone,
        pow_nonces: &[u64],
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field + Encoding + 'a,
        T: FieldTranscript<F>,
    {
        let pow = Self::compressed_nonces::<F, T>(degrees, rounds.clone(), pow_nonces, false)?;
        Self::reduce_compressed(
            claimed_sum,
            degrees.degrees(),
            rounds,
            pow,
            degrees.round_encoding(),
            transcript,
        )
    }

    fn compressed_nonces<'a, 'n, F, T>(
        degrees: &DegreeSchedule,
        rounds: impl ExactSizeIterator<Item = &'a [F]>,
        nonces: &'n [u64],
        preflight_variable_widths: bool,
    ) -> Result<RoundNonces<'n>, SumcheckError<F>>
    where
        F: Field + 'a,
        T: FieldTranscript<F>,
    {
        degrees.validate()?;
        degrees.validate_compressed_widths()?;
        Self::check_round_count(degrees.num_rounds(), rounds.len())?;
        let exact =
            !degrees.is_uniform() || degrees.round_encoding() == RoundEncoding::ScheduledWidth;
        if preflight_variable_widths || exact {
            for (round, (coefficients, degree)) in rounds.zip(degrees.degrees()).enumerate() {
                let got = coefficients.len();
                Self::check_compressed_width(round, got, degree)?;
                if exact && got != degree {
                    return Err(SumcheckError::WrongRoundWidth {
                        round,
                        expected: degree,
                        got,
                    });
                }
            }
        }
        if degrees.is_uniform() {
            RoundNonces::new::<F, T>(degrees.max_degree(), degrees.num_rounds(), nonces)
        } else {
            RoundNonces::scheduled::<F, T>(degrees, nonces)
        }
    }

    fn check_round_count<F: Field>(expected: usize, got: usize) -> Result<(), SumcheckError<F>> {
        if expected != got {
            return Err(SumcheckError::WrongNumberOfRounds { expected, got });
        }
        Ok(())
    }

    fn check_compressed_width<F: Field>(
        round: usize,
        got: usize,
        max: usize,
    ) -> Result<(), SumcheckError<F>> {
        if got > max {
            return Err(SumcheckError::DegreeBoundExceeded { got, max });
        }
        if got == 0 {
            return Err(SumcheckError::CompressedPolynomialTooShort { round, got });
        }
        Ok(())
    }

    fn reduce_compressed<'a, F, T>(
        mut running_sum: F,
        degrees: impl Iterator<Item = usize>,
        rounds: impl ExactSizeIterator<Item = &'a [F]>,
        pow: RoundNonces<'_>,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Field + Encoding + 'a,
        T: FieldTranscript<F>,
    {
        let mut challenges = Vec::new();
        challenges.try_reserve_exact(rounds.len()).map_err(|_| {
            SumcheckError::ScheduleAllocationFailed {
                rounds: rounds.len(),
            }
        })?;
        for (round, (coeffs, degree)) in rounds.zip(degrees).enumerate() {
            Self::check_compressed_width(round, coeffs.len(), degree)?;

            encoding.absorb_compressed_round(transcript, coeffs);
            pow.check(round, transcript)?;
            let r: F = transcript.challenge()?;
            running_sum = eval_round_wire(WireFormat::Compressed, coeffs, running_sum, r);
            challenges.push(r);
        }

        Ok(EvaluationClaim::new(challenges, running_sum))
    }

    /// Checks committed sumcheck rounds and returns the transcript-derived data.
    #[tracing::instrument(
        skip_all,
        name = "SumcheckVerifier::verify_committed_round_consistency"
    )]
    pub fn verify_committed_round_consistency<F, T, C>(
        statement: SumcheckStatement,
        round_proofs: &[CommittedRound<C>],
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        Self::check_round_count(statement.num_vars, round_proofs.len())?;
        Self::verify_committed_rounds(
            std::iter::repeat_n(statement.degree, statement.num_vars),
            round_proofs,
            transcript,
        )
    }

    /// Checks committed rounds against their public per-round degree bounds
    /// and derives their challenges. The transcript must support committed
    /// proofs without proof-of-work nonces.
    ///
    /// The caller must verify the hidden-scalar relations after checking public
    /// consistency. See [`crate::SumcheckProof::verify_committed_consistency`].
    pub fn verify_committed_round_consistency_scheduled<F, T, C>(
        degrees: &DegreeSchedule,
        round_proofs: &[CommittedRound<C>],
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        degrees.validate()?;
        Self::check_round_count(degrees.num_rounds(), round_proofs.len())?;
        Self::verify_committed_rounds(degrees.degrees(), round_proofs, transcript)
    }

    fn verify_committed_rounds<F, T, C>(
        degrees: impl Iterator<Item = usize>,
        round_proofs: &[CommittedRound<C>],
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        // Committed proofs carry no proof-of-work nonces.
        require_no_pow(T::challenge_set()).map_err(|_| SumcheckError::NeedsProofOfWork)?;

        let mut rounds = Vec::with_capacity(round_proofs.len());
        for (round_proof, degree) in round_proofs.iter().zip(degrees) {
            if round_proof.degree() > degree {
                return Err(SumcheckError::DegreeBoundExceeded {
                    got: round_proof.degree(),
                    max: degree,
                });
            }

            round_proof.append_to_transcript(transcript);
            rounds.push(VerifiedCommittedRound {
                commitment: round_proof.commitment.clone(),
                degree: round_proof.degree,
                challenge: transcript.challenge()?,
            });
        }

        Ok(CommittedSumcheckConsistency { rounds })
    }
}

impl<F> CompressedSumcheckProof<F>
where
    F: Field + Encoding,
{
    pub fn verify<T>(
        &self,
        claim: &SumcheckClaim<F>,
        domain: BooleanHypercube,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        T: FieldTranscript<F>,
    {
        SumcheckVerifier::verify_compressed(claim, self, domain, transcript)
    }
}

impl<C> CommittedSumcheckProof<C> {
    /// Checks committed-proof consistency through the Fiat-Shamir transcript.
    ///
    /// This checks the round count and degree bounds, derives the round
    /// challenges, and absorbs the committed output claims
    /// after the round transcript.
    pub fn verify_committed_consistency<F, T>(
        &self,
        statement: SumcheckStatement,
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        self.verify_consistency(transcript, |rounds, transcript| {
            SumcheckVerifier::verify_committed_round_consistency(statement, rounds, transcript)
        })
    }

    pub(crate) fn verify_committed_consistency_scheduled<F, T>(
        &self,
        degrees: &DegreeSchedule,
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        self.verify_consistency(transcript, |rounds, transcript| {
            SumcheckVerifier::verify_committed_round_consistency_scheduled(
                degrees, rounds, transcript,
            )
        })
    }

    fn verify_consistency<F, T>(
        &self,
        transcript: &mut T,
        verify_rounds: impl FnOnce(
            &[CommittedRound<C>],
            &mut T,
        )
            -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        F: Field,
        T: FieldTranscript<F>,
        C: Encoding,
    {
        let consistency = verify_rounds(&self.rounds, transcript)?;
        transcript.append(&self.output_claims);
        Ok(consistency)
    }
}
