use crate::{
    claim::{EvaluationClaim, SumcheckClaim, SumcheckStatement},
    committed::{CommittedSumcheckConsistency, CommittedSumcheckProof},
    domain::{BooleanHypercube, SumcheckDomain},
    error::SumcheckError,
    schedule::DegreeSchedule,
    verifier::SumcheckVerifier,
};
use jolt_field::Field;
use jolt_poly::{CompressedPoly, UnivariatePoly};
use jolt_transcript::{Encoding, FieldTranscript};
use serde::{Deserialize, Serialize};

/// A sumcheck proof consisting of one univariate round polynomial per variable.
///
/// In round $i$ the prover sends a univariate polynomial $s_i(X)$ of degree
/// at most $d$ (the claim's degree bound). The verifier checks that
/// $s_i(0) + s_i(1)$ equals the running sum, then sets the next challenge
/// $r_i$ and updates the running sum to $s_i(r_i)$.
///
/// The proof is complete when all $n$ round polynomials have been sent;
/// the verifier is left with a single evaluation claim at the point
/// $(r_1, \ldots, r_n)$.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: Deserialize<'de>"))]
pub struct ClearSumcheckProof<F: Field> {
    /// Round polynomials $s_1, \ldots, s_n$ in the order they were generated.
    pub round_polynomials: Vec<UnivariatePoly<F>>,
    /// One proof-of-work nonce per round, ground after the round polynomial
    /// and before its challenge; empty when the round difficulty is zero.
    pub pow_nonces: Vec<u64>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: Deserialize<'de>"))]
pub struct CompressedSumcheckProof<F: Field> {
    /// Boolean-hypercube round polynomials with the linear coefficient omitted.
    pub round_polynomials: Vec<CompressedPoly<F>>,
    /// One proof-of-work nonce per round with positive difficulty, in round order.
    pub pow_nonces: Vec<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(serialize = "F: Serialize", deserialize = "F: Deserialize<'de>"))]
pub enum ClearProof<F: Field> {
    Full(ClearSumcheckProof<F>),
    Compressed(CompressedSumcheckProof<F>),
}

impl<F: Field> Default for ClearProof<F> {
    fn default() -> Self {
        Self::Full(ClearSumcheckProof::default())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize, C: Serialize",
    deserialize = "F: Deserialize<'de>, C: Deserialize<'de>"
))]
pub enum SumcheckProof<F: Field, C> {
    Clear(ClearProof<F>),
    Committed(CommittedSumcheckProof<C>),
}

impl<F: Field, C> From<ClearSumcheckProof<F>> for SumcheckProof<F, C> {
    fn from(proof: ClearSumcheckProof<F>) -> Self {
        Self::Clear(ClearProof::Full(proof))
    }
}

impl<F: Field, C> From<CompressedSumcheckProof<F>> for SumcheckProof<F, C> {
    fn from(proof: CompressedSumcheckProof<F>) -> Self {
        Self::Clear(ClearProof::Compressed(proof))
    }
}

impl<F: Field, C> SumcheckProof<F, C> {
    pub fn is_committed(&self) -> bool {
        matches!(self, Self::Committed(_))
    }

    pub fn is_clear(&self) -> bool {
        matches!(self, Self::Clear(_))
    }

    pub fn as_clear(&self) -> Option<&ClearProof<F>> {
        match self {
            Self::Clear(proof) => Some(proof),
            Self::Committed(_) => None,
        }
    }

    pub fn as_committed(&self) -> Option<&CommittedSumcheckProof<C>> {
        match self {
            Self::Clear(_) => None,
            Self::Committed(proof) => Some(proof),
        }
    }

    /// Verifies a full-round clear sumcheck proof over `domain`.
    pub fn verify<T, D>(
        &self,
        claim: &SumcheckClaim<F>,
        domain: D,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Encoding,
        T: FieldTranscript<F>,
        D: SumcheckDomain<F>,
    {
        match self {
            Self::Clear(ClearProof::Full(proof)) => SumcheckVerifier::verify(
                claim,
                &proof.round_polynomials,
                &proof.pow_nonces,
                domain,
                transcript,
            ),
            Self::Clear(ClearProof::Compressed(_)) => Err(SumcheckError::WrongProofEncoding {
                expected: "full clear",
                got: "compressed clear",
            }),
            Self::Committed(_) => Err(SumcheckError::WrongProofEncoding {
                expected: "full clear",
                got: "committed",
            }),
        }
    }

    /// Verifies a compressed clear Boolean-hypercube sumcheck proof against a
    /// combined claim given as plain `(num_vars, degree, claimed_sum)`.
    ///
    /// Takes the claim dimensions directly rather than a [`SumcheckClaim`] so a
    /// batched-verify driver that has already reduced its instances to one combined
    /// claim can call it without constructing a claim value.
    pub fn verify_compressed_boolean<T>(
        &self,
        num_vars: usize,
        degree: usize,
        claimed_sum: F,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Encoding,
        T: FieldTranscript<F>,
    {
        match self {
            Self::Clear(ClearProof::Compressed(proof)) => SumcheckVerifier::verify_compressed(
                &SumcheckClaim::new(num_vars, degree, claimed_sum),
                proof,
                BooleanHypercube,
                transcript,
            ),
            Self::Clear(ClearProof::Full(_)) => Err(SumcheckError::WrongProofEncoding {
                expected: "compressed clear",
                got: "full clear",
            }),
            Self::Committed(_) => Err(SumcheckError::WrongProofEncoding {
                expected: "compressed clear",
                got: "committed",
            }),
        }
    }

    /// Verifies a compressed Boolean-hypercube proof using the public
    /// per-round degree bounds for the batch and its combined claim.
    ///
    /// The caller must check the returned [`EvaluationClaim`] against the
    /// polynomial oracle, even for an empty batch. See
    /// [`crate::BatchPrelude::member_output_scale`] for the batched oracle.
    pub fn verify_compressed_scheduled<T>(
        &self,
        degrees: &DegreeSchedule,
        claimed_sum: F,
        transcript: &mut T,
    ) -> Result<EvaluationClaim<F>, SumcheckError<F>>
    where
        F: Encoding,
        T: FieldTranscript<F>,
    {
        match self {
            Self::Clear(ClearProof::Compressed(proof)) => {
                SumcheckVerifier::verify_compressed_scheduled(
                    claimed_sum,
                    degrees,
                    proof,
                    BooleanHypercube,
                    transcript,
                )
            }
            Self::Clear(ClearProof::Full(_)) => Err(SumcheckError::WrongProofEncoding {
                expected: "compressed clear",
                got: "full clear",
            }),
            Self::Committed(_) => Err(SumcheckError::WrongProofEncoding {
                expected: "compressed clear",
                got: "committed",
            }),
        }
    }

    /// Checks public consistency for a committed sumcheck proof.
    ///
    /// This path intentionally takes only a [`SumcheckStatement`]. Committed
    /// proofs do not reveal the scalar claim, so claim relations are deferred
    /// to the BlindFold verifier rather than represented with placeholder
    /// values.
    pub fn verify_committed_consistency<T>(
        &self,
        statement: SumcheckStatement,
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        match self {
            Self::Committed(proof) => proof.verify_committed_consistency(statement, transcript),
            Self::Clear(ClearProof::Full(_)) => Err(SumcheckError::WrongProofEncoding {
                expected: "committed",
                got: "full clear",
            }),
            Self::Clear(ClearProof::Compressed(_)) => Err(SumcheckError::WrongProofEncoding {
                expected: "committed",
                got: "compressed clear",
            }),
        }
    }

    /// Checks public consistency for a committed proof using the batch's
    /// per-round degree bounds, then absorbs the committed output claims.
    ///
    /// The caller must verify the hidden-scalar relations afterward. See
    /// [`Self::verify_committed_consistency`].
    pub fn verify_committed_consistency_scheduled<T>(
        &self,
        degrees: &DegreeSchedule,
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        let proof = match self {
            Self::Committed(proof) => proof,
            Self::Clear(ClearProof::Full(_)) => {
                return Err(SumcheckError::WrongProofEncoding {
                    expected: "committed",
                    got: "full clear",
                })
            }
            Self::Clear(ClearProof::Compressed(_)) => {
                return Err(SumcheckError::WrongProofEncoding {
                    expected: "committed",
                    got: "compressed clear",
                })
            }
        };
        let consistency = SumcheckVerifier::verify_committed_round_consistency_scheduled(
            degrees,
            &proof.rounds,
            transcript,
        )?;
        transcript.append(&proof.output_claims);
        Ok(consistency)
    }

    /// [`verify_committed_consistency`](Self::verify_committed_consistency) taking the
    /// combined statement as plain `(num_vars, degree)`, for a batched-verify driver
    /// that computes those dimensions itself rather than building a
    /// [`SumcheckStatement`].
    pub fn verify_committed_consistency_dims<T>(
        &self,
        num_vars: usize,
        degree: usize,
        transcript: &mut T,
    ) -> Result<CommittedSumcheckConsistency<F, C>, SumcheckError<F>>
    where
        T: FieldTranscript<F>,
        C: Clone + Encoding,
    {
        self.verify_committed_consistency(SumcheckStatement::new(num_vars, degree), transcript)
    }
}
