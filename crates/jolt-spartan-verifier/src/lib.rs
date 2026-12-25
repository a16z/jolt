//! Clear Spartan for a fixed sparse R1CS, with direct matrix verification.
//!
//! Keys are application-authenticated. This baseline evaluates sparse matrices
//! directly: it does not claim succinct verification in the matrix size or ZK.

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]

mod key;

use jolt_field::JoltField;
use jolt_openings::{OpeningsError, VerifierCommitmentScheme};
use jolt_poly::EqPolynomial;
use jolt_r1cs::ConstraintMatrixEvalError;
use jolt_sumcheck::{BooleanHypercube, CompressedSumcheckProof, SumcheckClaim, SumcheckError};
use jolt_transcript::{CheckedTranscript, Encoding, FieldTranscript, VerificationError};
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use key::SpartanKey;

pub const OUTER_DEGREE: usize = 3;
pub const INNER_DEGREE: usize = 2;

/// Outer sumcheck summand `eq(tau, x) * (Az(x) * Bz(x) - Cz(x))`.
#[inline]
pub fn outer_relation<F: JoltField>(eq: F, a: F, b: F, c: F) -> F {
    eq * (a * b - c)
}

/// Inner sumcheck summand `L(y) * w(y)` for the weighted matrix row `L`.
#[inline]
pub fn inner_relation<F: JoltField>(linear: F, witness: F) -> F {
    linear * witness
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound(
    serialize = "F: Serialize, C: Serialize, O: Serialize",
    deserialize = "C: Deserialize<'de>, O: Deserialize<'de>"
))]
pub struct SpartanProof<F: JoltField, C, O> {
    pub witness_commitment: C,
    pub outer: CompressedSumcheckProof<F>,
    pub outer_evaluations: [F; 3],
    pub inner: CompressedSumcheckProof<F>,
    pub witness_evaluation: F,
    pub opening: O,
}

#[derive(Debug, Error)]
pub enum SpartanError<F: JoltField> {
    #[error("invalid R1CS shape or public/private partition")]
    InvalidShape,
    #[error("public input count does not match the key")]
    PublicInputs,
    #[error("private witness length does not match the key")]
    WitnessLength,
    #[error("R1CS witness is unsatisfied at row {0}")]
    Unsatisfied(usize),
    #[error("Spartan outer final claim failed")]
    OuterClaim,
    #[error("Spartan inner final claim failed")]
    InnerClaim,
    #[error("internal sumcheck proof shape differs from its checked dimensions")]
    InternalShape,
    #[error(transparent)]
    Sumcheck(#[from] SumcheckError<F>),
    #[error(transparent)]
    Matrix(#[from] ConstraintMatrixEvalError),
    #[error(transparent)]
    Opening(#[from] OpeningsError),
    /// The transcript refused a challenge draw: the challenge codec does not
    /// support the request, or its rejection pool ran out.
    #[error("transcript rejected a challenge draw")]
    TranscriptRejected,
}

impl<F: JoltField> From<VerificationError> for SpartanError<F> {
    fn from(_: VerificationError) -> Self {
        Self::TranscriptRejected
    }
}

impl<F: JoltField + Encoding> SpartanKey<F> {
    /// Verify against this authenticated relation and the application's PCS key.
    ///
    /// The application's key policy must fix PCS setup and transcript choices.
    /// Container decoding limits and authentication remain application-owned.
    /// Requires a [`CheckedTranscript`], so
    /// [`ShapeTranscript`](jolt_transcript::ShapeTranscript) is rejected:
    ///
    /// ```compile_fail,E0277
    /// use jolt_field::JoltField;
    /// use jolt_openings::VerifierCommitmentScheme;
    /// use jolt_spartan_verifier::{SpartanKey, SpartanProof};
    /// use jolt_transcript::{
    ///     ChallengeCodec, DuplexSpongeInit, Encoding, ShapeTranscript, UniformBytes,
    /// };
    ///
    /// fn reject<F, PCS, H>(
    ///     key: &SpartanKey<F>,
    ///     public_inputs: &[F],
    ///     proof: &SpartanProof<F, PCS::Output, PCS::Proof>,
    ///     setup: &PCS::VerifierSetup,
    ///     transcript: &mut ShapeTranscript<H>,
    /// ) where
    ///     F: JoltField + Encoding + ChallengeCodec,
    ///     PCS: VerifierCommitmentScheme<Field = F>,
    ///     PCS::Output: Encoding,
    ///     H: DuplexSpongeInit<U = u8> + UniformBytes,
    /// {
    ///     let _ = key.verify::<PCS>(public_inputs, proof, setup, transcript);
    /// }
    /// ```
    pub fn verify<PCS: VerifierCommitmentScheme<Field = F>>(
        &self,
        public_inputs: &[F],
        proof: &SpartanProof<F, PCS::Output, PCS::Proof>,
        pcs_setup: &PCS::VerifierSetup,
        transcript: &mut (impl FieldTranscript<F> + CheckedTranscript),
    ) -> Result<(), SpartanError<F>>
    where
        PCS::Output: Encoding,
    {
        let tau = self.begin(public_inputs, &proof.witness_commitment, transcript)?;
        let outer = proof.outer.verify(
            &SumcheckClaim {
                num_vars: self.row_vars(),
                degree: OUTER_DEGREE,
                claimed_sum: F::zero(),
            },
            BooleanHypercube,
            transcript,
        )?;
        self.check_outer(
            &tau,
            outer.point.as_slice(),
            outer.value,
            proof.outer_evaluations,
        )?;
        let row_weights = EqPolynomial::new(outer.point.as_slice().to_vec()).evaluations();
        let (weights, claim) = self.begin_inner(
            &row_weights,
            public_inputs,
            proof.outer_evaluations,
            transcript,
        )?;
        let inner = proof.inner.verify(
            &SumcheckClaim {
                num_vars: self.witness_vars(),
                degree: INNER_DEGREE,
                claimed_sum: claim,
            },
            BooleanHypercube,
            transcript,
        )?;
        let column_weights = EqPolynomial::new(inner.point.as_slice().to_vec()).evaluations();
        let column_weights = column_weights
            .get(..self.witness_len())
            .ok_or(SpartanError::InternalShape)?;
        let linear = self.matrices().linear_form_bilinear_eval(
            &row_weights,
            column_weights,
            self.public_columns(),
            self.witness_len(),
            weights,
        )?;
        if inner.value != inner_relation(linear, proof.witness_evaluation) {
            return Err(SpartanError::InnerClaim);
        }
        Self::append_witness_evaluation(proof.witness_evaluation, transcript);
        PCS::verify(
            &proof.witness_commitment,
            inner.point.as_slice(),
            proof.witness_evaluation,
            &proof.opening,
            pcs_setup,
            transcript,
        )?;
        Ok(())
    }
}
