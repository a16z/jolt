//! The clear/ZK recording seam for sumcheck proving.
//!
//! A batched sumcheck's round loop is identical in clear and ZK mode; only the
//! per-round recording differs (cleartext round polynomials vs. Pedersen
//! commitments) and whether input/output claims are appended to the transcript
//! in the clear. [`SumcheckRecorder`] captures exactly that difference so the
//! engine and the generated per-stage drivers are written once, generic over
//! the recorder. Whether transcript bytes are written is decided by the
//! recorder **type** — there is no runtime mode boolean to drift.
//!
//! The generated `begin_batch` drivers (`#[derive(SumcheckBatch)]` in
//! `jolt-verifier`) absorb the input claims and draw the batching coefficients
//! through the recorder.
//! the prove-side round loop calls `absorb_round_with_encoding` per round and
//! `finish` once.
//! The clear verifier also runs `begin_batch` (with [`ClearSumcheckRecorder`])
//! so the two sides share the head's Fiat-Shamir sequence structurally.
//! Without the `prover` feature only that head remains: `absorb_round_with_encoding`,
//! `finish` and the committed recorder belong to the prover.

#[cfg(all(feature = "committed", feature = "prover"))]
use jolt_crypto::VectorCommitment;
use jolt_field::Field;
#[cfg(all(feature = "committed", feature = "prover"))]
use jolt_field::JoltField;
use jolt_poly::CompressedPoly;
#[cfg(feature = "prover")]
use jolt_poly::{UnivariatePoly, UnivariatePolynomial};
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{Encoding, FieldTranscript, PrivateChannel, Transcript, VerificationError};
#[cfg(all(feature = "committed", feature = "prover"))]
use rand_core::RngCore;

#[cfg(all(feature = "committed", feature = "prover"))]
use crate::committed::CommittedSumcheckBuilder;
use crate::committed::CommittedSumcheckWitness;
#[cfg(feature = "prover")]
use crate::error::SumcheckError;
#[cfg(feature = "prover")]
use crate::pow::{grind_round, round_pow_bits};
use crate::proof::CompressedSumcheckProof;
#[cfg(all(feature = "committed", feature = "prover"))]
use crate::proof::SumcheckProof;
#[cfg(feature = "prover")]
use crate::round_proof::RoundEncoding;
#[cfg(feature = "prover")]
use crate::schedule::DegreeSchedule;

/// Records one sumcheck's proof material, abstracting over clear vs. committed
/// (ZK) recording: `absorb_input_claims` once (from `begin_batch`),
/// `absorb_round_with_encoding` per round (grinding a clear round's proof of work and
/// returning the Fiat-Shamir challenge), then
/// `finish` with the flattened output-claim values.
pub trait SumcheckRecorder<F: Field> {
    /// The proof encoding produced by this recorder.
    type Proof;

    /// Whether rounds use compressed clear widths, including the minimum
    /// width of one and exact widths for non-uniform schedules. Committed
    /// proofs carry the degree of the polynomial actually committed.
    const PAD_SCHEDULED_ROUNDS: bool = true;

    /// Absorb the batch's per-member input claims (present members, in
    /// declaration order). Clear: each absorbed as its own private message
    /// ([`PrivateChannel::append_private`]) in that order. An input claim is
    /// not always derivable from earlier absorbs: stage 4's RAM value check
    /// subtracts advice and program-image openings that stage 4 itself
    /// outputs, so the claim must be bound before the batch's rounds.
    /// Committed: no-op — the claims' commitments were already absorbed by the
    /// stage that produced them, so the transcript never sees the scalars.
    fn absorb_input_claims<T: Transcript>(&mut self, input_claims: &[F], transcript: &mut T);

    /// Draw one coefficient for a present batch member after absorbing all input claims.
    /// A recorder can retain the draw alongside its round data.
    /// An override must call [`FieldTranscript::challenge`] exactly once on the
    /// supplied transcript and return its result. This is the only transcript
    /// operation the override may perform.
    #[track_caller]
    fn draw_batching_coefficient<T: FieldTranscript<F>>(
        &mut self,
        transcript: &mut T,
    ) -> Result<F, VerificationError> {
        transcript.challenge()
    }

    /// Record one round polynomial and squeeze the round challenge. Clear:
    /// appended compressed, after its count word, then the round's proof of
    /// work is ground at the difficulty for the round's `degree_bound`.
    /// Committed: Pedersen
    /// commitment appended, with no proof of work (the challenge set must be
    /// wide enough to need none).
    #[cfg(feature = "prover")]
    fn absorb_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript;

    /// Records a round with the protocol's transcript encoding. A scheduled-width
    /// recorder absorbs exactly `degree_bound` coefficients, including the
    /// constant and any trailing zero padding and omitting the linear term,
    /// then grinds at the difficulty for that bound before drawing the challenge.
    /// Recorders with their own framing may delegate to [`Self::absorb_round`].
    ///
    /// # Errors
    ///
    /// Returns [`SumcheckError::UnsupportedRoundEncoding`] if the recorder
    /// does not implement scheduled-width encoding.
    #[cfg(feature = "prover")]
    fn absorb_round_with_encoding<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        match encoding {
            RoundEncoding::CountPrefixed => self.absorb_round(round_poly, degree_bound, transcript),
            RoundEncoding::ScheduledWidth => Err(SumcheckError::UnsupportedRoundEncoding),
        }
    }

    /// Record the flattened output-claim values (canonical absorb order) and
    /// assemble the proof. Clear: the values as one private message
    /// ([`PrivateChannel::append_private`]).
    /// Committed: values are row-committed and only the
    /// commitments are absorbed.
    #[cfg(feature = "prover")]
    fn finish<T>(
        self,
        output_claim_values: &[F],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F, Self::Proof>, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript;
}

/// A recorded sumcheck: the wire proof, plus (for a committed recorder) the
/// retained witness — round coefficients, output-claim rows, and their
/// blindings — that BlindFold later opens. `None` for a clear recorder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedSumcheck<F: Field, P> {
    pub proof: P,
    pub committed_witness: Option<CommittedSumcheckWitness<F>>,
}

/// The clear recorder: appends claims and compressed round polynomials to the
/// transcript in the clear and collects the rounds into a
/// [`CompressedSumcheckProof`]. Its transcript writes are byte-identical to
/// what the clear verifier reads back.
#[cfg_attr(
    not(feature = "prover"),
    expect(dead_code, reason = "a verifier build absorbs only the input claims")
)]
pub struct ClearSumcheckRecorder<F: Field> {
    round_polynomials: Vec<CompressedPoly<F>>,
    pow_nonces: Vec<u64>,
}

impl<F: Field> Default for ClearSumcheckRecorder<F> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F: Field> ClearSumcheckRecorder<F> {
    pub fn new() -> Self {
        Self {
            round_polynomials: Vec::new(),
            pow_nonces: Vec::new(),
        }
    }
}

#[cfg(feature = "prover")]
enum RoundNonce {
    Search,
    Submitted(Option<u64>),
}

#[cfg(feature = "prover")]
impl<F: Field + Encoding> ClearSumcheckRecorder<F> {
    /// Record a clear round using a nonce already selected by the prover.
    ///
    /// Pass the encoding and degree bound from the public schedule and supply
    /// a nonce exactly when the round requires proof of work. For count-prefixed
    /// rounds, the polynomial must reproduce the exact submitted coefficient
    /// width, including any trailing zeros. The recorder verifies the nonce
    /// before drawing the challenge.
    ///
    /// # Errors
    ///
    /// Returns a typed error for invalid widths, invalid work, or a rejected
    /// challenge draw. If the transcript has absorbed the round, discard it
    /// on error.
    pub fn replay_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        encoding: RoundEncoding,
        nonce: Option<u64>,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        if encoding == RoundEncoding::CountPrefixed {
            if degree_bound == 0 {
                return Err(SumcheckError::ZeroDegreeBound);
            }
            DegreeSchedule::uniform(1, degree_bound).validate()?;
            let got = round_poly.degree().max(1);
            if got > degree_bound {
                return Err(SumcheckError::DegreeBoundExceeded {
                    got,
                    max: degree_bound,
                });
            }
        }
        self.record_round(
            round_poly,
            degree_bound,
            encoding,
            RoundNonce::Submitted(nonce),
            transcript,
        )
    }

    fn record_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        encoding: RoundEncoding,
        nonce: RoundNonce,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        let compressed = match encoding {
            RoundEncoding::CountPrefixed => round_poly.compress(),
            RoundEncoding::ScheduledWidth => compress_at_width(round_poly, degree_bound)?,
        };
        encoding.absorb_compressed_round(transcript, compressed.coeffs_except_linear_term());
        let round = self.round_polynomials.len();
        let submitted = match nonce {
            RoundNonce::Search => {
                grind_round(degree_bound, round, &mut self.pow_nonces, transcript)?;
                None
            }
            RoundNonce::Submitted(nonce) => {
                let bits = round_pow_bits::<F, T>(degree_bound)?;
                transcript
                    .check_submitted_public_grind(bits, nonce)
                    .map_err(|_| SumcheckError::ProofOfWorkRejected { round })?;
                nonce
            }
        };
        let challenge = transcript.challenge()?;
        self.pow_nonces.extend(submitted);
        self.round_polynomials.push(compressed);
        Ok(challenge)
    }
}

impl<F: Field + Encoding> SumcheckRecorder<F> for ClearSumcheckRecorder<F> {
    type Proof = CompressedSumcheckProof<F>;

    fn absorb_input_claims<T: Transcript>(&mut self, input_claims: &[F], transcript: &mut T) {
        for input_claim in input_claims {
            transcript.append_private(std::slice::from_ref(input_claim));
        }
    }

    #[cfg(feature = "prover")]
    fn absorb_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.absorb_round_with_encoding(
            round_poly,
            degree_bound,
            RoundEncoding::CountPrefixed,
            transcript,
        )
    }

    #[cfg(feature = "prover")]
    fn absorb_round_with_encoding<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.record_round(
            round_poly,
            degree_bound,
            encoding,
            RoundNonce::Search,
            transcript,
        )
    }

    #[cfg(feature = "prover")]
    fn finish<T>(
        self,
        output_claim_values: &[F],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F, Self::Proof>, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        transcript.append_private(output_claim_values);
        Ok(RecordedSumcheck {
            proof: CompressedSumcheckProof {
                round_polynomials: self.round_polynomials,
                pow_nonces: self.pow_nonces,
            },
            committed_witness: None,
        })
    }
}

#[cfg(feature = "prover")]
fn compress_at_width<F: Field>(
    round_poly: &UnivariatePoly<F>,
    degree: usize,
) -> Result<CompressedPoly<F>, SumcheckError<F>> {
    if degree == 0 {
        return Err(SumcheckError::ZeroDegreeBound);
    }
    let full_width = degree
        .checked_add(1)
        .ok_or(SumcheckError::DegreeOverflow { degree })?;
    let coefficients = round_poly.coefficients();
    if let Some((got, _)) = coefficients
        .iter()
        .enumerate()
        .skip(full_width)
        .rfind(|(_, coefficient)| !coefficient.is_zero())
    {
        return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
    }
    let mut sent = Vec::new();
    sent.try_reserve_exact(degree)
        .map_err(|_| SumcheckError::RoundWidthAllocationFailed { width: degree })?;
    sent.push(coefficients.first().copied().unwrap_or_else(F::zero));
    sent.extend(coefficients.iter().take(full_width).skip(2).copied());
    sent.resize(degree, F::zero());
    Ok(CompressedPoly::new(sent))
}

/// The committed (ZK) recorder: Pedersen-commits each round polynomial and the
/// output-claim rows, absorbing only the commitments — the transcript never
/// sees a claim or coefficient scalar. Input-claim absorbs are no-ops: the
/// claims' commitments were already absorbed by the stage that produced them.
/// The retained witness (coefficients, rows, blindings) is returned by
/// [`finish`](SumcheckRecorder::finish) for BlindFold.
#[cfg(all(feature = "committed", feature = "prover"))]
pub struct CommittedSumcheckRecorder<'a, F, VC, R>
where
    F: JoltField,
    VC: VectorCommitment<Field = F>,
    R: RngCore,
{
    builder: CommittedSumcheckBuilder<'a, F, VC, R>,
}

#[cfg(all(feature = "committed", feature = "prover"))]
impl<'a, F, VC, R> CommittedSumcheckRecorder<'a, F, VC, R>
where
    F: JoltField,
    VC: VectorCommitment<Field = F>,
    R: RngCore,
{
    pub fn new(setup: &'a VC::Setup, rng: R) -> Result<Self, SumcheckError<F>> {
        Ok(Self {
            builder: CommittedSumcheckBuilder::new(setup, rng)?,
        })
    }
}

#[cfg(all(feature = "committed", feature = "prover"))]
impl<F, VC, R> SumcheckRecorder<F> for CommittedSumcheckRecorder<'_, F, VC, R>
where
    F: JoltField,
    VC: VectorCommitment<Field = F>,
    R: RngCore,
{
    type Proof = SumcheckProof<F, VC::Output>;
    const PAD_SCHEDULED_ROUNDS: bool = false;

    fn absorb_input_claims<T: Transcript>(&mut self, _input_claims: &[F], _transcript: &mut T) {}

    fn absorb_round<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        _degree_bound: usize,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.builder.commit_round(round_poly, transcript)
    }

    fn absorb_round_with_encoding<T>(
        &mut self,
        round_poly: &UnivariatePoly<F>,
        degree_bound: usize,
        _encoding: RoundEncoding,
        transcript: &mut T,
    ) -> Result<F, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        self.absorb_round(round_poly, degree_bound, transcript)
    }

    fn finish<T>(
        self,
        output_claim_values: &[F],
        transcript: &mut T,
    ) -> Result<RecordedSumcheck<F, Self::Proof>, SumcheckError<F>>
    where
        T: FieldTranscript<F> + ProverTranscript,
    {
        let (proof, witness) = self.builder.finish(output_claim_values, transcript)?;
        Ok(RecordedSumcheck {
            proof,
            committed_witness: Some(witness),
        })
    }
}
