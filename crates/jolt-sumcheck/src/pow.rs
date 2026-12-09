//! Per-round proof of work.
//!
//! Each round challenge is preceded by a proof-of-work nonce whose difficulty
//! lifts the round to Jolt's Fiat-Shamir target of about `2^128` hash calls.
//! A false claim survives a round only when the challenge is a root of a
//! nonzero polynomial of degree at most `d`, so the round loses a factor `d`
//! (Schwartz-Zippel) and its difficulty is
//! `grind_bits_for_loss(d, T::challenge_set(), SECURITY_BITS)`, where
//! `T::challenge_set()` is the [`FieldTranscript`] challenge set for `F`.
//!
//! `d` is always the verifier's degree bound for the round (the claim's, or
//! the round's entry in a batch's public degree schedule), never a degree the
//! prover declares, so the difficulty is fixed by the protocol parameters and
//! the proof cannot lower it. The nonces sit in the proof as a plain list next
//! to the round messages: one for each round whose difficulty is positive, in
//! round order.
//!
//! Only clear proofs grind. Committed (zero-knowledge) proofs run over BN254,
//! whose challenges need no proof of work, and check that with
//! [`require_no_pow`](jolt_transcript::require_no_pow) instead of carrying
//! nonces.

use jolt_field::Field;
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{grind_bits_for_loss, FieldTranscript, SECURITY_BITS};

use crate::{DegreeSchedule, RoundEncoding, SumcheckError};

/// Proof-of-work difficulty for a round whose polynomial has degree at most
/// `degree`, with challenges drawn by [`FieldTranscript::challenge`].
///
/// # Errors
/// [`SumcheckError::PowDifficulty`] if no supported difficulty reaches the
/// target for this degree and challenge set.
pub fn round_pow_bits<F: Field, T: FieldTranscript<F>>(
    degree: usize,
) -> Result<u32, SumcheckError<F>> {
    let loss = u64::try_from(degree.max(1)).map_err(|_| SumcheckError::PowDifficulty { degree })?;
    grind_bits_for_loss(loss, T::challenge_set(), SECURITY_BITS)
        .map_err(|_| SumcheckError::PowDifficulty { degree })
}

/// The verifier's view of a proof's round nonces, checked for count up front.
pub(crate) struct RoundNonces<'a> {
    pricing: NoncePricing,
    nonces: &'a [u64],
}

enum NoncePricing {
    Uniform(u32),
    Scheduled(Vec<(u32, usize)>),
}

impl<'a> RoundNonces<'a> {
    /// Accepts `nonces` for `rounds` rounds of degree at most `degree`: one
    /// nonce per round when the difficulty is positive, none otherwise.
    /// Count-prefixed proofs require a supported difficulty even at zero rounds.
    pub(crate) fn new<F: Field, T: FieldTranscript<F>>(
        degree: usize,
        rounds: usize,
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        let bits = round_pow_bits::<F, T>(degree)?;
        let expected = if bits == 0 { 0 } else { rounds };
        Self::with_pricing(NoncePricing::Uniform(bits), expected, nonces)
    }

    /// Accepts one nonce for each scheduled round with positive difficulty.
    /// An empty scheduled-width proof has no round challenges to price.
    pub(crate) fn scheduled<F: Field, T: FieldTranscript<F>>(
        degrees: &DegreeSchedule,
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        let rounds = degrees.num_rounds();
        if rounds == 0 && degrees.round_encoding() == RoundEncoding::ScheduledWidth {
            return Self::with_pricing(NoncePricing::Uniform(0), 0, nonces);
        }
        if degrees.is_uniform() {
            return Self::new::<F, T>(degrees.max_degree(), rounds, nonces);
        }
        let mut pricing = Vec::new();
        pricing
            .try_reserve_exact(rounds)
            .map_err(|_| SumcheckError::ScheduleAllocationFailed { rounds })?;
        let mut expected = 0;
        for degree in degrees.degrees() {
            let bits = round_pow_bits::<F, T>(degree)?;
            pricing.push((bits, expected));
            expected += usize::from(bits > 0);
        }
        Self::with_pricing(NoncePricing::Scheduled(pricing), expected, nonces)
    }

    fn with_pricing<F: Field>(
        pricing: NoncePricing,
        expected: usize,
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        if nonces.len() != expected {
            return Err(SumcheckError::WrongNumberOfPowNonces {
                expected,
                got: nonces.len(),
            });
        }
        Ok(Self { pricing, nonces })
    }

    /// Checks round `round`'s nonce against the transcript, after the round
    /// message is absorbed and before the round challenge is drawn.
    pub(crate) fn check<F: Field, T: FieldTranscript<F>>(
        &self,
        round: usize,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F>> {
        let (bits, index) = match &self.pricing {
            NoncePricing::Uniform(bits) => (*bits, round),
            NoncePricing::Scheduled(rounds) => *rounds
                .get(round)
                .ok_or(SumcheckError::ProofOfWorkRejected { round })?,
        };
        let nonce = if bits > 0 {
            self.nonces.get(index).copied()
        } else {
            None
        };
        transcript
            .check_public_grind(bits, nonce)
            .map_err(|_| SumcheckError::ProofOfWorkRejected { round })
    }
}

/// Grinds round `round`'s nonce after the round message is absorbed and before
/// the round challenge is drawn, appending it to `nonces` when the difficulty
/// is positive.
#[cfg(feature = "prover")]
pub fn grind_round<F: Field, T: FieldTranscript<F> + ProverTranscript>(
    degree: usize,
    round: usize,
    nonces: &mut Vec<u64>,
    transcript: &mut T,
) -> Result<(), SumcheckError<F>> {
    let bits = round_pow_bits::<F, T>(degree)?;
    let nonce = transcript
        .grind_public_nonce(bits)
        .map_err(|_| SumcheckError::ProofOfWorkRejected { round })?;
    nonces.extend(nonce);
    Ok(())
}
