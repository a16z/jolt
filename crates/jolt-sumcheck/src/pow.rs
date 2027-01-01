//! Per-round proof of work.
//!
//! Each round challenge is preceded by a proof-of-work nonce whose difficulty
//! lifts the round to Jolt's Fiat-Shamir target of about `2^128` hash calls.
//! A false claim survives a round only when the challenge is a root of a
//! nonzero polynomial of degree at most `d`, so the round loses a factor `d`
//! (Schwartz-Zippel) and its difficulty is
//! `grind_bits_for_loss(d, T::CHALLENGE_SET, SECURITY_BITS)`, where
//! `T::CHALLENGE_SET` is the [`FieldTranscript`] challenge set for `F`.
//!
//! `d` is always the verifier's degree bound for the round (the claim's, or
//! the round's entry in a batch's public degree schedule), never a degree the
//! prover declares, so the difficulty is fixed by the protocol parameters and
//! the proof cannot lower it. The nonces sit in the proof as a plain list next
//! to the round messages: one for each round whose difficulty is positive, in
//! round order.
//!
//! Only clear proofs grind. Committed (zero-knowledge) proofs carry no
//! nonces: they check with [`require_no_pow`](jolt_transcript::require_no_pow)
//! that the field's challenges need no proof of work, which holds for the
//! scalar fields of BN254 and BLS12-381.

use jolt_field::Field;
#[cfg(feature = "prover")]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{grind_bits_for_loss, FieldTranscript, SECURITY_BITS};

use crate::error::SumcheckError;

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
    grind_bits_for_loss(loss, T::CHALLENGE_SET, SECURITY_BITS)
        .map_err(|_| SumcheckError::PowDifficulty { degree })
}

/// The verifier's view of a proof's round nonces, checked for count up front.
pub(crate) struct RoundNonces<'a> {
    difficulties: RoundDifficulties,
    nonces: &'a [u64],
}

enum RoundDifficulties {
    Uniform(u32),
    /// Each round's difficulty and the number of preceding positive rounds.
    Scheduled(Vec<(u32, usize)>),
}

impl<'a> RoundNonces<'a> {
    /// Accepts `nonces` for `rounds` rounds of degree at most `degree`: one
    /// nonce per round when the difficulty is positive, none otherwise.
    pub(crate) fn new<F: Field, T: FieldTranscript<F>>(
        degree: usize,
        rounds: usize,
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        let bits = round_pow_bits::<F, T>(degree)?;
        let expected = if bits == 0 { 0 } else { rounds };
        Self::checked(RoundDifficulties::Uniform(bits), expected, nonces)
    }

    /// Accepts `nonces` for rounds whose degree bounds are `degrees`: one
    /// nonce for each round whose difficulty is positive, in round order.
    pub(crate) fn scheduled<F: Field, T: FieldTranscript<F>>(
        degrees: &[usize],
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        if let Some((&first, rest)) = degrees.split_first() {
            if rest.iter().all(|&degree| degree == first) {
                return Self::new::<F, T>(first, degrees.len(), nonces);
            }
        }
        let mut expected = 0;
        let rounds = degrees
            .iter()
            .map(|&degree| {
                let bits = round_pow_bits::<F, T>(degree)?;
                let index = expected;
                if bits > 0 {
                    expected += 1;
                }
                Ok((bits, index))
            })
            .collect::<Result<Vec<_>, SumcheckError<F>>>()?;
        Self::checked(RoundDifficulties::Scheduled(rounds), expected, nonces)
    }

    fn checked<F: Field>(
        difficulties: RoundDifficulties,
        expected: usize,
        nonces: &'a [u64],
    ) -> Result<Self, SumcheckError<F>> {
        if nonces.len() != expected {
            return Err(SumcheckError::WrongNumberOfPowNonces {
                expected,
                got: nonces.len(),
            });
        }
        Ok(Self {
            difficulties,
            nonces,
        })
    }

    /// Checks round `round`'s nonce against the transcript, after the round
    /// message is absorbed and before the round challenge is drawn.
    pub(crate) fn check<F: Field, T: FieldTranscript<F>>(
        &self,
        round: usize,
        transcript: &mut T,
    ) -> Result<(), SumcheckError<F>> {
        let (bits, index) = match &self.difficulties {
            RoundDifficulties::Uniform(bits) => (*bits, round),
            RoundDifficulties::Scheduled(rounds) => *rounds
                .get(round)
                .ok_or(SumcheckError::ProofOfWorkRejected { round })?,
        };
        let nonce = if bits == 0 {
            None
        } else {
            self.nonces.get(index).copied()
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
        .public_grind(bits)
        .map_err(|_| SumcheckError::ProofOfWorkRejected { round })?;
    nonces.extend(nonce);
    Ok(())
}
