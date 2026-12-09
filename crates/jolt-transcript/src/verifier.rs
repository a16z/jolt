//! Verifier-only operations on `spongefish::VerifierState`.

use crate::codec::{read_values, FieldValues};
use crate::pow::{nonce_word, SpongePow, CHECK_BYTES};
use crate::transcript::sealed::Sealed;
use crate::{verifier_transcript, CheckedTranscript, TAG_BYTES};
use jolt_field::CanonicalEncoding;
use spongefish::{
    DuplexSpongeInit, DuplexSpongeInterface, Encoding, FromNarg, Transcript as _,
    VerificationError, VerifierState,
};

/// The verifier's side of a [`Transcript`](crate::Transcript): messages read
/// from the NARG string, and its end.
pub trait VerifierTranscript: CheckedTranscript {
    /// Reads a prover message from the NARG, absorbing it into the sponge.
    ///
    /// # Errors
    /// `VerificationError` on a truncated or malformed message; the state is
    /// poisoned then.
    fn prover_message<T: Encoding + FromNarg>(&mut self) -> Result<T, VerificationError>;

    /// Reads `len` canonical field elements sent by
    /// [`ProverTranscript::send_values`](crate::ProverTranscript::send_values)
    /// and absorbs them in the same word-padded form.
    ///
    /// `len` must come from bound data. For `len == 0` nothing is read or
    /// absorbed, though a poisoned state is still rejected.
    ///
    /// # Errors
    /// `VerificationError` on a truncated or non-canonical message, on a
    /// `len * F::NUM_BYTES` overflow, or on a poisoned state (also for
    /// `len == 0`). The state is poisoned then and nothing is absorbed.
    fn receive_values<F: CanonicalEncoding>(
        &mut self,
        len: usize,
    ) -> Result<Vec<F>, VerificationError>;

    /// Checks a proof of work of `bits` bits whose nonce is in the NARG string.
    ///
    /// For `bits == 0` this does nothing. For `1 <= bits <= MAX_POW_BITS`, it
    /// reads a nonce below `2^(bits + 7)` as canonical LEB128 from the NARG
    /// string and absorbs it as one `u64` little-endian word, then squeezes
    /// eight bytes and requires the low `bits` bits of their little-endian
    /// `u64` to be zero.
    ///
    /// The step protects the verifier messages drawn after it, up to the next
    /// prover message. The protocol must draw the challenges it protects
    /// directly after this step: a prover message in between would let the
    /// prover change them without redoing the work.
    ///
    /// # Security
    ///
    /// With an ideal sponge, each attempt passes the check with probability
    /// `2^-bits`, and the protected challenges come from the bytes after the
    /// check. For the Keccak duplex sponge, the reduction of Chiesa and Orrù
    /// prices this per permutation call; the Blake2b hash bridge and Poseidon
    /// need their own argument. The difficulty, the position of this step and the
    /// challenges it protects must be fixed by the protocol and bound in its
    /// session.
    ///
    /// The verifier accepts any nonce in range that passes, not only the least
    /// one, so proof bytes are not unique; an honest prover sends the least.
    ///
    /// # Errors
    /// Returns `VerificationError`, before any sponge operation, if
    /// `bits > MAX_POW_BITS`. Otherwise on a truncated, non-canonical or
    /// out-of-range nonce, or one whose check bytes are not zero. Every
    /// failure poisons the state, so later reads and `check_eof` fail.
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn check_grind(&mut self, bits: u32) -> Result<(), VerificationError>;

    /// Asserts the NARG was fully consumed.
    ///
    /// Soundness-critical: without this check, `valid_proof || garbage`
    /// verifies as if the trailing bytes were absent, making the top-level
    /// proof bytes malleable. Call once at the end of the top-level verify
    /// function on the success path; error paths skip it (the proof is
    /// already rejected). Composite verifiers follow the same rule at
    /// their own finalize boundary.
    ///
    /// Takes `self` by value to prevent reuse.
    ///
    /// # Errors
    ///
    /// Returns `Err` if the NARG has unread bytes or the state is poisoned.
    fn check_eof(self) -> Result<(), VerificationError>;
}

/// A verifier transcript that a verifier builds itself, so that it binds the
/// instance it checks: from the session, the public statement and the
/// proof's NARG string, as [`verifier_transcript`] does.
pub trait VerifierInit<'a>: VerifierTranscript + Sized {
    /// The transcript bound to `session` and `statement` over `narg`.
    fn init(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        narg: &'a [u8],
    ) -> Self;
}

impl<'a, H: DuplexSpongeInit<U = u8>> VerifierInit<'a> for VerifierState<'a, H> {
    fn init(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        narg: &'a [u8],
    ) -> Self {
        verifier_transcript::<H>(session, statement, narg)
    }
}

impl<H> VerifierTranscript for VerifierState<'_, H>
where
    H: DuplexSpongeInterface<U = u8>,
{
    fn prover_message<T: Encoding + FromNarg>(&mut self) -> Result<T, VerificationError> {
        VerifierState::prover_message::<T>(self)
    }

    fn receive_values<F: CanonicalEncoding>(
        &mut self,
        len: usize,
    ) -> Result<Vec<F>, VerificationError> {
        if len == 0 {
            return self.require(true).map(|()| Vec::new());
        }
        VerifierState::prover_message_with(
            self,
            |reader| read_values::<F>(reader, len),
            |values| FieldValues(values).encode().as_ref().to_vec(),
        )
    }

    fn check_grind(&mut self, bits: u32) -> Result<(), VerificationError> {
        check_grind_with(self, bits, |_| {})
    }

    fn check_eof(self) -> Result<(), VerificationError> {
        VerifierState::check_eof(self)
    }
}

/// Checks a NARG grind, passing the absorbed nonce to `on_nonce` even if the check fails.
pub(crate) fn check_grind_with<H: DuplexSpongeInterface<U = u8>>(
    verifier: &mut VerifierState<'_, H>,
    bits: u32,
    on_nonce: impl FnOnce(u64),
) -> Result<(), VerificationError> {
    if bits == 0 {
        return Ok(());
    }
    let Some(pow) = SpongePow::new(bits) else {
        return verifier.check(|| false);
    };
    // A truncated, non-canonical or out-of-range nonce fails the read,
    // which poisons the state and absorbs nothing; a failed check poisons
    // it through `check`. Either way `check_eof` fails afterwards too.
    let nonce = verifier.prover_message_with(
        |reader| {
            pow.read_nonce(|| reader.read::<u8>())?
                .ok_or(VerificationError)
        },
        |&nonce| nonce_word(nonce),
    )?;
    on_nonce(nonce);
    let passes = pow.accepts(&verifier.squeeze_array::<CHECK_BYTES>());
    verifier.check(|| passes)
}
