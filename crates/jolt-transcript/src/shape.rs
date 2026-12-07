//! A transcript for learning a protocol's shape without its proof of work.

use spongefish::{DuplexSpongeInit, Encoding, VerificationError, VerifierState};

use crate::transcript::draw;
use crate::transcript::sealed::Sealed;
use crate::{
    protocol_tag, verifier_transcript, ChallengeCodec, ChallengeSetSize, FieldTranscript,
    UniformBytes,
};

/// A transcript a verifier replays to count what a proof's messages take,
/// such as a masked proof's pad schedule, over messages that are only
/// shape-correct.
///
/// It absorbs into and draws challenges from its own throwaway [`UniformBytes`]
/// sponge `H`, and it prices every challenge set at `2^256` (capped at
/// `2^256 - 1` by [`ChallengeSetSize`]), so no step asks for proof of work.
/// Its `Sealed::require` implementation always returns `Ok(())`, so checks
/// routed through `require` (such as
/// [`Transcript::check_public_grind`](crate::Transcript::check_public_grind))
/// pass regardless of proof-of-work nonces. Challenge draws still run the
/// shared codec draw path and still return `Err(VerificationError)` for
/// unsupported message lengths or exhausted codec rejection pools; stage
/// checks outside `require` can still return their own errors.
///
/// It has no NARG string and implements none of
/// [`ProofTranscript`](crate::ProofTranscript),
/// [`VerifierInit`](crate::VerifierInit),
/// [`ProverInit`](crate::ProverInit),
/// [`VerifierTranscript`](crate::VerifierTranscript), or
/// [`ProverTranscript`](crate::ProverTranscript), so entry points bounded on
/// those traits (the top-level Jolt verifiers and provers, `SpartanKey::verify`,
/// and `BlindFoldProtocol::verify`) reject it at compile time.
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ProofTranscript, ShapeTranscript, UniformBytes};
/// fn needs_proof_transcript<T: ProofTranscript>() {}
/// fn reject<H: UniformBytes>() {
///     needs_proof_transcript::<ShapeTranscript<H>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ShapeTranscript, UniformBytes, VerifierInit};
/// fn needs_verifier_init<'a, T: VerifierInit<'a>>() {}
/// fn reject<H: UniformBytes>() {
///     needs_verifier_init::<ShapeTranscript<H>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ProverInit, ShapeTranscript, UniformBytes};
/// fn needs_prover_init<T: ProverInit>() {}
/// fn reject<H: UniformBytes>() {
///     needs_prover_init::<ShapeTranscript<H>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ShapeTranscript, UniformBytes, VerifierTranscript};
/// fn needs_verifier_transcript<T: VerifierTranscript>() {}
/// fn reject<H: UniformBytes>() {
///     needs_verifier_transcript::<ShapeTranscript<H>>();
/// }
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ProverTranscript, ShapeTranscript, UniformBytes};
/// fn needs_prover_transcript<T: ProverTranscript>() {}
/// fn reject<H: UniformBytes>() {
///     needs_prover_transcript::<ShapeTranscript<H>>();
/// }
/// ```
pub struct ShapeTranscript<H: UniformBytes> {
    state: VerifierState<'static, H>,
}

impl<H: DuplexSpongeInit<U = u8> + UniformBytes> ShapeTranscript<H> {
    /// A fresh shape transcript.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: verifier_transcript::<H>(&protocol_tag(b"jolt-shape-replay"), &0u64, &[]),
        }
    }
}

impl<H: DuplexSpongeInit<U = u8> + UniformBytes> Default for ShapeTranscript<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: UniformBytes> Sealed for ShapeTranscript<H> {
    fn absorb<M: Encoding + ?Sized>(&mut self, message: &M) {
        self.state.absorb(message);
    }

    fn squeeze<T>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> T) -> T {
        self.state.squeeze(len, decode)
    }

    fn squeeze_array<const N: usize>(&mut self) -> [u8; N] {
        self.state.squeeze_array::<N>()
    }

    fn require(&mut self, _ok: bool) -> Result<(), VerificationError> {
        Ok(())
    }
}

impl<H, F> FieldTranscript<F> for ShapeTranscript<H>
where
    H: UniformBytes,
    F: ChallengeCodec,
{
    const CHALLENGE_SET: ChallengeSetSize = ChallengeSetSize::power_of_two(256);

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        draw::<F, _>(self, len, |tape| F::decode_challenges(tape, len))
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        draw::<F, _>(self, 1, F::decode_challenge)
    }
}

#[cfg(all(test, feature = "bn254", feature = "transcript-keccak"))]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use jolt_field::Fr;
    use spongefish::instantiations::Keccak;

    use super::ShapeTranscript;
    use crate::{require_no_pow, FieldTranscript, PrivateChannel, Transcript, MAX_POW_BITS};

    #[test]
    fn public_grind_checks_pass_and_draws_continue() {
        let mut shape = ShapeTranscript::<Keccak>::new();
        shape.append(&7u64);
        shape.append_bytes(b"shape");
        shape.append_private(&[Fr::from(9u64)]);
        shape.bind_derived(&Fr::from(10u64));
        shape.check_public_grind(MAX_POW_BITS, Some(0)).unwrap();
        shape.check_public_grind(MAX_POW_BITS, None).unwrap();
        shape.check_public_grind(0, Some(3)).unwrap();
        shape.check_public_grind(MAX_POW_BITS + 1, Some(9)).unwrap();
        let first: Fr = shape.challenge().unwrap();
        let second: Fr = shape.challenge().unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn identical_absorbs_draw_identical_challenges() {
        let draw = || {
            let mut shape = ShapeTranscript::<Keccak>::new();
            shape.append(&11u64);
            FieldTranscript::<Fr>::challenge_vector(&mut shape, 3).unwrap()
        };
        assert_eq!(draw(), draw());
    }

    #[test]
    fn challenge_set_requires_zero_pow_bits() {
        assert_eq!(
            require_no_pow(<ShapeTranscript<Keccak> as FieldTranscript<Fr>>::CHALLENGE_SET),
            Ok(())
        );
    }
}
