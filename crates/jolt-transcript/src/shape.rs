use spongefish::{DuplexSpongeInit, Encoding, VerificationError, VerifierState};

#[cfg(feature = "test-utils")]
use crate::challenge::message_bytes;
use crate::transcript::draw;
use crate::transcript::sealed::{Sealed, SealedField};
use crate::{
    protocol_tag, verifier_transcript, ChallengeCodec, ChallengeSetSize, FieldTranscript,
    UniformBytes,
};

/// A transcript a verifier replays to count what a proof's messages take,
/// such as a masked proof's pad schedule, over messages that are only
/// shape-correct.
///
/// It absorbs into and draws challenges from its own throwaway [`UniformBytes`]
/// sponge `H`, and it declares a saturated challenge set size (`2^256`, capped
/// at `2^256 - 1` by [`ChallengeSetSize`]) for proof-of-work pricing, so no
/// step asks for proof of work while draws still use the field codec.
/// Checks routed through the transcript's `require` hook (such as
/// [`Transcript::check_public_grind`](crate::Transcript::check_public_grind))
/// always return `Ok(())` regardless of proof-of-work nonces. Challenge draws
/// still run the shared codec draw path and still return
/// `Err(VerificationError)` for unsupported message lengths or exhausted codec
/// rejection pools; stage checks outside `require` can still return their own
/// errors.
///
/// It has no NARG string and does not implement
/// [`CheckedTranscript`](crate::CheckedTranscript) (or any role trait that
/// implies it), so the [`VerifierInit`](crate::VerifierInit)-bound Jolt
/// verifiers, `SpartanKey::verify`, `BlindFoldProtocol::verify`, and
/// `ZkBackend::verify` / `ZkBackend::verify_residual` reject it at compile
/// time.
///
/// `FieldTranscript`-generic verifiers (`jolt-sumcheck` and stage verifiers,
/// which read [`FieldTranscript::challenge_set`] and price away proof of work
/// under this transcript, as well as PCS verifiers, which accept
/// `FieldTranscript` without consulting that price) still accept
/// `ShapeTranscript`, so it must never back a proof check.
///
/// ```compile_fail,E0277
/// use jolt_transcript::{CheckedTranscript, DuplexSpongeInit, ShapeTranscript, UniformBytes};
/// fn needs_checked_transcript<T: CheckedTranscript>() {}
/// fn reject<H: DuplexSpongeInit<U = u8> + UniformBytes>() {
///     needs_checked_transcript::<ShapeTranscript<H>>();
/// }
/// ```
#[cfg_attr(
    feature = "transcript-keccak",
    doc = "```compile_fail,E0277\nuse jolt_transcript::{CheckedTranscript, Keccak, ShapeTranscript};\nfn needs_checked_transcript<T: CheckedTranscript>() {}\nneeds_checked_transcript::<ShapeTranscript<Keccak>>();\n```"
)]
pub struct ShapeTranscript<H: UniformBytes> {
    state: VerifierState<'static, H>,
}

impl<H: DuplexSpongeInit<U = u8> + UniformBytes> ShapeTranscript<H> {
    /// Initializes a throwaway replay state under the dedicated
    /// `jolt-shape-replay` session with an empty proof slice.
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

impl<H: UniformBytes, F: ChallengeCodec> SealedField<F> for ShapeTranscript<H> {
    #[cfg(feature = "test-utils")]
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        message_bytes::<F>(len)
    }
}

impl<H, F> FieldTranscript<F> for ShapeTranscript<H>
where
    H: UniformBytes,
    F: ChallengeCodec,
{
    fn challenge_set() -> ChallengeSetSize {
        ChallengeSetSize::power_of_two(256)
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        draw::<F, _>(self, len, |tape| F::decode_challenges(tape, len))
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        draw::<F, _>(self, 1, F::decode_challenge)
    }
}

#[cfg(all(test, feature = "solinas", feature = "transcript-keccak"))]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use jolt_field::{Prime64Offset59, Ring};
    use spongefish::instantiations::Keccak;
    use spongefish::VerifierState;

    use super::ShapeTranscript;
    use crate::{
        require_no_pow, FieldTranscript, GrindBitsError, PrivateChannel, Transcript, MAX_POW_BITS,
    };

    #[test]
    fn public_grind_checks_pass_and_draws_continue() {
        let mut shape = ShapeTranscript::<Keccak>::new();
        shape.append(&7u64);
        shape.append_bytes(b"shape");
        shape.append_private(&[Prime64Offset59::from_u64(9)]);
        shape.bind_derived(&Prime64Offset59::from_u64(10));
        shape.check_public_grind(MAX_POW_BITS, Some(0)).unwrap();
        shape.check_public_grind(MAX_POW_BITS, None).unwrap();
        shape.check_public_grind(0, Some(3)).unwrap();
        shape.check_public_grind(MAX_POW_BITS + 1, Some(9)).unwrap();
        let first: Prime64Offset59 = shape.challenge().unwrap();
        let second: Prime64Offset59 = shape.challenge().unwrap();
        assert_ne!(first, second);
    }

    #[test]
    fn challenge_powers_allocation_failure_leaves_the_next_draw_unchanged() {
        let mut shape = ShapeTranscript::<Keccak>::new();
        assert!(
            FieldTranscript::<Prime64Offset59>::challenge_powers(&mut shape, usize::MAX).is_err()
        );
        let next: Prime64Offset59 = shape.challenge().unwrap();
        let first: Prime64Offset59 = ShapeTranscript::<Keccak>::new().challenge().unwrap();
        assert_eq!(next, first);
    }

    #[test]
    fn challenge_set_requires_zero_pow_bits() {
        assert_eq!(
            require_no_pow(<VerifierState<'_, Keccak> as FieldTranscript<
                Prime64Offset59,
            >>::challenge_set()),
            Err(GrindBitsError::NeedsProofOfWork),
        );
        assert_eq!(
            require_no_pow(<ShapeTranscript<Keccak> as FieldTranscript<
                Prime64Offset59,
            >>::challenge_set()),
            Ok(()),
        );
    }
}
