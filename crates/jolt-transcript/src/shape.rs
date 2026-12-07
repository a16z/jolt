//! A transcript for learning a protocol's shape without its proof of work.

use spongefish::{DuplexSpongeInit, Encoding, VerificationError, VerifierState};

use crate::transcript::draw;
use crate::transcript::sealed::Sealed;
use crate::{protocol_tag, verifier_transcript, ChallengeCodec, ChallengeSetSize, FieldTranscript};

/// A transcript a verifier replays to count what a proof's messages take,
/// such as a masked proof's pad schedule, over messages that are only
/// shape-correct.
///
/// It absorbs into and draws challenges from its own throwaway sponge `H`,
/// and it prices every challenge set at `2^256` (capped at `2^256 - 1` by
/// [`ChallengeSetSize`]), so no step asks for proof of work. It passes every
/// check, so a proof's values and nonces do not stop the replay: a
/// shape-correct proof replays to its end whether or not it carries the nonces
/// a real transcript's prices ask for. It has no NARG string and implements
/// neither [`VerifierInit`](crate::VerifierInit) nor
/// [`ProverInit`](crate::ProverInit) (nor
/// [`VerifierTranscript`](crate::VerifierTranscript) or
/// [`ProverTranscript`](crate::ProverTranscript)), so no real proof can be
/// verified or produced with it.
///
/// ```compile_fail,E0277
/// use jolt_transcript::{Keccak, ShapeTranscript, VerifierInit};
/// fn needs_verifier_init<'a, T: VerifierInit<'a>>() {}
/// needs_verifier_init::<ShapeTranscript<Keccak>>();
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{Keccak, ProverInit, ShapeTranscript};
/// fn needs_prover_init<T: ProverInit>() {}
/// needs_prover_init::<ShapeTranscript<Keccak>>();
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{Keccak, ShapeTranscript, VerifierTranscript};
/// fn needs_verifier_transcript<T: VerifierTranscript>() {}
/// needs_verifier_transcript::<ShapeTranscript<Keccak>>();
/// ```
///
/// ```compile_fail,E0277
/// use jolt_transcript::{Keccak, ProverTranscript, ShapeTranscript};
/// fn needs_prover_transcript<T: ProverTranscript>() {}
/// needs_prover_transcript::<ShapeTranscript<Keccak>>();
/// ```
pub struct ShapeTranscript<H: DuplexSpongeInit<U = u8>> {
    state: VerifierState<'static, H>,
}

impl<H: DuplexSpongeInit<U = u8>> ShapeTranscript<H> {
    /// A fresh shape transcript.
    #[must_use]
    pub fn new() -> Self {
        Self {
            state: verifier_transcript::<H>(&protocol_tag(b"jolt-shape-replay"), &0u64, &[]),
        }
    }
}

impl<H: DuplexSpongeInit<U = u8>> Default for ShapeTranscript<H> {
    fn default() -> Self {
        Self::new()
    }
}

impl<H: DuplexSpongeInit<U = u8>> Sealed for ShapeTranscript<H> {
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
    H: DuplexSpongeInit<U = u8>,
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
    use crate::{
        grind_bits_for_loss, require_no_pow, ChallengeSetSize, FieldTranscript, PrivateChannel,
        Transcript, MAX_POW_BITS, SECURITY_BITS,
    };

    /// Every proof-of-work step passes, with any nonce or none, and the
    /// replay goes on drawing challenges.
    #[test]
    fn every_check_passes_and_draws_continue() {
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

    /// The draws depend only on what was absorbed, so two replays of the
    /// same shape agree.
    #[test]
    fn replays_of_one_shape_agree() {
        let draw = || {
            let mut shape = ShapeTranscript::<Keccak>::new();
            shape.append(&11u64);
            FieldTranscript::<Fr>::challenge_vector(&mut shape, 3).unwrap()
        };
        assert_eq!(draw(), draw());
    }

    /// Pricing every challenge set at 2^256 yields zero proof-of-work bits
    /// for any loss factor up to `u64::MAX`.
    #[test]
    fn challenge_set_requires_zero_pow_bits() {
        let set = <ShapeTranscript<Keccak> as FieldTranscript<Fr>>::CHALLENGE_SET;
        assert_eq!(set, ChallengeSetSize::power_of_two(256));
        assert_eq!(require_no_pow(set), Ok(()));
        for loss in [1, 1023, u64::MAX] {
            assert_eq!(grind_bits_for_loss(loss, set, SECURITY_BITS), Ok(0));
        }
    }
}
