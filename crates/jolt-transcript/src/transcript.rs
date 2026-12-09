//! The operations the prover's and verifier's spongefish states share.
//!
//! [`Transcript`] absorbs public messages and checks proof-of-work nonces;
//! [`FieldTranscript`] draws field challenges. Both are implemented from sealed
//! sponge operations on spongefish's [`ProverState`] and [`VerifierState`] (so
//! every method has one implementation that the two sides run alike), on the
//! production layout-replay [`ShapeTranscript`](crate::ShapeTranscript) (whose
//! `require` always succeeds and whose [`FieldTranscript::challenge_set`] is
//! saturated to `2^256`), and on the test-only `ScriptedTranscript`.
//! [`CheckedTranscript`] is the sealed marker that carries the "checks
//! enforced" guarantee: `ShapeTranscript` does not implement it, so checked
//! verifiers require `CheckedTranscript` (directly or through
//! [`VerifierTranscript`](crate::VerifierTranscript) /
//! [`VerifierInit`](crate::VerifierInit)). The traits are sealed: a transcript
//! that drew challenges some other way would void the codecs' bounds.
//!
//! A public message is absorbed by both sides and writes no proof bytes. A
//! protocol whose proof is a serialized structure absorbs each field it reads
//! from that structure as a public message; spongefish absorbs the same bytes
//! for a public message and for a prover message, so the challenges are those
//! of the same protocol with the field sent through the NARG string.
//!
//! The transcript is positional: a message's place in the protocol's
//! schedule says what it is, so no message carries a label. The sponge
//! absorbs a message's bytes with no length or separator, so the messages
//! absorbed between two squeezes must decode uniquely from their
//! concatenation, given everything the verifier knows before it reads them.
//! Every [`Encoding`] a protocol absorbs is therefore of fixed width, or of a
//! length fixed by bound data before the proof is accepted, or carries its own
//! `u64` count or length, as [`BytesMsg`] does.
//!
//! Every absorb and every squeeze is a whole number of eight-byte words, so
//! each starts and ends on a word boundary of the sponge's rate. Encodings
//! shorter than a word are zero-padded to one; the padding is injective
//! because its length follows from the message's own length.

#[cfg(feature = "test-utils")]
use core::panic::Location;

use jolt_field::Ring;
use spongefish::{
    DuplexSpongeInit, DuplexSpongeInterface, Encoding, ProverState, Transcript as _,
    VerificationError, VerifierState,
};

use crate::challenge::message_bytes;
use crate::codec::{encode_values, AlignedBytes, BytesMsg, WORD_BYTES};
use crate::pow::{nonce_word, SpongePow, CHECK_BYTES};
#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
use crate::prover::public_grind_parallel;
use crate::prover::ProverSponge;
#[cfg(feature = "prover-grinding")]
use crate::ProverTranscript;
use crate::{ChallengeCodec, ChallengeSetSize, UniformBytes};
use sealed::{Sealed, SealedField};

pub(crate) mod sealed {
    #[cfg(feature = "test-utils")]
    use core::panic::Location;

    use spongefish::{Encoding, VerificationError};

    /// The sponge operations every transcript method is built from.
    pub trait Sealed {
        /// Absorbs `message` as a public message.
        fn absorb<M: Encoding + ?Sized>(&mut self, message: &M);

        /// Squeezes `len` bytes and decodes them with `decode`.
        fn squeeze<T>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> T) -> T;

        /// Squeezes a fixed-size tape, preserving the wrapper's squeeze hooks.
        fn squeeze_array<const N: usize>(&mut self) -> [u8; N] {
            self.squeeze(N, |bytes| {
                let mut tape = [0; N];
                tape.copy_from_slice(bytes);
                tape
            })
        }

        /// `Ok` when `ok` holds. On failure the verifier also poisons its
        /// state, so later reads and `check_eof` fail.
        fn require(&mut self, ok: bool) -> Result<(), VerificationError>;

        #[cfg(feature = "test-utils")]
        fn record_public_grind(
            &mut self,
            _bits: u32,
            _nonce: Option<u64>,
            _caller: &'static Location<'static>,
        ) {
        }

        #[cfg(all(feature = "test-utils", feature = "prover-grinding"))]
        fn regrind_public(&mut self, _bits: u32) -> Option<Result<(), VerificationError>> {
            None
        }
    }

    /// Restricts field draws to supported transcript and field pairs.
    pub trait SealedField<F> {
        /// Tape length for an admitted draw, including when decoding fails.
        #[cfg(feature = "test-utils")]
        fn draw_bytes(len: usize) -> Result<usize, VerificationError>;

        /// Runs the prover's worker-enabled search if this is a prover.
        #[cfg(all(feature = "prover-grinding", feature = "parallel"))]
        fn grind_public_nonce_with_workers(
            &mut self,
            _bits: u32,
        ) -> Option<Result<Option<u64>, VerificationError>> {
            None
        }
    }
}

/// A Fiat-Shamir transcript: spongefish's prover or verifier state.
///
/// Every method is provided once and runs the same sponge operations on both
/// sides.
pub trait Transcript: Sealed {
    /// Absorbs `message` as a public message.
    ///
    /// The encoding must be a whole number of eight-byte words, so the
    /// absorb ends on a word boundary. Every production field element, group
    /// element and `u64` qualifies. A value with a shorter encoding, such as a
    /// 32-bit field element, goes through [`append_values`](Self::append_values),
    /// which zero-pads it to a word.
    ///
    /// # Panics
    /// In debug builds, if the encoding's length is not a multiple of eight.
    fn append<M: Encoding + ?Sized>(&mut self, message: &M) {
        debug_assert_eq!(
            message.encode().as_ref().len() % WORD_BYTES,
            0,
            "Transcript::append needs a whole number of words; pad with append_values"
        );
        self.absorb(message);
    }

    /// Absorbs the values' encodings, concatenated in order and zero-padded
    /// to the next word, as one message with no count: the caller's schedule
    /// must fix `values.len()` from bound data. A protocol whose count the
    /// prover chooses absorbs that count as a `u64` word first.
    ///
    /// For values whose encodings are whole words, such as every production
    /// field element and Dory's compressed group elements, the padding is
    /// empty and the message carries the bytes that one absorb per value
    /// would. Sponges that absorb bytes without framing (Keccak, Blake2b) then
    /// reach the same state either way; the Poseidon sponge frames each absorb
    /// with its length, so for it the two differ.
    /// Shorter encodings, such as an odd count of 4-byte elements, are padded
    /// once at the end. An empty slice absorbs nothing.
    fn append_values<M: Encoding>(&mut self, values: &[M]) {
        if values.is_empty() {
            return;
        }
        self.absorb(&encode_values(values));
    }

    /// Absorbs `bytes` as a [`BytesMsg`]: a `u64` length, the bytes, and zero
    /// padding to the next word.
    fn append_bytes(&mut self, bytes: &[u8]) {
        self.absorb(&BytesMsg(bytes));
    }

    /// Checks a proof of work of `bits` bits whose nonce the proof carries
    /// outside the NARG string.
    ///
    /// For `bits == 0` the proof carries no nonce and the transcript is
    /// unchanged. For `1 <= bits <= MAX_POW_BITS` the nonce must be at most
    /// `2^(bits + 7) - 1`; it is absorbed as one `u64` little-endian word in a
    /// public message, then eight bytes are squeezed and the low `bits` bits
    /// of their little-endian `u64` must be zero. This is the layout of
    /// [`VerifierTranscript::check_grind`](crate::VerifierTranscript::check_grind)
    /// with the nonce absorbed as a public message instead of read from the
    /// NARG string; the sponge absorbs the same word.
    ///
    /// The step protects the challenges drawn after it, up to the next
    /// absorbed message. The difficulty and the position of the step must be
    /// fixed by the protocol.
    ///
    /// The test-only `RegrindingTranscript` recomputes the nonce at this
    /// difficulty. Use [`Self::check_submitted_public_grind`] to check its input.
    ///
    /// # Errors
    /// `VerificationError` if `bits > MAX_POW_BITS`, if a nonce is missing,
    /// present at `bits == 0` or out of range, or if it fails the check. The
    /// verifier's state is poisoned then, so `check_eof` fails too.
    /// On a [`ShapeTranscript`](crate::ShapeTranscript) this always returns
    /// `Ok(())`.
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn check_public_grind(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
    ) -> Result<(), VerificationError> {
        #[cfg(all(feature = "test-utils", feature = "prover-grinding"))]
        if let Some(result) = self.regrind_public(bits) {
            return result;
        }
        self.check_submitted_public_grind(bits, nonce)
    }

    /// Checks the public nonce carried by the proof, even on a test transcript
    /// that can search for a replacement. This lets a protocol validate a nonce
    /// chosen after evaluating later public challenges.
    ///
    /// Uses the layout of [`Self::check_public_grind`].
    ///
    /// # Errors
    /// Rejects the same invalid difficulties and nonces as the native public
    /// grind check. Failure poisons a verifier transcript.
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn check_submitted_public_grind(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
    ) -> Result<(), VerificationError> {
        #[cfg(feature = "test-utils")]
        self.record_public_grind(bits, nonce, Location::caller());
        let Some(pow) = SpongePow::new(bits) else {
            return self.require(bits == 0 && nonce.is_none());
        };
        let Some(nonce) = nonce.filter(|&nonce| nonce <= pow.last_nonce()) else {
            return self.require(false);
        };
        self.absorb(&nonce_word(nonce));
        let passes = pow.accepts(&self.squeeze_array::<CHECK_BYTES>());
        self.require(passes)
    }
}

impl<T: Sealed + ?Sized> Transcript for T {}

/// Marks the Fiat-Shamir transcripts accepted by checked proof verifiers:
/// spongefish's `ProverState` and `VerifierState`, and the test-only
/// `ScriptedTranscript` wrapper when its inner transcript implements
/// `CheckedTranscript` (note that `ScriptedTranscript` saturates challenge
/// pricing under its default script; see its own test-only contract).
///
/// Sealed. [`ShapeTranscript`](crate::ShapeTranscript) does not implement it
/// because shape replay bypasses `require` checks. The
/// [`VerifierInit`](crate::VerifierInit)-bound Jolt verifiers,
/// `SpartanKey::verify`, `BlindFoldProtocol::verify`, and `ZkBackend::verify` /
/// `ZkBackend::verify_residual` require `CheckedTranscript` (directly or
/// through [`VerifierTranscript`](crate::VerifierTranscript) /
/// [`VerifierInit`](crate::VerifierInit)) and reject `ShapeTranscript` at
/// compile time.
pub trait CheckedTranscript: Transcript {}

/// A transcript that draws challenges in `F`.
///
/// [`Transcript`] stays sealed, and this release also seals each
/// `FieldTranscript<F>` pair. To extend field challenge support, implement
/// the unsafe [`UniformBytes`] trait for a byte sponge or
/// [`RuntimePrimeChallenge`](crate::RuntimePrimeChallenge) for a supported
/// prime field.
///
/// ```compile_fail,E0277
/// use jolt_transcript::{ChallengeSetSize, FieldTranscript, RuntimePrimeChallenge,
///     VerificationError, VerifierState, RUNTIME_PRIME_WIDE_BYTES};
/// use spongefish::DuplexSpongeInterface;
///
/// #[derive(Clone)]
/// struct LocalSponge;
/// impl DuplexSpongeInterface for LocalSponge {
///     type U = u8;
///     fn absorb(&mut self, _: &[u8]) -> &mut Self { unimplemented!() }
///     fn squeeze(&mut self, _: &mut [u8]) -> &mut Self { unimplemented!() }
/// }
///
/// struct LocalField(bool);
/// impl RuntimePrimeChallenge for LocalField {
///     fn modulus() -> u128 { 2 }
///     fn from_le_bytes_wide(&[low, ..]: &[u8; RUNTIME_PRIME_WIDE_BYTES]) -> Self {
///         Self(low & 1 == 1)
///     }
/// }
///
/// impl FieldTranscript<LocalField> for VerifierState<'_, LocalSponge> {
///     fn challenge_set() -> ChallengeSetSize { unimplemented!() }
///     fn challenge_vector(&mut self, _: usize) -> Result<Vec<LocalField>, VerificationError> {
///         unimplemented!()
///     }
/// }
/// ```
pub trait FieldTranscript<F>: Transcript + SealedField<F> {
    /// Grinds a public nonce before drawing a field challenge. Selects the
    /// same least nonce and replays it as in [`ProverTranscript::public_grind`].
    ///
    /// With the `parallel` feature, sufficiently large searches use the
    /// current Rayon pool or a separate cached pool for callers outside Rayon.
    /// If startup of the cached pool fails, subsequent calls outside Rayon
    /// also search serially.
    ///
    /// # Errors
    /// As [`ProverTranscript::public_grind`].
    #[cfg(feature = "prover-grinding")]
    fn grind_public_nonce(&mut self, bits: u32) -> Result<Option<u64>, VerificationError>
    where
        Self: ProverTranscript,
    {
        #[cfg(feature = "parallel")]
        if let Some(result) = self.grind_public_nonce_with_workers(bits) {
            return result;
        }
        self.public_grind(bits)
    }

    /// Size of the set every challenge is drawn from: the codec's
    /// [`challenge_set_size`](ChallengeCodec::challenge_set_size). Prices the
    /// proof of work before a challenge ([`grind_bits_for_loss`]).
    ///
    /// This method replaces the `CHALLENGE_SET` associated constant.
    /// Callers must now read the size at runtime.
    ///
    /// [`grind_bits_for_loss`]: crate::grind_bits_for_loss
    fn challenge_set() -> ChallengeSetSize;

    /// Draws `len` challenges as one message of `F`'s [`ChallengeCodec`].
    ///
    /// `len == 0` returns an empty vector without touching the sponge.
    ///
    /// # Errors
    /// `VerificationError` before any sponge operation when the codec does
    /// not support `len` or the message would exceed
    /// [`MAX_CHALLENGE_BYTES`](crate::MAX_CHALLENGE_BYTES) bytes. Decoding can
    /// fail on rejection-pool exhaustion (probability at most 2^-161) or if
    /// the runtime-prime codec cannot reserve the output vector. On error the
    /// verifier's state is poisoned and `check_eof` fails too.
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError>;

    /// Draws one challenge, as a message of length one.
    ///
    /// # Errors
    /// As [`challenge_vector`](Self::challenge_vector).
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn challenge(&mut self) -> Result<F, VerificationError> {
        self.challenge_vector(1)?.pop().ok_or(VerificationError)
    }

    /// Draws one challenge `gamma` and returns `[1, gamma, ..., gamma^(len-1)]`.
    /// `gamma` is drawn even for `len == 0`.
    ///
    /// # Errors
    /// Returns `VerificationError` if the powers cannot be reserved before the
    /// draw, or if [`challenge`](Self::challenge) fails. On error the verifier's
    /// state is poisoned and `check_eof` fails too.
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn challenge_powers(&mut self, len: usize) -> Result<Vec<F>, VerificationError>
    where
        F: Ring,
    {
        let mut powers = Vec::new();
        let reserved = powers.try_reserve_exact(len).map_err(|_| VerificationError);
        self.require(reserved.is_ok())?;
        reserved?;
        let gamma = self.challenge()?;
        powers.extend(
            std::iter::successors(Some(F::from_u64(1)), |power| Some(*power * gamma)).take(len),
        );
        Ok(powers)
    }
}

/// Squeezes one codec message of `len` challenges in `F` and decodes it.
pub(crate) fn draw<F, U>(
    transcript: &mut (impl Sealed + ?Sized),
    len: usize,
    decode: impl FnOnce(&[u8]) -> Option<U>,
) -> Result<U, VerificationError>
where
    F: ChallengeCodec,
{
    // A rejected length or tape poisons the verifier even if the caller
    // discards the error and continues to check_eof.
    let bytes = message_bytes::<F>(len);
    transcript.require(bytes.is_ok())?;
    // These small fixed widths use stack buffers. Other nonempty lengths
    // take spongefish's boxed squeeze.
    let challenges = match bytes? {
        0 => decode(&[]),
        8 => decode(&transcript.squeeze_array::<8>()),
        16 => decode(&transcript.squeeze_array::<16>()),
        24 => decode(&transcript.squeeze_array::<24>()),
        32 => decode(&transcript.squeeze_array::<32>()),
        56 => decode(&transcript.squeeze_array::<56>()),
        72 => decode(&transcript.squeeze_array::<72>()),
        bytes => transcript.squeeze(bytes, decode),
    };
    transcript.require(challenges.is_some())?;
    challenges.ok_or(VerificationError)
}

impl<H, R> Sealed for ProverState<H, R>
where
    H: DuplexSpongeInterface<U = u8>,
    R: DuplexSpongeInit<U = u8>,
{
    fn absorb<M: Encoding + ?Sized>(&mut self, message: &M) {
        ProverState::public_message(self, message);
    }

    fn squeeze<T>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> T) -> T {
        ProverState::verifier_message_as(self, len, decode)
    }

    fn squeeze_array<const N: usize>(&mut self) -> [u8; N] {
        self.verifier_message::<AlignedBytes<N>>().0
    }

    fn require(&mut self, ok: bool) -> Result<(), VerificationError> {
        if ok {
            Ok(())
        } else {
            Err(VerificationError)
        }
    }
}

impl<H> Sealed for VerifierState<'_, H>
where
    H: DuplexSpongeInterface<U = u8>,
{
    fn absorb<M: Encoding + ?Sized>(&mut self, message: &M) {
        VerifierState::public_message(self, message);
    }

    fn squeeze<T>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> T) -> T {
        VerifierState::verifier_message_as(self, len, decode)
    }

    fn squeeze_array<const N: usize>(&mut self) -> [u8; N] {
        self.verifier_message::<AlignedBytes<N>>().0
    }

    fn require(&mut self, ok: bool) -> Result<(), VerificationError> {
        self.check(|| ok)
    }
}

impl<H, R> CheckedTranscript for ProverState<H, R>
where
    H: DuplexSpongeInterface<U = u8>,
    R: DuplexSpongeInit<U = u8>,
{
}

impl<H> CheckedTranscript for VerifierState<'_, H> where H: DuplexSpongeInterface<U = u8> {}

impl<H, R, F> SealedField<F> for ProverState<H, R>
where
    H: UniformBytes + ProverSponge,
    R: DuplexSpongeInit<U = u8>,
    F: ChallengeCodec,
{
    #[cfg(feature = "test-utils")]
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        message_bytes::<F>(len)
    }

    #[cfg(all(feature = "prover-grinding", feature = "parallel"))]
    fn grind_public_nonce_with_workers(
        &mut self,
        bits: u32,
    ) -> Option<Result<Option<u64>, VerificationError>> {
        Some(public_grind_parallel(self, bits))
    }
}

impl<H, R, F> FieldTranscript<F> for ProverState<H, R>
where
    H: UniformBytes + ProverSponge,
    R: DuplexSpongeInit<U = u8>,
    F: ChallengeCodec,
{
    fn challenge_set() -> ChallengeSetSize {
        F::challenge_set_size()
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        draw::<F, _>(self, len, |tape| F::decode_challenges(tape, len))
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        draw::<F, _>(self, 1, F::decode_challenge)
    }
}

impl<H: UniformBytes, F: ChallengeCodec> SealedField<F> for VerifierState<'_, H> {
    #[cfg(feature = "test-utils")]
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        message_bytes::<F>(len)
    }
}

impl<H, F> FieldTranscript<F> for VerifierState<'_, H>
where
    H: UniformBytes,
    F: ChallengeCodec,
{
    fn challenge_set() -> ChallengeSetSize {
        F::challenge_set_size()
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        draw::<F, _>(self, len, |tape| F::decode_challenges(tape, len))
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        draw::<F, _>(self, 1, F::decode_challenge)
    }
}

#[cfg(all(test, feature = "solinas", feature = "transcript-keccak"))]
#[expect(clippy::unwrap_used, reason = "tests")]
mod tests {
    use jolt_field::Prime64Offset59;

    use super::FieldTranscript;
    use crate::challenge::test_codec::ExhaustedPrime64;
    use crate::{
        protocol_tag, prover_transcript, verifier_transcript, BytesMsg, ChallengeCodec, Keccak,
        ProverState, ProverTranscript,
    };

    const SESSION: [u8; 32] = protocol_tag(b"jolt/challenge-codecs/v1");
    const INSTANCE: [u8; 32] = [0x42; 32];

    #[test]
    fn exhaustion_fails_on_both_sides_and_poisons_the_verifier() {
        let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
        assert!(FieldTranscript::<ExhaustedPrime64>::challenge_vector(&mut prover, 3).is_err());
        assert_one_tape_consumed(&mut prover, 3);
        prover.send(&BytesMsg(b"after".to_vec()));
        let mut verifier = verifier_transcript::<Keccak>(&SESSION, &INSTANCE, prover.narg_string());
        assert!(FieldTranscript::<ExhaustedPrime64>::challenge_vector(&mut verifier, 3).is_err());
        assert!(verifier.prover_message::<BytesMsg>().is_err());
        assert!(verifier.check_eof().is_err());
    }

    #[test]
    fn scalar_exhaustion_fails_on_both_sides_and_poisons_the_verifier() {
        let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
        assert!(FieldTranscript::<ExhaustedPrime64>::challenge(&mut prover).is_err());
        assert_one_tape_consumed(&mut prover, 1);
        prover.send(&BytesMsg(b"after".to_vec()));
        let mut verifier = verifier_transcript::<Keccak>(&SESSION, &INSTANCE, prover.narg_string());
        assert!(FieldTranscript::<ExhaustedPrime64>::challenge(&mut verifier).is_err());
        assert!(verifier.prover_message::<BytesMsg>().is_err());
        assert!(verifier.check_eof().is_err());
    }

    fn assert_one_tape_consumed(prover: &mut ProverState<Keccak>, len: usize) {
        let mut reference = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
        let tape_bytes = Prime64Offset59::challenge_bytes(len).unwrap();
        let () = reference.verifier_message_as(tape_bytes, |_| ());
        assert_eq!(
            prover.verifier_message::<[u8; 32]>(),
            reference.verifier_message::<[u8; 32]>()
        );
    }

    #[test]
    fn power_capacity_overflow_poisons_the_verifier() {
        let len = isize::MAX.unsigned_abs() / size_of::<Prime64Offset59>() + 1;
        let mut verifier = verifier_transcript::<Keccak>(&SESSION, &INSTANCE, &[]);
        let powers: Result<Vec<Prime64Offset59>, _> = verifier.challenge_powers(len);
        assert!(powers.is_err());
        assert!(verifier.check_eof().is_err());
    }
}
