//! Prover-only operations on `spongefish::ProverState`.

use crate::codec::{FieldValues, NargMessage, WORD_BYTES};
#[cfg(feature = "prover-coins")]
pub use crate::coins::{OwnedCoins, ProverCoins};
#[cfg(feature = "prover-grinding")]
use crate::pow::{evaluate_on_clone, nonce_word, Leb128, SpongePow, CHECK_BYTES};
#[cfg(feature = "prover-grinding")]
use crate::transcript::sealed::Sealed;
#[cfg(feature = "prover-grinding")]
pub(crate) use crate::PowSponge as ProverSponge;
#[cfg(feature = "prover-grinding")]
use crate::Transcript;
#[cfg(feature = "prover-entropy")]
use crate::{prover_transcript, ProverState as JoltProverState};
use crate::{CheckedTranscript, TAG_BYTES};
use jolt_field::CanonicalBytes;
#[cfg(not(feature = "prover-grinding"))]
pub(crate) use spongefish::DuplexSpongeInterface as ProverSponge;
#[cfg(feature = "prover-grinding")]
use spongefish::DuplexSpongeInterface;
#[cfg(feature = "prover-grinding")]
use spongefish::VerificationError;
use spongefish::{DuplexSpongeInit, Encoding, ProverState};

/// The prover's side of a [`Transcript`](crate::Transcript): messages written to the NARG string
/// and the proof-of-work nonce searches. With `prover-grinding`, the
/// public sponge implements `PowSponge`.
pub trait ProverTranscript: CheckedTranscript {
    /// Absorbs `msg`'s [`Encoding`] and appends its NARG form
    /// ([`NargMessage::write_narg`]) for verifier replay.
    ///
    /// The absorbed encoding must be a whole number of eight-byte words
    /// ([`WORD_BYTES`]), matching
    /// [`Transcript::append`](crate::Transcript::append); values whose
    /// canonical encodings are shorter than a word go through
    /// [`send_values`](Self::send_values), which zero-pads once at the end.
    ///
    /// This is not spongefish's inherent `ProverState::prover_message`, which
    /// writes the absorbed encoding to the NARG string: for a [`BytesMsg`]
    /// that is the padded form, which the verifier's [`FromNarg`] does not
    /// read. The distinct name keeps the inherent method from shadowing this
    /// one on a concrete `ProverState`.
    ///
    /// # Panics
    /// In debug builds, if the absorbed encoding's length is not a multiple of
    /// eight.
    ///
    /// [`BytesMsg`]: crate::BytesMsg
    /// [`FromNarg`]: spongefish::FromNarg
    fn send<M: NargMessage + ?Sized>(&mut self, msg: &M);

    /// Sends `values` as one prover message: canonical little-endian bytes
    /// concatenated in the NARG string, and absorbed as the same bytes
    /// zero-padded once at the end to a word (matching
    /// [`Transcript::append_values`](crate::Transcript::append_values)).
    ///
    /// The verifier's schedule must fix `values.len()` from bound data and read
    /// it with
    /// [`VerifierTranscript::receive_values`](crate::VerifierTranscript::receive_values).
    /// An empty slice sends and absorbs nothing.
    fn send_values<F: CanonicalBytes>(&mut self, values: &[F]) {
        if !values.is_empty() {
            self.send(&FieldValues(values));
        }
    }

    /// Bytes accumulated in the NARG so far.
    fn narg_string(&self) -> &[u8];

    /// Borrow the private RNG without touching the public transcript.
    #[cfg(feature = "prover-coins")]
    fn coins(&mut self) -> ProverCoins<'_>;

    /// Mix a 32-byte hedge into the private RNG only.
    fn mix_entropy(&mut self, data: &[u8; 32]);

    /// An owned callback that writes into its second argument the bytes the
    /// transcript would squeeze right after absorbing its first, a candidate
    /// prover message in its absorbed form. The transcript is unchanged, and
    /// the callback holds a copy of the public sponge only: no private
    /// randomness, no proof bytes. This is the extension oracle of
    /// state-restoration soundness, shaped like spongefish's
    /// `ProverState::verifier_message_oracle` (arkworks-rs/spongefish#306),
    /// which is not in the published 0.8.0.
    ///
    /// A prover uses it to search over the next prover message, a
    /// proof-of-work nonce or a retry counter whose following challenges must
    /// satisfy a prover-side condition, and then sends the chosen message
    /// through the ordinary calls.
    ///
    /// Needs the `prover-grinding` feature, which enables spongefish's
    /// `yolocrypto` to copy the sponge state.
    #[cfg(feature = "prover-grinding")]
    fn verifier_message_oracle(&self) -> impl Fn(&[u8], &mut [u8]) + Clone + use<Self>;

    /// A proof of work of `bits` bits whose nonce goes into the NARG string.
    ///
    /// For `bits == 0` this does nothing. For `1 <= bits <= MAX_POW_BITS`, the
    /// prover sends the least nonce below `2^(bits + 7)` for which the low
    /// `bits` bits of the next eight squeezed bytes, read as a little-endian
    /// `u64`, are zero, and squeezes those bytes. The nonce is one prover
    /// message: canonical LEB128 in the NARG string, one `u64` LE word in the
    /// sponge.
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
    /// # Errors
    /// Returns `VerificationError`, before touching the transcript, if
    /// `bits > MAX_POW_BITS` or the nonce search exhausts the nonce space
    /// (probability at most `e^-128` for an ideal sponge). Also returns it,
    /// after the nonce is sent, if the real check disagrees with the search;
    /// that means the sponge's absorb is not what the oracle replays, a bug.
    #[cfg(feature = "prover-grinding")]
    #[cfg_attr(feature = "test-utils", track_caller)]
    fn grind(&mut self, bits: u32) -> Result<(), VerificationError>;

    /// A proof of work of `bits` bits whose nonce the proof carries outside the
    /// NARG string. Returns that nonce, or `None` for `bits == 0`, which leaves
    /// the transcript unchanged.
    ///
    /// The nonce is the least one below `2^(bits + 7)` that passes
    /// [`check_public_grind`](crate::Transcript::check_public_grind), which is
    /// then applied to this transcript.
    ///
    /// # Errors
    /// As [`grind`](Self::grind).
    #[cfg(feature = "prover-grinding")]
    fn public_grind(&mut self, bits: u32) -> Result<Option<u64>, VerificationError>;
}

/// Parallel proof-of-work search for transcripts with a `Sync` public sponge.
///
/// The parallel methods select the same least nonce as the serial methods.
/// They use a sequential search for small difficulties, when worker threads
/// are unavailable, or on targets without native 64-bit atomics. Outside a
/// Rayon pool, they use a separate cached pool. If its first startup fails,
/// later calls outside Rayon use serial search as well.
///
/// Each trial must replay independently from a cloned public sponge and
/// produce the same bytes on any worker.
#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
pub trait ParallelProverTranscript: ProverTranscript {
    /// Run [`ProverTranscript::grind`] with a parallel nonce search when possible.
    ///
    /// # Errors
    /// As [`ProverTranscript::grind`].
    fn grind_parallel(&mut self, bits: u32) -> Result<(), VerificationError>;

    /// Run [`ProverTranscript::public_grind`] with a parallel nonce search when possible.
    ///
    /// # Errors
    /// As [`ProverTranscript::public_grind`].
    fn public_grind_parallel(&mut self, bits: u32) -> Result<Option<u64>, VerificationError>;
}

/// A prover transcript that a prover builds itself, bound to the same
/// instance its verifier binds: from the session and the public statement, as
/// `prover_transcript` does under the `prover-entropy` feature.
///
/// Seeded initialization exists only in this crate's unit tests. Even a
/// downstream test cannot call it through its production dependency:
///
/// ```compile_fail,E0599
/// use jolt_transcript::{ProverInit, ProverState, Shake128};
/// let _ = ProverState::<Shake128>::init_seeded(&[0; 32], &[0u8; 32], [7; 32]);
/// ```
pub trait ProverInit: ProverTranscript + Sized {
    /// The transcript bound to `session` and `statement`.
    fn init(session: &[u8; TAG_BYTES], statement: &(impl Encoding + ?Sized)) -> Self;

    /// Initialize deterministic private coins for unit tests only.
    /// Reusing a seed for real proofs compromises zero knowledge.
    #[cfg(test)]
    fn init_seeded(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        seed: [u8; 32],
    ) -> Self;
}

#[cfg(feature = "prover-entropy")]
impl<H> ProverInit for JoltProverState<H>
where
    H: DuplexSpongeInit<U = u8> + ProverSponge,
{
    fn init(session: &[u8; TAG_BYTES], statement: &(impl Encoding + ?Sized)) -> Self {
        prover_transcript::<H>(session, statement)
    }

    #[cfg(test)]
    fn init_seeded(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        seed: [u8; 32],
    ) -> Self {
        use crate::session_id;
        use crate::setup::Instance;

        Self::new_with_seed(&session_id(), &Instance { session, statement }, seed)
    }
}

impl<H, R> ProverTranscript for ProverState<H, R>
where
    H: ProverSponge<U = u8>,
    R: DuplexSpongeInit<U = u8> + Send,
{
    fn send<M: NargMessage + ?Sized>(&mut self, msg: &M) {
        ProverState::prover_message_with(
            self,
            msg,
            |msg| {
                let encoded = msg.encode();
                debug_assert_eq!(
                    encoded.as_ref().len() % WORD_BYTES,
                    0,
                    "ProverTranscript::send needs a whole number of words; pad to a multiple of WORD_BYTES"
                );
                encoded
            },
            |msg, narg| {
                msg.write_narg(narg);
            },
        );
    }

    fn narg_string(&self) -> &[u8] {
        ProverState::narg_string(self)
    }

    #[cfg(feature = "prover-coins")]
    fn coins(&mut self) -> ProverCoins<'_> {
        ProverCoins::new(self.rng())
    }

    fn mix_entropy(&mut self, data: &[u8; 32]) {
        ProverState::mix_entropy(self, data);
    }

    #[cfg(feature = "prover-grinding")]
    fn verifier_message_oracle(&self) -> impl Fn(&[u8], &mut [u8]) + Clone + use<H, R> {
        prepared_oracle(self.duplex_sponge_state.clone())
    }

    #[cfg(feature = "prover-grinding")]
    fn grind(&mut self, bits: u32) -> Result<(), VerificationError> {
        grind_with(self, bits, |pow, sponge| {
            pow.search(prepared_oracle(sponge))
        })
    }

    #[cfg(feature = "prover-grinding")]
    fn public_grind(&mut self, bits: u32) -> Result<Option<u64>, VerificationError> {
        public_grind_with(self, bits, |pow, sponge| {
            pow.search(prepared_oracle(sponge))
        })
    }
}

#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
impl<H, R> ParallelProverTranscript for ProverState<H, R>
where
    H: ProverSponge<U = u8> + Sync,
    R: DuplexSpongeInit<U = u8> + Send,
{
    fn grind_parallel(&mut self, bits: u32) -> Result<(), VerificationError> {
        grind_with(self, bits, |pow, sponge| {
            pow.search_parallel(prepared_oracle(sponge))
        })
    }

    fn public_grind_parallel(&mut self, bits: u32) -> Result<Option<u64>, VerificationError> {
        public_grind_parallel(self, bits)
    }
}

#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
pub(crate) fn public_grind_parallel<H, R>(
    prover: &mut ProverState<H, R>,
    bits: u32,
) -> Result<Option<u64>, VerificationError>
where
    H: ProverSponge<U = u8> + Sync,
    R: DuplexSpongeInit<U = u8>,
{
    public_grind_with(prover, bits, |pow, sponge| {
        pow.search_parallel(prepared_oracle(sponge))
    })
}

#[cfg(feature = "prover-grinding")]
fn prepared_oracle<H: DuplexSpongeInterface<U = u8>>(
    prepared: H,
) -> impl Fn(&[u8], &mut [u8]) + Clone + use<H> {
    move |candidate, output| evaluate_on_clone(&prepared, candidate, output)
}

#[cfg(feature = "prover-grinding")]
fn grind_with<H, R>(
    prover: &mut ProverState<H, R>,
    bits: u32,
    search: impl FnOnce(SpongePow, H) -> Option<u64>,
) -> Result<(), VerificationError>
where
    H: DuplexSpongeInterface<U = u8>,
    R: DuplexSpongeInit<U = u8> + Send,
{
    if bits == 0 {
        return Ok(());
    }
    let pow = SpongePow::new(bits).ok_or(VerificationError)?;
    let nonce = search(pow, prover.duplex_sponge_state.clone()).ok_or(VerificationError)?;
    ProverState::prover_message_with(
        prover,
        &nonce,
        |&nonce| nonce_word(nonce),
        |&nonce, narg| narg.extend_from_slice(Leb128::new(nonce).as_bytes()),
    );
    if pow.accepts(&prover.squeeze_array::<CHECK_BYTES>()) {
        Ok(())
    } else {
        Err(VerificationError)
    }
}

#[cfg(feature = "prover-grinding")]
fn public_grind_with<H, R>(
    prover: &mut ProverState<H, R>,
    bits: u32,
    search: impl FnOnce(SpongePow, H) -> Option<u64>,
) -> Result<Option<u64>, VerificationError>
where
    H: ProverSponge<U = u8>,
    R: DuplexSpongeInit<U = u8>,
{
    if bits == 0 {
        return Ok(None);
    }
    let pow = SpongePow::new(bits).ok_or(VerificationError)?;
    let nonce = prover
        .duplex_sponge_state
        .search_pow_with(pow, search)
        .ok_or(VerificationError)?;
    prover.check_public_grind(bits, Some(nonce))?;
    Ok(Some(nonce))
}
