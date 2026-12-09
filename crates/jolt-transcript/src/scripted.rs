//! Scripted challenges, transcript event recording, and native replay for tests.

use std::borrow::{Borrow, BorrowMut};
use std::collections::VecDeque;
#[cfg(feature = "prover-grinding")]
use std::mem;
use std::panic::Location;

use crate::codec::{read_values, FieldValues};
#[cfg(feature = "prover-grinding")]
use crate::pow::SpongePow;
use crate::pow::{nonce_word, CHECK_BYTES};
#[cfg(feature = "prover-entropy")]
use crate::prover::ProverSponge;
#[cfg(feature = "prover-grinding")]
use crate::public_trial::sealed::TrialState;
use crate::transcript::sealed::{Sealed, SealedField};
use crate::verifier::check_grind_with;
#[cfg(feature = "prover-grinding")]
use crate::PowSponge;
#[cfg(feature = "prover-coins")]
use crate::ProverCoins;
#[cfg(any(feature = "prover-entropy", feature = "prover-grinding"))]
use crate::{ChallengeCodec, ProverState, UniformBytes};
use crate::{
    ChallengeSetSize, CheckedTranscript, FieldTranscript, NargMessage, ProverInit,
    ProverTranscript, VerifierInit, VerifierTranscript, TAG_BYTES,
};
use jolt_field::CanonicalEncoding;
#[cfg(feature = "prover-entropy")]
use spongefish::SessionId;
use spongefish::{
    DuplexSpongeInit, DuplexSpongeInterface, Encoding, FromNarg, VerificationError, VerifierState,
};

/// One sponge operation a [`ScriptedTranscript`] saw, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranscriptEvent<F> {
    /// A public or prover message, as its encoded bytes.
    Absorb(Vec<u8>),
    /// A squeeze of this many bytes, such as a proof-of-work check or a tape
    /// from which the codec could not decode challenges.
    Squeeze(usize),
    /// One challenge draw and the values it returned.
    Challenges(Vec<F>),
}

/// A field draw attempted through a [`ScriptedTranscript`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedDraw {
    /// Position in [`ScriptedTranscript::events`] immediately before the draw.
    pub event: usize,
    /// Number of field elements the caller requested from the sponge.
    pub fields: usize,
    /// Call site of the field-transcript operation.
    pub caller: &'static Location<'static>,
}

/// A proof-of-work step observed by the transcript.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordedGrind {
    /// Position in [`ScriptedTranscript::events`] immediately before the grind.
    pub event: usize,
    /// Requested difficulty in bits.
    pub bits: u32,
    /// The nonce if the step absorbed one.
    pub nonce: Option<u64>,
    /// Call site of the proof-of-work operation.
    pub caller: &'static Location<'static>,
}

/// What a [`ScriptedTranscript`] does with the challenges of each draw.
/// To use a script in a public trial, its clone must copy mutable script
/// state independently so rollback also restores the script's position.
pub trait Script<F> {
    /// Whether the transcript declares its challenge set as `2^256`, which
    /// makes every difficulty from
    /// [`grind_bits_for_loss`](crate::grind_bits_for_loss) 0 so proofs carry
    /// no nonces. Otherwise it declares the wrapped transcript's set.
    const UNPRICED: bool;

    /// Sees the challenges the wrapped transcript drew for one draw, and may
    /// replace them.
    fn draw(&mut self, challenges: &mut [F]);

    /// Sees the bytes of a squeeze outside a challenge draw, such as a
    /// proof-of-work check, and may replace them. By default it keeps them.
    fn check_bytes(&mut self, _bytes: &mut [u8]) {}

    /// May replace the bytes of a public message or a prover message the
    /// verifier reads. Also sees the statement when initialized through
    /// [`ProverInit`] or [`VerifierInit`]. By default it keeps the bytes.
    fn absorb_bytes(&mut self, _bytes: &mut Vec<u8>) {}
}

/// Bytes absorbed as they are: the encoding of a message a [`Script`] saw.
struct Absorbed<'a>(&'a [u8]);

impl Encoding for Absorbed<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0
    }
}

/// A queue of challenges that replace the drawn ones, in order, while it
/// lasts. Unpriced.
impl<F> Script<F> for VecDeque<F> {
    const UNPRICED: bool = true;

    fn draw(&mut self, challenges: &mut [F]) {
        for challenge in challenges {
            match self.pop_front() {
                Some(scripted) => *challenge = scripted,
                None => break,
            }
        }
    }
}

/// A script that preserves the native challenges and challenge set size.
#[derive(Clone, Default)]
pub struct KeepChallenges;

impl<F> Script<F> for KeepChallenges {
    const UNPRICED: bool = false;

    fn draw(&mut self, _challenges: &mut [F]) {}
}

/// `T` whose challenges pass through a [`Script`]: by default a queue of
/// replacement values, with the challenge set declared as `2^256`.
///
/// The wrapper logs field draws, absorbs, squeezes, and NARG grinds. For a
/// field draw it takes the values from `T` and hands them to the script, which
/// may replace them. With the default script the declared challenge set makes
/// every difficulty from
/// [`grind_bits_for_loss`](crate::grind_bits_for_loss) 0, so proofs carry no
/// nonces.
///
/// The script can replace other bytes passed through the wrapper's absorb
/// and squeeze operations. NARG grinds run on `T` directly and record the
/// nonce absorb and check squeeze.
///
/// Tests use it to choose challenges, to compare absorb orders, to record and
/// replay challenge tapes, and to reach checks that a hand-built proof would
/// otherwise fail at its first proof-of-work step. It can overstate `T`'s
/// challenge set and lets the caller pick challenges, so it gives no soundness
/// and must never back a real proof; the `test-utils` feature that exports it
/// is for dev-dependencies.
pub struct ScriptedTranscript<T, F, S = VecDeque<F>> {
    inner: T,
    script: S,
    events: Vec<TranscriptEvent<F>>,
    draws: Vec<RecordedDraw>,
    grinds: Vec<RecordedGrind>,
    #[cfg(feature = "prover-entropy")]
    origin: Option<ReplayOrigin>,
}

#[cfg(feature = "prover-entropy")]
#[derive(Clone)]
struct ReplayOrigin {
    session: SessionId,
    instance: Vec<u8>,
}

impl<T, F> ScriptedTranscript<T, F> {
    /// `inner` with no script: its own challenges, unpriced.
    pub fn new(inner: T) -> Self {
        Self::with_script(inner, Vec::new())
    }

    /// `inner` whose next challenges are `script`, in order.
    pub fn with_script(inner: T, script: Vec<F>) -> Self {
        Self::scripted_by(inner, script.into())
    }
}

impl<T, F, S> ScriptedTranscript<T, F, S> {
    /// `inner` whose draws pass through `script`.
    pub fn scripted_by(inner: T, script: S) -> Self {
        Self {
            inner,
            script,
            events: Vec::new(),
            draws: Vec::new(),
            grinds: Vec::new(),
            #[cfg(feature = "prover-entropy")]
            origin: None,
        }
    }

    /// The operations so far, in order.
    pub fn events(&self) -> &[TranscriptEvent<F>] {
        &self.events
    }

    /// Combined byte length of the session ID and encoded instance, when
    /// initialized with `from_native_session`.
    pub fn initialization_bytes(&self) -> Option<usize> {
        #[cfg(feature = "prover-entropy")]
        {
            self.origin
                .as_ref()
                .map(|origin| origin.session.as_bytes().len() + origin.instance.len())
        }
        #[cfg(not(feature = "prover-entropy"))]
        {
            None
        }
    }

    /// Field draw attempts, including zero-length draws.
    pub fn draws(&self) -> &[RecordedDraw] {
        &self.draws
    }

    /// Proof-of-work attempts, including public and zero-difficulty calls.
    pub fn grinds(&self) -> &[RecordedGrind] {
        &self.grinds
    }

    /// The bytes of each absorbed message so far, in order.
    pub fn absorbed(&self) -> Vec<&[u8]> {
        self.events
            .iter()
            .filter_map(|event| match event {
                TranscriptEvent::Absorb(bytes) => Some(bytes.as_slice()),
                TranscriptEvent::Squeeze(_) | TranscriptEvent::Challenges(_) => None,
            })
            .collect()
    }

    /// Borrows the script at its current position.
    pub fn script(&self) -> &S {
        &self.script
    }

    /// Borrows the current wrapped transcript.
    pub fn inner(&self) -> &T {
        &self.inner
    }

    /// The wrapped transcript.
    pub fn into_inner(self) -> T {
        self.inner
    }

    fn record_grind_site(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
        caller: &'static Location<'static>,
    ) {
        self.grinds.push(RecordedGrind {
            event: self.events.len(),
            bits,
            nonce,
            caller,
        });
    }

    fn record_grind(&mut self, bits: u32, nonce: Option<u64>, caller: &'static Location<'static>) {
        self.record_grind_site(bits, nonce, caller);
        if let Some(nonce) = nonce {
            self.events
                .push(TranscriptEvent::Absorb(nonce_word(nonce).to_vec()));
            self.events.push(TranscriptEvent::Squeeze(CHECK_BYTES));
        }
    }
}

#[cfg(feature = "prover-entropy")]
impl<H, F, S> ScriptedTranscript<ProverState<H>, F, S>
where
    H: DuplexSpongeInit<U = u8> + UniformBytes + ProverSponge,
    F: ChallengeCodec,
{
    /// Starts from a native spongefish session and retains its initialization inputs for replay.
    ///
    /// # Panics
    /// If the encoded instance is empty or the OS entropy source fails.
    pub fn from_native_session(
        session: &SessionId,
        instance: &(impl Encoding + ?Sized),
        script: S,
    ) -> Self {
        let instance = instance.encode().as_ref().to_vec();
        let mut transcript =
            Self::scripted_by(ProverState::new(session, &Absorbed(&instance)), script);
        transcript.origin = Some(ReplayOrigin {
            session: *session,
            instance,
        });
        transcript
    }

    /// Replays `events()[..end]` on a fresh prover. The replay reconstructs the
    /// recorded public sponge effects, with fresh private coins and an empty
    /// NARG string. Operations that bypass the log are absent from the replay.
    ///
    /// # Panics
    /// If the transcript lacks a native session, `end` exceeds the log length,
    /// a recorded draw cannot be replayed, or the OS entropy source fails.
    #[expect(clippy::expect_used, reason = "invalid replay prefixes fail the test")]
    pub fn inner_at(&self, end: usize) -> ProverState<H> {
        let origin = self.origin.as_ref().expect("replay needs a native session");
        let mut inner = ProverState::new(&origin.session, &Absorbed(&origin.instance));
        for event in self
            .events
            .get(..end)
            .expect("replay index lies inside log")
        {
            match event {
                TranscriptEvent::Absorb(bytes) => inner.public_message(&Absorbed(bytes)),
                TranscriptEvent::Squeeze(len) => inner.verifier_message_as(*len, |_| ()),
                TranscriptEvent::Challenges(values) => {
                    drop(
                        FieldTranscript::<F>::challenge_vector(&mut inner, values.len())
                            .expect("recorded draw can be replayed"),
                    );
                }
            }
        }
        inner
    }

    /// Replays all recorded public sponge effects and clones the current script and logs.
    ///
    /// # Panics
    /// As [`inner_at`](Self::inner_at).
    pub fn fork(&self) -> Self
    where
        F: Clone,
        S: Clone,
    {
        Self {
            inner: self.inner_at(self.events.len()),
            script: self.script.clone(),
            events: self.events.clone(),
            draws: self.draws.clone(),
            grinds: self.grinds.clone(),
            origin: self.origin.clone(),
        }
    }
}

/// The wrapped state, for a protocol that runs on it directly, such as an
/// embedded opening argument. Its operations bypass the script and the log.
impl<T, F, S> Borrow<T> for ScriptedTranscript<T, F, S> {
    fn borrow(&self) -> &T {
        &self.inner
    }
}

impl<T, F, S> BorrowMut<T> for ScriptedTranscript<T, F, S> {
    fn borrow_mut(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<'a, H: DuplexSpongeInterface, F, S> From<ScriptedTranscript<VerifierState<'a, H>, F, S>>
    for VerifierState<'a, H>
{
    fn from(transcript: ScriptedTranscript<VerifierState<'a, H>, F, S>) -> Self {
        transcript.inner
    }
}

impl<T: Sealed, F, S: Script<F>> Sealed for ScriptedTranscript<T, F, S> {
    fn record_public_grind(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
        caller: &'static Location<'static>,
    ) {
        self.record_grind_site(bits, nonce, caller);
    }

    fn absorb<M: Encoding + ?Sized>(&mut self, message: &M) {
        let mut bytes = message.encode().as_ref().to_vec();
        self.script.absorb_bytes(&mut bytes);
        self.inner.absorb(&Absorbed(&bytes));
        self.events.push(TranscriptEvent::Absorb(bytes));
    }

    fn squeeze<U>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> U) -> U {
        self.events.push(TranscriptEvent::Squeeze(len));
        let script = &mut self.script;
        self.inner.squeeze(len, |bytes| {
            let mut bytes = bytes.to_vec();
            script.check_bytes(&mut bytes);
            decode(&bytes)
        })
    }

    fn require(&mut self, ok: bool) -> Result<(), VerificationError> {
        self.inner.require(ok)
    }
}

#[cfg(feature = "prover-grinding")]
impl<T: TrialState, F, S: Clone> TrialState for ScriptedTranscript<T, F, S> {
    type Checkpoint = (T::Checkpoint, S, usize, usize, usize);

    fn start_trial(&mut self) -> Self::Checkpoint {
        let script = self.script.clone();
        (
            self.inner.start_trial(),
            mem::replace(&mut self.script, script),
            self.events.len(),
            self.draws.len(),
            self.grinds.len(),
        )
    }

    fn restore(&mut self, (inner, script, events, draws, grinds): Self::Checkpoint) {
        self.inner.restore(inner);
        self.script = script;
        self.events.truncate(events);
        self.draws.truncate(draws);
        self.grinds.truncate(grinds);
    }
}

impl<T, F, S> SealedField<F> for ScriptedTranscript<T, F, S>
where
    T: FieldTranscript<F>,
    F: Clone,
    S: Script<F>,
{
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        T::draw_bytes(len)
    }

    #[cfg(all(feature = "prover-grinding", feature = "parallel"))]
    #[track_caller]
    fn grind_public_nonce_with_workers(
        &mut self,
        bits: u32,
    ) -> Option<Result<Option<u64>, VerificationError>> {
        let result = self.inner.grind_public_nonce_with_workers(bits)?;
        if let Ok(nonce) = result {
            self.record_grind(bits, nonce, Location::caller());
        }
        Some(result)
    }
}
impl<T: CheckedTranscript, F, S: Script<F>> CheckedTranscript for ScriptedTranscript<T, F, S> {}

impl<T, F, S> FieldTranscript<F> for ScriptedTranscript<T, F, S>
where
    T: FieldTranscript<F>,
    F: Clone,
    S: Script<F>,
{
    fn challenge_set() -> ChallengeSetSize {
        if S::UNPRICED {
            ChallengeSetSize::power_of_two(256)
        } else {
            T::challenge_set()
        }
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        self.draws.push(RecordedDraw {
            event: self.events.len(),
            fields: len,
            caller: Location::caller(),
        });
        // A poisoned verifier rejects an otherwise admitted draw before squeezing.
        let can_draw = self.inner.require(true).is_ok();
        let Ok(mut challenges) = self.inner.challenge_vector(len) else {
            if let (true, Ok(bytes @ 1..)) = (can_draw, T::draw_bytes(len)) {
                self.events.push(TranscriptEvent::Squeeze(bytes));
            }
            return Err(VerificationError);
        };
        self.script.draw(&mut challenges);
        self.events
            .push(TranscriptEvent::Challenges(challenges.clone()));
        Ok(challenges)
    }
}

impl<T: ProverTranscript, F, S: Script<F>> ProverTranscript for ScriptedTranscript<T, F, S> {
    fn send<M: NargMessage + ?Sized>(&mut self, msg: &M) {
        self.events
            .push(TranscriptEvent::Absorb(msg.encode().as_ref().to_vec()));
        self.inner.send(msg);
    }

    fn narg_string(&self) -> &[u8] {
        self.inner.narg_string()
    }

    #[cfg(feature = "prover-coins")]
    fn coins(&mut self) -> ProverCoins<'_> {
        self.inner.coins()
    }

    fn mix_entropy(&mut self, data: &[u8; 32]) {
        self.inner.mix_entropy(data);
    }

    #[cfg(feature = "prover-grinding")]
    fn verifier_message_oracle(&self) -> impl Fn(&[u8], &mut [u8]) + Clone + use<T, F, S> {
        self.inner.verifier_message_oracle()
    }

    #[cfg(feature = "prover-grinding")]
    fn grind(&mut self, bits: u32) -> Result<(), VerificationError> {
        let start = self.inner.narg_string().len();
        let result = self.inner.grind(bits);
        let mut bytes = self.inner.narg_string().iter().skip(start).copied();
        let nonce = SpongePow::new(bits).and_then(|pow| {
            pow.read_nonce(|| bytes.next().ok_or(VerificationError))
                .ok()
                .flatten()
        });
        self.record_grind(bits, nonce, Location::caller());
        result
    }

    #[cfg(feature = "prover-grinding")]
    #[track_caller]
    fn public_grind(&mut self, bits: u32) -> Result<Option<u64>, VerificationError> {
        let nonce = self.inner.public_grind(bits)?;
        self.record_grind(bits, nonce, Location::caller());
        Ok(nonce)
    }
}

/// A test transcript that recomputes public work so replay can reach checks
/// after a change to an earlier public message. Use
/// [`Transcript::check_submitted_public_grind`](crate::Transcript::check_submitted_public_grind)
/// to test the submitted nonce itself.
#[cfg(feature = "prover-grinding")]
pub struct RegrindingTranscript<H: PowSponge>(ProverState<H>);

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge> RegrindingTranscript<H> {
    /// Wraps an initialized prover to replay with the same session and statement.
    pub fn new(inner: ProverState<H>) -> Self {
        Self(inner)
    }

    /// Borrows the public sponge so a test can inspect its state or work counters.
    pub fn sponge(&self) -> &H {
        &self.0.duplex_sponge_state
    }
}

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge> Sealed for RegrindingTranscript<H> {
    fn absorb<M: Encoding + ?Sized>(&mut self, message: &M) {
        self.0.absorb(message);
    }

    fn squeeze<U>(&mut self, len: usize, decode: impl FnOnce(&[u8]) -> U) -> U {
        self.0.squeeze(len, decode)
    }

    fn squeeze_array<const N: usize>(&mut self) -> [u8; N] {
        self.0.squeeze_array()
    }

    fn require(&mut self, ok: bool) -> Result<(), VerificationError> {
        self.0.require(ok)
    }

    fn regrind_public(&mut self, bits: u32) -> Option<Result<(), VerificationError>> {
        Some(self.0.public_grind(bits).map(|_| ()))
    }
}

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge + UniformBytes, F: ChallengeCodec> SealedField<F> for RegrindingTranscript<H> {
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        <ProverState<H> as SealedField<F>>::draw_bytes(len)
    }

    #[cfg(feature = "parallel")]
    fn grind_public_nonce_with_workers(
        &mut self,
        bits: u32,
    ) -> Option<Result<Option<u64>, VerificationError>> {
        <ProverState<H> as SealedField<F>>::grind_public_nonce_with_workers(&mut self.0, bits)
    }
}

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge + UniformBytes, F: ChallengeCodec> FieldTranscript<F>
    for RegrindingTranscript<H>
{
    fn challenge_set() -> ChallengeSetSize {
        F::challenge_set_size()
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        self.0.challenge_vector(len)
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        self.0.challenge()
    }
}

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge> CheckedTranscript for RegrindingTranscript<H> {}

#[cfg(feature = "prover-grinding")]
impl<H: PowSponge> ProverTranscript for RegrindingTranscript<H> {
    fn send<M: NargMessage + ?Sized>(&mut self, message: &M) {
        self.0.send(message);
    }

    fn narg_string(&self) -> &[u8] {
        self.0.narg_string()
    }

    #[cfg(feature = "prover-coins")]
    fn coins(&mut self) -> ProverCoins<'_> {
        self.0.coins()
    }

    fn mix_entropy(&mut self, data: &[u8; 32]) {
        self.0.mix_entropy(data);
    }

    fn verifier_message_oracle(&self) -> impl Fn(&[u8], &mut [u8]) + Clone + use<H> {
        self.0.verifier_message_oracle()
    }

    fn grind(&mut self, bits: u32) -> Result<(), VerificationError> {
        self.0.grind(bits)
    }

    fn public_grind(&mut self, bits: u32) -> Result<Option<u64>, VerificationError> {
        self.0.public_grind(bits)
    }
}

impl<H, F, S> VerifierTranscript for ScriptedTranscript<VerifierState<'_, H>, F, S>
where
    H: DuplexSpongeInterface<U = u8>,
    S: Script<F>,
{
    fn prover_message<M: Encoding + FromNarg>(&mut self) -> Result<M, VerificationError> {
        let script = &mut self.script;
        let mut absorbed = Vec::new();
        let message = self.inner.prover_message_with(M::from_narg, |message| {
            absorbed = message.encode().as_ref().to_vec();
            script.absorb_bytes(&mut absorbed);
            absorbed.clone()
        })?;
        self.events.push(TranscriptEvent::Absorb(absorbed));
        Ok(message)
    }

    fn receive_values<V: CanonicalEncoding>(
        &mut self,
        len: usize,
    ) -> Result<Vec<V>, VerificationError> {
        if len == 0 {
            return self.inner.require(true).map(|()| Vec::new());
        }
        let script = &mut self.script;
        let mut absorbed = Vec::new();
        let values = self.inner.prover_message_with(
            |reader| read_values::<V>(reader, len),
            |values| {
                absorbed = FieldValues(values).encode().as_ref().to_vec();
                script.absorb_bytes(&mut absorbed);
                absorbed.clone()
            },
        )?;
        self.events.push(TranscriptEvent::Absorb(absorbed));
        Ok(values)
    }

    fn check_grind(&mut self, bits: u32) -> Result<(), VerificationError> {
        let mut nonce = None;
        let result = check_grind_with(&mut self.inner, bits, |value| nonce = Some(value));
        self.record_grind(bits, nonce, Location::caller());
        result
    }

    fn check_eof(self) -> Result<(), VerificationError> {
        self.inner.check_eof()
    }
}

impl<'a, H, F, S> VerifierInit<'a> for ScriptedTranscript<VerifierState<'a, H>, F, S>
where
    H: DuplexSpongeInit<U = u8>,
    S: Script<F> + Default,
{
    fn init(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        narg: &'a [u8],
    ) -> Self {
        let mut script = S::default();
        let statement = scripted_statement(&mut script, statement);
        Self::scripted_by(
            <VerifierState<'a, H> as VerifierInit<'a>>::init(session, &Absorbed(&statement), narg),
            script,
        )
    }
}

impl<T: ProverInit, F, S: Script<F> + Default> ProverInit for ScriptedTranscript<T, F, S> {
    fn init(session: &[u8; TAG_BYTES], statement: &(impl Encoding + ?Sized)) -> Self {
        let mut script = S::default();
        let statement = scripted_statement(&mut script, statement);
        Self::scripted_by(T::init(session, &Absorbed(&statement)), script)
    }

    #[cfg(test)]
    fn init_seeded(
        session: &[u8; TAG_BYTES],
        statement: &(impl Encoding + ?Sized),
        seed: [u8; 32],
    ) -> Self {
        let mut script = S::default();
        let statement = scripted_statement(&mut script, statement);
        Self::scripted_by(T::init_seeded(session, &Absorbed(&statement), seed), script)
    }
}

/// The statement's encoding after `script` has seen it, as it is absorbed
/// at initialization.
fn scripted_statement<F>(
    script: &mut impl Script<F>,
    statement: &(impl Encoding + ?Sized),
) -> Vec<u8> {
    let mut bytes = statement.encode().as_ref().to_vec();
    script.absorb_bytes(&mut bytes);
    bytes
}

#[cfg(all(test, feature = "transcript-keccak"))]
#[expect(clippy::unwrap_used, reason = "fixture operations must succeed")]
mod tests {
    use super::*;
    use crate::{session_id, Keccak, RuntimePrimeChallenge, Transcript, RUNTIME_PRIME_WIDE_BYTES};

    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Parity(u8);

    impl RuntimePrimeChallenge for Parity {
        fn modulus() -> u128 {
            2
        }

        fn from_le_bytes_wide(&[low, ..]: &[u8; RUNTIME_PRIME_WIDE_BYTES]) -> Self {
            Self(low & 1)
        }
    }

    #[test]
    fn records_draws_at_protocol_call_sites() {
        let verifier = VerifierState::<Keccak>::new(&session_id(), &17u64, &[]);
        let mut transcript =
            ScriptedTranscript::<_, Parity, _>::scripted_by(verifier, KeepChallenges);
        assert_eq!(transcript.initialization_bytes(), None);
        transcript.append(&23u64);
        let vector_line = line!() + 1;
        let vector = transcript.challenge_vector(3).unwrap();
        let empty_line = line!() + 1;
        let empty = transcript.challenge_vector(0).unwrap();
        let scalar_line = line!() + 1;
        let scalar = transcript.challenge().unwrap();
        assert_eq!(
            transcript.events(),
            [
                TranscriptEvent::Absorb(23u64.to_le_bytes().to_vec()),
                TranscriptEvent::Challenges(vector),
                TranscriptEvent::Challenges(empty),
                TranscriptEvent::Challenges(vec![scalar]),
            ]
        );
        assert_eq!(transcript.draws().len(), 3);
        for (draw, (event, fields, line)) in transcript.draws().iter().zip([
            (1, 3, vector_line),
            (2, 0, empty_line),
            (3, 1, scalar_line),
        ]) {
            assert_eq!(
                (
                    draw.event,
                    draw.fields,
                    draw.caller.file(),
                    draw.caller.line()
                ),
                (event, fields, file!(), line)
            );
        }
    }

    #[cfg(feature = "solinas")]
    #[test]
    fn records_one_field_for_challenge_powers() {
        use jolt_field::Prime64Offset59;

        let verifier = VerifierState::<Keccak>::new(&session_id(), &17u64, &[]);
        let mut transcript = ScriptedTranscript::<_, Prime64Offset59>::new(verifier);
        let powers_line = line!() + 1;
        assert_eq!(transcript.challenge_powers(0).unwrap(), []);
        assert_eq!(transcript.draws().len(), 1);
        let draw = transcript.draws().first().unwrap();
        assert_eq!(
            (draw.event, draw.fields, draw.caller.line()),
            (0, 1, powers_line)
        );
    }

    #[test]
    fn records_narg_checks_and_the_absorbed_nonce() {
        let session = session_id();
        let narg = [0x80, 0x01];
        let verifier = VerifierState::<Keccak>::new(&session, &17u64, &narg);
        let mut transcript = ScriptedTranscript::<_, Parity>::new(verifier);
        transcript.append(&23u64);
        let zero_line = line!() + 1;
        transcript.check_grind(0).unwrap();
        let check_line = line!() + 1;
        let result = transcript.check_grind(3);

        let mut native = VerifierState::<Keccak>::new(&session, &17u64, &narg);
        native.append(&23u64);
        assert_eq!(result.is_ok(), native.check_grind(3).is_ok());
        assert_eq!(
            transcript.events(),
            [
                TranscriptEvent::Absorb(23u64.to_le_bytes().to_vec()),
                TranscriptEvent::Absorb(128u64.to_le_bytes().to_vec()),
                TranscriptEvent::Squeeze(8),
            ]
        );
        assert_eq!(transcript.grinds().len(), 2);
        for (grind, (bits, nonce, line)) in transcript
            .grinds()
            .iter()
            .zip([(0, None, zero_line), (3, Some(128), check_line)])
        {
            assert_eq!(
                (
                    grind.event,
                    grind.bits,
                    grind.nonce,
                    grind.caller.file(),
                    grind.caller.line()
                ),
                (1, bits, nonce, file!(), line)
            );
        }
        assert_eq!(transcript.check_eof().is_ok(), result.is_ok());
    }

    #[cfg(feature = "prover-entropy")]
    #[derive(Clone, Default)]
    struct ReplaceMessage(usize);

    #[cfg(feature = "prover-entropy")]
    impl Script<Parity> for ReplaceMessage {
        const UNPRICED: bool = false;

        fn draw(&mut self, challenges: &mut [Parity]) {
            self.0 += 1;
            challenges.fill(Parity(0));
        }

        fn absorb_bytes(&mut self, bytes: &mut Vec<u8>) {
            bytes.copy_from_slice(&19u64.to_le_bytes());
        }
    }

    #[cfg(feature = "prover-entropy")]
    #[test]
    fn native_replay_preserves_the_public_sponge_successor() {
        use crate::BytesMsg;

        let session = session_id();
        let instance = 17u64;
        let message = BytesMsg(b"test".to_vec());
        let mut transcript =
            ScriptedTranscript::<ProverState<Keccak>, Parity, _>::from_native_session(
                &session,
                &instance,
                ReplaceMessage::default(),
            );
        assert_eq!(transcript.initialization_bytes(), Some(40));
        assert_eq!(transcript.events(), []);

        transcript.append(&11u64);
        transcript.send(&message);
        let prefix = transcript.events().len();
        let mut at_prefix = transcript.inner_at(prefix);
        let mut native = ProverState::<Keccak>::new(&session, &instance);
        native.append(&19u64);
        native.send(&message);
        assert_eq!(transcript.inner().narg_string(), native.narg_string());
        assert_eq!(at_prefix.narg_string(), b"");
        assert_eq!(
            transcript.absorbed().first().copied(),
            Some(19u64.to_le_bytes().as_slice())
        );

        assert_eq!(
            transcript.challenge_vector(3).unwrap(),
            [Parity(0), Parity(0), Parity(0)]
        );
        drop(FieldTranscript::<Parity>::challenge_vector(&mut at_prefix, 3).unwrap());
        drop(FieldTranscript::<Parity>::challenge_vector(&mut native, 3).unwrap());
        let fork = transcript.fork();
        assert_eq!(fork.events(), transcript.events());
        assert_eq!(fork.draws(), transcript.draws());
        assert_eq!(fork.initialization_bytes(), Some(40));
        assert_eq!(fork.script().0, 1);
        let expected = native.verifier_message::<[u8; 32]>();
        assert_eq!(at_prefix.verifier_message::<[u8; 32]>(), expected);
        assert_eq!(fork.into_inner().verifier_message::<[u8; 32]>(), expected);
        assert_eq!(
            transcript.into_inner().verifier_message::<[u8; 32]>(),
            expected
        );
    }

    #[cfg(all(feature = "prover-entropy", feature = "solinas"))]
    #[test]
    fn native_replay_keeps_the_tape_consumed_by_a_failed_draw() {
        use crate::challenge::test_codec::ExhaustedPrime64;

        let session = session_id();
        let mut transcript =
            ScriptedTranscript::<ProverState<Keccak>, ExhaustedPrime64, _>::from_native_session(
                &session,
                &17u64,
                KeepChallenges,
            );
        assert!(transcript.challenge_vector(1).is_err());
        assert!(transcript.challenge_vector(usize::MAX).is_err());
        assert_eq!(transcript.events().len(), 1);
        assert_eq!(transcript.draws().len(), 2);
        let mut replay = transcript.inner_at(1);
        let expected = transcript.into_inner().verifier_message::<[u8; 32]>();
        assert_eq!(replay.verifier_message::<[u8; 32]>(), expected);

        let native = VerifierState::<Keccak>::new(&session, &17u64, &[]);
        let mut verifier =
            ScriptedTranscript::<_, ExhaustedPrime64, _>::scripted_by(native, KeepChallenges);
        assert!(verifier.challenge_vector(1).is_err());
        assert!(verifier.challenge_vector(1).is_err());
        assert_eq!(verifier.events().len(), 1);
        assert_eq!(verifier.draws().len(), 2);
        assert!(verifier.check_eof().is_err());
    }

    // keep: (d) native replay preserves public proof-of-work effects.
    #[cfg(all(feature = "prover-entropy", feature = "prover-grinding"))]
    #[test]
    fn public_grinds_record_and_replay_the_same_successor() {
        use crate::PublicTrialTranscript;

        let mut prover = ScriptedTranscript::<ProverState<Keccak>, Parity, _>::from_native_session(
            &session_id(),
            &17u64,
            KeepChallenges,
        );
        let nonce = prover.public_grind(3).unwrap();
        let field_nonce = prover.grind_public_nonce(3).unwrap();
        let trial_nonce = prover.fork().public_grind(3).unwrap();
        prover
            .public_trial(|trial| trial.check_submitted_public_grind(3, trial_nonce))
            .unwrap();
        assert!(nonce.is_some() && field_nonce.is_some() && trial_nonce.is_some());
        assert_eq!(prover.narg_string(), []);
        assert_eq!(
            prover
                .grinds()
                .iter()
                .map(|grind| grind.nonce)
                .collect::<Vec<_>>(),
            [nonce, field_nonce, trial_nonce]
        );

        let native = VerifierState::<Keccak>::new(&session_id(), &17u64, prover.narg_string());
        let mut verifier = ScriptedTranscript::<_, Parity, _>::scripted_by(native, KeepChallenges);
        verifier.check_public_grind(3, nonce).unwrap();
        verifier
            .check_submitted_public_grind(3, field_nonce)
            .unwrap();
        verifier.check_public_grind(3, trial_nonce).unwrap();
        assert_eq!(verifier.events(), prover.events());
        assert_eq!(
            verifier
                .grinds()
                .iter()
                .map(|grind| (grind.event, grind.bits, grind.nonce))
                .collect::<Vec<_>>(),
            [(0, 3, nonce), (2, 3, field_nonce), (4, 3, trial_nonce)]
        );
        verifier.check_eof().unwrap();

        let fork = prover.fork();
        let expected = prover.into_inner().verifier_message::<[u8; 32]>();
        assert_eq!(fork.into_inner().verifier_message::<[u8; 32]>(), expected);
    }

    #[cfg(all(feature = "prover-entropy", feature = "prover-grinding"))]
    #[test]
    fn prover_grind_records_match_the_narg_verifier_and_replay() {
        let session = session_id();
        let mut prover = ScriptedTranscript::<ProverState<Keccak>, Parity, _>::from_native_session(
            &session,
            &17u64,
            KeepChallenges,
        );
        let mut native = ProverState::<Keccak>::new(&session, &17u64);
        assert_eq!(
            <ScriptedTranscript<ProverState<Keccak>, Parity, KeepChallenges> as FieldTranscript<
                Parity,
            >>::challenge_set(),
            <ProverState<Keccak> as FieldTranscript<Parity>>::challenge_set()
        );
        prover.send(&23u64);
        native.send(&23u64);
        let grind_line = line!() + 1;
        prover.grind(3).unwrap();
        native.grind(3).unwrap();
        assert_eq!(prover.narg_string(), native.narg_string());

        let verifier = VerifierState::<Keccak>::new(&session, &17u64, prover.narg_string());
        let mut verifier =
            ScriptedTranscript::<_, Parity, _>::scripted_by(verifier, KeepChallenges);
        assert_eq!(verifier.prover_message::<u64>().unwrap(), 23);
        verifier.check_grind(3).unwrap();
        assert_eq!(prover.events(), verifier.events());
        assert_eq!(prover.grinds().len(), 1);
        assert_eq!(verifier.grinds().len(), 1);
        let grind = prover.grinds().first().unwrap();
        let check = verifier.grinds().first().unwrap();
        assert_eq!(
            (
                grind.event,
                grind.bits,
                grind.caller.file(),
                grind.caller.line()
            ),
            (1, 3, file!(), grind_line)
        );
        assert!(grind.nonce.is_some());
        assert_eq!(grind.nonce, check.nonce);
        let fork = prover.fork();
        assert_eq!(fork.grinds(), prover.grinds());
        let expected = native.verifier_message::<[u8; 32]>();
        assert_eq!(fork.into_inner().verifier_message::<[u8; 32]>(), expected);
        let mut verifier = verifier.into_inner();
        assert_eq!(verifier.verifier_message::<[u8; 32]>(), expected);
        verifier.check_eof().unwrap();
    }
}

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests index fixture data and assert expected outcomes"
)]
mod pad_payload_tests {
    use super::*;
    use crate::{
        protocol_tag, verifier_transcript, ProverState, Shake128, Transcript,
    };
    use jolt_field::{CanonicalBytes, Prime31Offset19, Ring};

    const SEED: [u8; 32] = [0xA5; 32];

    #[test]
    fn send_and_receive_values_log_padded_absorb_matching_append_values() {
        const SESSION: [u8; TAG_BYTES] = protocol_tag(b"transcript/scripted-values");
        let statement = 11u64;
        let values = [
            Prime31Offset19::from_u64(5),
            Prime31Offset19::from_u64(0x1020_3040),
            Prime31Offset19::from_u64(0x7FFF_FFEC),
        ];
        let expected_narg: Vec<u8> = values
            .iter()
            .flat_map(CanonicalBytes::to_bytes_le_vec)
            .collect();
        let mut expected_absorbed = expected_narg.clone();
        expected_absorbed.extend_from_slice(&[0u8; 4]);
        assert_eq!(expected_narg.len(), 12);
        assert_eq!(expected_absorbed.len(), 16);

        let mut prover: ScriptedTranscript<_, u64> = ScriptedTranscript::new(
            ProverState::<Shake128>::init_seeded(&SESSION, &statement, SEED),
        );
        prover.send_values::<Prime31Offset19>(&[]);
        assert_eq!(prover.absorbed(), Vec::<&[u8]>::new());
        assert_eq!(prover.narg_string(), []);

        prover.send_values(&values);
        assert_eq!(prover.narg_string(), expected_narg.as_slice());
        assert_eq!(prover.absorbed(), vec![expected_absorbed.as_slice()]);

        let mut reference: ScriptedTranscript<_, u64> =
            ScriptedTranscript::new(ProverState::<Shake128>::init_seeded(
                &SESSION, &statement, SEED,
            ));
        reference.append_values(&values);
        assert_eq!(prover.absorbed(), reference.absorbed());

        let mut verifier: ScriptedTranscript<_, u64> = ScriptedTranscript::new(
            verifier_transcript::<Shake128>(&SESSION, &statement, prover.narg_string()),
        );
        assert_eq!(
            verifier.receive_values::<Prime31Offset19>(0).unwrap(),
            Vec::new()
        );
        assert_eq!(verifier.absorbed(), Vec::<&[u8]>::new());

        let received: Vec<Prime31Offset19> = verifier.receive_values(values.len()).unwrap();
        assert_eq!(received, values);
        assert_eq!(verifier.absorbed(), vec![expected_absorbed.as_slice()]);
        verifier.check_eof().unwrap();

        let mut bad_narg = expected_narg.clone();
        bad_narg[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        let mut bad_verifier: ScriptedTranscript<_, u64> = ScriptedTranscript::new(
            verifier_transcript::<Shake128>(&SESSION, &statement, &bad_narg),
        );
        assert!(bad_verifier.receive_values::<Prime31Offset19>(3).is_err());
        assert_eq!(bad_verifier.absorbed(), Vec::<&[u8]>::new());
        assert!(bad_verifier.receive_values::<Prime31Offset19>(0).is_err());
        assert!(bad_verifier.check_eof().is_err());
    }
}
