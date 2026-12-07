//! A transcript wrapper for tests: scripted challenges, an event log, and no
//! proof of work.

use std::borrow::{Borrow, BorrowMut};
use std::collections::VecDeque;

use crate::codec::{read_values, FieldValues};
use crate::transcript::sealed::Sealed;
#[cfg(feature = "prover-coins")]
use crate::ProverCoins;
use crate::{
    ChallengeSetSize, FieldTranscript, NargMessage, ProverInit, ProverTranscript, VerifierInit,
    VerifierTranscript, TAG_BYTES,
};
use jolt_field::CanonicalEncoding;
use spongefish::{
    DuplexSpongeInit, DuplexSpongeInterface, Encoding, FromNarg, VerificationError, VerifierState,
};

/// One sponge operation a [`ScriptedTranscript`] saw, in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TranscriptEvent<F> {
    /// A public or prover message, as its encoded bytes.
    Absorb(Vec<u8>),
    /// A squeeze of this many bytes outside a challenge draw, such as a
    /// proof-of-work check.
    Squeeze(usize),
    /// One challenge draw and the values it returned.
    Challenges(Vec<F>),
}

/// What a [`ScriptedTranscript`] does with the challenges of each draw.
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

    /// Sees the encoding of a message about to be absorbed, the statement at
    /// initialization, a public message or a prover message the verifier
    /// reads, and may replace the bytes the sponge absorbs. A prover's own messages are not offered. By default it
    /// keeps them.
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

/// `T` whose challenges pass through a [`Script`]: by default a queue of
/// replacement values, with the challenge set declared as `2^256`.
///
/// Every operation runs on `T` and is logged. A draw of `len` challenges draws
/// them from `T`, keeping its sponge in step, then hands them to the script,
/// which may replace them. With the default script the declared challenge set
/// makes every difficulty from
/// [`grind_bits_for_loss`](crate::grind_bits_for_loss) 0, so proofs carry no
/// nonces.
///
/// The script also sees the bytes of every other squeeze, such as a
/// proof-of-work check, and the bytes of every absorbed message except the
/// prover's own, and may replace them.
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
        }
    }

    /// The operations so far, in order.
    pub fn events(&self) -> &[TranscriptEvent<F>] {
        &self.events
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

    /// The wrapped transcript.
    pub fn into_inner(self) -> T {
        self.inner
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

impl<T, F, S> FieldTranscript<F> for ScriptedTranscript<T, F, S>
where
    T: FieldTranscript<F>,
    F: Clone,
    S: Script<F>,
{
    const CHALLENGE_SET: ChallengeSetSize = if S::UNPRICED {
        ChallengeSetSize::power_of_two(256)
    } else {
        T::CHALLENGE_SET
    };

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        let mut challenges = self.inner.challenge_vector(len)?;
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
        self.inner.grind(bits)
    }

    #[cfg(feature = "prover-grinding")]
    fn public_grind(&mut self, bits: u32) -> Result<Option<u64>, VerificationError> {
        self.inner.public_grind(bits)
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
        self.inner.check_grind(bits)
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

#[cfg(test)]
#[expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "tests index fixture data and assert expected outcomes"
)]
mod tests {
    use super::*;
    use crate::setup::Instance;
    use crate::{protocol_tag, session_id, verifier_transcript, ProverState, Shake128, Transcript};
    use jolt_field::{CanonicalBytes, Prime31Offset19, Ring};

    fn seeded_prover(session: &[u8; TAG_BYTES], statement: &u64) -> ProverState<Shake128> {
        ProverState::new_with_seed(&session_id(), &Instance { session, statement }, [0xA5; 32])
    }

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

        let mut prover: ScriptedTranscript<_, u64> =
            ScriptedTranscript::new(seeded_prover(&SESSION, &statement));
        prover.send_values::<Prime31Offset19>(&[]);
        assert_eq!(prover.absorbed(), Vec::<&[u8]>::new());
        assert_eq!(prover.narg_string(), []);

        prover.send_values(&values);
        assert_eq!(prover.narg_string(), expected_narg.as_slice());
        assert_eq!(prover.absorbed(), vec![expected_absorbed.as_slice()]);

        let mut reference: ScriptedTranscript<_, u64> =
            ScriptedTranscript::new(seeded_prover(&SESSION, &statement));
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

        // Failing receive_values logs no absorb and poisons the scripted verifier.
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

    #[cfg(feature = "bn254")]
    #[test]
    fn send_and_receive_values_scripted_fr_matches_append_values() {
        use jolt_field::Fr;

        const SESSION: [u8; TAG_BYTES] = protocol_tag(b"transcript/scripted-values-fr");
        let statement = 29u64;
        let values = [Fr::from_u64(13), Fr::from_u64(29)];
        let expected_bytes: Vec<u8> = values
            .iter()
            .flat_map(CanonicalBytes::to_bytes_le_vec)
            .collect();

        let mut prover: ScriptedTranscript<_, Fr> =
            ScriptedTranscript::new(seeded_prover(&SESSION, &statement));
        prover.send_values(&values);
        assert_eq!(prover.narg_string(), expected_bytes.as_slice());
        assert_eq!(prover.absorbed(), vec![expected_bytes.as_slice()]);

        let mut reference: ScriptedTranscript<_, Fr> =
            ScriptedTranscript::new(seeded_prover(&SESSION, &statement));
        reference.append_values(&values);
        assert_eq!(prover.absorbed(), reference.absorbed());

        let mut verifier: ScriptedTranscript<_, Fr> = ScriptedTranscript::new(
            verifier_transcript::<Shake128>(&SESSION, &statement, prover.narg_string()),
        );
        let received: Vec<Fr> = verifier.receive_values(values.len()).unwrap();
        assert_eq!(received, values);
        assert_eq!(verifier.absorbed(), vec![expected_bytes.as_slice()]);
        verifier.check_eof().unwrap();
    }
}
