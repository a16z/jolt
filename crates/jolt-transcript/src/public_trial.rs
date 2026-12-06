use std::mem;
#[cfg(feature = "test-utils")]
use std::panic::Location;

use spongefish::{DuplexSpongeInit, Encoding, ProverState, VerificationError};

use crate::transcript::sealed::{Sealed, SealedField};
use crate::{ChallengeSetSize, FieldTranscript, PowSponge, ProverTranscript};

pub(crate) mod sealed {
    pub trait Sealed {}

    pub trait TrialState {
        type Checkpoint;

        fn start_trial(&mut self) -> Self::Checkpoint;
        fn restore(&mut self, state: Self::Checkpoint);
    }
}

use sealed::{Sealed as TrialSeal, TrialState};

/// Public operations on a trial transcript. A prover can evaluate a candidate
/// with the ordinary message and challenge methods without accessing its proof
/// bytes or private randomness.
pub struct PublicTrial<'a, T>(&'a mut T);

/// A prover transcript that can try public operations against an independent
/// copy of its sponge state.
pub trait PublicTrialTranscript: ProverTranscript + TrialSeal {
    /// Runs public operations on a copy, installing the result on success.
    /// An error or unwinding panic restores the original public state.
    /// Rollback covers transcript state. External callback effects persist.
    ///
    /// Use this only for retries the protocol permits. Discarded challenge
    /// queries still count toward the protocol's soundness bound.
    fn public_trial<R, E>(
        &mut self,
        run: impl FnOnce(&mut PublicTrial<'_, Self>) -> Result<R, E>,
    ) -> Result<R, E>
    where
        Self: Sized;
}

impl<T: TrialState> TrialSeal for T {}

impl<T: ProverTranscript + TrialState> PublicTrialTranscript for T {
    fn public_trial<R, E>(
        &mut self,
        run: impl FnOnce(&mut PublicTrial<'_, Self>) -> Result<R, E>,
    ) -> Result<R, E> {
        struct Restore<'a, S: TrialState> {
            transcript: &'a mut S,
            checkpoint: Option<S::Checkpoint>,
        }

        impl<S: TrialState> Drop for Restore<'_, S> {
            fn drop(&mut self) {
                if let Some(checkpoint) = self.checkpoint.take() {
                    self.transcript.restore(checkpoint);
                }
            }
        }

        let mut guard = Restore {
            checkpoint: Some(self.start_trial()),
            transcript: self,
        };
        let result = run(&mut PublicTrial(guard.transcript));
        if result.is_ok() {
            guard.checkpoint = None;
        }
        result
    }
}

impl<H, R> TrialState for ProverState<H, R>
where
    H: PowSponge,
    R: DuplexSpongeInit<U = u8>,
{
    type Checkpoint = H;

    fn start_trial(&mut self) -> H {
        let trial = self.duplex_sponge_state.clone();
        mem::replace(&mut self.duplex_sponge_state, trial)
    }

    fn restore(&mut self, state: H) {
        self.duplex_sponge_state = state;
    }
}

impl<T: Sealed> Sealed for PublicTrial<'_, T> {
    #[cfg(feature = "test-utils")]
    fn record_public_grind(
        &mut self,
        bits: u32,
        nonce: Option<u64>,
        caller: &'static Location<'static>,
    ) {
        self.0.record_public_grind(bits, nonce, caller);
    }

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
}

impl<T: FieldTranscript<F>, F> SealedField<F> for PublicTrial<'_, T> {
    #[cfg(feature = "test-utils")]
    fn draw_bytes(len: usize) -> Result<usize, VerificationError> {
        T::draw_bytes(len)
    }
}

impl<T: FieldTranscript<F>, F> FieldTranscript<F> for PublicTrial<'_, T> {
    fn challenge_set() -> ChallengeSetSize {
        T::challenge_set()
    }

    fn challenge_vector(&mut self, len: usize) -> Result<Vec<F>, VerificationError> {
        self.0.challenge_vector(len)
    }

    fn challenge(&mut self) -> Result<F, VerificationError> {
        self.0.challenge()
    }
}
