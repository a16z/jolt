use super::{SingleSumcheckProof, SumcheckError};
use crate::pow::{grind_round, round_pow_bits};
use jolt_field::Field;
use jolt_transcript::{Encoding, FieldTranscript, PrivateChannel, ProverTranscript};

/// Transport for clear or masked prover messages.
pub trait ProverRoundChannel<E: Field> {
    type Error: From<SumcheckError<E>>;
    /// Use the channel's derived-claim operation; masked transports must not
    /// absorb the private scalar into a clear sub-channel.
    fn bind_input_claim(&mut self, claim: &E) -> Result<(), Self::Error>;
    fn send_round(&mut self, round: usize, wire: &[E]) -> Result<(), Self::Error>;
    fn round_challenge(&mut self, round: usize, degree: usize) -> Result<E, Self::Error>;
    /// Take the evaluated wire for proof storage, or drop it for streaming transports.
    fn finish_round(&mut self, wire: Vec<E>) {
        drop(wire);
    }
}

type SearchNonce<'a, T, Err> = &'a mut (dyn FnMut(&T, u32) -> Result<Option<u64>, Err> + 'a);

pub struct ClearProverRounds<'a, E: Field, T, Err = SumcheckError<E>> {
    transcript: &'a mut T,
    proof: SingleSumcheckProof<E>,
    search_nonce: Option<SearchNonce<'a, T, Err>>,
}

impl<'a, E: Field, T, Err> ClearProverRounds<'a, E, T, Err> {
    pub fn new(transcript: &'a mut T) -> Self {
        Self {
            transcript,
            proof: SingleSumcheckProof {
                rounds: Vec::new(),
                pow_nonces: Vec::new(),
            },
            search_nonce: None,
        }
    }
    /// Uses the caller's search for the least passing public nonce.
    /// The channel validates the submitted nonce against the live transcript
    /// before drawing the challenge. Return `None` for a zero-bit round.
    pub fn with_nonce_search(mut self, search: SearchNonce<'a, T, Err>) -> Self {
        self.search_nonce = Some(search);
        self
    }

    pub fn into_proof(self) -> SingleSumcheckProof<E> {
        self.proof
    }
}

impl<
        E: Field + Encoding,
        T: FieldTranscript<E> + ProverTranscript,
        Err: From<SumcheckError<E>>,
    > ProverRoundChannel<E> for ClearProverRounds<'_, E, T, Err>
{
    type Error = Err;
    fn bind_input_claim(&mut self, claim: &E) -> Result<(), Err> {
        self.transcript.bind_derived(claim);
        Ok(())
    }
    fn send_round(&mut self, _round: usize, wire: &[E]) -> Result<(), Err> {
        self.transcript.append_private(wire);
        Ok(())
    }
    fn finish_round(&mut self, wire: Vec<E>) {
        self.proof.rounds.push(wire);
    }
    fn round_challenge(&mut self, round: usize, degree: usize) -> Result<E, Err> {
        if let Some(search) = &mut self.search_nonce {
            let bits = round_pow_bits::<E, T>(degree)?;
            let nonce = search(self.transcript, bits)?;
            self.transcript
                .check_submitted_public_grind(bits, nonce)
                .map_err(|_| SumcheckError::ProofOfWorkRejected { round })?;
            self.proof.pow_nonces.extend(nonce);
        } else {
            grind_round(degree, round, &mut self.proof.pow_nonces, self.transcript)?;
        }
        self.transcript
            .challenge()
            .map_err(|e| SumcheckError::from(e).into())
    }
}
