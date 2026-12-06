use jolt_field::Field;
use jolt_poly::{UnivariatePoly, UnivariatePolynomial};
use jolt_transcript::{Encoding, PrivateChannel, Transcript};

use crate::error::SumcheckError;

pub trait RoundMessage {
    fn degree(&self) -> usize;

    fn append_to_transcript<T: Transcript>(&self, transcript: &mut T);
}

/// Selects the transcript encoding for a protocol's compressed clear rounds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RoundEncoding {
    /// Includes the coefficient count so a protocol can use variable widths.
    #[default]
    CountPrefixed,
    /// Omits the count when the public degree schedule fixes every width.
    ScheduledWidth,
}

impl RoundEncoding {
    pub(crate) fn absorb_compressed_round<F: Field + Encoding, T: Transcript>(
        self,
        transcript: &mut T,
        sent: &[F],
    ) {
        match self {
            Self::CountPrefixed => append_compressed_round(transcript, sent),
            Self::ScheduledWidth => transcript.append_private(sent),
        }
    }
}

/// A round message whose polynomial is available to the verifier.
pub trait ClearRound<F: Field>: RoundMessage {
    fn evaluate(&self, challenge: F) -> F;

    fn coefficient_linear_combination(&self, coefficients: &[F]) -> F;

    fn check_round_well_formed(&self, _round: usize) -> Result<(), SumcheckError<F>> {
        Ok(())
    }
}

/// A round polynomial absorbs as one public `u64` count word, then its
/// coefficients as one private message. The prover chooses the degree up to
/// the bound, so the count word keeps a longer polynomial from absorbing like
/// a shorter one. Uni-skip and standard rounds absorb alike; their position
/// tells them apart.
impl<F: Field + Encoding> RoundMessage for UnivariatePoly<F> {
    fn degree(&self) -> usize {
        UnivariatePolynomial::degree(self)
    }

    fn append_to_transcript<T: Transcript>(&self, transcript: &mut T) {
        let coeffs = self.coefficients();
        transcript.append(&(coeffs.len() as u64));
        transcript.append_private(coeffs);
    }
}

impl<F: Field + Encoding> ClearRound<F> for UnivariatePoly<F> {
    fn evaluate(&self, challenge: F) -> F {
        UnivariatePoly::evaluate(self, challenge)
    }

    fn coefficient_linear_combination(&self, coefficients: &[F]) -> F {
        self.coefficients()
            .iter()
            .zip(coefficients)
            .map(|(&coefficient, &scale)| coefficient * scale)
            .sum()
    }
}

/// Absorbs a compressed round's sent coefficients `[c0, c2, ..., cd]`: one
/// public `u64` count word, then the coefficients as one private message.
/// Use this encoding when the protocol allows the prover to choose the width.
pub fn append_compressed_round<F: Field + Encoding, T: Transcript>(transcript: &mut T, sent: &[F]) {
    transcript.append(&(sent.len() as u64));
    transcript.append_private(sent);
}
