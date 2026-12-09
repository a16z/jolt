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

/// The actual degree of `coefficients` if any coefficient above `degree` is
/// nonzero, else `None`. Kernels may sample a polynomial at more points than
/// its degree needs, leaving zero leading coefficients. The batch prover's
/// member check, the single-instance wire encoder, and `padded_coefficients`
/// ignore those zeros. The scan visits every coefficient above the bound, so
/// its length depends only on public sizes. Only invalid output takes the
/// slower path that finds the degree.
pub(crate) fn excess_degree<F: Field>(coefficients: &[F], degree: usize) -> Option<usize> {
    let excess = coefficients
        .iter()
        .skip(degree.saturating_add(1))
        .fold(false, |excess, coefficient| excess | !coefficient.is_zero());
    excess.then(|| {
        coefficients
            .iter()
            .rposition(|coefficient| !coefficient.is_zero())
            .unwrap_or(0)
    })
}

/// `poly`'s coefficients padded with zeros to the `degree + 1` of its degree
/// bound: the fixed-width form a masked round sends, since a masked message's
/// length must not depend on the witness.
///
/// # Errors
///
/// [`SumcheckError::DegreeOverflow`] if `degree + 1` overflows, and
/// [`SumcheckError::DegreeBoundExceeded`] if `poly` has a nonzero
/// coefficient above `degree`.
pub fn padded_coefficients<F: Field>(
    poly: &UnivariatePoly<F>,
    degree: usize,
) -> Result<Vec<F>, SumcheckError<F>> {
    let width = degree
        .checked_add(1)
        .ok_or(SumcheckError::DegreeOverflow { degree })?;
    let coefficients = poly.coefficients();
    if let Some(got) = excess_degree(coefficients, degree) {
        return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
    }
    let mut padded: Vec<F> = coefficients.iter().take(width).copied().collect();
    padded.resize(width, F::zero());
    Ok(padded)
}

/// The fixed-width compressed form of a round of degree bound `degree`:
/// `[c0, c2, …, c_degree]`, the linear coefficient omitted and nothing
/// trimmed.
///
/// # Errors
///
/// [`SumcheckError::ZeroDegreeBound`] for degree zero. Otherwise, the errors
/// are those of [`padded_coefficients`].
pub fn compressed_wire<F: Field>(
    poly: &UnivariatePoly<F>,
    degree: usize,
) -> Result<Vec<F>, SumcheckError<F>> {
    if degree == 0 {
        return Err(SumcheckError::ZeroDegreeBound);
    }
    let full_width = degree
        .checked_add(1)
        .ok_or(SumcheckError::DegreeOverflow { degree })?;
    let coefficients = poly.coefficients();
    if let Some(got) = excess_degree(coefficients, degree) {
        return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
    }
    let mut sent = Vec::new();
    sent.try_reserve_exact(degree)
        .map_err(|_| SumcheckError::RoundWidthAllocationFailed { width: degree })?;
    sent.push(coefficients.first().copied().unwrap_or_else(F::zero));
    sent.extend(coefficients.iter().take(full_width).skip(2).copied());
    sent.resize(degree, F::zero());
    Ok(sent)
}
