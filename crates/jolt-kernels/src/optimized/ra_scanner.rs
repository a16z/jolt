use std::convert::Infallible;

use super::support::{eq_round_error, GruenRoundMessage, RoundProgress};
use crate::{KernelError, MaybeAllocative, SumcheckKernelError};
use jolt_field::JoltField;
use jolt_poly::{GruenSplitEqPolynomial, Polynomial, UnivariatePoly};

pub enum RaStep<F> {
    /// The inner product polynomial at 0, 1, …, n−1 and infinity.
    Samples(Vec<F>),
    /// All selectors after this bind, in committed order, before sampling.
    Columns(Vec<Vec<F>>),
}

pub trait RaScanner<F: JoltField>: Send + Sync + MaybeAllocative + 'static {
    fn start(
        &self,
        tables: Vec<Vec<F>>,
        active_groups: usize,
        eq: &GruenSplitEqPolynomial<F>,
    ) -> Result<(), KernelError<F>>;
    fn step(&self, bind: Option<F>, pairs: usize) -> Result<RaStep<F>, SumcheckKernelError<F>>;
}

impl<F: JoltField> RaScanner<F> for Infallible {
    fn start(
        &self,
        _: Vec<Vec<F>>,
        _: usize,
        _: &GruenSplitEqPolynomial<F>,
    ) -> Result<(), KernelError<F>> {
        match *self {}
    }

    fn step(&self, _: Option<F>, _: usize) -> Result<RaStep<F>, SumcheckKernelError<F>> {
        match *self {}
    }
}

pub(super) enum RaRound<F: JoltField> {
    Message(UnivariatePoly<F>),
    Dense(Vec<Polynomial<F>>),
}

impl<F: JoltField> RaRound<F> {
    pub(super) fn begin(
        progress: &RoundProgress,
        started: &mut bool,
        bind: Option<F>,
        round: usize,
    ) -> Result<(), SumcheckKernelError<F>> {
        if *started != bind.is_some()
            || round != progress.bound() + usize::from(*started)
            || round >= progress.total()
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid RA virtualization round",
            });
        }
        *started = true;
        Ok(())
    }

    pub(super) fn check_final(
        progress: &RoundProgress,
        started: bool,
    ) -> Result<(), SumcheckKernelError<F>> {
        if !started || progress.bound() + 1 != progress.total() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "unexpected RA virtualization final bind",
            });
        }
        Ok(())
    }

    pub(super) fn scan(
        scanner: &impl RaScanner<F>,
        eq: &GruenSplitEqPolynomial<F>,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
        factors: usize,
        columns: usize,
    ) -> Result<Self, SumcheckKernelError<F>> {
        let pairs = eq.e_in_current_len() * eq.e_out_current_len();
        match scanner.step(bind, pairs)? {
            RaStep::Samples(values) if factors > 0 && values.len() == factors + 1 => {
                let gruen = eq.round().ok_or_else(|| eq_round_error(round))?;
                let poly = if factors == 1 {
                    let [a, b] = [values[0], values[0] + values[1]];
                    gruen.checked_round_poly(&mut [a, b, b + b - a], previous_claim, round)?
                } else {
                    gruen.checked_toom(&values[1..], previous_claim, round, || values[0])?
                };
                Ok(Self::Message(poly))
            }
            RaStep::Columns(values)
                if values.len() == columns
                    && values.iter().all(|column| column.len() == 2 * pairs) =>
            {
                Ok(Self::Dense(
                    values.into_iter().map(Polynomial::new).collect(),
                ))
            }
            _ => Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid RA virtualization scan dimensions",
            }),
        }
    }
}
