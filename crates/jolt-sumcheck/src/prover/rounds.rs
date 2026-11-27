use super::{GroupedRounds, RoundLabels};
use jolt_field::Field;
use jolt_poly::UnivariatePoly;

/// One registered round-group owner paired with its labels.
pub struct GroupedRoundsRegistration<'a, F: Field> {
    /// Computes the rounds for members that advertise this owner's key.
    pub rounds: &'a mut dyn GroupedRounds<F>,
    /// Labels for the group computation and terminal bind.
    pub labels: RoundLabels,
}

/// Drop trailing zero coefficients down to the minimum two (degree 1) the
/// compressed wire form requires. A batch can use this encoding when the
/// recorder does not require each round's scheduled width.
pub(super) fn trim_round_polynomial<F: Field>(mut coefficients: Vec<F>) -> UnivariatePoly<F> {
    while coefficients.len() > 2 && coefficients.last().is_some_and(|value| *value == F::zero()) {
        let _ = coefficients.pop();
    }
    UnivariatePoly::new(coefficients)
}
