//! The public per-round degree schedule of a sumcheck.

use jolt_field::Field;

use crate::error::SumcheckError;

/// The degree bound of every round of a sumcheck, in round order. Round `j`'s
/// polynomial has degree at most `degrees()[j]`: the verifier rejects a
/// longer one, and the round's proof of work is priced at that degree.
///
/// A batch's schedule is derived from public data only:
/// [`batched`](Self::batched) takes each member's activation offset and its
/// declared per-round degrees. The prover and verifier use the same schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DegreeSchedule {
    degrees: Vec<usize>,
}

/// One batch member's contribution to a [`DegreeSchedule`]: its activation
/// offset in the batch, its declared degree bound `degree`, and its declared
/// bound for each of its own rounds, each at most `degree`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemberDegrees {
    /// The first batch round in which the member is active.
    pub offset: usize,
    /// The maximum degree the member can declare for any round.
    pub degree: usize,
    /// The member's degree bounds in its local round order.
    pub round_degrees: Vec<usize>,
}

impl DegreeSchedule {
    /// `num_rounds` rounds at the same degree bound.
    pub fn uniform(num_rounds: usize, degree: usize) -> Self {
        Self {
            degrees: vec![degree; num_rounds],
        }
    }

    /// The schedule of a `num_rounds`-round batch: each round's degree is the
    /// largest degree any member active in that round declares for it, and at
    /// least 1. Inactive members contribute at most degree 1 under either
    /// padding rule of [`BatchPrelude`](crate::BatchPrelude): a constant under
    /// constant extension, `p · m · (1 − X)` under zero extension.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::BatchMemberWindowOverflow`] or
    /// [`SumcheckError::BatchMemberWindowOutOfRange`] if a member's rounds
    /// leave the batch, and [`SumcheckError::MemberRoundDegreeAboveBound`] if a
    /// member declares a round above its own degree bound.
    /// [`SumcheckError::DegreeOverflow`] if the coefficient count overflows.
    pub fn batched<F: Field>(
        num_rounds: usize,
        members: impl IntoIterator<Item = MemberDegrees>,
    ) -> Result<Self, SumcheckError<F>> {
        let mut degrees = vec![1; num_rounds];
        for (member, described) in members.into_iter().enumerate() {
            let offset = described.offset;
            let rounds = described.round_degrees.len();
            let window =
                offset
                    .checked_add(rounds)
                    .ok_or(SumcheckError::BatchMemberWindowOverflow {
                        member,
                        offset,
                        rounds,
                    })?;
            let slots = degrees.get_mut(offset..window).ok_or(
                SumcheckError::BatchMemberWindowOutOfRange {
                    member,
                    offset,
                    rounds,
                    max_num_vars: num_rounds,
                },
            )?;
            for (round, (slot, degree)) in slots.iter_mut().zip(described.round_degrees).enumerate()
            {
                if degree > described.degree {
                    return Err(SumcheckError::MemberRoundDegreeAboveBound {
                        member,
                        round,
                        got: degree,
                        max: described.degree,
                    });
                }
                *slot = (*slot).max(degree);
            }
        }
        let schedule = Self { degrees };
        schedule.validate()?;
        Ok(schedule)
    }

    /// The number of rounds.
    pub fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    /// The degree bounds in round order.
    pub fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    /// The largest round degree bound, or 0 for a schedule with no rounds.
    pub fn max_degree(&self) -> usize {
        self.degrees.iter().copied().max().unwrap_or(0)
    }

    pub(crate) fn is_uniform(&self) -> bool {
        self.degrees
            .first()
            .is_none_or(|first| self.degrees.iter().all(|degree| degree == first))
    }

    /// Checks every round is provable: degree at least 1 and a representable
    /// coefficient count.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::ZeroBatchDegree`] or [`SumcheckError::DegreeOverflow`]
    /// if any round has an invalid degree.
    pub(crate) fn validate<F: Field>(&self) -> Result<(), SumcheckError<F>> {
        for &degree in &self.degrees {
            if degree == 0 {
                return Err(SumcheckError::ZeroBatchDegree {
                    max_num_vars: self.num_rounds(),
                });
            }
            if degree.checked_add(1).is_none() {
                return Err(SumcheckError::DegreeOverflow { degree });
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
