//! The public per-round degree schedule of a sumcheck.

use jolt_field::Field;

use crate::error::SumcheckError;

/// The degree bounds of a sumcheck in round order. The verifier checks each
/// round polynomial against its bound and prices proof of work at that bound.
///
/// The verifier must derive or validate each bound against the statement,
/// independently of any widths supplied by the proof. Each bound must cover
/// the honest round polynomial for every assignment of the preceding challenges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DegreeSchedule {
    bounds: DegreeBounds,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum DegreeBounds {
    Uniform { num_rounds: usize, degree: usize },
    PerRound(Vec<usize>),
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
    /// `num_rounds` rounds at the same degree bound, without allocating.
    pub fn uniform(num_rounds: usize, degree: usize) -> Self {
        Self {
            bounds: DegreeBounds::Uniform { num_rounds, degree },
        }
    }

    /// The schedule of a `num_rounds`-round batch: each round's degree is the
    /// largest degree any member active in that round declares for it, and at
    /// least 1. Inactive members contribute at most degree 1 under either
    /// padding rule of [`BatchPrelude`](crate::BatchPrelude): a constant under
    /// constant extension, `p · m · (1 − X)` under zero extension.
    /// A zero-round batch retains the largest declared member degree, or zero
    /// if no members are present.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::BatchMemberWindowOverflow`] or
    /// [`SumcheckError::BatchMemberWindowOutOfRange`] if a member's rounds
    /// leave the batch, and [`SumcheckError::MemberRoundDegreeAboveBound`] if a
    /// member declares a round above its own degree bound.
    /// [`SumcheckError::DegreeOverflow`] if the coefficient count overflows.
    /// [`SumcheckError::ScheduleAllocationFailed`] if the round bounds cannot
    /// be allocated.
    pub fn batched<F: Field>(
        num_rounds: usize,
        members: impl IntoIterator<Item = MemberDegrees>,
    ) -> Result<Self, SumcheckError<F>> {
        let mut degrees = Vec::new();
        degrees
            .try_reserve_exact(num_rounds)
            .map_err(|_| SumcheckError::ScheduleAllocationFailed { rounds: num_rounds })?;
        degrees.resize(num_rounds, 1);
        let mut declared_max = 0;
        for (member, described) in members.into_iter().enumerate() {
            declared_max = declared_max.max(described.degree);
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
        let first = degrees.first().copied().unwrap_or(declared_max);
        let schedule = if degrees.iter().all(|&degree| degree == first) {
            Self::uniform(num_rounds, first)
        } else {
            Self {
                bounds: DegreeBounds::PerRound(degrees),
            }
        };
        schedule.validate()?;
        Ok(schedule)
    }

    /// The number of rounds.
    pub fn num_rounds(&self) -> usize {
        match &self.bounds {
            DegreeBounds::Uniform { num_rounds, .. } => *num_rounds,
            DegreeBounds::PerRound(degrees) => degrees.len(),
        }
    }

    /// The degree bounds in round order.
    pub fn degrees(&self) -> impl Iterator<Item = usize> + '_ {
        let (uniform, per_round) = match &self.bounds {
            DegreeBounds::Uniform { num_rounds, degree } => {
                (std::iter::repeat_n(*degree, *num_rounds), &[][..])
            }
            DegreeBounds::PerRound(degrees) => (std::iter::repeat_n(0, 0), degrees.as_slice()),
        };
        uniform.chain(per_round.iter().copied())
    }

    /// The largest round degree bound. An empty uniform schedule retains its
    /// declared bound for proof-of-work pricing.
    pub fn max_degree(&self) -> usize {
        match &self.bounds {
            DegreeBounds::Uniform { degree, .. } => *degree,
            DegreeBounds::PerRound(degrees) => degrees.iter().copied().max().unwrap_or(0),
        }
    }

    pub(crate) fn is_uniform(&self) -> bool {
        matches!(self.bounds, DegreeBounds::Uniform { .. })
    }

    /// Checks every round is provable: degree at least 1 and a representable
    /// coefficient count.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::ZeroBatchDegree`] or [`SumcheckError::DegreeOverflow`]
    /// if any round has an invalid degree.
    pub(crate) fn validate<F: Field>(&self) -> Result<(), SumcheckError<F>> {
        let count = if self.is_uniform() {
            1
        } else {
            self.num_rounds()
        };
        for degree in self.degrees().take(count) {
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
