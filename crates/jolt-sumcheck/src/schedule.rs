//! The public per-round degree schedule of a sumcheck.

use jolt_field::Field;

use crate::batch::PaddingRule;
use crate::error::SumcheckError;
use crate::round_proof::RoundEncoding;

/// The degree bounds of a sumcheck in round order. The verifier checks each
/// round polynomial against its bound and prices proof of work at that bound.
///
/// The verifier must derive or validate each bound against the statement,
/// independently of any widths supplied by the proof. Each bound must cover
/// the honest round polynomial for every assignment of the preceding challenges.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DegreeSchedule {
    bounds: DegreeBounds,
    round_encoding: RoundEncoding,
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
            round_encoding: RoundEncoding::CountPrefixed,
        }
    }

    /// The schedule of a `num_rounds`-round batch: each round's degree is the
    /// maximum of the active members' declared bounds and the degree of the
    /// inactive members' padding. The padding of [`BatchPrelude`](crate::BatchPrelude)
    /// is constant under constant extension and linear under zero extension.
    /// Use the field `F` of the batch to select its padding rule.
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
        degrees.resize(num_rounds, 0);
        let zero_extension = matches!(PaddingRule::<F>::for_field(), PaddingRule::ZeroExtension);
        let mut active_start = 0;
        let mut active_end = num_rounds;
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
            active_start = active_start.max(offset);
            active_end = active_end.min(window);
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
        if zero_extension {
            for (round, degree) in degrees.iter_mut().enumerate() {
                if round < active_start || round >= active_end {
                    *degree = (*degree).max(1);
                }
            }
        }
        let schedule = Self::from_rounds(degrees, declared_max);
        schedule.validate_bounds()?;
        Ok(schedule)
    }

    fn from_rounds(degrees: Vec<usize>, empty_degree: usize) -> Self {
        let first = degrees.first().copied().unwrap_or(empty_degree);
        if degrees.iter().all(|&degree| degree == first) {
            Self::uniform(degrees.len(), first)
        } else {
            Self {
                bounds: DegreeBounds::PerRound(degrees),
                round_encoding: RoundEncoding::CountPrefixed,
            }
        }
    }

    /// Use the minimum width of one coefficient for compressed clear rounds.
    /// The omitted linear coefficient is recovered from the running claim.
    pub fn into_compressed_widths(self) -> Self {
        let encoding = self.round_encoding;
        let schedule = match self.bounds {
            DegreeBounds::Uniform { num_rounds: 0, .. } => return self,
            DegreeBounds::Uniform { num_rounds, degree } => {
                Self::uniform(num_rounds, degree.max(1))
            }
            DegreeBounds::PerRound(mut degrees) => {
                for degree in &mut degrees {
                    *degree = (*degree).max(1);
                }
                Self::from_rounds(degrees, 0)
            }
        };
        schedule.with_round_encoding(encoding)
    }

    /// Selects the compressed clear round encoding for both proving and
    /// verification. The verifier must derive the choice from the protocol.
    pub fn with_round_encoding(mut self, encoding: RoundEncoding) -> Self {
        self.round_encoding = encoding;
        self
    }

    /// Returns the encoding a recorder or verifier uses for compressed clear
    /// rounds under this schedule.
    pub fn round_encoding(&self) -> RoundEncoding {
        self.round_encoding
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
    /// declared bound.
    pub fn max_degree(&self) -> usize {
        match &self.bounds {
            DegreeBounds::Uniform { degree, .. } => *degree,
            DegreeBounds::PerRound(degrees) => degrees.iter().copied().max().unwrap_or(0),
        }
    }

    pub(crate) fn is_uniform(&self) -> bool {
        matches!(self.bounds, DegreeBounds::Uniform { .. })
    }

    /// Checks coefficient counts and the minimum degree for a compressed round.
    pub fn validate<F: Field>(&self) -> Result<(), SumcheckError<F>> {
        self.validate_bounds()?;
        self.validate_compressed_widths()
    }

    pub(crate) fn validate_bounds<F: Field>(&self) -> Result<(), SumcheckError<F>> {
        let count = if self.is_uniform() {
            1
        } else {
            self.num_rounds()
        };
        for degree in self.degrees().take(count) {
            if degree.checked_add(1).is_none() {
                return Err(SumcheckError::DegreeOverflow { degree });
            }
        }
        Ok(())
    }

    pub(crate) fn validate_compressed_widths<F: Field>(&self) -> Result<(), SumcheckError<F>> {
        let has_zero = match &self.bounds {
            DegreeBounds::Uniform { num_rounds, degree } => *num_rounds > 0 && *degree == 0,
            DegreeBounds::PerRound(degrees) => degrees.contains(&0),
        };
        if has_zero {
            return Err(SumcheckError::ZeroBatchDegree {
                max_num_vars: self.num_rounds(),
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
