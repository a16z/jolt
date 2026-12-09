//! Masked sumcheck rounds: every private coefficient arrives as m̂ = m + p,
//! so the verifier records each round's wire values, pad slots and
//! challenge, and leaves the round checks to the residual relation.

use std::borrow::Cow;

use jolt_field::Field;

use crate::batch::{instance_window, tail_offset};
use crate::error::SumcheckError;
use crate::schedule::DegreeSchedule;
use crate::single::{RoundSpec, VerifierRoundChannel};

/// Where a masked channel placed a private message's pads: `len` pad
/// coordinates from `start` in the pad schedule.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PadSlots {
    /// The first pad coordinate.
    pub start: usize,
    /// The number of pad coordinates.
    pub len: usize,
}

/// One masked round as the verifier received it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedRound<F> {
    /// The masked wire coefficients: `[c0, c2, …]` for a compressed round,
    /// `[q1, …, qd]` for an eq-factored one, every coefficient for a full
    /// one.
    pub wire: Vec<F>,
    pub slots: PadSlots,
    pub challenge: F,
}

/// Which coefficients a round sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundWire {
    /// The compressed Boolean-hypercube form: `degree` values, the linear
    /// coefficient omitted.
    Compressed,
    /// All `degree + 1` coefficients.
    Full,
}

impl RoundWire {
    fn prepare_schedule<F: Field>(
        self,
        degrees: Cow<'_, DegreeSchedule>,
    ) -> Result<Cow<'_, DegreeSchedule>, SumcheckError<F>> {
        degrees.validate_bounds()?;
        match degrees.validate_compressed_widths() {
            Ok(()) => Ok(degrees),
            Err(SumcheckError::ZeroBatchDegree { .. }) if self == Self::Compressed => {
                Ok(Cow::Owned(degrees.into_owned().into_compressed_widths()))
            }
            Err(error) => Err(error),
        }
    }

    /// The number of values a round of degree bound `degree` sends.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::ZeroDegreeBound`] for compressed degree zero, or
    /// [`SumcheckError::DegreeOverflow`] if `degree + 1` overflows.
    pub fn width<F: Field>(self, degree: usize) -> Result<usize, SumcheckError<F>> {
        let full_width = degree
            .checked_add(1)
            .ok_or(SumcheckError::DegreeOverflow { degree })?;
        match self {
            Self::Compressed if degree == 0 => Err(SumcheckError::ZeroDegreeBound),
            Self::Compressed => Ok(degree),
            Self::Full => Ok(full_width),
        }
    }
}

/// A batched masked sumcheck: its rounds, the degree schedule they were read
/// at, and the batching data the residual lowering folds them against.
///
/// The offset helpers on this type describe a shorter member that is active
/// in one window. Tail-aligned members (the default) have their challenge
/// suffix begin at `max_num_vars - num_vars`; head-aligned members supply
/// their offset to [`try_instance_point_at`](Self::try_instance_point_at).
/// For a member active in several windows,
/// [`crate::BatchPrelude::instance_point`] reads its point from the window
/// list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchedMaskedRounds<F> {
    rounds: Vec<MaskedRound<F>>,
    batching_coefficients: Vec<F>,
    degrees: DegreeSchedule,
}

impl<F: Field> BatchedMaskedRounds<F> {
    /// Checks that `rounds` holds one round per entry of `degrees`, each
    /// carrying the `wire` format's width at that degree. For compressed
    /// rounds, degree-zero bounds are stored at effective degree one.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::ZeroBatchDegree`] for zero bounds in full rounds or
    /// [`SumcheckError::DegreeOverflow`] for an overflowing coefficient count.
    /// [`SumcheckError::WrongNumberOfRounds`] and [`SumcheckError::WrongRoundWidth`]
    /// report mismatches with the schedule.
    pub fn try_new(
        rounds: Vec<MaskedRound<F>>,
        batching_coefficients: Vec<F>,
        degrees: DegreeSchedule,
        wire: RoundWire,
    ) -> Result<Self, SumcheckError<F>> {
        let degrees = wire.prepare_schedule(Cow::Owned(degrees))?.into_owned();
        if rounds.len() != degrees.num_rounds() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: degrees.num_rounds(),
                got: rounds.len(),
            });
        }
        for (index, (round, degree)) in rounds.iter().zip(degrees.degrees()).enumerate() {
            let width = wire.width::<F>(degree)?;
            if round.wire.len() != width {
                return Err(SumcheckError::WrongRoundWidth {
                    round: index,
                    expected: width,
                    got: round.wire.len(),
                });
            }
        }
        Ok(Self {
            rounds,
            batching_coefficients,
            degrees,
        })
    }

    pub fn rounds(&self) -> &[MaskedRound<F>] {
        &self.rounds
    }

    pub fn batching_coefficients(&self) -> &[F] {
        &self.batching_coefficients
    }

    pub fn degrees(&self) -> &DegreeSchedule {
        &self.degrees
    }

    pub fn challenges(&self) -> Vec<F> {
        self.rounds.iter().map(|round| round.challenge).collect()
    }

    /// The batch's round count.
    pub fn max_num_vars(&self) -> usize {
        self.degrees.num_rounds()
    }

    /// The tail-aligned offset `max_num_vars - num_vars`.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::BatchedPointOutOfRange`] if `num_vars` exceeds the
    /// batch.
    pub fn try_round_offset(&self, num_vars: usize) -> Result<usize, SumcheckError<F>> {
        tail_offset(self.max_num_vars(), num_vars, self.rounds.len())
    }

    /// The tail-aligned challenge suffix of a member with `num_vars` rounds.
    ///
    /// # Errors
    ///
    /// As [`try_round_offset`](Self::try_round_offset).
    pub fn try_instance_point(&self, num_vars: usize) -> Result<Vec<F>, SumcheckError<F>> {
        self.try_instance_point_at(self.try_round_offset(num_vars)?, num_vars)
    }

    /// The `num_vars` challenges starting at `offset`.
    ///
    /// # Errors
    ///
    /// [`SumcheckError::BatchedPointOutOfRange`] if the window leaves the
    /// batch.
    pub fn try_instance_point_at(
        &self,
        offset: usize,
        num_vars: usize,
    ) -> Result<Vec<F>, SumcheckError<F>> {
        Ok(instance_window(&self.rounds, offset, num_vars)?
            .iter()
            .map(|round| round.challenge)
            .collect())
    }
}

/// Validates `degrees` before reading one masked round per entry. The channel
/// checks proof of work at the scheduled degree before drawing the challenge,
/// using effective degree one for compressed degree-zero rounds. This function
/// checks the returned wire width. Compressed rounds omit
/// the linear coefficient so the residual reconstruction satisfies the scalar
/// sumcheck identity by construction; full rounds defer that identity to a
/// residual check.
///
/// # Errors
///
/// Returns [`SumcheckError::ZeroBatchDegree`] for zero bounds in full rounds,
/// [`SumcheckError::DegreeOverflow`] for an overflowing coefficient count, or
/// [`SumcheckError::WrongRoundWidth`], converted to the channel's error type.
/// Propagates channel errors such as a truncated proof, an exhausted pad
/// schedule, or a rejected proof of work.
pub fn receive_masked_rounds<F, C>(
    degrees: &DegreeSchedule,
    wire: RoundWire,
    channel: &mut C,
) -> Result<Vec<MaskedRound<F>>, C::Error>
where
    F: Field,
    C: VerifierRoundChannel<F, Slots = PadSlots>,
{
    let degrees = wire.prepare_schedule::<F>(Cow::Borrowed(degrees))?;
    let mut rounds = Vec::with_capacity(degrees.num_rounds());
    for (round, degree) in degrees.degrees().enumerate() {
        let width = wire.width::<F>(degree)?;
        let received = channel.verify_round(
            round,
            RoundSpec { width, degree },
            |wire, slots, challenge| {
                if wire.len() != width {
                    return Err(SumcheckError::WrongRoundWidth {
                        round,
                        expected: width,
                        got: wire.len(),
                    }
                    .into());
                }
                Ok(MaskedRound {
                    wire: wire.into_owned(),
                    slots,
                    challenge,
                })
            },
        )?;
        rounds.push(received);
    }
    Ok(rounds)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use std::borrow::Cow;

    use jolt_field::{Prime64Offset59, Ring};
    use jolt_poly::UnivariatePoly;

    use super::{receive_masked_rounds, BatchedMaskedRounds, MaskedRound, PadSlots, RoundWire};
    use crate::round_proof::{compressed_wire, padded_coefficients};
    use crate::single::{RoundSpec, VerifierRoundChannel};
    use crate::{DegreeSchedule, MemberDegrees, SumcheckError};

    type F = Prime64Offset59;

    struct Tape {
        next_slot: usize,
        specs: Vec<RoundSpec>,
        short: usize,
    }

    impl VerifierRoundChannel<F> for Tape {
        type Error = SumcheckError<F>;
        type Slots = PadSlots;
        fn verify_round<R>(
            &mut self,
            round: usize,
            spec: RoundSpec,
            visit: impl FnOnce(Cow<'_, [F]>, PadSlots, F) -> Result<R, Self::Error>,
        ) -> Result<R, Self::Error> {
            self.specs.push(spec);
            let len = spec.width - self.short;
            let slots = PadSlots {
                start: self.next_slot,
                len,
            };
            self.next_slot += len;
            let wire = vec![F::from_u64(round as u64); len];
            visit(Cow::Owned(wire), slots, F::from_u64(100 + round as u64))
        }
    }

    fn schedule() -> DegreeSchedule {
        DegreeSchedule::batched::<F>(
            3,
            [MemberDegrees {
                windows: vec![(0, vec![3, 1, 2])],
                degree: 3,
            }],
        )
        .unwrap()
    }

    #[test]
    fn rounds_are_read_at_their_format_width_and_scheduled_degree() {
        for (wire, widths) in [
            (RoundWire::Compressed, [3, 1, 2]),
            (RoundWire::Full, [4, 2, 3]),
        ] {
            let mut tape = Tape {
                next_slot: 0,
                specs: Vec::new(),
                short: 0,
            };
            let rounds = receive_masked_rounds(&schedule(), wire, &mut tape).unwrap();
            let expected: Vec<RoundSpec> = widths
                .iter()
                .zip([3, 1, 2])
                .map(|(&width, degree)| RoundSpec { width, degree })
                .collect();
            assert_eq!(tape.specs, expected);
            let starts: Vec<usize> = rounds.iter().map(|round| round.slots.start).collect();
            assert_eq!(starts, [0, widths[0], widths[0] + widths[1]]);
            let batch =
                BatchedMaskedRounds::try_new(rounds, vec![F::from_u64(1)], schedule(), wire)
                    .unwrap();
            assert_eq!(
                batch.try_instance_point(2).unwrap(),
                [101, 102].map(F::from_u64)
            );
            assert_eq!(
                batch.try_instance_point_at(1, 1).unwrap(),
                [F::from_u64(101)]
            );
        }
    }

    #[test]
    fn masked_rounds_validate_the_schedule_before_reading() {
        let mut tape = Tape {
            next_slot: 0,
            specs: Vec::new(),
            short: 0,
        };
        for (degree, wire) in [(0, RoundWire::Full), (usize::MAX, RoundWire::Compressed)] {
            let schedule = DegreeSchedule::uniform(1, degree);
            let error = receive_masked_rounds(&schedule, wire, &mut tape).unwrap_err();
            assert_eq!(tape.specs, []);
            let round = MaskedRound {
                wire: vec![F::from_u64(0)],
                slots: PadSlots { start: 0, len: 1 },
                challenge: F::from_u64(0),
            };
            let batch_error =
                BatchedMaskedRounds::try_new(vec![round], Vec::new(), schedule, wire).unwrap_err();
            for error in [error, batch_error] {
                assert!(matches!(
                    (degree, error),
                    (0, SumcheckError::ZeroBatchDegree { max_num_vars: 1 })
                        | (
                            usize::MAX,
                            SumcheckError::DegreeOverflow { degree: usize::MAX }
                        )
                ));
            }
        }

        let wire = RoundWire::Compressed;
        let schedule = DegreeSchedule::uniform(0, 0);
        let rounds = receive_masked_rounds(&schedule, wire, &mut tape).unwrap();
        assert_eq!(tape.specs, []);
        let batch = BatchedMaskedRounds::try_new(rounds, Vec::new(), schedule, wire).unwrap();
        assert_eq!(batch.rounds(), []);
    }

    #[test]
    fn a_short_wire_is_rejected() {
        let mut tape = Tape {
            next_slot: 0,
            specs: Vec::new(),
            short: 1,
        };
        assert!(matches!(
            receive_masked_rounds(&schedule(), RoundWire::Full, &mut tape),
            Err(SumcheckError::WrongRoundWidth {
                round: 0,
                expected: 4,
                got: 3
            })
        ));
        assert_eq!(tape.specs.len(), 1);
    }

    #[test]
    fn batched_rounds_must_match_their_schedule() {
        let round = |width: usize| MaskedRound {
            wire: vec![F::from_u64(0); width],
            slots: PadSlots::default(),
            challenge: F::from_u64(0),
        };
        assert!(matches!(
            BatchedMaskedRounds::try_new(
                vec![round(4), round(2)],
                Vec::new(),
                schedule(),
                RoundWire::Full
            ),
            Err(SumcheckError::WrongNumberOfRounds {
                expected: 3,
                got: 2
            })
        ));
        assert!(matches!(
            BatchedMaskedRounds::try_new(
                vec![round(4), round(3), round(3)],
                Vec::new(),
                schedule(),
                RoundWire::Full
            ),
            Err(SumcheckError::WrongRoundWidth {
                round: 1,
                expected: 2,
                got: 3
            })
        ));
    }

    #[test]
    fn masked_round_encoders_enforce_the_bound_and_fixed_width() {
        let [one, two] = [1, 2].map(F::from_u64);
        let trailing_zero = UnivariatePoly::new(vec![one, two, F::from_u64(0), F::from_u64(0)]);
        assert_eq!(
            padded_coefficients(&trailing_zero, 1).unwrap(),
            vec![one, two]
        );
        assert!(matches!(
            compressed_wire(&trailing_zero, 0),
            Err(SumcheckError::ZeroDegreeBound)
        ));
        let cubic = UnivariatePoly::new(vec![one, two, F::from_u64(0), two]);
        assert!(matches!(
            padded_coefficients(&cubic, 2),
            Err(SumcheckError::DegreeBoundExceeded { got: 3, max: 2 })
        ));
        let quadratic = UnivariatePoly::new([2, 5, 7].map(F::from_u64).to_vec());
        assert_eq!(
            padded_coefficients(&quadratic, 4).unwrap(),
            [2, 5, 7, 0, 0].map(F::from_u64)
        );
        assert_eq!(
            compressed_wire(&quadratic, 4).unwrap(),
            [2, 7, 0, 0].map(F::from_u64)
        );
    }
}
