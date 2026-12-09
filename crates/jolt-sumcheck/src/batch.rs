//! Batched-sumcheck head data shared by the two sides of the protocol.
//!
//! A batched sumcheck's *head* — per-member input claims absorbed, one batching
//! coefficient drawn per member, the padded random linear combination — is
//! computed once by the generated per-stage `begin_batch` driver
//! (`#[derive(SumcheckBatch)]` in `jolt-verifier`) and consumed by both the
//! clear verify tail and the prove-side round loop. [`BatchPrelude`] is that
//! head's output in engine form: plain positional data with no per-stage
//! types, so this crate's provers can consume it without naming any stage.
//! Its field-dependent padding contract is documented on [`BatchPrelude`].

use jolt_field::Field;

use crate::{DegreeSchedule, SumcheckError};

/// One present batch member: its input claim (the member's initial running
/// claim), its batching coefficient, and its active windows. Members are
/// ordered by stage declaration order — the Fiat-Shamir absorb/draw order.
///
/// Each window `(offset, rounds)` covers `[offset, offset + rounds)`.
/// The batch constructors require windows sorted by offset, disjoint, and
/// within the batch. The member contributes padding outside their union.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchMember<F> {
    pub input_claim: F,
    pub coefficient: F,
    pub windows: Vec<(usize, usize)>,
}

/// The computed head of a batched sumcheck: the present members (declaration
/// order), the combined claim, and the batch's degree schedule, whose length
/// is the batch's round count.
///
/// # Construction
///
/// The private degree schedule prevents struct literals and struct updates.
/// Use [`Self::try_new`] for uniform bounds and [`Self::try_new_scheduled`]
/// for per-round bounds. Changing the public scalar dimensions after
/// construction can cause [`SumcheckError::BatchScheduleMismatch`].
///
/// # Padding rules
///
/// Write `n = max_num_vars()` and `W` for the union of a member's windows.
/// The field selects the rule: invertible `F::from_u64(2)` gives
/// constant extension; otherwise the summand is zero-extended.
///
/// Under constant extension the input claim is multiplied by `2^(n - |W|)`.
/// Each inactive round contributes the constant `claim / 2` and halves the
/// running member claim. Active members receive that running claim and must
/// return polynomials at its scale, including any remaining padding. The
/// output multiplier is one.
///
/// Under zero extension the summand is multiplied by `∏_{j ∉ W} (1 - x_j)`,
/// so the input claim has multiplier one. The engine keeps a native claim `m`
/// (initially the input claim) and a padding factor `p` (initially one).
/// An inactive round contributes `p * m * (1 - X)` and updates only
/// `p *= 1 - r_j`. An active round passes `m` to the member, folds its native
/// polynomial `s` with multiplier `p`, and updates only `m = s(r_j)`.
/// Neither value is recovered by division: both may be zero. The returned
/// member claim is `p * m`.
///
/// [`Self::member_output_scale`] exposes the output multiplier to verifiers.
/// Its `challenges` are in temporal batch-round order: `challenges[j] = r_j`,
/// with a member opening at [`Self::instance_point`]. The multiplier can be zero.
/// It rejects invalid batch dimensions, an out-of-range member index, or a
/// challenge count different from `n` with a typed [`SumcheckError`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchPrelude<F> {
    pub members: Vec<BatchMember<F>>,
    /// The padded random linear combination of the members' input claims —
    /// the batch's initial running claim, under the padding rule above.
    pub claimed_sum: F,
    pub max_num_vars: usize,
    pub max_degree: usize,
    pub(crate) degrees: DegreeSchedule,
}

impl<F> BatchMember<F> {
    pub(crate) fn num_rounds(&self) -> usize {
        self.windows
            .iter()
            .fold(0usize, |total, &(_, rounds)| total.saturating_add(rounds))
    }
}

impl<F: Field> BatchMember<F> {
    pub(crate) fn validate_arity(
        &self,
        member: usize,
        rounds: usize,
    ) -> Result<(), SumcheckError<F>> {
        let expected = self.num_rounds();
        if rounds != expected {
            return Err(SumcheckError::BatchMemberRoundsMismatch {
                member,
                expected,
                got: rounds,
            });
        }
        Ok(())
    }

    fn output_scale(&self, challenges: &[F], padding: &PaddingRule<F>) -> F {
        match padding {
            PaddingRule::ConstantExtension { .. } => F::one(),
            PaddingRule::ZeroExtension => {
                let apply_gap = |scale, challenge| scale * (F::one() - challenge);
                let mut scale = F::one();
                let mut end = 0;
                let mut remaining = challenges;
                for &(offset, rounds) in self.windows.iter().filter(|&&(_, rounds)| rounds != 0) {
                    let (gap, rest) = remaining.split_at(offset - end);
                    scale = gap.iter().fold(scale, apply_gap);
                    remaining = rest.split_at(rounds).1;
                    end = offset + rounds;
                }
                remaining.iter().fold(scale, apply_gap)
            }
        }
    }
}

impl<F: Field> BatchPrelude<F> {
    /// Combine `members` into the initial claim using the [padding rule](Self).
    ///
    /// # Panics
    ///
    /// Panics if the batch dimensions or a member's windows are
    /// invalid. External callers should use [`Self::try_new`] to receive a
    /// typed error.
    #[expect(
        clippy::expect_used,
        reason = "the compatibility constructor panics on invalid dimensions as documented"
    )]
    pub fn new(members: Vec<BatchMember<F>>, max_num_vars: usize, max_degree: usize) -> Self {
        Self::try_new(members, max_num_vars, max_degree).expect("invalid sumcheck batch prelude")
    }

    /// Combine the members' claims using one public degree bound for all rounds.
    ///
    /// # Errors
    ///
    /// Returns a typed error for invalid batch dimensions or member windows.
    pub fn try_new(
        members: Vec<BatchMember<F>>,
        max_num_vars: usize,
        max_degree: usize,
    ) -> Result<Self, SumcheckError<F>> {
        validate_batch_dimensions(&members, max_num_vars, max_degree)?;
        let degrees = DegreeSchedule::uniform(max_num_vars, max_degree);
        degrees.validate_compressed_widths()?;
        Ok(Self::with_degrees(
            members,
            max_num_vars,
            max_degree,
            degrees,
        ))
    }

    /// Combine the members' claims using the batch's public per-round degree bounds.
    ///
    /// # Errors
    ///
    /// Returns a typed error for invalid member windows or degree bounds.
    pub fn try_new_scheduled(
        members: Vec<BatchMember<F>>,
        degrees: DegreeSchedule,
    ) -> Result<Self, SumcheckError<F>> {
        let max_num_vars = degrees.num_rounds();
        let max_degree = degrees.max_degree();
        validate_batch_dimensions(&members, max_num_vars, max_degree)?;
        degrees.validate_bounds()?;
        Ok(Self::with_degrees(
            members,
            max_num_vars,
            max_degree,
            degrees,
        ))
    }

    fn with_degrees(
        members: Vec<BatchMember<F>>,
        max_num_vars: usize,
        max_degree: usize,
        degrees: DegreeSchedule,
    ) -> Self {
        let padding = PaddingRule::for_field();
        let claimed_sum = members
            .iter()
            .map(|member| {
                member.coefficient
                    * padding
                        .pad_input_claim(member.input_claim, max_num_vars - member.num_rounds())
            })
            .sum();
        Self {
            members,
            claimed_sum,
            max_num_vars,
            max_degree,
            degrees,
        }
    }

    /// The public degree bound of each round, in batch round order.
    pub fn degree_schedule(&self) -> &DegreeSchedule {
        &self.degrees
    }

    /// The batch's round count.
    pub fn max_num_vars(&self) -> usize {
        self.degrees.num_rounds()
    }

    /// Returns `λ` such that an honest member's final claim is `λ * g(r_W)`.
    /// A verifier must check its reduced value against
    /// `Σ_i coefficient_i * member_output_scale(i, r) * g_i(r_W)` using the
    /// challenges returned by its own round verification. See the
    /// [padding contract](Self) for the rule and challenge order.
    ///
    /// # Errors
    ///
    /// Validates dimensions as [`crate::prove_batch`] does, including the
    /// padding-exponent limit. Then returns
    /// [`SumcheckError::RoundMemberIndexOutOfRange`] for an absent member or
    /// [`SumcheckError::WrongNumberOfRounds`] for an incorrect challenge count.
    pub fn member_output_scale(
        &self,
        member: usize,
        challenges: &[F],
    ) -> Result<F, SumcheckError<F>> {
        let described = self.member_at_point(member, challenges)?;
        Ok(described.output_scale(challenges, &PaddingRule::for_field()))
    }

    /// Returns the output multipliers in batch member order after checking the
    /// batch dimensions and challenge count once.
    ///
    /// # Errors
    /// Returns an error for invalid batch dimensions or challenge count, as
    /// [`Self::member_output_scale`] does.
    pub fn member_output_scales<'a>(
        &'a self,
        challenges: &'a [F],
    ) -> Result<impl Iterator<Item = F> + 'a, SumcheckError<F>> {
        self.validate()?;
        self.validate_challenge_count(challenges)?;
        let padding = PaddingRule::for_field();
        Ok(self
            .members
            .iter()
            .map(move |member| member.output_scale(challenges, &padding)))
    }

    /// Returns the member's opening point in local round order by concatenating
    /// the challenge slices of its windows.
    ///
    /// # Errors
    ///
    /// Validates the batch, member index and challenge count as
    /// [`Self::member_output_scale`] does. Rejects a member whose windows
    /// do not cover exactly `expected_rounds` coordinates.
    pub fn instance_point(
        &self,
        member: usize,
        expected_rounds: usize,
        challenges: &[F],
    ) -> Result<Vec<F>, SumcheckError<F>> {
        let described = self.member_at_point(member, challenges)?;
        described.validate_arity(member, expected_rounds)?;
        let mut point = Vec::with_capacity(expected_rounds);
        for &(offset, rounds) in &described.windows {
            point.extend_from_slice(instance_window(challenges, offset, rounds)?);
        }
        Ok(point)
    }

    fn member_at_point(
        &self,
        member: usize,
        challenges: &[F],
    ) -> Result<&BatchMember<F>, SumcheckError<F>> {
        self.validate()?;
        let described =
            self.members
                .get(member)
                .ok_or(SumcheckError::RoundMemberIndexOutOfRange {
                    member,
                    members: self.members.len(),
                })?;
        self.validate_challenge_count(challenges)?;
        Ok(described)
    }

    fn validate_challenge_count(&self, challenges: &[F]) -> Result<(), SumcheckError<F>> {
        if challenges.len() != self.max_num_vars() {
            return Err(SumcheckError::WrongNumberOfRounds {
                expected: self.max_num_vars(),
                got: challenges.len(),
            });
        }
        Ok(())
    }

    pub(crate) fn validate(&self) -> Result<(), SumcheckError<F>> {
        validate_batch_dimensions(&self.members, self.max_num_vars, self.max_degree)?;
        let scheduled_rounds = self.degrees.num_rounds();
        let scheduled_degree = self.degrees.max_degree();
        if self.max_num_vars != scheduled_rounds || self.max_degree != scheduled_degree {
            DegreeSchedule::uniform(self.max_num_vars, self.max_degree)
                .validate_compressed_widths()?;
            return Err(SumcheckError::BatchScheduleMismatch {
                rounds: self.max_num_vars,
                degree: self.max_degree,
                scheduled_rounds,
                scheduled_degree,
            });
        }
        self.degrees.validate_bounds()
    }
}

pub(crate) enum PaddingRule<F> {
    ConstantExtension {
        #[cfg_attr(
            not(feature = "prover"),
            expect(dead_code, reason = "only the prover halves inactive rounds")
        )]
        two_inv: F,
    },
    ZeroExtension,
}

impl<F: Field> PaddingRule<F> {
    pub(crate) fn for_field() -> Self {
        match F::from_u64(2).inverse() {
            Some(two_inv) => Self::ConstantExtension { two_inv },
            None => Self::ZeroExtension,
        }
    }

    pub(crate) fn pad_input_claim(&self, claim: F, exponent: usize) -> F {
        match self {
            Self::ConstantExtension { .. } => claim.mul_pow_2(exponent),
            Self::ZeroExtension => claim,
        }
    }
}

fn validate_batch_dimensions<F: Field>(
    members: &[BatchMember<F>],
    max_num_vars: usize,
    max_degree: usize,
) -> Result<(), SumcheckError<F>> {
    if max_degree.checked_add(1).is_none() {
        return Err(SumcheckError::DegreeOverflow { degree: max_degree });
    }
    validate_member_windows(members, max_num_vars)
}

fn validate_member_windows<F: Field>(
    members: &[BatchMember<F>],
    max_num_vars: usize,
) -> Result<(), SumcheckError<F>> {
    for (member, described) in members.iter().enumerate() {
        let rounds = described.num_rounds();
        let exponent =
            max_num_vars
                .checked_sub(rounds)
                .ok_or(SumcheckError::BatchMemberRoundsOutOfRange {
                    member,
                    rounds,
                    max_num_vars,
                })?;
        // `Ring::mul_pow_2` panics above 255.
        if exponent > 255 {
            return Err(SumcheckError::BatchPaddingExponentOutOfRange { member, exponent });
        }
        validate_windows(member, max_num_vars, described.windows.iter().copied())?;
    }
    Ok(())
}

pub(crate) fn validate_windows<F: Field>(
    member: usize,
    max_num_vars: usize,
    windows: impl IntoIterator<Item = (usize, usize)>,
) -> Result<(), SumcheckError<F>> {
    let mut previous_offset = 0;
    let mut previous_end = 0;
    for (window, (offset, rounds)) in windows.into_iter().enumerate() {
        let end = offset
            .checked_add(rounds)
            .ok_or(SumcheckError::BatchMemberWindowOverflow {
                member,
                offset,
                rounds,
            })?;
        if end > max_num_vars {
            return Err(SumcheckError::BatchMemberWindowOutOfRange {
                member,
                offset,
                rounds,
                max_num_vars,
            });
        }
        if offset < previous_offset {
            return Err(SumcheckError::BatchMemberWindowsUnsorted { member, window });
        }
        previous_offset = offset;
        if rounds != 0 {
            if offset < previous_end {
                return Err(SumcheckError::BatchMemberWindowsOverlap { member, window });
            }
            previous_end = end;
        }
    }
    Ok(())
}

/// The tail-aligned offset `max_num_vars - num_vars` of a member with
/// `num_vars` rounds in a batch of `max_num_vars` rounds, `total` of which
/// were recorded.
pub(crate) fn tail_offset<F: Field>(
    max_num_vars: usize,
    num_vars: usize,
    total: usize,
) -> Result<usize, SumcheckError<F>> {
    max_num_vars
        .checked_sub(num_vars)
        .ok_or(SumcheckError::BatchedPointOutOfRange {
            offset: 0,
            num_vars,
            total,
        })
}

/// The `num_vars` recorded rounds starting at `offset`.
pub(crate) fn instance_window<F: Field, R>(
    rounds: &[R],
    offset: usize,
    num_vars: usize,
) -> Result<&[R], SumcheckError<F>> {
    let end = offset
        .checked_add(num_vars)
        .ok_or(SumcheckError::BatchedPointRangeOverflow { offset, num_vars })?;
    rounds
        .get(offset..end)
        .ok_or(SumcheckError::BatchedPointOutOfRange {
            offset,
            num_vars,
            total: rounds.len(),
        })
}

#[cfg(test)]
mod tests {
    use jolt_field::{Prime64Offset59, Ring};

    use super::{BatchMember, BatchPrelude};
    use crate::{DegreeSchedule, SumcheckError};

    type F = Prime64Offset59;

    fn member(rounds: usize, offset: usize) -> BatchMember<F> {
        BatchMember {
            input_claim: F::from_u64(1),
            coefficient: F::from_u64(1),
            windows: vec![(offset, rounds)],
        }
    }

    #[test]
    fn checked_uniform_constructor_accepts_a_large_batch_without_members() {
        let result = BatchPrelude::<F>::try_new(Vec::new(), usize::MAX, 1);
        assert!(matches!(
            result,
            Ok(prelude)
                if prelude.members.is_empty()
                    && prelude.degree_schedule().num_rounds() == usize::MAX
                    && prelude.degree_schedule().max_degree() == 1
        ));
    }

    #[test]
    fn checked_constructor_rejects_rounds_larger_than_batch() {
        assert!(matches!(
            BatchPrelude::try_new_scheduled(vec![member(3, 0)], DegreeSchedule::uniform(2, 1)),
            Err(SumcheckError::BatchMemberRoundsOutOfRange {
                member: 0,
                rounds: 3,
                max_num_vars: 2
            })
        ));
    }

    #[test]
    fn checked_constructor_rejects_window_overflow() {
        assert!(matches!(
            BatchPrelude::try_new_scheduled(
                vec![member(1, usize::MAX)],
                DegreeSchedule::uniform(2, 1)
            ),
            Err(SumcheckError::BatchMemberWindowOverflow {
                member: 0,
                offset: usize::MAX,
                rounds: 1
            })
        ));
    }

    #[test]
    fn checked_constructor_rejects_window_outside_batch() {
        assert!(matches!(
            BatchPrelude::try_new_scheduled(vec![member(2, 1)], DegreeSchedule::uniform(2, 1)),
            Err(SumcheckError::BatchMemberWindowOutOfRange {
                member: 0,
                offset: 1,
                rounds: 2,
                max_num_vars: 2
            })
        ));
    }

    #[test]
    fn checked_constructor_rejects_overlapping_and_unsorted_windows() {
        let mut described = member(1, 0);
        let check =
            |member| BatchPrelude::try_new_scheduled(vec![member], DegreeSchedule::uniform(5, 1));
        described.windows = vec![(0, 2), (1, 2)];
        assert!(matches!(
            check(described.clone()),
            Err(SumcheckError::BatchMemberWindowsOverlap {
                member: 0,
                window: 1
            })
        ));
        described.windows = vec![(3, 1), (1, 1)];
        assert!(matches!(
            check(described),
            Err(SumcheckError::BatchMemberWindowsUnsorted {
                member: 0,
                window: 1
            })
        ));
    }

    #[test]
    fn checked_constructor_rejects_degree_overflow() {
        assert!(matches!(
            BatchPrelude::<F>::try_new_scheduled(
                Vec::new(),
                DegreeSchedule::uniform(1, usize::MAX)
            ),
            Err(SumcheckError::DegreeOverflow { degree: usize::MAX })
        ));
    }
}
