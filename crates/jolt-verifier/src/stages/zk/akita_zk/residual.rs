use core::fmt::Debug;
use std::collections::BTreeMap;

use jolt_claims::{
    Expr, FactoredExpr, FactoredTerm, InputClaims, OutputClaims, Source, SumcheckChallenges,
    SymbolicSumcheck, Term,
};
use jolt_field::JoltField;
use jolt_sumcheck::{
    BatchedMaskedRounds, DegreeSchedule, MaskedRound, PadSlots, SumcheckDomainSpec,
};
use jolt_zk::masking::{
    lower_factored, lower_sumcheck, AffineRow, LoweringDomain, PadIndex, ProductMemo, ProductSum,
    RoundFormat, ZkError,
};

use crate::stages::ids::{VerifierChallengeId, VerifierDerivedId};
use crate::stages::relations::{
    ChallengeIdOf, ComposedOpeningId, ConcreteSumcheck, ConcreteSumcheckChallenges, DerivedIdOf,
    OpeningIdOf, RelationIdOf, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use crate::VerifierError;

pub type ResolvedExpr<F> = FactoredExpr<F, ComposedOpeningId, (), ()>;

#[derive(Clone, Copy)]
pub struct Opening<F> {
    pub masked: F,
    pub pad: PadIndex,
}

impl<F: JoltField> Opening<F> {
    pub fn affine(self) -> AffineRow<F> {
        AffineRow::masked(self.masked, self.pad)
    }
}

pub struct Member<F> {
    pub rounds: usize,
    pub input: ResolvedExpr<F>,
    pub output: ResolvedExpr<F>,
}

struct Check<F> {
    rounds: Vec<MaskedRound<F>>,
    degrees: DegreeSchedule,
    format: RoundFormat<F>,
    input: ResolvedExpr<F>,
    output: ResolvedExpr<F>,
}

pub struct JoltResidual<F> {
    openings: BTreeMap<ComposedOpeningId, Opening<F>>,
    checks: Vec<Check<F>>,
    aliases: Vec<(ComposedOpeningId, ComposedOpeningId)>,
    staged: Vec<ComposedOpeningId>,
}

fn malformed(reason: &'static str) -> ZkError {
    ZkError::InvalidRelation { reason }
}

impl<F: JoltField> JoltResidual<F> {
    pub fn new() -> Self {
        Self {
            openings: BTreeMap::new(),
            checks: Vec::new(),
            aliases: Vec::new(),
            staged: Vec::new(),
        }
    }

    pub fn opening(&self, id: ComposedOpeningId) -> Result<Opening<F>, VerifierError> {
        self.openings
            .get(&id)
            .copied()
            .ok_or(VerifierError::MissingOpeningClaim { id })
    }

    pub fn record(
        &mut self,
        ids: impl IntoIterator<Item = ComposedOpeningId>,
        (masked, slots): (Vec<F>, PadSlots),
    ) -> Result<(), VerifierError> {
        if masked.len() != slots.len {
            return Err(malformed("masked opening count differs from pad slots").into());
        }
        let end = slots
            .start
            .checked_add(slots.len)
            .ok_or(malformed("invalid opening slots"))?;
        let mut ids = ids.into_iter();
        for (pad, masked) in (slots.start..end).zip(masked) {
            let id = ids.next().ok_or(malformed("extra masked opening"))?;
            if self
                .openings
                .insert(
                    id,
                    Opening {
                        masked,
                        pad: PadIndex(pad),
                    },
                )
                .is_some()
            {
                return Err(VerifierError::UnexpectedOpeningClaim { id });
            }
        }
        if ids.next().is_some() {
            return Err(malformed("missing masked opening").into());
        }
        Ok(())
    }

    pub fn is_staged(&self, id: ComposedOpeningId) -> bool {
        self.staged.contains(&id)
    }

    pub fn record_staged(
        &mut self,
        ids: &[ComposedOpeningId],
        message: (Vec<F>, PadSlots),
    ) -> Result<(), VerifierError> {
        self.record(ids.iter().copied(), message)?;
        self.staged.extend_from_slice(ids);
        Ok(())
    }

    pub fn alias(
        &mut self,
        alias: ComposedOpeningId,
        source: ComposedOpeningId,
    ) -> Result<(), VerifierError> {
        let opening = self.opening(source)?;
        if self.openings.insert(alias, opening).is_some() {
            return Err(VerifierError::UnexpectedOpeningClaim { id: alias });
        }
        Ok(())
    }

    pub fn check_alias(&mut self, alias: ComposedOpeningId, source: ComposedOpeningId) {
        self.aliases.push((alias, source));
    }

    pub fn push_batch(
        &mut self,
        rounds: BatchedMaskedRounds<F>,
        members: Vec<Member<F>>,
    ) -> Result<(), VerifierError> {
        if members.len() != rounds.batching_coefficients().len() {
            return Err(malformed("wrong number of masked batch members").into());
        }
        let mut input = ResolvedExpr::zero();
        let mut output = ResolvedExpr::zero();
        for (member, &coefficient) in members.into_iter().zip(rounds.batching_coefficients()) {
            let padding = rounds
                .max_num_vars()
                .checked_sub(member.rounds)
                .ok_or(malformed("member exceeds masked batch rounds"))?;
            input
                .terms
                .extend(member.input.scale(coefficient * F::pow2(padding)).terms);
            output.terms.extend(member.output.scale(coefficient).terms);
        }
        self.checks.push(Check {
            degrees: rounds.degrees().clone(),
            rounds: rounds.into_rounds(),
            format: RoundFormat::Compressed,
            input,
            output,
        });
        Ok(())
    }

    pub fn push_uniskip(
        &mut self,
        degrees: DegreeSchedule,
        rounds: Vec<MaskedRound<F>>,
        domain: SumcheckDomainSpec,
        input: ResolvedExpr<F>,
        output: ComposedOpeningId,
    ) {
        self.checks.push(Check {
            degrees,
            rounds,
            format: RoundFormat::Full(domain),
            input,
            output: ResolvedExpr::product(vec![Expr {
                terms: vec![Term::source(Source::Opening(output))],
            }]),
        });
    }

    pub fn check_stages<D>(
        &self,
        domain: &mut D,
        base_slots: usize,
        decode: impl Fn(Opening<F>) -> D::Value,
    ) -> Result<(), VerifierError>
    where
        D: LoweringDomain<F, Error = ZkError>,
        D::Value: PartialEq,
    {
        let mut products = ProductMemo::default();
        let mut lower = |expr, domain: &mut D| -> Result<ProductSum<D::Value>, VerifierError> {
            Ok(lower_factored(
                expr,
                domain,
                &mut products,
                &mut |id| {
                    self.openings
                        .get(id)
                        .copied()
                        .map(&decode)
                        .ok_or(malformed("unbound Jolt opening"))
                },
                &mut |_| Err(malformed("unresolved Jolt public coefficient")),
            )?)
        };
        for check in &self.checks {
            let input = lower(&check.input, domain)?.into_value(domain)?;
            let running = lower_sumcheck(
                domain,
                base_slots,
                input,
                &check.rounds,
                &check.degrees,
                &check.format,
                |masked, pad| decode(Opening { masked, pad }),
            )?;
            lower(&check.output, domain)?.check_equals(running, domain)?;
        }
        for &(alias, source) in &self.aliases {
            let alias = decode(self.opening(alias)?);
            let source = decode(self.opening(source)?);
            domain.check_zero(domain.add(&alias, &domain.scale(&source, -F::one())))?;
        }
        Ok(())
    }
}

impl<F: JoltField> Default for JoltResidual<F> {
    fn default() -> Self {
        Self::new()
    }
}

fn resolve_factor<F, O, P, C>(
    expression: Expr<F, O, P, C>,
    derived: &mut impl FnMut(&P) -> Result<F, VerifierError>,
    challenge: &mut impl FnMut(&C) -> Result<F, VerifierError>,
) -> Result<Expr<F, ComposedOpeningId, (), ()>, VerifierError>
where
    F: JoltField,
    O: Into<ComposedOpeningId>,
{
    let terms = expression
        .terms
        .into_iter()
        .map(|term| {
            let mut coefficient = term.coefficient;
            let mut factors = Vec::new();
            for source in term.factors {
                match source {
                    Source::Opening(id) => factors.push(Source::Opening(id.into())),
                    Source::Derived(id) => coefficient *= derived(&id)?,
                    Source::Challenge(id) => coefficient *= challenge(&id)?,
                }
            }
            Ok(Term {
                coefficient,
                factors,
            })
        })
        .collect::<Result<_, VerifierError>>()?;
    Ok(Expr { terms })
}

pub(crate) fn resolve_output<F, O, P, C>(
    expression: FactoredExpr<F, O, P, C>,
    mut derived: impl FnMut(&P) -> Result<F, VerifierError>,
    mut challenge: impl FnMut(&C) -> Result<F, VerifierError>,
) -> Result<ResolvedExpr<F>, VerifierError>
where
    F: JoltField,
    O: Into<ComposedOpeningId>,
{
    let terms = expression
        .terms
        .into_iter()
        .map(|term| {
            Ok(FactoredTerm {
                coefficient: term.coefficient,
                factors: term
                    .factors
                    .into_iter()
                    .map(|factor| resolve_factor(factor, &mut derived, &mut challenge))
                    .collect::<Result<_, _>>()?,
            })
        })
        .collect::<Result<_, VerifierError>>()?;
    Ok(FactoredExpr { terms })
}

fn challenge<F: JoltField, C: Copy + Into<VerifierChallengeId>>(
    challenges: &impl SumcheckChallenges<F, C>,
    id: &C,
) -> Result<F, VerifierError> {
    challenges
        .resolve_challenge(id)
        .ok_or(VerifierError::MissingStageClaimChallenge { id: (*id).into() })
}

pub fn member_input<F: JoltField, S: ConcreteSumcheck<F>>(
    relation: &S,
    challenges: &ConcreteSumcheckChallenges<F, S>,
) -> Result<ResolvedExpr<F>, VerifierError>
where
    SumcheckInputClaims<F, S>: InputClaims<F, OpeningIdOf<F, S>>,
    SumcheckOutputClaims<F, S>: OutputClaims<F, OpeningIdOf<F, S>>,
    ConcreteSumcheckChallenges<F, S>: SumcheckChallenges<F, ChallengeIdOf<F, S>>,
    RelationIdOf<F, S>: Debug + Copy,
    OpeningIdOf<F, S>: Copy + Ord + Debug + Into<ComposedOpeningId>,
    DerivedIdOf<F, S>: Copy + Debug + Into<VerifierDerivedId>,
    ChallengeIdOf<F, S>: Copy + Debug + Into<VerifierChallengeId>,
{
    let expression = relation.symbolic().input_expression::<F>();
    Ok(ResolvedExpr {
        terms: expression
            .terms
            .into_iter()
            .map(|term| {
                let coefficient = term.coefficient;
                let mut factors = Vec::new();
                for source in term.factors {
                    factors.push(resolve_factor(
                        Expr {
                            terms: vec![Term::source(source)],
                        },
                        &mut |id| relation.derive_input_term(id, challenges),
                        &mut |id| challenge(challenges, id),
                    )?);
                }
                Ok(FactoredTerm {
                    coefficient,
                    factors,
                })
            })
            .collect::<Result<_, VerifierError>>()?,
    })
}

pub fn member<F: JoltField, S: ConcreteSumcheck<F>>(
    relation: &S,
    inputs: &SumcheckInputPoints<F, S>,
    outputs: &SumcheckOutputPoints<F, S>,
    challenges: &ConcreteSumcheckChallenges<F, S>,
) -> Result<Member<F>, VerifierError>
where
    SumcheckInputClaims<F, S>: InputClaims<F, OpeningIdOf<F, S>>,
    SumcheckOutputClaims<F, S>: OutputClaims<F, OpeningIdOf<F, S>>,
    ConcreteSumcheckChallenges<F, S>: SumcheckChallenges<F, ChallengeIdOf<F, S>>,
    RelationIdOf<F, S>: Debug + Copy,
    OpeningIdOf<F, S>: Copy + Ord + Debug + Into<ComposedOpeningId>,
    DerivedIdOf<F, S>: Copy + Debug + Into<VerifierDerivedId>,
    ChallengeIdOf<F, S>: Copy + Debug + Into<VerifierChallengeId>,
{
    Ok(Member {
        rounds: relation.rounds(),
        input: member_input(relation, challenges)?,
        output: relation.masked_output_expression(inputs, outputs, challenges)?,
    })
}

pub(crate) fn canonical_opening_ids<F: JoltField, S: ConcreteSumcheck<F>>(
    relation: &S,
) -> Result<Vec<ComposedOpeningId>, VerifierError>
where
    SumcheckInputClaims<F, S>: InputClaims<F, OpeningIdOf<F, S>>,
    SumcheckOutputClaims<F, S>: OutputClaims<F, OpeningIdOf<F, S>>,
    ConcreteSumcheckChallenges<F, S>: SumcheckChallenges<F, ChallengeIdOf<F, S>>,
    RelationIdOf<F, S>: Debug + Copy,
    OpeningIdOf<F, S>: Copy + Ord + Debug + Into<ComposedOpeningId>,
    DerivedIdOf<F, S>: Copy + Debug + Into<VerifierDerivedId>,
    ChallengeIdOf<F, S>: Copy + Debug + Into<VerifierChallengeId>,
{
    let sent = relation.wire_output_openings();
    let aliases = S::aliased_output_openings();
    let placeholder = SumcheckOutputClaims::<F, S>::from_opening_values(|id| {
        (sent.contains(id) || aliases.iter().any(|(alias, _)| alias == id)).then(F::zero)
    })
    .map_err(|error| VerifierError::MissingOpeningClaim {
        id: error.id.into(),
    })?;
    Ok(placeholder
        .canonical_order()
        .into_iter()
        .filter(|id| sent.contains(id))
        .map(Into::into)
        .collect())
}

#[cfg(test)]
mod tests {
    use jolt_akita_verifier::AkitaField;
    use jolt_claims::protocols::jolt::geometry::spartan::{
        outer_uniskip_opening, product_uniskip_opening,
    };

    use super::*;

    #[test]
    fn masked_openings_reject_duplicate_ids_and_aliases() {
        let mut residual = JoltResidual::<AkitaField>::new();
        let source = outer_uniskip_opening().into();
        let alias = product_uniskip_opening().into();
        let message = |start| (vec![AkitaField::default()], PadSlots { start, len: 1 });
        assert!(residual.record_staged(&[source], message(0)).is_ok());
        assert!(residual.alias(alias, source).is_ok());
        assert!(matches!(residual.opening(alias), Ok(opening) if opening.pad == PadIndex(0)));
        assert!(matches!(
            residual.record([source], message(1)),
            Err(VerifierError::UnexpectedOpeningClaim { id }) if id == source
        ));
        assert!(matches!(
            residual.alias(alias, source),
            Err(VerifierError::UnexpectedOpeningClaim { id }) if id == alias
        ));
    }
}
