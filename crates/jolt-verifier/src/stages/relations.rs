//! Shared per-relation opening-claim plumbing.
//!
//! The claim contracts in `jolt-protocol-traits` define canonical opening order
//! from the field declarations of each relation's claim struct.
//! [`OutputAppend::append_openings`] uses that order for transcript absorption.

pub use jolt_protocol_traits::claims::{InputClaims, OutputClaims, SumcheckChallenges};

/// `#[derive(SumcheckBatch)]` generates a stage's aggregate claim types from a
/// struct of [`ConcreteSumcheck`] instances; re-exported here alongside the
/// per-relation claim plumbing it composes. See `specs/sumcheck-batch-derive.md`.
pub use jolt_protocol_traits::relations::SumcheckBatch;

use core::any::TypeId;
use core::fmt::Debug;
use std::collections::BTreeSet;

use jolt_claims::protocols::field_inline::{
    FieldInlineChallengeId, FieldInlineDerivedId, FieldInlineOpeningId,
};
use jolt_claims::protocols::jolt::{JoltChallengeId, JoltDerivedId, JoltOpeningId};
use jolt_field::JoltField;
use jolt_protocol_traits::expr::{Expr, SymbolicSumcheck};
use jolt_sumcheck::SumcheckError;
use jolt_transcript::{FieldTranscript, PrivateChannel};

use crate::stages::ids::{VerifierChallengeId, VerifierDerivedId};
use crate::VerifierError;

/// Re-exported for the `#[derive(SumcheckBatch)]`-generated batch-wide alias
/// resolver, whose closure is typed at the composite id so members from any
/// protocol family can chain into it.
pub use jolt_protocol_traits::ids::composed::ComposedOpeningId;

mod native_id {
    use core::any::TypeId;

    // Only the verifier can classify a native type as a built-in id.
    pub trait NativeId {
        fn native_type_id() -> TypeId;
    }

    impl<T: 'static> NativeId for T {
        fn native_type_id() -> TypeId {
            TypeId::of::<T>()
        }
    }
}

use native_id::NativeId;

/// Transcript-side companion to [`OutputClaims`]: append a relation's produced
/// openings to the Fiat-Shamir transcript in canonical order.
///
/// The blanket implementation uses [`OutputClaims::opening_values`] to keep
/// transcript absorption in the claim struct's canonical order.
pub trait OutputAppend<F: JoltField>: OutputClaims<F> {
    /// Append every produced opening to the transcript in canonical
    /// ([`OutputClaims::opening_values`]) order. This is the Fiat-Shamir order
    /// and MUST match the order in which the
    /// prover commits the openings.
    fn append_openings<T: FieldTranscript<F>>(&self, transcript: &mut T) {
        transcript.append_private(&self.opening_values());
    }
}

impl<F: JoltField, C: OutputClaims<F>> OutputAppend<F> for C {}

/// The drawn Fiat-Shamir challenges of a [`ConcreteSumcheck`] instance: a readable
/// alias for the relation's `Challenges<F>` projection through its symbolic
/// relation. This is the struct [`ConcreteSumcheck::draw_challenges`] returns and
/// that [`input_claim`](ConcreteSumcheck::input_claim) /
/// [`expected_output`](ConcreteSumcheck::expected_output) resolve the challenge leg
/// against.
pub type ConcreteSumcheckChallenges<F, S> =
    <<S as ConcreteSumcheck<F>>::Symbolic as SymbolicSumcheck>::Challenges<F>;

/// A [`ConcreteSumcheck`]'s consumed-claim values (wire form; implements [`InputClaims`]).
pub type SumcheckInputClaims<F, S> =
    <<S as ConcreteSumcheck<F>>::Symbolic as SymbolicSumcheck>::Inputs<F>;
/// A [`ConcreteSumcheck`]'s consumed-claim opening points (carries per-field accessors).
pub type SumcheckInputPoints<F, S> =
    <<S as ConcreteSumcheck<F>>::Symbolic as SymbolicSumcheck>::Inputs<::std::vec::Vec<F>>;
/// A [`ConcreteSumcheck`]'s produced-claim values (wire form; implements [`OutputClaims`]).
pub type SumcheckOutputClaims<F, S> =
    <<S as ConcreteSumcheck<F>>::Symbolic as SymbolicSumcheck>::Outputs<F>;
/// A [`ConcreteSumcheck`]'s produced-claim opening points (carries per-field accessors).
pub type SumcheckOutputPoints<F, S> =
    <<S as ConcreteSumcheck<F>>::Symbolic as SymbolicSumcheck>::Outputs<::std::vec::Vec<F>>;

/// A [`ConcreteSumcheck`]'s symbolic relation.
pub type SymbolicOf<F, S> = <S as ConcreteSumcheck<F>>::Symbolic;
/// A [`ConcreteSumcheck`]'s relation-id type, projected through its symbolic relation.
pub type RelationIdOf<F, S> = <SymbolicOf<F, S> as SymbolicSumcheck>::RelationId;
/// A [`ConcreteSumcheck`]'s opening-id type, projected through its symbolic relation.
pub type OpeningIdOf<F, S> = <SymbolicOf<F, S> as SymbolicSumcheck>::OpeningId;
/// A [`ConcreteSumcheck`]'s derived-id type, projected through its symbolic relation.
pub type DerivedIdOf<F, S> = <SymbolicOf<F, S> as SymbolicSumcheck>::DerivedId;
/// A [`ConcreteSumcheck`]'s challenge-id type, projected through its symbolic relation.
pub type ChallengeIdOf<F, S> = <SymbolicOf<F, S> as SymbolicSumcheck>::ChallengeId;
/// The expression type a concrete relation can store and reuse to list output openings.
pub type ConcreteOutputExpr<F, S> =
    Expr<F, OpeningIdOf<F, S>, DerivedIdOf<F, S>, ChallengeIdOf<F, S>>;

/// A single sumcheck instance, driven identically by the prover (while producing
/// its proof) and the verifier (after checking it).
///
/// Each relation's consumed/produced claims are split into a *Values* form (the
/// serialized wire form, the cell-generic claim struct at `F` — one value per
/// opening) and a *Points* form (the derived opening points, the same struct at
/// `Vec<F>` — one point per opening). Methods that need only points
/// ([`derive_opening_points`](Self::derive_opening_points),
/// [`derive_output_term`](Self::derive_output_term)) take the Points forms and run
/// in both modes; methods that read values ([`input_claim`](Self::input_claim),
/// [`expected_output`](Self::expected_output)) take the Values forms. This makes
/// "a ZK opening carries no value" a compile-time fact.
///
/// The symbolic relation's opening, derived, and challenge ID types must be
/// `'static`. If you use custom ID wrappers, set
/// [`EXTERNAL_ID_FAMILY`](Self::EXTERNAL_ID_FAMILY) and convert each ID into
/// the `External` variant of its composite enum with that family.
pub trait ConcreteSumcheck<F: JoltField>: Clone + Send + Sync
where
    SumcheckInputClaims<F, Self>: InputClaims<F, OpeningIdOf<F, Self>>,
    SumcheckOutputClaims<F, Self>: OutputClaims<F, OpeningIdOf<F, Self>>,
    ConcreteSumcheckChallenges<F, Self>: SumcheckChallenges<F, ChallengeIdOf<F, Self>>,
    RelationIdOf<F, Self>: Debug + Copy,
    OpeningIdOf<F, Self>: Copy + Ord + Debug + Into<ComposedOpeningId> + NativeId,
    DerivedIdOf<F, Self>: Copy + Debug + Into<VerifierDerivedId> + NativeId,
    ChallengeIdOf<F, Self>: Copy + Debug + Into<VerifierChallengeId> + NativeId,
{
    /// The relation's pure symbolic algebra: id types, sumcheck spec, and the
    /// input `Expr` / output `FactoredExpr`. The concrete instance holds its `Self::Symbolic` and
    /// sources its claim expressions and spec from it. The id family is the
    /// symbolic relation's own — every id this trait exposes is a projection of
    /// it, so relations from any protocol family (jolt, field-inline) implement
    /// one trait.
    type Symbolic: SymbolicSumcheck;

    /// The family for this member's external opening, derived, and challenge ids.
    /// External members must declare their family. The verifier uses `None` for
    /// members whose native id types belong to the built-in protocols.
    const EXTERNAL_ID_FAMILY: Option<&'static str> = None;

    fn symbolic(&self) -> &Self::Symbolic;

    fn id(&self) -> RelationIdOf<F, Self> {
        Self::Symbolic::id()
    }

    fn rounds(&self) -> usize {
        self.symbolic().rounds()
    }

    /// The maximum degree bound for any round of this relation.
    fn degree(&self) -> usize {
        self.symbolic().degree()
    }

    /// The declared degree bounds in the instance's round order, with exactly
    /// [`Self::rounds`] entries. Uses the symbolic schedule unless the concrete
    /// relation changes the maximum degree. Derive bounds from verifier-approved
    /// statement data. Each bound must be at most [`Self::degree`] and cover
    /// the honest round polynomial for every assignment of the earlier
    /// challenges.
    ///
    /// # Errors
    ///
    /// Returns [`SumcheckError::ScheduleAllocationFailed`] if storage for the
    /// bounds cannot be allocated.
    fn round_degrees(&self) -> Result<Vec<usize>, SumcheckError<F>> {
        let rounds = self.rounds();
        let mut degrees = Vec::new();
        degrees
            .try_reserve_exact(rounds)
            .map_err(|_| SumcheckError::ScheduleAllocationFailed { rounds })?;
        degrees.resize(rounds, self.degree());
        Ok(degrees)
    }

    /// The symbolic round bounds used by native Jolt stage batches.
    ///
    /// # Errors
    ///
    /// Returns [`SumcheckError::ScheduleAllocationFailed`] if storage for the
    /// bounds cannot be allocated.
    fn symbolic_round_degrees(&self) -> Result<Vec<usize>, SumcheckError<F>> {
        let mut degrees = self.round_degrees()?;
        let symbolic = self.symbolic();
        for (round, degree) in degrees.iter_mut().enumerate() {
            *degree = symbolic.round_degree(round);
        }
        Ok(degrees)
    }

    /// Draw this instance's own (instance-private) Fiat-Shamir challenges from the
    /// transcript, in the exact order the stage's inline draw uses. Batch-level
    /// coefficients and the shared binding vector are NOT drawn here.
    ///
    /// The default draws one `challenge()` per `Challenges` field, in
    /// declaration order, via [`SumcheckChallenges::from_transcript_values`]. This is
    /// the correct draw for the common case — a relation whose challenges are each a
    /// single `challenge()` (and for [`NoChallenges`](::jolt_claims::NoChallenges),
    /// which has no fields, it draws nothing). A `challenge_powers(n)` draw
    /// reduces to this case: it performs exactly one squeeze and the relation keeps
    /// the degree-1 power, which equals that squeezed scalar. Only relations whose
    /// draw is genuinely different — an extra transcript append (a domain
    /// separator), a value re-roll, or a powers draw whose kept value is not the
    /// squeezed scalar — override this.
    ///
    /// The bound is `SumcheckChallenges` — which every `Challenges` already
    /// implements — so the default needs no separate `Default` derive. It errors
    /// only if the transcript refuses a draw: the stream of single challenges it
    /// supplies is otherwise unbounded.
    fn draw_challenges<T: FieldTranscript<F>>(
        &self,
        transcript: &mut T,
    ) -> Result<ConcreteSumcheckChallenges<F, Self>, VerifierError> {
        // The stream stops at the first refused draw, which is reported as
        // such rather than as a missing challenge.
        let mut rejected = false;
        let challenges = SumcheckChallenges::from_transcript_values(
            ::core::iter::repeat_with(|| transcript.challenge())
                .map_while(|draw| draw.map_err(|_| rejected = true).ok()),
        );
        if rejected {
            return Err(VerifierError::TranscriptRejected);
        }
        challenges.map_err(VerifierError::from)
    }

    /// This relation's cross-relation opening aliases, as `(aliased, canonical
    /// source)` id pairs: each aliased opening is produced by this relation's
    /// output expression (`FactoredExpr`) but is the same polynomial, at the same (structurally
    /// identical) point, as the `source` opening produced by another member of the
    /// same stage batch. Aliased openings appear on the wire claims struct as
    /// plain (present) cells but are absorbed/committed once via their source, so
    /// the generated drivers use this set three ways: the absorb skips the aliased
    /// ids, the shape/count arithmetic subtracts them (see
    /// [`wire_output_openings`](Self::wire_output_openings)), and the generated
    /// `validate_aliases` — run by every `expected_final_claim` — enforces the
    /// wire copies equal their sources. That equality check is load-bearing: the
    /// aliased cells are never Fiat-Shamir-absorbed and the batch fold pins only
    /// their random linear combination, so downstream consumers reading a copy
    /// rely on it. BlindFold's `OpeningAlias` wiring is derived from these same
    /// pairs, which is why this is an associated function (no instance state): the
    /// alias structure is a constant of the relation, consumable without
    /// constructing one.
    ///
    /// Point equality is NOT checked at runtime: opening points are derived (not
    /// wire data), and an alias is only declarable when both relations bind the
    /// same batch-point slice and derive it identically — a structural invariant.
    /// The declaration invariants are pinned by hand-written tests in each
    /// declaring stage: `alias_declarations_are_valid` checks alias ownership,
    /// output-expression membership, and canonical wire membership, while
    /// `aliased_members_derive_identical_opening_points` checks matching round
    /// counts, offsets, and derived opening points.
    fn aliased_output_openings() -> Vec<(OpeningIdOf<F, Self>, OpeningIdOf<F, Self>)>
    where
        Self: Sized,
    {
        Vec::new()
    }

    /// Returns a stored output expression to reuse when listing wire openings.
    /// Build it from the instance's [`Self::symbolic`] relation at construction.
    /// The verifier trusts it to list the same ids as
    /// [`SymbolicSumcheck::expected_output_openings`].
    fn cached_output_expression(&self) -> Option<&ConcreteOutputExpr<F, Self>> {
        None
    }

    /// The opening ids this instance absorbs into the transcript (and commits in
    /// ZK): the output-expression-referenced set minus the aliased openings (absorbed
    /// once via their canonical source). The generated `output_claim_count` sums
    /// these; the generated `validate_output_claims` compares the wire claims
    /// against them. A relation that absorbs openings its own output expression does
    /// not reference (values whose constraining fold happens downstream, e.g. the
    /// product remainder's stage-6a-consumed flags) overrides this to add them.
    fn wire_output_openings(&self) -> BTreeSet<OpeningIdOf<F, Self>>
    where
        Self: Sized,
    {
        let mut openings = match self.cached_output_expression() {
            Some(output) => output.openings().copied().collect(),
            None => self.symbolic().expected_output_openings::<F>(),
        };
        for (aliased, _) in Self::aliased_output_openings() {
            let _ = openings.remove(&aliased);
        }
        openings
    }

    /// The offset of this instance's point within the batch challenge vector: the
    /// instance is bound on `batch_point[offset .. offset + rounds]`. Defaults to
    /// the front-loaded suffix (`batch_num_vars - rounds`); the two-phase address
    /// relations (stages 6/7) override to `0` (the prefix), and the stage-2 RAM
    /// relations to their phase-1 offset. Consumed by the generated
    /// `derive_opening_points` driver when slicing each member's point.
    fn instance_point_offset(&self, batch_num_vars: usize) -> Result<usize, VerifierError> {
        batch_num_vars.checked_sub(self.rounds()).ok_or_else(|| {
            VerifierError::StageClaimSumcheckFailed {
                stage: format!("{:?}", self.id()),
                reason: format!(
                    "batch challenge vector has {batch_num_vars} entries, fewer than the \
                     instance's {} rounds",
                    self.rounds()
                ),
            }
        })
    }

    /// The `batch_point[offset .. offset + rounds]` slice this instance is bound
    /// on, where `offset` is [`instance_point_offset`](Self::instance_point_offset)
    /// (the overridable knob; this method is the derived slice, so the
    /// offset/rounds pairing is single-sourced). Called by the generated
    /// `derive_opening_points` when slicing each member's point.
    fn instance_point<'a>(&self, batch_point: &'a [F]) -> Result<&'a [F], VerifierError> {
        let offset = self.instance_point_offset(batch_point.len())?;
        let rounds = self.rounds();
        offset
            .checked_add(rounds)
            .and_then(|end| batch_point.get(offset..end))
            .ok_or(VerifierError::StageClaimSumcheckFailed {
                stage: format!("{:?}", self.id()),
                reason: format!(
                    "instance point [{offset}, {offset} + {rounds}) exceeds the batch \
                     challenge vector ({} entries)",
                    batch_point.len(),
                ),
            })
    }

    /// Map this instance's sumcheck point and the upstream input points into the
    /// produced openings' points. Value-independent, so it runs in both the clear
    /// and ZK paths; any cross-input consistency required for a well-defined point
    /// (e.g. address agreement) is checked here.
    fn derive_opening_points(
        &self,
        sumcheck_point: &[F],
        input_points: &SumcheckInputPoints<F, Self>,
    ) -> Result<SumcheckOutputPoints<F, Self>, VerifierError>;

    /// Resolve a `Derived` in this relation's **input** expression: from the drawn
    /// challenges. The input claim is the claimed sum *before* binding, so no
    /// produced openings and no bound point are available here. Defaults to "no
    /// input deriveds"; overridden by relations that have them (e.g. `RamValCheck`'s
    /// `InitEval`/`InitSelector`).
    fn derive_input_term(
        &self,
        id: &DerivedIdOf<F, Self>,
        _challenges: &ConcreteSumcheckChallenges<F, Self>,
    ) -> Result<F, VerifierError> {
        Err(VerifierError::MissingStageClaimDerived {
            id: checked_derived_id::<F, Self>(*id)?,
        })
    }

    /// Resolve a `Derived` in this relation's **output** expression: from the input
    /// points, the produced openings' points (the bound point, post-binding), and the
    /// drawn challenges. The output claim is checked *after* binding, so the produced
    /// openings' points exist — hence `output_points` is non-optional. Most `eq`/`lt`
    /// deriveds live here (they evaluate at this sumcheck's bound point). Defaults to
    /// "no output deriveds"; overridden by relations that have them.
    fn derive_output_term(
        &self,
        id: &DerivedIdOf<F, Self>,
        _input_points: &SumcheckInputPoints<F, Self>,
        _output_points: &SumcheckOutputPoints<F, Self>,
        _challenges: &ConcreteSumcheckChallenges<F, Self>,
    ) -> Result<F, VerifierError> {
        Err(VerifierError::MissingStageClaimDerived {
            id: checked_derived_id::<F, Self>(*id)?,
        })
    }

    /// The input claim (claimed sum), evaluated from the input `Expr` against the
    /// wired input opening values and the drawn `challenges`. Shared by prover and
    /// verifier; clear only. The challenge leg resolves through the drawn
    /// [`Challenges`](SumcheckChallenges) struct (not a stored scalar), so the value
    /// the verifier folds is exactly the one [`draw_challenges`](Self::draw_challenges)
    /// produced.
    fn input_claim(
        &self,
        input_values: &SumcheckInputClaims<F, Self>,
        challenges: &ConcreteSumcheckChallenges<F, Self>,
    ) -> Result<F, VerifierError> {
        self.symbolic().input_expression::<F>().try_evaluate(
            |id| {
                let composite = checked_opening_id::<F, Self>(*id)?;
                input_values
                    .resolve_input(id)
                    .ok_or(VerifierError::MissingOpeningClaim { id: composite })
            },
            |id| {
                let composite = checked_challenge_id::<F, Self>(*id)?;
                challenges
                    .resolve_challenge(id)
                    .ok_or(VerifierError::MissingStageClaimChallenge { id: composite })
            },
            |id| {
                let _ = checked_derived_id::<F, Self>(*id)?;
                self.derive_input_term(id, challenges)
            },
        )
    }

    /// The expected output claim, evaluated from the produced opening *values*, the
    /// produced opening *points* (for output deriveds), the input points, the drawn
    /// `challenges`, and the relation's derived public values. Shared by prover and
    /// verifier; clear only.
    fn expected_output(
        &self,
        input_points: &SumcheckInputPoints<F, Self>,
        output_values: &SumcheckOutputClaims<F, Self>,
        output_points: &SumcheckOutputPoints<F, Self>,
        challenges: &ConcreteSumcheckChallenges<F, Self>,
    ) -> Result<F, VerifierError> {
        evaluate_output_expression(self, output_values, challenges, |id| {
            self.derive_output_term(id, input_points, output_points, challenges)
        })
    }
}

fn accepts_opening_id<F: JoltField, I: ConcreteSumcheck<F>>(id: ComposedOpeningId) -> bool {
    let native = OpeningIdOf::<F, I>::native_type_id();
    match id {
        ComposedOpeningId::Jolt(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native == TypeId::of::<JoltOpeningId>()
                    || native == TypeId::of::<ComposedOpeningId>())
        }
        ComposedOpeningId::FieldInline(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native == TypeId::of::<FieldInlineOpeningId>()
                    || native == TypeId::of::<ComposedOpeningId>())
        }
        ComposedOpeningId::External(id) => I::EXTERNAL_ID_FAMILY == Some(id.family),
    }
}

fn checked_opening_id<F: JoltField, I: ConcreteSumcheck<F>>(
    native: OpeningIdOf<F, I>,
) -> Result<ComposedOpeningId, VerifierError> {
    let id = native.into();
    checked_member_id::<F, I, _>(id, accepts_opening_id::<F, I>(id))
}

fn checked_derived_id<F: JoltField, I: ConcreteSumcheck<F>>(
    native: DerivedIdOf<F, I>,
) -> Result<VerifierDerivedId, VerifierError> {
    let id = native.into();
    let native_type = DerivedIdOf::<F, I>::native_type_id();
    let accepted = match id {
        VerifierDerivedId::Jolt(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native_type == TypeId::of::<JoltDerivedId>()
                    || native_type == TypeId::of::<VerifierDerivedId>())
        }
        VerifierDerivedId::FieldInline(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native_type == TypeId::of::<FieldInlineDerivedId>()
                    || native_type == TypeId::of::<VerifierDerivedId>())
        }
        VerifierDerivedId::External(id) => I::EXTERNAL_ID_FAMILY == Some(id.family),
    };
    checked_member_id::<F, I, _>(id, accepted)
}

fn checked_challenge_id<F: JoltField, I: ConcreteSumcheck<F>>(
    native: ChallengeIdOf<F, I>,
) -> Result<VerifierChallengeId, VerifierError> {
    let id = native.into();
    let native_type = ChallengeIdOf::<F, I>::native_type_id();
    let accepted = match id {
        VerifierChallengeId::Jolt(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native_type == TypeId::of::<JoltChallengeId>()
                    || native_type == TypeId::of::<VerifierChallengeId>())
        }
        VerifierChallengeId::FieldInline(_) => {
            I::EXTERNAL_ID_FAMILY.is_none()
                && (native_type == TypeId::of::<FieldInlineChallengeId>()
                    || native_type == TypeId::of::<VerifierChallengeId>())
        }
        VerifierChallengeId::External(id) => I::EXTERNAL_ID_FAMILY == Some(id.family),
    };
    checked_member_id::<F, I, _>(id, accepted)
}

fn checked_member_id<F: JoltField, I: ConcreteSumcheck<F>, C: Debug>(
    id: C,
    accepted: bool,
) -> Result<C, VerifierError> {
    if !accepted {
        return Err(stage_claim_failed(
            I::Symbolic::id(),
            format!("claim id conversion produced {id:?} outside the member's namespace"),
        ));
    }
    Ok(id)
}

/// Evaluate the canonical output expression with a per-call derived-value
/// resolver. Relations can share public computations across terms without
/// restating the expression or changing opening and challenge resolution.
#[inline]
pub(crate) fn evaluate_output_expression<F, S>(
    relation: &S,
    output_values: &SumcheckOutputClaims<F, S>,
    challenges: &ConcreteSumcheckChallenges<F, S>,
    mut derived: impl FnMut(&DerivedIdOf<F, S>) -> Result<F, VerifierError>,
) -> Result<F, VerifierError>
where
    F: JoltField,
    S: ConcreteSumcheck<F>,
{
    relation.symbolic().try_evaluate_output(
        |id| {
            let composite = checked_opening_id::<F, S>(*id)?;
            output_values
                .resolve_output(id)
                .ok_or(VerifierError::MissingOpeningClaim { id: composite })
        },
        |id| {
            let composite = checked_challenge_id::<F, S>(*id)?;
            challenges
                .resolve_challenge(id)
                .ok_or(VerifierError::MissingStageClaimChallenge { id: composite })
        },
        |id| {
            let _ = checked_derived_id::<F, S>(*id)?;
            derived(id)
        },
    )
}

/// One member's absorbed opening scalars: its claims' `canonical_order`-aligned
/// values minus the member's [aliased
/// openings](ConcreteSumcheck::aliased_output_openings) (absorbed once via
/// their canonical source relation). Called by the generated `opening_values`
/// per member, in member declaration order.
pub fn absorbed_opening_values<F, I>(claims: &SumcheckOutputClaims<F, I>) -> Vec<F>
where
    F: JoltField,
    I: ConcreteSumcheck<F>,
    SumcheckOutputClaims<F, I>: OutputClaims<F, OpeningIdOf<F, I>>,
    OpeningIdOf<F, I>: Ord,
{
    let skip: BTreeSet<_> = I::aliased_output_openings()
        .into_iter()
        .map(|(aliased, _)| aliased)
        .collect();
    claims
        .canonical_order()
        .into_iter()
        .zip(claims.opening_values())
        .filter(|(id, _)| !skip.contains(id))
        .map(|(_, value)| value)
        .collect()
}

/// Assert an optional member's output-claims presence agrees with the instance:
/// reject a present instance missing its claims cell, and reject claims
/// supplied for an absent instance. Called by the generated
/// `validate_output_claims` for each `Option` member (before its shape check),
/// and directly by a stage that curates its own shape checks (stage 6b).
pub fn validate_member_presence<F, I>(
    member: Option<&I>,
    claims: Option<&SumcheckOutputClaims<F, I>>,
) -> Result<(), VerifierError>
where
    F: JoltField,
    I: ConcreteSumcheck<F>,
    SumcheckOutputClaims<F, I>: OutputClaims<F, OpeningIdOf<F, I>>,
    // The diagnostic formats the relation id, so the helper spans every
    // protocol family a batch mixes (the derive's own presence errors use the
    // same string-typed variant).
    <SymbolicOf<F, I> as SymbolicSumcheck>::RelationId: Debug,
{
    match (member, claims) {
        (Some(_), Some(_)) | (None, None) => Ok(()),
        (Some(member), None) => Err(VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", member.id()),
            reason: "present instance is missing its output claims".to_string(),
        }),
        (None, Some(claims)) => Err(match claims.canonical_order().into_iter().next() {
            Some(opening) => VerifierError::UnexpectedOpeningClaim {
                id: checked_opening_id::<F, I>(opening)?,
            },
            None => VerifierError::StageClaimSumcheckFailed {
                stage: format!("{:?}", <I::Symbolic as SymbolicSumcheck>::id()),
                reason: "output claims supplied for an absent instance".to_string(),
            },
        }),
    }
}

/// Resolve one batch member's produced opening by composite id. The verifier
/// checks the variant and family before calling the member's decoder. An id
/// outside the member's namespace or absent from its claims is a miss (`None`).
/// Called by the generated `validate_aliases` per member.
pub fn resolve_member_opening<F, I>(
    claims: &SumcheckOutputClaims<F, I>,
    id: &ComposedOpeningId,
) -> Option<F>
where
    F: JoltField,
    I: ConcreteSumcheck<F>,
    SumcheckOutputClaims<F, I>: OutputClaims<F, OpeningIdOf<F, I>>,
    OpeningIdOf<F, I>: TryFrom<ComposedOpeningId>,
{
    if !accepts_opening_id::<F, I>(*id) {
        return None;
    }
    let native = OpeningIdOf::<F, I>::try_from(*id).ok()?;
    claims.resolve_output(&native)
}

/// Enforce one member's declared cross-relation opening aliases: each aliased
/// wire cell (resolved from the DECLARING member's claims) must equal its
/// canonical source opening, resolved across the batch by `resolve_source`
/// (the generated batch-wide resolver). Load-bearing — aliased cells are never
/// Fiat-Shamir absorbed and the batch fold pins only their random linear
/// combination, so downstream consumers reading a copy rely on this equality.
/// Called by the generated `validate_aliases` per member.
pub fn validate_member_aliases<F, I>(
    member: &I,
    claims: &SumcheckOutputClaims<F, I>,
    // The resolver is keyed by the composite id so a mixed-family batch can
    // serve every member through one closure; alias PAIRS stay within the
    // declaring member's own family (`aliased_output_openings` returns its
    // family's ids on both sides), so cross-family aliasing remains
    // unrepresentable at the declaration level.
    resolve_source: impl Fn(&ComposedOpeningId) -> Option<F>,
) -> Result<(), VerifierError>
where
    F: JoltField,
    I: ConcreteSumcheck<F>,
    SumcheckOutputClaims<F, I>: OutputClaims<F, OpeningIdOf<F, I>>,
    OpeningIdOf<F, I>: Copy + Into<ComposedOpeningId>,
    RelationIdOf<F, I>: Debug,
{
    for (aliased, source) in I::aliased_output_openings() {
        let aliased_id = checked_opening_id::<F, I>(aliased)?;
        let source_id = checked_opening_id::<F, I>(source)?;
        let target = claims
            .resolve_output(&aliased)
            .ok_or(VerifierError::MissingOpeningClaim { id: aliased_id })?;
        let source_value = resolve_source(&source_id)
            .ok_or(VerifierError::MissingOpeningClaim { id: source_id })?;
        if target != source_value {
            return Err(VerifierError::StageClaimOpeningMismatch {
                stage: format!("{:?}", member.id()),
                left: aliased_id,
                right: source_id,
            });
        }
    }
    Ok(())
}

/// Assert one member's wire claims match its expected output shape: the
/// provided `canonical_order` id-set, minus the member's aliased openings
/// (absorbed via their canonical source; their value equality is enforced
/// separately by `validate_aliases`), must equal the member's
/// [`wire_output_openings`](ConcreteSumcheck::wire_output_openings). Called by
/// the generated `validate_output_claims` per member. Family-agnostic (the
/// mismatch is attributed by the member's Debug-formatted relation id), so
/// mixed-family batches validate every member through it.
pub fn validate_member_output_shape<F, I>(
    member: &I,
    claims: &SumcheckOutputClaims<F, I>,
) -> Result<(), VerifierError>
where
    F: JoltField,
    I: ConcreteSumcheck<F>,
    SumcheckOutputClaims<F, I>: OutputClaims<F, OpeningIdOf<F, I>>,
    OpeningIdOf<F, I>: Ord,
{
    let expected = member.wire_output_openings();
    let aliased: BTreeSet<_> = I::aliased_output_openings()
        .into_iter()
        .map(|(id, _)| id)
        .collect();
    let mut provided = claims.canonical_order();
    for &id in &provided {
        let _ = checked_opening_id::<F, I>(id)?;
    }
    if !aliased.is_empty() {
        provided.retain(|id| !aliased.contains(id));
    }
    // A canonical order is usually already the sorted, duplicate-free wire set.
    if provided.iter().eq(&expected) {
        return Ok(());
    }
    provided.sort_unstable();
    provided.dedup();
    if !provided.iter().eq(&expected) {
        return Err(VerifierError::StageClaimSumcheckFailed {
            stage: format!("{:?}", member.id()),
            reason: format!(
                "output claim shape mismatch: expected {} openings, got {}",
                expected.len(),
                provided.len(),
            ),
        });
    }
    Ok(())
}

/// Project a composite-family derived id onto one relation's own public enum —
/// the typed destructure every `derive_output_term` starts with, driven by the
/// id family's generated `TryFrom` inverses of its `From` embeddings. A foreign
/// relation's id is the same `MissingStageClaimDerived` miss the hand-written
/// destructures returned. Family-generic: no protocol ids appear here.
pub fn project_public<D, P>(id: &D) -> Result<P, VerifierError>
where
    D: Copy + Into<VerifierDerivedId>,
    P: TryFrom<D>,
{
    P::try_from(*id).map_err(|_| VerifierError::MissingStageClaimDerived { id: (*id).into() })
}

/// Wrap a point-geometry failure in the uniform stage error, keyed by the
/// relation's Debug-formatted id. Shared by the relations whose
/// `derive_opening_points` / `derive_output_term` residue is point geometry, so
/// none carries its own error-wrapping helper.
pub fn stage_claim_failed(stage: impl Debug, reason: impl ToString) -> VerifierError {
    VerifierError::StageClaimSumcheckFailed {
        stage: format!("{stage:?}"),
        reason: reason.to_string(),
    }
}

/// Test-only transcript double for asserting [`ConcreteSumcheck::draw_challenges`]
/// reproduces a stage's inline Fiat-Shamir draw exactly, and that
/// `append_openings` reproduces the reference absorb order.
///
/// It logs every absorb and every challenge draw in order, and its `n`-th
/// challenge is `Fr(n)`, so a relation's stored challenge can be matched to the
/// draw that produced it.
#[cfg(test)]
pub(crate) mod draw_recording {
    use jolt_field::{Fr, Ring};
    pub(crate) use jolt_transcript::TranscriptEvent;
    use jolt_transcript::{prover_transcript, Keccak, ProverState, ScriptedTranscript};

    /// A logging transcript whose `n`-th challenge is `Fr(n)`.
    pub(crate) type DrawRecordingTranscript = ScriptedTranscript<ProverState<Keccak>, Fr>;

    /// A fresh [`DrawRecordingTranscript`].
    pub(crate) fn recorder() -> DrawRecordingTranscript {
        ScriptedTranscript::with_script(
            prover_transcript::<Keccak>(&jolt_transcript::protocol_tag(b"draw-recording"), b""),
            (1..=4096).map(Fr::from_u64).collect(),
        )
    }

    /// The event of a one-challenge draw that returned `Fr(index)`.
    pub(crate) fn squeeze(index: u64) -> TranscriptEvent<Fr> {
        TranscriptEvent::Challenges(vec![Fr::from_u64(index)])
    }

    /// Run `draw` against a fresh recorder, returning its ordered event log and
    /// the draw's result. A `draw_challenges` and a hand-written replica of the
    /// inline draw, each passed through this, are directly comparable: equal
    /// event logs prove the same absorb and draw sequence, and the sequential
    /// challenge values let the returned challenge be checked against the
    /// replica's captured value.
    pub(crate) fn record<R>(
        draw: impl FnOnce(&mut DrawRecordingTranscript) -> R,
    ) -> (Vec<TranscriptEvent<Fr>>, R) {
        let mut transcript = recorder();
        let result = draw(&mut transcript);
        (transcript.events().to_vec(), result)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    use jolt_claims::protocols::jolt::{
        JoltCommittedPolynomial, JoltOpeningId, JoltRelationId, JoltVirtualPolynomial,
    };
    use jolt_claims_derive::{InputClaims, OutputClaims};
    use jolt_field::{Fr, Ring};
    use jolt_riscv::CircuitFlags;

    fn fr(value: u64) -> Fr {
        Fr::from_u64(value)
    }

    fn virt(polynomial: JoltVirtualPolynomial, relation: JoltRelationId) -> JoltOpeningId {
        JoltOpeningId::virtual_polynomial(polynomial, relation)
    }

    fn committed(polynomial: JoltCommittedPolynomial, relation: JoltRelationId) -> JoltOpeningId {
        JoltOpeningId::committed(polynomial, relation)
    }

    use super::draw_recording::recorder;
    use jolt_transcript::Transcript;

    /// The absorb stream produced by appending `opening_values()` one-by-one is
    /// the reference Fiat-Shamir order; `append_openings` must reproduce it.
    fn assert_append_matches_values<C: OutputClaims<Fr>>(claims: &C) {
        let mut via_append = recorder();
        claims.append_openings(&mut via_append);

        let mut via_values = recorder();
        for value in claims.opening_values() {
            via_values.append(&value);
        }

        assert_eq!(
            via_append.absorbed().concat(),
            via_values.absorbed().concat()
        );
    }

    #[derive(OutputClaims)]
    #[relation(InstructionReadRaf)]
    struct InstructionLeaf<C> {
        #[opening(LookupTableFlag)]
        lookup_table_flags: Vec<C>,
        #[opening(InstructionRa)]
        instruction_ra: Vec<C>,
        #[opening(InstructionRafFlag)]
        instruction_raf_flag: C,
    }

    #[test]
    fn output_leaf_encoders_follow_declaration_order() {
        let claims = InstructionLeaf {
            lookup_table_flags: vec![fr(1), fr(2)],
            instruction_ra: vec![fr(3), fr(4), fr(5)],
            instruction_raf_flag: fr(6),
        };

        assert_eq!(claims.opening_values().len(), 6);
        assert_eq!(
            claims.opening_values(),
            vec![fr(1), fr(2), fr(3), fr(4), fr(5), fr(6)],
        );
        assert_eq!(
            claims.canonical_order().len(),
            claims.opening_values().len()
        );
        assert_append_matches_values(&claims);
    }

    #[test]
    fn output_leaf_resolves_indexed_and_scalar_ids() {
        let claims = InstructionLeaf {
            lookup_table_flags: vec![fr(10), fr(11)],
            instruction_ra: vec![fr(20), fr(21)],
            instruction_raf_flag: fr(30),
        };
        let relation = JoltRelationId::InstructionReadRaf;

        assert_eq!(
            claims.resolve_output(&virt(JoltVirtualPolynomial::LookupTableFlag(1), relation)),
            Some(fr(11)),
        );
        assert_eq!(
            claims.resolve_output(&virt(JoltVirtualPolynomial::InstructionRa(0), relation)),
            Some(fr(20)),
        );
        assert_eq!(
            claims.resolve_output(&virt(JoltVirtualPolynomial::InstructionRafFlag, relation)),
            Some(fr(30)),
        );
        assert_eq!(
            claims.resolve_output(&virt(JoltVirtualPolynomial::LookupTableFlag(2), relation)),
            None,
        );
        assert_eq!(
            claims.resolve_output(&virt(
                JoltVirtualPolynomial::InstructionRafFlag,
                JoltRelationId::RamRaClaimReduction,
            )),
            None,
        );
    }

    #[derive(OutputClaims)]
    #[relation(RamReadWriteChecking)]
    struct CommittedLeaf<C> {
        #[opening(committed = RamInc)]
        ram_inc: C,
        #[opening(committed = ProgramBytecode)]
        bytecode: C,
    }

    #[test]
    fn output_leaf_resolves_committed_ids() {
        let claims = CommittedLeaf {
            ram_inc: fr(7),
            bytecode: fr(8),
        };
        let relation = JoltRelationId::RamReadWriteChecking;

        assert_eq!(claims.opening_values().len(), 2);
        assert_eq!(claims.opening_values(), vec![fr(7), fr(8)]);
        assert_eq!(
            claims.resolve_output(&committed(JoltCommittedPolynomial::RamInc, relation)),
            Some(fr(7)),
        );
        assert_eq!(
            claims.resolve_output(&committed(
                JoltCommittedPolynomial::ProgramBytecode,
                relation
            )),
            Some(fr(8)),
        );
        assert_append_matches_values(&claims);
    }

    #[derive(OutputClaims)]
    #[relation(SpartanShift)]
    struct PayloadLeaf<C> {
        #[opening(UnexpandedPC)]
        unexpanded_pc: C,
        #[opening(OpFlags(CircuitFlags::VirtualInstruction))]
        is_virtual: C,
    }

    #[test]
    fn output_leaf_resolves_payload_carrying_variant_ids() {
        let claims = PayloadLeaf {
            unexpanded_pc: fr(1),
            is_virtual: fr(2),
        };
        let relation = JoltRelationId::SpartanShift;

        assert_eq!(claims.opening_values().len(), 2);
        assert_eq!(claims.opening_values(), vec![fr(1), fr(2)]);
        assert_eq!(
            claims.resolve_output(&virt(JoltVirtualPolynomial::UnexpandedPC, relation)),
            Some(fr(1)),
        );
        assert_eq!(
            claims.resolve_output(&virt(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::VirtualInstruction),
                relation,
            )),
            Some(fr(2)),
        );
        assert_eq!(
            claims.resolve_output(&virt(
                JoltVirtualPolynomial::OpFlags(CircuitFlags::IsFirstInSequence),
                relation,
            )),
            None,
        );
        assert_append_matches_values(&claims);
    }

    #[derive(OutputClaims)]
    #[relation(RamValCheck)]
    struct OptionalOutput<C> {
        #[opening(untrusted_advice)]
        untrusted: Option<C>,
        #[opening(committed = RamInc)]
        ram_inc: C,
    }

    #[test]
    fn output_leaf_handles_optional_fields() {
        let relation = JoltRelationId::RamValCheck;
        let present = OptionalOutput {
            untrusted: Some(fr(7)),
            ram_inc: fr(8),
        };
        assert_eq!(present.opening_values().len(), 2);
        assert_eq!(present.opening_values(), vec![fr(7), fr(8)]);
        assert_eq!(
            present.resolve_output(&JoltOpeningId::untrusted_advice(relation)),
            Some(fr(7)),
        );
        assert_eq!(
            present.resolve_output(&committed(JoltCommittedPolynomial::RamInc, relation)),
            Some(fr(8)),
        );
        assert_append_matches_values(&present);

        let absent = OptionalOutput {
            untrusted: None,
            ram_inc: fr(8),
        };
        assert_eq!(absent.opening_values().len(), 1);
        assert_eq!(absent.opening_values(), vec![fr(8)]);
        assert_eq!(
            absent.resolve_output(&JoltOpeningId::untrusted_advice(relation)),
            None,
        );
        assert_append_matches_values(&absent);
    }

    #[test]
    fn from_opening_values_reassembles_by_id() {
        let claims = InstructionLeaf {
            lookup_table_flags: vec![fr(1), fr(2)],
            instruction_ra: vec![fr(3), fr(4), fr(5)],
            instruction_raf_flag: fr(6),
        };
        let source: std::collections::BTreeMap<_, _> = claims
            .canonical_order()
            .into_iter()
            .zip(claims.opening_values())
            .collect();

        let rebuilt =
            InstructionLeaf::<Fr>::from_opening_values(|id| source.get(id).copied()).unwrap();
        assert_eq!(rebuilt.canonical_order(), claims.canonical_order());
        assert_eq!(rebuilt.opening_values(), claims.opening_values());
    }

    #[test]
    fn from_opening_values_tracks_option_presence_and_errors_on_missing_scalar() {
        let relation = JoltRelationId::RamValCheck;
        let advice_id = JoltOpeningId::untrusted_advice(relation);
        let ram_inc_id = committed(JoltCommittedPolynomial::RamInc, relation);

        let present = OptionalOutput::<Fr>::from_opening_values(|id| {
            (*id == advice_id)
                .then(|| fr(7))
                .or_else(|| (*id == ram_inc_id).then(|| fr(8)))
        })
        .unwrap();
        assert_eq!(present.opening_values(), vec![fr(7), fr(8)]);

        let absent =
            OptionalOutput::<Fr>::from_opening_values(|id| (*id == ram_inc_id).then(|| fr(8)))
                .unwrap();
        assert_eq!(absent.opening_values(), vec![fr(8)]);
        assert_eq!(absent.resolve_output(&advice_id), None);

        let missing =
            OptionalOutput::<Fr>::from_opening_values(|id| (*id == advice_id).then(|| fr(7)));
        assert!(
            matches!(missing, Err(jolt_claims::MissingOpeningValue { id }) if id == ram_inc_id)
        );
    }

    #[test]
    fn canonical_order_lists_ids_in_declaration_order() {
        let relation = JoltRelationId::InstructionReadRaf;
        let claims = InstructionLeaf {
            lookup_table_flags: vec![fr(1), fr(2)],
            instruction_ra: vec![fr(3), fr(4), fr(5)],
            instruction_raf_flag: fr(6),
        };
        assert_eq!(
            claims.canonical_order(),
            vec![
                virt(JoltVirtualPolynomial::LookupTableFlag(0), relation),
                virt(JoltVirtualPolynomial::LookupTableFlag(1), relation),
                virt(JoltVirtualPolynomial::InstructionRa(0), relation),
                virt(JoltVirtualPolynomial::InstructionRa(1), relation),
                virt(JoltVirtualPolynomial::InstructionRa(2), relation),
                virt(JoltVirtualPolynomial::InstructionRafFlag, relation),
            ],
        );
        assert_eq!(
            claims.canonical_order().len(),
            claims.opening_values().len()
        );
        for id in claims.canonical_order() {
            assert!(claims.resolve_output(&id).is_some());
        }
    }

    #[test]
    fn canonical_order_skips_absent_options() {
        let relation = JoltRelationId::RamValCheck;
        let present = OptionalOutput {
            untrusted: Some(fr(7)),
            ram_inc: fr(8),
        };
        assert_eq!(
            present.canonical_order(),
            vec![
                JoltOpeningId::untrusted_advice(relation),
                committed(JoltCommittedPolynomial::RamInc, relation),
            ],
        );

        let absent = OptionalOutput {
            untrusted: None,
            ram_inc: fr(8),
        };
        assert_eq!(
            absent.canonical_order(),
            vec![committed(JoltCommittedPolynomial::RamInc, relation)],
        );
    }

    #[test]
    fn input_canonical_order_lists_ids_in_declaration_order() {
        let inputs = ReductionInputs {
            raf: fr(1),
            read_write: fr(2),
            val_check: fr(3),
        };
        assert_eq!(
            inputs.canonical_order(),
            vec![
                virt(
                    JoltVirtualPolynomial::RamRa,
                    JoltRelationId::RamRafEvaluation
                ),
                virt(
                    JoltVirtualPolynomial::RamRa,
                    JoltRelationId::RamReadWriteChecking,
                ),
                virt(JoltVirtualPolynomial::RamRa, JoltRelationId::RamValCheck),
            ],
        );
    }

    #[derive(InputClaims)]
    struct ReductionInputs<C> {
        #[opening(RamRa, from = RamRafEvaluation)]
        raf: C,
        #[opening(RamRa, from = RamReadWriteChecking)]
        read_write: C,
        #[opening(RamRa, from = RamValCheck)]
        val_check: C,
    }

    #[test]
    fn input_leaf_resolves_same_polynomial_across_relations() {
        let inputs = ReductionInputs {
            raf: fr(1),
            read_write: fr(2),
            val_check: fr(3),
        };

        assert_eq!(
            inputs.resolve_input(&virt(
                JoltVirtualPolynomial::RamRa,
                JoltRelationId::RamRafEvaluation
            )),
            Some(fr(1)),
        );
        assert_eq!(
            inputs.resolve_input(&virt(
                JoltVirtualPolynomial::RamRa,
                JoltRelationId::RamReadWriteChecking,
            )),
            Some(fr(2)),
        );
        assert_eq!(
            inputs.resolve_input(&virt(
                JoltVirtualPolynomial::RamRa,
                JoltRelationId::RamValCheck
            )),
            Some(fr(3)),
        );
        assert_eq!(
            inputs.resolve_input(&virt(
                JoltVirtualPolynomial::RamRa,
                JoltRelationId::RamRaClaimReduction,
            )),
            None,
        );
    }

    #[derive(InputClaims)]
    struct OptionalInputs<C> {
        #[opening(LookupOutput, from = InstructionClaimReduction)]
        lookup_output: Option<C>,
        #[opening(LeftLookupOperand, from = InstructionClaimReduction)]
        left_lookup_operand: C,
    }

    #[test]
    fn input_leaf_surfaces_option_fields_directly() {
        let relation = JoltRelationId::InstructionClaimReduction;
        let present = OptionalInputs {
            lookup_output: Some(fr(9)),
            left_lookup_operand: fr(8),
        };
        assert_eq!(
            present.resolve_input(&virt(JoltVirtualPolynomial::LookupOutput, relation)),
            Some(fr(9)),
        );
        assert_eq!(
            present.resolve_input(&virt(JoltVirtualPolynomial::LeftLookupOperand, relation)),
            Some(fr(8)),
        );

        let absent = OptionalInputs {
            lookup_output: None,
            left_lookup_operand: fr(8),
        };
        assert_eq!(
            absent.resolve_input(&virt(JoltVirtualPolynomial::LookupOutput, relation)),
            None,
        );
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod sumcheck_batch_derive_tests {
    use super::SumcheckBatch;
    use crate::stages::stage5::{
        InstructionReadRaf, InstructionReadRafOutputClaims, RegistersValEvaluation,
        RegistersValEvaluationOutputClaims,
    };
    use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
    use jolt_claims::protocols::jolt::geometry::instruction::InstructionReadRafDimensions;
    use jolt_field::{Fr, JoltField, Ring};

    fn instruction_read_raf() -> InstructionReadRaf<Fr> {
        InstructionReadRaf::new(InstructionReadRafDimensions::try_from((5, 128, 3)).unwrap())
    }

    fn registers_val_evaluation() -> RegistersValEvaluation<Fr> {
        RegistersValEvaluation::new(TraceDimensions::new(4))
    }

    #[derive(SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    #[expect(dead_code)]
    struct FixtureSumchecks<F: JoltField> {
        instruction_read_raf: InstructionReadRaf<F>,
        registers_val_evaluation: RegistersValEvaluation<F>,
    }

    #[test]
    fn output_aggregate_opening_values_follow_declaration_order() {
        let fr = Fr::from_u64;
        let sumchecks = FixtureSumchecks {
            instruction_read_raf: instruction_read_raf(),
            registers_val_evaluation: registers_val_evaluation(),
        };
        let claims = FixtureOutputClaims::<Fr> {
            instruction_read_raf: InstructionReadRafOutputClaims {
                lookup_table_flags: vec![fr(1), fr(2)],
                instruction_ra: vec![fr(3)],
                instruction_raf_flag: fr(4),
            },
            registers_val_evaluation: RegistersValEvaluationOutputClaims {
                rd_inc: fr(5),
                rd_wa: fr(6),
            },
        };

        assert_eq!(
            sumchecks.opening_values(&claims),
            vec![fr(1), fr(2), fr(3), fr(4), fr(5), fr(6)],
        );
    }

    #[derive(SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    struct FixtureOptionSumchecks<F: JoltField> {
        instruction_read_raf: InstructionReadRaf<F>,
        registers_val_evaluation: Option<RegistersValEvaluation<F>>,
    }

    #[test]
    fn output_aggregate_chains_present_and_skips_absent_option_members() {
        let fr = Fr::from_u64;
        let instruction = || InstructionReadRafOutputClaims {
            lookup_table_flags: vec![fr(1)],
            instruction_ra: vec![fr(2)],
            instruction_raf_flag: fr(3),
        };

        let with_registers = FixtureOptionSumchecks {
            instruction_read_raf: instruction_read_raf(),
            registers_val_evaluation: Some(registers_val_evaluation()),
        };
        let present = FixtureOptionOutputClaims::<Fr> {
            instruction_read_raf: instruction(),
            registers_val_evaluation: Some(RegistersValEvaluationOutputClaims {
                rd_inc: fr(4),
                rd_wa: fr(5),
            }),
        };
        assert_eq!(
            with_registers.opening_values(&present),
            vec![fr(1), fr(2), fr(3), fr(4), fr(5)]
        );

        let without_registers = FixtureOptionSumchecks {
            instruction_read_raf: instruction_read_raf(),
            registers_val_evaluation: None,
        };
        let absent = FixtureOptionOutputClaims::<Fr> {
            instruction_read_raf: instruction(),
            registers_val_evaluation: None,
        };
        assert_eq!(
            without_registers.opening_values(&absent),
            vec![fr(1), fr(2), fr(3)]
        );
    }

    /// Wire claims supplied for an `Option` member whose instance did not run are
    /// rejected by the generated `validate_output_claims` (attributed to the first
    /// supplied opening id), and the well-formed absent case still validates.
    #[test]
    fn validate_output_claims_rejects_claims_for_absent_member() {
        use jolt_claims::protocols::jolt::geometry::instruction::read_raf_output_openings;

        let fr = Fr::from_u64;
        let dimensions = InstructionReadRafDimensions::try_from((5, 128, 3)).unwrap();
        let sumchecks = FixtureOptionSumchecks::<Fr> {
            instruction_read_raf: InstructionReadRaf::new(dimensions),
            registers_val_evaluation: None,
        };

        // Shape-correct instruction claims (sized from the geometry), so the absent
        // member's supplied claims are the only defect.
        let openings = read_raf_output_openings(dimensions);
        let instruction = || InstructionReadRafOutputClaims {
            lookup_table_flags: vec![fr(0); openings.lookup_table_flags.len()],
            instruction_ra: vec![fr(0); openings.instruction_ra.len()],
            instruction_raf_flag: fr(0),
        };

        let unexpected = FixtureOptionOutputClaims::<Fr> {
            instruction_read_raf: instruction(),
            registers_val_evaluation: Some(RegistersValEvaluationOutputClaims {
                rd_inc: fr(1),
                rd_wa: fr(2),
            }),
        };
        assert!(matches!(
            sumchecks.validate_output_claims(&unexpected),
            Err(crate::VerifierError::UnexpectedOpeningClaim { .. })
        ));

        let well_formed = FixtureOptionOutputClaims::<Fr> {
            instruction_read_raf: instruction(),
            registers_val_evaluation: None,
        };
        assert!(sumchecks.validate_output_claims(&well_formed).is_ok());
    }

    // The opt-out fixture: `#[sumcheck_batch(no_opening_values)]` must still
    // generate the five aggregate structs but emit NO `opening_values` /
    // `append_output_claims` on the source struct. The inherent `opening_values`
    // below would collide with a generated one (the compiler rejects two inherent
    // methods of the same name), so this module compiling at all proves the
    // opt-out suppressed it.
    #[derive(SumcheckBatch)]
    #[sumcheck_batch(no_opening_values, crate = "crate")]
    #[expect(dead_code)]
    struct FixtureCustomSumchecks<F: JoltField> {
        instruction_read_raf: InstructionReadRaf<F>,
        registers_val_evaluation: RegistersValEvaluation<F>,
    }

    impl FixtureCustomSumchecks<Fr> {
        /// A curated order distinct from the generated declaration order, to prove
        /// this is the one in effect (the generated method would chain instruction
        /// then registers; this reverses them).
        #[expect(
            clippy::unused_self,
            reason = "the signature mirrors the generated method it collides with"
        )]
        fn opening_values(&self, claims: &FixtureCustomOutputClaims<Fr>) -> Vec<Fr> {
            use crate::stages::relations::OutputClaims as _;
            claims
                .registers_val_evaluation
                .opening_values()
                .into_iter()
                .chain(claims.instruction_read_raf.opening_values())
                .collect()
        }
    }

    #[test]
    fn no_opening_values_suppresses_generated_impl() {
        let fr = Fr::from_u64;
        let sumchecks = FixtureCustomSumchecks {
            instruction_read_raf: instruction_read_raf(),
            registers_val_evaluation: registers_val_evaluation(),
        };
        let claims = FixtureCustomOutputClaims::<Fr> {
            instruction_read_raf: InstructionReadRafOutputClaims {
                lookup_table_flags: vec![fr(1)],
                instruction_ra: vec![fr(2)],
                instruction_raf_flag: fr(3),
            },
            registers_val_evaluation: RegistersValEvaluationOutputClaims {
                rd_inc: fr(4),
                rd_wa: fr(5),
            },
        };

        assert_eq!(
            sumchecks.opening_values(&claims),
            vec![fr(4), fr(5), fr(1), fr(2), fr(3)]
        );
    }

    // The draw opt-out fixture: `#[sumcheck_batch(no_draw_challenges)]` must emit
    // NO `draw_challenges` on the source struct (a stage whose member challenges
    // have stage-level provenance hand-assembles its aggregate; the generated draw
    // would squeeze at the wrong transcript position if it existed). The inherent
    // `draw_challenges` below — with a deliberately incompatible signature — would
    // collide with a generated one, so this module compiling at all proves the
    // opt-out suppressed it.
    #[derive(SumcheckBatch)]
    #[sumcheck_batch(no_draw_challenges, crate = "crate")]
    #[expect(dead_code)]
    struct FixtureNoDrawSumchecks<F: JoltField> {
        instruction_read_raf: InstructionReadRaf<F>,
        registers_val_evaluation: RegistersValEvaluation<F>,
    }

    impl<F: JoltField> FixtureNoDrawSumchecks<F> {
        #[expect(dead_code, clippy::unused_self)]
        fn draw_challenges(&self) {}
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod begin_batch_tests {
    use core::marker::PhantomData;
    use std::borrow::Cow;

    use super::draw_recording::{record, squeeze, TranscriptEvent};
    use super::{ConcreteOutputExpr, ConcreteSumcheck, SumcheckInputPoints, SumcheckOutputPoints};
    use crate::stages::ids::VerifierChallengeId;
    use crate::stages::stage5::{InstructionReadRaf, RegistersValEvaluation};
    use crate::VerifierError;
    use jolt_claims::protocols::jolt::geometry::dimensions::{
        TraceDimensions, REGISTER_ADDRESS_BITS,
    };
    use jolt_claims::protocols::jolt::geometry::instruction::InstructionReadRafDimensions;
    use jolt_claims::protocols::jolt::relations::instruction::InstructionReadRafInputClaims;
    use jolt_claims::protocols::jolt::relations::registers::{
        RegistersValEvaluationInputClaims, RegistersValEvaluationOutputClaims,
    };
    use jolt_claims::protocols::jolt::{
        JoltChallengeId, JoltDerivedId, JoltExpr, JoltOpeningId, JoltRelationId,
        RamValCheckChallenge,
    };
    use jolt_claims::{
        InputClaims, MissingOpeningValue, NoChallenges, OutputClaims, Source, SymbolicSumcheck,
        Term,
    };
    use jolt_field::{Fr, JoltField, Ring, F128};
    use jolt_poly::CompressedPoly;
    use jolt_sumcheck::{
        receive_masked_rounds, BatchMember, BatchedMaskedRounds, ClearSumcheckRecorder,
        CommittedOutputClaims, CommittedRound, CommittedSumcheckProof, CompressedSumcheckProof,
        MaskedRound, PadSlots, RoundSpec, RoundWire, SumcheckError, SumcheckProof,
        VerifierRoundChannel,
    };
    use jolt_transcript::{
        protocol_tag, prover_transcript, FieldTranscript, Keccak, Script, ScriptedTranscript,
        Transcript,
    };
    use serde::{Deserialize, Serialize};

    #[derive(super::SumcheckBatch)]
    #[sumcheck_batch(native, crate = "crate")]
    struct HeadFixtureSumchecks<F: JoltField> {
        instruction_read_raf: InstructionReadRaf<F>,
        registers_val_evaluation: Option<RegistersValEvaluation<F>>,
    }

    fn fixture(registers: bool) -> HeadFixtureSumchecks<Fr> {
        HeadFixtureSumchecks {
            instruction_read_raf: InstructionReadRaf::new(
                InstructionReadRafDimensions::try_from((5, 128, 4)).unwrap(),
            ),
            registers_val_evaluation: registers
                .then(|| RegistersValEvaluation::new(TraceDimensions::new(7))),
        }
    }

    fn instruction_inputs() -> InstructionReadRafInputClaims<Fr> {
        let fr = Fr::from_u64;
        InstructionReadRafInputClaims {
            lookup_output: fr(2),
            left_lookup_operand: fr(3),
            right_lookup_operand: fr(5),
        }
    }

    #[derive(Clone)]
    struct CachedReadRaf<'a> {
        relation: &'a InstructionReadRaf<Fr>,
        output: JoltExpr<Fr>,
    }

    impl ConcreteSumcheck<Fr> for CachedReadRaf<'_> {
        type Symbolic = <InstructionReadRaf<Fr> as ConcreteSumcheck<Fr>>::Symbolic;

        #[expect(clippy::panic, reason = "the test requires cached opening discovery")]
        fn symbolic(&self) -> &Self::Symbolic {
            panic!("cached opening discovery called symbolic()")
        }

        fn cached_output_expression(&self) -> Option<&ConcreteOutputExpr<Fr, Self>> {
            Some(&self.output)
        }

        fn derive_opening_points(
            &self,
            sumcheck_point: &[Fr],
            input_points: &SumcheckInputPoints<Fr, Self>,
        ) -> Result<SumcheckOutputPoints<Fr, Self>, VerifierError> {
            self.relation
                .derive_opening_points(sumcheck_point, input_points)
        }
    }

    #[test]
    fn cached_and_uncached_wire_output_openings_have_the_same_order() {
        let fixtures = fixture(false);
        let relation = &fixtures.instruction_read_raf;
        let cached = CachedReadRaf {
            relation,
            output: relation.symbolic().output_expression(),
        };

        let uncached_openings = relation.wire_output_openings();
        assert!(uncached_openings.len() > 1);
        assert!(cached
            .wire_output_openings()
            .into_iter()
            .eq(uncached_openings));
    }

    #[test]
    fn degree_schedule_uses_member_activation_offsets() {
        let sumchecks = HeadFixtureSumchecks::<Fr> {
            instruction_read_raf: InstructionReadRaf::new(
                InstructionReadRafDimensions::try_from((2, 3, 3)).unwrap(),
            ),
            registers_val_evaluation: Some(RegistersValEvaluation::new(TraceDimensions::new(6))),
        };

        let registers = sumchecks.registers_val_evaluation.as_ref().unwrap();
        let prefix = registers.degree();
        let suffix = sumchecks.instruction_read_raf.degree().max(prefix);
        assert!(suffix > prefix);
        let schedule = sumchecks.degree_schedule().unwrap();
        assert!(schedule
            .degrees()
            .eq([prefix, prefix, prefix, prefix, suffix, suffix]));
    }

    #[derive(Clone)]
    struct ScheduleFixtureMember<F: JoltField> {
        registers: RegistersValEvaluation<F>,
        degree: usize,
        round_degrees: Vec<usize>,
    }

    impl<F: JoltField> ConcreteSumcheck<F> for ScheduleFixtureMember<F> {
        type Symbolic = <RegistersValEvaluation<F> as ConcreteSumcheck<F>>::Symbolic;

        fn symbolic(&self) -> &Self::Symbolic {
            self.registers.symbolic()
        }

        fn degree(&self) -> usize {
            self.degree
        }

        fn round_degrees(&self) -> Result<Vec<usize>, SumcheckError<F>> {
            Ok(self.round_degrees.clone())
        }

        fn derive_opening_points(
            &self,
            sumcheck_point: &[F],
            input_points: &SumcheckInputPoints<F, Self>,
        ) -> Result<SumcheckOutputPoints<F, Self>, VerifierError> {
            self.registers
                .derive_opening_points(sumcheck_point, input_points)
        }
    }

    #[derive(super::SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    struct ScheduleFixtureSumchecks<F: JoltField> {
        registers: ScheduleFixtureMember<F>,
    }

    fn committed_round(degree: usize) -> SumcheckProof<Fr, Fr> {
        SumcheckProof::Committed(CommittedSumcheckProof {
            rounds: vec![CommittedRound {
                commitment: Fr::from_u64(7),
                degree,
            }],
            output_claims: CommittedOutputClaims::default(),
        })
    }

    #[test]
    fn verify_zk_checks_a_zero_degree_bound() {
        let sumchecks = ScheduleFixtureSumchecks {
            registers: ScheduleFixtureMember {
                registers: RegistersValEvaluation::new(TraceDimensions::new(1)),
                degree: 0,
                round_degrees: vec![0],
            },
        };
        let (_, accepted) =
            record(|transcript| sumchecks.verify_zk(&committed_round(0), transcript));
        assert_eq!(accepted.unwrap().max_degree, 0);

        let schedule = sumchecks.degree_schedule().unwrap();
        let (_, accepted) = record(|transcript| {
            committed_round(0).verify_committed_consistency_scheduled(&schedule, transcript)
        });
        assert!(accepted.is_ok());

        let proof = committed_round(1);
        let (events, rejected) = record(|transcript| {
            proof.verify_committed_consistency_scheduled(&schedule, transcript)
        });
        assert!(matches!(
            rejected,
            Err(SumcheckError::DegreeBoundExceeded { got: 1, max: 0 })
        ));
        assert_eq!(events, []);

        let (_, rejected) = record(|transcript| sumchecks.verify_zk(&proof, transcript));
        let expected = SumcheckError::<Fr>::DegreeBoundExceeded { got: 1, max: 0 }.to_string();
        assert!(matches!(
            rejected,
            Err(VerifierError::StageClaimSumcheckFailed { reason, .. }) if reason == expected
        ));
    }

    #[test]
    fn masked_readers_accept_the_generated_schedule_for_a_constant_round() {
        struct OneRound<'a> {
            message: &'a MaskedRound<Fr>,
            requests: Vec<(usize, RoundSpec)>,
        }

        impl VerifierRoundChannel<Fr> for OneRound<'_> {
            type Error = SumcheckError<Fr>;
            type Slots = PadSlots;

            fn verify_round<R>(
                &mut self,
                round: usize,
                spec: RoundSpec,
                visit: impl FnOnce(Cow<'_, [Fr]>, PadSlots, Fr) -> Result<R, Self::Error>,
            ) -> Result<R, Self::Error> {
                self.requests.push((round, spec));
                visit(
                    Cow::Borrowed(&self.message.wire),
                    self.message.slots,
                    self.message.challenge,
                )
            }
        }

        let sumchecks = ZeroRelationSumchecks::<Fr> {
            zero: ZeroRelationMember(ZeroRelation::new(1), PhantomData),
        };
        let schedule = sumchecks.degree_schedule().unwrap();
        assert!(schedule.degrees().eq([0]));
        let round = MaskedRound {
            wire: vec![Fr::from_u64(7)],
            slots: PadSlots { start: 0, len: 1 },
            challenge: Fr::from_u64(11),
        };
        let mut channel = OneRound {
            message: &round,
            requests: Vec::new(),
        };
        let received = receive_masked_rounds(&schedule, RoundWire::Compressed, &mut channel);
        let batch = BatchedMaskedRounds::try_new(
            vec![round.clone()],
            vec![Fr::from_u64(1)],
            schedule,
            RoundWire::Compressed,
        );
        assert!(
            received.is_ok() && batch.is_ok(),
            "received {received:?}, batch {batch:?}"
        );
        let expected = std::slice::from_ref(&round);
        assert_eq!(received.unwrap(), expected);
        assert_eq!(
            channel.requests,
            [(
                0,
                RoundSpec {
                    width: 1,
                    degree: 1
                }
            )]
        );
        let batch = batch.unwrap();
        assert_eq!(batch.rounds(), expected);
        assert!(batch.degrees().degrees().eq([1]));
    }

    #[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
    #[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
    struct EmptyClaims;

    impl<F: JoltField> InputClaims<F> for EmptyClaims {
        fn canonical_order(&self) -> Vec<JoltOpeningId> {
            Vec::new()
        }

        fn resolve_input(&self, _: &JoltOpeningId) -> Option<F> {
            None
        }
    }

    impl<F: JoltField> OutputClaims<F> for EmptyClaims {
        fn canonical_order(&self) -> Vec<JoltOpeningId> {
            Vec::new()
        }

        fn resolve_output(&self, _: &JoltOpeningId) -> Option<F> {
            None
        }

        fn from_opening_values(
            _: impl FnMut(&JoltOpeningId) -> Option<F>,
        ) -> Result<Self, MissingOpeningValue<JoltOpeningId>> {
            Ok(Self)
        }
    }

    #[derive(Clone)]
    struct ZeroRelation {
        rounds: usize,
        output_challenge: Option<JoltChallengeId>,
    }

    impl SymbolicSumcheck for ZeroRelation {
        type RelationId = JoltRelationId;
        type OpeningId = JoltOpeningId;
        type DerivedId = JoltDerivedId;
        type ChallengeId = JoltChallengeId;
        type Shape = usize;
        type Inputs<C> = EmptyClaims;
        type Outputs<C> = EmptyClaims;
        type Challenges<C> = NoChallenges<C>;

        fn new(rounds: usize) -> Self {
            Self {
                rounds,
                output_challenge: None,
            }
        }

        fn id() -> Self::RelationId {
            JoltRelationId::RegistersValEvaluation
        }

        fn rounds(&self) -> usize {
            self.rounds
        }

        fn degree(&self) -> usize {
            0
        }

        fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
            JoltExpr::zero()
        }

        fn output_expression<F: Ring>(&self) -> JoltExpr<F> {
            match self.output_challenge {
                Some(id) => JoltExpr {
                    terms: vec![
                        Term::constant(F::one()),
                        Term {
                            coefficient: F::zero(),
                            factors: vec![Source::Challenge(id)],
                        },
                    ],
                },
                None => JoltExpr::zero(),
            }
        }
    }

    #[derive(Clone)]
    struct ZeroRelationMember<F>(ZeroRelation, PhantomData<F>);

    impl<F: JoltField> ConcreteSumcheck<F> for ZeroRelationMember<F> {
        type Symbolic = ZeroRelation;

        fn symbolic(&self) -> &Self::Symbolic {
            &self.0
        }

        fn derive_opening_points(
            &self,
            _sumcheck_point: &[F],
            _input_points: &EmptyClaims,
        ) -> Result<EmptyClaims, VerifierError> {
            Ok(EmptyClaims)
        }
    }

    #[derive(super::SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    struct ZeroRelationSumchecks<F: JoltField> {
        zero: ZeroRelationMember<F>,
    }

    #[test]
    fn flat_output_checks_a_missing_challenge_in_a_zero_term() {
        let id = JoltChallengeId::from(RamValCheckChallenge::Gamma);
        let member = ZeroRelationMember::<Fr>(
            ZeroRelation {
                output_challenge: Some(id),
                ..ZeroRelation::new(1)
            },
            PhantomData,
        );
        assert!(matches!(
            member.expected_output(
                &EmptyClaims,
                &EmptyClaims,
                &EmptyClaims,
                &NoChallenges::default(),
            ),
            Err(VerifierError::MissingStageClaimChallenge { id: VerifierChallengeId::Jolt(got) })
                if got == id
        ));
    }

    #[test]
    fn verify_clear_accepts_a_zero_degree_batch_over_f128() {
        let sumchecks = ZeroRelationSumchecks::<F128> {
            zero: ZeroRelationMember(ZeroRelation::new(1), PhantomData),
        };
        let proof = SumcheckProof::<F128, F128>::from(CompressedSumcheckProof {
            round_polynomials: vec![CompressedPoly::new(vec![F128::from_u64(0)])],
            pow_nonces: vec![],
        });
        let session = protocol_tag(b"zero-degree");
        let inputs = ZeroRelationInputClaims { zero: EmptyClaims };
        let challenges = ZeroRelationChallenges {
            zero: NoChallenges::default(),
        };
        let mut transcript = prover_transcript::<Keccak>(&session, b"");
        let output_points = sumchecks
            .verify_clear(
                &inputs,
                &ZeroRelationInputPoints { zero: EmptyClaims },
                &challenges,
                &ZeroRelationOutputClaims { zero: EmptyClaims },
                &proof,
                &mut transcript,
                5,
            )
            .unwrap();
        assert_eq!(
            output_points,
            ZeroRelationOutputPoints { zero: EmptyClaims }
        );

        let (batch, _) = sumchecks
            .begin_batch(
                &inputs,
                &challenges,
                &mut ClearSumcheckRecorder::new(),
                &mut prover_transcript::<Keccak>(&session, b""),
            )
            .unwrap();
        let one = F128::from_u64(1);
        assert_eq!(batch.member_output_scale(0, &[one]).unwrap(), one);
    }

    #[test]
    fn verify_clear_rejects_round_count_before_allocating_the_schedule() {
        let sumchecks = ZeroRelationSumchecks::<Fr> {
            zero: ZeroRelationMember(ZeroRelation::new(usize::MAX), PhantomData),
        };
        let proof = SumcheckProof::<Fr, Fr>::from(CompressedSumcheckProof::default());
        let (events, result) = record(|transcript| {
            sumchecks.verify_clear(
                &ZeroRelationInputClaims { zero: EmptyClaims },
                &ZeroRelationInputPoints { zero: EmptyClaims },
                &ZeroRelationChallenges {
                    zero: NoChallenges::default(),
                },
                &ZeroRelationOutputClaims { zero: EmptyClaims },
                &proof,
                transcript,
                5,
            )
        });
        let expected = SumcheckError::<Fr>::WrongNumberOfRounds {
            expected: usize::MAX,
            got: 0,
        }
        .to_string();
        assert!(matches!(
            result,
            Err(VerifierError::StageClaimSumcheckFailed { reason, .. }) if reason == expected
        ));
        assert_eq!(events, []);
    }

    #[derive(Clone)]
    struct ConcreteDegreeMember<F: JoltField> {
        registers: RegistersValEvaluation<F>,
        degree: usize,
    }

    impl<F: JoltField> ConcreteSumcheck<F> for ConcreteDegreeMember<F> {
        type Symbolic = <RegistersValEvaluation<F> as ConcreteSumcheck<F>>::Symbolic;

        fn symbolic(&self) -> &Self::Symbolic {
            self.registers.symbolic()
        }

        fn degree(&self) -> usize {
            self.degree
        }

        fn derive_opening_points(
            &self,
            sumcheck_point: &[F],
            input_points: &SumcheckInputPoints<F, Self>,
        ) -> Result<SumcheckOutputPoints<F, Self>, VerifierError> {
            self.registers
                .derive_opening_points(sumcheck_point, input_points)
        }

        fn derive_output_term(
            &self,
            id: &JoltDerivedId,
            input_points: &SumcheckInputPoints<F, Self>,
            output_points: &SumcheckOutputPoints<F, Self>,
            challenges: &NoChallenges<F>,
        ) -> Result<F, VerifierError> {
            self.registers
                .derive_output_term(id, input_points, output_points, challenges)
        }
    }

    #[derive(super::SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    struct ConcreteDegreeSumchecks<F: JoltField> {
        registers: ConcreteDegreeMember<F>,
    }

    #[test]
    fn verify_zk_uses_a_linear_concrete_degree_override() {
        let sumchecks = ConcreteDegreeSumchecks {
            registers: ConcreteDegreeMember {
                registers: RegistersValEvaluation::new(TraceDimensions::new(1)),
                degree: 1,
            },
        };
        let (_, result) = record(|transcript| sumchecks.verify_zk(&committed_round(1), transcript));
        assert_eq!(result.unwrap().max_degree, 1);
    }

    #[test]
    fn verify_clear_prices_a_conservative_concrete_degree_override() {
        struct PowCheck(u64);

        impl Script<F128> for PowCheck {
            const UNPRICED: bool = false;

            fn draw(&mut self, _challenges: &mut [F128]) {}

            fn check_bytes(&mut self, bytes: &mut [u8]) {
                bytes.copy_from_slice(&self.0.to_le_bytes());
            }
        }

        let sumchecks = ConcreteDegreeSumchecks::<F128> {
            registers: ConcreteDegreeMember {
                registers: RegistersValEvaluation::new(TraceDimensions::new(1)),
                degree: 8,
            },
        };
        let zero = F128::from_u64(0);
        let proof = SumcheckProof::<F128, F128>::from(CompressedSumcheckProof {
            round_polynomials: vec![CompressedPoly::new(vec![zero])],
            pow_nonces: vec![0],
        });
        let verify = |word| {
            let inner = prover_transcript::<Keccak>(&protocol_tag(b"concrete-degree-pow"), b"");
            let mut transcript = ScriptedTranscript::scripted_by(inner, PowCheck(word));
            let challenges = sumchecks.draw_challenges(&mut transcript).unwrap();
            sumchecks.verify_clear(
                &ConcreteDegreeInputClaims {
                    registers: RegistersValEvaluationInputClaims {
                        registers_val: zero,
                    },
                },
                &ConcreteDegreeInputPoints {
                    registers: RegistersValEvaluationInputClaims {
                        registers_val: vec![zero; REGISTER_ADDRESS_BITS + 1],
                    },
                },
                &challenges,
                &ConcreteDegreeOutputClaims {
                    registers: RegistersValEvaluationOutputClaims {
                        rd_inc: zero,
                        rd_wa: zero,
                    },
                },
                &proof,
                &mut transcript,
                5,
            )
        };
        assert!(verify(8).is_ok());
        // Degree three requires two zero low bits on F128. Degree eight requires three.
        let expected = SumcheckError::<F128>::ProofOfWorkRejected { round: 0 }.to_string();
        assert!(matches!(
            verify(4),
            Err(VerifierError::StageClaimSumcheckFailed { reason, .. }) if reason == expected
        ));
    }

    #[test]
    fn degree_schedule_rejects_an_override_shorter_than_the_member_window() {
        let sumchecks = ScheduleFixtureSumchecks::<Fr> {
            registers: ScheduleFixtureMember {
                registers: RegistersValEvaluation::new(TraceDimensions::new(2)),
                degree: 3,
                round_degrees: vec![3],
            },
        };
        assert!(matches!(
            sumchecks.degree_schedule(),
            Err(VerifierError::BatchMemberRoundDegreeCountMismatch {
                member: "registers",
                expected: 2,
                got: 1,
                ..
            })
        ));
    }

    #[cfg(target_pointer_width = "64")]
    #[test]
    fn verify_clear_checks_declared_pow_difficulty_for_zero_rounds() {
        let degree = 1usize << 58;
        let sumchecks = ScheduleFixtureSumchecks::<F128> {
            registers: ScheduleFixtureMember {
                registers: RegistersValEvaluation::new(TraceDimensions::new(0)),
                degree,
                round_degrees: Vec::new(),
            },
        };
        let mut transcript = prover_transcript::<Keccak>(&protocol_tag(b"batch-pow"), b"");
        let challenges = sumchecks.draw_challenges(&mut transcript).unwrap();
        let result = sumchecks.verify_clear(
            &ScheduleFixtureInputClaims {
                registers: RegistersValEvaluationInputClaims {
                    registers_val: F128::from_u64(1),
                },
            },
            &ScheduleFixtureInputPoints {
                registers: RegistersValEvaluationInputClaims {
                    registers_val: Vec::new(),
                },
            },
            &challenges,
            &ScheduleFixtureOutputClaims {
                registers: RegistersValEvaluationOutputClaims {
                    rd_inc: F128::from_u64(0),
                    rd_wa: F128::from_u64(0),
                },
            },
            &SumcheckProof::<F128, F128>::from(CompressedSumcheckProof::default()),
            &mut transcript,
            5,
        );

        let expected = SumcheckError::<F128>::PowDifficulty { degree }.to_string();
        assert!(matches!(
            result,
            Err(VerifierError::StageClaimSumcheckFailed { reason, .. }) if reason == expected
        ));
    }

    /// `begin_batch` with a clear recorder must reproduce the exact head
    /// Fiat-Shamir sequence `verify_clear` performed before the factoring —
    /// per-member `input_claim` absorbed in declaration order, then one coefficient squeeze per member — and pack
    /// the prelude's engine and named views consistently.
    #[test]
    fn begin_batch_matches_head_replica_and_packs_prelude() {
        let sumchecks = fixture(true);
        let inputs = HeadFixtureInputClaims::<Fr> {
            instruction_read_raf: instruction_inputs(),
            registers_val_evaluation: Some(RegistersValEvaluationInputClaims {
                registers_val: Fr::from_u64(7),
            }),
        };
        let (_, challenges) = record(|t| sumchecks.draw_challenges(t));
        let challenges = challenges.unwrap();

        let (events, head) = record(|t| {
            let mut recorder = ClearSumcheckRecorder::<Fr>::new();
            sumchecks.begin_batch(&inputs, &challenges, &mut recorder, t)
        });
        let (batch, coefficients) = head.unwrap();

        // The replica head: input_claim is transcript-pure, so only the absorbs
        // and coefficient squeezes are observable events.
        let instruction_sum = sumchecks
            .instruction_read_raf
            .input_claim(
                &inputs.instruction_read_raf,
                &challenges.instruction_read_raf,
            )
            .unwrap();
        let registers_sum = sumchecks
            .registers_val_evaluation
            .as_ref()
            .unwrap()
            .input_claim(
                inputs.registers_val_evaluation.as_ref().unwrap(),
                challenges.registers_val_evaluation.as_ref().unwrap(),
            )
            .unwrap();
        let (replica_events, (instruction_coeff, registers_coeff)) = record(|t| {
            t.append(&instruction_sum);
            t.append(&registers_sum);
            (t.challenge().unwrap(), t.challenge().unwrap())
        });
        assert_eq!(events, replica_events);

        let instruction_rounds = sumchecks.instruction_read_raf.rounds();
        let registers_rounds = sumchecks
            .registers_val_evaluation
            .as_ref()
            .unwrap()
            .rounds();
        let max_num_vars = instruction_rounds.max(registers_rounds);
        assert_eq!(
            batch.members,
            vec![
                BatchMember {
                    input_claim: instruction_sum,
                    coefficient: instruction_coeff,
                    rounds: instruction_rounds,
                    offset: max_num_vars - instruction_rounds,
                },
                BatchMember {
                    input_claim: registers_sum,
                    coefficient: registers_coeff,
                    rounds: registers_rounds,
                    offset: max_num_vars - registers_rounds,
                },
            ],
        );
        assert_eq!(batch.max_num_vars(), max_num_vars);
        assert_eq!(
            batch.claimed_sum,
            instruction_coeff * instruction_sum.mul_pow_2(max_num_vars - instruction_rounds)
                + registers_coeff * registers_sum.mul_pow_2(max_num_vars - registers_rounds),
        );
        assert_eq!(coefficients.instruction_read_raf, instruction_coeff);
        assert_eq!(coefficients.registers_val_evaluation, Some(registers_coeff));
    }

    #[test]
    fn begin_batch_skips_absent_option_member() {
        let sumchecks = fixture(false);
        let inputs = HeadFixtureInputClaims::<Fr> {
            instruction_read_raf: instruction_inputs(),
            registers_val_evaluation: None,
        };
        let (_, challenges) = record(|t| sumchecks.draw_challenges(t));
        let challenges = challenges.unwrap();

        let (events, head) = record(|t| {
            let mut recorder = ClearSumcheckRecorder::<Fr>::new();
            sumchecks.begin_batch(&inputs, &challenges, &mut recorder, t)
        });
        let (batch, coefficients) = head.unwrap();

        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, TranscriptEvent::Challenges(_)))
                .count(),
            1,
        );
        assert_eq!(batch.members.len(), 1);
        assert_eq!(
            batch.max_num_vars(),
            sumchecks.instruction_read_raf.rounds()
        );
        assert_eq!(coefficients.registers_val_evaluation, None);
    }

    #[test]
    fn degree_schedule_follows_declared_round_degrees() {
        let without_registers = fixture(false).degree_schedule().unwrap();
        assert!(without_registers
            .degrees()
            .eq([vec![2; 128], vec![6; 5]].concat()));

        let with_registers = fixture(true).degree_schedule().unwrap();
        assert!(with_registers
            .degrees()
            .eq([vec![2; 126], vec![3; 2], vec![6; 5]].concat()));
    }

    #[derive(super::SumcheckBatch)]
    #[sumcheck_batch(crate = "crate")]
    struct ZeroRoundSumchecks<F: JoltField> {
        registers_val_evaluation: Option<RegistersValEvaluation<F>>,
    }

    #[test]
    fn committed_preserves_zero_round_member_degree() {
        let batch = ZeroRoundSumchecks::<Fr> {
            registers_val_evaluation: Some(RegistersValEvaluation::new(TraceDimensions::new(0))),
        };
        let proof = SumcheckProof::<Fr, u64>::Committed(CommittedSumcheckProof::default());
        let (events, verified) = record(|t| batch.verify_zk(&proof, t));
        let verified = verified.unwrap();

        assert_eq!(verified.max_num_vars, 0);
        assert_eq!(verified.max_degree, 3);
        assert_eq!(verified.consistency.rounds, []);
        assert_eq!(verified.batching_coefficients, [Fr::from_u64(1)]);
        assert_eq!(
            events,
            [
                squeeze(1),
                TranscriptEvent::Absorb(0u64.to_le_bytes().to_vec())
            ],
        );
    }
}
