//! The prove-side sumcheck engine: the batched round loop and the uni-skip
//! first-round prover.
//!
//! The generated stage driver supplies the [`BatchPrelude`]. The batch prover
//! applies its padding rule, schedules round work for active members and groups,
//! and records the combined polynomial through the [`SumcheckRecorder`].
//! [`prove_batch`] uses the same engine as [`prove_batch_with_groups`].
//!
//! The uni-skip provers record a single round over a centered integer domain,
//! with a separate wire proof.

#[cfg(feature = "committed")]
use jolt_crypto::VectorCommitment;
use jolt_field::Field;
#[cfg(feature = "committed")]
use jolt_field::JoltField;
use jolt_poly::{UnivariatePoly, UnivariatePolynomial};
use jolt_transcript::{Encoding, FieldTranscript, PrivateChannel, ProverTranscript};
#[cfg(feature = "committed")]
use rand_core::RngCore;
use tracing::Span;

use std::sync::Arc;

use crate::batch::{BatchMember, BatchPrelude, PaddingRule};
#[cfg(feature = "committed")]
use crate::committed::CommittedSumcheckBuilder;
use crate::committed::CommittedSumcheckWitness;
use crate::domain::{CenteredIntegerDomain, SumcheckDomain};
pub use crate::error::RoundTarget;
use crate::error::SumcheckError;
use crate::pow::grind_round;
use crate::proof::{ClearSumcheckProof, SumcheckProof};
use crate::recorder::SumcheckRecorder;
use crate::round_proof::{excess_degree, RoundEncoding, RoundMessage};

mod rounds;
use rounds::trim_round_polynomial;
pub use rounds::RoundGroup;

/// Identifies one round-group owner by address. Call `default()` for each new
/// owner. The owner returns its key from [`GroupedRounds::key`] and its members
/// advertise clones of the same key through [`ProveRounds::round_group`].
#[derive(Clone, Default)]
pub struct RoundGroupKey(Arc<()>);

impl PartialEq for RoundGroupKey {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for RoundGroupKey {}

/// Associates a member with a slot in its round group.
pub struct RoundGroupMember {
    /// The owner that computes this member's rounds.
    pub key: RoundGroupKey,
    /// This member's slot within the owner.
    pub slot: usize,
}

/// Configuration of one member participating in a weighted round group.
pub struct GroupMemberInput<F: Field> {
    /// The member's slot within the group.
    pub slot: usize,
    /// The batching coefficient assigned to the member.
    pub coefficient: F,
    /// The member's claimed sum before batch padding.
    pub input_claim: F,
}

/// Tracing labels entered around one target's work: `prove` around its round
/// computation (or, for a grouped member, its round acknowledgement) and
/// `finish` around its terminal bind (or final acknowledgement).
#[derive(Clone, Copy)]
pub struct RoundLabels {
    /// Label for the round computation or acknowledgement.
    pub prove: fn() -> Span,
    /// Label for the terminal bind or acknowledgement.
    pub finish: fn() -> Span,
}

impl RoundLabels {
    /// Enters no span.
    pub const NONE: Self = Self {
        prove: Span::none,
        finish: Span::none,
    };
}

/// One batch member paired with its labels.
pub struct RoundMember<'a, F: Field> {
    /// The member's round or acknowledgement implementation.
    pub rounds: &'a mut dyn ProveRounds<F>,
    /// Labels for this member's round and finish work.
    pub labels: RoundLabels,
}

/// Computes the weighted polynomial of the members that advertise the same
/// key and have matching windows with at least one active round. The owner
/// returns native weighted polynomials and unweighted terminal claims. The
/// engine applies padding and records the transcript.
pub trait GroupedRounds<F: Field>: Send {
    /// Identifies the owner to members that advertise this group.
    fn key(&self) -> &RoundGroupKey;

    /// Configures the advertised members in declaration order. The engine
    /// calls this once after validating every registration. An error fails
    /// the batch.
    fn configure(&mut self, members: &[GroupMemberInput<F>]) -> Result<(), SumcheckError<F>>;

    /// Compute the weighted native polynomial with the fused bind contract of
    /// [`ProveRounds::prove_round`]. The engine applies batch padding to the
    /// polynomial and supplies the native claim as `previous_claim`.
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>>;

    /// Bind the final active challenge once for all configured members.
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>>;

    /// Returns the member's unweighted terminal claim before output padding,
    /// including for members with zero batching coefficients.
    fn final_native_claim(&self, slot: usize) -> Result<F, SumcheckError<F>>;
}

/// One batch member's prove-side round interface, consumed by
/// [`prove_batch_with_groups`]'s round loop. Object-safe on purpose: a stage's
/// members are heterogeneous.
///
/// `round` indices are member-local (`0..num_rounds()`): a member is
/// consulted only during its active windows. Its opening point concatenates
/// those windows' challenges in batch order.
///
/// The round API is **fused**: [`prove_round`](Self::prove_round) delivers the
/// previous active round's challenge together with the current round's message
/// request, so a backend can bind and evaluate in a single pass over its
/// tables instead of a bind-write pass followed by an eval-read pass. The
/// engine supplies `None` as the first active round's `bind`. With local
/// dispatch, an individual member receives the final challenge through
/// [`Self::finish_rounds`]. A group handles its members' binds. The members
/// receive [`Self::accept_group_round`] and [`Self::accept_group_finish`] for
/// their local bookkeeping.
///
/// `Err` is the kernel's error. The batched engine uses the default
/// [`SumcheckError`]; [`prove_single`](crate::prove_single) takes any error
/// that embeds one, so a kernel can report its own failures.
pub trait ProveRounds<F: Field, Err = SumcheckError<F>> {
    fn num_rounds(&self) -> usize;

    /// Bind `bind` — the member's previous active round's challenge (`None`
    /// on its first active round) — then compute the round polynomial for
    /// member-local `round`. `previous_claim` is the member's own running
    /// claim at the scale specified by [`BatchPrelude`]: native under zero
    /// extension, including remaining padding under constant extension.
    /// The returned polynomial must satisfy `s(0) + s(1) == previous_claim`.
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, Err>;

    /// Bind the member's final active round's challenge. After the batch's
    /// round loop, local dispatch calls this once for each individual member
    /// that was active. Grouped members receive [`Self::accept_group_finish`]
    /// after the group binds their final challenge.
    fn finish_rounds(&mut self, bind: F) -> Result<(), Err>;

    /// The member's round group, requested once per batch. An advertised
    /// group is mandatory: the batch fails unless exactly one registered
    /// owner carries the key.
    fn round_group(&self) -> Option<RoundGroupMember> {
        None
    }

    /// Advance member-local bookkeeping after its group computed a round.
    /// No polynomial is requested or returned through this acknowledgement.
    fn accept_group_round(
        &mut self,
        _bind: Option<F>,
        _round: usize,
    ) -> Result<(), SumcheckError<F>> {
        Err(SumcheckError::UnsupportedGroupAcknowledgement)
    }

    /// Advance member-local bookkeeping after the group binds its final challenge.
    fn accept_group_finish(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
        Err(SumcheckError::UnsupportedGroupAcknowledgement)
    }
}

enum WorkTarget<'a, F: Field> {
    Member {
        index: usize,
        rounds: &'a mut dyn ProveRounds<F>,
    },
    Group {
        first_member: usize,
        rounds: &'a mut dyn GroupedRounds<F>,
    },
}

impl<F: Field> WorkTarget<'_, F> {
    fn id(&self) -> RoundTarget {
        match self {
            Self::Member { index, .. } => RoundTarget::Member(*index),
            Self::Group { first_member, .. } => RoundTarget::Group(*first_member),
        }
    }

    fn group_key(&self) -> Option<&RoundGroupKey> {
        match self {
            Self::Member { .. } => None,
            Self::Group { rounds, .. } => Some(rounds.key()),
        }
    }
}

/// One active target's round request. Each item holds its target and claim
/// together when a scheduler reorders the work. Use [`Self::run`] to execute
/// the assigned callback or [`Self::complete`] to submit its actual round
/// polynomial from an external backend.
///
/// ```compile_fail
/// use jolt_field::Field;
/// use jolt_sumcheck::RoundWork;
///
/// fn rewrite_target<F: Field>(work: &mut [RoundWork<'_, F>]) {
///     let [first, second] = work else { return };
///     std::mem::swap(&mut first.target, &mut second.target);
/// }
/// ```
pub struct RoundWork<'a, F: Field> {
    target: WorkTarget<'a, F>,
    labels: RoundLabels,
    state: &'a mut ClaimState<F>,
    degree_bound: usize,
    local_round: usize,
    bind: Option<F>,
    message: Option<UnivariatePoly<F>>,
}

impl<'a, F: Field> RoundWork<'a, F> {
    fn new(
        target: WorkTarget<'a, F>,
        labels: RoundLabels,
        state: &'a mut ClaimState<F>,
        degree_bound: usize,
        local_round: usize,
    ) -> Self {
        let bind = state.pending_bind.take();
        Self {
            target,
            labels,
            state,
            degree_bound,
            local_round,
            bind,
            message: None,
        }
    }

    /// Returns the target assigned by the batch prover.
    pub fn target(&self) -> RoundTarget {
        self.target.id()
    }

    /// Returns the group key a scheduler can use to look up the assigned
    /// group's backend state. Individual work has no group key.
    pub fn group_key(&self) -> Option<&RoundGroupKey> {
        self.target.group_key()
    }

    /// Returns the public degree bound the batch enforces for this round,
    /// which a scheduler can use to size a coefficient buffer.
    pub fn degree_bound(&self) -> usize {
        self.degree_bound
    }

    /// Returns the tracing labels a scheduler can use to instrument work it
    /// performs outside [`Self::run`].
    pub fn labels(&self) -> RoundLabels {
        self.labels
    }

    /// Returns the round index among this target's active rounds.
    pub fn local_round(&self) -> usize {
        self.local_round
    }

    /// Returns the preceding challenge, if there is one.
    pub fn bind(&self) -> Option<F> {
        self.bind
    }

    /// The running claim the target's polynomial must sum to, at the scale
    /// [`ProveRounds::prove_round`] or [`GroupedRounds::prove_round`] specifies.
    pub fn claim(&self) -> F {
        self.state.value
    }

    /// Returns the completed round polynomial, if available.
    pub fn message(&self) -> Option<&UnivariatePoly<F>> {
        self.message.as_ref()
    }

    /// Compute the target's round polynomial on this thread, inside its
    /// `prove` label, and complete the item.
    ///
    /// Propagate any callback error immediately. The callback may have mutated
    /// the target before returning the error, so never retry this work item.
    pub fn run(&mut self) -> Result<(), SumcheckError<F>> {
        if self.message.is_some() {
            return Err(SumcheckError::DuplicateRoundCompletion {
                target: self.target.id(),
            });
        }
        let span = (self.labels.prove)().entered();
        let message = match &mut self.target {
            WorkTarget::Member { rounds, .. } => {
                rounds.prove_round(self.bind, self.local_round, self.state.value)?
            }
            WorkTarget::Group { rounds, .. } => {
                rounds.prove_round(self.bind, self.local_round, self.state.value)?
            }
        };
        drop(span);
        self.complete(message)
    }

    /// Submit the assigned target's actual round polynomial after the external
    /// backend applies [`Self::bind`], if present, exactly once to the state used
    /// for subsequent rounds and claim extraction. The prover checks degree
    /// and the applicable Boolean sums. Distinct polynomials can pass those
    /// checks and produce different proof bytes.
    ///
    /// A second completion returns [`SumcheckError::DuplicateRoundCompletion`].
    pub fn complete(&mut self, message: UnivariatePoly<F>) -> Result<(), SumcheckError<F>> {
        if self.message.is_some() {
            return Err(SumcheckError::DuplicateRoundCompletion {
                target: self.target.id(),
            });
        }
        self.message = Some(message);
        Ok(())
    }
}

/// One ever-active target and its final bind, for after the round loop.
pub struct FinishWork<'a, F: Field> {
    target: WorkTarget<'a, F>,
    labels: RoundLabels,
    bind: F,
    completed: bool,
}

impl<F: Field> FinishWork<'_, F> {
    /// Returns the target assigned the final active challenge.
    pub fn target(&self) -> RoundTarget {
        self.target.id()
    }

    /// Returns the group key a scheduler can use to locate the state for the
    /// terminal bind. Individual work has no group key.
    pub fn group_key(&self) -> Option<&RoundGroupKey> {
        self.target.group_key()
    }

    /// Returns the tracing labels a scheduler can use to instrument a bind it
    /// performs outside [`Self::run`].
    pub fn labels(&self) -> RoundLabels {
        self.labels
    }

    /// Returns the final active challenge.
    pub fn bind(&self) -> F {
        self.bind
    }

    /// Finish the target on this thread, inside its `finish` label, and
    /// complete the item.
    ///
    /// Propagate any callback error immediately. The callback may have mutated
    /// the target before returning the error, so never retry this work item.
    pub fn run(&mut self) -> Result<(), SumcheckError<F>> {
        if self.completed {
            return Err(SumcheckError::DuplicateFinishCompletion {
                target: self.target.id(),
            });
        }
        let span = (self.labels.finish)().entered();
        match &mut self.target {
            WorkTarget::Member { rounds, .. } => rounds.finish_rounds(self.bind)?,
            WorkTarget::Group { rounds, .. } => rounds.finish_rounds(self.bind)?,
        }
        drop(span);
        self.complete()
    }

    /// Reports a finish performed by an external backend. Call this after
    /// the backend applies [`Self::bind`] exactly once to the state used for
    /// claim extraction. A second completion returns
    /// [`SumcheckError::DuplicateFinishCompletion`].
    pub fn complete(&mut self) -> Result<(), SumcheckError<F>> {
        if self.completed {
            return Err(SumcheckError::DuplicateFinishCompletion {
                target: self.target.id(),
            });
        }
        self.completed = true;
        Ok(())
    }
}

/// Chooses the order and transport for member and group work.
/// [`prove_batch_with_groups`] determines activity, applies padding, folds
/// and checks the round polynomials, and records the transcript. The scheduler
/// must complete every item exactly once. The prover returns
/// [`SumcheckError::MissingRoundMessage`] or
/// [`SumcheckError::MissingFinishCompletion`] if any item lacks a completion.
///
/// The prover backend must compute each assigned target's actual polynomial
/// and apply each supplied bind exactly once to the state used for subsequent
/// rounds and claim extraction. Propagate callback errors and abandon the
/// batch, since a failed callback may have partially mutated that state.
/// The verifier checks the proof independently.
pub trait RoundScheduler<F: Field> {
    /// Completes every active round request before returning success.
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>>;

    /// Completes every terminal bind before returning success.
    fn batch_finish_rounds(
        &mut self,
        work: &mut [FinishWork<'_, F>],
    ) -> Result<(), SumcheckError<F>>;
}

/// Visits groups in registration order and individual members in declaration
/// order. In round work, groups go first. In finish work, members go first.
#[derive(Clone, Copy, Debug, Default)]
pub struct SequentialRounds;

impl<F: Field> RoundScheduler<F> for SequentialRounds {
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>> {
        for item in work.iter_mut() {
            item.run()?;
        }
        Ok(())
    }

    fn batch_finish_rounds(
        &mut self,
        work: &mut [FinishWork<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        for item in work.iter_mut() {
            item.run()?;
        }
        Ok(())
    }
}

/// A proved batch: the round challenges (the batch opening point), the final
/// combined running claim (what the verifier's `expected_final_claim` must
/// reproduce — stage recipes hard-check this), and each member's final bound
/// claim in declaration order. Member claims include the output multiplier
/// documented on [`BatchPrelude`]; verifiers obtain it through
/// [`BatchPrelude::member_output_scale`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvedBatch<F> {
    pub challenges: Vec<F>,
    pub final_claim: F,
    pub member_claims: Vec<F>,
}

/// Individual members receive claims with constant-extension padding
/// applied. Groups receive native claims and the engine tracks padding
/// separately.
#[derive(Clone, Copy)]
enum ClaimScale<F> {
    InValue { coefficient: F },
    OutsideValue,
}

/// One target's running claim under [`BatchPrelude`]'s padding rule. Neither
/// `value` nor `padding` is ever recovered by division: both may be zero.
struct ClaimState<F> {
    value: F,
    padding: F,
    pending_bind: Option<F>,
    scale: ClaimScale<F>,
}

impl<F: Field> ClaimState<F> {
    fn individual(member: &BatchMember<F>, rule: &PaddingRule<F>, max_num_vars: usize) -> Self {
        Self {
            value: rule.pad_input_claim(member.input_claim, max_num_vars - member.num_rounds()),
            padding: F::one(),
            pending_bind: None,
            scale: ClaimScale::InValue {
                coefficient: member.coefficient,
            },
        }
    }

    fn group(native: F, rounds: usize, rule: &PaddingRule<F>, max_num_vars: usize) -> Self {
        Self {
            value: native,
            padding: rule.pad_input_claim(F::one(), max_num_vars - rounds),
            pending_bind: None,
            scale: ClaimScale::OutsideValue,
        }
    }

    /// The multiplier folding this target's polynomial into the batch.
    fn active_scale(&self) -> F {
        match self.scale {
            ClaimScale::InValue { coefficient } => coefficient * self.padding,
            ClaimScale::OutsideValue => self.padding,
        }
    }

    fn contribute_inactive(&mut self, rule: &PaddingRule<F>, coefficients: &mut [F]) {
        match rule {
            PaddingRule::ConstantExtension { two_inv } => {
                match self.scale {
                    ClaimScale::InValue { .. } => self.value *= *two_inv,
                    ClaimScale::OutsideValue => self.padding *= *two_inv,
                }
                if let Some(constant) = coefficients.first_mut() {
                    *constant += self.active_scale() * self.value;
                }
            }
            PaddingRule::ZeroExtension => {
                let contribution = self.active_scale() * self.value;
                if let Some(constant) = coefficients.first_mut() {
                    *constant += contribution;
                }
                if let Some(linear) = coefficients.get_mut(1) {
                    *linear -= contribution;
                }
            }
        }
    }

    fn bind_inactive(&mut self, rule: &PaddingRule<F>, challenge: F) {
        if matches!(rule, PaddingRule::ZeroExtension) {
            self.padding *= F::one() - challenge;
        }
    }

    fn output(&self, native: F) -> F {
        self.padding * native
    }
}

/// Advances through validated windows as the batch visits rounds in order.
struct WindowCursor<'a> {
    remaining: &'a [(usize, usize)],
    preceding: usize,
    local_round: Option<usize>,
}

impl<'a> WindowCursor<'a> {
    fn new(windows: &'a [(usize, usize)]) -> Self {
        Self {
            remaining: windows,
            preceding: 0,
            local_round: None,
        }
    }

    fn advance(&mut self, round: usize) -> Option<usize> {
        self.local_round = None;
        while let Some((&(offset, rounds), rest)) = self.remaining.split_first() {
            let Some(in_window) = round.checked_sub(offset) else {
                break;
            };
            if in_window < rounds {
                self.local_round = Some(self.preceding + in_window);
                break;
            }
            self.preceding += rounds;
            self.remaining = rest;
        }
        self.local_round
    }
}

enum MemberRole<'p, F> {
    Individual {
        claim: ClaimState<F>,
        cursor: WindowCursor<'p>,
    },
    /// Index into the registered groups and the member's slot there.
    Grouped { run: usize, slot: usize },
}

/// One registered owner's advertising members, in declaration order:
/// `(member index, slot, descriptor)`.
type Membership<'p, F> = Vec<(usize, usize, &'p BatchMember<F>)>;

/// A configured group, borrowed from the registration slice for the batch.
struct GroupRun<'g, 'p, F: Field> {
    owner: &'g mut dyn GroupedRounds<F>,
    labels: RoundLabels,
    first_member: usize,
    cursor: WindowCursor<'p>,
    /// Member indices in declaration order.
    members: Vec<usize>,
    claim: ClaimState<F>,
    delivered: Option<F>,
}

/// Prove one batched sumcheck with no registered round groups: every member
/// is scheduled individually and enters no span. A member advertising a
/// round group fails with [`SumcheckError::MissingRoundGroupOwner`].
pub fn prove_batch<F, R, T>(
    prelude: &BatchPrelude<F>,
    members: &mut [&mut dyn ProveRounds<F>],
    scheduler: &mut dyn RoundScheduler<F>,
    recorder: &mut R,
    transcript: &mut T,
) -> Result<ProvedBatch<F>, SumcheckError<F>>
where
    F: Field,
    R: SumcheckRecorder<F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    let mut labeled: Vec<RoundMember<'_, F>> = members
        .iter_mut()
        .map(|rounds| RoundMember {
            rounds: &mut **rounds,
            labels: RoundLabels::NONE,
        })
        .collect();
    prove_batch_with_groups(
        prelude,
        &mut labeled,
        &mut [],
        scheduler,
        recorder,
        transcript,
    )
}

/// Proves one batched sumcheck. In each round the engine combines the active
/// members' and groups' polynomials using [`BatchPrelude`]'s batching coefficients
/// and padding rule. It checks `s(0) + s(1)` against the running claim and
/// records the round in compressed clear or committed form. The engine
/// passes the challenge to each active target on its next `prove_round` call
/// or during the terminal `finish_rounds` call.
///
/// Every member advertising a [`RoundGroupKey`] is computed by the one
/// registered owner carrying that key. Before any owner is configured the
/// engine rejects a duplicate key
/// ([`SumcheckError::DuplicateRoundGroupOwner`]), an advertised key with no
/// owner ([`SumcheckError::MissingRoundGroupOwner`]), an advertising member
/// with no rounds ([`SumcheckError::RoundGroupZeroRounds`]) or windows
/// differing from its group's first member
/// ([`SumcheckError::RoundGroupWindowMismatch`]), a repeated slot
/// ([`SumcheckError::DuplicateRoundGroupSlot`]), and an owner no member
/// advertises ([`SumcheckError::UnusedRoundGroupOwner`]). Owners are then
/// configured in registration order. The engine schedules each group as one
/// work item, acknowledges its members after each round and terminal bind,
/// and reads the terminal claims. The caller retains the owners.
///
/// Work items enter their target's [`RoundLabels`] when they run. Member
/// acknowledgements enter the member's labels.
///
/// The caller extracts the opening values and calls `recorder.finish` after the batch.
///
/// A compressed clear recorder requires a schedule with the minimum wire
/// width applied via [`DegreeSchedule::into_compressed_widths`](crate::DegreeSchedule::into_compressed_widths).
/// Committed recording accepts degree-zero rounds.
#[tracing::instrument(
    skip_all,
    name = "prove_batch",
    fields(num_rounds = prelude.max_num_vars(), members = members.len())
)]
pub fn prove_batch_with_groups<F, R, T>(
    prelude: &BatchPrelude<F>,
    members: &mut [RoundMember<'_, F>],
    groups: &mut [RoundGroup<'_, F>],
    scheduler: &mut dyn RoundScheduler<F>,
    recorder: &mut R,
    transcript: &mut T,
) -> Result<ProvedBatch<F>, SumcheckError<F>>
where
    F: Field,
    R: SumcheckRecorder<F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    if members.len() != prelude.members.len() {
        return Err(SumcheckError::BatchMemberCountMismatch {
            expected: prelude.members.len(),
            got: members.len(),
        });
    }
    for (index, (member, described)) in members.iter().zip(&prelude.members).enumerate() {
        described.validate_arity(index, member.rounds.num_rounds())?;
    }
    prelude.validate()?;
    let max_num_vars = prelude.max_num_vars;
    let degrees = prelude.degree_schedule();
    if R::PAD_SCHEDULED_ROUNDS {
        degrees.validate_compressed_widths()?;
    }
    let encoding = degrees.round_encoding();
    let pad_rounds = R::PAD_SCHEDULED_ROUNDS
        && encoding == RoundEncoding::CountPrefixed
        && !degrees.is_uniform();
    let padding_rule = PaddingRule::for_field();

    for (duplicate, group) in groups.iter().enumerate() {
        if let Some(first) = groups
            .iter()
            .take(duplicate)
            .position(|earlier| earlier.rounds.key() == group.rounds.key())
        {
            return Err(SumcheckError::DuplicateRoundGroupOwner { first, duplicate });
        }
    }
    let mut memberships: Vec<Membership<'_, F>> = groups.iter().map(|_| Vec::new()).collect();
    let mut roles: Vec<MemberRole<'_, F>> = Vec::with_capacity(members.len());
    for (index, (member, described)) in members.iter().zip(&prelude.members).enumerate() {
        let Some(advertised) = member.rounds.round_group() else {
            roles.push(MemberRole::Individual {
                claim: ClaimState::individual(described, &padding_rule, max_num_vars),
                cursor: WindowCursor::new(&described.windows),
            });
            continue;
        };
        let Some((run, membership)) = groups
            .iter()
            .zip(memberships.iter_mut())
            .enumerate()
            .find_map(|(run, (group, membership))| {
                (*group.rounds.key() == advertised.key).then_some((run, membership))
            })
        else {
            return Err(SumcheckError::MissingRoundGroupOwner { member: index });
        };
        if described.num_rounds() == 0 {
            return Err(SumcheckError::RoundGroupZeroRounds { member: index });
        }
        if let Some(&(first, _, window)) = membership.first() {
            if window.windows != described.windows {
                return Err(SumcheckError::RoundGroupWindowMismatch {
                    first,
                    member: index,
                });
            }
            if membership
                .iter()
                .any(|&(_, slot, _)| slot == advertised.slot)
            {
                return Err(SumcheckError::DuplicateRoundGroupSlot {
                    group: first,
                    slot: advertised.slot,
                });
            }
        }
        membership.push((index, advertised.slot, described));
        roles.push(MemberRole::Grouped {
            run,
            slot: advertised.slot,
        });
    }
    let memberships = memberships
        .into_iter()
        .enumerate()
        .map(|(group, membership)| {
            let &(first_member, _, window) = membership
                .first()
                .ok_or(SumcheckError::UnusedRoundGroupOwner { group })?;
            Ok((first_member, window, membership))
        })
        .collect::<Result<Vec<_>, SumcheckError<F>>>()?;

    let mut runs: Vec<GroupRun<'_, '_, F>> = Vec::with_capacity(groups.len());
    for (group, (first_member, window, membership)) in groups.iter_mut().zip(memberships) {
        let inputs: Vec<GroupMemberInput<F>> = membership
            .iter()
            .map(|&(_, slot, described)| GroupMemberInput {
                slot,
                coefficient: described.coefficient,
                input_claim: described.input_claim,
            })
            .collect();
        group.rounds.configure(&inputs)?;
        let native = inputs.iter().fold(F::zero(), |native, input| {
            native + input.coefficient * input.input_claim
        });
        runs.push(GroupRun {
            owner: &mut *group.rounds,
            labels: group.labels,
            first_member,
            cursor: WindowCursor::new(&window.windows),
            members: membership.iter().map(|&(index, _, _)| index).collect(),
            claim: ClaimState::group(native, window.num_rounds(), &padding_rule, max_num_vars),
            delivered: None,
        });
    }

    let mut running_claim = prelude.claimed_sum;
    let mut challenges = Vec::with_capacity(max_num_vars);
    for (round, degree) in degrees.degrees().enumerate() {
        let _round_span = tracing::info_span!("sumcheck_round", round).entered();

        let width = degree + 1;
        let mut batched_coefficients = Vec::new();
        batched_coefficients
            .try_reserve_exact(width)
            .map_err(|_| SumcheckError::RoundWidthAllocationFailed { width })?;
        batched_coefficients.resize(width, F::zero());
        let mut work: Vec<RoundWork<'_, F>> = Vec::with_capacity(runs.len() + members.len());
        for run in &mut runs {
            let Some(local_round) = run.cursor.advance(round) else {
                run.claim
                    .contribute_inactive(&padding_rule, &mut batched_coefficients);
                continue;
            };
            run.delivered = run.claim.pending_bind;
            work.push(RoundWork::new(
                WorkTarget::Group {
                    first_member: run.first_member,
                    rounds: &mut *run.owner,
                },
                run.labels,
                &mut run.claim,
                degree,
                local_round,
            ));
        }
        for (index, (member, role)) in members.iter_mut().zip(&mut roles).enumerate() {
            let MemberRole::Individual { claim, cursor } = role else {
                continue;
            };
            let Some(local_round) = cursor.advance(round) else {
                claim.contribute_inactive(&padding_rule, &mut batched_coefficients);
                continue;
            };
            work.push(RoundWork::new(
                WorkTarget::Member {
                    index,
                    rounds: &mut *member.rounds,
                },
                member.labels,
                claim,
                degree,
                local_round,
            ));
        }
        scheduler.batch_prove_round(&mut work)?;

        if let Some(item) = work.iter().find(|item| item.message.is_none()) {
            return Err(SumcheckError::MissingRoundMessage {
                target: item.target.id(),
            });
        }
        for (item, poly) in work
            .iter()
            .filter_map(|item| item.message.as_ref().map(|poly| (item, poly)))
        {
            if let Some(got) = excess_degree(poly.coefficients(), degree) {
                return Err(SumcheckError::DegreeBoundExceeded { got, max: degree });
            }
            if let WorkTarget::Group { .. } = item.target {
                let sum = poly.evaluate(F::zero()) + poly.evaluate(F::one());
                if sum != item.state.value {
                    return Err(SumcheckError::RoundCheckFailed {
                        round,
                        expected: item.state.value,
                        actual: sum,
                    });
                }
            }
            let scale = item.state.active_scale();
            for (slot, coefficient) in batched_coefficients.iter_mut().zip(poly.coefficients()) {
                *slot += scale * *coefficient;
            }
        }

        let batched_poly = if pad_rounds {
            UnivariatePoly::new(batched_coefficients)
        } else {
            trim_round_polynomial(batched_coefficients)
        };
        let round_sum = batched_poly.evaluate(F::zero()) + batched_poly.evaluate(F::one());
        if round_sum != running_claim {
            return Err(SumcheckError::RoundCheckFailed {
                round,
                expected: running_claim,
                actual: round_sum,
            });
        }

        let challenge =
            recorder.absorb_round_with_encoding(&batched_poly, degree, encoding, transcript)?;
        running_claim = batched_poly.evaluate(challenge);
        challenges.push(challenge);

        for item in work {
            if let Some(poly) = &item.message {
                item.state.value = poly.evaluate(challenge);
                item.state.pending_bind = Some(challenge);
            }
        }
        for role in &mut roles {
            if let MemberRole::Individual { claim, cursor } = role {
                if cursor.local_round.is_none() {
                    claim.bind_inactive(&padding_rule, challenge);
                }
            }
        }
        for run in &mut runs {
            if run.cursor.local_round.is_none() {
                run.claim.bind_inactive(&padding_rule, challenge);
            }
        }
        for run in &runs {
            if let Some(local_round) = run.cursor.local_round {
                for &index in &run.members {
                    let member = member_at(members, index)?;
                    let _span = (member.labels.prove)().entered();
                    member
                        .rounds
                        .accept_group_round(run.delivered, local_round)?;
                }
            }
        }
    }

    let mut finishes: Vec<FinishWork<'_, F>> = Vec::with_capacity(members.len() + runs.len());
    for (index, (member, role)) in members.iter_mut().zip(&roles).enumerate() {
        if let MemberRole::Individual {
            claim:
                ClaimState {
                    pending_bind: Some(bind),
                    ..
                },
            ..
        } = role
        {
            finishes.push(FinishWork {
                target: WorkTarget::Member {
                    index,
                    rounds: &mut *member.rounds,
                },
                labels: member.labels,
                bind: *bind,
                completed: false,
            });
        }
    }
    for run in &mut runs {
        if let Some(bind) = run.claim.pending_bind {
            finishes.push(FinishWork {
                target: WorkTarget::Group {
                    first_member: run.first_member,
                    rounds: &mut *run.owner,
                },
                labels: run.labels,
                bind,
                completed: false,
            });
        }
    }
    scheduler.batch_finish_rounds(&mut finishes)?;
    if let Some(item) = finishes.iter().find(|item| !item.completed) {
        return Err(SumcheckError::MissingFinishCompletion {
            target: item.target.id(),
        });
    }
    drop(finishes);
    for run in &runs {
        if let Some(bind) = run.claim.pending_bind {
            for &index in &run.members {
                let member = member_at(members, index)?;
                let _span = (member.labels.finish)().entered();
                member.rounds.accept_group_finish(bind)?;
            }
        }
    }

    let member_claims = roles
        .iter()
        .map(|role| match role {
            MemberRole::Individual { claim, .. } => Ok(claim.output(claim.value)),
            MemberRole::Grouped { run, slot } => {
                let groups = runs.len();
                let run = runs
                    .get(*run)
                    .ok_or(SumcheckError::RoundGroupIndexOutOfRange {
                        group: *run,
                        groups,
                    })?;
                Ok(run.claim.output(run.owner.final_native_claim(*slot)?))
            }
        })
        .collect::<Result<Vec<F>, SumcheckError<F>>>()?;

    Ok(ProvedBatch {
        challenges,
        final_claim: running_claim,
        member_claims,
    })
}

fn member_at<'m, 'a, F: Field>(
    members: &'m mut [RoundMember<'a, F>],
    index: usize,
) -> Result<&'m mut RoundMember<'a, F>, SumcheckError<F>> {
    let count = members.len();
    members
        .get_mut(index)
        .ok_or(SumcheckError::RoundMemberIndexOutOfRange {
            member: index,
            members: count,
        })
}

/// A proved clear uni-skip round: the one-round full-coefficient wire proof,
/// the reduction challenge, and the output claim (the round polynomial at the
/// challenge — the batch driver absorbs it again as the remainder's input
/// claim).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvedUniskip<F: Field> {
    pub proof: ClearSumcheckProof<F>,
    pub challenge: F,
    pub output_claim: F,
}

/// A proved committed uni-skip round: the committed wire proof, its retained
/// witness (for BlindFold), the reduction challenge, and the (prover-internal,
/// never absorbed) output claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProvedUniskipCommitted<F: Field, C> {
    pub proof: SumcheckProof<F, C>,
    pub witness: CommittedSumcheckWitness<F>,
    pub challenge: F,
    pub output_claim: F,
}

/// Self-check the uni-skip round polynomial against the verifier's round
/// checks before anything reaches the transcript: degree bound and
/// centered-integer-domain round sum.
pub fn check_uniskip_round<F: Field + Encoding>(
    round_poly: &UnivariatePoly<F>,
    input_claim: F,
    degree: usize,
    domain_size: usize,
) -> Result<(), SumcheckError<F>> {
    let round_degree = UnivariatePolynomial::degree(round_poly);
    if round_degree > degree {
        return Err(SumcheckError::DegreeBoundExceeded {
            got: round_degree,
            max: degree,
        });
    }
    CenteredIntegerDomain::new(domain_size).check_round_sum(0, input_claim, round_poly)
}

/// Prove a clear uni-skip first round, mirroring the verifier's
/// `uniskip::verify_clear`: absorb the full round polynomial, grind its proof
/// of work, squeeze the reduction challenge, evaluate the output claim, and
/// absorb it — before any post-uni-skip draw
/// (the remainder batch's coefficient squeeze in particular), which is why the
/// absorb lives here and not in the stage.
#[tracing::instrument(skip_all, name = "prove_uniskip_clear")]
pub fn prove_uniskip_clear<F, T>(
    round_poly: UnivariatePoly<F>,
    input_claim: F,
    degree: usize,
    domain_size: usize,
    transcript: &mut T,
) -> Result<ProvedUniskip<F>, SumcheckError<F>>
where
    F: Field + Encoding,
    T: FieldTranscript<F> + ProverTranscript,
{
    check_uniskip_round(&round_poly, input_claim, degree, domain_size)?;

    round_poly.append_to_transcript(transcript);
    let mut pow_nonces = Vec::new();
    grind_round(degree, 0, &mut pow_nonces, transcript)?;
    let challenge = transcript.challenge()?;
    let output_claim = round_poly.evaluate(challenge);
    transcript.append_private(&[output_claim]);

    Ok(ProvedUniskip {
        proof: ClearSumcheckProof {
            round_polynomials: vec![round_poly],
            pow_nonces,
        },
        challenge,
        output_claim,
    })
}

/// Prove a committed uni-skip first round, mirroring the verifier's
/// `uniskip::verify_zk`: commit the round polynomial (absorbing only the
/// commitment), squeeze the reduction challenge, then
/// commit and absorb the output claim. The claim scalar never reaches the transcript. Blindings
/// come from the caller-supplied `rng`.
#[tracing::instrument(skip_all, name = "prove_uniskip_committed")]
#[cfg(feature = "committed")]
pub fn prove_uniskip_committed<F, VC, T, R>(
    round_poly: UnivariatePoly<F>,
    input_claim: F,
    degree: usize,
    domain_size: usize,
    setup: &VC::Setup,
    rng: R,
    transcript: &mut T,
) -> Result<ProvedUniskipCommitted<F, VC::Output>, SumcheckError<F>>
where
    F: JoltField,
    VC: VectorCommitment<Field = F>,
    T: FieldTranscript<F> + ProverTranscript,
    R: RngCore,
{
    check_uniskip_round(&round_poly, input_claim, degree, domain_size)?;

    let mut builder = CommittedSumcheckBuilder::<F, VC, R>::new(setup, rng)?;
    let challenge = builder.commit_round(&round_poly, transcript)?;
    let output_claim = round_poly.evaluate(challenge);
    let (proof, witness) = builder.finish(&[output_claim], transcript)?;

    Ok(ProvedUniskipCommitted {
        proof,
        witness,
        challenge,
        output_claim,
    })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    clippy::panic_in_result_fn,
    reason = "fixtures use fixed slot geometry and assert fallible engine results"
)]
mod grouped_tests;
