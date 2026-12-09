use std::error::Error;

use jolt_field::Field;
use jolt_transcript::VerificationError;
use std::error::Error as StdError;

/// Identifies a member or group in scheduled work and scheduler errors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundTarget {
    /// Member position in declaration order.
    Member(usize),
    /// A configured group, named by its first member's position.
    Group(usize),
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SumcheckError<F: Field> {
    /// The selected recorder cannot write scheduled-width compressed rounds.
    #[error("the recorder does not support scheduled-width compressed rounds")]
    UnsupportedRoundEncoding,

    /// The prover could not allocate the coefficients for a scheduled round.
    #[error("could not allocate a sumcheck round with {width} coefficients")]
    RoundWidthAllocationFailed { width: usize },
    /// A private transport failed inside a sumcheck recorder.
    #[error("private sumcheck channel: {0}")]
    PrivateChannel(#[source] Box<dyn Error + Send + Sync>),

    /// Round check failed: the domain sum did not match the expected value
    /// carried forward from the previous round.
    #[error("round {round}: expected sum {expected}, got {actual}")]
    RoundCheckFailed {
        /// Zero-indexed round number where the check failed.
        round: usize,
        expected: F,
        /// The computed domain sum.
        actual: F,
    },

    /// A round polynomial exceeded the declared degree bound.
    #[error("degree bound exceeded: degree {got}, max {max}")]
    DegreeBoundExceeded {
        /// Reported degree; fixed-work validation may include trailing zeros.
        got: usize,
        /// Maximum allowed degree from the claim.
        max: usize,
    },

    /// A batch's degree schedule gives one of its rounds degree zero. A
    /// sumcheck round polynomial must have degree at least 1, the invariant
    /// `SumcheckClaim::new` enforces on the verify side.
    #[error("batch declares a zero round width with {max_num_vars} rounds")]
    ZeroBatchDegree {
        /// Number of rounds that would need round polynomials.
        max_num_vars: usize,
    },

    /// A batch member declared more rounds than the batch contains.
    #[error(
        "batch member {member} has {rounds} rounds, exceeding the batch's {max_num_vars} rounds"
    )]
    BatchMemberRoundsOutOfRange {
        /// Zero-indexed member position (declaration order).
        member: usize,
        /// Round count declared for this member.
        rounds: usize,
        /// The batch's total round count.
        max_num_vars: usize,
    },

    /// The field implementation cannot represent this batch's padding scale.
    #[error("batch member {member} requires unsupported padding exponent {exponent}")]
    BatchPaddingExponentOutOfRange {
        /// Zero-indexed member position (declaration order).
        member: usize,
        /// `max_num_vars - rounds`, which `Ring::mul_pow_2` cannot represent above 255.
        exponent: usize,
    },

    #[error(
        "batch member {member}: activation window overflow for offset {offset}, rounds {rounds}"
    )]
    BatchMemberWindowOverflow {
        /// Zero-indexed member position (declaration order).
        member: usize,
        /// The first round of the offending window.
        offset: usize,
        /// The offending window's length in rounds.
        rounds: usize,
    },

    /// A window starts before the preceding window's offset.
    #[error("batch member {member}: window {window} is out of offset order")]
    BatchMemberWindowsUnsorted {
        /// Zero-indexed member position.
        member: usize,
        /// Zero-indexed window position.
        window: usize,
    },

    /// A nonempty window overlaps an earlier window.
    #[error("batch member {member}: window {window} overlaps an earlier window")]
    BatchMemberWindowsOverlap {
        /// Zero-indexed member position.
        member: usize,
        /// Zero-indexed window position.
        window: usize,
    },

    /// A member declared a local round above its own degree bound.
    #[error("batch member {member}, round {round}: degree {got} exceeds member bound {max}")]
    MemberRoundDegreeAboveBound {
        member: usize,
        round: usize,
        got: usize,
        max: usize,
    },

    /// The public batch dimensions disagree with its degree schedule.
    #[error("batch declares {rounds} rounds at degree {degree}, but the schedule has {scheduled_rounds} rounds at maximum degree {scheduled_degree}")]
    BatchScheduleMismatch {
        rounds: usize,
        degree: usize,
        scheduled_rounds: usize,
        scheduled_degree: usize,
    },

    /// Adding one to the declared degree overflowed `usize`.
    #[error("sumcheck degree {degree} cannot be represented with its coefficient count")]
    DegreeOverflow { degree: usize },

    /// The verifier or prover could not allocate per-round schedule data.
    #[error("could not allocate a sumcheck schedule for {rounds} rounds")]
    ScheduleAllocationFailed { rounds: usize },

    /// A compressed round omitted the constant coefficient.
    #[error("round {round}: compressed round polynomial requires a constant coefficient, got {got} coefficients")]
    CompressedPolynomialTooShort {
        /// Zero-indexed round number where the malformed polynomial appeared.
        round: usize,
        /// Actual number of coefficients received.
        got: usize,
    },

    /// The domain-sum coefficient vector must have exactly one scalar per
    /// round-polynomial coefficient.
    #[error("round {round}: expected {expected} round-sum coefficients, got {got}")]
    RoundSumCoefficientCountMismatch {
        /// Zero-indexed round number where the mismatch appeared.
        round: usize,
        /// Expected number of coefficients, equal to `degree + 1`.
        expected: usize,
        /// Actual number of coefficients supplied by the domain.
        got: usize,
    },

    /// An integer-domain sumcheck round used an invalid domain size.
    #[error("integer sumcheck domain size must be between 1 and i64::MAX, got {domain_size}")]
    InvalidIntegerDomain {
        /// Number of integer points in the domain.
        domain_size: usize,
    },

    /// The number of round polynomials in the proof does not match
    /// the number of variables in the claim.
    #[error("expected {expected} rounds, proof contains {got}")]
    WrongNumberOfRounds {
        /// Expected number of rounds (equal to `num_vars`).
        expected: usize,
        /// Actual number of round polynomials in the proof.
        got: usize,
    },

    #[error("round polynomial must contain at least one coefficient")]
    EmptyRoundCoefficients,

    /// A prove-side round-message evaluation could not resolve one of its
    /// leaves (an opening/derived table or a challenge scalar). Provers
    /// validate their sources at construction, so this indicates state
    /// corruption between construction and the round loop.
    #[error("missing {kind} evaluation source during prove")]
    MissingEvaluationSource {
        /// Which leaf kind failed to resolve: "opening", "challenge", or "derived".
        kind: &'static str,
    },

    #[error("vector-commitment setup has zero capacity")]
    ZeroCommitmentCapacity,

    #[error("round polynomial has {coefficients} coefficients, but vector-commitment capacity is {capacity}")]
    RoundExceedsCommitmentCapacity {
        /// Number of coefficients in the offending round polynomial.
        coefficients: usize,
        /// The vector-commitment setup's capacity.
        capacity: usize,
    },

    /// A batched prove was given a member slice whose length disagrees with
    /// the batch prelude.
    #[error("batch prelude describes {expected} members, got {got}")]
    BatchMemberCountMismatch {
        /// Member count in the batch prelude.
        expected: usize,
        /// Member count in the supplied slice.
        got: usize,
    },

    /// A batch member's round count disagrees with the batch prelude.
    #[error("batch member {member}: prelude says {expected} rounds, member reports {got}")]
    BatchMemberRoundsMismatch {
        /// Zero-indexed member position (declaration order).
        member: usize,
        /// Round count recorded in the batch prelude.
        expected: usize,
        /// Round count the member reports.
        got: usize,
    },

    #[error(
        "batch member {member}: window [{offset}, {offset} + {rounds}) exceeds {max_num_vars} rounds"
    )]
    BatchMemberWindowOutOfRange {
        /// Zero-indexed member position (declaration order).
        member: usize,
        /// The first round of the offending window.
        offset: usize,
        /// The offending window's length in rounds.
        rounds: usize,
        /// The batch's total round count.
        max_num_vars: usize,
    },

    /// The scheduler returned before completing an active target's round.
    #[error("{target:?}: round scheduler produced no round message")]
    MissingRoundMessage { target: RoundTarget },

    /// A round work item was completed twice.
    #[error("{target:?}: round work completed twice")]
    DuplicateRoundCompletion { target: RoundTarget },

    /// The batch's round scheduler left an ever-active target unfinished.
    #[error("{target:?}: round scheduler did not finish the target")]
    MissingFinishCompletion { target: RoundTarget },

    /// A finish work item was completed twice.
    #[error("{target:?}: finish work completed twice")]
    DuplicateFinishCompletion { target: RoundTarget },

    /// Two members of one round group advertise the same slot.
    #[error("round group led by batch member {group}: slot {slot} advertised twice")]
    DuplicateRoundGroupSlot {
        /// Zero-indexed position of the group's first member.
        group: usize,
        slot: usize,
    },

    /// A member advertises a round group but does not accept its group's
    /// round or final acknowledgement.
    #[error("member advertises a round group but does not accept group acknowledgements")]
    UnsupportedGroupAcknowledgement,

    /// A member index is outside the batch.
    #[error("member index {member} is outside a batch of {members} members")]
    RoundMemberIndexOutOfRange {
        /// The out-of-range member index.
        member: usize,
        /// Number of members in the batch.
        members: usize,
    },

    /// A grouped member's configured round group is outside the batch's groups.
    #[error("round group {group} is outside a batch of {groups} configured groups")]
    RoundGroupIndexOutOfRange {
        /// The out-of-range registration index.
        group: usize,
        /// Number of configured groups in the batch.
        groups: usize,
    },

    /// The caller selected a verifier path that is incompatible with the proof
    /// wire encoding.
    #[error("wrong sumcheck proof encoding: expected {expected}, got {got}")]
    WrongProofEncoding {
        /// Expected proof encoding.
        expected: &'static str,
        /// Actual proof encoding.
        got: &'static str,
    },

    /// A batched committed consistency was asked for an impossible point slice.
    #[error("batched point range overflow: offset {offset}, num_vars {num_vars}")]
    BatchedPointRangeOverflow {
        /// Starting index into the batched challenge vector.
        offset: usize,
        /// Number of variables in the requested instance.
        num_vars: usize,
    },

    /// A batched committed consistency did not contain enough challenges for the requested instance.
    #[error(
        "batched point out of range: offset {offset}, num_vars {num_vars}, total challenges {total}"
    )]
    BatchedPointOutOfRange {
        /// Starting index into the batched challenge vector.
        offset: usize,
        /// Number of variables in the requested instance.
        num_vars: usize,
        /// Total number of available batched challenges.
        total: usize,
    },

    /// The proof carries the wrong number of proof-of-work nonces: one per
    /// round when the round difficulty is positive, none otherwise.
    #[error("expected {expected} proof-of-work nonces, proof contains {got}")]
    WrongNumberOfPowNonces {
        /// Expected number of nonces.
        expected: usize,
        /// Actual number of nonces in the proof.
        got: usize,
    },

    /// A round's proof-of-work nonce is missing, out of range, or misses the
    /// difficulty target.
    #[error("round {round}: proof of work rejected")]
    ProofOfWorkRejected {
        /// Zero-indexed round number.
        round: usize,
    },

    /// No supported proof-of-work difficulty reaches the Fiat-Shamir target
    /// for rounds of this degree.
    #[error("no proof-of-work difficulty reaches the target for round degree {degree}")]
    PowDifficulty { degree: usize },

    /// A committed (zero-knowledge) sumcheck ran over a challenge set that
    /// needs proof of work; committed proofs carry no nonces.
    #[error("committed sumcheck challenges need proof of work, which committed proofs omit")]
    NeedsProofOfWork,

    /// Consecutive integer domain points have colliding images in the field.
    #[error("integer sumcheck domain of size {domain_size} is not distinct in the field")]
    IntegerDomainNotDistinct { domain_size: usize },

    /// A sumcheck round declared degree bound zero where at least one is required.
    #[error("sumcheck degree bound must be at least 1")]
    ZeroDegreeBound,

    /// The prover kernel's round count disagrees with the instance.
    #[error("sumcheck instance declares {expected} rounds, prover reports {got}")]
    RoundCountMismatch { expected: usize, got: usize },

    /// An equality-factored instance's equality point has the wrong length.
    #[error("equality point has {got} coordinates for {expected} rounds")]
    EqualityPointLengthMismatch { expected: usize, got: usize },

    /// A single-instance shape whose proof size `degree × rounds` overflows.
    #[error("sumcheck shape of {rounds} rounds at degree {degree} is not representable")]
    ShapeOverflow { rounds: usize, degree: usize },

    /// An equality-factored instance declared no rounds.
    #[error("equality-factored sumcheck needs at least one round")]
    EqFactoredZeroRounds,

    /// A round encoded with an exact width carries the wrong number of wire
    /// coefficients. This applies to single instances, non-uniform batches,
    /// and batches that select scheduled-width encoding.
    #[error("round {round}: expected {expected} wire coefficients, got {got}")]
    WrongRoundWidth {
        round: usize,
        expected: usize,
        got: usize,
    },

    /// The transcript refused a challenge draw: the challenge codec does not
    /// support the request, or its rejection pool ran out.
    #[error("transcript rejected a challenge draw")]
    TranscriptRejected,

    /// A prover backend failed during setup, round computation, or completion.
    /// Callers can downcast `source()` to the original error type.
    #[error("backend failure: {source}")]
    Backend {
        #[source]
        source: Box<dyn StdError + Send + Sync + 'static>,
    },

    /// A member advertises a round group that no registered owner carries.
    #[error("batch member {member} advertises a round group with no registered owner")]
    MissingRoundGroupOwner {
        /// Declaration position of the advertising member.
        member: usize,
    },

    /// Two registered owners carry the same round-group key.
    #[error("round-group owners {first} and {duplicate} carry the same key")]
    DuplicateRoundGroupOwner {
        /// Registration position of the first owner carrying the key.
        first: usize,
        /// Registration position of the repeated owner.
        duplicate: usize,
    },

    /// A registered round-group owner is advertised by no member.
    #[error("round-group owner {group} is advertised by no batch member")]
    UnusedRoundGroupOwner {
        /// Registration position of the owner.
        group: usize,
    },

    /// A member advertising a round group has no active rounds.
    #[error("batch member {member} advertises a round group but has no rounds")]
    RoundGroupZeroRounds {
        /// Declaration position of the advertising member.
        member: usize,
    },

    /// A member's list of active windows differs from that of its group's
    /// first member.
    #[error("batch member {member}'s windows differ from those of its round group's first member {first}")]
    RoundGroupWindowMismatch {
        /// Declaration position of the group's first member.
        first: usize,
        /// Declaration position of the mismatched member.
        member: usize,
    },

    /// A kernel asked its split-eq state for a round handle at `round`, and the
    /// state returned `None` because every one of its rounds is already bound.
    #[error("round {round}: the equality state has no unbound round")]
    InvalidEqRoundState { round: usize },
}

impl<F: Field> SumcheckError<F> {
    /// Wraps a backend failure, keeping it as this error's source.
    pub fn backend<E>(source: E) -> Self
    where
        E: StdError + Send + Sync + 'static,
    {
        Self::Backend {
            source: Box::new(source),
        }
    }
}

impl<F: Field> From<VerificationError> for SumcheckError<F> {
    fn from(_: VerificationError) -> Self {
        Self::TranscriptRejected
    }
}
