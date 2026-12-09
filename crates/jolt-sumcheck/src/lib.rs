//! Sumcheck protocol: claims, proofs, verification, and the prove-side
//! recording seam.
//!
//! # Protocol overview
//!
//! The sumcheck protocol reduces the verification of a claim
//! $$\sum_{x \in \{0,1\}^n} g(x) = C$$
//! to a single evaluation query $g(r_1, \ldots, r_n) = v$ via $n$
//! rounds of interaction. In round $i$ the prover sends a univariate
//! polynomial $s_i(X)$ and the verifier checks $s_i(0) + s_i(1)$ against
//! the running sum, then sets $r_i$ and recurses.
//!
//! # Binary fields
//!
//! [`BatchPrelude`], [`prove_batch`] with [`ClearSumcheckRecorder`], Boolean
//! round checks, and the full and compressed clear verifiers support
//! characteristic 2. Members construct their round polynomials in coefficient
//! form; interpolation over consecutive integers is not supported there.
//! Mixed-length batches use the padding contract on [`BatchPrelude`], including
//! its output multiplier when checking the final oracle evaluations.
//! [`CenteredIntegerDomain`] and the uni-skip provers reject domains whose
//! integer points collide in the field, before transcript absorption. Thus
//! binary fields support integer-domain sizes 1 and 2, but reject larger sizes.
//! With the `binary` feature, `F8Domain` supports sizes 1 through 256,
//! including sizes above 2, for full clear round verification. The uni-skip
//! prover entry points remain integer-only.
//! The committed recorder and R1CS lowering are not supported over binary fields.
//!
//! # Proof compatibility
//!
//! With the default count-prefixed encoding, uniform degree schedules preserve
//! existing clear proof bytes at the same bound. A protocol can select
//! [`RoundEncoding::ScheduledWidth`] to omit the count when the public schedule
//! fixes every round's width. A non-uniform schedule can change clear proof
//! bytes and later challenges through per-round padding or proof-of-work pricing.
//! A derived uniform schedule can also change bytes if the active-member
//! rule reduces the batch degree bound. For example, over
//! `F128`, a one-round linear member batched with a present zero-round member
//! declaring degree eight now requires no nonce. The former degree-eight
//! bound required one three-bit nonce, and the verifier rejects that proof
//! on nonce count.
//! Committed proofs keep their encoding, with tighter per-round bounds in
//! the verifier.
//!
//! # Crate structure
//!
//! | Module | Purpose |
//! |--------|---------|
//! | [`claim`] | [`SumcheckClaim`] (input statement) and [`EvaluationClaim`] (reduction output) |
//! | [`batch`] | [`BatchPrelude`] — the batched head shared by verify and prove drivers |
//! | [`proof`] | [`ClearProof`], [`ClearSumcheckProof`], [`CompressedSumcheckProof`], and [`SumcheckProof`] — serializable proofs |
//! | [`verifier`] | [`SumcheckVerifier`] engine |
//! | [`prover`] | Prove-side engine for [`ProveRounds`], [`prove_batch_with_groups`], [`prove_batch`], and the uni-skip provers |
//! | [`prover`] | Per-round scheduling of members and [`GroupedRounds`] through [`RoundScheduler`] and [`SequentialRounds`] |
//! | [`recorder`] | [`SumcheckRecorder`] — the clear/ZK proof-recording seam |
//! | [`domain`] | [`SumcheckDomain`] implementations for round-sum checks |
//! | `r1cs` | R1CS lowering for sumcheck verifier equations (`r1cs` feature) |
//! | [`schedule`] | [`DegreeSchedule`] defines the public degree bound of each round |
//! | [`round_proof`] | [`RoundMessage`] and [`ClearRound`] traits |
//! | [`schedule`] | [`DegreeSchedule`] — a batch's public per-round degree bounds |
//! | [`single`] | `prove_single` and [`verify_single`] — one unbatched instance, compressed or eq-factored |
//! | [`committed`] | Commitment-backed round messages |
//! | [`error`] | [`SumcheckError`] variants |
//! | [`masked`] | [`receive_masked_rounds`] — fixed-width masked rounds validated for schedule and wire width and recorded for residual lowering |
//!
//! # Public API
//!
//! ## Types
//! - [`SumcheckClaim<F>`] — the public statement: `num_vars`, `degree`, and `claimed_sum`.
//! - [`SumcheckStatement`] — round count and degree bound without a claimed sum.
//! - [`EvaluationClaim<F>`] — the oracle evaluation claim `g(r) = v` produced by a
//!   successful reduction; the caller MUST discharge it against the polynomial oracle.
//! - [`ClearProof<F>`] — clear proof wire representation, either full or compressed.
//! - [`ClearSumcheckProof<F>`] — a sequence of full univariate round polynomials, one per variable.
//! - [`CompressedSumcheckProof<F>`] — owned wire form omitting each linear coefficient.
//! - [`SumcheckProof<F, C>`] — clear or committed sumcheck proof data.
//! - [`CommittedSumcheckProof<C>`] — committed round messages and output-claim commitments.
//! - [`BooleanHypercube`] — the standard `{0,1}` sumcheck round domain.
//! - [`CenteredIntegerDomain`] — centered consecutive-integer sumcheck round domain.
//! - [`SumcheckError`] — error variants: `RoundCheckFailed`, `DegreeBoundExceeded`,
//!   `WrongNumberOfRounds`.
//!
//! ## Verifiers
//! - [`SumcheckVerifier`] — single-instance verifier. Replays the Fiat-Shamir
//!   transcript and checks each round.
//!
//! ## Per-round proof types
//! - [`RoundMessage`] — degree bound and transcript absorption.
//! - [`ClearRound<F>`] — clear round polynomial evaluation and well-formedness.
//! - [`UnivariatePoly<F>`](jolt_poly::UnivariatePoly) — absorbs a `u64` count
//!   word, then its coefficients.
//!
//! # Dependency position
//!
//! ```text
//! jolt-field      ─┐
//! jolt-poly       ─┼─> jolt-sumcheck
//! jolt-transcript ─┘
//!
//! optional: jolt-crypto (`committed`), jolt-r1cs (`r1cs`)
//! ```
//!
//! Polynomial and clear sumcheck arithmetic is generic over
//! [`Field`](jolt_field::Field). Stock clear transcript adapters additionally
//! require [`Encoding`](jolt_transcript::Encoding) where
//! field values are absorbed. Optimized Jolt kernels and commitment backends
//! retain their stronger capability bounds at their own integration points.
//!

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]

pub mod batch;
pub mod claim;
pub mod committed;
pub mod domain;
pub mod error;
pub mod masked;
pub mod padding;
mod pow;
pub mod proof;
#[cfg(feature = "prover")]
pub mod prover;
#[cfg(feature = "r1cs")]
pub mod r1cs;
pub mod recorder;
pub mod round_proof;
pub mod schedule;
pub mod single;
pub mod verifier;

#[cfg(all(test, feature = "committed", feature = "prover"))]
mod round_scheduler_tests;
#[cfg(all(test, feature = "prover"))]
mod test_schedulers;
#[cfg(all(test, feature = "committed", feature = "prover"))]
mod tests;

pub use batch::{BatchMember, BatchPrelude};
pub use claim::{EvaluationClaim, SumcheckClaim, SumcheckStatement};
#[cfg(all(feature = "committed", feature = "prover"))]
pub use committed::CommittedSumcheckBuilder;
pub use committed::{
    BatchedCommittedSumcheckConsistency, CommittedOutputClaims, CommittedRound,
    CommittedRoundWitness, CommittedSumcheckConsistency, CommittedSumcheckProof,
    CommittedSumcheckWitness, VerifiedCommittedRound,
};
#[cfg(feature = "binary")]
pub use domain::F8Domain;
pub use domain::{
    BooleanHypercube, CenteredIntegerDomain, EqFactoredRound, SumcheckDomain, SumcheckDomainSpec,
};
pub use error::{RoundTarget, SumcheckError};
pub use masked::{receive_masked_rounds, BatchedMaskedRounds, MaskedRound, PadSlots, RoundWire};
pub use padding::{ConstantTail, PaddingError};
#[cfg(feature = "prover")]
pub use pow::grind_round;
pub use pow::round_pow_bits;
pub use proof::{ClearProof, ClearSumcheckProof, CompressedSumcheckProof, SumcheckProof};
#[cfg(all(feature = "committed", feature = "prover"))]
pub use prover::prove_uniskip_committed;
#[cfg(feature = "prover")]
pub use prover::{
    check_uniskip_round, prove_batch, prove_batch_with_groups, prove_uniskip_clear, FinishWork,
    GroupMemberInput, GroupedRounds, ProveRounds, ProvedBatch, ProvedUniskip,
    ProvedUniskipCommitted, RoundGroup, RoundGroupKey, RoundGroupMember, RoundLabels, RoundMember,
    RoundScheduler, RoundWork, SequentialRounds,
};
#[cfg(feature = "r1cs")]
pub use r1cs::{
    allocate_sumcheck_r1cs_layout, append_sumcheck_r1cs_constraints,
    append_sumcheck_r1cs_constraints_for_domain, SumcheckR1csError, SumcheckR1csLayout,
    SumcheckR1csRound, SumcheckR1csRoundLayout,
};
#[cfg(all(feature = "committed", feature = "prover"))]
pub use recorder::CommittedSumcheckRecorder;
pub use recorder::{ClearSumcheckRecorder, RecordedSumcheck, SumcheckRecorder};
pub use round_proof::{
    append_compressed_round, compressed_wire, padded_coefficients, ClearRound, RoundEncoding,
    RoundMessage,
};
pub use schedule::{DegreeSchedule, MemberDegrees};
#[cfg(feature = "prover")]
pub use single::{prove_single, prove_single_with, ClearProverRounds, ProverRoundChannel};
pub use single::{
    verify_single, verify_single_with, visit_single_rounds, BindScalarClaim, RoundSpec,
    SingleFormat, SingleInstance, SingleReduction, SingleSumcheckProof, SumcheckShape,
    VerifierRoundChannel,
};
pub use verifier::SumcheckVerifier;
