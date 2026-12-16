//! The prove-side sumcheck engine: the batched round loop and the uni-skip
//! first-round prover.
//!
//! [`prove_batch`] is the single batched-sumcheck prover, the mirror of the
//! generated per-stage `verify_clear`/`verify_zk` tails in `jolt-verifier`: it
//! consumes the [`BatchPrelude`] the generated `begin_batch` produced (so the
//! head's Fiat-Shamir sequence is shared code, not convention), delegates each
//! round's member calls to a [`RoundScheduler`] (stock: [`SequentialRounds`]),
//! and records rounds through a [`SumcheckRecorder`] — the clear/ZK seam. Only
//! this engine and the recorder touch the transcript; batch members compute
//! pure field data. Padding and member-claim scales follow [`BatchPrelude`].
//!
//! [`prove_uniskip_clear`] and the `committed` feature's uni-skip prover mirror
//! `jolt-verifier/src/stages/uniskip.rs`'s two verify arms: a univariate-skip
//! round is a genuinely different round type (separate wire proof, single
//! degree-bounded round over a centered integer domain, full — not compressed
//! — coefficients in the clear), so it is not a batch member and does not go
//! through the recorder.

#[cfg(feature = "committed")]
use jolt_crypto::VectorCommitment;
use jolt_field::Field;
#[cfg(feature = "committed")]
use jolt_field::JoltField;
use jolt_poly::{UnivariatePoly, UnivariatePolynomial};
use jolt_transcript::{Encoding, FieldTranscript, PrivateChannel, ProverTranscript};
#[cfg(feature = "committed")]
use rand_core::RngCore;

use crate::batch::{BatchPrelude, PaddingRule};
#[cfg(feature = "committed")]
use crate::committed::CommittedSumcheckBuilder;
use crate::committed::CommittedSumcheckWitness;
use crate::domain::{CenteredIntegerDomain, SumcheckDomain};
use crate::error::SumcheckError;
use crate::pow::grind_round;
use crate::proof::{ClearSumcheckProof, SumcheckProof};
use crate::recorder::SumcheckRecorder;
use crate::round_proof::{excess_degree, RoundMessage};

/// One batch member's prove-side round interface, consumed by
/// [`prove_batch`]'s round loop. Object-safe on purpose: a stage's members are
/// heterogeneous, and the engine takes them as `&mut [&mut dyn ProveRounds<F>]`.
///
/// `round` indices are member-local (`0..num_rounds()`): a member is
/// consulted only during its active window `[offset, offset + rounds)`, and
/// never learns the batch's challenges outside it (its opening point is the
/// length-`rounds` slice of the batch point starting at its offset —
/// the suffix for tail-aligned members, the prefix for head-aligned ones).
///
/// The round API is **fused**: [`prove_round`](Self::prove_round) delivers the
/// previous active round's challenge together with the current round's message
/// request, so a backend can bind and evaluate in a single pass over its
/// tables instead of a bind-write pass followed by an eval-read pass. The
/// engine threads the challenge bookkeeping: `bind` is `None` exactly on the
/// member's first active round, and the final active round's challenge arrives
/// through the terminal [`finish_rounds`](Self::finish_rounds).
///
/// `Err` is the kernel's error. Both [`prove_batch`] and
/// [`prove_single`](crate::prove_single) take any error that embeds
/// [`SumcheckError`], so a kernel can report its own failures; the default is
/// [`SumcheckError`].
pub trait ProveRounds<F: Field, Err = SumcheckError<F>> {
    fn num_rounds(&self) -> usize;

    /// Where the member's next [`prove_round`](Self::prove_round) call spends
    /// its time. Scheduling metadata only: a [`RoundScheduler`] may overlap
    /// accelerator members with host members; the statement, messages, and
    /// transcript do not depend on it.
    fn execution_domain(&self) -> RoundExecutionDomain {
        RoundExecutionDomain::Host
    }

    /// A handle to this member that a scheduler may move to another thread.
    /// Execution domain alone does not make a member transferable.
    fn as_send(&mut self) -> Option<&mut (dyn ProveRounds<F, Err> + Send)> {
        None
    }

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

    /// Bind the member's final active round's challenge. Called once by the
    /// engine after the batch's round loop, for every member that was ever
    /// active; the member is fully bound afterwards.
    fn finish_rounds(&mut self, bind: F) -> Result<(), Err>;
}

/// The resource a member's next round occupies.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum RoundExecutionDomain {
    /// Local host computation, whether sequential or on a thread pool.
    #[default]
    Host,
    /// A compute device; the calling thread mostly waits.
    Accelerator,
}

pub struct MemberRound<'a, F: Field, Err = SumcheckError<F>> {
    pub index: usize,
    pub local_round: usize,
    pub bind: Option<F>,
    pub claim: F,
    pub member: &'a mut dyn ProveRounds<F, Err>,
    pub message: Option<UnivariatePoly<F>>,
}

impl<F: Field, Err> MemberRound<'_, F, Err> {
    /// Borrow just the round invocation and its output slot for another
    /// thread, if the member supplied a transferable handle.
    pub fn sendable(&mut self) -> Option<impl FnOnce() -> Result<(), Err> + Send + '_> {
        let member = self.member.as_send()?;
        let (bind, round, claim) = (self.bind, self.local_round, self.claim);
        let message = &mut self.message;
        Some(move || {
            *message = Some(member.prove_round(bind, round, claim)?);
            Ok(())
        })
    }

    pub fn run(&mut self) -> Result<(), Err> {
        self.message = Some(
            self.member
                .prove_round(self.bind, self.local_round, self.claim)?,
        );
        Ok(())
    }
}

/// One ever-active member and its final bind, for after the round loop.
pub struct MemberFinish<'a, F: Field, Err = SumcheckError<F>> {
    pub bind: F,
    pub member: &'a mut dyn ProveRounds<F, Err>,
}

impl<F: Field, Err> MemberFinish<'_, F, Err> {
    pub fn run(&mut self) -> Result<(), Err> {
        self.member.finish_rounds(self.bind)
    }
}

/// How a batch's rounds visit its members. Order and transport are free;
/// activity, padding, fold, round-sum checks, and transcript stay in
/// [`prove_batch`]. Leaving a handle's message unset is
/// [`SumcheckError::MissingRoundMessage`].
pub trait RoundScheduler<F: Field, Err = SumcheckError<F>> {
    fn batch_prove_round(&mut self, work: &mut [MemberRound<'_, F, Err>]) -> Result<(), Err>;

    fn batch_finish_rounds(&mut self, finishes: &mut [MemberFinish<'_, F, Err>])
        -> Result<(), Err>;
}

/// Declaration-order traversal. Stateless.
#[derive(Clone, Copy, Debug, Default)]
pub struct SequentialRounds;

impl<F: Field, Err> RoundScheduler<F, Err> for SequentialRounds {
    fn batch_prove_round(&mut self, work: &mut [MemberRound<'_, F, Err>]) -> Result<(), Err> {
        for item in work.iter_mut() {
            item.run()?;
        }
        Ok(())
    }

    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [MemberFinish<'_, F, Err>],
    ) -> Result<(), Err> {
        for item in finishes.iter_mut() {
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

/// Trim rounds whose encoding carries the polynomial's degree, keeping at
/// least degree one for the compressed form.
fn trim_round_polynomial<F: Field>(mut coefficients: Vec<F>) -> UnivariatePoly<F> {
    while coefficients.len() > 2 && coefficients.last().is_some_and(|value| *value == F::zero()) {
        let _ = coefficients.pop();
    }
    UnivariatePoly::new(coefficients)
}

/// Prove one batched sumcheck, mirroring the generated verify drivers'
/// structure: per round, combine the active members' round polynomials with
/// their batching coefficients and the padding rule of [`BatchPrelude`], self-check
/// `s(0) + s(1)` against the running claim, record the round through the
/// recorder (clear: compressed append; committed: Pedersen), and stash the
/// squeezed challenge as each active member's pending bind — delivered with
/// its next `prove_round` (the fused contract) or, after the loop, through
/// the terminal `finish_rounds`.
///
/// The caller finishes the proof afterwards — typed output-claim extraction is
/// stage-side, so the stage computes its canonical opening values and calls
/// `recorder.finish` itself.
///
/// Each round is assembled at its degree in `prelude.degrees`, and its proof
/// of work is priced at that degree. Returns
/// [`SumcheckError::ZeroBatchDegree`] if the schedule gives a round degree 0 —
/// a sumcheck round polynomial must have degree at least 1 (the same
/// invariant `SumcheckClaim::new` enforces on the verify side) — and
/// [`SumcheckError::RoundDegreeBoundExceeded`] when a member's polynomial
/// exceeds its round's degree, before that round reaches the transcript.
#[tracing::instrument(
    skip_all,
    name = "prove_batch",
    fields(num_rounds = prelude.max_num_vars(), members = members.len())
)]
pub fn prove_batch<F, R, T, Err>(
    prelude: &BatchPrelude<F>,
    members: &mut [&mut dyn ProveRounds<F, Err>],
    scheduler: &mut dyn RoundScheduler<F, Err>,
    recorder: &mut R,
    transcript: &mut T,
) -> Result<ProvedBatch<F>, Err>
where
    F: Field,
    R: SumcheckRecorder<F>,
    T: FieldTranscript<F> + ProverTranscript,
    Err: From<SumcheckError<F>>,
{
    if members.len() != prelude.members.len() {
        return Err(SumcheckError::BatchMemberCountMismatch {
            expected: prelude.members.len(),
            got: members.len(),
        }
        .into());
    }
    for (index, (member, described)) in members.iter().zip(&prelude.members).enumerate() {
        if member.num_rounds() != described.rounds {
            return Err(SumcheckError::BatchMemberRoundsMismatch {
                member: index,
                expected: described.rounds,
                got: member.num_rounds(),
            }
            .into());
        }
    }
    prelude.validate()?;
    let max_num_vars = prelude.max_num_vars();
    let retains_scheduled_width = recorder.retains_scheduled_width();

    let mut running_claim = prelude.claimed_sum;
    let mut challenges = Vec::with_capacity(max_num_vars);
    // Each active member's not-yet-delivered previous-round challenge: filled
    // when the round challenge is squeezed, consumed by the member's next
    // `prove_round` (or, after the loop, by `finish_rounds`).
    let mut pending_binds: Vec<Option<F>> = vec![None; members.len()];

    let padding_rule = PaddingRule::for_field();
    // `padding` stays one under constant extension, where `native` carries the
    // member's running claim at the padded scale.
    struct MemberClaim<F> {
        native: F,
        padding: F,
    }
    let mut claims: Vec<MemberClaim<F>> = prelude
        .members
        .iter()
        .map(|member| MemberClaim {
            native: padding_rule.pad_input_claim(member.input_claim, max_num_vars - member.rounds),
            padding: F::one(),
        })
        .collect();

    for (round, &degree) in prelude.degrees.degrees().iter().enumerate() {
        let _round_span = tracing::info_span!("sumcheck_round", round).entered();

        let mut batched_coefficients = vec![F::zero(); degree + 1];
        let mut work: Vec<MemberRound<'_, F, Err>> = Vec::with_capacity(members.len());
        for (index, ((member, described), (claim, pending_bind))) in members
            .iter_mut()
            .zip(&prelude.members)
            .zip(claims.iter_mut().zip(pending_binds.iter_mut()))
            .enumerate()
        {
            if !described.is_active(round) {
                match &padding_rule {
                    PaddingRule::ConstantExtension { two_inv } => {
                        claim.native *= *two_inv;
                        if let Some(constant) = batched_coefficients.first_mut() {
                            *constant += described.coefficient * claim.native;
                        }
                    }
                    PaddingRule::ZeroExtension => {
                        let contribution = described.coefficient * claim.padding * claim.native;
                        if let Some(constant) = batched_coefficients.first_mut() {
                            *constant += contribution;
                        }
                        if let Some(linear) = batched_coefficients.get_mut(1) {
                            *linear -= contribution;
                        }
                    }
                }
                continue;
            }
            work.push(MemberRound {
                index,
                local_round: round - described.offset,
                bind: pending_bind.take(),
                claim: claim.native,
                member: &mut **member,
                message: None,
            });
        }
        scheduler.batch_prove_round(&mut work)?;

        for item in &work {
            let poly = item
                .message
                .as_ref()
                .ok_or(SumcheckError::MissingRoundMessage { member: item.index })?;
            if let Some(got) = excess_degree(poly.coefficients(), degree) {
                return Err(SumcheckError::RoundDegreeBoundExceeded {
                    round,
                    member: item.index,
                    got,
                    max: degree,
                }
                .into());
            }
            let out_of_range = || SumcheckError::RoundMemberIndexOutOfRange {
                member: item.index,
                members: prelude.members.len(),
            };
            let described = prelude.members.get(item.index).ok_or_else(out_of_range)?;
            let claim = claims.get(item.index).ok_or_else(out_of_range)?;
            let scale = described.coefficient * claim.padding;
            for (slot, coefficient) in batched_coefficients.iter_mut().zip(poly.coefficients()) {
                *slot += scale * *coefficient;
            }
        }

        let batched_poly = if retains_scheduled_width {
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
            }
            .into());
        }

        let challenge = recorder.absorb_round(&batched_poly, degree, transcript)?;
        running_claim = batched_poly.evaluate(challenge);
        challenges.push(challenge);

        if matches!(padding_rule, PaddingRule::ZeroExtension) {
            for (claim, described) in claims.iter_mut().zip(&prelude.members) {
                if !described.is_active(round) {
                    claim.padding *= F::one() - challenge;
                }
            }
        }
        // Attribution is by member index, not position: a reordering traversal
        // makes declaration-order zip impossible here.
        for item in &work {
            if let Some(poly) = &item.message {
                let out_of_range = || SumcheckError::RoundMemberIndexOutOfRange {
                    member: item.index,
                    members: prelude.members.len(),
                };
                claims.get_mut(item.index).ok_or_else(out_of_range)?.native =
                    poly.evaluate(challenge);
                *pending_binds.get_mut(item.index).ok_or_else(out_of_range)? = Some(challenge);
            }
        }
    }
    let member_claims: Vec<F> = claims
        .into_iter()
        .map(|claim| claim.padding * claim.native)
        .collect();

    let mut finishes: Vec<MemberFinish<'_, F, Err>> = Vec::with_capacity(members.len());
    for (member, bind) in members.iter_mut().zip(pending_binds.iter()) {
        if let Some(bind) = *bind {
            finishes.push(MemberFinish {
                bind,
                member: &mut **member,
            });
        }
    }
    scheduler.batch_finish_rounds(&mut finishes)?;

    Ok(ProvedBatch {
        challenges,
        final_claim: running_claim,
        member_claims,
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
