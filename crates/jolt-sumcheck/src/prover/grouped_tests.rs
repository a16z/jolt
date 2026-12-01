use super::{
    prove_batch, prove_batch_with_groups, FinishWork, GroupMemberInput, GroupedRounds, ProveRounds,
    ProvedBatch, RoundGroup, RoundGroupKey, RoundGroupMember, RoundLabels, RoundMember,
    RoundScheduler, RoundTarget, RoundWork, SequentialRounds,
};
use crate::test_schedulers::Completions;
use crate::{BatchMember, BatchPrelude, ClearSumcheckRecorder, SumcheckError, SumcheckRecorder};
use jolt_field::{Field, One, Prime64Offset59, Ring, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_transcript::{
    protocol_tag, prover_transcript, Blake2b512, ChallengeCodec, Encoding, FieldTranscript,
    ProverState, ProverTranscript, Script, ScriptedTranscript,
};
use std::error::Error as StdError;
use std::sync::{Arc, Mutex};
use thiserror::Error;

struct FixedChallenge<F>(F);
impl<F: Copy> Script<F> for FixedChallenge<F> {
    const UNPRICED: bool = true;
    fn draw(&mut self, challenges: &mut [F]) {
        challenges.fill(self.0);
    }
}
fn fixed_transcript<F: Field + Encoding + ChallengeCodec>(
    challenge: F,
) -> ScriptedTranscript<ProverState<Blake2b512>, F, FixedChallenge<F>> {
    ScriptedTranscript::scripted_by(
        prover_transcript::<Blake2b512>(&protocol_tag(b"grouped-rounds"), b""),
        FixedChallenge(challenge),
    )
}

/// Registers every owner and member without labels.
fn prove_registered<F, K, G, R, T>(
    prelude: &BatchPrelude<F>,
    kernels: &mut [K],
    owners: &mut [G],
    scheduler: &mut dyn RoundScheduler<F>,
    recorder: &mut R,
    transcript: &mut T,
) -> Result<ProvedBatch<F>, SumcheckError<F>>
where
    F: Field,
    K: ProveRounds<F>,
    G: GroupedRounds<F>,
    R: SumcheckRecorder<F>,
    T: FieldTranscript<F> + ProverTranscript,
{
    let mut members: Vec<RoundMember<'_, F>> = kernels
        .iter_mut()
        .map(|kernel| RoundMember {
            rounds: kernel,
            labels: RoundLabels::NONE,
        })
        .collect();
    let mut groups: Vec<RoundGroup<'_, F>> = owners
        .iter_mut()
        .map(|owner| RoundGroup {
            rounds: owner,
            labels: RoundLabels::NONE,
        })
        .collect();
    prove_batch_with_groups(
        prelude,
        &mut members,
        &mut groups,
        scheduler,
        recorder,
        transcript,
    )
}

struct AffineGroup<F> {
    key: RoundGroupKey,
    configurations: usize,
    state: Option<AffineConfiguration<F>>,
    plan: Option<Arc<FaultPlan>>,
}
struct AffineConfiguration<F> {
    coefficients: [F; 2],
    final_bind: Option<F>,
}
impl<F: Field> AffineGroup<F> {
    fn new(plan: Option<Arc<FaultPlan>>) -> Self {
        Self {
            key: RoundGroupKey::default(),
            configurations: 0,
            state: None,
            plan,
        }
    }
    fn visit(&self, hook: Hook) -> Result<(), SumcheckError<F>> {
        self.plan.as_ref().map_or(Ok(()), |plan| plan.visit(hook))
    }
}
impl<F: Field> GroupedRounds<F> for AffineGroup<F> {
    fn key(&self) -> &RoundGroupKey {
        &self.key
    }
    fn configure(&mut self, members: &[GroupMemberInput<F>]) -> Result<(), SumcheckError<F>> {
        self.configurations += 1;
        self.visit(Hook::GroupConfigure)?;
        assert!(self.state.is_none());
        assert_eq!(members.len(), 2);
        let mut coefficients = [F::zero(); 2];
        for member in members {
            coefficients[member.slot] = member.coefficient;
            let (a, b) = affine::<F>(member.slot);
            assert_eq!(member.input_claim, a + a + b);
        }
        self.state = Some(AffineConfiguration {
            coefficients,
            final_bind: None,
        });
        Ok(())
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        labels::check_span("g::group_round");
        self.visit(Hook::GroupRound)?;
        assert_eq!(bind, None);
        assert_eq!(round, 0);
        let state = self.state.as_ref().unwrap();
        let (a, b) = state.coefficients.iter().enumerate().fold(
            (F::zero(), F::zero()),
            |(a, b), (slot, coefficient)| {
                let (member_a, member_b) = affine::<F>(slot);
                (a + *coefficient * member_a, b + *coefficient * member_b)
            },
        );
        assert_eq!(previous_claim, a + a + b);
        Ok(UnivariatePoly::new(vec![a, b]))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        labels::check_span("g::group_finish");
        self.visit(Hook::GroupFinish)?;
        self.state.as_mut().unwrap().final_bind = Some(bind);
        Ok(())
    }
    fn final_native_claim(&self, slot: usize) -> Result<F, SumcheckError<F>> {
        self.visit(Hook::GroupFinalClaim)?;
        let bind = self.state.as_ref().unwrap().final_bind.unwrap();
        let (a, b) = affine::<F>(slot);
        Ok(a + b * bind)
    }
}

fn affine<F: Field>(slot: usize) -> (F, F) {
    (F::from_u64(3 + 2 * slot as u64), F::from_u64(5))
}

struct AffineMember<F: Field> {
    key: Option<RoundGroupKey>,
    slot: usize,
    individual_calls: usize,
    accepted_rounds: usize,
    final_bind: Option<F>,
}
impl<F: Field> ProveRounds<F> for AffineMember<F> {
    fn num_rounds(&self) -> usize {
        1
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        labels::check_member_span(self.slot, "prove");
        assert_eq!(bind, None);
        assert_eq!(round, 0);
        self.individual_calls += 1;
        let (a, b) = affine::<F>(self.slot);
        let scale = previous_claim * (a + a + b).inverse().unwrap();
        Ok(UnivariatePoly::new(vec![scale * a, scale * b]))
    }
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        labels::check_member_span(self.slot, "finish");
        self.final_bind = Some(bind);
        Ok(())
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.key.as_ref().map(|key| RoundGroupMember {
            key: key.clone(),
            slot: self.slot,
        })
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F>,
        round: usize,
    ) -> Result<(), SumcheckError<F>> {
        labels::check_member_span(self.slot, "prove");
        assert_eq!(bind, None);
        assert_eq!(round, 0);
        self.accepted_rounds += 1;
        Ok(())
    }
    fn accept_group_finish(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        labels::check_member_span(self.slot, "finish");
        self.final_bind = Some(bind);
        Ok(())
    }
}

/// Slots 0 and 1 advertise `owner`. Slot 2 stays individual.
fn affine_members<F: Field>(owner: &AffineGroup<F>) -> Vec<AffineMember<F>> {
    (0..3)
        .map(|slot| AffineMember {
            key: (slot < 2).then(|| owner.key.clone()),
            slot,
            individual_calls: 0,
            accepted_rounds: 0,
            final_bind: None,
        })
        .collect()
}

fn fixture<F: Field>() -> (AffineGroup<F>, Vec<AffineMember<F>>) {
    let owner = AffineGroup::new(None);
    let members = affine_members(&owner);
    (owner, members)
}

fn affine_prelude<F: Field>(
    offsets: [usize; 3],
    coefficients: [F; 3],
    max_num_vars: usize,
) -> BatchPrelude<F> {
    BatchPrelude::new(
        offsets
            .into_iter()
            .zip(coefficients)
            .enumerate()
            .map(|(slot, (offset, coefficient))| {
                let (a, b) = affine::<F>(slot);
                BatchMember {
                    input_claim: a + a + b,
                    coefficient,
                    rounds: 1,
                    offset,
                }
            })
            .collect(),
        max_num_vars,
        1,
    )
}

fn prove_fixture<F: Field + Encoding + ChallengeCodec + 'static>(
    offsets: [usize; 3],
    challenge: F,
) {
    prove_fixture_with_coefficients(offsets, challenge, [F::one(), F::zero(), F::one()]);
}

/// Checks every member claim against `P_slot(challenge)` times the
/// verifier-side output scale, and the final claim against their
/// coefficient-weighted sum.
fn prove_fixture_with_coefficients<F: Field + Encoding + ChallengeCodec + 'static>(
    offsets: [usize; 3],
    challenge: F,
    coefficients: [F; 3],
) {
    let (owner, mut kernels) = fixture::<F>();
    let mut owners = [owner];
    let prelude = affine_prelude(offsets, coefficients, 3);
    let proved = prove_registered(
        &prelude,
        &mut kernels,
        &mut owners,
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(challenge),
    )
    .unwrap();
    for (slot, kernel) in kernels.iter().enumerate() {
        let (a, b) = affine::<F>(slot);
        assert_eq!(
            proved.member_claims[slot],
            prelude
                .member_output_scale(slot, &proved.challenges)
                .unwrap()
                * (a + b * challenge)
        );
        assert_eq!(kernel.final_bind, Some(challenge));
        let grouped = slot < 2;
        assert_eq!(kernel.accepted_rounds, usize::from(grouped));
        assert_eq!(kernel.individual_calls, usize::from(!grouped));
    }
    let expected: F = prelude
        .members
        .iter()
        .zip(&proved.member_claims)
        .map(|(member, claim)| member.coefficient * *claim)
        .sum();
    assert_eq!(proved.final_claim, expected);
    let [owner] = owners;
    assert_eq!(owner.configurations, 1);
    assert_eq!(owner.state.unwrap().final_bind, Some(challenge));
}

#[test]
fn grouped_claims_preserve_zero_coefficients_and_both_padding_rules() {
    prove_fixture::<Prime64Offset59>([1, 1, 0], Prime64Offset59::from_u64(7));
    prove_fixture::<F128>([1, 1, 0], F128::from_raw(7));
    prove_fixture::<F128>([1, 1, 0], F128::one());
}

#[test]
fn group_round_sum_is_checked_even_when_padding_is_zero() {
    type F = F128;

    struct WrongGroupSum;
    impl RoundScheduler<F> for WrongGroupSum {
        fn batch_prove_round(
            &mut self,
            work: &mut [RoundWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            for item in work {
                match item.target() {
                    RoundTarget::Group(_) => {
                        item.complete(UnivariatePoly::new(vec![F::zero(), F::zero()]))?;
                    }
                    RoundTarget::Member(_) => item.run()?,
                }
            }
            Ok(())
        }

        fn batch_finish_rounds(
            &mut self,
            work: &mut [FinishWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            SequentialRounds.batch_finish_rounds(work)
        }
    }

    let (owner, mut kernels) = fixture::<F>();
    let prelude = affine_prelude([1, 1, 0], [F::one(), F::zero(), F::one()], 3);
    // Zero extension multiplies the group's contribution by 1 - r on the
    // inactive prefix. With r = 1, only the native sum check sees the error.
    let mut transcript = fixed_transcript(F::one());
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    let error = prove_registered(
        &prelude,
        &mut kernels,
        &mut [owner],
        &mut WrongGroupSum,
        &mut recorder,
        &mut transcript,
    )
    .unwrap_err();
    assert!(
        matches!(
            error,
            SumcheckError::RoundCheckFailed {
                round: 1,
                expected,
                actual,
            } if expected == F::from_u64(5) && actual == F::zero()
        ),
        "{error:?}"
    );
    let recorded = recorder.finish(&[], &mut transcript).unwrap();
    assert_eq!(recorded.proof.round_polynomials.len(), 1);
}

#[test]
fn grouped_zero_input_claim_does_not_determine_polynomial_scale() {
    type F = Prime64Offset59;
    // 15 * (2 * 3 + 5) - 11 * (2 * 5 + 5) = 0,
    // while the weighted polynomial is -10 + 20X.
    prove_fixture_with_coefficients::<F>(
        [1, 1, 0],
        F::from_u64(7),
        [F::from_u64(15), -F::from_u64(11), F::one()],
    );
    prove_fixture_with_coefficients::<F>([1, 1, 0], F::from_u64(7), [F::zero(); 3]);
    prove_fixture_with_coefficients::<F128>([1, 1, 0], F128::from_raw(7), [F128::zero(); 3]);
}

#[test]
fn round_group_keys_are_fresh_per_default_and_shared_by_clones() {
    let key = RoundGroupKey::default();
    let clone = key.clone();
    assert!(key == clone);
    assert!(key != RoundGroupKey::default());
    assert!(RoundGroupKey::default() != RoundGroupKey::default());
}

/// The engine error for `kernels` and `owners`, which must leave every
/// owner unconfigured and every member untouched.
fn rejected<F: Field + Encoding + ChallengeCodec + 'static>(
    prelude: &BatchPrelude<F>,
    kernels: &mut [AffineMember<F>],
    owners: &mut [AffineGroup<F>],
) -> SumcheckError<F> {
    let error = prove_registered(
        prelude,
        kernels,
        owners,
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(F::from_u64(7)),
    )
    .unwrap_err();
    for owner in owners.iter() {
        assert_eq!(owner.configurations, 0, "{error:?}");
        assert!(owner.state.is_none(), "{error:?}");
    }
    for kernel in kernels.iter() {
        assert_eq!(kernel.individual_calls, 0, "{error:?}");
        assert_eq!(kernel.accepted_rounds, 0, "{error:?}");
    }
    error
}

#[test]
fn advertised_groups_require_exactly_one_registered_owner() {
    type F = Prime64Offset59;
    let prelude = affine_prelude([0; 3], [F::one(); 3], 1);

    let (_, mut kernels) = fixture::<F>();
    let error = rejected(&prelude, &mut kernels, &mut []);
    assert!(
        matches!(error, SumcheckError::MissingRoundGroupOwner { member: 0 }),
        "{error:?}"
    );

    // The ungrouped wrapper registers no owners.
    let (_, mut kernels) = fixture::<F>();
    let mut members: Vec<&mut dyn ProveRounds<F>> = kernels
        .iter_mut()
        .map(|kernel| kernel as &mut dyn ProveRounds<F>)
        .collect();
    let error = prove_batch(
        &prelude,
        &mut members,
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(F::from_u64(7)),
    )
    .unwrap_err();
    assert!(
        matches!(error, SumcheckError::MissingRoundGroupOwner { member: 0 }),
        "{error:?}"
    );

    // A clone of the key is the same owner identity.
    let (owner, mut kernels) = fixture::<F>();
    let twin = AffineGroup {
        key: owner.key.clone(),
        ..AffineGroup::new(None)
    };
    let error = rejected(&prelude, &mut kernels, &mut [owner, twin]);
    assert!(
        matches!(
            error,
            SumcheckError::DuplicateRoundGroupOwner {
                first: 0,
                duplicate: 1
            }
        ),
        "{error:?}"
    );

    let (owner, mut kernels) = fixture::<F>();
    let error = rejected(&prelude, &mut kernels, &mut [owner, AffineGroup::new(None)]);
    assert!(
        matches!(error, SumcheckError::UnusedRoundGroupOwner { group: 1 }),
        "{error:?}"
    );
}

#[test]
fn every_registration_is_validated_before_any_owner_is_configured() {
    type F = Prime64Offset59;
    // Owner 0 is valid and registered first. Owner 1's members are declared
    // after owner 0's and carry the defect.
    let owners = || [AffineGroup::<F>::new(None), AffineGroup::new(None)];
    let members = |owners: &[AffineGroup<F>; 2]| -> Vec<AffineMember<F>> {
        owners
            .iter()
            .flat_map(|owner| affine_members(owner).into_iter().take(2))
            .collect()
    };
    let descriptors = |offsets: &[usize]| -> Vec<BatchMember<F>> {
        offsets
            .iter()
            .enumerate()
            .map(|(index, &offset)| {
                let (a, b) = affine::<F>(index % 2);
                BatchMember {
                    input_claim: a + a + b,
                    coefficient: F::one(),
                    rounds: 1,
                    offset,
                }
            })
            .collect()
    };

    let mut registered = owners();
    let mut kernels = members(&registered);
    let prelude = BatchPrelude::new(descriptors(&[0, 0, 0, 1]), 2, 1);
    let error = rejected(&prelude, &mut kernels, &mut registered);
    assert!(
        matches!(
            error,
            SumcheckError::RoundGroupWindowMismatch {
                first: 2,
                member: 3
            }
        ),
        "{error:?}"
    );

    let mut registered = owners();
    let mut kernels = members(&registered);
    kernels[3].slot = 0;
    let prelude = BatchPrelude::new(descriptors(&[0; 4]), 2, 1);
    let error = rejected(&prelude, &mut kernels, &mut registered);
    assert!(
        matches!(
            error,
            SumcheckError::DuplicateRoundGroupSlot { group: 2, slot: 0 }
        ),
        "{error:?}"
    );

    let mut registered = owners();
    let mut kernels = members(&registered);
    kernels.truncate(2);
    let prelude = BatchPrelude::new(descriptors(&[0; 2]), 2, 1);
    let error = rejected(&prelude, &mut kernels, &mut registered);
    assert!(
        matches!(error, SumcheckError::UnusedRoundGroupOwner { group: 1 }),
        "{error:?}"
    );
}

#[test]
fn independent_keys_never_merge() {
    type F = Prime64Offset59;
    let challenge = F::from_u64(7);
    let mut owners: [AffineGroup<F>; 2] = [AffineGroup::new(None), AffineGroup::new(None)];
    // Members 0 and 1 advertise the first owner. Members 2 and 3 advertise the second.
    // Both owners use slots 0 and 1. Merging their members would repeat a slot.
    let mut kernels: Vec<AffineMember<F>> = owners
        .iter()
        .flat_map(|owner| affine_members(owner).into_iter().take(2))
        .collect();
    let prelude = BatchPrelude::new(
        kernels
            .iter()
            .zip(1u64..)
            .map(|(kernel, coefficient)| {
                let (a, b) = affine::<F>(kernel.slot);
                BatchMember {
                    input_claim: a + a + b,
                    coefficient: F::from_u64(coefficient),
                    rounds: 1,
                    offset: 0,
                }
            })
            .collect(),
        1,
        1,
    );
    let proved = prove_registered(
        &prelude,
        &mut kernels,
        &mut owners,
        &mut SequentialRounds,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(challenge),
    )
    .unwrap();
    for (claim, kernel) in proved.member_claims.iter().zip(&kernels) {
        let (a, b) = affine::<F>(kernel.slot);
        assert_eq!(*claim, a + b * challenge);
        assert_eq!(kernel.accepted_rounds, 1);
        assert_eq!(kernel.individual_calls, 0);
    }
    for owner in &owners {
        assert_eq!(owner.configurations, 1);
        assert_eq!(owner.state.as_ref().unwrap().final_bind, Some(challenge));
    }
}

struct Reverse;
impl<F: Field> RoundScheduler<F> for Reverse {
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>> {
        for item in work.iter_mut().rev() {
            item.run()?;
        }
        Ok(())
    }
    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [FinishWork<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        for item in finishes.iter_mut().rev() {
            item.run()?;
        }
        Ok(())
    }
}

#[test]
fn reordering_groups_and_members_leaves_the_proof_unchanged() {
    type F = Prime64Offset59;
    let challenge = F::from_u64(7);
    let prove = |scheduler: &mut dyn RoundScheduler<F>| {
        let (owner, mut kernels) = fixture::<F>();
        let prelude = affine_prelude([0; 3], [2, 3, 5].map(F::from_u64), 1);
        let mut transcript = fixed_transcript(challenge);
        let mut recorder = ClearSumcheckRecorder::<F>::new();
        let proved = prove_registered(
            &prelude,
            &mut kernels,
            &mut [owner],
            scheduler,
            &mut recorder,
            &mut transcript,
        )
        .unwrap();
        let recorded = recorder
            .finish(&proved.member_claims, &mut transcript)
            .unwrap();
        (proved, recorded.proof)
    };
    let (sequential, sequential_proof) = prove(&mut SequentialRounds);
    let (reversed, reversed_proof) = prove(&mut Reverse);
    assert_eq!(sequential, reversed);
    assert_eq!(sequential_proof, reversed_proof);
    let ProvedBatch { member_claims, .. } = reversed;
    for (slot, claim) in member_claims.into_iter().enumerate() {
        let (a, b) = affine::<F>(slot);
        assert_eq!(claim, a + b * challenge);
    }
}

/// The engine's error and the members' acknowledgement state afterwards.
fn prove_grouped_with(
    scheduler: &mut Completions,
) -> (
    SumcheckError<Prime64Offset59>,
    Vec<AffineMember<Prime64Offset59>>,
) {
    type F = Prime64Offset59;
    let (owner, mut kernels) = fixture::<F>();
    let prelude = affine_prelude([0; 3], [F::one(); 3], 1);
    let error = prove_registered(
        &prelude,
        &mut kernels,
        &mut [owner],
        scheduler,
        &mut ClearSumcheckRecorder::<F>::new(),
        &mut fixed_transcript(F::from_u64(7)),
    )
    .unwrap_err();
    (error, kernels)
}

#[test]
fn group_completions_are_checked_before_their_results_are_used() {
    let group = RoundTarget::Group(0);
    let (error, kernels) = prove_grouped_with(&mut Completions {
        round: |target| usize::from(target != RoundTarget::Group(0)),
        finish: |_| 1,
    });
    assert!(
        matches!(error, SumcheckError::MissingRoundMessage { target } if target == group),
        "{error:?}"
    );
    for kernel in &kernels {
        assert_eq!(kernel.accepted_rounds, 0);
    }

    let (error, kernels) = prove_grouped_with(&mut Completions {
        round: |_| 1,
        finish: |target| usize::from(target != RoundTarget::Group(0)),
    });
    assert!(
        matches!(error, SumcheckError::MissingFinishCompletion { target } if target == group),
        "{error:?}"
    );
    // Grouped members (slots 0 and 1) receive their final bind only through
    // `accept_group_finish`.
    for kernel in &kernels[..2] {
        assert_eq!(kernel.accepted_rounds, 1);
        assert_eq!(kernel.final_bind, None);
    }

    let (error, _) = prove_grouped_with(&mut Completions {
        round: |target| {
            if target == RoundTarget::Group(0) {
                2
            } else {
                1
            }
        },
        finish: |_| 1,
    });
    assert!(
        matches!(error, SumcheckError::DuplicateRoundCompletion { target } if target == group),
        "{error:?}"
    );

    let (error, _) = prove_grouped_with(&mut Completions {
        round: |_| 1,
        finish: |target| {
            if target == RoundTarget::Group(0) {
                2
            } else {
                1
            }
        },
    });
    assert!(
        matches!(error, SumcheckError::DuplicateFinishCompletion { target } if target == group),
        "{error:?}"
    );
}

/// A zero-round member whose round hooks always fail.
struct ZeroRounds(Option<RoundGroupKey>);
impl<F: Field> ProveRounds<F> for ZeroRounds {
    fn num_rounds(&self) -> usize {
        0
    }
    fn prove_round(
        &mut self,
        _bind: Option<F>,
        _round: usize,
        _claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "zero-round hook",
        })
    }
    fn finish_rounds(&mut self, _bind: F) -> Result<(), SumcheckError<F>> {
        Err(SumcheckError::MissingEvaluationSource {
            kind: "zero-round hook",
        })
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.0.as_ref().map(|key| RoundGroupMember {
            key: key.clone(),
            slot: 0,
        })
    }
}

fn zero_round_prelude<F: Field>(input_claim: F) -> BatchPrelude<F> {
    BatchPrelude::new(
        vec![BatchMember {
            input_claim,
            coefficient: F::one(),
            rounds: 0,
            offset: 1,
        }],
        2,
        1,
    )
}

#[test]
fn ungrouped_zero_round_members_keep_native_claims_without_hooks() {
    fn check<F: Field + Encoding + ChallengeCodec + 'static>(challenge: F) {
        let input_claim = F::from_u64(11);
        let prelude = zero_round_prelude(input_claim);
        let proved = prove_batch(
            &prelude,
            &mut [&mut ZeroRounds(None)],
            &mut SequentialRounds,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut fixed_transcript(challenge),
        )
        .unwrap();
        let scale = prelude.member_output_scale(0, &proved.challenges).unwrap();
        assert_eq!(proved.member_claims, vec![scale * input_claim]);
    }
    check(Prime64Offset59::from_u64(7));
    check(F128::from_raw(7));
}

#[test]
fn zero_round_group_members_are_rejected_before_configuration() {
    fn check<F: Field + Encoding + ChallengeCodec + 'static>() {
        let mut owner = AffineGroup::<F>::new(None);
        let error = prove_registered(
            &zero_round_prelude(F::from_u64(11)),
            &mut [ZeroRounds(Some(owner.key.clone()))],
            std::slice::from_mut(&mut owner),
            &mut SequentialRounds,
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut fixed_transcript(F::from_u64(7)),
        )
        .unwrap_err();
        assert!(
            matches!(error, SumcheckError::RoundGroupZeroRounds { member: 0 }),
            "{error:?}"
        );
        assert_eq!(owner.configurations, 0);
    }
    check::<Prime64Offset59>();
    check::<F128>();
}

#[derive(Debug, Error)]
#[error("test backend fault {code}")]
struct TestBackendError {
    code: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hook {
    MemberRound,
    MemberFinish,
    GroupConfigure,
    GroupRound,
    GroupFinish,
    GroupFinalClaim,
    SchedulerRound,
    SchedulerFinish,
}

struct FaultPlan {
    hook: Hook,
    code: u32,
    reached: Mutex<Vec<Hook>>,
}
impl FaultPlan {
    fn visit<F: Field>(&self, hook: Hook) -> Result<(), SumcheckError<F>> {
        self.reached.lock().unwrap().push(hook);
        if hook == self.hook {
            return Err(SumcheckError::backend(TestBackendError { code: self.code }));
        }
        Ok(())
    }
}

struct FaultingMember<F: Field> {
    inner: AffineMember<F>,
    plan: Arc<FaultPlan>,
}
impl<F: Field> ProveRounds<F> for FaultingMember<F> {
    fn num_rounds(&self) -> usize {
        self.inner.num_rounds()
    }
    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        self.plan.visit(Hook::MemberRound)?;
        self.inner.prove_round(bind, round, previous_claim)
    }
    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.plan.visit(Hook::MemberFinish)?;
        self.inner.finish_rounds(bind)
    }
    fn round_group(&self) -> Option<RoundGroupMember> {
        self.inner.round_group()
    }
    fn accept_group_round(
        &mut self,
        bind: Option<F>,
        round: usize,
    ) -> Result<(), SumcheckError<F>> {
        self.inner.accept_group_round(bind, round)
    }
    fn accept_group_finish(&mut self, bind: F) -> Result<(), SumcheckError<F>> {
        self.inner.accept_group_finish(bind)
    }
}

struct FaultingScheduler(Arc<FaultPlan>);
impl<F: Field> RoundScheduler<F> for FaultingScheduler {
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>> {
        self.0.visit(Hook::SchedulerRound)?;
        SequentialRounds.batch_prove_round(work)
    }
    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [FinishWork<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        self.0.visit(Hook::SchedulerFinish)?;
        SequentialRounds.batch_finish_rounds(finishes)
    }
}

#[test]
fn backend_faults_keep_their_typed_source_at_every_hook() {
    type F = Prime64Offset59;
    for (hook, code) in [
        (Hook::MemberRound, 11),
        (Hook::MemberFinish, 12),
        (Hook::GroupConfigure, 13),
        (Hook::GroupRound, 14),
        (Hook::GroupFinish, 15),
        (Hook::GroupFinalClaim, 16),
        (Hook::SchedulerRound, 17),
        (Hook::SchedulerFinish, 18),
    ] {
        let plan = Arc::new(FaultPlan {
            hook,
            code,
            reached: Mutex::new(Vec::new()),
        });
        let owner = AffineGroup::<F>::new(Some(Arc::clone(&plan)));
        let mut kernels: Vec<FaultingMember<F>> = affine_members(&owner)
            .into_iter()
            .map(|inner| FaultingMember {
                inner,
                plan: Arc::clone(&plan),
            })
            .collect();
        let prelude = BatchPrelude::new(
            (0..3)
                .map(|slot| {
                    let (a, b) = affine::<F>(slot);
                    BatchMember {
                        input_claim: a + a + b,
                        coefficient: F::one(),
                        rounds: 1,
                        offset: 0,
                    }
                })
                .collect(),
            1,
            1,
        );
        let error = prove_registered(
            &prelude,
            &mut kernels,
            &mut [owner],
            &mut FaultingScheduler(Arc::clone(&plan)),
            &mut ClearSumcheckRecorder::<F>::new(),
            &mut fixed_transcript(F::from_u64(7)),
        )
        .unwrap_err();
        assert!(
            matches!(error, SumcheckError::Backend { .. }),
            "{hook:?}: {error:?}"
        );
        assert_eq!(
            error
                .source()
                .and_then(|source| source.downcast_ref::<TestBackendError>())
                .map(|fault| fault.code),
            Some(code),
            "{hook:?}: {error:?}"
        );
        assert_eq!(
            plan.reached.lock().unwrap().last(),
            Some(&hook),
            "{hook:?} must be the last hook reached"
        );
    }
}

mod labels;
mod multiround;
