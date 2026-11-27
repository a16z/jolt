//! Round scheduler tests cover proof bytes under reordering and typed errors
//! for omitted or repeated completions.

#![expect(
    clippy::unwrap_used,
    reason = "tests use unwrap on fallible prove paths under assertion"
)]

use jolt_field::{Fr, One, Ring};
use jolt_poly::UnivariatePoly;
use jolt_transcript::{prover_transcript, Blake2b512, FieldTranscript, ProverState};

use crate::batch::{BatchMember, BatchPrelude};
use crate::error::{RoundTarget, SumcheckError};
use crate::prover::{
    prove_batch, FinishWork, ProveRounds, RoundScheduler, RoundWork, SequentialRounds,
};
use crate::recorder::{ClearSumcheckRecorder, SumcheckRecorder};
use crate::test_schedulers::Completions;
use crate::tests::DenseMember;

type F = Fr;

struct ChaosRounds;

impl RoundScheduler<F> for ChaosRounds {
    fn batch_prove_round(&mut self, work: &mut [RoundWork<'_, F>]) -> Result<(), SumcheckError<F>> {
        work.reverse();
        for item in work.iter_mut() {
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

// Redundant for compilation (lib.rs gates the whole module), but the
// jolt-verifier FS audit parses this file standalone and would otherwise
// enroll the absorb below as a production Fiat-Shamir site.
#[cfg(test)]
fn traversal_fixture() -> (
    DenseMember,
    DenseMember,
    BatchPrelude<F>,
    ProverState<Blake2b512>,
    ClearSumcheckRecorder<F>,
) {
    let sum_long = F::from_u64(4242);
    let sum_short = F::from_u64(99);
    let long = DenseMember::with_sum(3, sum_long, 7);
    let short = DenseMember::with_sum(1, sum_short, 13);

    let mut transcript =
        prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"traversal-seam"), b"");
    let mut recorder = ClearSumcheckRecorder::<F>::new();
    recorder.absorb_input_claims(&[sum_long, sum_short], &mut transcript);
    let coeff_long: F = transcript.challenge().unwrap();
    let coeff_short: F = transcript.challenge().unwrap();
    let prelude = BatchPrelude::new(
        vec![
            BatchMember {
                input_claim: sum_long,
                coefficient: coeff_long,
                rounds: 3,
                offset: 0,
            },
            BatchMember {
                input_claim: sum_short,
                coefficient: coeff_short,
                rounds: 1,
                offset: 2,
            },
        ],
        3,
        1,
    );
    (long, short, prelude, transcript, recorder)
}

#[test]
fn proof_is_invariant_under_a_reordering_traversal() {
    let prove = |chaos: bool| {
        let (mut long, mut short, prelude, mut transcript, mut recorder) = traversal_fixture();
        let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut long, &mut short];
        let mut sequential = SequentialRounds;
        let mut chaotic = ChaosRounds;
        let scheduler: &mut dyn RoundScheduler<F> =
            if chaos { &mut chaotic } else { &mut sequential };
        let proved = prove_batch(
            &prelude,
            &mut members,
            scheduler,
            &mut recorder,
            &mut transcript,
        )
        .unwrap();
        let recorded = recorder
            .finish(&proved.member_claims, &mut transcript)
            .unwrap();
        (
            proved,
            recorded.proof,
            transcript.verifier_message::<[u8; 32]>(),
        )
    };

    let (sequential, sequential_proof, sequential_state) = prove(false);
    let (chaotic, chaotic_proof, chaotic_state) = prove(true);
    assert_eq!(sequential.challenges, chaotic.challenges);
    assert_eq!(sequential.final_claim, chaotic.final_claim);
    assert_eq!(sequential.member_claims, chaotic.member_claims);
    assert_eq!(sequential_proof, chaotic_proof);
    assert_eq!(sequential_state, chaotic_state);
}

fn prove_with(scheduler: &mut Completions) -> SumcheckError<F> {
    let (mut long, mut short, prelude, mut transcript, mut recorder) = traversal_fixture();
    let mut members: Vec<&mut dyn ProveRounds<F>> = vec![&mut long, &mut short];
    prove_batch(
        &prelude,
        &mut members,
        scheduler,
        &mut recorder,
        &mut transcript,
    )
    .unwrap_err()
}

#[test]
fn an_omitted_round_completion_is_reported_against_that_member() {
    let error = prove_with(&mut Completions {
        round: |target| usize::from(target != RoundTarget::Member(1)),
        finish: |_| 1,
    });
    assert!(
        matches!(
            error,
            SumcheckError::MissingRoundMessage {
                target: RoundTarget::Member(1)
            }
        ),
        "expected MissingRoundMessage for member 1, got {error:?}"
    );
}

#[test]
fn missing_round_completion_takes_precedence_over_a_bad_polynomial() {
    struct Incomplete;
    impl RoundScheduler<F> for Incomplete {
        fn batch_prove_round(
            &mut self,
            work: &mut [RoundWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            if let [first, _] = work {
                first.complete(UnivariatePoly::new(vec![F::one(); 3]))
            } else {
                SequentialRounds.batch_prove_round(work)
            }
        }

        fn batch_finish_rounds(
            &mut self,
            work: &mut [FinishWork<'_, F>],
        ) -> Result<(), SumcheckError<F>> {
            SequentialRounds.batch_finish_rounds(work)
        }
    }

    let (mut long, mut short, prelude, mut transcript, mut recorder) = traversal_fixture();
    let error = prove_batch(
        &prelude,
        &mut [&mut long, &mut short],
        &mut Incomplete,
        &mut recorder,
        &mut transcript,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        SumcheckError::MissingRoundMessage {
            target: RoundTarget::Member(1)
        }
    ));
}

#[test]
fn an_omitted_finish_completion_is_reported_against_that_member() {
    let error = prove_with(&mut Completions {
        round: |_| 1,
        finish: |target| usize::from(target != RoundTarget::Member(0)),
    });
    assert!(
        matches!(
            error,
            SumcheckError::MissingFinishCompletion {
                target: RoundTarget::Member(0)
            }
        ),
        "expected MissingFinishCompletion for member 0, got {error:?}"
    );
}

#[test]
fn a_duplicate_round_completion_is_rejected() {
    let error = prove_with(&mut Completions {
        round: |target| {
            if target == RoundTarget::Member(0) {
                2
            } else {
                1
            }
        },
        finish: |_| 1,
    });
    assert!(
        matches!(
            error,
            SumcheckError::DuplicateRoundCompletion {
                target: RoundTarget::Member(0)
            }
        ),
        "expected DuplicateRoundCompletion for member 0, got {error:?}"
    );
}

#[test]
fn a_duplicate_finish_completion_is_rejected() {
    let error = prove_with(&mut Completions {
        round: |_| 1,
        finish: |target| {
            if target == RoundTarget::Member(1) {
                2
            } else {
                1
            }
        },
    });
    assert!(
        matches!(
            error,
            SumcheckError::DuplicateFinishCompletion {
                target: RoundTarget::Member(1)
            }
        ),
        "expected DuplicateFinishCompletion for member 1, got {error:?}"
    );
}
