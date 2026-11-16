//! A round scheduler that runs a round's small members in parallel.

use jolt_field::JoltField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    MemberFinish, MemberRound, ProveRounds, RoundScheduler, SequentialRounds, SumcheckError,
};
use rayon::prelude::*;

/// A member with more rounds left than this runs alone: its own passes
/// already fill the pool, and two such members side by side would hold their
/// round scratch at once.
const PARALLEL_ROUNDS: usize = 22;

/// Runs a round's members in parallel once every one of them is within
/// [`PARALLEL_ROUNDS`] of its end. Small rounds spend most of their time
/// waiting for the pool to pick up short passes; side by side, a round costs
/// its slowest member instead of the sum of all of them.
pub struct ParallelRounds;

struct Task<'a, F: JoltField> {
    member: &'a mut (dyn ProveRounds<F> + Send),
    message: &'a mut Option<UnivariatePoly<F>>,
    bind: Option<F>,
    round: usize,
    claim: F,
}

impl<F: JoltField> RoundScheduler<F> for ParallelRounds {
    fn batch_prove_round(
        &mut self,
        work: &mut [MemberRound<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        let parallel = work.len() > 1
            && work.iter_mut().all(|item| {
                item.member.num_rounds() - item.local_round <= PARALLEL_ROUNDS
                    && item.member.sendable().is_some()
            });
        if !parallel {
            return SequentialRounds.batch_prove_round(work);
        }
        let mut tasks: Vec<_> = work
            .iter_mut()
            .filter_map(|item| {
                Some(Task {
                    member: item.member.sendable()?,
                    message: &mut item.message,
                    bind: item.bind,
                    round: item.local_round,
                    claim: item.claim,
                })
            })
            .collect();
        let parent = tracing::Span::current();
        tasks.par_iter_mut().with_max_len(1).try_for_each(|task| {
            parent.in_scope(|| {
                *task.message = Some(task.member.prove_round(task.bind, task.round, task.claim)?);
                Ok(())
            })
        })
    }

    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [MemberFinish<'_, F>],
    ) -> Result<(), SumcheckError<F>> {
        SequentialRounds.batch_finish_rounds(finishes)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may panic on failed assertions")]
mod tests {
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread::{self, ThreadId};

    use jolt_field::{Fr, Ring, Zero};

    use super::*;

    struct Member {
        rounds: usize,
        sendable: bool,
        gate: Option<Arc<Barrier>>,
        fail: bool,
        ran_on: Arc<Mutex<Vec<ThreadId>>>,
    }

    impl ProveRounds<Fr> for Member {
        fn sendable(&mut self) -> Option<&mut (dyn ProveRounds<Fr> + Send)> {
            self.sendable.then_some(self)
        }
        fn num_rounds(&self) -> usize {
            self.rounds
        }
        fn prove_round(
            &mut self,
            _bind: Option<Fr>,
            _round: usize,
            claim: Fr,
        ) -> Result<UnivariatePoly<Fr>, SumcheckError<Fr>> {
            if let Some(gate) = &self.gate {
                let _ = gate.wait();
            }
            self.ran_on.lock().unwrap().push(thread::current().id());
            if self.fail {
                return Err(SumcheckError::Compute {
                    backend: "test",
                    reason: "injected".into(),
                });
            }
            Ok(UnivariatePoly::new(vec![claim, Fr::zero()]))
        }
        fn finish_rounds(&mut self, _bind: Fr) -> Result<(), SumcheckError<Fr>> {
            Ok(())
        }
    }

    fn members(rounds: [usize; 2]) -> ([Member; 2], Arc<Mutex<Vec<ThreadId>>>) {
        let ran_on = Arc::new(Mutex::new(Vec::new()));
        let member = |rounds| Member {
            rounds,
            sendable: true,
            gate: None,
            fail: false,
            ran_on: Arc::clone(&ran_on),
        };
        (rounds.map(member), ran_on)
    }

    /// Each member's message is its own claim's constant polynomial.
    fn run(members: &mut [Member]) -> Result<Vec<Option<Fr>>, SumcheckError<Fr>> {
        let mut work: Vec<_> = members
            .iter_mut()
            .enumerate()
            .map(|(index, member)| MemberRound {
                index,
                local_round: 0,
                bind: None,
                claim: Fr::from_u64(index as u64 + 1),
                member,
                message: None,
            })
            .collect();
        ParallelRounds.batch_prove_round(&mut work)?;
        Ok(work
            .iter()
            .map(|item| item.message.as_ref().map(|poly| poly.evaluate(Fr::zero())))
            .collect())
    }

    /// Both members wait on one two-party barrier, so the round returns only
    /// if they ran at the same time.
    #[test]
    fn small_members_run_together_and_keep_their_own_messages() {
        let (mut members, _) = members([3, PARALLEL_ROUNDS]);
        let gate = Arc::new(Barrier::new(2));
        for member in &mut members {
            member.gate = Some(Arc::clone(&gate));
        }
        let messages = run(&mut members).unwrap();
        assert_eq!(messages, [Some(Fr::from_u64(1)), Some(Fr::from_u64(2))]);
    }

    /// The test thread is no pool worker, so only the sequential path can
    /// run a member on it.
    #[test]
    fn a_large_or_unsendable_member_keeps_the_round_on_the_caller() {
        for (rounds, sendable) in [(PARALLEL_ROUNDS + 1, true), (3, false)] {
            let (mut members, ran_on) = members([3, rounds]);
            members[1].sendable = sendable;
            let messages = run(&mut members).unwrap();
            assert_eq!(messages, [Some(Fr::from_u64(1)), Some(Fr::from_u64(2))]);
            let caller = thread::current().id();
            assert_eq!(*ran_on.lock().unwrap(), [caller, caller]);
        }
    }

    #[test]
    fn a_member_error_fails_the_round() {
        let (mut members, _) = members([3, 3]);
        members[1].fail = true;
        assert!(run(&mut members).is_err());
    }
}
