//! One worker runs admitted Metal members while the caller runs the others.
//! RAM members remain on the caller in declaration order. In particular, their
//! address-table copies cannot overlap each other. All messages are joined
//! before the sumcheck engine touches its transcript.
//!
//! The worker's members do their host work on a pool of their own. From a
//! thread outside the caller's pool, each of their parallel steps, however
//! short, is queued behind that pool's running tasks: while a caller member
//! keeps every worker busy for a whole round, the step waits for the round
//! to end and the device waits with it. A third of the cores is enough for
//! what these members do between dispatches;
//! `JOLT_METAL_OVERLAP_THREADS` overrides the width, and zero keeps their
//! host work on the caller's pool.
//! This preserves RAM's single-copy scheduling assumption, but does not extend
//! the optimized backend's partial memory reservation to Metal allocations.
use std::thread::Builder;

use jolt_akita::AkitaField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    MemberFinish, MemberRound, ProveRounds, RoundScheduler, SequentialRounds, SumcheckError,
};
#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::{BuildRoundScheduler, ProofSession};

#[derive(Default)]
pub(super) struct HostOverlap {
    #[cfg(feature = "parallel")]
    pool: Option<ThreadPool>,
}

impl HostOverlap {
    /// A scheduler whose worker has its host pool.
    fn with_pool() -> Self {
        #[cfg(feature = "parallel")]
        {
            let threads = std::env::var("JOLT_METAL_OVERLAP_THREADS")
                .ok()
                .and_then(|value| value.parse::<usize>().ok())
                .unwrap_or_else(|| rayon::current_num_threads().div_ceil(3));
            let pool = (threads > 0)
                .then(|| {
                    ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .thread_name(|index| format!("jolt-metal-overlap-{index}"))
                        .build()
                        .ok()
                })
                .flatten();
            Self { pool }
        }
        #[cfg(not(feature = "parallel"))]
        Self::default()
    }
}

struct WorkerRound<'a> {
    member: &'a mut (dyn ProveRounds<AkitaField> + Send),
    message: &'a mut Option<UnivariatePoly<AkitaField>>,
    bind: Option<AkitaField>,
    round: usize,
    claim: AkitaField,
}

impl BuildRoundScheduler<AkitaField> for HostOverlap {
    fn build(&self, _session: &mut ProofSession) -> Box<dyn RoundScheduler<AkitaField>> {
        Box::new(Self::with_pool())
    }
}

fn failure(reason: impl Into<String>) -> SumcheckError<AkitaField> {
    SumcheckError::Compute {
        backend: "Metal host overlap",
        reason: reason.into(),
    }
}

impl RoundScheduler<AkitaField> for HostOverlap {
    fn batch_prove_round(
        &mut self,
        work: &mut [MemberRound<'_, AkitaField>],
    ) -> Result<(), SumcheckError<AkitaField>> {
        // A caller on a single Rayon worker must not block that worker while
        // the spawned thread tries to enter the same pool.
        #[cfg(feature = "parallel")]
        if rayon::current_thread_index().is_some() && rayon::current_num_threads() == 1 {
            return SequentialRounds.batch_prove_round(work);
        }
        let admitted: Vec<_> = work
            .iter_mut()
            .map(|item| item.member.concurrent().is_some())
            .collect();
        if admitted.iter().all(|&value| value) || admitted.iter().all(|&value| !value) {
            return SequentialRounds.batch_prove_round(work);
        }
        let parent = tracing::Span::current();
        std::thread::scope(|scope| {
            let mut worker_work = Vec::new();
            let mut caller_work = Vec::new();
            for (item, admitted) in work.iter_mut().zip(admitted) {
                if !admitted {
                    caller_work.push(item);
                    continue;
                }
                let member = item
                    .member
                    .concurrent()
                    .ok_or_else(|| failure("member changed its admission"))?;
                worker_work.push(WorkerRound {
                    member,
                    message: &mut item.message,
                    bind: item.bind,
                    round: item.local_round,
                    claim: item.claim,
                });
            }
            let rounds = move || {
                parent.in_scope(|| {
                    for item in worker_work {
                        *item.message =
                            Some(item.member.prove_round(item.bind, item.round, item.claim)?);
                    }
                    Ok(())
                })
            };
            #[cfg(feature = "parallel")]
            let pool = self.pool.as_ref();
            let worker = Builder::new()
                .name("jolt-metal-overlap".into())
                .spawn_scoped(scope, move || {
                    #[cfg(feature = "parallel")]
                    if let Some(pool) = pool {
                        return pool.install(rounds);
                    }
                    rounds()
                })
                .map_err(|error| failure(error.to_string()))?;
            let caller_result = caller_work.into_iter().try_for_each(MemberRound::run);
            // Join on both success and error. A caller panic also joins through
            // thread::scope before any borrowed member can be dropped.
            let worker_result = worker
                .join()
                .unwrap_or_else(|_| Err(failure("worker panicked")));
            caller_result.and(worker_result)
        })
    }

    fn batch_finish_rounds(
        &mut self,
        work: &mut [MemberFinish<'_, AkitaField>],
    ) -> Result<(), SumcheckError<AkitaField>> {
        SequentialRounds.batch_finish_rounds(work)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may panic on failed assertions")]
mod tests {
    use std::sync::{Arc, Barrier, Mutex};
    use std::thread::{self, ThreadId};

    use jolt_field::Ring;

    use super::*;

    struct Member {
        index: usize,
        admitted: bool,
        gate: Option<Arc<Barrier>>,
        failure: usize,
        log: Arc<Mutex<Vec<(usize, ThreadId)>>>,
    }
    impl ProveRounds<AkitaField> for Member {
        fn concurrent(&mut self) -> Option<&mut (dyn ProveRounds<AkitaField> + Send)> {
            self.admitted.then_some(self)
        }
        fn num_rounds(&self) -> usize {
            1
        }
        fn prove_round(
            &mut self,
            bind: Option<AkitaField>,
            round: usize,
            claim: AkitaField,
        ) -> Result<UnivariatePoly<AkitaField>, SumcheckError<AkitaField>> {
            if let Some(gate) = &self.gate {
                let _ = gate.wait();
            }
            self.log
                .lock()
                .unwrap()
                .push((self.index, thread::current().id()));
            assert_ne!(self.failure, 2, "injected panic");
            if self.failure == 1 {
                return Err(failure("injected error"));
            }
            Ok(UnivariatePoly::new(vec![
                claim,
                bind.unwrap_or(AkitaField::from_u64(0)),
                AkitaField::from_u64(round as u64),
            ]))
        }
        fn finish_rounds(&mut self, _bind: AkitaField) -> Result<(), SumcheckError<AkitaField>> {
            Ok(())
        }
    }

    #[test]
    fn host_overlap_joins_worker_on_caller_and_worker_errors() {
        for (failed_member, failure) in [(0, 0), (0, 1), (0, 2), (1, 1)] {
            let gate = Arc::new(Barrier::new(2));
            let log = Arc::new(Mutex::new(Vec::new()));
            let mut members: Vec<_> = (0..4)
                .map(|index| Member {
                    index,
                    admitted: index % 2 == 0,
                    gate: (index < 2).then(|| Arc::clone(&gate)),
                    failure: if index == failed_member { failure } else { 0 },
                    log: Arc::clone(&log),
                })
                .collect();
            let mut work: Vec<_> = members
                .iter_mut()
                .enumerate()
                .map(|(index, member)| MemberRound {
                    index,
                    local_round: 0,
                    bind: None,
                    claim: AkitaField::from_u64(17),
                    member,
                    message: None,
                })
                .collect();
            let result = HostOverlap::default().batch_prove_round(&mut work);
            assert_eq!(result.is_err(), failure != 0);
            let log = log.lock().unwrap();
            let caller: Vec<_> = log
                .iter()
                .filter(|(_, id)| *id == thread::current().id())
                .map(|(i, _)| *i)
                .collect();
            let worker: Vec<_> = log
                .iter()
                .filter(|(_, id)| *id != thread::current().id())
                .map(|(i, _)| *i)
                .collect();
            assert_eq!(
                caller,
                if failed_member == 1 {
                    vec![1]
                } else {
                    vec![1, 3]
                }
            );
            assert_eq!(
                worker,
                if failed_member == 0 && failure != 0 {
                    vec![0]
                } else {
                    vec![0, 2]
                }
            );
        }
    }

    fn check_messages(admissions: &[bool], caller_panic: bool) {
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut members: Vec<_> = admissions
            .iter()
            .enumerate()
            .map(|(index, &admitted)| Member {
                index,
                admitted,
                gate: None,
                failure: usize::from(caller_panic && index == 1) * 2,
                log: Arc::clone(&log),
            })
            .collect();
        let mut work: Vec<_> = members
            .iter_mut()
            .enumerate()
            .map(|(index, member)| MemberRound {
                index,
                local_round: index + 3,
                bind: Some(AkitaField::from_u64(index as u64 + 1)),
                claim: AkitaField::from_u64(index as u64 + 17),
                member,
                message: None,
            })
            .collect();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            HostOverlap::default().batch_prove_round(&mut work)
        }));
        if caller_panic {
            assert!(result.is_err());
            // The worker has completed even though the caller unwound.
            assert!(work[0].message.is_some());
            assert!(work[2].message.is_some());
            assert!(work[3].message.is_none());
        } else {
            result.unwrap().unwrap();
            for item in &work {
                assert_eq!(
                    item.message.as_ref().unwrap().coefficients(),
                    &[
                        item.claim,
                        item.bind.unwrap(),
                        AkitaField::from_u64(item.local_round as u64),
                    ]
                );
            }
            let sequential = admissions.iter().all(|&a| a) || admissions.iter().all(|&a| !a);
            #[cfg(feature = "parallel")]
            let sequential = sequential
                || (rayon::current_thread_index().is_some() && rayon::current_num_threads() == 1);
            if sequential {
                let log = log.lock().unwrap();
                assert_eq!(log.len(), admissions.len());
                for (index, &(member, id)) in log.iter().enumerate() {
                    assert_eq!(member, index);
                    assert_eq!(id, thread::current().id());
                }
            }
        }
    }

    #[test]
    fn host_overlap_preserves_message_slots_and_sequential_fallbacks() {
        for admissions in [
            &[][..],
            &[true][..],
            &[false][..],
            &[true, true][..],
            &[false, false][..],
            &[false, true, true, false][..],
        ] {
            check_messages(admissions, false);
        }
    }

    #[test]
    fn host_overlap_joins_worker_during_caller_unwind() {
        check_messages(&[true, false, true, false], true);
    }

    #[test]
    #[cfg(feature = "parallel")]
    fn host_overlap_uses_caller_inside_single_worker_rayon_pool() {
        rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .unwrap()
            .install(|| {
                check_messages(&[true, false], false);
            });
    }
}
