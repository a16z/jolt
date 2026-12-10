use std::sync::Arc;

use jolt_akita::AkitaField;
use jolt_sumcheck::{
    MemberFinish, MemberRound, RoundExecutionDomain, RoundScheduler, SequentialRounds,
};
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use rayon::{ThreadPool, ThreadPoolBuilder};
use tracing::Span;

use crate::backend::{BuildRoundScheduler, ProofSession};
use crate::SumcheckKernelError;

pub(super) struct MetalRoundScheduler {
    accelerator_pool: Option<Arc<ThreadPool>>,
}

impl MetalRoundScheduler {
    pub(super) fn new() -> Self {
        let accelerator_pool = ThreadPoolBuilder::new()
            .num_threads(4)
            .thread_name(|i| format!("metal-lane-{i}"))
            .start_handler(|_| super::raise_calling_thread_class())
            .stack_size(64 << 20)
            .build()
            .ok()
            .map(Arc::new);
        Self { accelerator_pool }
    }
}

impl BuildRoundScheduler<AkitaField> for MetalRoundScheduler {
    fn build(
        &self,
        _session: &mut ProofSession,
    ) -> Box<dyn RoundScheduler<AkitaField, SumcheckKernelError<AkitaField>>> {
        match &self.accelerator_pool {
            Some(pool) => Box::new(TwoLaneRounds {
                accelerator_pool: Arc::clone(pool),
            }),
            None => Box::new(SequentialRounds),
        }
    }
}

struct TwoLaneRounds {
    accelerator_pool: Arc<ThreadPool>,
}

struct AcceleratorMember<'w, 'm>(
    &'w mut MemberRound<'m, AkitaField, SumcheckKernelError<AkitaField>>,
);

// SAFETY: only `crate::metal` kernels report `RoundExecutionDomain::Accelerator`,
// all implement `SumcheckKernel: Send`, and this wrapper uniquely borrows its member.
unsafe impl Send for AcceleratorMember<'_, '_> {}

impl RoundScheduler<AkitaField, SumcheckKernelError<AkitaField>> for TwoLaneRounds {
    fn batch_prove_round(
        &mut self,
        work: &mut [MemberRound<'_, AkitaField, SumcheckKernelError<AkitaField>>],
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        let (accel, host): (Vec<_>, Vec<_>) = work
            .iter_mut()
            .partition(|item| item.member.execution_domain() == RoundExecutionDomain::Accelerator);
        if accel.is_empty() || (host.is_empty() && accel.len() == 1) {
            return SequentialRounds.batch_prove_round(work);
        }
        let lane: Vec<_> = accel.into_iter().map(AcceleratorMember).collect();
        let lane_len = lane.len();
        let run_lane = move || {
            let span = Span::current();
            lane.into_par_iter()
                .try_for_each(|m| span.in_scope(|| m.0.run()))
        };
        if host.is_empty() {
            return self.accelerator_pool.install(run_lane);
        }
        let (mut accel_res, mut host_res) = (Ok(()), Ok(()));
        self.accelerator_pool.in_place_scope(|scope| {
            let span = tracing::info_span!("sumcheck_accelerator_lane", members = lane_len);
            let accel_res = &mut accel_res;
            scope.spawn(move |_| *accel_res = span.in_scope(run_lane));
            host_res = host.into_iter().try_for_each(MemberRound::run);
        });
        host_res.and(accel_res)
    }

    fn batch_finish_rounds(
        &mut self,
        finishes: &mut [MemberFinish<'_, AkitaField, SumcheckKernelError<AkitaField>>],
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        SequentialRounds.batch_finish_rounds(finishes)
    }
}
