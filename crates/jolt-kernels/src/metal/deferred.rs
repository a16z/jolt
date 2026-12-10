use std::mem;
use std::sync::atomic::{AtomicU8, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock};
use std::thread::{Builder, JoinHandle};

use jolt_akita::AkitaField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, RoundExecutionDomain};
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints,
    SumcheckOutputClaims, SumcheckOutputPoints,
};
use libc::qos_class_t::QOS_CLASS_UTILITY;
use rayon::{ThreadPool, ThreadPoolBuilder};

use crate::{KernelError, ProofSession, SumcheckKernel, SumcheckKernelError};

pub(super) fn build_pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads())
            .thread_name(|i| format!("deferred-prepare-{i}"))
            .stack_size(64 << 20)
            .build()
            .ok()
    })
    .as_ref()
}

fn early_pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .num_threads((rayon::current_num_threads() * 2 / 3).max(1))
            .thread_name(|i| format!("early-tables-{i}"))
            .stack_size(64 << 20)
            .start_handler(|_| {
                // SAFETY: changes the calling thread's own scheduling class.
                let _ = unsafe { libc::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
            })
            .build()
            .ok()
    })
    .as_ref()
}

fn join_propagating<T>(handle: JoinHandle<T>) -> Option<T> {
    match handle.join() {
        Ok(value) => Some(value),
        Err(payload) => {
            if !std::thread::panicking() {
                std::panic::resume_unwind(payload);
            }
            None
        }
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "")
)]
pub(super) struct EarlyTables<T>(
    #[cfg_attr(feature = "allocative", allocative(skip))] Option<JoinHandle<Option<T>>>,
);

impl<T: Send + 'static> EarlyTables<T> {
    pub(super) fn start(job: impl FnOnce() -> Option<T> + Send + 'static) -> Option<Self> {
        Builder::new()
            .name("early-tables".to_owned())
            .stack_size(64 << 20)
            .spawn(move || {
                let _span = tracing::info_span!("DeferredKernel::early_tables").entered();
                match early_pool() {
                    Some(pool) => pool.install(job),
                    None => job(),
                }
            })
            .ok()
            .map(|worker| Self(Some(worker)))
    }

    pub(super) fn finish(mut self) -> Option<T> {
        join_propagating(self.0.take()?).flatten()
    }
}

impl<T> Drop for EarlyTables<T> {
    fn drop(&mut self) {
        if let Some(worker) = self.0.take() {
            let _ = join_propagating(worker);
        }
    }
}

type Prepared<R> =
    Result<Box<dyn SumcheckKernel<AkitaField, Relation = R>>, KernelError<AkitaField>>;

enum State<R: ConcreteSumcheck<AkitaField>> {
    Running(JoinHandle<Prepared<R>>),
    Ready(Box<dyn SumcheckKernel<AkitaField, Relation = R>>),
    Failed,
}

const READY_DOMAIN_HOST: u8 = 0;
const READY_DOMAIN_ACCELERATOR: u8 = 1;

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "")
)]
pub(super) struct DeferredKernel<R: ConcreteSumcheck<AkitaField>> {
    rounds: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    initial_domain: RoundExecutionDomain,
    beside_host: Option<usize>,
    proved: usize,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    ready_domain: Arc<AtomicU8>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    state: State<R>,
}

impl<R: ConcreteSumcheck<AkitaField>> Drop for DeferredKernel<R> {
    fn drop(&mut self) {
        if let State::Running(worker) = mem::replace(&mut self.state, State::Failed) {
            let _ = join_propagating(worker);
        }
    }
}

impl<R: ConcreteSumcheck<AkitaField> + 'static> DeferredKernel<R> {
    pub(super) fn spawn(
        rounds: usize,
        job: impl FnOnce() -> Prepared<R> + Send + 'static,
    ) -> Result<Box<dyn SumcheckKernel<AkitaField, Relation = R>>, KernelError<AkitaField>> {
        Self::spawn_with_domain(rounds, RoundExecutionDomain::Host, None, job)
    }

    pub(super) fn spawn_accelerator(
        rounds: usize,
        job: impl FnOnce() -> Prepared<R> + Send + 'static,
    ) -> Result<Box<dyn SumcheckKernel<AkitaField, Relation = R>>, KernelError<AkitaField>> {
        Self::spawn_with_domain(rounds, RoundExecutionDomain::Accelerator, None, job)
    }

    pub(super) fn spawn_beside_host(
        rounds: usize,
        beside_host: Option<usize>,
        job: impl FnOnce() -> Prepared<R> + Send + 'static,
    ) -> Result<Box<dyn SumcheckKernel<AkitaField, Relation = R>>, KernelError<AkitaField>> {
        Self::spawn_with_domain(rounds, RoundExecutionDomain::Host, beside_host, job)
    }

    fn spawn_with_domain(
        rounds: usize,
        initial_domain: RoundExecutionDomain,
        beside_host: Option<usize>,
        job: impl FnOnce() -> Prepared<R> + Send + 'static,
    ) -> Result<Box<dyn SumcheckKernel<AkitaField, Relation = R>>, KernelError<AkitaField>> {
        let initial_ready = if initial_domain == RoundExecutionDomain::Accelerator {
            READY_DOMAIN_ACCELERATOR
        } else {
            READY_DOMAIN_HOST
        };
        let ready_domain = Arc::new(AtomicU8::new(initial_ready));
        let worker_ready = Arc::clone(&ready_domain);
        let handle = Builder::new()
            .name("deferred-prepare".to_owned())
            .stack_size(64 << 20)
            .spawn(move || {
                let _span = tracing::info_span!("DeferredKernel::prepare").entered();
                let prepared = match build_pool() {
                    Some(pool) => pool.install(job),
                    None => job(),
                };
                if let Ok(kernel) = &prepared {
                    if kernel.execution_domain() == RoundExecutionDomain::Accelerator {
                        worker_ready.store(READY_DOMAIN_ACCELERATOR, AtomicOrdering::Release);
                    }
                }
                prepared
            })
            .map_err(|e| failed(&format!("thread: {e}")))?;
        Ok(Box::new(Self {
            rounds,
            initial_domain,
            beside_host,
            proved: 0,
            ready_domain,
            state: State::Running(handle),
        }))
    }

    fn kernel(
        &mut self,
    ) -> Result<
        &mut Box<dyn SumcheckKernel<AkitaField, Relation = R>>,
        SumcheckKernelError<AkitaField>,
    > {
        if let State::Running(_) = self.state {
            let State::Running(handle) = mem::replace(&mut self.state, State::Failed) else {
                return Err(failed("state changed under join"));
            };
            match handle.join() {
                Ok(Ok(kernel)) => self.state = State::Ready(kernel),
                Ok(Err(error)) => return Err(failed(&error.to_string())),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        match &mut self.state {
            State::Ready(kernel) => Ok(kernel),
            State::Running(_) | State::Failed => Err(failed("preparation failed earlier")),
        }
    }
}

fn failed(message: &str) -> SumcheckKernelError<AkitaField> {
    SumcheckKernelError::ComputeBackend {
        backend: "metal",
        message: format!("deferred prepare: {message}"),
    }
}

impl<R: ConcreteSumcheck<AkitaField> + 'static>
    ProveRounds<AkitaField, SumcheckKernelError<AkitaField>> for DeferredKernel<R>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn execution_domain(&self) -> RoundExecutionDomain {
        match &self.state {
            State::Ready(_) if self.beside_host == Some(self.proved) => {
                RoundExecutionDomain::Accelerator
            }
            State::Ready(kernel) => kernel.execution_domain(),
            State::Running(_)
                if self.ready_domain.load(AtomicOrdering::Acquire) == READY_DOMAIN_ACCELERATOR =>
            {
                RoundExecutionDomain::Accelerator
            }
            State::Running(_) => self.initial_domain,
            State::Failed => RoundExecutionDomain::Host,
        }
    }

    fn prove_round(
        &mut self,
        bind: Option<AkitaField>,
        round: usize,
        previous_claim: AkitaField,
    ) -> Result<UnivariatePoly<AkitaField>, SumcheckKernelError<AkitaField>> {
        let beside_host = self.beside_host == Some(self.proved);
        self.proved += 1;
        let kernel = self.kernel()?;
        match build_pool().filter(|_| beside_host) {
            Some(pool) => pool.install(|| kernel.prove_round(bind, round, previous_claim)),
            None => kernel.prove_round(bind, round, previous_claim),
        }
    }

    fn finish_rounds(&mut self, bind: AkitaField) -> Result<(), SumcheckKernelError<AkitaField>> {
        self.kernel()?.finish_rounds(bind)
    }
}

impl<R: ConcreteSumcheck<AkitaField> + 'static> SumcheckKernel<AkitaField> for DeferredKernel<R> {
    type Relation = R;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<AkitaField, R>,
    ) -> Result<SumcheckOutputClaims<AkitaField, R>, SumcheckKernelError<AkitaField>> {
        self.kernel()?.output_claims(inputs)
    }

    fn validate_derived_tables(
        &self,
        relation: &R,
        input_points: &SumcheckInputPoints<AkitaField, R>,
        output_points: &SumcheckOutputPoints<AkitaField, R>,
        challenges: &ConcreteSumcheckChallenges<AkitaField, R>,
    ) -> Result<(), SumcheckKernelError<AkitaField>> {
        match &self.state {
            State::Ready(k) => {
                k.validate_derived_tables(relation, input_points, output_points, challenges)
            }
            State::Running(_) | State::Failed => Err(failed("validated before first round")),
        }
    }

    fn park_residue(mut self: Box<Self>, session: &mut ProofSession) {
        if self.kernel().is_ok() {
            if let State::Ready(kernel) = mem::replace(&mut self.state, State::Failed) {
                kernel.park_residue(session);
            }
        }
    }
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "test module")]
mod tests {
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::{Arc, Barrier};

    use jolt_verifier::stages::stage2::product_remainder::ProductRemainder;
    use rayon::prelude::*;

    use super::*;

    #[test]
    fn build_pool_joining_early_tables_and_panic_propagation() {
        let entered = Arc::new(Barrier::new(2));
        let early_entered = Arc::clone(&entered);
        let early = EarlyTables::start(move || {
            let _ = early_entered.wait();
            Some((0..1024usize).into_par_iter().map(|i| i + 1).sum::<usize>())
        })
        .expect("early tables");
        let joiner = Builder::new()
            .spawn(move || {
                let run = move || {
                    let _ = entered.wait();
                    early.finish()
                };
                match build_pool() {
                    Some(p) => p.install(run),
                    None => run(),
                }
            })
            .expect("joiner");
        assert_eq!(joiner.join().expect("joiner"), Some(1024 * 1025 / 2));

        let panicking = EarlyTables::<usize>::start(|| -> Option<usize> {
            resume_unwind(Box::new("simulated early-table panic"));
        })
        .expect("panicking early tables");
        assert!(catch_unwind(AssertUnwindSafe(|| panicking.finish())).is_err());
    }

    #[test]
    fn spawn_reports_configured_initial_domain_while_running() -> Result<(), KernelError<AkitaField>>
    {
        for (accel, expected) in [
            (false, RoundExecutionDomain::Host),
            (true, RoundExecutionDomain::Accelerator),
        ] {
            let gate = Arc::new(Barrier::new(2));
            let bg = Arc::clone(&gate);
            let job = move || {
                let _ = bg.wait();
                Err(KernelError::Unsupported { reason: "test" })
            };
            let kernel = if accel {
                DeferredKernel::<ProductRemainder<AkitaField>>::spawn_accelerator(4, job)?
            } else {
                DeferredKernel::<ProductRemainder<AkitaField>>::spawn(4, job)?
            };
            let domain = kernel.execution_domain();
            let _ = gate.wait();
            drop(kernel);
            assert_eq!(domain, expected);
        }
        Ok(())
    }
}
