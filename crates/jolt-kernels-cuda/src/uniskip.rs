use std::any::type_name;
use std::sync::Arc;

use jolt_claims::protocols::jolt::JoltChallengeId;
use jolt_claims::SymbolicSumcheck;
use jolt_kernels::__device::Decline;
use jolt_kernels::uniskip::UniskipKernel;
use jolt_kernels::{KernelError, MaybeAllocative, PrepareKernel, ProofSession, ProverInputs};
use jolt_poly::UnivariatePoly;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_witness::{JoltWitnessPlane, RandomAccessRows};
use tracing::Span;

use crate::resident::{ResidentTrace, Runtime};
use crate::slot::{Fallback, Kernel, Plan, PlanContext, TracePlan};
use crate::{CudaBackend, CudaConfig, Scalar};

#[derive(Clone, Copy)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Next {
    pub upc: u64,
    /// PC in the low word, circuit flags in the high word.
    pub bits: u64,
}

/// A uni-skip front and remainder exchange private state across a transcript
/// challenge. Admit the peak of both once, before either slot starts work.
pub(crate) trait Paired: MaybeAllocative + Send + Sized + 'static {
    type Relation: ConcreteSumcheck<
        Scalar,
        Symbolic: SymbolicSumcheck<ChallengeId = JoltChallengeId>,
    >;
    type Inputs;
    fn plan(cx: PlanContext, log_t: usize) -> Result<Plan, Decline>;
    fn begin(
        session: &mut ProofSession,
        rows: RandomAccessRows,
        tau: &[Scalar],
        trace: Arc<ResidentTrace>,
        next: Vec<Next>,
    ) -> Result<Self, KernelError<Scalar>>;
    fn first_round(
        session: &mut ProofSession,
        tau: &[Scalar],
        inputs: &Self::Inputs,
    ) -> Result<UnivariatePoly<Scalar>, KernelError<Scalar>>;
    fn remainder(
        self,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Self::Relation>,
    ) -> Kernel<Self::Relation>;
}

type Front<S> = Box<dyn UniskipKernel<Scalar, <S as Paired>::Relation, <S as Paired>::Inputs>>;
type Tail<S> = Box<dyn PrepareKernel<Scalar, <S as Paired>::Relation>>;

struct Uniskip<S: Paired> {
    runtime: Arc<Runtime>,
    config: CudaConfig,
    fallback: Front<S>,
}
struct Remainder<S: Paired>(Tail<S>);

impl CudaBackend {
    pub(crate) fn paired<S: Paired>(&self, front: Front<S>, tail: Tail<S>) -> (Front<S>, Tail<S>) {
        (
            Box::new(Uniskip::<S> {
                runtime: Arc::clone(&self.runtime),
                config: self.config.clone(),
                fallback: front,
            }),
            Box::new(Remainder::<S>(tail)),
        )
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Admission<S> {
    Device {
        scanner: S,
        workers: usize,
        bytes: u64,
    },
    Fallback(Fallback),
}

const MISSING_FRONT: KernelError<Scalar> = KernelError::InvariantViolation {
    reason: "the CUDA uni-skip front parked no admission",
};

impl<S: Paired> UniskipKernel<Scalar, S::Relation, S::Inputs> for Uniskip<S> {
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[Scalar],
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<(), KernelError<Scalar>> {
        let plan = self
            .config
            .admit_trace(&self.runtime, session, witness, |cx| S::plan(cx, log_t))?;
        let admission = match plan {
            TracePlan::Admitted(plan) => {
                let rows = plan.rows.clone();
                let next = plan
                    .shards
                    .iter()
                    .map(|shard| {
                        let row = rows
                            .trace()
                            .proof_rows()
                            .get(shard.range.end)
                            .copied()
                            .unwrap_or_default();
                        Next {
                            upc: row.unexpanded_pc(),
                            bits: (u64::from(row.circuit_flags().bits()) << 32) | row.pc(),
                        }
                    })
                    .collect();
                let bytes = plan.bytes();
                let trace = ResidentTrace::acquire(&self.runtime, session, plan)?;
                let workers = trace.workers();
                let scanner = S::begin(session, rows, tau, trace, next)?;
                Admission::Device {
                    scanner,
                    workers,
                    bytes,
                }
            }
            TracePlan::Declined(fallback) => {
                self.fallback.prepare(session, log_t, tau, witness)?;
                Admission::Fallback(fallback)
            }
        };
        session.park(admission);
        Ok(())
    }

    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        tau: &[Scalar],
        inputs: &S::Inputs,
    ) -> Result<UnivariatePoly<Scalar>, KernelError<Scalar>> {
        match session.state::<Admission<S>>().ok_or(MISSING_FRONT)? {
            Admission::Device { .. } => S::first_round(session, tau, inputs),
            Admission::Fallback(_) => self.fallback.first_round_poly(session, tau, inputs),
        }
    }

    fn implementation(&self, session: &ProofSession) -> &'static str {
        match session.state::<Admission<S>>() {
            Some(Admission::Device { .. }) => type_name::<S>(),
            _ => self.fallback.implementation(session),
        }
    }
}

impl<S: Paired> PrepareKernel<Scalar, S::Relation> for Remainder<S> {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, S::Relation>,
    ) -> Kernel<S::Relation> {
        match session.take::<Admission<S>>().ok_or(MISSING_FRONT)? {
            Admission::Device {
                scanner,
                workers,
                bytes,
            } => {
                let span = Span::current();
                let _ = span.record("gang_size", workers);
                let _ = span.record("plan_bytes", bytes);
                scanner.remainder(session, inputs)
            }
            Admission::Fallback(fallback) => {
                fallback.record();
                self.0.prepare(session, witness, inputs)
            }
        }
    }
}
