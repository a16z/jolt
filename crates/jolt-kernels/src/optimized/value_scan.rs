use jolt_field::JoltField;
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::ProveRounds;
use jolt_verifier::stages::relations::{
    ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckInputPoints, SumcheckOutputClaims,
    SumcheckOutputPoints,
};
use jolt_verifier::stages::stage4::ram_val_check::RamValCheck;
use jolt_verifier::stages::stage5::registers_val_evaluation::RegistersValEvaluation;
use jolt_witness::JoltWitnessPlane;

use super::ram_val_check::RamValCheckKernel;
use super::registers_val_evaluation::ValEvaluationKernel;
use super::support::{RoundProgress, SplitLt};
use crate::{
    KernelError, MaybeAllocative, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

pub enum ValueStep<F> {
    Samples([F; 3]),
    Columns {
        inc: Vec<F>,
        selector: Vec<F>,
        lt: Vec<F>,
    },
}

/// Samples at 0, 2 and 3 until, no later than the bind that leaves two
/// rows, it returns the bound increment, selector and
/// `LT(·, r_cycle) + lt_offset` columns in cycle order for the optimized
/// kernel's dense tail.
pub trait ValueScanner<F: JoltField>: MaybeAllocative + Send + Sized + 'static {
    fn low_vars(log_t: usize) -> usize {
        SplitLt::<F>::lo_vars(log_t)
    }

    /// `lt_offset` is added to every LT value: RAM passes its γ challenge
    /// and registers pass zero.
    fn start(&self, address: &[F], cycle: &[F], lt_offset: F) -> Result<[F; 3], KernelError<F>>;

    fn bind(&self, challenge: F, rows: usize) -> Result<ValueStep<F>, SumcheckKernelError<F>>;

    fn prepare_ram(
        self,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        RamValCheckKernel::scan(self, inputs)
    }

    fn prepare_registers(
        self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, RegistersValEvaluation<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RegistersValEvaluation<F>>>, KernelError<F>>
    {
        ValEvaluationKernel::scan(self, session, witness, inputs)
    }
}

pub(super) trait ValueTail<F: JoltField>: SumcheckKernel<F> + Sized + 'static {
    fn progress(&self) -> &RoundProgress;

    fn from_columns(
        progress: RoundProgress,
        inc: Vec<F>,
        selector: Vec<F>,
        lt: SplitLt<F>,
    ) -> (Self, [F; 3]);

    fn start<S: ValueScanner<F>>(
        scanner: S,
        address: &[F],
        cycle: &[F],
        lt_offset: F,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = Self::Relation>>, KernelError<F>> {
        let first = scanner.start(address, cycle, lt_offset)?;
        Ok(Box::new(ScannedValue::<F, S, Self>::Scan {
            scanner,
            progress: RoundProgress::new(cycle.len()),
            first: Some(first),
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum ScannedValue<F: JoltField, S, H> {
    Scan {
        scanner: S,
        progress: RoundProgress,
        first: Option<[F; 3]>,
    },
    Host(Box<H>),
}

impl<F: JoltField, S, H: ValueTail<F>> ScannedValue<F, S, H> {
    fn progress(&self) -> &RoundProgress {
        match self {
            Self::Scan { progress, .. } => progress,
            Self::Host(host) => host.progress(),
        }
    }

    fn incomplete(&self) -> SumcheckKernelError<F> {
        let progress = self.progress();
        SumcheckKernelError::NotFullyBound {
            remaining: progress.total() - progress.bound(),
        }
    }
}

impl<F: JoltField, S: ValueScanner<F>, H: ValueTail<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ScannedValue<F, S, H>
{
    fn num_rounds(&self) -> usize {
        self.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if round >= self.num_rounds()
            || round != self.progress().bound() + usize::from(bind.is_some())
            || bind.is_some() != (round > 0)
        {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid value round",
            });
        }
        let (scanner, progress, first) = match self {
            Self::Host(host) => return host.prove_round(bind, round, previous_claim),
            Self::Scan {
                scanner,
                progress,
                first,
            } => (scanner, progress, first),
        };
        if first.is_some() && bind.is_some() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "invalid first value round",
            });
        }
        let Some(r) = bind else {
            let samples = first
                .take()
                .ok_or(SumcheckKernelError::InvariantViolation {
                    reason: "missing first value samples",
                })?;
            return Ok(UnivariatePoly::from_evals_and_hint(
                previous_claim,
                &samples,
            ));
        };
        progress.advance();
        let rows = 1usize << (progress.total() - progress.bound());
        let (inc, selector, lt) = match scanner.bind(r, rows)? {
            ValueStep::Samples(samples) => {
                return Ok(UnivariatePoly::from_evals_and_hint(
                    previous_claim,
                    &samples,
                ))
            }
            ValueStep::Columns { inc, selector, lt }
                if inc.len() == rows && selector.len() == rows && lt.len() == rows =>
            {
                (inc, selector, lt)
            }
            ValueStep::Columns { .. } => {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong value column length",
                })
            }
        };
        let (host, evals) = H::from_columns(
            std::mem::replace(progress, RoundProgress::new(0)),
            inc,
            selector,
            SplitLt::Dense(lt),
        );
        *self = Self::Host(Box::new(host));
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        match self {
            Self::Host(host) if host.progress().bound() + 1 == host.progress().total() => {
                host.finish_rounds(bind)
            }
            _ => Err(SumcheckKernelError::InvariantViolation {
                reason: "unexpected value final bind",
            }),
        }
    }
}

impl<F: JoltField, S: ValueScanner<F>, H: ValueTail<F>> SumcheckKernel<F>
    for ScannedValue<F, S, H>
{
    type Relation = H::Relation;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        match self {
            Self::Host(host) => host.output_claims(inputs),
            Self::Scan { .. } => Err(self.incomplete()),
        }
    }

    fn validate_derived_tables(
        &self,
        relation: &Self::Relation,
        input_points: &SumcheckInputPoints<F, Self::Relation>,
        output_points: &SumcheckOutputPoints<F, Self::Relation>,
        challenges: &ConcreteSumcheckChallenges<F, Self::Relation>,
    ) -> Result<(), SumcheckKernelError<F>> {
        match self {
            Self::Host(host) => {
                host.validate_derived_tables(relation, input_points, output_points, challenges)
            }
            Self::Scan { .. } => Err(self.incomplete()),
        }
    }
}
