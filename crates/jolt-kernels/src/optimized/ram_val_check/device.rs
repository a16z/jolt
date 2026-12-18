use super::{
    value_check_point, ConcreteSumcheckChallenges, IncColumn, JoltField, KernelError, LazyFoldedRa,
    ProveRounds, ProverInputs, RamValCheck, RamValCheckKernel, RamValCheckOutputClaims,
    RoundProgress, SplitLt, SumcheckInputClaims, SumcheckInputPoints, SumcheckKernel,
    SumcheckKernelError, SumcheckOutputPoints, UnivariatePoly,
};
use crate::MaybeAllocative;

pub enum RamValStep<F> {
    Samples([F; 3]),
    Columns { inc: Vec<F>, ra: Vec<F>, lt: Vec<F> },
}

/// Samples at 0, 2 and 3 until, no later than the bind that leaves two
/// rows, it returns the bound increment, selector and `LT(·, r_cycle) + γ`
/// columns in cycle order for the optimized kernel's dense tail.
pub trait RamValScanner<F: JoltField>: MaybeAllocative + Send + Sized + 'static {
    fn low_vars(log_t: usize) -> usize {
        SplitLt::<F>::lo_vars(log_t)
    }

    fn start(&self, address: &[F], cycle: &[F], gamma: F) -> Result<[F; 3], KernelError<F>>;

    fn bind(&self, challenge: F, rows: usize) -> Result<RamValStep<F>, SumcheckKernelError<F>>;

    fn prepare(
        self,
        inputs: ProverInputs<'_, F, RamValCheck<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = RamValCheck<F>>>, KernelError<F>> {
        let point = value_check_point(&inputs)?;
        let first = self.start(point.r_address, point.r_cycle, inputs.challenges.gamma)?;
        Ok(Box::new(ScannedRamVal::Scan {
            scanner: self,
            progress: RoundProgress::new(point.log_t),
            first,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum ScannedRamVal<F: JoltField, S> {
    Scan {
        scanner: S,
        progress: RoundProgress,
        first: [F; 3],
    },
    Host(Box<RamValCheckKernel<F>>),
}

impl<F: JoltField, S> ScannedRamVal<F, S> {
    fn progress(&self) -> &RoundProgress {
        match self {
            Self::Scan { progress, .. } => progress,
            Self::Host(host) => &host.progress,
        }
    }

    fn incomplete(&self) -> SumcheckKernelError<F> {
        let progress = self.progress();
        SumcheckKernelError::NotFullyBound {
            remaining: progress.total() - progress.bound(),
        }
    }
}

impl<F: JoltField, S: RamValScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for ScannedRamVal<F, S>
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
                reason: "invalid RAM value round",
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
        let Some(r) = bind else {
            return Ok(UnivariatePoly::from_evals_and_hint(previous_claim, first));
        };
        progress.advance();
        let rows = 1usize << (progress.total() - progress.bound());
        let (inc, ra, lt) = match scanner.bind(r, rows)? {
            RamValStep::Samples(samples) => {
                return Ok(UnivariatePoly::from_evals_and_hint(
                    previous_claim,
                    &samples,
                ))
            }
            RamValStep::Columns { inc, ra, lt }
                if inc.len() == rows && ra.len() == rows && lt.len() == rows =>
            {
                (inc, ra, lt)
            }
            RamValStep::Columns { .. } => {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "wrong RAM value column length",
                })
            }
        };
        let host = RamValCheckKernel {
            progress: std::mem::replace(progress, RoundProgress::new(0)),
            lt: SplitLt::Dense(lt),
            inc: IncColumn::Bound(inc),
            ra: LazyFoldedRa::Prefix {
                values: vec![ra],
                tail: vec![F::zero()],
            },
        };
        let evals = host.round_evals();
        *self = Self::Host(Box::new(host));
        Ok(UnivariatePoly::from_evals_and_hint(previous_claim, &evals))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        match self {
            Self::Host(host) if host.progress.bound() + 1 == host.progress.total() => {
                host.finish_rounds(bind)
            }
            _ => Err(SumcheckKernelError::InvariantViolation {
                reason: "unexpected RAM value final bind",
            }),
        }
    }
}

impl<F: JoltField, S: RamValScanner<F>> SumcheckKernel<F> for ScannedRamVal<F, S> {
    type Relation = RamValCheck<F>;

    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<RamValCheckOutputClaims<F>, SumcheckKernelError<F>> {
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
