use jolt_field::JoltField;
use jolt_poly::{Polynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckInputClaims, SumcheckOutputClaims,
};
use jolt_witness::JoltWitnessPlane;

use super::{is_active, CycleReductionKernel};
use crate::optimized::precommitted_reduction::PrecommittedCycle;
use crate::{KernelError, MaybeAllocative, ProofSession, SumcheckKernel, SumcheckKernelError};

/// An active round's unscaled evaluations at 0 and 2, plus the current
/// (not yet bound) columns on the last device round.
pub enum PrecommittedStep<F> {
    Samples([F; 2]),
    Handoff {
        samples: [F; 2],
        value: Vec<F>,
        eq: Vec<F>,
    },
}

pub trait PrecommittedScanner<F: JoltField>: MaybeAllocative + Send + Sized + 'static {
    const HOST_PAIRS: usize;

    fn start(&self, value: &[F], eq: &[F], retain: bool) -> Result<[F; 2], KernelError<F>>;
    fn bind(
        &self,
        challenge: F,
        pairs: usize,
        handoff: bool,
    ) -> Result<PrecommittedStep<F>, SumcheckKernelError<F>>;

    fn cycle<R>(
        self,
        witness: &dyn JoltWitnessPlane<F>,
        relation: &R,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>>
    where
        R: PrecommittedCycle<F> + 'static,
        CycleReductionKernel<F, R>: SumcheckKernel<F, Relation = R>,
    {
        Ok(Box::new(DeviceReduction::new(
            self,
            relation.build(witness)?,
        )?))
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField, R, S: allocative::Allocative")
)]
struct DeviceReduction<F: JoltField, R, S> {
    phase: CycleReductionKernel<F, R>,
    scanner: S,
    next: usize,
    pairs: usize,
    samples: [F; 2],
    last: usize,
}

impl<F: JoltField, R, S: PrecommittedScanner<F>> DeviceReduction<F, R, S> {
    fn new(scanner: S, mut phase: CycleReductionKernel<F, R>) -> Result<Self, KernelError<F>> {
        let active = phase.reduction.cycle_phase_rounds();
        let tables = &mut phase.tables;
        let pairs = tables.value.len() / 2;
        if active.is_empty() || active.len() > tables.value.num_vars() {
            return Err(KernelError::InvariantViolation {
                reason: "invalid precommitted reduction dimensions",
            });
        }
        // With no device bind (one active round, or at most `HOST_PAIRS`
        // pairs) the device serves only the first active round and the host
        // keeps the original columns.
        let mut binds = 0;
        while binds + 1 < active.len() && (pairs >> binds) > S::HOST_PAIRS {
            binds += 1;
        }
        let last = active[binds];
        let retain = binds != 0;
        let samples = scanner.start(tables.value.evals(), tables.eq.evals(), retain)?;
        if retain {
            tables.value = Polynomial::new(Vec::new());
            tables.eq = Polynomial::new(Vec::new());
        }
        Ok(Self {
            phase,
            scanner,
            next: 0,
            pairs,
            samples,
            last,
        })
    }

    fn bind(&mut self, challenge: F, round: usize) -> Result<(), SumcheckKernelError<F>> {
        let active = self.phase.reduction.cycle_phase_rounds();
        let tables = &mut self.phase.tables;
        let Ok(index) = active.binary_search(&round) else {
            tables.bind_round(false, challenge);
            return Ok(());
        };
        let handoff = active[index + 1] == self.last;
        self.pairs /= 2;
        self.samples = match self.scanner.bind(challenge, self.pairs, handoff)? {
            PrecommittedStep::Samples(samples) if !handoff => samples,
            PrecommittedStep::Handoff { samples, value, eq }
                if handoff && value.len() == 2 * self.pairs && eq.len() == value.len() =>
            {
                tables.value = Polynomial::new(value);
                tables.eq = Polynomial::new(eq);
                samples
            }
            _ => {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "invalid precommitted reduction handoff",
                })
            }
        };
        Ok(())
    }
}

impl<F: JoltField, R, S: PrecommittedScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceReduction<F, R, S>
{
    fn num_rounds(&self) -> usize {
        self.phase.num_rounds()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if round != self.next || round >= self.num_rounds() || bind.is_some() != (round != 0) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "precommitted reduction round order",
            });
        }
        let poly = if round > self.last {
            self.phase.prove_round(bind, round, previous_claim)?
        } else {
            if let Some(challenge) = bind {
                self.bind(challenge, round - 1)?;
            }
            let tables = &self.phase.tables;
            if is_active(self.phase.reduction.cycle_phase_rounds(), round) {
                tables.interpolate(self.samples, previous_claim)
            } else {
                tables.round_message(false, previous_claim)
            }
        };
        self.next += 1;
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if self.next != self.num_rounds() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "precommitted reduction incomplete or already bound",
            });
        }
        self.phase.finish_rounds(bind)?;
        self.next += 1;
        Ok(())
    }
}

impl<F, R, S> SumcheckKernel<F> for DeviceReduction<F, R, S>
where
    F: JoltField,
    R: ConcreteSumcheck<F> + 'static,
    S: PrecommittedScanner<F>,
    CycleReductionKernel<F, R>: SumcheckKernel<F, Relation = R>,
{
    type Relation = R;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        if self.next <= self.num_rounds() {
            return Err(SumcheckKernelError::NotFullyBound {
                remaining: self.num_rounds() - self.next.saturating_sub(1),
            });
        }
        self.phase.output_claims(inputs)
    }
    fn park_residue(self: Box<Self>, session: &mut ProofSession) {
        if self.next > self.num_rounds() {
            Box::new(self.phase).park_residue(session);
        }
    }
}
