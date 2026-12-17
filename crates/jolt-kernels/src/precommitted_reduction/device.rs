use jolt_field::JoltField;
use jolt_poly::{Polynomial, UnivariatePoly};
use jolt_sumcheck::ProveRounds;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckInputClaims, SumcheckOutputClaims,
};
use jolt_witness::JoltWitnessPlane;

use super::{
    is_active, AddressReductionKernel, CycleReductionKernel, PrecommittedReductionCarry,
    PrecommittedTables,
};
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

    fn address<R>(
        self,
        session: &mut ProofSession,
        relation: &R,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>>
    where
        R: ConcreteSumcheck<F> + 'static,
        AddressReductionKernel<F, R>: SumcheckKernel<F, Relation = R>,
    {
        let carry = session.take::<PrecommittedReductionCarry<F, R>>().ok_or(
            KernelError::InvariantViolation {
                reason: "missing precommitted cycle-phase carry",
            },
        )?;
        let schedule = &carry.reduction;
        if carry.tables.value.num_vars() != schedule.num_address_phase_rounds()
            || relation.rounds() != schedule.address_phase_total_rounds()
            || !relation
                .round_degrees()
                .into_iter()
                .enumerate()
                .filter_map(|(i, d)| (d != 0).then_some(i))
                .eq(schedule.address_phase_rounds().iter().copied())
        {
            return Err(KernelError::InvariantViolation {
                reason: "precommitted address schedule disagrees with cycle carry",
            });
        }
        Ok(Box::new(DeviceReduction::new(
            self,
            AddressReductionKernel::new(carry),
        )?))
    }
}

trait Phase<F: JoltField>: SumcheckKernel<F> {
    fn parts(&mut self) -> (&[usize], &mut PrecommittedTables<F>);
}

impl<F: JoltField, R> Phase<F> for CycleReductionKernel<F, R>
where
    Self: SumcheckKernel<F>,
{
    fn parts(&mut self) -> (&[usize], &mut PrecommittedTables<F>) {
        (self.reduction.cycle_phase_rounds(), &mut self.tables)
    }
}

impl<F: JoltField, R> Phase<F> for AddressReductionKernel<F, R>
where
    Self: SumcheckKernel<F>,
{
    fn parts(&mut self) -> (&[usize], &mut PrecommittedTables<F>) {
        (self.reduction.address_phase_rounds(), &mut self.tables)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct DeviceReduction<F: JoltField, K, S> {
    phase: K,
    scanner: S,
    next: usize,
    pairs: usize,
    samples: [F; 2],
    last: usize,
}

impl<F: JoltField, K: Phase<F>, S: PrecommittedScanner<F>> DeviceReduction<F, K, S> {
    fn new(scanner: S, mut phase: K) -> Result<Self, KernelError<F>> {
        let (active, tables) = phase.parts();
        let pairs = tables.value.len() / 2;
        if active.is_empty() || active.len() > tables.value.num_vars() {
            return Err(KernelError::InvariantViolation {
                reason: "invalid precommitted reduction dimensions",
            });
        }
        // Even a short phase needs its first scan, but the original columns
        // already suffice for a handoff before the first bind.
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
        let (active, tables) = self.phase.parts();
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

impl<F: JoltField, K: Phase<F>, S: PrecommittedScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceReduction<F, K, S>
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
            let (active, tables) = self.phase.parts();
            if is_active(active, round) {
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

impl<F: JoltField, K: Phase<F> + 'static, S: PrecommittedScanner<F>> SumcheckKernel<F>
    for DeviceReduction<F, K, S>
{
    type Relation = K::Relation;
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
