#[cfg(all(feature = "field-inline", feature = "akita"))]
use super::FieldBytecodeLeg;
use super::{
    round_poly_from_skipped_evals, AddressGeometry, BytecodeReadRafAddressPhase,
    BytecodeReadRafAddressPhaseOutputClaims, ConcreteSumcheck, IdentityPolynomial, JoltField,
    JoltWitnessPlane, KernelError, MultilinearEvaluation, ProveRounds, ProverInputs, StageVal,
    SumcheckInputClaims, SumcheckKernel, SumcheckKernelError, SumcheckOutputClaims, UnivariatePoly,
};
use crate::MaybeAllocative;
use std::ops::Range;

pub struct BytecodeAddressTerm<'a, F> {
    pub cycle: &'a [F],
    pub weight: F,
    pub raf: F,
    pub values: &'a [F],
    pub complement: bool,
}

pub struct BytecodeAddressInput<'a, F> {
    pub terms: Vec<BytecodeAddressTerm<'a, F>>,
    /// These terms use FusedInc as a row weight.
    pub fused: Range<usize>,
    pub addresses: usize,
    pub entry_index: usize,
    pub entry_weight: F,
}

pub trait BytecodeAddressScanner<F: JoltField>: Send + MaybeAllocative + Sized + 'static {
    fn start(&self, input: BytecodeAddressInput<'_, F>) -> Result<(), KernelError<F>>;
    fn sample(&self, bind: Option<F>, pairs: usize) -> Result<[F; 2], SumcheckKernelError<F>>;

    /// Bound inner product, then each bound stage value including its RAF addend.
    fn finish(&self, bind: F) -> Result<Vec<F>, SumcheckKernelError<F>>;

    fn prepare(
        self,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, BytecodeReadRafAddressPhase<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafAddressPhase<F>>>, KernelError<F>>
    {
        let geometry = AddressGeometry::new(witness, &inputs)?;
        let mut terms = Vec::new();
        let mut openings = vec![None; geometry.values.len()];
        let stages = geometry.stage_values.len();
        for (stage, (point, &value)) in geometry
            .stage_cycle_points
            .iter()
            .chain(geometry.fused_cycle_points)
            .zip(&geometry.stage_values)
            .enumerate()
        {
            let (index, complement) = match value {
                StageVal::Table(i) => (i, false),
                StageVal::Complement(i) => (i, true),
            };
            if !complement && openings[index].is_none() {
                openings[index] = Some((stage, geometry.raf_weights[stage]));
            }
            terms.push(BytecodeAddressTerm {
                cycle: point,
                weight: geometry.gamma_powers[stage],
                raf: geometry.raf_weights[stage],
                values: geometry.values[index].evals(),
                complement,
            });
        }
        #[cfg(feature = "field-inline")]
        {
            #[cfg(feature = "akita")]
            openings.extend(FieldBytecodeLeg::ORDER.map(|wire| {
                geometry
                    .active_legs
                    .iter()
                    .position(|(stage, _, _)| *stage == wire.stage())
                    .map(|index| (stages + index, F::zero()))
            }));
            for (stage, values, point) in &geometry.active_legs {
                terms.push(BytecodeAddressTerm {
                    cycle: point,
                    weight: geometry.gamma_powers[*stage],
                    raf: F::zero(),
                    values: values.evals(),
                    complement: false,
                });
            }
        }
        if !inputs.relation.committed_program() {
            openings.clear();
        }
        let count = terms.len();
        self.start(BytecodeAddressInput {
            terms,
            fused: geometry.stage_cycle_points.len()..stages,
            addresses: geometry.addresses,
            entry_index: inputs.relation.entry_bytecode_index(),
            entry_weight: geometry.gamma_powers[stages + 2],
        })?;
        Ok(Box::new(DeviceBytecodeAddress {
            scanner: self,
            count,
            openings,
            rounds: inputs.relation.rounds(),
            next_round: 0,
            challenges: Vec::new(),
            bound: None,
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct DeviceBytecodeAddress<F: JoltField, S> {
    scanner: S,
    count: usize,
    openings: Vec<Option<(usize, F)>>,
    rounds: usize,
    next_round: usize,
    challenges: Vec<F>,
    bound: Option<Vec<F>>,
}

impl<F: JoltField, S: BytecodeAddressScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceBytecodeAddress<F, S>
{
    fn num_rounds(&self) -> usize {
        self.rounds
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        if round >= self.rounds || round != self.next_round || bind.is_some() != (round != 0) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "bytecode address round order",
            });
        }
        let evals = self.scanner.sample(bind, 1 << (self.rounds - round - 1))?;
        self.challenges.extend(bind);
        self.next_round += 1;
        Ok(round_poly_from_skipped_evals(&evals, previous_claim))
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if self.next_round != self.rounds || self.bound.is_some() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "bytecode address incomplete or already bound",
            });
        }
        let bound = self.scanner.finish(bind)?;
        if bound.len() != self.count + 1 {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "wrong number of bound bytecode stage terms",
            });
        }
        self.challenges.push(bind);
        self.challenges.reverse();
        self.bound = Some(bound);
        Ok(())
    }
}

impl<F: JoltField, S: BytecodeAddressScanner<F>> SumcheckKernel<F> for DeviceBytecodeAddress<F, S> {
    type Relation = BytecodeReadRafAddressPhase<F>;
    #[cfg_attr(
        not(feature = "field-inline"),
        expect(
            clippy::useless_conversion,
            reason = "field-inline selects composed claims"
        )
    )]
    fn output_claims(
        &mut self,
        _: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        let bound = self
            .bound
            .as_ref()
            .ok_or(SumcheckKernelError::NotFullyBound {
                remaining: self.rounds - self.challenges.len(),
            })?;
        // Weights multiply the pushforwards only. Subtracting RAF recovers
        // the committed raw values even if the batching gamma was zero.
        let int = IdentityPolynomial::new(self.rounds).evaluate(&self.challenges);
        let val_stages = self
            .openings
            .iter()
            .map(|term| term.map_or(F::zero(), |(stage, raf)| bound[stage + 1] - raf * int))
            .collect();
        Ok(BytecodeReadRafAddressPhaseOutputClaims {
            intermediate: bound[0],
            val_stages,
        }
        .into())
    }
}
