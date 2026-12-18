#[cfg(feature = "akita")]
use super::LazyFusedInc;
use super::{
    round_poly_from_skipped_evals, BytecodeCycleInput, BytecodeReadRafCycle, ConcreteSumcheck,
    CycleKernel, CycleRows, EqPrefix, JoltField, JoltOpeningId, KernelError, LazyFoldedRa,
    LazyRows, Polynomial, ProveRounds, ProverInputs, RoundProgress, SumcheckInputClaims,
    SumcheckKernel, SumcheckKernelError, SumcheckOutputClaims, UnivariatePoly,
};
use crate::MaybeAllocative;

pub enum BytecodeCycleStep<F> {
    /// Samples at zero and 2 through degree.
    Samples(Vec<F>),
    /// Current RA columns, C, and (Akita) the fused coefficient and increment.
    Columns(Vec<Vec<F>>),
}

pub trait BytecodeCycleScanner<F: JoltField>: MaybeAllocative + Send + Sized + 'static {
    fn start(&self, input: &BytecodeCycleInput<F>) -> Result<(), KernelError<F>>;
    fn step(
        &self,
        bind: Option<F>,
        pairs: usize,
    ) -> Result<BytecodeCycleStep<F>, SumcheckKernelError<F>>;

    fn prepare(
        self,
        inputs: ProverInputs<'_, F, BytecodeReadRafCycle<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = BytecodeReadRafCycle<F>>>, KernelError<F>>
    {
        let input = BytecodeCycleInput::new(&inputs)?;
        self.start(&input)?;
        Ok(Box::new(DeviceBytecodeCycle {
            rounds: inputs.relation.rounds(),
            next_round: 0,
            degree: inputs.relation.degree(),
            state: State::Device {
                scanner: self,
                output_openings: input.output_openings,
            },
        }))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum State<F: JoltField, S> {
    Device {
        scanner: S,
        #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
        output_openings: Vec<JoltOpeningId>,
    },
    Host(Box<CycleKernel<F>>),
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct DeviceBytecodeCycle<F: JoltField, S> {
    rounds: usize,
    next_round: usize,
    degree: usize,
    state: State<F, S>,
}

impl<F: JoltField, S: BytecodeCycleScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceBytecodeCycle<F, S>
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
        if round != self.next_round || round >= self.rounds || bind.is_some() != (round > 0) {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "bytecode cycle round order",
            });
        }
        let poly = match &mut self.state {
            State::Host(inner) => inner.prove_round(bind, round, previous_claim)?,
            State::Device {
                scanner,
                output_openings,
            } => {
                let pairs = 1usize << (self.rounds - round - 1);
                match scanner.step(bind, pairs)? {
                    BytecodeCycleStep::Samples(evals) => {
                        if evals.len() != self.degree {
                            return Err(SumcheckKernelError::InvariantViolation {
                                reason: "wrong bytecode cycle sample count",
                            });
                        }
                        round_poly_from_skipped_evals(&evals, previous_claim)
                    }
                    BytecodeCycleStep::Columns(mut columns) => {
                        let error = || SumcheckKernelError::InvariantViolation {
                            reason: "bytecode cycle gather dimensions",
                        };
                        if columns.iter().any(|col| col.len() != 2 * pairs) {
                            return Err(error());
                        }
                        #[cfg(feature = "akita")]
                        let fused_inc = LazyFusedInc::Prefix {
                            values: columns.pop().ok_or_else(error)?,
                            tail: F::zero(),
                        };
                        #[cfg(feature = "akita")]
                        let fused_combined = EqPrefix::from_evals(columns.pop().ok_or_else(error)?);
                        let combined = EqPrefix::from_evals(columns.pop().ok_or_else(error)?);
                        if columns.len() != output_openings.len() {
                            return Err(error());
                        }
                        let mut progress = RoundProgress::new(self.rounds);
                        for _ in 0..round {
                            progress.advance();
                        }
                        let mut inner = Box::new(CycleKernel {
                            progress,
                            degree: self.degree,
                            rows: CycleRows::Lazy(LazyRows {
                                ra: LazyFoldedRa::Dense(
                                    columns.into_iter().map(Polynomial::new).collect(),
                                ),
                                #[cfg(feature = "akita")]
                                fused_inc,
                            }),
                            combined,
                            #[cfg(feature = "akita")]
                            fused_combined,
                            output_openings: std::mem::take(output_openings),
                        });
                        // The gather includes this round's bind.
                        let poly = inner.prove_round(None, round, previous_claim)?;
                        self.state = State::Host(inner);
                        poly
                    }
                }
            }
        };
        self.next_round += 1;
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        if let State::Host(inner) = &mut self.state {
            if self.next_round == self.rounds {
                inner.finish_rounds(bind)?;
                self.next_round += 1;
                return Ok(());
            }
        }
        Err(SumcheckKernelError::InvariantViolation {
            reason: "bytecode cycle incomplete or already bound",
        })
    }
}

impl<F: JoltField, S: BytecodeCycleScanner<F>> SumcheckKernel<F> for DeviceBytecodeCycle<F, S> {
    type Relation = BytecodeReadRafCycle<F>;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        match &mut self.state {
            State::Host(inner) => inner.output_claims(inputs),
            State::Device { .. } => Err(SumcheckKernelError::NotFullyBound {
                remaining: self.rounds - self.next_round.saturating_sub(1),
            }),
        }
    }
}
