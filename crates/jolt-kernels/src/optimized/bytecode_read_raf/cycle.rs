#[cfg(feature = "akita")]
use super::LazyFusedInc;
use super::{
    round_poly_from_skipped_evals, BytecodeCycleInput, BytecodeReadRafCycle, ConcreteSumcheck,
    CycleKernel, CycleRows, EqPrefix, JoltField, JoltOpeningId, KernelError, LazyFoldedRa,
    LazyRows, Polynomial, ProveRounds, ProverInputs, RoundProgress, SumcheckInputClaims,
    SumcheckKernel, SumcheckKernelError, SumcheckOutputClaims, UnivariatePoly,
};
use crate::optimized::support::RoundOrder;
use crate::MaybeAllocative;

const UNGATHERED: &str = "bytecode cycle columns never reached the host";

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
            rounds: RoundOrder::new(inputs.relation.rounds()),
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
    rounds: RoundOrder,
    degree: usize,
    state: State<F, S>,
}

impl<F: JoltField, S: BytecodeCycleScanner<F>> ProveRounds<F, SumcheckKernelError<F>>
    for DeviceBytecodeCycle<F, S>
{
    fn num_rounds(&self) -> usize {
        self.rounds.progress().total()
    }

    fn prove_round(
        &mut self,
        bind: Option<F>,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckKernelError<F>> {
        self.rounds.check_round(bind.is_some(), round)?;
        let total = self.rounds.progress().total();
        let poly = match &mut self.state {
            State::Host(inner) => inner.prove_round(bind, round, previous_claim)?,
            State::Device {
                scanner,
                output_openings,
            } => {
                let pairs = 1usize << (total - round - 1);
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
                        let mut progress = RoundProgress::new(total);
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
        if bind.is_some() {
            self.rounds.advance();
        }
        self.rounds.record_message();
        Ok(poly)
    }

    fn finish_rounds(&mut self, bind: F) -> Result<(), SumcheckKernelError<F>> {
        self.rounds.check_final_bind()?;
        let State::Host(inner) = &mut self.state else {
            return Err(SumcheckKernelError::InvariantViolation { reason: UNGATHERED });
        };
        inner.finish_rounds(bind)?;
        self.rounds.advance();
        Ok(())
    }
}

impl<F: JoltField, S: BytecodeCycleScanner<F>> SumcheckKernel<F> for DeviceBytecodeCycle<F, S> {
    type Relation = BytecodeReadRafCycle<F>;
    fn output_claims(
        &mut self,
        inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<SumcheckOutputClaims<F, Self::Relation>, SumcheckKernelError<F>> {
        self.rounds.progress().require_complete()?;
        let State::Host(inner) = &mut self.state else {
            return Err(SumcheckKernelError::InvariantViolation { reason: UNGATHERED });
        };
        inner.output_claims(inputs)
    }
}
