use std::any::type_name;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{Decline, InitialValue};
use jolt_kernels::opening::{RamInitialOpening, RamInitialOpeningEvaluation};
use jolt_kernels::{KernelError, ProofSession};
use jolt_poly::{split_eq_vars, TensorEqTable};
use jolt_witness::JoltWitnessPlane;

use crate::abi::InitialKernels;
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{download, Buffer, THREADS};
use crate::slot::{device_error, Plan, PlanContext, TracePlan, TraceUse};
use crate::{CudaBackend, CudaConfig, Scalar};

type Evaluator = Box<dyn RamInitialOpeningEvaluation<Scalar>>;
type Opening<'a> = RamInitialOpening<'a, Scalar>;

pub(crate) struct CudaInitial {
    runtime: Arc<Runtime>,
    config: CudaConfig,
    fallback: Evaluator,
}

impl CudaBackend {
    pub(crate) fn initial(&self, fallback: Evaluator) -> Evaluator {
        Box::new(CudaInitial {
            runtime: Arc::clone(&self.runtime),
            config: self.config.clone(),
            fallback,
        })
    }
}

struct Advice {
    values: Vec<Scalar>,
    eq: TensorEqTable<Scalar>,
    shard: AdviceShard,
}

pub(crate) struct InitialRequest {
    advice: Arc<[Advice]>,
    worker: usize,
}

#[derive(Clone, Copy)]
struct AdviceShard {
    split: usize,
    width: usize,
    high: usize,
    active: usize,
}

impl AdviceShard {
    fn new(vars: usize, workers: usize) -> Self {
        let high = split_eq_vars(vars).high;
        let split = high.max(workers.ilog2() as usize).min(vars);
        let outer = 1usize << split;
        let active = workers.min(outer);
        Self {
            split,
            width: 1usize << (vars - split),
            high: outer / active,
            active,
        }
    }

    fn words(self) -> usize {
        self.width * self.high
    }

    fn blocks(self) -> usize {
        self.words().div_ceil(THREADS as usize)
    }

    /// The device scalars `InitialKernels::evaluate` allocates for one shard.
    fn fields(self) -> usize {
        self.words() + self.width + self.high + self.blocks() + 1
    }
}

impl Advice {
    fn plan(cx: PlanContext, vars: usize) -> Result<Plan, Decline> {
        if vars >= u32::BITS as usize {
            return Err(Decline::UnsupportedShape(
                "initial RAM advice grid does not fit",
            ));
        }
        // Each worker evaluates its shards sequentially. The largest domain
        // bounds both the active worker set and every local buffer.
        let shard = AdviceShard::new(vars, cx.workers);
        let bytes = shard.fields() * size_of::<<Scalar as AbiType>::Device>();
        cx.plan(TraceUse::AddressOnly, |worker| {
            if worker < shard.active {
                bytes
            } else {
                0
            }
        })
    }
}

impl RamInitialOpeningEvaluation<Scalar> for CudaInitial {
    fn evaluate(
        &self,
        session: &mut ProofSession,
        openings: &[Opening<'_>],
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        self.evaluate_with_implementation(session, openings, witness)
            .map(|(values, _)| values)
    }

    fn evaluate_with_implementation(
        &self,
        session: &mut ProofSession,
        openings: &[Opening<'_>],
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<(Vec<Scalar>, &'static str), KernelError<Scalar>> {
        let Some(vars) = openings
            .iter()
            .filter_map(|opening| match opening {
                Opening::Advice { point, .. } => Some(point.len()),
                Opening::ProgramImage { .. } => None,
            })
            .max()
        else {
            self.runtime.check_active().map_err(device_error)?;
            return self
                .fallback
                .evaluate_with_implementation(session, openings, witness);
        };
        let decision = self
            .config
            .admit_trace(&self.runtime, session, witness, |cx| Advice::plan(cx, vars))?;
        let TracePlan::Admitted(plan) = decision else {
            return self
                .fallback
                .evaluate_with_implementation(session, openings, witness);
        };
        let trace = ResidentTrace::acquire(&self.runtime, session, plan)?;
        let workers = trace.workers();
        let mut advice = Vec::new();
        let mut results = Vec::with_capacity(openings.len());
        for opening in openings {
            results.push(match opening.resolve(witness)? {
                InitialValue::Image(value) => Some(value),
                InitialValue::Advice { table, point } => {
                    let shard = AdviceShard::new(point.len(), workers);
                    advice.push(Advice {
                        values: table,
                        eq: TensorEqTable::new_with_scaling_and_split(
                            point,
                            Scalar::one(),
                            shard.split,
                        ),
                        shard,
                    });
                    None
                }
            });
        }

        let advice: Arc<[Advice]> = advice.into();
        let requests = (0..workers).map(|worker| InitialRequest {
            advice: Arc::clone(&advice),
            worker,
        });
        let mut sums = vec![Scalar::zero(); advice.len()];
        for shard in trace.initial(requests).map_err(device_error)? {
            if shard.len() != sums.len() {
                return Err(KernelError::InvariantViolation {
                    reason: "incorrect initial RAM advice count",
                });
            }
            for (sum, partial) in sums.iter_mut().zip(shard) {
                *sum += partial;
            }
        }
        let mut sums = sums.into_iter();
        let values = results
            .into_iter()
            .map(|image| {
                image
                    .or_else(|| sums.next())
                    .ok_or(KernelError::InvariantViolation {
                        reason: "missing initial RAM advice value",
                    })
            })
            .collect::<Result<_, _>>()?;
        Ok((values, type_name::<Self>()))
    }
}

impl InitialKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed kernel module")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/initial.fatbin"));
        // SAFETY: initial.cu includes the generated prototypes for both fields.
        unsafe { Module::load(context, IMAGE) }
    }

    #[expect(unsafe_code, reason = "typed launches over checked slices")]
    pub(crate) fn evaluate(
        &self,
        context: &Context,
        request: InitialRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let mut answers = Vec::with_capacity(request.advice.len());
        let mismatch = |from: usize, to: usize| CudaError::Contract {
            operation: "initial RAM advice shard",
            violation: Violation::LengthMismatch { from, to },
        };
        for advice in request.advice.iter() {
            let shard = advice.shard;
            if request.worker >= shard.active {
                answers.push(Scalar::zero());
                continue;
            }
            let inner = advice.eq.e_in();
            let outer = advice.eq.e_out();
            if inner.len() != shard.width {
                return Err(mismatch(inner.len(), shard.width));
            }
            let chunk = outer
                .chunks_exact(shard.high)
                .nth(request.worker)
                .ok_or_else(|| mismatch(outer.len(), shard.active * shard.high))?;
            let values = advice
                .values
                .chunks_exact(shard.words())
                .nth(request.worker)
                .ok_or_else(|| mismatch(advice.values.len(), shard.active * shard.words()))?;
            let packed: Vec<_> = values
                .iter()
                .chain(inner)
                .chain(chunk)
                .copied()
                .map(AbiType::to_device)
                .collect();
            let mut input = Buffer::alloc(stream, packed.len())?;
            input.copy_in(stream, 0, &packed)?;
            let n = dimension(shard.words())?;
            let blocks = dimension(shard.blocks())?;
            let mut partials = Buffer::alloc(stream, shard.blocks())?;
            let mut out = Buffer::alloc(stream, 1)?;
            // SAFETY: inner and chunk are power-of-two factors of this
            // coefficient slice. Each block writes one distinct partial.
            unsafe {
                self.initial_advice.launch(
                    stream,
                    Grid::new(blocks, THREADS),
                    &input,
                    n,
                    inner.len().ilog2(),
                    &mut partials,
                )?;
                self.initial_reduce.launch(
                    stream,
                    Grid::new(1, THREADS),
                    &partials,
                    blocks,
                    &mut out,
                )?;
            }
            answers.extend(download(stream, &out, 1)?);
        }
        Ok(answers)
    }
}

#[cfg(test)]
mod tests {
    use super::AdviceShard;

    #[test]
    fn advice_shards_cover_the_domain_and_the_largest_bounds_smaller_ones() {
        for workers in [1, 2, 4, 8] {
            for vars in 0..u32::BITS as usize {
                let shard = AdviceShard::new(vars, workers);
                assert_eq!(shard.active * shard.words(), 1usize << vars);
                assert_eq!(shard.active * shard.high, 1usize << shard.split);
                for smaller in (0..vars).map(|small| AdviceShard::new(small, workers)) {
                    assert!(smaller.active <= shard.active);
                    assert!(smaller.fields() <= shard.fields());
                }
            }
        }
    }
}
