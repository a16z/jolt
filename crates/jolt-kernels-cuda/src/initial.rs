use std::any::type_name;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::InitialValue;
use jolt_kernels::opening::{RamInitialOpening, RamInitialOpeningEvaluation};
use jolt_kernels::{KernelError, ProofSession};
use jolt_poly::TensorEqTable;
use jolt_witness::JoltWitnessPlane;

use crate::abi::InitialKernels;
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{download, Buffer, THREADS};
use crate::slot::{device_error, Decline, Plan, PlanContext, TracePlan, TraceUse};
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
}

pub(crate) struct InitialRequest {
    advice: Arc<[Advice]>,
    worker: usize,
    workers: usize,
}

impl Advice {
    fn split(vars: usize, workers: usize) -> usize {
        (vars / 2).max(workers.ilog2() as usize).min(vars)
    }

    fn plan(cx: PlanContext, vars: usize) -> Result<Plan, Decline> {
        if vars >= u32::BITS as usize {
            return Err(Decline::UnsupportedShape(
                "initial RAM advice grid does not fit",
            ));
        }
        // Each worker evaluates its shards sequentially. The largest domain
        // bounds both the active worker set and every local buffer.
        let split = Self::split(vars, cx.workers);
        let outer = 1usize << split;
        let width = 1usize << (vars - split);
        let active = cx.workers.min(outer);
        let high = outer / active;
        let words = width * high;
        let fields = words + width + high + words.div_ceil(THREADS as usize) + 1;
        cx.plan(TraceUse::AddressOnly, |worker| {
            if worker < active {
                fields * size_of::<<Scalar as AbiType>::Device>()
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
                    let split = Advice::split(point.len(), workers);
                    advice.push(Advice {
                        values: table,
                        eq: TensorEqTable::new_with_scaling_and_split(point, Scalar::one(), split),
                    });
                    None
                }
            });
        }

        let advice: Arc<[Advice]> = advice.into();
        let requests = (0..workers).map(|worker| InitialRequest {
            advice: Arc::clone(&advice),
            worker,
            workers,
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
        for advice in request.advice.iter() {
            let inner = advice.eq.e_in();
            let outer = advice.eq.e_out();
            let high = outer.len().div_ceil(request.workers);
            let Some(chunk) = outer.chunks_exact(high).nth(request.worker) else {
                answers.push(Scalar::zero());
                continue;
            };
            let words = inner.len() * high;
            let values = advice
                .values
                .chunks_exact(words)
                .nth(request.worker)
                .ok_or(CudaError::Contract {
                    operation: "initial RAM advice shard",
                    violation: Violation::LengthMismatch {
                        from: advice.values.len(),
                        to: inner.len() * outer.len(),
                    },
                })?;
            let packed: Vec<_> = values
                .iter()
                .chain(inner)
                .chain(chunk)
                .copied()
                .map(AbiType::to_device)
                .collect();
            let mut input = Buffer::alloc(stream, packed.len())?;
            input.copy_in(stream, 0, &packed)?;
            let n = dimension(words)?;
            let blocks = n.div_ceil(THREADS);
            let mut partials = Buffer::alloc(stream, blocks as usize)?;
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
