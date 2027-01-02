use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{Decline, RamRafScanner};
use jolt_kernels::{KernelError, ProofSession, ProverInputs};
use jolt_poly::{EqPolynomial, TensorEqTable};
use jolt_verifier::stages::stage2::ram_raf_evaluation::RamRafEvaluation;
use jolt_witness::JoltWitnessPlane;

use crate::abi::RafKernels;
use crate::prefix::{dimension, MIN_CYCLES};
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{download, upload, Buffer, BUCKET_SLOTS, THREADS};
use crate::slot::{device_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct Raf;
type Relation = RamRafEvaluation<Scalar>;

// Two equally sized low factors leave the high factor shardable.
fn low_bits(log_t: usize, local: usize) -> usize {
    ((log_t + 1) / 3).min(local.ilog2() as usize / 2)
}

fn sum_slots(words: usize) -> usize {
    words * BUCKET_SLOTS + 1
}

impl DeviceKernel<Relation> for Raf {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        let log_t = inputs.relation.tau_low().len();
        let log_k = inputs.relation.ram_log_k();
        if !cycles.is_power_of_two() || cycles.ilog2() as usize != log_t {
            return Err(Decline::UnsupportedShape("RAM RAF trace domain mismatch"));
        }
        let local = cycles / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        if local > u32::MAX as usize || log_k >= 32 {
            return Err(Decline::UnsupportedShape("RAM RAF grid does not fit"));
        }
        let words = 1usize << log_k;
        let width = 1usize << low_bits(log_t, local);
        let fields = 2 * width + local / (width * width) + words + 1;
        cx.trace(
            fields * size_of::<<Scalar as AbiType>::Device>() + sum_slots(words) * size_of::<u64>(),
        )
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        CudaRafScanner {
            trace: ResidentTrace::acquire(runtime, session, plan)?,
            lowest: witness
                .program_preprocessing()
                .memory_layout
                .get_lowest_address(),
        }
        .prepare(inputs)
    }
}

struct CudaRafScanner {
    trace: Arc<ResidentTrace>,
    lowest: u64,
}

pub(crate) struct RafRequest {
    weights: Vec<Scalar>,
    width: usize,
    words: usize,
    lowest: u64,
}

impl RamRafScanner<Scalar> for CudaRafScanner {
    fn fold(self, tau_low: &[Scalar], words: usize) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        let workers = self.trace.workers();
        let bits = low_bits(tau_low.len(), self.trace.cycles / workers);
        let (high, low) = tau_low.split_at(tau_low.len() - 2 * bits);
        let high_eq = EqPolynomial::<Scalar>::evals(high, None);
        let eq = TensorEqTable::new_with_scaling_and_split(low, Scalar::one(), bits);
        let height = high_eq.len() / workers;
        let requests = high_eq.chunks_exact(height).map(|shard| RafRequest {
            weights: eq
                .e_in()
                .iter()
                .chain(eq.e_out())
                .chain(shard)
                .copied()
                .collect(),
            width: eq.e_in().len(),
            words,
            lowest: self.lowest,
        });
        let shards = self.trace.raf(requests).map_err(device_error)?;
        let mut result: Option<Vec<Scalar>> = None;
        for mut shard in shards {
            if shard.len() != words + 1 {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong RAM RAF shard length",
                });
            }
            if shard.pop() != Some(Scalar::zero()) {
                return Err(KernelError::InvariantViolation {
                    reason: "RAM access address remapped beyond ram_K",
                });
            }
            if let Some(values) = &mut result {
                for (value, partial) in values.iter_mut().zip(shard) {
                    *value += partial;
                }
            } else {
                result = Some(shard);
            }
        }
        result.ok_or(KernelError::InvariantViolation {
            reason: "missing RAM RAF shards",
        })
    }
}

impl RafKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed kernel module")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/raf.fatbin"));
        // SAFETY: raf.cu includes the generated RafKernels ABI for both fields.
        unsafe { Module::load(context, IMAGE) }
    }

    #[expect(unsafe_code, reason = "typed launches over checked dimensions")]
    pub(crate) fn scan(
        &self,
        context: &Context,
        rows: &DeviceRows,
        request: RafRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let RafRequest {
            weights,
            width,
            words,
            lowest,
        } = request;
        let stream = context.stream(Lane::Compute);
        let live = rows.len();
        if !width.is_power_of_two() || width.ilog2() >= 16 {
            return Err(CudaError::Contract {
                operation: "RAM RAF equality factor width",
                violation: Violation::LaunchDimension { len: width },
            });
        }
        let needed = 2 * width + live.div_ceil(width * width);
        if weights.len() < needed {
            return Err(CudaError::Contract {
                operation: "RAM RAF equality weights",
                violation: Violation::LengthMismatch {
                    from: weights.len(),
                    to: needed,
                },
            });
        }
        let live = dimension(live)?;
        let n = dimension(words)?;
        let grid = Grid::new(n.div_ceil(THREADS), THREADS);
        let eq = upload(stream, &weights)?;
        let mut sums = DeviceBuffer::alloc(stream, sum_slots(words))?;
        let mut out = Buffer::alloc(stream, words + 1)?;
        // SAFETY: live covers complete rows with all factors present. Every
        // bucket and the trailing status slot are cleared before scattering.
        unsafe {
            self.raf_clear.launch(stream, grid, n, &mut sums)?;
            if live != 0 {
                self.raf_scatter.launch(
                    stream,
                    Grid::new(live.div_ceil(THREADS), THREADS),
                    rows.values(),
                    rows.ids(),
                    rows.tails(),
                    live,
                    lowest,
                    n,
                    &eq,
                    width.ilog2(),
                    &mut sums,
                )?;
            }
            self.raf_reduce.launch(stream, grid, n, &sums, &mut out)?;
        }
        download(stream, &out, words + 1)
    }
}
