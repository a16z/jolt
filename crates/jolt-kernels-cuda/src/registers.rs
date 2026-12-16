use std::sync::Arc;

use bytemuck::Zeroable;
use jolt_cuda::{
    AbiType, Context, CudaError, CudaField, DeviceBuffer, Grid, Lane, Module, Violation,
};
use jolt_field::Zero;
use jolt_kernels::__device::{
    registers_suffix_vars, Decline, OptimizedRegistersClaimReduction, RegistersScanner,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::registers_claim_reduction::RegistersClaimReduction;

use crate::abi::RegistersKernels;
use crate::resident::{ResidentTrace, Runtime};
use crate::slot::{device_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/registers.fatbin"));
const MIN_CYCLES: usize = 512;
const THREADS: u32 = 256;
const MAX_Q_TILES: usize = 64;

// `DeviceGang::validate_size` admits only power-of-two gangs and `plan`
// declines a height below the gang size, so each worker owns a power-of-two
// number of high indices and the tiles divide it exactly.
fn q_partials(width: usize, high: usize) -> usize {
    width * high.min(MAX_Q_TILES)
}

pub(crate) struct Registers;
type Relation = RegistersClaimReduction<Scalar>;

impl DeviceKernel<Relation> for Registers {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        let log_t = inputs.relation.rounds();
        if log_t != cycles.ilog2() as usize {
            return Err(Decline::UnsupportedShape(
                "registers domain differs from the trace",
            ));
        }
        if cycles / cx.workers < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let height = 1usize << registers_suffix_vars(log_t);
        let width = cycles / height;
        if width > i32::MAX as usize || height < cx.workers {
            return Err(Decline::UnsupportedShape("registers grid does not fit"));
        }
        let local = height / cx.workers;
        let q = local + q_partials(width, local);
        let fold = width + 3 * local;
        cx.trace(q.max(fold) * size_of::<<Scalar as AbiType>::Device>())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedRegistersClaimReduction::with_scanner(inputs, |_| {
            Ok(CudaRegistersScanner(ResidentTrace::acquire(
                runtime, session, plan,
            )?))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaRegistersScanner(pub Arc<ResidentTrace>);

pub(crate) enum Scan {
    Q {
        weights: Vec<Scalar>,
        width: usize,
        gamma: Scalar,
        gamma_sq: Scalar,
    },
    Fold {
        weights: Arc<[Scalar]>,
        high: usize,
    },
}

impl RegistersScanner<Scalar> for CudaRegistersScanner {
    fn build_q(
        &self,
        eq_suffix: &[Scalar],
        gamma: Scalar,
        gamma_sq: Scalar,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
        let trace = &self.0;
        let width = trace.cycles / eq_suffix.len();
        let scans = eq_suffix
            .chunks_exact(eq_suffix.len() / trace.workers())
            .map(|weights| Scan::Q {
                weights: weights.to_vec(),
                width,
                gamma,
                gamma_sq,
            });
        let mut q = vec![Scalar::zero(); width];
        for partial in trace.scan(scans).map_err(device_error)? {
            for (sum, value) in q.iter_mut().zip(partial) {
                *sum += value;
            }
        }
        Ok(q)
    }

    fn fold(
        &self,
        _: &[Scalar],
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; 3]>, SumcheckKernelError<Scalar>> {
        let trace = &self.0;
        let high = trace.cycles / trace.workers() / eq_prefix.len();
        let weights: Arc<[Scalar]> = eq_prefix.into();
        let scans = (0..trace.workers()).map(|_| Scan::Fold {
            weights: Arc::clone(&weights),
            high,
        });
        let mut folds = Vec::with_capacity(high * trace.workers());
        let shards = trace
            .scan(scans)
            .map_err(|error| SumcheckKernelError::ComputeBackend {
                backend: "cuda",
                message: error.to_string(),
            })?;
        for shard in shards {
            folds.extend_from_slice(shard.as_chunks::<3>().0);
        }
        Ok(folds)
    }
}

impl<F: CudaField> RegistersKernels<F> {
    #[expect(unsafe_code, reason = "load the embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: build.rs emits this fatbin from registers.cu, which includes
        // the generated prototypes. The two compiled fields use their CudaField ABI.
        unsafe { Module::load(context, IMAGE) }
    }
}

impl RegistersKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed launches with checked buffers")]
    pub(crate) fn scan(
        &self,
        context: &Context,
        rows: &DeviceBuffer<u8>,
        scan: Scan,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let weights: &[Scalar] = match &scan {
            Scan::Q { weights, .. } => weights,
            Scan::Fold { weights, .. } => weights,
        };
        let dimension = |n| {
            u32::try_from(n).map_err(|_| CudaError::Contract {
                operation: "registers grid",
                violation: Violation::LaunchDimension { len: n },
            })
        };
        let terms = dimension(weights.len())?;
        let live = (rows.len() / size_of::<JoltTraceRow>()) as u64;
        let weights: Vec<_> = weights.iter().copied().map(AbiType::to_device).collect();
        let mut eq = DeviceBuffer::alloc(stream, weights.len())?;
        eq.copy_in(stream, 0, &weights)?;
        let (out, outputs) = match scan {
            Scan::Q {
                width,
                gamma,
                gamma_sq,
                ..
            } => {
                let partials = q_partials(width, weights.len());
                let tiles = dimension(partials / width)?;
                let mut out = DeviceBuffer::alloc(stream, partials)?;
                let grid = Grid::new(dimension(partials.div_ceil(THREADS as usize))?, THREADS);
                let columns = dimension(width)?;
                // SAFETY: tiles divide eq.len() exactly. Each thread owns one
                // (tile, low) partial and live bounds its row reads. The next
                // launch on this stream reduces disjoint columns in place.
                unsafe {
                    self.registers_q.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        &eq,
                        columns.ilog2(),
                        tiles,
                        terms / tiles,
                        gamma,
                        gamma_sq,
                        &mut out,
                    )?;
                    self.registers_q_reduce.launch(
                        stream,
                        Grid::new(columns.div_ceil(THREADS), THREADS),
                        columns,
                        tiles,
                        &mut out,
                    )?;
                }
                (out, width)
            }
            Scan::Fold { high, .. } => {
                let grid = Grid::new(dimension(high)?, THREADS);
                let mut out = DeviceBuffer::alloc(stream, 3 * high)?;
                // SAFETY: live bounds the row reads, terms is eq.len(), and
                // each full-warp block owns three outputs.
                unsafe {
                    self.registers_fold
                        .launch(stream, grid, rows, live, &eq, terms, &mut out)?;
                }
                (out, 3 * high)
            }
        };
        let mut bits = vec![Zeroable::zeroed(); outputs];
        out.copy_out_bits(stream, 0, &mut bits)?;
        bits.into_iter().map(Scalar::read).collect()
    }
}
