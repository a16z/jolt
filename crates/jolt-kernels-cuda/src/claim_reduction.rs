use std::sync::Arc;

use bytemuck::Zeroable;
use jolt_cuda::{AbiType, Context, CudaError, CudaField, DeviceBuffer, Grid, Lane, Module};
use jolt_field::{Ring, Zero};
use jolt_kernels::__device::claim_reduction_suffix_vars;
use jolt_kernels::{KernelError, SumcheckKernelError};

use crate::abi::ClaimReductionKernels;
use crate::prefix::{dimension, q_partials, PrefixFold, THREADS};
use crate::resident::{DeviceRows, ResidentTrace};
use crate::slot::{device_error, Decline, Plan, PlanContext};
use crate::Scalar;

pub(crate) const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/claim_reduction.fatbin"));

#[derive(Clone, Copy)]
pub(crate) enum Reduction {
    Registers,
    Instruction,
}

impl Reduction {
    fn columns(self) -> usize {
        match self {
            Self::Registers => 3,
            Self::Instruction => 5,
        }
    }

    pub(crate) fn fold_plan(self, log_t: usize) -> PrefixFold {
        PrefixFold {
            suffix_vars: claim_reduction_suffix_vars(log_t),
            columns: self.columns(),
        }
    }

    pub(crate) fn plan(self, cx: PlanContext, log_t: usize) -> Result<Plan, Decline> {
        cx.prefix(log_t, 1, self.fold_plan(log_t))
    }
}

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

impl Reduction {
    pub(crate) fn build_q(
        self,
        trace: &ResidentTrace,
        eq_suffix: &[Scalar],
        gamma: Scalar,
        gamma_sq: Scalar,
    ) -> Result<Vec<Scalar>, KernelError<Scalar>> {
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
        for partial in trace.scan(self, scans).map_err(device_error)? {
            for (sum, value) in q.iter_mut().zip(partial) {
                *sum += value;
            }
        }
        Ok(q)
    }

    pub(crate) fn fold<const N: usize>(
        self,
        trace: &ResidentTrace,
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; N]>, SumcheckKernelError<Scalar>> {
        if N != self.columns() {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "wrong number of claim reduction columns",
            });
        }
        let high = trace.cycles / trace.workers() / eq_prefix.len();
        let weights: Arc<[Scalar]> = eq_prefix.into();
        let scans = (0..trace.workers()).map(|_| Scan::Fold {
            weights: Arc::clone(&weights),
            high,
        });
        let mut folds = Vec::with_capacity(high * trace.workers());
        let shards =
            trace
                .scan(self, scans)
                .map_err(|error| SumcheckKernelError::ComputeBackend {
                    backend: "cuda",
                    message: error.to_string(),
                })?;
        for shard in shards {
            folds.extend_from_slice(shard.as_chunks::<N>().0);
        }
        Ok(folds)
    }
}

impl<F: CudaField> ClaimReductionKernels<F> {
    #[expect(unsafe_code, reason = "load the embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: build.rs emits this fatbin from claim_reduction.cu, which includes
        // the generated prototypes. The two compiled fields use their CudaField ABI.
        unsafe { Module::load(context, IMAGE) }
    }
}

impl ClaimReductionKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed launches with checked buffers")]
    pub(crate) fn scan(
        &self,
        context: &Context,
        rows: &DeviceRows,
        reduction: Reduction,
        scan: Scan,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let weights: &[Scalar] = match &scan {
            Scan::Q { weights, .. } => weights,
            Scan::Fold { weights, .. } => weights,
        };
        let radix = Scalar::from_u128(1 << 64);
        let terms = dimension(weights.len())?;
        let live = rows.len() as u64;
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
                    match reduction {
                        Reduction::Registers => self.registers_q.launch(
                            stream,
                            grid,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            live,
                            &eq,
                            columns.ilog2(),
                            tiles,
                            terms / tiles,
                            gamma,
                            gamma_sq,
                            &mut out,
                        )?,
                        Reduction::Instruction => self.instruction_q.launch(
                            stream,
                            grid,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            live,
                            &eq,
                            columns.ilog2(),
                            tiles,
                            terms / tiles,
                            gamma,
                            gamma_sq,
                            radix,
                            &mut out,
                        )?,
                    }
                    self.claim_q_reduce.launch(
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
                let outputs = reduction.columns() * high;
                let mut out = DeviceBuffer::alloc(stream, outputs)?;
                // SAFETY: live bounds the row reads, terms is eq.len(), and
                // each full-warp block owns one row of reduction.columns() outputs.
                unsafe {
                    match reduction {
                        Reduction::Registers => self.registers_fold.launch(
                            stream,
                            grid,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            live,
                            &eq,
                            terms,
                            &mut out,
                        )?,
                        Reduction::Instruction => self.instruction_fold.launch(
                            stream,
                            grid,
                            rows.values(),
                            rows.ids(),
                            rows.tails(),
                            live,
                            &eq,
                            terms,
                            radix,
                            &mut out,
                        )?,
                    }
                }
                (out, outputs)
            }
        };
        let mut bits = vec![Zeroable::zeroed(); outputs];
        out.copy_out_bits(stream, 0, &mut bits)?;
        bits.into_iter().map(Scalar::read).collect()
    }
}
