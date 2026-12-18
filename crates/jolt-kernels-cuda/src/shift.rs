use std::sync::Arc;

use bytemuck::Zeroable;
use jolt_cuda::{AbiType, Context, CudaError, CudaField, DeviceBuffer, Grid, Lane, Module};
use jolt_field::Zero;
use jolt_kernels::__device::{OptimizedSpartanShift, ShiftScanner};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::EqPlusOnePrefixSuffix;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage3::spartan_shift::SpartanShift;
use jolt_witness::JoltWitnessPlane;

use crate::abi::ShiftKernels;
use crate::prefix::{dimension, q_partials, PrefixFold, THREADS};
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shift.fatbin"));

pub(crate) struct Shift;
type Relation = SpartanShift<Scalar>;

impl Shift {
    pub(crate) fn fold_plan(log_t: usize) -> PrefixFold {
        PrefixFold {
            suffix_vars: EqPlusOnePrefixSuffix::<Scalar>::suffix_vars(log_t),
            columns: 5,
        }
    }
}

impl DeviceKernel<Relation> for Shift {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let log_t = inputs.relation.rounds();
        cx.prefix(log_t, 4, Self::fold_plan(log_t))
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        OptimizedSpartanShift::with_scanner(inputs, |_| {
            Ok(CudaShiftScanner(ResidentTrace::acquire(
                runtime, session, plan,
            )?))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaShiftScanner(pub Arc<ResidentTrace>);

pub(crate) enum Scan {
    Q {
        weights: Vec<[Scalar; 4]>,
        width: usize,
        gamma_powers: [Scalar; 5],
    },
    Fold {
        weights: Arc<[Scalar]>,
        high: usize,
    },
}

impl ShiftScanner<Scalar> for CudaShiftScanner {
    fn build_q(
        &self,
        suffix_rows: &[[Scalar; 4]],
        gamma_powers: [Scalar; 5],
    ) -> Result<Vec<[Scalar; 4]>, KernelError<Scalar>> {
        let trace = &self.0;
        let width = trace.cycles / suffix_rows.len();
        let scans = suffix_rows
            .chunks_exact(suffix_rows.len() / trace.workers())
            .map(|weights| Scan::Q {
                weights: weights.to_vec(),
                width,
                gamma_powers,
            });
        let mut q = vec![[Scalar::zero(); 4]; width];
        for partial in trace.shift(scans).map_err(device_error)? {
            for (sum, value) in q.as_flattened_mut().iter_mut().zip(partial) {
                *sum += value;
            }
        }
        Ok(q)
    }

    fn fold(
        &self,
        _: &[Scalar],
        eq_prefix: &[Scalar],
    ) -> Result<Vec<[Scalar; 5]>, SumcheckKernelError<Scalar>> {
        let trace = &self.0;
        let high = trace.cycles / trace.workers() / eq_prefix.len();
        let weights: Arc<[Scalar]> = eq_prefix.into();
        let scans = (0..trace.workers()).map(|_| Scan::Fold {
            weights: Arc::clone(&weights),
            high,
        });
        let mut folds = Vec::with_capacity(high * trace.workers());
        let shards = trace
            .shift(scans)
            .map_err(|error| SumcheckKernelError::ComputeBackend {
                backend: "cuda",
                message: error.to_string(),
            })?;
        for shard in shards {
            folds.extend_from_slice(shard.as_chunks::<5>().0);
        }
        Ok(folds)
    }
}

impl<F: CudaField> ShiftKernels<F> {
    #[expect(unsafe_code, reason = "load the embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: build.rs emits this fatbin from shift.cu, which includes
        // the generated prototypes. The two compiled fields use their CudaField ABI.
        unsafe { Module::load(context, IMAGE) }
    }
}

impl ShiftKernels<Scalar> {
    #[expect(unsafe_code, reason = "typed launches with checked buffers")]
    pub(crate) fn scan(
        &self,
        context: &Context,
        rows: &DeviceRows,
        scan: Scan,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let (weights, terms): (&[Scalar], _) = match &scan {
            Scan::Q { weights, .. } => (weights.as_flattened(), weights.len()),
            Scan::Fold { weights, .. } => (weights, weights.len()),
        };
        let terms = dimension(terms)?;
        let live = rows.len() as u64;
        let weights: Vec<_> = weights.iter().copied().map(AbiType::to_device).collect();
        let mut eq = DeviceBuffer::alloc(stream, weights.len())?;
        eq.copy_in(stream, 0, &weights)?;
        let (out, outputs) = match scan {
            Scan::Q {
                width,
                gamma_powers: [_, gamma, gamma_sq, gamma_cu, gamma_fourth],
                ..
            } => {
                let partials = q_partials(width, terms as usize);
                let tiles = dimension(partials / width)?;
                let mut out = DeviceBuffer::alloc(stream, 4 * partials)?;
                let grid = Grid::new(dimension(partials.div_ceil(THREADS as usize))?, THREADS);
                let columns = dimension(width)?;
                // SAFETY: tiles divide the high indices. Each thread reads
                // four weights per index and writes four disjoint partials.
                // live bounds row reads. The reduction on this stream owns
                // one column per thread across all tiles.
                unsafe {
                    self.shift_q.launch(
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
                        gamma_cu,
                        gamma_fourth,
                        &mut out,
                    )?;
                    self.shift_q_reduce.launch(
                        stream,
                        Grid::new(dimension((4 * width).div_ceil(THREADS as usize))?, THREADS),
                        columns,
                        tiles,
                        &mut out,
                    )?;
                }
                (out, 4 * width)
            }
            Scan::Fold { high, .. } => {
                let grid = Grid::new(dimension(high)?, THREADS);
                let mut out = DeviceBuffer::alloc(stream, 5 * high)?;
                // SAFETY: live bounds the row reads, terms is eq.len(), and
                // each full-warp block owns five outputs.
                unsafe {
                    self.shift_fold.launch(
                        stream,
                        grid,
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        &eq,
                        terms,
                        &mut out,
                    )?;
                }
                (out, 5 * high)
            }
        };
        let mut bits = vec![Zeroable::zeroed(); outputs];
        out.copy_out_bits(stream, 0, &mut bits)?;
        bits.into_iter().map(Scalar::read).collect()
    }
}
