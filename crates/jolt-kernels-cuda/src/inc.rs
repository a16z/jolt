use std::sync::Arc;

use jolt_cuda::{Context, CudaError, Grid, Lane};
use jolt_field::Zero;
use jolt_kernels::__device::{
    cycle_prefix_vars, CycleScanner, Decline, OptimizedIncClaimReduction,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use jolt_verifier::stages::stage6b::inc_claim_reduction::IncClaimReduction;
use jolt_witness::JoltWitnessPlane;

use crate::abi::ClaimReductionKernels;
use crate::prefix::{dimension, q_partials, PrefixFold, THREADS};
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{download, upload, Buffer};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

pub(crate) struct Inc;
type Relation = IncClaimReduction<Scalar>;

impl DeviceKernel<Relation> for Inc {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let log_t = inputs.relation.rounds();
        cx.prefix(
            log_t,
            4,
            PrefixFold {
                suffix_vars: log_t - cycle_prefix_vars(log_t),
                columns: 2,
            },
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
        OptimizedIncClaimReduction::with_scanner(
            witness,
            inputs,
            CudaIncScanner(ResidentTrace::acquire(runtime, session, plan)?),
        )
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaIncScanner(Arc<ResidentTrace>);

pub(crate) enum IncRequest {
    Q { weights: Vec<Scalar>, width: usize },
    Fold { weights: Arc<[Scalar]>, high: usize },
}

impl CycleScanner<Scalar, 4, 2> for CudaIncScanner {
    fn build_q(
        &self,
        eq_hi: &[Vec<Scalar>; 4],
        width: usize,
    ) -> Result<[Vec<Scalar>; 4], KernelError<Scalar>> {
        let trace = &self.0;
        let high = trace.cycles / trace.workers() / width;
        let [a, b, c, d] = eq_hi.each_ref().map(|column| column.chunks_exact(high));
        let scans = a.zip(b).zip(c.zip(d)).map(|((a, b), (c, d))| {
            let mut weights = Vec::with_capacity(4 * high);
            for column in [a, b, c, d] {
                weights.extend_from_slice(column);
            }
            IncRequest::Q { weights, width }
        });
        let mut q = std::array::from_fn(|_| vec![Scalar::zero(); width]);
        for partial in trace.inc(scans).map_err(device_error)? {
            if partial.len() != 4 * width {
                return Err(KernelError::InvariantViolation {
                    reason: "wrong increment projection length",
                });
            }
            for (sum, value) in q.iter_mut().flatten().zip(partial) {
                *sum += value;
            }
        }
        Ok(q)
    }

    fn fold(
        self,
        eq_prefix: &[Scalar],
        height: usize,
    ) -> Result<[Vec<Scalar>; 2], SumcheckKernelError<Scalar>> {
        let weights: Arc<[Scalar]> = eq_prefix.into();
        let high = height / self.0.workers();
        let scans = (0..self.0.workers()).map(|_| IncRequest::Fold {
            weights: Arc::clone(&weights),
            high,
        });
        let mut ram = Vec::with_capacity(height);
        let mut rd = Vec::with_capacity(height);
        for shard in self.0.inc(scans).map_err(round_error)? {
            for &[a, b] in shard.as_chunks::<2>().0 {
                ram.push(a);
                rd.push(b);
            }
        }
        Ok([ram, rd])
    }
}

impl ClaimReductionKernels<Scalar> {
    #[expect(
        unsafe_code,
        reason = "typed launches over resident rows and split equality factors"
    )]
    pub(crate) fn scan_inc(
        &self,
        context: &Context,
        rows: &DeviceRows,
        scan: IncRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let live = rows.len() as u64;
        match scan {
            IncRequest::Q { weights, width } => {
                let high = weights.len() / 4;
                let eq = upload(stream, &weights)?;
                let partials = q_partials(width, high);
                let tiles = partials / width;
                let mut out = Buffer::alloc(stream, 4 * partials)?;
                let columns = dimension(4 * width)?;
                // SAFETY: The four equal-height tables partition into whole tiles.
                // Live bounds all reads. Each thread owns four entries of one
                // tile, then one thread per column reduces tiles on this stream.
                unsafe {
                    self.inc_q.launch(
                        stream,
                        Grid::new(dimension(partials)?.div_ceil(THREADS), THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        &eq,
                        width.ilog2(),
                        dimension(tiles)?,
                        dimension(high / tiles)?,
                        &mut out,
                    )?;
                    self.claim_q_reduce.launch(
                        stream,
                        Grid::new(columns.div_ceil(THREADS), THREADS),
                        columns,
                        dimension(tiles)?,
                        &mut out,
                    )?;
                }
                download(stream, &out, columns as usize)
            }
            IncRequest::Fold { weights, high } => {
                let eq = upload(stream, &weights)?;
                let mut out = Buffer::alloc(stream, 2 * high)?;
                // SAFETY: Each whole-warp block writes one pair and reads at
                // most eq.len() rows, stopping at the physical shard end.
                unsafe {
                    self.inc_fold.launch(
                        stream,
                        Grid::new(dimension(high)?, THREADS),
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        &eq,
                        dimension(eq.len())?,
                        &mut out,
                    )?;
                }
                download(stream, &out, 2 * high)
            }
        }
    }
}
