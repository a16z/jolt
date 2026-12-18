use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_kernels::__device::{RamOutputColumns, RamOutputScanner};
use jolt_kernels::{OptimizedBackend, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::split_eq_vars;
use jolt_verifier::stages::stage2::ram_output_check::RamOutputCheck;
use jolt_witness::JoltWitnessPlane;

use crate::abi::OutputKernels;
use crate::prefix::dimension;
use crate::ram::RamFinal;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{download, upload, Buffer, THREADS};
use crate::slot::{
    device_error, round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext, TraceUse,
};
use crate::Scalar;

type Relation = RamOutputCheck<Scalar>;
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/output.fatbin"));

pub(crate) struct Output;

impl Output {
    pub(crate) fn retained_fields(log_k: usize) -> usize {
        if log_k == 0 {
            return 0;
        }
        (1usize << log_k) + 3 * (1usize << split_eq_vars(log_k).low)
    }
}

impl DeviceKernel<Relation> for Output {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let log_k = inputs.relation.read_write_dimensions().log_k();
        if log_k == 0 {
            return Err(Decline::BelowMinimumSize);
        }
        if log_k >= u32::BITS as usize {
            return Err(Decline::UnsupportedShape(
                "RAM output address domain does not fit",
            ));
        }
        // Include public words and a temporary image if read/write declined.
        let addresses = 1usize << log_k;
        let height = 1usize << split_eq_vars(log_k).high;
        let fold = cx.stage2_fold_fields();
        cx.plan(TraceUse::AddressOnly, |worker| {
            let fields = if worker == 0 {
                (2 * addresses + height).max(fold) + Self::retained_fields(log_k)
            } else {
                fold
            };
            fields * size_of::<<Scalar as AbiType>::Device>()
        })
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        OptimizedBackend::ram_output_with_scanner(session, witness, inputs, |columns, cuts| {
            let request = OutputRequest::project(columns, cuts);
            let sums = trace.output(request).map_err(device_error)?;
            Ok((CudaOutputScanner { trace }, sums))
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaOutputScanner {
    trace: Arc<ResidentTrace>,
}

pub(crate) enum OutputRequest {
    Project {
        image: Vec<Scalar>,
        cuts: [usize; 4],
        height: usize,
        inputs: Vec<Scalar>,
        val_io_start: usize,
    },
    Fold(Vec<Scalar>),
}

impl OutputRequest {
    fn project(columns: RamOutputColumns<'_, Scalar>, cuts: [usize; 4]) -> Self {
        let high = columns.gruen.e_out_current();
        Self::Project {
            image: columns.val_final,
            cuts,
            height: high.len(),
            inputs: [high, columns.val_io].concat(),
            val_io_start: columns.val_io_start,
        }
    }
}

impl RamOutputScanner<Scalar> for CudaOutputScanner {
    fn fold(&mut self, weights: &[Scalar]) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        self.trace
            .output(OutputRequest::Fold(weights.to_vec()))
            .map_err(round_error)
    }
}

struct Tables {
    image: Buffer,
    scratch: Buffer,
    width: usize,
}

fn mismatch(operation: &'static str, from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation,
        violation: Violation::LengthMismatch { from, to },
    }
}

pub(crate) struct OutputWorker {
    kernels: OutputKernels<Scalar>,
    tables: HashMap<u64, Tables>,
}

impl OutputWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: output.cu includes the generated OutputKernels prototypes for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
    }

    #[expect(
        unsafe_code,
        reason = "launches over checked RAM image and factor dimensions"
    )]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        final_ram: &RamFinal,
        request: OutputRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            OutputRequest::Project {
                image,
                cuts,
                height,
                inputs,
                val_io_start,
            } => {
                let len = image.len();
                if !len.is_power_of_two()
                    || len > 1 << 31
                    || !height.is_power_of_two()
                    || len / height < height / 2
                {
                    return Err(mismatch("RAM output projection", len, height));
                }
                let width = len / height;
                let Some(val_io_len) = inputs.len().checked_sub(height) else {
                    return Err(mismatch("RAM output public words", inputs.len(), height));
                };
                let room = len.saturating_sub(val_io_start);
                if val_io_len > room {
                    return Err(mismatch("RAM output public words", val_io_len, room));
                }
                let [first, begin, end, past] = cuts;
                if !(first <= begin && begin <= end && end <= past && past <= height)
                    || begin - first > 1
                    || past - end > 1
                {
                    return Err(mismatch("RAM output row cuts", past, height));
                }
                let mut data = Buffer::alloc(stream, len)?;
                let mut scratch = Buffer::alloc(stream, 3 * width)?;
                let args = upload(stream, &inputs)?;
                final_ram.for_output(context, id, &image, |values| {
                    // SAFETY: the checks above make len = height × width a
                    // power of two of at most 2^31. values, length-checked or
                    // uploaded by for_output, and data hold len words, and
                    // scratch holds three rows of width. The cuts lie in
                    // 0..=height with at most one row at each boundary. inputs
                    // holds height weights then val_io_len public words.
                    unsafe {
                        self.kernels.output_project.launch(
                            stream,
                            Grid::new(dimension(width)?, THREADS),
                            values,
                            dimension(height)?,
                            dimension(first)?,
                            dimension(begin)?,
                            dimension(end)?,
                            dimension(past)?,
                            &args,
                            dimension(val_io_start)?,
                            dimension(val_io_len)?,
                            &mut data,
                            &mut scratch,
                        )
                    }
                })?;
                let sums = download(stream, &scratch, scratch.len())?;
                let _ = self.tables.insert(
                    id,
                    Tables {
                        image: data,
                        scratch,
                        width,
                    },
                );
                Ok(sums)
            }
            OutputRequest::Fold(weights) => {
                let Some(Tables {
                    image,
                    mut scratch,
                    width,
                }) = self.tables.remove(&id)
                else {
                    return Err(CudaError::Contract {
                        operation: "RAM output fold",
                        violation: Violation::MissingAllocation,
                    });
                };
                let height = image.len() / width;
                if weights.len() != width {
                    return Err(mismatch("RAM output fold", weights.len(), width));
                }
                let bits = weights
                    .into_iter()
                    .map(AbiType::to_device)
                    .collect::<Vec<_>>();
                scratch.copy_in(stream, height, &bits)?;
                // SAFETY: Project stores tables only after checking
                // height ≤ 2 × width, so the row outputs and the low weights
                // fit disjointly in the three-row projection scratch.
                unsafe {
                    self.kernels.output_fold.launch(
                        stream,
                        Grid::new(dimension(height)?, THREADS),
                        &image,
                        dimension(width)?,
                        &mut scratch,
                    )?;
                }
                download(stream, &scratch, height)
            }
        }
    }
}
