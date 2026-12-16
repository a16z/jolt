use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_kernels::__device::{RamOutputColumns, RamOutputScanner, SpartanRound};
use jolt_kernels::{OptimizedBackend, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_verifier::stages::stage2::ram_output_check::RamOutputCheck;
use jolt_witness::JoltWitnessPlane;

use crate::abi::OutputKernels;
use crate::prefix::dimension;
use crate::ram::RamFinal;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{
    download, round_error, upload, Buffer, RoundPlan, RoundScratch, TERMS, THREADS,
};
use crate::slot::{device_error, Decline, DeviceKernel, Kernel, Plan, PlanContext, TraceUse};
use crate::Scalar;

type Relation = RamOutputCheck<Scalar>;
// The host samples only the active IO mask after gathering.
const HOST_PAIRS: usize = 512;
const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/output.fatbin"));

pub(crate) struct Output;

impl Output {
    pub(crate) fn retained_fields(log_k: usize) -> usize {
        if log_k == 0 {
            return 0;
        }
        3 * (1usize << log_k) + RoundScratch::fields(log_k, 1)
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
        let fold = cx.stage2_fold_fields();
        cx.plan(TraceUse::AddressOnly, |worker| {
            let fields = if worker == 0 {
                (2 * addresses).max(fold) + Self::retained_fields(log_k)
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
        OptimizedBackend::ram_output_with_scanner(session, witness, inputs, |columns| {
            let request = OutputRequest::tables(columns).map_err(device_error)?;
            let first = trace.output(request).map_err(device_error)?;
            Ok(CudaOutputScanner { trace, first })
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct CudaOutputScanner {
    trace: Arc<ResidentTrace>,
    first: Vec<Scalar>,
}

pub(crate) enum OutputRequest {
    Tables {
        plan: RoundPlan,
        image: Vec<Scalar>,
        mask: Range<usize>,
        io: Vec<Scalar>,
        io_start: usize,
    },
    Round {
        pairs: usize,
        bind: Scalar,
    },
}

impl OutputRequest {
    fn tables(columns: RamOutputColumns<'_, Scalar>) -> Result<Self, CudaError> {
        let plan = RoundPlan::through(columns.gruen, 1, HOST_PAIRS)?
            .pop()
            .ok_or(CudaError::Contract {
                operation: "RAM output equality tables",
                violation: Violation::MissingAllocation,
            })?;
        Ok(Self::Tables {
            plan,
            image: columns.val_final,
            mask: columns.io_mask,
            io: columns.val_io.to_vec(),
            io_start: columns.io_start,
        })
    }
}

impl RamOutputScanner<Scalar> for CudaOutputScanner {
    fn round(
        &mut self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<SpartanRound<Scalar>, SumcheckKernelError<Scalar>> {
        let values = match bind {
            Some(bind) => self
                .trace
                .output(OutputRequest::Round { pairs, bind })
                .map_err(round_error)?,
            None => std::mem::take(&mut self.first),
        };
        if pairs <= HOST_PAIRS {
            if values.len() != 4 * pairs {
                return Err(SumcheckKernelError::InvariantViolation {
                    reason: "invalid RAM output factor count",
                });
            }
            return Ok(SpartanRound::Dense(values.as_chunks::<2>().0.to_vec()));
        }
        let [zero, infinity, one] =
            values
                .try_into()
                .map_err(|_| SumcheckKernelError::InvariantViolation {
                    reason: "invalid RAM output endpoint count",
                })?;
        Ok(SpartanRound::Endpoints {
            zero,
            infinity,
            one,
        })
    }
}

struct Tables {
    data: Buffer,
    spare: Buffer,
    scratch: RoundScratch,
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
        let (pairs, bind) = match request {
            OutputRequest::Tables {
                plan,
                image,
                mask,
                io,
                io_start,
            } => {
                let len = image.len();
                let n = dimension(len)?;
                let mut data = Buffer::alloc(stream, 2 * len)?;
                let io = upload(stream, &io)?;
                final_ram.for_output(context, id, &image, |values| {
                    // SAFETY: for_output checks the image length. The kernel guards
                    // the IO read by its slice length and emits two fields per word.
                    unsafe {
                        self.kernels.output_tables.launch(
                            stream,
                            Grid::new(n.div_ceil(THREADS), THREADS),
                            values,
                            n,
                            dimension(mask.start)?,
                            dimension(mask.end)?,
                            &io,
                            dimension(io_start)?,
                            dimension(io.len())?,
                            &mut data,
                        )
                    }
                })?;
                if len / 2 <= HOST_PAIRS {
                    return download(stream, &data, 2 * len);
                }
                let _ = self.tables.insert(
                    id,
                    Tables {
                        data,
                        spare: Buffer::alloc(stream, len)?,
                        scratch: RoundScratch::new(stream, plan, len / 2)?,
                    },
                );
                (len / 2, None)
            }
            OutputRequest::Round { pairs, bind } => (pairs, Some(bind)),
        };
        let tables = self.tables.get_mut(&id).ok_or(CudaError::Contract {
            operation: "RAM output round",
            violation: Violation::MissingAllocation,
        })?;
        let scratch = &mut tables.scratch;
        let eq = scratch.next(pairs, bind.is_some())?;
        let n = dimension(pairs)?;
        let blocks = n.div_ceil(THREADS);
        // SAFETY: next checks the factor and weight dimensions. A bind
        // halves the number of rows into a disjoint buffer. Each block
        // writes three partials within the initial round's capacity.
        unsafe {
            self.kernels.output_round.launch(
                stream,
                Grid::new(blocks, THREADS),
                &tables.data,
                n,
                u32::from(bind.is_some()),
                bind.unwrap_or_default(),
                &mut tables.spare,
                &scratch.weights,
                eq.log_width,
                eq.inner,
                eq.outer,
                &mut scratch.partials,
            )?;
        }
        if bind.is_some() {
            std::mem::swap(&mut tables.data, &mut tables.spare);
        }
        if pairs <= HOST_PAIRS {
            let values = download(stream, &tables.data, 4 * pairs)?;
            self.release(id);
            return Ok(values);
        }
        // SAFETY: one block per endpoint reads the partials just produced.
        unsafe {
            self.kernels.output_reduce.launch(
                stream,
                Grid::new(TERMS as u32, THREADS),
                &scratch.partials,
                blocks,
                &mut scratch.out,
            )?;
        }
        download(stream, &scratch.out, TERMS)
    }
}
