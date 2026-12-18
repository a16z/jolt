use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{
    InstructionInputScan, InstructionInputScanner, InstructionInputTables,
    StreamingInstructionInput,
};
use jolt_kernels::{ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_riscv::trace_row::layout::INSTRUCTION_SHIFT;
use jolt_riscv::JoltTraceRow;
use jolt_verifier::stages::stage3::outputs::InstructionInput;

use crate::abi::InputKernels;
use crate::claim_reduction::Reduction;
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{combine, download, upload, Buffer, Factors, HOST_PAIRS};
use crate::shift::Shift;
use crate::slot::{round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/input.fatbin"));
const THREADS: u32 = 128;
const COLUMNS: usize = 10;
const TERMS: usize = 3;

pub(crate) struct Input;
type Relation = InstructionInput<Scalar>;

impl DeviceKernel<Relation> for Input {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let cycles = cx.rows.cycles();
        let log_t = inputs.relation.product_remainder_opening_point().len();
        if !cycles.is_power_of_two() || cycles.ilog2() as usize != log_t {
            return Err(Decline::UnsupportedShape(
                "instruction input trace domain mismatch",
            ));
        }
        let local = cycles / cx.workers;
        if local / 2 <= HOST_PAIRS {
            return Err(Decline::BelowMinimumSize);
        }
        let outer = 1usize << (log_t / 2);
        if local > u32::MAX as usize || outer < cx.workers {
            return Err(Decline::UnsupportedShape(
                "instruction input grid does not fit",
            ));
        }
        let factors = cycles / (2 * outer) + outer / cx.workers;
        let tables = COLUMNS * (local / 2 + local / 4);
        let reduction = TERMS * (1 + (local / 2).div_ceil(THREADS as usize));
        // Stage 3 serializes scans, but both input buffers survive between
        // rounds. At each fold the preceding round had one pair per high index.
        let shift = Shift::fold_plan(log_t).fields(&cx, HOST_PAIRS);
        let registers = Reduction::Registers
            .fold_plan(log_t)
            .fields(&cx, HOST_PAIRS);
        let folds = shift.max(registers);
        let fields = tables + folds.max(factors + reduction);
        cx.trace(fields * size_of::<<Scalar as AbiType>::Device>())
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        Ok(StreamingInstructionInput::with_scanner(
            inputs,
            CudaInputScanner(trace),
        ))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaInputScanner(Arc<ResidentTrace>);

#[derive(Clone, Copy)]
enum Pass {
    Native,
    First(Scalar),
    Bind(Scalar),
}

pub(crate) struct InputRequest {
    pass: Pass,
    gamma: Scalar,
    eq: Factors,
    gather: bool,
}

impl InstructionInputScanner<Scalar> for CudaInputScanner {
    fn scan(
        &self,
        challenges: &[Scalar],
        gamma: Scalar,
        gruen: &GruenSplitEqPolynomial<Scalar>,
    ) -> Result<InstructionInputScan<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.0.workers();
        let inner = gruen.e_in_current();
        let outer = gruen.e_out_current();
        if outer.len() < workers {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "instruction input crossed a worker boundary before gathering",
            });
        }
        let pass = match challenges {
            [] => Pass::Native,
            [r] => Pass::First(*r),
            [.., r] => Pass::Bind(*r),
        };
        let pairs = inner.len() * outer.len() / workers;
        let gather = pairs <= HOST_PAIRS;
        let scale = [Scalar::one()];
        let scans = Factors::shards(inner, outer, &scale, workers).map(|eq| InputRequest {
            pass,
            gamma,
            eq,
            gather,
        });
        let mut shards = self.0.input(scans).map_err(round_error)?;
        let dense = if gather {
            let mut columns = std::array::from_fn(|_| Vec::with_capacity(2 * pairs * workers));
            for shard in &mut shards {
                if shard.len() != TERMS + COLUMNS * 2 * pairs {
                    return Err(SumcheckKernelError::InvariantViolation {
                        reason: "wrong instruction input table length",
                    });
                }
                let (_, tables) = shard.split_at(TERMS);
                for (column, values) in columns.iter_mut().zip(tables.chunks_exact(2 * pairs)) {
                    column.extend_from_slice(values);
                }
                shard.truncate(TERMS);
            }
            Some(InstructionInputTables {
                columns,
                tail: [Scalar::zero(); COLUMNS],
            })
        } else {
            None
        };
        let terms = combine(shards).map_err(round_error)?;
        Ok(InstructionInputScan { terms, dense })
    }
}

pub(crate) struct InputWorker {
    kernels: InputKernels<Scalar>,
    tables: HashMap<u64, Tables>,
}

struct Tables {
    data: Buffer,
    spare: Buffer,
    pairs: usize,
}

impl InputWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        // SAFETY: input.cu includes the generated InputKernels ABI for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
    }

    #[expect(unsafe_code, reason = "typed launches over checked table dimensions")]
    pub(crate) fn scan(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceBuffer<u8>,
        request: InputRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let InputRequest {
            pass,
            gamma,
            eq,
            gather,
        } = request;
        let stream = context.stream(Lane::Compute);
        let live = (rows.len() / size_of::<JoltTraceRow>()) as u64;
        let width = dimension(eq.width)?;
        let pairs = eq.terms;
        let n = dimension(pairs)?;
        let blocks = n.div_ceil(THREADS);
        let grid = Grid::new(blocks, THREADS);
        let weights = upload(stream, &eq.values)?;
        let mut partials = Buffer::alloc(stream, blocks as usize * TERMS)?;
        // Factors::shards gives width inner and pairs/width outer weights.
        // Every full-warp block writes one partial per quadratic term.
        match pass {
            Pass::Native => {
                // SAFETY: live bounds all row reads, including a padded odd row.
                unsafe {
                    self.kernels.input_native.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        INSTRUCTION_SHIFT,
                        n,
                        &weights,
                        width,
                        gamma,
                        &mut partials,
                    )?;
                }
            }
            Pass::First(bind) => {
                let mut data = Buffer::alloc(stream, COLUMNS * 2 * pairs)?;
                let spare = Buffer::alloc(stream, COLUMNS * pairs)?;
                // SAFETY: live bounds row reads. Each thread writes a unique
                // pair in each of the ten columns.
                unsafe {
                    self.kernels.input_first.launch(
                        stream,
                        grid,
                        rows,
                        live,
                        INSTRUCTION_SHIFT,
                        n,
                        &weights,
                        width,
                        gamma,
                        bind,
                        &mut data,
                        &mut partials,
                    )?;
                }
                let _ = self.tables.insert(id, Tables { data, spare, pairs });
            }
            Pass::Bind(bind) => {
                let tables = self.tables.get_mut(&id).ok_or(CudaError::Contract {
                    operation: "instruction input bind",
                    violation: Violation::MissingAllocation,
                })?;
                if tables.pairs != 2 * pairs {
                    return Err(CudaError::Contract {
                        operation: "instruction input bind",
                        violation: Violation::LengthMismatch {
                            from: tables.pairs,
                            to: 2 * pairs,
                        },
                    });
                }
                // SAFETY: The prior round wrote 4*pairs rows. The spare
                // buffer fits half that many, and never aliases the source.
                unsafe {
                    self.kernels.input_bind.launch(
                        stream,
                        grid,
                        &tables.data,
                        n,
                        &weights,
                        width,
                        gamma,
                        bind,
                        &mut tables.spare,
                        &mut partials,
                    )?;
                }
                std::mem::swap(&mut tables.data, &mut tables.spare);
                tables.pairs = pairs;
            }
        }
        let mut out = Buffer::alloc(stream, TERMS)?;
        // SAFETY: one full-warp block per term, each reading blocks partials.
        unsafe {
            self.kernels.input_reduce.launch(
                stream,
                Grid::new(TERMS as u32, THREADS),
                &partials,
                blocks,
                &mut out,
            )?;
        }
        let mut values = download(stream, &out, TERMS)?;
        if gather {
            let tables = self.tables.remove(&id).ok_or(CudaError::Contract {
                operation: "instruction input gather",
                violation: Violation::MissingAllocation,
            })?;
            values.extend(download(stream, &tables.data, COLUMNS * 2 * pairs)?);
        }
        Ok(values)
    }
}
