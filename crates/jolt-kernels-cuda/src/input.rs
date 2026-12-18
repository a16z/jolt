use std::collections::HashMap;
use std::sync::Arc;

use jolt_cuda::{AbiType, Context, CudaError, Grid, Lane, Module, Violation};
use jolt_field::Zero;
use jolt_kernels::__device::{
    InstructionInputScan, InstructionInputScanner, InstructionInputTables,
    StreamingInstructionInput,
};
use jolt_kernels::{ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::GruenSplitEqPolynomial;
use jolt_riscv::trace_row::layout::INSTRUCTION_SHIFT;
use jolt_verifier::stages::stage3::outputs::InstructionInput;
use jolt_witness::JoltWitnessPlane;

use crate::abi::InputKernels;
use crate::claim_reduction::Reduction;
use crate::prefix::dimension;
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{
    combine, dense_rows, download, reduction_chunks, round_error, BindPrefix, Buffer, RoundPlan,
    RoundScratch, HOST_PAIRS, REDUCE_THREADS, TERMS, THREADS,
};
use crate::shift::Shift;
use crate::slot::{Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/input.fatbin"));
const COLUMNS: usize = 10;

fn dense_limit() -> usize {
    dense_rows(COLUMNS, 8 << 30)
}

struct Capacity {
    data: usize,
    spare: usize,
}

impl Capacity {
    fn new(local: usize, live: usize) -> Self {
        let width = local / (local / 2).min(dense_limit());
        // Empty shards still return a zero pair. All ten projections vanish on padding.
        let pairs = live.div_ceil(2 * width).max(1);
        Self {
            data: COLUMNS * 2 * pairs,
            spare: (COLUMNS * 2 * pairs.div_ceil(2)).max(width),
        }
    }
}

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
        let reduction = RoundScratch::fields(log_t, cx.workers);
        // Stage 3 serializes scans, but both input buffers survive between
        // rounds. At each fold the preceding round had one pair per high index.
        let shift = Shift::fold_plan(log_t).fields(&cx, HOST_PAIRS);
        let registers = Reduction::Registers
            .fold_plan(log_t)
            .fields(&cx, HOST_PAIRS);
        let folds = shift.max(registers);
        let physical = cx.rows.physical_cycles();
        cx.trace_with(|worker| {
            let live = physical.saturating_sub(worker * local).min(local);
            let capacity = Capacity::new(local, live);
            (capacity.data + capacity.spare + reduction + folds)
                * size_of::<<Scalar as AbiType>::Device>()
        })
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Scalar>,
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

enum Pass {
    Native(RoundPlan),
    Bind(Scalar),
}

pub(crate) struct InputRequest {
    pass: Pass,
    gamma: Scalar,
    pairs: usize,
    need_one: bool,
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
        let pairs = inner.len() * outer.len() / workers;
        let round = gruen
            .round()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "instruction input exhausted its equality point",
            })?;
        let need_one = round.linear_evals().1.is_zero();
        let request = |pass| InputRequest {
            pass,
            gamma,
            pairs,
            need_one,
        };
        let mut shards = if let Some(&r) = challenges.last() {
            self.0.input((0..workers).map(|_| request(Pass::Bind(r))))
        } else {
            let plans = RoundPlan::shards(gruen, workers).map_err(round_error)?;
            self.0
                .input(plans.into_iter().map(|plan| request(Pass::Native(plan))))
        }
        .map_err(round_error)?;
        let dense = if pairs <= HOST_PAIRS {
            let mut columns = std::array::from_fn(|_| Vec::with_capacity(2 * pairs * workers));
            for shard in &mut shards {
                let rows = shard.len().saturating_sub(TERMS) / COLUMNS;
                if rows == 0
                    || !rows.is_multiple_of(2)
                    || rows > 2 * pairs
                    || shard.len() != TERMS + COLUMNS * rows
                {
                    return Err(SumcheckKernelError::InvariantViolation {
                        reason: "wrong instruction input table length",
                    });
                }
                let (_, tables) = shard.split_at(TERMS);
                for (column, values) in columns.iter_mut().zip(tables.chunks_exact(rows)) {
                    let end = column.len() + 2 * pairs;
                    column.extend_from_slice(values);
                    column.resize(end, Scalar::zero());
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
    scratch: RoundScratch,
    prefix: Option<BindPrefix>,
    active: u32,
    data: Buffer,
    spare: Buffer,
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
        rows: &DeviceRows,
        request: InputRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let InputRequest {
            pass,
            gamma,
            pairs,
            need_one,
        } = request;
        let stream = context.stream(Lane::Compute);
        let live = rows.len();
        let bind = match pass {
            Pass::Native(plan) => {
                let active = live.div_ceil(2).max(1);
                if active > pairs {
                    return Err(CudaError::Contract {
                        operation: "instruction input physical pairs",
                        violation: Violation::LengthMismatch {
                            from: active,
                            to: pairs,
                        },
                    });
                }
                let scratch = RoundScratch::with_entries(stream, plan, pairs, active)?;
                let capacity = Capacity::new(2 * pairs, live);
                let _ = self.tables.insert(
                    id,
                    Tables {
                        scratch,
                        prefix: Some(BindPrefix::default()),
                        active: dimension(active)?,
                        data: Buffer::alloc(stream, capacity.data)?,
                        spare: Buffer::alloc(stream, capacity.spare)?,
                    },
                );
                None
            }
            Pass::Bind(r) => Some(r),
        };
        let tables = self.tables.get_mut(&id).ok_or(CudaError::Contract {
            operation: "instruction input round",
            violation: Violation::MissingAllocation,
        })?;
        let scratch = &mut tables.scratch;
        let eq = scratch.next(pairs, bind.is_some())?;
        let live = live as u64;
        let source_pairs = tables.active;
        if bind.is_some() {
            tables.active = source_pairs.div_ceil(2);
        }
        let n = tables.active;
        let blocks = n.div_ceil(THREADS);
        let grid = Grid::new(blocks, THREADS);
        match (bind, &mut tables.prefix) {
            (None, _) => {
                // SAFETY: live bounds all row reads, including a padded odd row.
                unsafe {
                    self.kernels.input_native.launch(
                        stream,
                        grid,
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        INSTRUCTION_SHIFT,
                        n,
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        gamma,
                        u32::from(need_one),
                        &mut scratch.partials,
                    )?;
                }
            }
            (Some(bind), Some(prefix)) => {
                let width = prefix.advance(stream, &mut tables.spare, bind)?;
                let store = 2 * pairs <= dense_limit();
                // SAFETY: live bounds the original rows. Only a window wider
                // than two reads the weights just copied into spare.
                unsafe {
                    self.kernels.input_first.launch(
                        stream,
                        grid,
                        rows.values(),
                        rows.ids(),
                        rows.tails(),
                        live,
                        INSTRUCTION_SHIFT,
                        n,
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        gamma,
                        bind,
                        &tables.spare,
                        width,
                        u32::from(store),
                        u32::from(need_one),
                        &mut tables.data,
                        &mut scratch.partials,
                    )?;
                }
                if store {
                    tables.prefix = None;
                }
            }
            (Some(bind), None) => {
                // SAFETY: Each source column has 2 * source_pairs rows.
                // Capacity rounds the next pair count up for an odd source.
                unsafe {
                    self.kernels.input_bind.launch(
                        stream,
                        grid,
                        &tables.data,
                        source_pairs,
                        &scratch.weights,
                        eq.log_width,
                        eq.inner,
                        eq.outer,
                        gamma,
                        bind,
                        u32::from(need_one),
                        &mut tables.spare,
                        &mut scratch.partials,
                    )?;
                }
                std::mem::swap(&mut tables.data, &mut tables.spare);
            }
        }
        let terms = if need_one { TERMS as u32 } else { 2 };
        let reduce = |src: &Buffer, count, chunks, dst: &mut Buffer| {
            let needed = (terms * chunks) as usize;
            if dst.len() < needed {
                return Err(CudaError::Contract {
                    operation: "instruction input reduction",
                    violation: Violation::LengthMismatch {
                        from: dst.len(),
                        to: needed,
                    },
                });
            }
            // SAFETY: Each initialized row of count partials is covered by
            // chunks whole-warp blocks writing one sum apiece.
            unsafe {
                self.kernels.input_reduce.launch(
                    stream,
                    Grid::new(terms * chunks, REDUCE_THREADS),
                    src,
                    count,
                    chunks,
                    dst,
                )
            }
        };
        let chunks = reduction_chunks(blocks);
        let mut values = if blocks == 1 {
            download(stream, &scratch.partials, terms as usize)?
        } else {
            if chunks > 1 {
                // Only data survives the bind. Any weights in spare were
                // consumed earlier on this stream.
                reduce(&scratch.partials, blocks, chunks, &mut tables.spare)?;
                reduce(&tables.spare, chunks, 1, &mut scratch.out)?;
            } else {
                reduce(&scratch.partials, blocks, 1, &mut scratch.out)?;
            }
            download(stream, &scratch.out, terms as usize)?
        };
        values.resize(TERMS, Scalar::zero());
        if pairs <= HOST_PAIRS {
            let tables = self.tables.remove(&id).ok_or(CudaError::Contract {
                operation: "instruction input gather",
                violation: Violation::MissingAllocation,
            })?;
            values.extend(download(stream, &tables.data, COLUMNS * 2 * n as usize)?);
        }
        Ok(values)
    }
}
