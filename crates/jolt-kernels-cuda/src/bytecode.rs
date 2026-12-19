use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

#[cfg(feature = "field-inline")]
use jolt_claims::protocols::field_inline::geometry::bytecode::FieldBytecodeLeg;
use jolt_claims::protocols::jolt::geometry::bytecode::READ_RAF_CYCLE_STAGES;
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{BytecodeAddressInput, BytecodeAddressScanner, Decline};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_poly::{split_eq_vars, EqPolynomial, TensorEqTable};
use jolt_verifier::stages::stage6a::bytecode_read_raf::BytecodeReadRafAddressPhase;
use jolt_witness::JoltWitnessPlane;

use crate::abi::BytecodeKernels;
use crate::bytecode_cycle::CycleTables;
use crate::hot::{Hot, HotSource};
use crate::prefix::{dimension, MIN_CYCLES};
use crate::resident::{DeviceRows, ResidentTrace, Runtime};
use crate::rounds::{combine, download, upload, Buffer, BUCKET_SLOTS, THREADS};
use crate::slot::{device_error, round_error, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

type Device = <Scalar as AbiType>::Device;
type Relation = BytecodeReadRafAddressPhase<Scalar>;

#[cfg(feature = "field-inline")]
pub(crate) const STAGES: usize = READ_RAF_CYCLE_STAGES + FieldBytecodeLeg::ORDER.len();
#[cfg(not(feature = "field-inline"))]
pub(crate) const STAGES: usize = READ_RAF_CYCLE_STAGES;
const _: () = assert!(STAGES < THREADS as usize);

pub(crate) struct BytecodeAddress;

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    words: usize,
    stages: usize,
    width: usize,
    height: usize,
}

fn outer_vars(cycles: usize) -> usize {
    split_eq_vars(cycles.ilog2() as usize).high
}

pub(crate) fn split(cycles: usize, workers: usize) -> (usize, usize) {
    let outer = 1usize << outer_vars(cycles);
    (cycles / outer, outer / workers)
}

/// Appends `scale * eq(point, ·)` to each worker's factors as `split` sizes
/// them: the inner table, then that worker's rows of the outer table.
pub(crate) fn extend_factors(
    factors: &mut [Vec<Scalar>],
    point: &[Scalar],
    scale: Scalar,
    cycles: usize,
) {
    let (_, height) = split(cycles, factors.len());
    let eq = TensorEqTable::new_with_scaling_and_split(point, scale, outer_vars(cycles));
    for (part, high) in factors.iter_mut().zip(eq.e_out().chunks_exact(height)) {
        part.extend_from_slice(eq.e_in());
        part.extend_from_slice(high);
    }
}

impl Shape {
    fn new(words: usize, stages: usize, cycles: usize, workers: usize) -> Self {
        let (width, height) = split(cycles, workers);
        Self {
            words,
            stages,
            width,
            height,
        }
    }

    fn slots(self) -> usize {
        self.stages * self.words * BUCKET_SLOTS
    }

    fn factors(self) -> usize {
        self.stages * (self.width + self.height)
    }

    fn columns(self) -> usize {
        self.stages * (self.words + 3)
    }

    fn cells(self) -> usize {
        (self.stages + 1) * self.words
    }
}

impl DeviceKernel<Relation> for BytecodeAddress {
    fn preflight(
        &self,
        witness: &dyn JoltWitnessPlane<Scalar>,
    ) -> Result<Option<Decline>, KernelError<Scalar>> {
        Hot::preflight(witness)
    }

    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let relation = inputs.relation;
        let log_t = relation.dimensions().log_t();
        let log_k = relation.dimensions().log_k();
        if log_t > 32
            || 1usize << log_t != cx.rows.cycles()
            || !(1..32).contains(&log_k)
            || relation.stage_cycle_points().len() + relation.fused_inc_cycle_points().len()
                != READ_RAF_CYCLE_STAGES
        {
            return Err(Decline::UnsupportedShape("bytecode address geometry"));
        }
        let words = 1usize << log_k;
        let local = cx.rows.cycles() / cx.workers;
        if local < MIN_CYCLES {
            return Err(Decline::BelowMinimumSize);
        }
        let shape = Shape::new(words, STAGES, cx.rows.cycles(), cx.workers);
        // Unreachable past MIN_CYCLES with at most 8 workers; guards extend_factors' chunks_exact.
        if shape.height == 0 {
            return Err(Decline::UnsupportedShape("bytecode address grid"));
        }
        if local > u32::MAX as usize
            || shape.slots() > u32::MAX as usize
            || ProductTables::check(words, STAGES + 1).is_err()
        {
            return Err(Decline::UnsupportedShape("bytecode address grid"));
        }
        let scatter = (shape.columns() + shape.factors()) * size_of::<Device>()
            + shape.slots() * size_of::<u64>();
        let rounds = ProductTables::scratch(shape.cells(), STAGES + 1) * size_of::<Device>();
        let scratch = 2 * shape.cells() * size_of::<Device>() + scatter.max(rounds);
        cx.one_hot(HotSource::Addresses, scratch)
    }

    fn prepare(
        &self,
        runtime: &Arc<Runtime>,
        plan: Plan,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<Scalar>,
        inputs: ProverInputs<'_, Scalar, Relation>,
    ) -> Kernel<Relation> {
        let physical = plan.rows.physical_cycles();
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        trace.ensure_hot(witness)?;
        CudaBytecodeAddress { trace, physical }.prepare(witness, inputs)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaBytecodeAddress {
    trace: Arc<ResidentTrace>,
    physical: usize,
}

pub(crate) enum AddressRequest {
    Start {
        shape: Shape,
        fused: Range<usize>,
        eq: Vec<Scalar>,
        inputs: Arc<Vec<Device>>,
        first: bool,
        entry: usize,
        entry_weight: Scalar,
    },
    Sample {
        pairs: usize,
        bind: Option<Scalar>,
    },
    Finish(Scalar),
}

impl BytecodeAddressScanner<Scalar> for CudaBytecodeAddress {
    fn start(&self, input: BytecodeAddressInput<'_, Scalar>) -> Result<(), KernelError<Scalar>> {
        let workers = self.trace.workers();
        let shape = Shape::new(
            input.addresses,
            input.terms.len(),
            self.trace.cycles,
            workers,
        );
        let mut factors = (0..workers)
            .map(|_| Vec::with_capacity(shape.factors()))
            .collect::<Vec<_>>();
        let mut columns = Vec::with_capacity(shape.columns());
        for (stage, term) in input.terms.iter().enumerate() {
            extend_factors(&mut factors, term.cycle, Scalar::one(), self.trace.cycles);
            let padding = if input.fused.contains(&stage) {
                Scalar::zero()
            } else {
                EqPolynomial::suffix_sum(term.cycle, self.physical)
            };
            columns.extend([term.weight, term.raf, padding].map(AbiType::to_device));
            columns.extend(term.values.iter().map(|&x| {
                let value = if term.complement {
                    Scalar::one() - x
                } else {
                    x
                };
                value.to_device()
            }));
        }
        let inputs = Arc::new(columns);
        let requests = factors
            .into_iter()
            .enumerate()
            .map(|(worker, eq)| AddressRequest::Start {
                shape,
                eq,
                inputs: Arc::clone(&inputs),
                fused: input.fused.clone(),
                first: worker == 0,
                entry: input.entry_index,
                entry_weight: input.entry_weight,
            });
        let _ = self
            .trace
            .bytecode_address(requests)
            .map_err(device_error)?;
        Ok(())
    }

    fn sample(
        &self,
        bind: Option<Scalar>,
        pairs: usize,
    ) -> Result<[Scalar; 2], SumcheckKernelError<Scalar>> {
        let requests = (0..self.trace.workers()).map(|_| AddressRequest::Sample { pairs, bind });
        self.trace
            .bytecode_address(requests)
            .and_then(combine)
            .map_err(round_error)
    }

    fn finish(&self, bind: Scalar) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        let requests = (0..self.trace.workers()).map(|_| AddressRequest::Finish(bind));
        let mut shards = self
            .trace
            .bytecode_address(requests)
            .map_err(round_error)?
            .into_iter();
        let invalid = SumcheckKernelError::InvariantViolation {
            reason: "missing bound bytecode table",
        };
        let Some(mut out) = shards.next() else {
            return Err(invalid);
        };
        // Only the inner product is partitioned. Every worker bound
        // the same stage-value columns, so take one copy of those.
        let Some(sum) = out.first_mut() else {
            return Err(invalid);
        };
        for shard in shards {
            let Some(value) = shard.first() else {
                return Err(invalid);
            };
            *sum += *value;
        }
        Ok(out)
    }
}

pub(super) struct ProductTables {
    src: Buffer,
    dst: Buffer,
    partials: Buffer,
    out: Buffer,
    terms: usize,
    pairs: usize,
    started: bool,
}

impl ProductTables {
    fn partials(cells: usize) -> usize {
        2 * (cells / 2).div_ceil(THREADS as usize)
    }

    pub(super) fn scratch(cells: usize, terms: usize) -> usize {
        cells + Self::partials(cells) + terms.max(2)
    }

    /// Checks that `new` accepts `terms` column pairs of `words` rows. The
    /// launches index the `2 * words * terms` source fields with u32 offsets.
    pub(super) fn check(words: usize, terms: usize) -> Result<(), CudaError> {
        if words < 2 || !words.is_power_of_two() {
            return Err(table_mismatch(words, words.next_power_of_two().max(2)));
        }
        if !(1..=STAGES + 1).contains(&terms) {
            return Err(table_mismatch(terms, terms.clamp(1, STAGES + 1)));
        }
        let fields = words.saturating_mul(2 * terms);
        if fields > u32::MAX as usize {
            return Err(CudaError::Contract {
                operation: "product tables",
                violation: Violation::LaunchDimension { len: fields },
            });
        }
        Ok(())
    }

    pub(super) fn new(
        stream: Stream<'_>,
        src: Buffer,
        words: usize,
        terms: usize,
    ) -> Result<Self, CudaError> {
        Self::check(words, terms)?;
        if src.len() != 2 * words * terms {
            return Err(table_mismatch(src.len(), 2 * words * terms));
        }
        let cells = words * terms;
        Ok(Self {
            src,
            dst: Buffer::alloc(stream, cells)?,
            partials: Buffer::alloc(stream, Self::partials(cells))?,
            out: Buffer::alloc(stream, terms.max(2))?,
            terms,
            pairs: words / 2,
            started: false,
        })
    }

    #[expect(unsafe_code, reason = "typed launch on checked product tables")]
    pub(super) fn sample(
        &mut self,
        kernels: &BytecodeKernels<Scalar>,
        stream: Stream<'_>,
        pairs: usize,
        bind: Option<Scalar>,
    ) -> Result<Vec<Scalar>, CudaError> {
        if self.started != bind.is_some() {
            return Err(out_of_order());
        }
        if pairs != self.pairs {
            return Err(table_mismatch(pairs, self.pairs));
        }
        if pairs == 0 {
            return Err(table_mismatch(pairs, 1));
        }
        let blocks = dimension(pairs * self.terms)?.div_ceil(THREADS);
        // SAFETY: the sample launch reads 4 * pairs * terms fields of `src`,
        // or 8 * pairs * terms when it folds them into the first
        // 4 * pairs * terms of `dst`, and writes two partials per block.
        // `new` sized `src` for the first call, `dst` for the first fold and
        // `partials` for the first call's blocks, and `check` kept every
        // offset below 2^32. `pairs == self.pairs` keeps each later call
        // inside the table the previous call left in `src`. The two-block
        // reduce writes `out[0]` and `out[1]`, so `new` allocates two
        // outputs even for one term.
        unsafe {
            kernels.bytecode_sample.launch(
                stream,
                Grid::new(blocks, THREADS),
                &self.src,
                dimension(pairs)?,
                dimension(self.terms)?,
                u32::from(bind.is_some()),
                bind.unwrap_or_default(),
                &mut self.dst,
                &mut self.partials,
            )?;
            kernels.bytecode_reduce.launch(
                stream,
                Grid::new(2, THREADS),
                &self.partials,
                blocks,
                &mut self.out,
            )?;
        }
        if bind.is_some() {
            std::mem::swap(&mut self.src, &mut self.dst);
        }
        self.started = true;
        self.pairs /= 2;
        download(stream, &self.out, 2)
    }

    pub(super) fn columns(
        &self,
        stream: Stream<'_>,
        pairs: usize,
    ) -> Result<Vec<Scalar>, CudaError> {
        if !self.started {
            return Err(out_of_order());
        }
        let expected = (2 * self.pairs).max(1);
        if pairs != expected {
            return Err(table_mismatch(pairs, expected));
        }
        download(stream, &self.src, 4 * pairs * self.terms)
    }
}

pub(crate) struct BytecodeWorker {
    pub(super) kernels: BytecodeKernels<Scalar>,
    tables: HashMap<u64, ProductTables>,
    pub(super) cycles: HashMap<u64, CycleTables>,
}

fn table_mismatch(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "product tables",
        violation: Violation::LengthMismatch { from, to },
    }
}

fn out_of_order() -> CudaError {
    CudaError::Contract {
        operation: "product tables",
        violation: Violation::OutOfOrder,
    }
}

fn missing() -> CudaError {
    CudaError::Contract {
        operation: "bytecode address tables",
        violation: Violation::MissingAllocation,
    }
}

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "bytecode address dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

impl BytecodeWorker {
    #[expect(unsafe_code, reason = "load the embedded typed image")]
    pub fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/bytecode.fatbin"));
        // SAFETY: bytecode.cu includes the generated launch declarations.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            tables: HashMap::new(),
            cycles: HashMap::new(),
        })
    }

    pub fn release(&mut self, id: u64) {
        let _ = self.tables.remove(&id);
        let _ = self.cycles.remove(&id);
    }

    #[expect(unsafe_code, reason = "typed launches on checked bytecode tables")]
    pub fn address(
        &mut self,
        context: &Context,
        id: u64,
        rows: &DeviceRows,
        hot: &Hot,
        request: AddressRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        match request {
            AddressRequest::Start {
                shape,
                fused,
                eq,
                inputs,
                first,
                entry,
                entry_weight,
            } => {
                let live = hot.len();
                let Shape {
                    words,
                    stages,
                    width,
                    height,
                } = shape;
                if words != hot.bytecode_len() {
                    return Err(size_error(words, hot.bytecode_len()));
                }
                if words < 2 {
                    return Err(size_error(words, 2));
                }
                if words > u32::MAX as usize {
                    return Err(CudaError::Contract {
                        operation: "bytecode address dimensions",
                        violation: Violation::LaunchDimension { len: words },
                    });
                }
                if !(1..=STAGES).contains(&stages) {
                    return Err(size_error(stages, stages.clamp(1, STAGES)));
                }
                if !width.is_power_of_two() {
                    return Err(size_error(width, width.next_power_of_two()));
                }
                if width > 1 << 16 {
                    return Err(size_error(width, 1 << 16));
                }
                if !(1..=1 << 16).contains(&height) {
                    return Err(size_error(height, height.clamp(1, 1 << 16)));
                }
                if live > width * height {
                    return Err(size_error(live, width * height));
                }
                for (from, to) in [
                    (hot.ram.len(), live),
                    (rows.len(), live),
                    (eq.len(), shape.factors()),
                    (inputs.len(), shape.columns()),
                ] {
                    if from != to {
                        return Err(size_error(from, to));
                    }
                }
                let terms = stages + 1;
                let cells = shape.cells();
                let n = dimension(shape.slots())?;
                let mut src = Buffer::alloc(stream, 2 * cells)?;
                {
                    let mut sums = DeviceBuffer::alloc(stream, n as usize)?;
                    let live = dimension(live)?;
                    let eq = upload(stream, &eq)?;
                    let mut data = Buffer::alloc(stream, inputs.len())?;
                    data.copy_in(stream, 0, &inputs)?;
                    // SAFETY: Hot validated PC < the program length and
                    // AddressGeometry checked that length against words.
                    // Each stage owns a disjoint range of words buckets.
                    unsafe {
                        self.kernels.bytecode_clear.launch(
                            stream,
                            Grid::new(n.div_ceil(THREADS), THREADS),
                            &mut sums,
                            n,
                        )?;
                        if live != 0 {
                            self.kernels.bytecode_push.launch(
                                stream,
                                Grid::new(live.div_ceil(THREADS), THREADS),
                                rows.values(),
                                rows.ids(),
                                rows.tails(),
                                &hot.pc,
                                live,
                                dimension(words)?,
                                dimension(stages)?,
                                dimension(fused.start)?,
                                dimension(fused.end)?,
                                &eq,
                                width.ilog2(),
                                dimension(height)?,
                                &mut sums,
                            )?;
                        }
                        self.kernels.bytecode_terms.launch(
                            stream,
                            Grid::new(dimension(cells)?.div_ceil(THREADS), THREADS),
                            &hot.pc,
                            live,
                            dimension(words)?,
                            dimension(stages)?,
                            &sums,
                            &data,
                            u32::from(first),
                            dimension(entry)?,
                            entry_weight,
                            &mut src,
                        )?;
                    }
                }
                let state = ProductTables::new(stream, src, words, terms)?;
                let _ = self.tables.insert(id, state);
                Ok(Vec::new())
            }
            AddressRequest::Sample { pairs, bind } => {
                let tables = self.tables.get_mut(&id).ok_or_else(missing)?;
                tables.sample(&self.kernels, stream, pairs, bind)
            }
            AddressRequest::Finish(bind) => {
                let mut tables = self.tables.remove(&id).ok_or_else(missing)?;
                if tables.pairs != 0 {
                    return Err(size_error(tables.pairs, 0));
                }
                // SAFETY: one pair per term remains and all terms fit in one block.
                unsafe {
                    self.kernels.bytecode_finish.launch(
                        stream,
                        Grid::new(1, THREADS),
                        &tables.src,
                        dimension(tables.terms)?,
                        bind,
                        &mut tables.out,
                    )?;
                }
                download(stream, &tables.out, tables.terms)
            }
        }
    }
}
