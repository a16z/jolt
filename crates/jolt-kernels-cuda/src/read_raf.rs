use std::collections::HashMap;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::instruction::CANONICAL_INSTRUCTION_ADDRESS;
use jolt_cuda::{AbiType, Context, CudaError, DeviceBuffer, Grid, Lane, Module, Stream, Violation};
use jolt_field::{One, Zero};
use jolt_kernels::__device::{
    ReadRafCycle, ReadRafPhase, ReadRafScanner, ReadRafStep, READ_RAF_CHUNK,
};
use jolt_kernels::{KernelError, ProofSession, ProverInputs, SumcheckKernelError};
use jolt_lookup_tables::tables::Suffixes;
use jolt_lookup_tables::{LookupTableKind, XLEN};
use jolt_poly::{split_eq_vars, GruenSplitEqPolynomial, TensorEqTable};
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_witness::JoltWitnessPlane;

use crate::abi::{ReadRafKernels, READ_RAF_RUN, READ_RAF_SLOTS};
use crate::hot::HotSource;
use crate::lookup::Lookup;
use crate::prefix::dimension;
use crate::resident::{ResidentTrace, Runtime};
use crate::rounds::{
    dense_rows, download, reduction_chunks, state_error, upload, BindPrefix, Buffer, LastRound,
    RoundPlan, RoundScratch, BUCKET_SLOTS, REDUCE_THREADS, THREADS,
};
use crate::slot::{device_error, round_error, Decline, DeviceKernel, Kernel, Plan, PlanContext};
use crate::Scalar;

type Relation = InstructionReadRaf<Scalar>;
type Kernels = ReadRafKernels<Scalar>;
type Table = LookupTableKind<XLEN>;
type Device = <Scalar as AbiType>::Device;
const FIELD: usize = size_of::<Device>();
const RAF: usize = 6;
const DIGITS: usize = 16;
const CHUNK: usize = READ_RAF_CHUNK;
// read_raf.cu spells the digit and chunk sizes as literals.
const _: () = assert!(CHUNK == 256 && DIGITS == 16 && Table::COUNT < 64 && THREADS == 128);
const _: () = assert!(16 + 8 * READ_RAF_SLOTS <= 64);

const WINDOW: usize = 1 << 23;
const BUCKETS: usize = CHUNK + DIGITS;
const EQ_OFFSET: usize = DIGITS * CHUNK;
const ADDRESS_THREADS: u32 = 256;
const PRODUCTS: usize = if cfg!(feature = "akita") {
    DIGITS * CHUNK + 1
} else {
    8 * CHUNK * CHUNK
};

fn table_len(columns: usize) -> usize {
    CHUNK * (DIGITS + 1) + if columns == 9 { PRODUCTS } else { 0 }
}

fn dense_limit(columns: usize) -> usize {
    dense_rows(columns, 4 << 30)
}

/// Whether the suffix is unchanged for every remaining width >= 8, so a row
/// may wait behind its leading zero bytes.
fn width_invariant(op: Suffixes) -> bool {
    match op {
        Suffixes::DivByZero
        | Suffixes::RightShift
        | Suffixes::RightShiftHelper
        | Suffixes::SignExtension
        | Suffixes::LeftShift
        | Suffixes::SignExtensionUpperHalf
        | Suffixes::SignExtensionRightOperand
        | Suffixes::RightShiftW
        | Suffixes::RightShiftWHelper
        | Suffixes::LeftShiftWHelper
        | Suffixes::LeftShiftW
        | Suffixes::SignExtensionW
        | Suffixes::XorRotL1Pairs
        | Suffixes::TopYBit => false,
        Suffixes::One
        | Suffixes::And
        | Suffixes::AndNot
        | Suffixes::Xor
        | Suffixes::Or
        | Suffixes::RightOperand
        | Suffixes::RightOperandW
        | Suffixes::UpperWord
        | Suffixes::LowerWord
        | Suffixes::LowerHalfWord
        | Suffixes::LessThan
        | Suffixes::GreaterThan
        | Suffixes::Eq
        | Suffixes::LeftOperandIsZero
        | Suffixes::RightOperandIsZero
        | Suffixes::Lsb
        | Suffixes::Pow2
        | Suffixes::Pow2W
        | Suffixes::Rev8W
        | Suffixes::RightShiftPadding
        | Suffixes::OverflowBitsZero
        | Suffixes::XorRot16
        | Suffixes::XorRot24
        | Suffixes::XorRot32
        | Suffixes::XorRot63
        | Suffixes::XorRotW16
        | Suffixes::XorRotW12
        | Suffixes::XorRotW8
        | Suffixes::XorRotW7
        | Suffixes::Pow2OffsetW
        | Suffixes::Pext
        | Suffixes::PextHelper
        | Suffixes::WindowSign
        | Suffixes::WindowSignPow2
        | Suffixes::XorRotW22
        | Suffixes::XorRotW19
        | Suffixes::XorRotW6
        | Suffixes::X31Y0
        | Suffixes::Pow2OffsetB
        | Suffixes::Pow2OffsetH
        | Suffixes::ShiftDataB
        | Suffixes::ShiftDataH
        | Suffixes::ShiftDataW
        | Suffixes::OffsetScaleB
        | Suffixes::OffsetScaleH
        | Suffixes::OffsetScaleW
        | Suffixes::BottomXBit
        | Suffixes::AddressOffsetB
        | Suffixes::AddressOffsetH
        | Suffixes::AddressOffsetW
        | Suffixes::XorRot2
        | Suffixes::XorRot61 => true,
    }
}

pub(crate) struct ReadRaf;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct Layout {
    words: [u64; 128],
    count: usize,
    bins: usize,
    reuse: u64,
}

impl Layout {
    fn new(present: u64) -> Self {
        let mut words = [0; 128];
        let mut lanes = RAF;
        let mut reuse = 1;
        let (map, descriptors) = words.split_at_mut(64);
        let selected = map
            .iter_mut()
            .skip(1)
            .zip(Table::iter())
            .filter(|(_, table)| present & (1 << table.index()) != 0);
        let mut tables = 1;
        for ((compact, table), word) in selected.zip(descriptors.iter_mut().skip(1)) {
            *compact = tables as u64;
            tables += 1;
            let ops = table.suffixes();
            if ops.iter().copied().all(width_invariant) {
                reuse |= 1 << (table.index() + 1);
            }
            *word = ops.len() as u64 | ((lanes as u64) << 3);
            for (i, op) in ops.iter().enumerate() {
                *word |= (*op as u64) << (16 + 8 * i);
            }
            lanes += ops.len();
        }
        Self {
            words,
            count: lanes * CHUNK,
            bins: 2 * tables,
            reuse,
        }
    }

    fn storage(&self, live: usize, columns: usize, eq: usize) -> Storage {
        let keys = self.bins * BUCKETS;
        let len = live.div_ceil(2).min(dense_limit(columns));
        // The sorted window borrows both cycle buffers before the first bind.
        let rows = live.min(WINDOW);
        Storage {
            weights: (EQ_OFFSET + eq).max(table_len(columns)),
            data: rows.max(columns * len),
            spare: (rows * 16).div_ceil(FIELD).max(columns * len.div_ceil(2)),
            totals: self.count / CHUNK * BUCKETS,
            counters: keys * live.div_ceil(WINDOW),
            plan: 3 * keys + 2,
        }
    }
}

struct Storage {
    weights: usize,
    data: usize,
    spare: usize,
    totals: usize,
    counters: usize,
    plan: usize,
}

impl DeviceKernel<Relation> for ReadRaf {
    fn plan(
        &self,
        cx: PlanContext,
        inputs: &ProverInputs<'_, Scalar, Relation>,
    ) -> Result<Plan, Decline> {
        let dims = inputs.relation.dimensions();
        let log = dims.log_t();
        let virtuals = dims.num_virtual_ra_polys();
        let workers = cx.workers;
        let cycles = cx.rows.cycles();
        if log > 30
            || cycles != 1usize << log
            || dims.instruction_address_bits() != 128
            || !DIGITS.is_multiple_of(virtuals)
            || Table::iter().any(|t| t.suffixes().len() > READ_RAF_SLOTS)
        {
            return Err(Decline::UnsupportedShape("instruction read-RAF geometry"));
        }
        let columns = virtuals + 1;
        let local = cycles / workers;
        let high = 1usize << split_eq_vars(log).high;
        if LastRound::HOST.reached(local / 2) {
            return Err(Decline::BelowMinimumSize);
        }
        let eq = cycles / high + high / workers;
        let layout = Layout::new(u64::MAX);
        let scratch = RoundScratch::fields_for(log, workers, columns + 1);
        cx.one_hot_with(HotSource::Lookup, |live| {
            let mem = layout.storage(live, columns, eq);
            (mem.weights + mem.data + mem.spare + mem.totals * 3 + scratch) * FIELD
                + (mem.counters + mem.plan) * size_of::<u32>()
                + size_of_val(&layout.words)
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
        let live = plan.rows.physical_cycles();
        let dims = inputs.relation.dimensions();
        let point = &inputs.points.lookup_output;
        if point.len() != dims.log_t() {
            return Err(KernelError::TableSizeMismatch {
                table: "instruction claim-reduction point".to_owned(),
                expected: dims.log_t(),
                got: point.len(),
            });
        }
        let trace = ResidentTrace::acquire(runtime, session, plan)?;
        let present = trace.ensure_lookup().map_err(device_error)?;
        let layout = Arc::new(Layout::new(present));
        let scanner = CudaReadRaf {
            trace,
            columns: dims.num_virtual_ra_polys() + 1,
            layout,
        };
        scanner.prepare(inputs, live, present)
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CudaReadRaf {
    trace: Arc<ResidentTrace>,
    columns: usize,
    layout: Arc<Layout>,
}

pub(crate) struct EqShard {
    values: Vec<Scalar>,
    log_width: u32,
}

impl EqShard {
    fn validate(&self, rows: usize) -> Result<(), CudaError> {
        if self.log_width >= 32 {
            return Err(CudaError::Contract {
                operation: "instruction read-RAF equality width",
                violation: Violation::LaunchDimension {
                    len: 1usize.checked_shl(self.log_width).unwrap_or(usize::MAX),
                },
            });
        }
        let width = 1 << self.log_width;
        let needed = width + rows.div_ceil(width);
        if self.values.len() < needed {
            return Err(size_error(self.values.len(), needed));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) struct CycleRound {
    need_zero: bool,
    pairs: usize,
    gather: bool,
}

pub(crate) enum ReadRafRequest {
    Start {
        layout: Arc<Layout>,
        eq: EqShard,
        cycle: CyclePlan,
    },
    Phase {
        shift: usize,
        weights: Arc<[Scalar; CHUNK]>,
    },
    Cycle {
        round: CycleRound,
        tables: Arc<[Device]>,
        tail: Arc<[Scalar]>,
    },
    Bind {
        round: CycleRound,
        r: Scalar,
    },
    Flags(EqShard),
}

impl CudaReadRaf {
    fn shards(&self, point: &[Scalar]) -> impl Iterator<Item = EqShard> {
        let eq = TensorEqTable::new(point);
        let height = eq.e_out().len() / self.trace.workers();
        (0..self.trace.workers()).map(move |worker| EqShard {
            values: eq
                .e_in()
                .iter()
                .chain(eq.e_out().iter().skip(worker * height).take(height))
                .copied()
                .collect(),
            log_width: eq.e_in().len().ilog2(),
        })
    }

    fn sum(
        &self,
        requests: impl Iterator<Item = ReadRafRequest>,
        count: usize,
    ) -> Result<Vec<Scalar>, CudaError> {
        let mut results = vec![Scalar::zero(); count];
        for reply in self.trace.read_raf(requests)? {
            if reply.len() != count {
                return Err(size_error(reply.len(), count));
            }
            for (sum, term) in results.iter_mut().zip(reply) {
                *sum += term;
            }
        }
        Ok(results)
    }
}

impl ReadRafScanner<Scalar> for CudaReadRaf {
    fn start(
        &self,
        point: &[Scalar],
        eq: &GruenSplitEqPolynomial<Scalar>,
    ) -> Result<ReadRafPhase<Scalar>, KernelError<Scalar>> {
        let workers = self.trace.workers();
        let plans = RoundPlan::shards(eq, workers).map_err(device_error)?;
        let requests = self
            .shards(point)
            .zip(plans)
            .map(|(eq, plan)| ReadRafRequest::Start {
                layout: Arc::clone(&self.layout),
                eq,
                cycle: CyclePlan {
                    columns: self.columns,
                    pairs: self.trace.cycles / (2 * workers),
                    plan,
                },
            });
        self.sum(requests, self.layout.count)
            .map(ReadRafPhase)
            .map_err(device_error)
    }

    fn phase(
        &self,
        suffix_bits: usize,
        previous: &[Scalar],
    ) -> Result<ReadRafPhase<Scalar>, SumcheckKernelError<Scalar>> {
        let weights: Arc<[Scalar; CHUNK]> = Arc::new(
            previous
                .try_into()
                .map_err(|_| round_error(size_error(previous.len(), CHUNK)))?,
        );
        let requests = (0..self.trace.workers()).map(|_| ReadRafRequest::Phase {
            shift: suffix_bits,
            weights: Arc::clone(&weights),
        });
        self.sum(requests, self.layout.count)
            .map(ReadRafPhase)
            .map_err(round_error)
    }

    fn cycle(
        &self,
        step: ReadRafCycle<'_, Scalar>,
        pairs: usize,
        need_zero: bool,
    ) -> Result<ReadRafStep<Scalar>, SumcheckKernelError<Scalar>> {
        let workers = self.trace.workers();
        if !pairs.is_multiple_of(workers) || pairs < workers {
            let to = pairs.next_multiple_of(workers).max(workers);
            return Err(round_error(size_error(pairs, to)));
        }
        let local = pairs / workers;
        let round = CycleRound {
            need_zero,
            pairs: local,
            gather: LastRound::HOST.reached(local),
        };
        let count = self.columns;
        let requests: Vec<_> = match step {
            ReadRafCycle::Start {
                combined,
                tail,
                digits,
            } => {
                let tables: Arc<[Device]> = combined
                    .iter()
                    .chain(digits.iter().flatten())
                    .copied()
                    .map(AbiType::to_device)
                    .collect();
                let tail: Arc<[Scalar]> = tail.into();
                (0..workers)
                    .map(|_| ReadRafRequest::Cycle {
                        round,
                        tables: Arc::clone(&tables),
                        tail: Arc::clone(&tail),
                    })
                    .collect()
            }
            ReadRafCycle::Bind(r) => (0..workers)
                .map(|_| ReadRafRequest::Bind { round, r })
                .collect(),
        };
        if !round.gather {
            let mut samples = self
                .sum(requests.into_iter(), count + usize::from(need_zero))
                .map_err(round_error)?;
            let zero = need_zero.then(|| samples.remove(0));
            return Ok(ReadRafStep::Samples(zero, samples));
        }
        let mut columns: Vec<_> = (0..count).map(|_| Vec::with_capacity(2 * pairs)).collect();
        for shard in self
            .trace
            .read_raf(requests.into_iter())
            .map_err(round_error)?
        {
            if shard.len() != 2 * local * count {
                return Err(round_error(size_error(shard.len(), 2 * local * count)));
            }
            for row in shard.chunks_exact(count) {
                for (col, x) in columns.iter_mut().zip(row) {
                    col.push(*x);
                }
            }
        }
        Ok(ReadRafStep::Columns(columns))
    }

    fn flags(&self, point: &[Scalar]) -> Result<Vec<Scalar>, SumcheckKernelError<Scalar>> {
        self.sum(
            self.shards(point).map(ReadRafRequest::Flags),
            Table::COUNT + 1,
        )
        .map_err(round_error)
    }
}

const STATE: &str = "instruction read-RAF state";

fn size_error(from: usize, to: usize) -> CudaError {
    CudaError::Contract {
        operation: "instruction read-RAF dimensions",
        violation: Violation::LengthMismatch { from, to },
    }
}

pub(crate) struct ReadRafWorker {
    kernels: Kernels,
    states: HashMap<u64, State>,
}

enum State {
    Address(Address),
    Cycle(Cycle),
}

struct Bins {
    hist: DeviceBuffer<u32>,
    sums: DeviceBuffer<u64>,
    out: Buffer,
}

impl Bins {
    fn new(stream: Stream<'_>, count: usize, counters: usize) -> Result<Self, CudaError> {
        Ok(Self {
            hist: DeviceBuffer::alloc(stream, counters)?,
            sums: DeviceBuffer::alloc(stream, count * BUCKET_SLOTS)?,
            out: Buffer::alloc(stream, count)?,
        })
    }

    #[expect(unsafe_code, reason = "typed histogram initialization")]
    fn clear(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        reset_hist: bool,
    ) -> Result<(), CudaError> {
        let n = dimension(self.sums.len())?;
        let counters = if reset_hist {
            dimension(self.hist.len())?
        } else {
            0
        };
        // SAFETY: one thread per slot in both disjoint arrays.
        unsafe {
            kernels.read_clear.launch(
                stream,
                Grid::new(n.max(counters).div_ceil(THREADS), THREADS),
                n,
                &mut self.sums,
                counters,
                &mut self.hist,
            )
        }
    }

    #[expect(unsafe_code, reason = "typed reduction of bounded limb sums")]
    fn finish(&mut self, kernels: &Kernels, stream: Stream<'_>) -> Result<Vec<Scalar>, CudaError> {
        let n = dimension(self.out.len())?;
        // SAFETY: new reserves one u64 per 32-bit field digit.
        unsafe {
            kernels.read_finish.launch(
                stream,
                Grid::new(n.div_ceil(THREADS), THREADS),
                &self.sums,
                n,
                &mut self.out,
            )?;
        }
        download(stream, &self.out, self.out.len())
    }
}

pub(crate) struct CyclePlan {
    columns: usize,
    pairs: usize,
    plan: RoundPlan,
}

struct Address {
    bins: Box<Bins>,
    plan: DeviceBuffer<u32>,
    table_bins: usize,
    layout: DeviceBuffer<u64>,
    weights: Buffer,
    data: Buffer,
    spare: Buffer,
    scratch: RoundScratch,
    columns: usize,
    log_width: u32,
    shift: usize,
    reuse: u64,
    zero_prefix: Scalar,
    zero_bins: Vec<Scalar>,
}

impl Address {
    fn new(
        stream: Stream<'_>,
        live: usize,
        eq: EqShard,
        layout: &Layout,
        cycle: CyclePlan,
    ) -> Result<Self, CudaError> {
        let CyclePlan {
            columns,
            pairs,
            plan,
        } = cycle;
        if !(2..=DIGITS + 1).contains(&columns) {
            return Err(size_error(columns, columns.clamp(2, DIGITS + 1)));
        }
        let virtuals = columns - 1;
        if !DIGITS.is_multiple_of(virtuals) {
            return Err(size_error(virtuals, virtuals.next_power_of_two()));
        }
        if live > pairs * 2 {
            return Err(size_error(live, pairs * 2));
        }
        eq.validate(live)?;
        let mut words = DeviceBuffer::alloc(stream, layout.words.len())?;
        words.copy_in(stream, 0, &layout.words)?;
        let values = eq
            .values
            .into_iter()
            .map(AbiType::to_device)
            .collect::<Vec<_>>();
        let mem = layout.storage(live, columns, values.len());
        let mut weights = Buffer::alloc(stream, mem.weights)?;
        weights.copy_in(stream, EQ_OFFSET, &values)?;
        Ok(Self {
            bins: Box::new(Bins::new(stream, mem.totals, mem.counters)?),
            plan: DeviceBuffer::alloc(stream, mem.plan)?,
            table_bins: layout.bins,
            layout: words,
            weights,
            columns,
            data: Buffer::alloc(stream, mem.data)?,
            spare: Buffer::alloc(stream, mem.spare)?,
            scratch: RoundScratch::with_terms(stream, plan, pairs, live.div_ceil(2), columns + 1)?,
            log_width: eq.log_width,
            shift: 120,
            reuse: layout.reuse,
            zero_prefix: Scalar::one(),
            zero_bins: Vec::new(),
        })
    }

    #[expect(
        unsafe_code,
        reason = "typed permutation and segmented suffix reductions"
    )]
    fn scan(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        lookup: &Lookup,
    ) -> Result<Vec<Scalar>, CudaError> {
        let lanes = self.bins.out.len() / BUCKETS;
        let live = lookup.len();
        if live == 0 {
            return Ok(vec![Scalar::zero(); lanes * CHUNK]);
        }
        let keys = self.table_bins * BUCKETS;
        let rows = live.min(WINDOW);
        if rows > self.data.len() {
            return Err(size_error(self.data.len(), rows));
        }
        if rows * 16 > self.spare.len() * FIELD {
            return Err(size_error(self.spare.len() * FIELD, rows * 16));
        }
        let counters = live.div_ceil(WINDOW) * keys;
        if counters != self.bins.hist.len() {
            return Err(size_error(self.bins.hist.len(), counters));
        }
        if lookup.bits.len() != 2 * live {
            return Err(size_error(lookup.bits.len(), 2 * live));
        }
        let shift = dimension(self.shift)?;
        let tables = dimension(self.table_bins)?;
        self.bins.clear(kernels, stream, shift == 120)?;
        for (window, start) in (0..live).step_by(WINDOW).enumerate() {
            let n = dimension((live - start).min(WINDOW))?;
            let grid = Grid::new(n.div_ceil(ADDRESS_THREADS), ADDRESS_THREADS);
            let base = dimension(start)?;
            let offset = dimension(window * keys)?;
            // SAFETY: the preceding seed counted this window's active rows
            // at the next shift. The scan resets those counters and creates
            // disjoint cursor ranges with total length <= n. Each key adds
            // at most one partial job. Both cycle buffers are 16-byte aligned.
            unsafe {
                if shift == 120 {
                    kernels.read_count.launch(
                        stream,
                        grid,
                        &lookup.bits,
                        &lookup.flags,
                        base,
                        n,
                        &self.layout,
                        tables,
                        self.reuse,
                        offset,
                        &mut self.bins.hist,
                    )?;
                }
                kernels.read_offsets.launch(
                    stream,
                    Grid::new(1, ADDRESS_THREADS),
                    dimension(keys)?,
                    offset,
                    &mut self.bins.hist,
                    &mut self.plan,
                )?;
                kernels.read_seed.launch(
                    stream,
                    grid,
                    &lookup.bits,
                    &lookup.flags,
                    base,
                    n,
                    &self.layout,
                    tables,
                    self.reuse,
                    offset,
                    &mut self.bins.hist,
                    &mut self.plan,
                    shift,
                    &self.weights,
                    self.log_width,
                    &mut self.data,
                    &mut self.spare,
                )?;
                kernels.read_bins.launch(
                    stream,
                    Grid::new(
                        (n.div_ceil(READ_RAF_RUN) + dimension(keys)?).min(n),
                        ADDRESS_THREADS,
                    ),
                    shift,
                    u32::from(CANONICAL_INSTRUCTION_ADDRESS),
                    dimension(lanes)?,
                    tables,
                    &self.plan,
                    &self.data,
                    &self.spare,
                    &self.weights,
                    &self.layout,
                    &mut self.bins.sums,
                )?;
            }
        }
        let mut values = self.bins.finish(kernels, stream)?;
        if self.shift == 120 {
            self.zero_bins = values.split_off(lanes * CHUNK);
            let (waiting, _) = self.zero_bins.as_chunks_mut::<DIGITS>();
            for row in waiting.iter_mut() {
                let mut sum = Scalar::zero();
                for value in row.iter_mut().rev() {
                    sum += *value;
                    *value = sum;
                }
            }
            // The last RAF lane tests the upper suffix for all ones. For
            // waiting rows this first holds when that suffix is empty.
            if CANONICAL_INSTRUCTION_ADDRESS {
                let [_, _, _, shift_full, _, upper_all_ones, ..] = waiting else {
                    return Err(size_error(waiting.len(), RAF));
                };
                for (v, &mass) in upper_all_ones.iter_mut().zip(shift_full.iter()).skip(7) {
                    *v = mass;
                }
            }
        } else {
            values.truncate(lanes * CHUNK);
        }
        let phase = (120 - self.shift) / 8;
        for ([first, ..], waiting) in values
            .as_chunks_mut::<CHUNK>()
            .0
            .iter_mut()
            .zip(self.zero_bins.as_chunks::<DIGITS>().0)
        {
            let digit = waiting
                .get(phase)
                .ok_or_else(|| size_error(DIGITS, phase + 1))?;
            *first += *digit * self.zero_prefix;
        }
        Ok(values)
    }
}

struct Cycle {
    columns: usize,
    live: usize,
    prefix: Option<BindPrefix>,
    tables: Buffer,
    tail: Arc<[Scalar]>,
    data: Buffer,
    spare: Buffer,
    scratch: RoundScratch,
}

impl Cycle {
    #[expect(
        unsafe_code,
        reason = "typed cycle reductions over decreasing disjoint columns"
    )]
    fn sample(
        &mut self,
        kernels: &Kernels,
        stream: Stream<'_>,
        lookup: &Lookup,
        round: CycleRound,
        bind: Option<Scalar>,
    ) -> Result<Vec<Scalar>, CudaError> {
        let CycleRound {
            need_zero,
            pairs,
            gather,
        } = round;
        let level = self.scratch.next(pairs, bind.is_some())?;
        let previous = self.live;
        let live = if bind.is_some() {
            previous.div_ceil(2)
        } else {
            previous
        };
        let dense = self.prefix.is_none();
        let store = bind.is_some() && live <= dense_limit(self.columns);
        if live > 2 * pairs {
            return Err(size_error(live, 2 * pairs));
        }
        if (dense && bind.is_none()) || (gather && !store) {
            return Err(CudaError::Contract {
                operation: STATE,
                violation: Violation::OutOfOrder,
            });
        }
        if dense {
            std::mem::swap(&mut self.data, &mut self.spare);
        }
        let width = match (self.prefix.as_mut(), bind) {
            (Some(prefix), Some(r)) => prefix.advance(stream, &mut self.spare, r)?,
            (None, Some(_)) => 2,
            (_, None) => 1,
        };
        let compact =
            cfg!(feature = "akita") && self.columns == 9 && !dense && width <= 4 && !need_zero;
        let blocks = dimension(live.div_ceil(2))?.div_ceil(THREADS).max(1);
        // SAFETY: spare holds either width prefix weights or the previous
        // dense table. Store starts only once all live rows fit in data.
        // The checked eq level and scratch cover these pairs. Tables,
        // data and spare are aligned CUDA allocations of whole scalars.
        unsafe {
            kernels.read_cycle.launch(
                stream,
                Grid::new(blocks, THREADS),
                &lookup.bits,
                &lookup.flags,
                &self.tables,
                &self.spare,
                dimension(if dense { previous } else { lookup.len() })?,
                dimension(self.columns)?,
                u32::from(dense),
                width,
                u32::from(store),
                u32::from(compact),
                bind.unwrap_or_default(),
                &mut self.data,
                &self.scratch.weights,
                level.log_width,
                level.inner,
                level.outer,
                &mut self.scratch.partials,
            )?;
        }
        self.live = live;
        if store {
            self.prefix = None;
        }
        if gather {
            let mut values = download(stream, &self.data, self.columns * live)?;
            for _ in live..2 * pairs {
                values.extend_from_slice(&self.tail);
            }
            return Ok(values);
        }
        let count = self.columns + usize::from(!compact);
        let terms = dimension(count)?;
        let chunks = reduction_chunks(blocks);
        let mut samples = if blocks == 1 {
            download(stream, &self.scratch.partials, count)?
        } else {
            let reduce = |src: &Buffer, n, parts, dst: &mut Buffer| {
                if dst.len() < (terms * parts) as usize {
                    return Err(size_error(dst.len(), (terms * parts) as usize));
                }
                // SAFETY: each initialized row of n partials is covered
                // by parts whole-warp blocks writing one sum apiece.
                unsafe {
                    kernels.read_reduce.launch(
                        stream,
                        Grid::new(terms * parts, REDUCE_THREADS),
                        src,
                        n,
                        parts,
                        dst,
                    )
                }
            };
            if chunks > 1 {
                // The cycle launch has consumed the prefix weights or
                // previous dense rows on this stream. Only data survives.
                reduce(&self.scratch.partials, blocks, chunks, &mut self.spare)?;
                reduce(&self.spare, chunks, 1, &mut self.scratch.out)?;
            } else {
                reduce(&self.scratch.partials, blocks, 1, &mut self.scratch.out)?;
            }
            download(stream, &self.scratch.out, count)?
        };
        if !need_zero && !compact {
            let _ = samples.remove(0);
        }
        Ok(samples)
    }
}

impl ReadRafWorker {
    #[expect(unsafe_code, reason = "load embedded nvcc image")]
    pub(crate) fn load(context: &Context) -> Result<Self, CudaError> {
        const IMAGE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/read_raf.fatbin"));
        // SAFETY: read_raf.cu includes the generated prototypes for both fields.
        let kernels = unsafe { Module::load(context, IMAGE)? };
        Ok(Self {
            kernels,
            states: HashMap::new(),
        })
    }

    pub(crate) fn release(&mut self, id: u64) {
        let _ = self.states.remove(&id);
    }

    #[expect(
        unsafe_code,
        reason = "typed flag reduction over resident lookup bytes"
    )]
    pub(crate) fn handle(
        &mut self,
        context: &Context,
        id: u64,
        lookup: &Lookup,
        request: ReadRafRequest,
    ) -> Result<Vec<Scalar>, CudaError> {
        let stream = context.stream(Lane::Compute);
        let kernels = &self.kernels;
        match request {
            ReadRafRequest::Start { layout, eq, cycle } => {
                let mut scan = Address::new(stream, lookup.len(), eq, &layout, cycle)?;
                let values = scan.scan(kernels, stream, lookup)?;
                let _ = self.states.insert(id, State::Address(scan));
                Ok(values)
            }
            ReadRafRequest::Phase { shift, weights } => {
                let scan = match self.states.get_mut(&id) {
                    Some(State::Address(scan)) => scan,
                    other => return Err(state_error(STATE, other)),
                };
                if scan.shift.checked_sub(8) != Some(shift) {
                    return Err(size_error(shift.saturating_add(8), scan.shift));
                }
                let [zero, ..] = weights.as_ref();
                scan.zero_prefix *= *zero;
                let mut finished = Vec::with_capacity(CHUNK + 1);
                finished.extend(weights.iter().copied().map(AbiType::to_device));
                finished.push(scan.zero_prefix.to_device());
                let previous = (120 - scan.shift) / 8;
                scan.weights
                    .copy_in(stream, previous * (CHUNK + 1), &finished)?;
                scan.shift = shift;
                scan.scan(kernels, stream, lookup)
            }
            ReadRafRequest::Cycle {
                round,
                tables,
                tail,
            } => {
                let mut scan = match self.states.remove(&id) {
                    Some(State::Address(scan)) => scan,
                    other => return Err(state_error(STATE, other)),
                };
                if scan.shift != 0 {
                    return Err(size_error(scan.shift, 0));
                }
                if tables.len() != CHUNK * (DIGITS + 1) {
                    return Err(size_error(tables.len(), CHUNK * (DIGITS + 1)));
                }
                if tail.len() != scan.columns {
                    return Err(size_error(tail.len(), scan.columns));
                }
                scan.weights.copy_in(stream, 0, &tables)?;
                if scan.columns == 9 {
                    // SAFETY: table_len reserves PRODUCTS entries after the uploaded digits.
                    unsafe {
                        kernels.read_table.launch(
                            stream,
                            Grid::new(dimension(PRODUCTS)?.div_ceil(THREADS), THREADS),
                            &mut scan.weights,
                        )?;
                    }
                }
                let mut cycle = Cycle {
                    live: lookup.len(),
                    columns: scan.columns,
                    prefix: Some(BindPrefix::default()),
                    tail,
                    tables: scan.weights,
                    data: scan.data,
                    spare: scan.spare,
                    scratch: scan.scratch,
                };
                let values = cycle.sample(kernels, stream, lookup, round, None)?;
                let _ = self.states.insert(id, State::Cycle(cycle));
                Ok(values)
            }
            ReadRafRequest::Bind { round, r } => {
                let cycle = match self.states.get_mut(&id) {
                    Some(State::Cycle(cycle)) => cycle,
                    other => return Err(state_error(STATE, other)),
                };
                let values = cycle.sample(kernels, stream, lookup, round, Some(r))?;
                if round.gather {
                    self.release(id);
                }
                Ok(values)
            }
            ReadRafRequest::Flags(eq) => {
                let n = dimension(lookup.len())?;
                if n == 0 {
                    return Ok(vec![Scalar::zero(); Table::COUNT + 1]);
                }
                eq.validate(lookup.len())?;
                let weights = upload(stream, &eq.values)?;
                let mut bins = Bins::new(stream, Table::COUNT + 1, 0)?;
                bins.clear(kernels, stream, true)?;
                // SAFETY: Lookup constructs bytes from validated table
                // indices. The extra output is the high-bit mass.
                unsafe {
                    kernels.read_flags.launch(
                        stream,
                        Grid::new(n.div_ceil(THREADS).min(8192), THREADS),
                        &lookup.flags,
                        n,
                        &weights,
                        eq.log_width,
                        dimension(Table::COUNT)?,
                        &mut bins.sums,
                    )?;
                }
                bins.finish(kernels, stream)
            }
        }
    }
}
