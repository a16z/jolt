//! Optimized instruction read+RAF checking (stage 5) kernel.
//!
//! Same math and phase structure as the reference kernel (see
//! `reference/instruction_read_raf.rs`): 8-variable prefix–suffix phases over
//! the 128 address rounds, then a plain multilinear product over the `log_T`
//! cycle rounds. Field arithmetic is exact, so every reorganization below
//! emits byte-identical round polynomials and output claims. The ported
//! legacy optimizations:
//!
//! - **Fused, block-bucketed phase scans**: the trace is cut once into
//!   cache-sized blocks whose cycle offsets are bucketed by (lookup table,
//!   RAF flag). Each phase is then one parallel pass: per block, condense
//!   the eq weights in cycle order, then accumulate the RAF and per-table
//!   suffix `Q` sums run by run, gathering only from the cache-resident
//!   block under one table and flag — no table-order gathers across the
//!   trace, and predictable dispatch.
//! - **Deferred-reduction accumulation** (`F::Accumulator`) with primitive
//!   scalar multiplies (`mul_u64`/`mul_u128`, no Montgomery conversion of the
//!   scalar): the scans avoid a full reduction per row; suffixes are
//!   classified once per table (`One` / {0,1}-valued / general) so most rows
//!   add instead of multiply.
//! - **Allocation-free address messages**: prefix/suffix extension
//!   evaluations go into per-thread scratch reused across the chunk domain
//!   (the reference allocates fresh eval vectors per point), evaluated at
//!   `c ∈ {0,2}` only with `s(1) = previous_claim − s(0)`.
//! - **Gruen split-eq cycle rounds** (`GruenSplitEqPolynomial`): the
//!   `eq(r_reduction, ·)` factor is never materialized or bound as a `T`-sized
//!   table; each round computes `q(t) = Σ_y E_out·E_in·(Val·Πra)(t, y)` with
//!   incrementally-updated factor evaluations and multiplies by the linear eq
//!   factor `ℓ(t)` once.
//! - **Split-eq flag claims**: the output lookup-table/RAF flag sums use the
//!   `E_hi ⊗ E_lo` factorization of `eq(r_cycle, ·)` instead of a `T`-sized
//!   eq table.
//! - **Shared witness rows**: stage 5 and the address preparations carry rows
//!   through the [`ProofSession`] to the cycle kernels. Random-access cycle
//!   consumers release the session's strong reference once they own the rows;
//!   streaming witnesses retain it to avoid replaying execution.

use crate::optimized::support::eq_round_error;
mod cycle_groups;
#[cfg(feature = "metal")]
pub(crate) mod metal;

use cycle_groups::CyclePairGroups;
#[cfg(feature = "metal")]
use std::mem::MaybeUninit;
use std::num::NonZeroU16;
use std::sync::Arc;

use jolt_claims::protocols::jolt::geometry::instruction::{
    InstructionReadRafDimensions, CANONICAL_INSTRUCTION_ADDRESS,
};
use jolt_claims::protocols::jolt::relations::instruction::InstructionReadRafOutputClaims;
use jolt_field::{Accumulator, JoltField};
use jolt_lookup_tables::tables::prefixes::{PrefixEval, ALL_PREFIXES};
use jolt_lookup_tables::tables::suffixes::{SuffixEval, Suffixes};
use jolt_lookup_tables::{LookupBits, LookupTableKind, XLEN as RISCV_XLEN};
use jolt_poly::{
    BindingOrder, EqPolynomial, GruenSplitEqPolynomial, Polynomial, TensorEqTable, UnivariatePoly,
};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::SumcheckInputClaims;
use jolt_verifier::stages::stage5::InstructionReadRaf;
use jolt_witness::JoltWitnessPlane;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa, PairedBranchTables};
use super::support::{
    accumulate_product_grid, map_indices, map_reduce_chunks, product_grid_scratch_len, repeat_hash,
    repeats_often, scan_chunk_size, GruenRoundMessage, LowDegreeProductSum, PrefixCycleWeights,
    RepeatCache, RoundProgress, TailFactorProducts,
};
use crate::constant_suffix::ConstantSuffix;
use crate::instruction_rows::InstructionCycleRow;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

/// Address variables bound per phase — identical to the reference kernel (and
/// to the legacy prover below its 2^24-cycle threshold).
const CHUNK_LEN: usize = 8;
const CHUNK_SIZE: usize = 1 << CHUNK_LEN;

/// Widest lazy branch set of the cycle tables: the 2^16-entry RA columns
/// outgrow the caches as their branch tables double, so past four branches
/// a gather round costs more than binding the `T/8` dense tables it saves.
const LAZY_MAX_WIDTH: usize = 4;

/// Lazy-RA index source: column `i` is the `i`-th most significant
/// `chunk_bits`-bit chunk of the per-cycle lookup index (always hot), off the
/// stage-5 rows.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct LookupIndexChunks {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    prefix_len: usize,
    chunks: usize,
    chunk_bits: usize,
}

impl LookupIndexChunks {
    #[cfg(feature = "metal")]
    pub(crate) fn rows(&self) -> &Arc<ConstantSuffix<InstructionCycleRow>> {
        &self.rows
    }

    /// The packed address before extracting the committed selector chunks.
    #[inline]
    pub(crate) fn packed_index(&self, cycle: usize) -> u128 {
        self.rows[cycle].lookup_index()
    }

    pub(crate) fn new(
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        chunks: usize,
        chunk_bits: usize,
    ) -> Self {
        let prefix_len = rows.prefix_len();
        Self {
            rows,
            prefix_len,
            chunks,
            chunk_bits,
        }
    }

    /// `gather_pairs` at `bits`-wide chunks. Always inlined, so a caller
    /// passing a literal `bits` gets immediate shifts instead of the generic
    /// u128 shift by a runtime amount.
    #[inline(always)]
    fn gather_chunk_pairs<F: JoltField>(
        &self,
        bits: usize,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) {
        let mask = (1u128 << bits) - 1;
        let stride = 1usize << bits;
        for branch in 0..width {
            let mut lo = self.rows[2 * row * width + branch].lookup_index();
            let mut hi = self.rows[(2 * row + 1) * width + branch].lookup_index();
            let base = branch * stride;
            for (out, table) in out.iter_mut().zip(tables).rev() {
                let pair = (
                    table[base + (lo & mask) as usize],
                    table[base + (hi & mask) as usize],
                );
                if branch == 0 {
                    *out = pair;
                } else {
                    out.0 += pair.0;
                    out.1 += pair.1;
                }
                lo >>= bits;
                hi >>= bits;
            }
        }
    }
}

impl ChunkIndexSource for LookupIndexChunks {
    fn constant_suffix_start(&self) -> usize {
        self.prefix_len
    }
    fn num_columns(&self) -> usize {
        self.chunks
    }

    fn cycles(&self) -> usize {
        self.rows.len()
    }

    #[inline]
    fn index(&self, i: usize, j: usize) -> Option<usize> {
        let shift = (self.chunks - 1 - i) * self.chunk_bits;
        let mask = (1u128 << self.chunk_bits) - 1;
        Some(((self.packed_index(j) >> shift) & mask) as usize)
    }

    fn gather_values<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [&mut [F]],
        output_row: usize,
    ) {
        let mut local = [0u128; 16];
        let mut heap;
        let indices = if width <= local.len() {
            &mut local[..width]
        } else {
            heap = vec![0; width];
            heap.as_mut_slice()
        };
        for (branch, index) in indices.iter_mut().enumerate() {
            *index = self.rows[row * width + branch].lookup_index();
        }
        let mask = (1u128 << self.chunk_bits) - 1;
        let stride = 1usize << self.chunk_bits;
        for (column, table) in out.iter_mut().zip(tables).rev() {
            let mut sum = F::Accumulator::default();
            for (branch, index) in indices.iter_mut().enumerate() {
                sum.add(table[branch * stride + (*index & mask) as usize]);
                *index >>= self.chunk_bits;
            }
            column[output_row] = sum.reduce();
        }
    }

    #[inline(always)]
    fn visit_paired_branches<F: JoltField, const BRANCHES: usize>(
        &self,
        tables: &PairedBranchTables<F>,
        start: usize,
        visit: impl FnMut(usize, F),
    ) {
        if self.chunk_bits == 4 {
            tables.visit_four_bit::<BRANCHES>(
                tables.columns(),
                |branch| self.packed_index(start + branch),
                visit,
            );
        } else {
            tables.visit_indexed(self, 0..tables.columns(), start, BRANCHES / 2, visit);
        }
    }

    #[inline]
    fn gather_pairs<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) {
        match self.chunk_bits {
            4 => self.gather_chunk_pairs(4, tables, width, row, out),
            16 => self.gather_chunk_pairs(16, tables, width, row, out),
            bits => self.gather_chunk_pairs(bits, tables, width, row, out),
        }
    }
}

/// Lazy-RA index source for the combined cycle value: the packed claim byte
/// (see the kernel's `claim_columns`) keys a 256-entry value table.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ClaimBytes(Arc<ConstantSuffix<u8>>);

impl ChunkIndexSource for ClaimBytes {
    fn constant_suffix_start(&self) -> usize {
        self.0.prefix_len()
    }

    fn num_columns(&self) -> usize {
        1
    }

    fn cycles(&self) -> usize {
        self.0.len()
    }

    #[inline]
    fn index(&self, _i: usize, j: usize) -> Option<usize> {
        Some(usize::from(self.0[j]))
    }
}

pub struct OptimizedInstructionReadRaf;

impl<F: JoltField> PrepareKernel<F, InstructionReadRaf<F>> for OptimizedInstructionReadRaf {
    fn prepare(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionReadRaf<F>>,
    ) -> Result<Box<dyn SumcheckKernel<F, Relation = InstructionReadRaf<F>>>, KernelError<F>> {
        Ok(Box::new(OptimizedInstructionReadRafKernel::prepare(
            session, witness, inputs,
        )?))
    }
}

/// One RAF prefix–suffix decomposition — same shape and binding as the
/// reference kernel's.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RafDecomposition<F: JoltField> {
    prefix: Polynomial<F>,
    q_shift: Polynomial<F>,
    q_value: Polynomial<F>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    checkpoint: F,
}

impl<F: JoltField> RafDecomposition<F> {
    fn empty() -> Self {
        Self {
            prefix: Polynomial::new(vec![F::zero()]),
            q_shift: Polynomial::new(vec![F::zero()]),
            q_value: Polynomial::new(vec![F::zero()]),
            checkpoint: F::zero(),
        }
    }

    /// WARNING: the canonical-address decomposition is an AND over address
    /// bits, so its bound-prefix accumulator is a *product* and its empty
    /// value is one (see the reference kernel).
    fn empty_product() -> Self {
        Self {
            checkpoint: F::one(),
            ..Self::empty()
        }
    }

    #[inline]
    fn message_evals(&self, b: usize, half: usize) -> (F, F) {
        let (p0, p2) = extension_pair(self.prefix.evals(), b, half);
        let (s0, s2) = extension_pair(self.q_shift.evals(), b, half);
        let (v0, v2) = extension_pair(self.q_value.evals(), b, half);
        (p0 * s0 + v0, p2 * s2 + v2)
    }

    fn bind(&mut self, challenge: F) {
        self.prefix
            .bind_with_order(challenge, BindingOrder::HighToLow);
        self.q_shift
            .bind_with_order(challenge, BindingOrder::HighToLow);
        self.q_value
            .bind_with_order(challenge, BindingOrder::HighToLow);
    }
}

#[inline]
fn extension_pair<F: JoltField>(evals: &[F], b: usize, half: usize) -> (F, F) {
    let lo = evals[b];
    let hi = evals[b + half];
    (lo, hi + hi - lo)
}

/// Cycle-round state: the Gruen-split eq factor plus the cycle tables. Both
/// tables are point masses over compact per-cycle columns, served
/// index-encoded until the third cycle bind materializes them at `T/8`
/// ([`LazyFoldedRa`]): the combined value is categorical in the packed claim
/// byte, and each virtual `ra_i` is the product of its phases' eq tables at
/// the lookup-index chunks. No dense cycle table is ever longer than `T/8`
/// (dense `(1 + ra_count) × T/2` tables would be the stage-5 peak), and no
/// gather multiplies unless a virtual chunk is wider than 16 bits.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CycleState<F: JoltField> {
    gruen: GruenSplitEqPolynomial<F>,
    /// The per-cycle `Val + γ·RafVal` at the bound address point, keyed by
    /// the packed claim byte.
    combined_val: LazyFoldedRa<F, ClaimBytes>,
    /// Virtual RA polynomials over lookup-index chunks of at most 16 bits
    /// (the tensor product of those phases' eq tables); wider virtual
    /// chunks are products of such columns.
    ra: LazyFoldedRa<F, LookupIndexChunks>,
}

struct RafScan<F: JoltField> {
    shift_half: Vec<F::SumAccumulator>,
    left: Vec<F::Accumulator>,
    right: Vec<F::Accumulator>,
    shift_full: Vec<F::SumAccumulator>,
    identity: Vec<F::Accumulator>,
    upper_all_ones: Vec<F::SumAccumulator>,
}

struct RafSums<F> {
    shift_half: Vec<F>,
    left: Vec<F>,
    right: Vec<F>,
    shift_full: Vec<F>,
    identity: Vec<F>,
    upper_all_ones: Vec<F>,
}

impl<F: JoltField> RafScan<F> {
    fn new() -> Self {
        Self {
            shift_half: vec![F::SumAccumulator::default(); CHUNK_SIZE],
            left: vec![F::Accumulator::default(); CHUNK_SIZE],
            right: vec![F::Accumulator::default(); CHUNK_SIZE],
            shift_full: vec![F::SumAccumulator::default(); CHUNK_SIZE],
            identity: vec![F::Accumulator::default(); CHUNK_SIZE],
            upper_all_ones: vec![F::SumAccumulator::default(); CHUNK_SIZE],
        }
    }

    fn reduce(self) -> RafSums<F> {
        fn reduce<A: Accumulator>(accumulators: Vec<A>) -> Vec<A::Element> {
            accumulators
                .into_iter()
                .map(|accumulator| accumulator.reduce())
                .collect()
        }
        RafSums {
            shift_half: reduce(self.shift_half),
            left: reduce(self.left),
            right: reduce(self.right),
            shift_full: reduce(self.shift_full),
            identity: reduce(self.identity),
            upper_all_ones: reduce(self.upper_all_ones),
        }
    }
}

impl<F: JoltField> RafSums<F> {
    fn zero() -> Self {
        Self {
            shift_half: vec![F::zero(); CHUNK_SIZE],
            left: vec![F::zero(); CHUNK_SIZE],
            right: vec![F::zero(); CHUNK_SIZE],
            shift_full: vec![F::zero(); CHUNK_SIZE],
            identity: vec![F::zero(); CHUNK_SIZE],
            upper_all_ones: vec![F::zero(); CHUNK_SIZE],
        }
    }

    fn merge(mut self, other: Self) -> Self {
        let pairs = [
            (&mut self.shift_half, &other.shift_half),
            (&mut self.left, &other.left),
            (&mut self.right, &other.right),
            (&mut self.shift_full, &other.shift_full),
            (&mut self.identity, &other.identity),
            (&mut self.upper_all_ones, &other.upper_all_ones),
        ];
        for (into, from) in pairs {
            for (a, b) in into.iter_mut().zip(from) {
                *a += *b;
            }
        }
        self
    }
}

/// Scan classes: `2 · (table + 1) + raf_flag`, with `2 · 0 + raf_flag` for
/// no-table cycles.
const SCAN_CLASSES: usize = 2 * (LookupTableKind::<RISCV_XLEN>::COUNT + 1);

/// Cycles per scan block: a block's rows and weights stay cache-resident
/// while its class runs gather from them.
const SCAN_BLOCK: usize = 1 << 10;

const _: () = assert!(SCAN_BLOCK <= u16::MAX as usize, "block offsets are u16");

/// One block of `SCAN_BLOCK` consecutive cycles (fewer for a trace shorter
/// than a block), bucketed by scan class.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ScanBlock {
    /// `starts[class]..starts[class + 1]` indexes the class's `offsets`.
    starts: [u16; SCAN_CLASSES + 1],
    /// The block's cycle offsets, stably sorted by scan class.
    offsets: [u16; SCAN_BLOCK],
    range_key_bits: u8,
}

impl ScanBlock {
    /// `OptimizedInstructionReadRafKernel::new` rejects rows whose
    /// `table_index()` is not below `LookupTableKind::COUNT` before it builds
    /// the blocks; such a row's class would index `starts` out of bounds.
    fn new(rows: &[InstructionCycleRow]) -> Self {
        let mut starts = [0u16; SCAN_CLASSES + 1];
        let range_class = Self::range_class();
        let mut range_keys = 0u128;
        for row in rows {
            let class = Self::class(row);
            starts[class + 1] += 1;
            if class == range_class {
                range_keys |= row.lookup_index();
            }
        }
        for class in 0..SCAN_CLASSES {
            starts[class + 1] += starts[class];
        }
        let mut next = starts;
        let mut offsets = [0u16; SCAN_BLOCK];
        for (offset, row) in rows.iter().enumerate() {
            let position = &mut next[Self::class(row)];
            offsets[usize::from(*position)] = offset as u16;
            *position += 1;
        }
        Self {
            starts,
            offsets,
            range_key_bits: (128 - range_keys.leading_zeros()) as u8,
        }
    }

    fn should_coalesce(rows: &[InstructionCycleRow]) -> bool {
        repeats_often(
            rows.len(),
            SCAN_BLOCK,
            |row| Self::key_hash(&rows[row]),
            |a, b| Self::same_key(&rows[a], &rows[b]),
        )
    }

    /// Address phases are linear in the cycle weights. Equal lookup keys
    /// within a class receive identical updates, so retain their summed weight
    /// at one offset. The cycle rounds still use the original witness rows.
    fn coalesced<F: JoltField>(
        rows: &[InstructionCycleRow],
        weights: &mut [F],
        cache: &mut RepeatCache<NonZeroU16>,
    ) -> Self {
        let mut block = Self::new(rows);
        let starts = block.starts;
        let mut end = 0;
        cache.clear();
        for (class, range) in starts.windows(2).enumerate() {
            block.starts[class] = end as u16;
            for position in usize::from(range[0])..usize::from(range[1]) {
                let offset = usize::from(block.offsets[position]);
                let row = &rows[offset];
                let representative =
                    cache.find_or_insert(Self::key_hash(row), offset, |previous| {
                        Self::same_key(&rows[previous], row)
                    });
                if let Some(previous) = representative {
                    let weight = weights[offset];
                    weights[previous] += weight;
                } else {
                    block.offsets[end] = offset as u16;
                    end += 1;
                }
            }
        }
        block.starts[SCAN_CLASSES] = end as u16;
        block
    }

    fn key_hash(row: &InstructionCycleRow) -> u64 {
        let key = row.lookup_index();
        repeat_hash([key as u64, (key >> 64) as u64, Self::class(row) as u64])
    }

    fn same_key(left: &InstructionCycleRow, right: &InstructionCycleRow) -> bool {
        left.lookup_index() == right.lookup_index() && Self::class(left) == Self::class(right)
    }

    fn class(row: &InstructionCycleRow) -> usize {
        Self::class_index(row.table_index(), row.raf_flag())
    }

    fn class_index(table: Option<usize>, raf_flag: bool) -> usize {
        2 * table.map_or(0, |table| table + 1) + usize::from(raf_flag)
    }

    fn range_class() -> usize {
        Self::class_index(
            Some(LookupTableKind::<RISCV_XLEN>::RangeCheck(Default::default()).index()),
            true,
        )
    }
}

/// Scan tasks per pool thread, so work stealing balances the phase scan
/// across heterogeneous cores.
const SCAN_TASKS_PER_THREAD: usize = 8;

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct ScanBlocks<F: JoltField> {
    layout: Vec<ScanBlock>,
    range: Vec<Option<RangePrefixSums<F>>>,
}

impl<F: JoltField> ScanBlocks<F> {
    fn new(layout: Vec<ScanBlock>) -> Self {
        // Keep cached field values out of the block stride used by ordinary scans.
        let range = (0..layout.len()).map(|_| None).collect();
        Self { layout, range }
    }
}

/// Zero-prefix range-check rows occupy address chunk zero. These three moments
/// scale by the common bound-prefix factor while their remaining high bits stay
/// zero; the ordinary condense pass still updates the individual cycle weights.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RangePrefixSums<F: JoltField> {
    mass: F,
    identity: F,
    lower_word: F,
}

impl<F: JoltField> RangePrefixSums<F> {
    fn table() -> LookupTableKind<RISCV_XLEN> {
        LookupTableKind::RangeCheck(Default::default())
    }

    fn new(
        rows: &[InstructionCycleRow],
        weights: &[F],
        offsets: &[u16],
        suffix_len: usize,
    ) -> Self {
        let mut mass = F::SumAccumulator::default();
        let mut identity = F::Accumulator::default();
        let mut lower_word = F::Accumulator::default();
        for &offset in offsets {
            let offset = usize::from(offset);
            let index = rows[offset].lookup_index();
            let weight = weights[offset];
            mass.add(weight);
            if index != 0 {
                identity.fmadd_u128(weight, index);
            }
            let low = Suffixes::LowerWord.suffix_mle(LookupBits::new(index, suffix_len));
            if low != 0 {
                lower_word.fmadd_u64(weight, low);
            }
        }
        Self {
            mass: mass.reduce(),
            identity: identity.reduce(),
            lower_word: lower_word.reduce(),
        }
    }

    fn scale(&mut self, factor: F) {
        self.mass *= factor;
        self.identity *= factor;
        self.lower_word *= factor;
    }
}

struct PhaseScan<'a, F> {
    /// The previous phase's chunk shift and bound-challenge eq table, folded
    /// into the weights before they are read (every phase but the first).
    condense: Option<(usize, &'a [F])>,
    suffix_len: usize,
    suffix_mask: u128,
    upper_suffix_bits: usize,
    /// Every lookup table, by `LookupTableKind::index()`.
    tables: Vec<LookupTableKind<RISCV_XLEN>>,
}

/// One phase's scan sums: the RAF sums, plus each table's suffix sums
/// (`table.suffixes()`-major over the chunk domain) by
/// `LookupTableKind::index()`, `None` for tables no cycle selects.
struct PhaseSums<F> {
    raf: RafSums<F>,
    suffixes: Vec<Option<Vec<F>>>,
}

/// Owns the weights and scan acceleration state across address phases. The
/// caller retains phase geometry, challenges, checkpoints and polynomial setup.
trait AddressPhaseScanner<F: JoltField>: crate::MaybeAllocative + Send {
    fn scan(&mut self, request: &PhaseScan<'_, F>) -> Result<PhaseSums<F>, SumcheckError<F>>;
}

/// What the kernel derives from the rows and the claim-reduction point alone.
/// Neither the batching challenge nor anything else of its own stage enters,
/// so a backend may build it as soon as that point is fixed.
struct ScanPrelude<F: JoltField> {
    r_reduction: Vec<F>,
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    /// `ALL_PREFIXES` indices referenced by tables some cycle selects.
    prefix_indices: Vec<usize>,
    address_scan: Box<dyn AddressPhaseScanner<F>>,
    /// The packed output-claim facts of every row: past the address phase
    /// the cycle rounds and the final flag walk read one byte per cycle, not
    /// the 40 B row.
    claim_columns: Arc<ConstantSuffix<u8>>,
}

impl<F: JoltField> ScanPrelude<F> {
    fn build(
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        scanner: impl FnOnce(
            AddressScanInput<F>,
        ) -> Result<Box<dyn AddressPhaseScanner<F>>, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
        if u32::try_from(r_reduction.len())
            .is_ok_and(|bits| 1usize.checked_shl(bits) == Some(rows.len()))
        {
            let u_evals = PrefixCycleWeights::new(r_reduction, rows.prefix_len()).to_dense();
            let scan_rows = &rows.representatives()[..u_evals.len()];
            let num_tables = LookupTableKind::<RISCV_XLEN>::COUNT;
            let present_tables = map_reduce_chunks(
                scan_rows.len(),
                scan_chunk_size(scan_rows.len()),
                |range| {
                    let mut present = 0u64;
                    for row in &scan_rows[range] {
                        if let Some(table) = row.table_index() {
                            if table >= num_tables {
                                return Err(KernelError::InvariantViolation {
                                    reason: "stage-5 row selects an unknown lookup table",
                                });
                            }
                            present |= 1 << table;
                        }
                    }
                    Ok(present)
                },
                |a, b| Ok(a? | b?),
                || Ok(0),
            )?;
            let mut present_prefixes = vec![false; ALL_PREFIXES.len()];
            for table in LookupTableKind::<RISCV_XLEN>::iter()
                .filter(|table| present_tables & (1 << table.index()) != 0)
            {
                for prefix in table.prefixes() {
                    present_prefixes[*prefix as usize] = true;
                }
            }
            let prefix_indices = present_prefixes
                .into_iter()
                .enumerate()
                .filter_map(|(index, present)| present.then_some(index))
                .collect();
            let address_scan = scanner(AddressScanInput {
                rows: Arc::clone(&rows),
                weights: u_evals,
            })?;
            const {
                assert!(
                    LookupTableKind::<RISCV_XLEN>::COUNT < 0x7f,
                    "table indices must fit the packed claim byte"
                );
            }
            let representatives = rows.representatives();
            let claim_columns = Arc::new(ConstantSuffix::new(
                map_indices(representatives.len(), |j| representatives[j].claim_byte()),
                rows.len(),
            ));
            Ok(Self {
                r_reduction: r_reduction.to_vec(),
                rows,
                prefix_indices,
                address_scan,
                claim_columns,
            })
        } else {
            Err(KernelError::TableSizeMismatch {
                table: "instruction claim-reduction point".to_owned(),
                expected: rows.len().trailing_zeros() as usize,
                got: r_reduction.len(),
            })
        }
    }

    /// Whether this prelude was built for exactly this point and these rows.
    fn is_for(&self, r_reduction: &[F], rows: &Arc<ConstantSuffix<InstructionCycleRow>>) -> bool {
        self.r_reduction == r_reduction && Arc::ptr_eq(&self.rows, rows)
    }
}

/// Validated rows and initial weights before canonical class coalescing.
/// A backend may initialize a typed row sidecar during that same pass.
struct AddressScanInput<F: JoltField> {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    weights: Vec<F>,
}

impl<F: JoltField> AddressScanInput<F> {
    fn build(mut self) -> HostAddressScan<F> {
        let scan_rows = &self.rows.representatives()[..self.weights.len()];
        let blocks = if ScanBlock::should_coalesce(scan_rows) {
            #[cfg(feature = "parallel")]
            let chunks = self.weights.par_chunks_mut(SCAN_BLOCK);
            #[cfg(not(feature = "parallel"))]
            let chunks = self.weights.chunks_mut(SCAN_BLOCK);
            let coalesce = |cache: &mut RepeatCache<NonZeroU16>,
                            (block, weights): (usize, &mut [F])| {
                ScanBlock::coalesced(
                    &scan_rows[block * SCAN_BLOCK..block * SCAN_BLOCK + weights.len()],
                    weights,
                    cache,
                )
            };
            #[cfg(feature = "parallel")]
            let blocks = chunks
                .enumerate()
                .map_init(|| RepeatCache::new(SCAN_BLOCK), coalesce)
                .collect();
            #[cfg(not(feature = "parallel"))]
            let blocks = {
                let mut cache = RepeatCache::new(SCAN_BLOCK);
                chunks
                    .enumerate()
                    .map(|item| coalesce(&mut cache, item))
                    .collect()
            };
            blocks
        } else {
            map_indices(scan_rows.len().div_ceil(SCAN_BLOCK), |block| {
                ScanBlock::new(
                    &scan_rows[block * SCAN_BLOCK..((block + 1) * SCAN_BLOCK).min(scan_rows.len())],
                )
            })
        };
        HostAddressScan {
            rows: self.rows,
            blocks: ScanBlocks::new(blocks),
            weights: self.weights,
        }
    }

    #[cfg(feature = "metal")]
    fn build_with_projection<P: Send>(
        mut self,
        destination: &mut [MaybeUninit<P>],
        pack: impl Fn(&InstructionCycleRow) -> P + Send + Sync,
    ) -> Result<HostAddressScan<F>, KernelError<F>> {
        if destination.len() != self.rows.prefix_len() {
            return Err(KernelError::InvariantViolation {
                reason: "instruction projection has a different prefix extent",
            });
        }
        let span = tracing::info_span!("instruction_scan_build_with_projection").entered();
        let scan_rows = &self.rows.representatives()[..self.weights.len()];
        let coalesce = ScanBlock::should_coalesce(scan_rows);
        // The final aggregate weight may occupy a tail-only block. It gets an
        // empty projection slice: UploadedRows keeps that tail separately.
        let mut remaining = destination;
        let mut tasks = Vec::with_capacity(self.weights.len().div_ceil(SCAN_BLOCK));
        for (block, weights) in self.weights.chunks_mut(SCAN_BLOCK).enumerate() {
            let count = weights.len().min(remaining.len());
            let (slots, rest) = remaining.split_at_mut(count);
            remaining = rest;
            tasks.push((block, weights, slots));
        }
        let build =
            |cache: &mut RepeatCache<NonZeroU16>,
             (index, weights, slots): (usize, &mut [F], &mut [MaybeUninit<P>])| {
                let rows = &scan_rows[index * SCAN_BLOCK..index * SCAN_BLOCK + weights.len()];
                let block = if coalesce {
                    ScanBlock::coalesced(rows, weights, cache)
                } else {
                    ScanBlock::new(rows)
                };
                for (slot, row) in slots.iter_mut().zip(rows) {
                    let _ = slot.write(pack(row));
                }
                block
            };
        #[cfg(feature = "parallel")]
        let blocks = tasks
            .into_par_iter()
            .map_init(|| RepeatCache::new(SCAN_BLOCK), build)
            .collect();
        #[cfg(not(feature = "parallel"))]
        let blocks = {
            let mut cache = RepeatCache::new(SCAN_BLOCK);
            tasks
                .into_iter()
                .map(|task| build(&mut cache, task))
                .collect()
        };
        drop(span);
        Ok(HostAddressScan {
            rows: self.rows,
            blocks: ScanBlocks::new(blocks),
            weights: self.weights,
        })
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct HostAddressScan<F: JoltField> {
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    blocks: ScanBlocks<F>,
    /// Only offsets retained in blocks are live after duplicate coalescing.
    /// The final representative carries the complete constant-suffix mass.
    weights: Vec<F>,
}

impl<F: JoltField> AddressPhaseScanner<F> for HostAddressScan<F> {
    fn scan(&mut self, request: &PhaseScan<'_, F>) -> Result<PhaseSums<F>, SumcheckError<F>> {
        Ok(request.run(
            &mut self.blocks,
            &self.rows.representatives()[..self.weights.len()],
            &mut self.weights,
        ))
    }
}

impl<F: JoltField> PhaseSums<F> {
    fn zero() -> Self {
        Self {
            raf: RafSums::zero(),
            suffixes: vec![None; LookupTableKind::<RISCV_XLEN>::COUNT],
        }
    }

    fn merge(mut self, other: Self) -> Self {
        self.raf = self.raf.merge(other.raf);
        for (sums, other) in self.suffixes.iter_mut().zip(other.suffixes) {
            let Some(other) = other else {
                continue;
            };
            match sums {
                Some(sums) => {
                    for (a, b) in sums.iter_mut().zip(&other) {
                        *a += *b;
                    }
                }
                None => *sums = Some(other),
            }
        }
        self
    }
}

#[derive(Clone, Copy)]
enum SuffixRow {
    One,
    ZeroOne(Suffixes),
    General(Suffixes),
}

impl SuffixRow {
    fn new(suffix: Suffixes) -> Self {
        if matches!(suffix, Suffixes::One) {
            Self::One
        } else if suffix.is_01_valued() {
            Self::ZeroOne(suffix)
        } else {
            Self::General(suffix)
        }
    }

    #[inline]
    fn accumulate<F: JoltField, A: Accumulator<Element = F>>(
        self,
        row: &mut [A],
        chunk: usize,
        bits: LookupBits,
        value: F,
    ) {
        match self {
            Self::One => row[chunk].add(value),
            Self::ZeroOne(suffix) => {
                if suffix.suffix_mle(bits) == 1 {
                    row[chunk].add(value);
                }
            }
            Self::General(suffix) => {
                let scalar = suffix.suffix_mle(bits);
                if scalar != 0 {
                    row[chunk].fmadd_u64(value, scalar);
                }
            }
        }
    }
}

enum SuffixScan<F: JoltField> {
    One(Vec<F::SumAccumulator>),
    ZeroOne(Suffixes, Vec<F::SumAccumulator>),
    General(Suffixes, Vec<F::Accumulator>),
}

/// Accumulators in `table.suffixes()` order. Boolean rows use separate compact
/// allocations only when the field supplies a smaller sum accumulator.
enum TableScan<F: JoltField> {
    Flat {
        suffixes: Vec<SuffixRow>,
        accumulators: Vec<F::Accumulator>,
    },
    Compact(Vec<SuffixScan<F>>),
}

impl<F: JoltField> TableScan<F> {
    /// Separate row allocations must reduce the accumulator footprint;
    /// otherwise keep one contiguous allocation for the table.
    const fn uses_compact_rows() -> bool {
        std::mem::size_of::<F::SumAccumulator>() < std::mem::size_of::<F::Accumulator>()
    }

    fn new(table: LookupTableKind<RISCV_XLEN>) -> Self {
        if Self::uses_compact_rows() {
            Self::Compact(
                table
                    .suffixes()
                    .iter()
                    .map(|&suffix| match SuffixRow::new(suffix) {
                        SuffixRow::One => {
                            SuffixScan::One(vec![F::SumAccumulator::default(); CHUNK_SIZE])
                        }
                        SuffixRow::ZeroOne(suffix) => SuffixScan::ZeroOne(
                            suffix,
                            vec![F::SumAccumulator::default(); CHUNK_SIZE],
                        ),
                        SuffixRow::General(suffix) => {
                            SuffixScan::General(suffix, vec![F::Accumulator::default(); CHUNK_SIZE])
                        }
                    })
                    .collect(),
            )
        } else {
            let suffixes: Vec<_> = table
                .suffixes()
                .iter()
                .copied()
                .map(SuffixRow::new)
                .collect();
            let accumulators = vec![F::Accumulator::default(); suffixes.len() * CHUNK_SIZE];
            Self::Flat {
                suffixes,
                accumulators,
            }
        }
    }

    #[inline]
    fn accumulate(&mut self, chunk: usize, bits: LookupBits, value: F) {
        match self {
            Self::Flat {
                suffixes,
                accumulators,
            } => {
                for (&suffix, row) in suffixes
                    .iter()
                    .zip(accumulators.as_chunks_mut::<CHUNK_SIZE>().0)
                {
                    suffix.accumulate(row, chunk, bits, value);
                }
            }
            Self::Compact(suffixes) => {
                for suffix in suffixes {
                    match suffix {
                        SuffixScan::One(row) => SuffixRow::One.accumulate(row, chunk, bits, value),
                        SuffixScan::ZeroOne(suffix, row) => {
                            SuffixRow::ZeroOne(*suffix).accumulate(row, chunk, bits, value);
                        }
                        SuffixScan::General(suffix, row) => {
                            SuffixRow::General(*suffix).accumulate(row, chunk, bits, value);
                        }
                    }
                }
            }
        }
    }

    fn reduce(self) -> Vec<F> {
        match self {
            Self::Flat { accumulators, .. } => accumulators
                .into_iter()
                .map(|value| value.reduce())
                .collect(),
            Self::Compact(suffixes) => {
                let mut sums = Vec::with_capacity(suffixes.len() * CHUNK_SIZE);
                for suffix in suffixes {
                    match suffix {
                        SuffixScan::One(row) | SuffixScan::ZeroOne(_, row) => {
                            sums.extend(row.into_iter().map(|value| value.reduce()));
                        }
                        SuffixScan::General(_, row) => {
                            sums.extend(row.into_iter().map(|value| value.reduce()));
                        }
                    }
                }
                sums
            }
        }
    }
}

impl<F: JoltField> PhaseScan<'_, F> {
    /// Scans the trace in parallel tasks of consecutive blocks, condensing
    /// `u_evals` in place.
    fn run(
        &self,
        blocks: &mut ScanBlocks<F>,
        rows: &[InstructionCycleRow],
        u_evals: &mut [F],
    ) -> PhaseSums<F> {
        let task_blocks = scan_chunk_size(rows.len()).div_ceil(SCAN_TASKS_PER_THREAD * SCAN_BLOCK);
        let task_rows = task_blocks * SCAN_BLOCK;
        #[cfg(feature = "parallel")]
        {
            blocks
                .layout
                .par_chunks(task_blocks)
                .zip(blocks.range.par_chunks_mut(task_blocks))
                .zip(rows.par_chunks(task_rows))
                .zip(u_evals.par_chunks_mut(task_rows))
                .map(|(((blocks, range), rows), u_evals)| self.scan(blocks, range, rows, u_evals))
                .reduce(PhaseSums::zero, PhaseSums::merge)
        }
        #[cfg(not(feature = "parallel"))]
        {
            blocks
                .layout
                .chunks(task_blocks)
                .zip(blocks.range.chunks_mut(task_blocks))
                .zip(rows.chunks(task_rows))
                .zip(u_evals.chunks_mut(task_rows))
                .map(|(((blocks, range), rows), u_evals)| self.scan(blocks, range, rows, u_evals))
                .fold(PhaseSums::zero(), PhaseSums::merge)
        }
    }

    fn scan(
        &self,
        blocks: &[ScanBlock],
        range: &mut [Option<RangePrefixSums<F>>],
        rows: &[InstructionCycleRow],
        u_evals: &mut [F],
    ) -> PhaseSums<F> {
        let mut raf = RafScan::<F>::new();
        let mut table_scans: Vec<Option<TableScan<F>>> = (0..LookupTableKind::<RISCV_XLEN>::COUNT)
            .map(|_| None)
            .collect();
        let range_table = RangePrefixSums::<F>::table();
        let range_class = ScanBlock::range_class();
        let cacheable_suffixes = range_table
            .suffixes()
            .iter()
            .all(|suffix| matches!(suffix, Suffixes::One | Suffixes::LowerWord));
        let mut range_sums: Option<[F::SumAccumulator; 2]> = None;
        for (((block, cache), rows), u_evals) in blocks
            .iter()
            .zip(range)
            .zip(rows.chunks(SCAN_BLOCK))
            .zip(u_evals.chunks_mut(SCAN_BLOCK))
        {
            if let Some((shift, v_prev)) = self.condense {
                let active = usize::from(block.starts[SCAN_CLASSES]);
                if active == rows.len() {
                    for (row, u) in rows.iter().zip(u_evals.iter_mut()) {
                        *u *= v_prev[((row.lookup_index() >> shift) as usize) & (CHUNK_SIZE - 1)];
                    }
                } else {
                    for &offset in &block.offsets[..active] {
                        let offset = usize::from(offset);
                        u_evals[offset] *= v_prev
                            [((rows[offset].lookup_index() >> shift) as usize) & (CHUNK_SIZE - 1)];
                    }
                }
            }
            for (class, range) in block.starts.windows(2).enumerate() {
                let offsets = &block.offsets[usize::from(range[0])..usize::from(range[1])];
                if offsets.is_empty() {
                    continue;
                }
                let key_bits = usize::from(block.range_key_bits);
                // The remaining high bit must be zero while the canonical-address
                // all-ones predicate still has high bits to inspect.
                let constant_prefix = key_bits < self.suffix_len
                    || (key_bits <= self.suffix_len && self.upper_suffix_bits == 0);
                if cacheable_suffixes && class == range_class && constant_prefix {
                    if let (Some(sums), Some((_, previous))) = (&mut *cache, self.condense) {
                        sums.scale(previous[0]);
                    }
                    let sums = cache.get_or_insert_with(|| {
                        RangePrefixSums::new(rows, u_evals, offsets, self.suffix_len)
                    });
                    raf.shift_full[0].add(sums.mass);
                    raf.identity[0].add(sums.identity);
                    if CANONICAL_INSTRUCTION_ADDRESS && self.upper_suffix_bits == 0 {
                        raf.upper_all_ones[0].add(sums.mass);
                    }
                    let table_sums =
                        range_sums.get_or_insert_with(|| [F::SumAccumulator::default(); 2]);
                    table_sums[0].add(sums.mass);
                    table_sums[1].add(sums.lower_word);
                    continue;
                }
                let table_scan = (class / 2).checked_sub(1).map(|table| {
                    table_scans[table].get_or_insert_with(|| TableScan::new(self.tables[table]))
                });
                self.accumulate(class % 2 == 1, offsets, rows, u_evals, &mut raf, table_scan);
            }
        }
        let mut suffixes: Vec<_> = table_scans
            .into_iter()
            .map(|scan| scan.map(TableScan::reduce))
            .collect();
        if let Some([mass, lower_word]) = range_sums {
            let mass = mass.reduce();
            let lower_word = lower_word.reduce();
            let into = suffixes[range_table.index()]
                .get_or_insert_with(|| vec![F::zero(); range_table.suffixes().len() * CHUNK_SIZE]);
            for (row, suffix) in into
                .as_chunks_mut::<CHUNK_SIZE>()
                .0
                .iter_mut()
                .zip(range_table.suffixes())
            {
                row[0] += match suffix {
                    Suffixes::One => mass,
                    Suffixes::LowerWord => lower_word,
                    _ => unreachable!("range cache requires only One and LowerWord suffixes"),
                };
            }
        }
        PhaseSums {
            raf: raf.reduce(),
            suffixes,
        }
    }

    #[inline]
    fn accumulate(
        &self,
        raf_flag: bool,
        offsets: &[u16],
        rows: &[InstructionCycleRow],
        u_evals: &[F],
        raf: &mut RafScan<F>,
        mut table_scan: Option<&mut TableScan<F>>,
    ) {
        let &Self {
            suffix_len,
            suffix_mask,
            upper_suffix_bits,
            ..
        } = self;
        for &offset in offsets {
            let lookup_index = rows[usize::from(offset)].lookup_index();
            let u = u_evals[usize::from(offset)];
            let chunk = ((lookup_index >> suffix_len) as usize) & (CHUNK_SIZE - 1);
            let suffix_bits = lookup_index & suffix_mask;
            if CANONICAL_INSTRUCTION_ADDRESS
                && raf_flag
                && (upper_suffix_bits == 0
                    || (suffix_bits >> (suffix_len - upper_suffix_bits))
                        == (1u128 << upper_suffix_bits) - 1)
            {
                raf.upper_all_ones[chunk].add(u);
            }
            if !raf_flag {
                raf.shift_half[chunk].add(u);
                let (left, right) = LookupBits::new(suffix_bits, suffix_len).uninterleave();
                let left = u64::from(left);
                if left != 0 {
                    raf.left[chunk].fmadd_u64(u, left);
                }
                let right = u64::from(right);
                if right != 0 {
                    raf.right[chunk].fmadd_u64(u, right);
                }
            } else {
                raf.shift_full[chunk].add(u);
                if suffix_bits != 0 {
                    raf.identity[chunk].fmadd_u128(u, suffix_bits);
                }
            }
            if let Some(table_scan) = table_scan.as_deref_mut() {
                table_scan.accumulate(chunk, LookupBits::new(suffix_bits, suffix_len), u);
            }
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct OptimizedInstructionReadRafKernel<F: JoltField> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    dimensions: InstructionReadRafDimensions,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    gamma: F,
    r_reduction: Vec<F>,
    rows: Arc<ConstantSuffix<InstructionCycleRow>>,
    address_scan: Option<Box<dyn AddressPhaseScanner<F>>>,
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_heap_free_elements))]
    prefix_checkpoints: Vec<PrefixEval<F>>,
    /// `ALL_PREFIXES` indices referenced by tables some cycle selects.
    prefix_indices: Vec<usize>,
    prefix_tables: Vec<Polynomial<F>>,
    /// Per present table: enum value + suffix `Q` polynomials in
    /// `table.suffixes()` order.
    #[cfg_attr(feature = "allocative", allocative(visit = crate::backend::visit_keyed_polys))]
    suffix_tables: Vec<(LookupTableKind<RISCV_XLEN>, Vec<Polynomial<F>>)>,
    raf_left: RafDecomposition<F>,
    raf_right: RafDecomposition<F>,
    raf_identity: RafDecomposition<F>,
    raf_upper_all_ones: RafDecomposition<F>,
    v_tables: Vec<Vec<F>>,
    phase_challenges: Vec<F>,
    cycle_challenges: Vec<F>,
    cycle: Option<CycleState<F>>,
    /// Packed per-cycle output-claim facts (bits 0..=6: `table_index + 1`,
    /// 0 for none; bit 7: the RAF flag), snapped at the address/cycle
    /// handoff and shared with the combined value's index source — the
    /// final flag walk needs only this byte per cycle.
    claim_columns: Arc<ConstantSuffix<u8>>,
    progress: RoundProgress,
}

impl<F: JoltField> OptimizedInstructionReadRafKernel<F> {
    fn prepare(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionReadRaf<F>>,
    ) -> Result<Self, KernelError<F>> {
        Self::prepare_with_scanner(session, witness, inputs, None, |_, input| {
            Ok(Box::new(input.build()))
        })
    }

    /// `early` is a prelude built ahead of this call; it is used only when it
    /// was built for this relation's point and this session's rows, and
    /// `scanner` builds one otherwise.
    fn prepare_with_scanner(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        inputs: ProverInputs<'_, F, InstructionReadRaf<F>>,
        early: Option<ScanPrelude<F>>,
        scanner: impl FnOnce(
            &mut ProofSession,
            AddressScanInput<F>,
        ) -> Result<Box<dyn AddressPhaseScanner<F>>, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
        let dimensions = inputs.relation.dimensions();
        let rows = InstructionCycleRow::shared_for_next_consumer(
            session,
            witness,
            1 << dimensions.log_t(),
        )?;
        Self::new_with_prelude(
            dimensions,
            &inputs.points.lookup_output,
            rows,
            inputs.challenges.gamma,
            early,
            |host| scanner(session, host),
        )
    }

    #[cfg(test)]
    pub(crate) fn new(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
    ) -> Result<Self, KernelError<F>> {
        Self::new_with_prelude(dimensions, r_reduction, rows, gamma, None, |input| {
            Ok(Box::new(input.build()))
        })
    }

    fn new_with_prelude(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
        early: Option<ScanPrelude<F>>,
        scanner: impl FnOnce(
            AddressScanInput<F>,
        ) -> Result<Box<dyn AddressPhaseScanner<F>>, KernelError<F>>,
    ) -> Result<Self, KernelError<F>> {
        let address_bits = dimensions.instruction_address_bits();
        let log_t = dimensions.log_t();
        if address_bits != 2 * RISCV_XLEN {
            return Err(KernelError::Unsupported {
                reason: "instruction read-RAF supports only the 2·XLEN interleaved-operand \
                         address width",
            });
        }
        let ra_count = dimensions.num_virtual_ra_polys();
        if !address_bits.is_multiple_of(ra_count)
            || !(address_bits / ra_count).is_multiple_of(CHUNK_LEN)
        {
            return Err(KernelError::Unsupported {
                reason: "virtual RA chunk width must be a multiple of the phase width",
            });
        }
        if rows.len() != 1 << log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "stage-5 instruction rows".to_owned(),
                expected: 1 << log_t,
                got: rows.len(),
            });
        }
        if r_reduction.len() != log_t {
            return Err(KernelError::TableSizeMismatch {
                table: "instruction claim-reduction point".to_owned(),
                expected: log_t,
                got: r_reduction.len(),
            });
        }

        let prelude = match early {
            Some(prelude) if prelude.is_for(r_reduction, &rows) => prelude,
            _ => ScanPrelude::build(r_reduction, Arc::clone(&rows), scanner)?,
        };
        let ScanPrelude {
            r_reduction,
            prefix_indices,
            address_scan,
            claim_columns,
            ..
        } = prelude;
        let mut kernel = Self {
            dimensions,
            gamma,
            r_reduction,
            rows,
            address_scan: Some(address_scan),
            prefix_checkpoints: ALL_PREFIXES
                .iter()
                .map(|prefix| prefix.default_checkpoint::<F>())
                .collect(),
            prefix_indices,
            prefix_tables: Vec::new(),
            suffix_tables: Vec::new(),
            raf_left: RafDecomposition::empty(),
            raf_right: RafDecomposition::empty(),
            raf_identity: RafDecomposition::empty(),
            raf_upper_all_ones: RafDecomposition::empty_product(),
            v_tables: Vec::new(),
            phase_challenges: Vec::new(),
            cycle_challenges: Vec::new(),
            cycle: None,
            claim_columns,
            progress: RoundProgress::new(dimensions.sumcheck_rounds()),
        };
        kernel.init_phase(0)?;
        Ok(kernel)
    }

    fn address_bits(&self) -> usize {
        self.dimensions.instruction_address_bits()
    }

    fn phases(&self) -> usize {
        self.address_bits() / CHUNK_LEN
    }

    fn suffix_len(&self, phase: usize) -> usize {
        self.address_bits() - (phase + 1) * CHUNK_LEN
    }

    fn init_phase(&mut self, phase: usize) -> Result<(), SumcheckError<F>> {
        let suffix_len = self.suffix_len(phase);
        let previous = phase
            .checked_sub(1)
            .map(|previous| (previous, self.suffix_len(previous)));
        let scan = PhaseScan {
            condense: previous.map(|(previous, shift)| (shift, self.v_tables[previous].as_slice())),
            suffix_len,
            suffix_mask: if suffix_len == 128 {
                u128::MAX
            } else {
                (1u128 << suffix_len) - 1
            },
            upper_suffix_bits: suffix_len.saturating_sub(self.address_bits() / 2),
            tables: LookupTableKind::<RISCV_XLEN>::iter().collect(),
        };
        let sums = self
            .address_scan
            .as_mut()
            .ok_or(SumcheckError::MissingEvaluationSource {
                kind: "instruction address scan",
            })?
            .scan(&scan)?;
        self.install_phase(phase, sums);
        Ok(())
    }

    fn install_phase(&mut self, phase: usize, sums: PhaseSums<F>) {
        let suffix_len = self.suffix_len(phase);
        let PhaseSums { raf, suffixes } = sums;

        let q_shift_half: Vec<F> = raf
            .shift_half
            .iter()
            .map(|value| value.mul_pow_2(suffix_len / 2))
            .collect();
        let q_shift_full: Vec<F> = raf
            .shift_full
            .iter()
            .map(|value| value.mul_pow_2(suffix_len))
            .collect();

        let identity_prefix: Vec<F> = (0..CHUNK_SIZE)
            .map(|x| self.raf_identity.checkpoint.mul_pow_2(CHUNK_LEN) + F::from_u64(x as u64))
            .collect();
        let (left_prefix, right_prefix): (Vec<F>, Vec<F>) = (0..CHUNK_SIZE)
            .map(|x| {
                let (left, right) = LookupBits::new(x as u128, CHUNK_LEN).uninterleave();
                (
                    self.raf_left.checkpoint.mul_pow_2(CHUNK_LEN / 2)
                        + F::from_u64(u64::from(left)),
                    self.raf_right.checkpoint.mul_pow_2(CHUNK_LEN / 2)
                        + F::from_u64(u64::from(right)),
                )
            })
            .unzip();
        self.raf_left.prefix = Polynomial::new(left_prefix);
        self.raf_left.q_shift = Polynomial::new(q_shift_half.clone());
        self.raf_left.q_value = Polynomial::new(raf.left);
        self.raf_right.prefix = Polynomial::new(right_prefix);
        self.raf_right.q_shift = Polynomial::new(q_shift_half);
        self.raf_right.q_value = Polynomial::new(raf.right);
        self.raf_identity.prefix = Polynomial::new(identity_prefix);
        self.raf_identity.q_shift = Polynomial::new(q_shift_full);
        self.raf_identity.q_value = Polynomial::new(raf.identity);

        if CANONICAL_INSTRUCTION_ADDRESS {
            let chunk_upper_bits = (self.address_bits() / 2)
                .saturating_sub(phase * CHUNK_LEN)
                .min(CHUNK_LEN);
            let checkpoint = self.raf_upper_all_ones.checkpoint;
            let upper_prefix: Vec<F> = (0..CHUNK_SIZE)
                .map(|x| {
                    if chunk_upper_bits == 0
                        || (x >> (CHUNK_LEN - chunk_upper_bits)) == (1 << chunk_upper_bits) - 1
                    {
                        checkpoint
                    } else {
                        F::zero()
                    }
                })
                .collect();
            self.raf_upper_all_ones.prefix = Polynomial::new(upper_prefix);
            self.raf_upper_all_ones.q_shift = Polynomial::new(raf.upper_all_ones);
            self.raf_upper_all_ones.q_value = Polynomial::new(vec![F::zero(); CHUNK_SIZE]);
        }

        self.suffix_tables = LookupTableKind::<RISCV_XLEN>::iter()
            .zip(suffixes)
            .filter_map(|(table, sums)| {
                let polynomials = sums?
                    .as_chunks::<CHUNK_SIZE>()
                    .0
                    .iter()
                    .map(|coefficients| Polynomial::new(coefficients.to_vec()))
                    .collect();
                Some((table, polynomials))
            })
            .collect();

        let checkpoints = self.prefix_checkpoints.as_slice();
        let prefix_indices = self.prefix_indices.as_slice();
        self.prefix_tables = map_indices(prefix_indices.len(), |position| {
            let index = prefix_indices[position];
            let prefix = &ALL_PREFIXES[index];
            Polynomial::new(
                (0..CHUNK_SIZE)
                    .map(|x| {
                        prefix
                            .evaluate::<F>(
                                checkpoints,
                                LookupBits::new(x as u128, CHUNK_LEN),
                                suffix_len,
                            )
                            .value()
                    })
                    .collect(),
            )
        });

        self.phase_challenges.clear();
    }

    /// The address-round quadratic, evaluated at `c ∈ {0, 2}` with
    /// `s(1) = previous_claim − s(0)` (the engine-checked hint), emitted
    /// through the same `from_evals` constructor as the reference.
    fn address_message(&self, previous_claim: F) -> UnivariatePoly<F> {
        let half = self.raf_left.prefix.evals().len() / 2;
        let prefix_count = self.prefix_checkpoints.len();
        let prefix_indices = &self.prefix_indices;
        let prefix_tables = &self.prefix_tables;
        let suffix_tables = &self.suffix_tables;
        let raf_left = &self.raf_left;
        let raf_right = &self.raf_right;
        let raf_identity = &self.raf_identity;
        let raf_upper_all_ones = &self.raf_upper_all_ones;
        let sums = map_reduce_chunks(
            half,
            (half / 8).max(32),
            |range| {
                let mut sums = [F::zero(); 10];
                // Per-thread scratch: full prefix eval rows (indexed by the
                // `Prefixes` discriminant, as `combine` expects) plus suffix
                // eval rows reused across tables.
                let mut p0 = vec![PrefixEval::from(F::zero()); prefix_count];
                let mut p2 = vec![PrefixEval::from(F::zero()); prefix_count];
                let mut s0: Vec<SuffixEval<F>> = Vec::new();
                let mut s2: Vec<SuffixEval<F>> = Vec::new();
                for b in range {
                    for (&index, table) in prefix_indices.iter().zip(prefix_tables) {
                        let (lo, ext) = extension_pair(table.evals(), b, half);
                        p0[index] = PrefixEval::from(lo);
                        p2[index] = PrefixEval::from(ext);
                    }
                    for (table, suffixes) in suffix_tables {
                        s0.clear();
                        s2.clear();
                        for q in suffixes {
                            let (lo, ext) = extension_pair(q.evals(), b, half);
                            s0.push(SuffixEval::from(lo));
                            s2.push(SuffixEval::from(ext));
                        }
                        sums[0] += table.combine(&p0, &s0);
                        sums[1] += table.combine(&p2, &s2);
                    }
                    let (left0, left2) = raf_left.message_evals(b, half);
                    let (right0, right2) = raf_right.message_evals(b, half);
                    let (id0, id2) = raf_identity.message_evals(b, half);
                    sums[2] += left0;
                    sums[3] += left2;
                    sums[4] += right0;
                    sums[5] += right2;
                    sums[6] += id0;
                    sums[7] += id2;
                    if CANONICAL_INSTRUCTION_ADDRESS {
                        let (upper0, upper2) = raf_upper_all_ones.message_evals(b, half);
                        sums[8] += upper0;
                        sums[9] += upper2;
                    }
                }
                sums
            },
            |mut a, b| {
                for (a, b) in a.iter_mut().zip(&b) {
                    *a += *b;
                }
                a
            },
            || [F::zero(); 10],
        );

        let gamma_sqr = self.gamma * self.gamma;
        let mut eval_0 = sums[0] + self.gamma * sums[2] + gamma_sqr * (sums[4] + sums[6]);
        let mut eval_2 = sums[1] + self.gamma * sums[3] + gamma_sqr * (sums[5] + sums[7]);
        if CANONICAL_INSTRUCTION_ADDRESS {
            eval_0 += gamma_sqr * self.gamma * sums[8];
            eval_2 += gamma_sqr * self.gamma * sums[9];
        }
        let eval_1 = previous_claim - eval_0;
        UnivariatePoly::from_evals(&[eval_0, eval_1, eval_2])
    }

    /// The cycle-round polynomial via the Gruen factorization: the true
    /// degree-`(ra_count + 2)` polynomial is `s(t) = ℓ(t) · q(t)` with `ℓ`
    /// the current linear eq factor and `q(t) = Σ_y E(y) · (Val · Π ra)(t,
    /// y)`. `q` is evaluated on the grid `[1, …, F−1, ∞]` (`F = 1 +
    /// ra_count` linear factors): `e_in` folds into the `Val` pair so the
    /// per-point products accumulate unreduced across the whole inner block
    /// with no per-row reductions (legacy `eval_linear_prod_accumulate`).
    /// `q(0)` is recovered from `s(0) + s(1) = previous_claim` and the
    /// unique degree-`(F+1)` coefficient vector recomposed — byte-identical
    /// to explicit-point interpolation.
    fn cycle_message(
        &self,
        round: usize,
        previous_claim: F,
    ) -> Result<UnivariatePoly<F>, SumcheckError<F>> {
        let cycle = self
            .cycle
            .as_ref()
            .ok_or(SumcheckError::MissingEvaluationSource { kind: "opening" })?;
        let factors = 1 + self.dimensions.num_virtual_ra_polys();
        let tail_products = TailFactorProducts::new(cycle.ra.tail_values());

        struct Scratch<F: JoltField> {
            /// Cross-row lanes for `q(1), …, q(F−1), q(∞)` — `e_in` rides in
            /// the `Val` factor, so these stay unreduced across the block.
            lanes: Vec<F::Accumulator>,
            pairs: Vec<(F, F)>,
            evals: Vec<F>,
            steps: Vec<F>,
            grid: Vec<F>,
            low_degree: LowDegreeProductSum<F>,
        }

        let prefix_pairs = cycle
            .combined_val
            .prefix_len()
            .max(cycle.ra.prefix_len())
            .div_ceil(2);
        let tail_mass = cycle.gruen.suffix_weight(prefix_pairs)
            * cycle
                .combined_val
                .tail_values()
                .first()
                .copied()
                .unwrap_or(F::zero())
            * cycle.ra.tail_values().iter().copied().product::<F>();
        let groups = match (&cycle.ra, &cycle.combined_val) {
            (
                LazyFoldedRa::Lazy {
                    source, width: 1, ..
                },
                LazyFoldedRa::Lazy {
                    source: claims,
                    width: 1,
                    ..
                },
            ) => CyclePairGroups::new(source, claims, prefix_pairs, cycle.gruen.e_in_current_len()),
            _ => None,
        };
        let make_scratch = || Scratch {
            lanes: vec![F::Accumulator::default(); factors],
            pairs: vec![(F::zero(), F::zero()); factors],
            evals: vec![F::zero(); factors],
            steps: vec![F::zero(); factors],
            grid: vec![F::zero(); product_grid_scratch_len(factors)],
            low_degree: LowDegreeProductSum::default(),
        };
        let eval_row = |scratch: &mut Scratch<F>, row: usize, e_in: F| {
            let (val, ra) = scratch.pairs.split_at_mut(1);
            cycle.combined_val.lo_hi_all(row, val);
            cycle.ra.lo_hi_all(row, ra);
            let (lo, hi) = val[0];
            val[0] = (e_in * lo, e_in * hi);
            for ((&(lo, hi), eval), step) in scratch
                .pairs
                .iter()
                .zip(scratch.evals.iter_mut())
                .zip(scratch.steps.iter_mut())
            {
                *eval = hi;
                *step = hi - lo;
            }
            if !scratch.low_degree.try_accumulate(
                &scratch.evals,
                &scratch.steps,
                tail_products.as_ref(),
            ) {
                accumulate_product_grid(
                    &scratch.evals,
                    &scratch.steps,
                    &mut scratch.lanes,
                    &mut scratch.grid,
                );
            }
        };
        let finish_block = |_x_out: usize, e_out: F, mut scratch: Scratch<F>| {
            scratch
                .low_degree
                .merge_into(&mut scratch.lanes, &mut scratch.grid);
            let mut out = vec![F::Accumulator::default(); factors];
            for (out, lane) in out.iter_mut().zip(scratch.lanes) {
                out.fmadd(e_out, lane.reduce());
            }
            out
        };
        let merge = |mut a: Vec<F::Accumulator>, b: Vec<F::Accumulator>| {
            for (a, b) in a.iter_mut().zip(b) {
                a.merge(b);
            }
            a
        };
        let block_lanes = if let Some(groups) = groups {
            groups.fold(
                &cycle.gruen,
                prefix_pairs,
                make_scratch,
                eval_row,
                finish_block,
                merge,
            )
        } else {
            cycle.gruen.par_fold_out_in_prefix(
                prefix_pairs,
                make_scratch,
                |scratch, row, _, weight| eval_row(scratch, row, weight),
                finish_block,
                merge,
            )
        };
        let mut q_evals: Vec<F> = block_lanes.into_iter().map(|lane| lane.reduce()).collect();
        for value in &mut q_evals[..factors - 1] {
            *value += tail_mass;
        }
        cycle
            .gruen
            .round()
            .ok_or_else(|| eq_round_error(round))?
            .checked_toom(&q_evals, previous_claim, round, || {
                tail_mass
                    + cycle.gruen.par_fold_out_in_prefix(
                        prefix_pairs,
                        || {
                            (
                                vec![(F::zero(), F::zero()); factors],
                                F::Accumulator::default(),
                            )
                        },
                        |(pairs, sum), row, _, weight| {
                            let (val, ra) = pairs.split_at_mut(1);
                            cycle.combined_val.lo_hi_all(row, val);
                            cycle.ra.lo_hi_all(row, ra);
                            let value = pairs
                                .iter()
                                .fold(F::one(), |product, pair| product * pair.0);
                            sum.fmadd(weight, value);
                        },
                        |_, weight, (_, sum)| weight * sum.reduce(),
                        |a, b| a + b,
                    )
            })
    }
}

mod rounds;

impl<F: JoltField> SumcheckKernel<F> for OptimizedInstructionReadRafKernel<F> {
    type Relation = InstructionReadRaf<F>;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<F, Self::Relation>,
    ) -> Result<InstructionReadRafOutputClaims<F>, SumcheckKernelError<F>> {
        self.progress.require_complete()?;
        let cycle = self
            .cycle
            .as_ref()
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "cycle tables absent after full binding",
            })?;

        // Flag claims at the normalized (big-endian) cycle point via the
        // split-eq factorization `eq(r_cycle, j) = E_hi[j_hi] · E_lo[j_lo]`:
        // per-table masses accumulate over the low half and scale by `E_hi`
        // once per block (exact by distributivity).
        let r_cycle: Vec<F> = self.cycle_challenges.iter().rev().copied().collect();
        let eq_cycle = TensorEqTable::<F>::new(&r_cycle);
        // One bucket per lookup table, then the RAF flag.
        const BUCKETS: usize = LookupTableKind::<RISCV_XLEN>::COUNT + 1;
        let num_tables = BUCKETS - 1;
        let claim_columns = &self.claim_columns;
        let stored = claim_columns
            .representatives()
            .get(..claim_columns.prefix_len())
            .ok_or(SumcheckKernelError::InvariantViolation {
                reason: "claim columns shorter than their prefix",
            })?;
        // A block's rows share the inner table, and the pass is 2^log_T
        // additions: masses accumulate per packed byte, with no branch on
        // the row, in two lanes so that equal neighbours do not chain
        // through memory. Only the bytes a block saw are reduced and scaled.
        let (e_in, e_out) = (eq_cycle.e_in(), eq_cycle.e_out());
        // Out of line: inlined into the parallel splitter, the lanes (32 KiB
        // for a 128-bit field) sit in every level of its recursion, and a
        // worker that takes another block's job while it waits stacks whole
        // recursions. Two of those have overflowed a worker's 2 MiB stack.
        #[inline(never)]
        fn block_sums<F: JoltField, const BUCKETS: usize>(
            block: &[u8],
            e_in: &[F],
            e_out: F,
        ) -> [F; BUCKETS] {
            let num_tables = BUCKETS - 1;
            let mut lanes = [[F::Accumulator::default(); 256]; 2];
            let mut seen = [false; 256];
            for (row, (&packed, &e_in)) in block.iter().zip(e_in).enumerate() {
                lanes[row % 2][usize::from(packed)].add(e_in);
                seen[usize::from(packed)] = true;
            }
            let mut sums = [F::zero(); BUCKETS];
            for (packed, _) in seen.iter().enumerate().filter(|(_, seen)| **seen) {
                let mut mass = lanes[0][packed];
                mass.merge(lanes[1][packed]);
                let mass = e_out * mass.reduce();
                if packed & 0x7f != 0 {
                    sums[(packed & 0x7f) - 1] += mass;
                }
                if packed & 0x80 != 0 {
                    sums[num_tables] += mass;
                }
            }
            sums
        }
        let block_sums =
            |(block, &e_out): (&[u8], &F)| block_sums::<F, BUCKETS>(block, e_in, e_out);
        let merge = |mut sums: [F; BUCKETS], other: [F; BUCKETS]| {
            for (a, b) in sums.iter_mut().zip(&other) {
                *a += *b;
            }
            sums
        };
        #[cfg(feature = "parallel")]
        let mut sums = stored
            .par_chunks(e_in.len())
            .zip(e_out.par_iter())
            .map(block_sums)
            .reduce(|| [F::zero(); BUCKETS], merge);
        #[cfg(not(feature = "parallel"))]
        let mut sums = stored
            .chunks(e_in.len())
            .zip(e_out)
            .map(block_sums)
            .fold([F::zero(); BUCKETS], merge);

        let tail = claim_columns[claim_columns.prefix_len()];
        let tail_mass = EqPolynomial::suffix_sum(&r_cycle, claim_columns.prefix_len());
        if tail & 0x7f != 0 {
            sums[usize::from(tail & 0x7f) - 1] += tail_mass;
        }
        if tail & 0x80 != 0 {
            sums[num_tables] += tail_mass;
        }
        let instruction_raf_flag = sums[num_tables];
        let lookup_table_flags = sums[..num_tables].to_vec();

        Ok(InstructionReadRafOutputClaims {
            lookup_table_flags,
            instruction_ra: cycle.ra.final_values(),
            instruction_raf_flag,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests;
