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
pub(crate) mod device;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal;
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use metal::MetalAddressPhaseSums;
mod streaming;

use cycle_groups::CyclePairGroups;
#[cfg(all(feature = "metal", target_os = "macos"))]
use pooled_rows::POOLED_INSTRUCTION_ROWS_MIN_CYCLES;
use std::num::NonZeroU16;
use std::sync::{Arc, Weak};
use std::thread::{Builder, JoinHandle};

use jolt_claims::protocols::jolt::geometry::instruction::{
    InstructionReadRafDimensions, CANONICAL_INSTRUCTION_ADDRESS,
};
use jolt_claims::protocols::jolt::relations::instruction::InstructionReadRafOutputClaims;
use jolt_field::{Accumulator, JoltField};
use jolt_lookup_tables::tables::prefixes::{PrefixEval, ALL_PREFIXES};
use jolt_lookup_tables::tables::suffixes::{SuffixEval, Suffixes};
use jolt_lookup_tables::{LookupBits, LookupTableKind, XLEN as RISCV_XLEN};
use jolt_poly::{BindingOrder, EqPolynomial, GruenSplitEqPolynomial, Polynomial, UnivariatePoly};
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::SumcheckInputClaims;
use jolt_verifier::stages::stage5::InstructionReadRaf;
#[cfg(feature = "akita")]
use jolt_witness::witnesses::FusedInc;
use jolt_witness::witnesses::{
    BytecodePc, InstructionRafFlag, LookupIndex, RemappedRamAddress, TableIndex,
};
use jolt_witness::{
    stream_witnesses, JoltWitnessPlane, RandomAccessRows, StreamConsumer, WitnessBundle,
    WitnessError,
};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use streaming::rows_unavailable;
pub use streaming::StreamingInstructionReadRaf;
pub(crate) use streaming::{LookupIndexDigits, LookupIndexRow};

use super::constant_suffix::ConstantSuffix;
use super::lazy_ra::{ChunkIndexSource, LazyFoldedRa, PairedBranchTables};
use super::streaming::StreamedFoldedRa;
use super::support::{
    accumulate_product_grid, collect_par_map, map_indices, map_reduce_chunks,
    product_grid_scratch_len, repeat_hash, repeats_often, scan_chunk_size, BundleAccess,
    BundleStore, GruenRoundMessage, LowDegreeProductSum, PrefixCycleWeights, RepeatCache,
    RoundProgress, TailFactorProducts,
};
use crate::reference::instruction_read_raf::InstructionReadRafWitness;
use crate::reference::views::eq_table;
use crate::{
    KernelError, PrepareKernel, ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError,
};

const UNKNOWN_TABLE: &str = "stage-5 row selects an unknown lookup table";

/// Address variables bound per phase — identical to the reference kernel (and
/// to the legacy prover below its 2^24-cycle threshold).
const CHUNK_LEN: usize = 8;
const CHUNK_SIZE: usize = 1 << CHUNK_LEN;

/// Widest lazy branch set of the cycle tables: the 2^16-entry RA columns
/// outgrow the caches as their branch tables double, so past four branches
/// a gather round costs more than binding the `T/8` dense tables it saves.
const LAZY_MAX_WIDTH: usize = 4;

const _: () = assert!(
    LookupTableKind::<RISCV_XLEN>::COUNT < u8::MAX as usize,
    "InstructionCycleRow packs lookup table indices as u8"
);

/// One packed per-cycle row: the stage-5 facts plus the bytecode/RAM and
/// packed fused-inc sources used by later one-hot kernels. The lookup index
/// is split into native limbs and the PC/table/flags share one word, keeping
/// the retained row at 40 bytes in Akita mode.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct InstructionCycleRow {
    lookup_index_lo: u64,
    lookup_index_hi: u64,
    ram_address_plus_one: u64,
    #[cfg(feature = "akita")]
    fused_inc_magnitude: u64,
    packed_pc_and_flags: u64,
}

const PACKED_PC_BITS: u32 = 56;
const PACKED_TABLE_BITS: u32 = 6;
const PACKED_PC_MASK: u64 = (1 << PACKED_PC_BITS) - 1;
const PACKED_TABLE_MASK: u64 = (1 << PACKED_TABLE_BITS) - 1;
const PACKED_TABLE_SHIFT: u32 = PACKED_PC_BITS;
const PACKED_RAF_SHIFT: u32 = PACKED_TABLE_SHIFT + PACKED_TABLE_BITS;
#[cfg(feature = "akita")]
const PACKED_INC_SIGN_SHIFT: u32 = PACKED_RAF_SHIFT + 1;

const _: () = assert!(LookupTableKind::<RISCV_XLEN>::COUNT < 1 << PACKED_TABLE_BITS);

impl InstructionCycleRow {
    pub(crate) fn new(
        lookup_index: u128,
        table_index: Option<usize>,
        raf_flag: bool,
        bytecode_pc: usize,
        remapped_ram_address: Option<u64>,
        #[cfg(feature = "akita")] fused_inc: FusedInc,
    ) -> Self {
        debug_assert!(table_index.is_none_or(|index| index < u8::MAX as usize));
        #[cfg(feature = "akita")]
        debug_assert!(fused_inc.0.unsigned_abs() <= u64::MAX as u128);
        let pc = bytecode_pc as u64;
        assert!(pc <= PACKED_PC_MASK, "bytecode PC exceeds packed row");
        let table_plus_one = table_index.map_or(0, |index| index as u64 + 1);
        let packed_pc_and_flags =
            pc | (table_plus_one << PACKED_TABLE_SHIFT) | (u64::from(raf_flag) << PACKED_RAF_SHIFT);
        #[cfg(feature = "akita")]
        let packed_pc_and_flags =
            packed_pc_and_flags | (u64::from(fused_inc.0 < 0) << PACKED_INC_SIGN_SHIFT);
        Self {
            lookup_index_lo: lookup_index as u64,
            lookup_index_hi: (lookup_index >> 64) as u64,
            ram_address_plus_one: remapped_ram_address.map_or(0, |address| address + 1),
            #[cfg(feature = "akita")]
            fused_inc_magnitude: fused_inc.0.unsigned_abs() as u64,
            packed_pc_and_flags,
        }
    }

    #[inline(always)]
    pub(crate) fn lookup_index(&self) -> u128 {
        u128::from(self.lookup_index_lo) | (u128::from(self.lookup_index_hi) << 64)
    }

    #[cfg(all(feature = "akita", feature = "metal", target_os = "macos"))]
    #[inline(always)]
    pub(crate) fn lookup_index_lo(&self) -> u64 {
        self.lookup_index_lo
    }

    #[cfg(all(feature = "akita", feature = "metal", target_os = "macos"))]
    #[inline(always)]
    pub(crate) fn lookup_index_hi(&self) -> u64 {
        self.lookup_index_hi
    }

    #[cfg(all(feature = "akita", feature = "metal", target_os = "macos"))]
    #[inline(always)]
    pub(crate) fn ram_address_plus_one(&self) -> u64 {
        self.ram_address_plus_one
    }

    #[inline]
    pub(crate) fn table_index(&self) -> Option<usize> {
        let table_plus_one =
            ((self.packed_pc_and_flags >> PACKED_TABLE_SHIFT) & PACKED_TABLE_MASK) as usize;
        table_plus_one.checked_sub(1)
    }

    #[inline]
    pub(crate) fn bytecode_pc(&self) -> usize {
        (self.packed_pc_and_flags & PACKED_PC_MASK) as usize
    }

    #[inline]
    pub(crate) fn remapped_ram_address(&self) -> Option<u64> {
        self.ram_address_plus_one.checked_sub(1)
    }

    #[inline]
    pub(crate) fn raf_flag(&self) -> bool {
        self.packed_pc_and_flags & (1 << PACKED_RAF_SHIFT) != 0
    }

    /// [`Self::fused_inc`] as `(magnitude, is_negative)`.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn fused_inc_parts(&self) -> (u64, bool) {
        (
            self.fused_inc_magnitude,
            self.packed_pc_and_flags & (1 << PACKED_INC_SIGN_SHIFT) != 0,
        )
    }

    #[cfg(feature = "akita")]
    #[inline]
    pub(crate) fn fused_inc<F: JoltField>(&self) -> F {
        let magnitude = F::from_u64(self.fused_inc_magnitude);
        if self.packed_pc_and_flags & (1 << PACKED_INC_SIGN_SHIFT) != 0 {
            -magnitude
        } else {
            magnitude
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_STRIDE_U64: usize = 5;
    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_LOOKUP_LO_OFF: usize = 0;
    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_LOOKUP_HI_OFF: usize = 1;
    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_RAM_PLUS_ONE_OFF: usize = 2;
    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_BYTECODE_OFF: usize = 4;
    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) const AKITA_BYTECODE_MASK: u64 = PACKED_PC_MASK;

    #[cfg(all(feature = "metal", target_os = "macos", feature = "akita"))]
    pub(crate) fn as_u64_words_slice(rows: &[Self]) -> &[u64] {
        use std::mem::offset_of;
        const _: () = {
            assert!(size_of::<InstructionCycleRow>() == 5 * size_of::<u64>());
            assert!(align_of::<InstructionCycleRow>() == align_of::<u64>());
            assert!(offset_of!(InstructionCycleRow, lookup_index_lo) == 0);
            assert!(offset_of!(InstructionCycleRow, lookup_index_hi) == 8);
            assert!(offset_of!(InstructionCycleRow, ram_address_plus_one) == 16);
            assert!(offset_of!(InstructionCycleRow, fused_inc_magnitude) == 24);
            assert!(offset_of!(InstructionCycleRow, packed_pc_and_flags) == 32);
        };
        // SAFETY: `InstructionCycleRow` is `#[repr(C)]` consisting exclusively of 5 initialized
        // `u64` fields with no padding and `u64` alignment (asserted above).
        unsafe { std::slice::from_raw_parts(rows.as_ptr().cast::<u64>(), rows.len() * 5) }
    }
}

#[cfg(feature = "akita")]
const _: () = assert!(std::mem::size_of::<InstructionCycleRow>() == 40);
#[cfg(not(feature = "akita"))]
const _: () = assert!(std::mem::size_of::<InstructionCycleRow>() == 32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct WideInstructionRow {
    lookup_index: LookupIndex,
    table_index: TableIndex,
    raf_flag: InstructionRafFlag,
    bytecode_pc: BytecodePc,
    remapped_ram_address: RemappedRamAddress,
    #[cfg(feature = "akita")]
    fused_inc: FusedInc,
}

struct PackRows {
    rows: Vec<InstructionCycleRow>,
}

impl StreamConsumer for PackRows {
    type Witness = WideInstructionRow;

    fn consume(&mut self, chunk: &[WideInstructionRow]) {
        self.rows.extend(chunk.iter().map(|row| {
            InstructionCycleRow::new(
                row.lookup_index.0,
                row.table_index.0,
                row.raf_flag.0,
                row.bytecode_pc.0,
                row.remapped_ram_address.0,
                #[cfg(feature = "akita")]
                row.fused_inc,
            )
        }));
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod pooled_rows {
    use std::sync::Mutex;

    use jolt_akita::release_pooled_cycle_rows_pin;
    use jolt_witness::{RandomAccessRows, WitnessError};

    use super::{ConstantSuffix, InstructionCycleRow, WideInstructionRow};
    use crate::optimized::support::collect_par_map_into;

    /// Pooling large row buffers avoids faulting their pages again during trace collection.
    pub(super) const POOLED_INSTRUCTION_ROWS_MIN_CYCLES: usize = 1 << 16;

    static SPARE_INSTRUCTION_ROWS: Mutex<Option<Vec<InstructionCycleRow>>> = Mutex::new(None);

    fn drop_instruction_cycle_rows(rows: Vec<InstructionCycleRow>) {
        release_pooled_cycle_rows_pin(rows.as_ptr() as usize);
        drop(rows);
    }

    fn return_instruction_cycle_rows(rows: Vec<InstructionCycleRow>) {
        release_pooled_cycle_rows_pin(rows.as_ptr() as usize);
        let evicted = if let Ok(mut slot) = SPARE_INSTRUCTION_ROWS.lock() {
            let replace = slot
                .as_ref()
                .is_none_or(|existing| rows.capacity() > existing.capacity());
            if replace {
                slot.replace(rows)
            } else {
                Some(rows)
            }
        } else {
            Some(rows)
        };
        if let Some(evicted) = evicted {
            drop_instruction_cycle_rows(evicted);
        }
    }

    struct PooledRowsGuard(Vec<InstructionCycleRow>);

    impl Drop for PooledRowsGuard {
        fn drop(&mut self) {
            if self.0.capacity() > 0 {
                drop_instruction_cycle_rows(std::mem::take(&mut self.0));
            }
        }
    }

    pub(super) fn collect(
        access: &RandomAccessRows,
        retained: usize,
        cycles: usize,
        pack: impl Fn(WideInstructionRow) -> InstructionCycleRow + Send + Sync,
    ) -> Result<ConstantSuffix<InstructionCycleRow>, WitnessError> {
        let taken = SPARE_INSTRUCTION_ROWS
            .lock()
            .ok()
            .and_then(|mut slot| slot.take());
        let rows = match taken {
            Some(vec) if vec.capacity() >= retained => vec,
            Some(too_small) => {
                drop_instruction_cycle_rows(too_small);
                Vec::with_capacity(cycles)
            }
            None => Vec::with_capacity(cycles),
        };
        let mut guard = PooledRowsGuard(rows);
        collect_par_map_into(access, retained, &mut guard.0, pack)?;
        Ok(ConstantSuffix::new_pooled(
            std::mem::take(&mut guard.0),
            cycles,
            return_instruction_cycle_rows,
        ))
    }
}

impl InstructionCycleRow {
    pub(crate) fn collect<F: JoltField>(
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<ConstantSuffix<Self>, KernelError<F>> {
        if let Some(access) = witness.random_access() {
            if cycles <= access.cycles() {
                return Self::collect_resident(&access, cycles);
            }
        }
        let mut consumers = (PackRows {
            rows: Vec::with_capacity(cycles),
        },);
        stream_witnesses(witness, 0..cycles, 1 << 12, &mut consumers)?;
        Ok(consumers.0.rows.into())
    }

    /// [`Self::collect`] over resident rows, which need no witness borrow.
    pub(crate) fn collect_resident<F: JoltField>(
        access: &RandomAccessRows,
        cycles: usize,
    ) -> Result<ConstantSuffix<Self>, KernelError<F>> {
        let retained = BundleAccess::<WideInstructionRow>::View(access)
            .constant_suffix_start(cycles)?
            .saturating_add(1)
            .min(cycles);
        let pack = |row: WideInstructionRow| {
            Self::new(
                row.lookup_index.0,
                row.table_index.0,
                row.raf_flag.0,
                row.bytecode_pc.0,
                row.remapped_ram_address.0,
                #[cfg(feature = "akita")]
                row.fused_inc,
            )
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if cycles >= POOLED_INSTRUCTION_ROWS_MIN_CYCLES {
            return Ok(pooled_rows::collect(access, retained, cycles, pack)?);
        }
        let rows = collect_par_map(access, retained, pack)?;
        Ok(ConstantSuffix::new(rows, cycles))
    }
}

/// The stage-2 instruction claim-reduction point, parked by the prover so a
/// backend can begin stage 5's read-RAF preparation while stages 3 and 4
/// run. Purely a head start: stage 5 reuses it only for an equal point.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct InstructionReadRafSeed<F: JoltField> {
    pub reduction_point: Vec<F>,
}

/// The collected stage-5 rows, parked in the [`ProofSession`] for the
/// stage-6b instruction RA virtualization kernel (its committed one-hot
/// chunks are chunks of the same per-cycle lookup index), the stage-6a/6b
/// booleanity and bytecode read-RAF kernels, and the stage-7 Hamming-weight
/// reduction.
///
/// Streaming witnesses keep this carry through its last consumer, since
/// collecting again would replay execution. For random-access witnesses,
/// stage 5 and the stage-6a address preparations park it so the rows outlive
/// their kernels, and the first [`InstructionCycleRow::shared`] call (any
/// optimized stage-6b cycle consumer, else the stage-7 Hamming-weight
/// reduction) replaces it with [`SharedInstructionRowsWeak`]. A stage-7
/// reduction served by a [`OneHotScanner`](super::one_hot_histograms::OneHotScanner)
/// reads no host rows and, as the last consumer, drops the carry for every
/// witness kind through [`InstructionCycleRow::release_carry`]. A registry
/// with none of those consumers optimized keeps the rows alive until
/// [`KernelContext::finish`](crate::KernelContext::finish).
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SharedInstructionRows(pub(crate) Arc<ConstantSuffix<InstructionCycleRow>>);

/// Weak cache for slice-backed rows; it does not keep a collection alive.
/// A queued kernel drop can retain the last strong reference across stages.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct SharedInstructionRowsWeak(pub(crate) Weak<ConstantSuffix<InstructionCycleRow>>);

impl InstructionCycleRow {
    /// Reuse a length-matched carry; weak rows are valid only for random-access
    /// witnesses, whose collection does not replay execution.
    pub(crate) fn cached<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Option<Arc<ConstantSuffix<Self>>> {
        if let Some(SharedInstructionRows(rows)) = session.state::<SharedInstructionRows>() {
            if rows.len() == cycles {
                return Some(Arc::clone(rows));
            }
            drop(session.take::<SharedInstructionRows>());
        }
        let _ = witness.random_access()?;
        session
            .state::<SharedInstructionRowsWeak>()
            .and_then(|weak| weak.0.upgrade())
            .filter(|rows| rows.len() == cycles)
    }

    /// Reuse cached rows or collect them, retaining a strong carry for a later
    /// consumer whatever the witness kind.
    pub(crate) fn shared_for_next_consumer<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Arc<ConstantSuffix<Self>>, KernelError<F>> {
        let rows = match Self::cached(session, witness, cycles) {
            Some(rows) => rows,
            None => Arc::new(Self::collect(witness, cycles)?),
        };
        session.park(SharedInstructionRows(Arc::clone(&rows)));
        Ok(rows)
    }

    /// Reuse cached rows or collect them, retaining a strong carry only for
    /// witnesses whose next collection would replay execution.
    pub(crate) fn shared<F: JoltField>(
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<F>,
        cycles: usize,
    ) -> Result<Arc<ConstantSuffix<Self>>, KernelError<F>> {
        let rows = match Self::cached(session, witness, cycles) {
            Some(rows) => rows,
            None => Arc::new(Self::collect(witness, cycles)?),
        };
        if witness.random_access().is_some() {
            drop(session.take::<SharedInstructionRows>());
            session.park(SharedInstructionRowsWeak(Arc::downgrade(&rows)));
        } else {
            session.park(SharedInstructionRows(Arc::clone(&rows)));
        }
        Ok(rows)
    }

    /// Only the last consumer may call this: a later collection from a
    /// streaming witness would replay execution.
    pub(crate) fn release_carry(session: &mut ProofSession) {
        drop(session.take::<SharedInstructionRows>());
    }
}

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
        let dimensions = inputs.relation.dimensions();
        let rows: Arc<ConstantSuffix<InstructionCycleRow>> = Arc::new(
            InstructionCycleRow::collect(witness, 1 << dimensions.log_t())?,
        );
        session.park(SharedInstructionRows(Arc::clone(&rows)));
        Ok(Box::new(OptimizedInstructionReadRafKernel::new(
            dimensions,
            &inputs.points.lookup_output,
            rows,
            inputs.challenges.gamma,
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
    ra: CycleRa<F>,
}

/// The virtual RA polynomials: the default family over the packed row cache,
/// or the streaming family until the bind that gathers it dense.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum CycleRa<F: JoltField> {
    Lazy(LazyFoldedRa<F, LookupIndexChunks>),
    Streamed(StreamedFoldedRa<F, LookupIndexDigits>),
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

/// One cycle's stage-5 facts, as the phase scans read them.
trait ScanRow {
    fn lookup_index(&self) -> u128;
    fn table_index(&self) -> Option<usize>;
    fn raf_flag(&self) -> bool;
}

impl ScanRow for InstructionCycleRow {
    #[inline(always)]
    fn lookup_index(&self) -> u128 {
        InstructionCycleRow::lookup_index(self)
    }

    #[inline]
    fn table_index(&self) -> Option<usize> {
        InstructionCycleRow::table_index(self)
    }

    #[inline]
    fn raf_flag(&self) -> bool {
        InstructionCycleRow::raf_flag(self)
    }
}

/// The packed output-claim facts of one cycle: `table_index + 1` in bits
/// `0..=6` (0 for none) and the RAF flag in bit 7.
#[doc(hidden)]
#[inline]
pub fn claim_byte(table_index: Option<usize>, raf_flag: bool) -> u8 {
    const {
        assert!(
            LookupTableKind::<RISCV_XLEN>::COUNT < 0x7f,
            "table indices must fit the packed claim byte"
        );
    }
    table_index.map_or(0, |index| index as u8 + 1) | (u8::from(raf_flag) << 7)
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
    /// The kernel's constructors reject rows whose `table_index()` is not
    /// below `LookupTableKind::COUNT` before any block is built; such a row's
    /// class would index `starts` out of bounds.
    fn new<R: ScanRow>(rows: &[R]) -> Self {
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
                    let weight = std::mem::take(&mut weights[offset]);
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

    fn class<R: ScanRow>(row: &R) -> usize {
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

/// Where the address phases read the rows they scan, and the cycle tables
/// their lookup indices.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum ScanRows {
    /// The packed row cache, bucketed into scan blocks once.
    Collected {
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        blocks: Vec<ScanBlock>,
    },
    /// The witness's resident rows, bucketed block by block in every scan,
    /// and the lookup indices of the same rows.
    Resident {
        rows: BundleStore<InstructionReadRafWitness>,
        lookup_indices: BundleStore<LookupIndexRow>,
    },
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

    fn new<R: ScanRow>(rows: &[R], weights: &[F], offsets: &[u16], suffix_len: usize) -> Self {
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

impl<'a, F: JoltField> PhaseScan<'a, F> {
    fn new(condense: Option<(usize, &'a [F])>, suffix_len: usize, address_bits: usize) -> Self {
        Self {
            condense,
            suffix_len,
            suffix_mask: if suffix_len == 128 {
                u128::MAX
            } else {
                (1u128 << suffix_len) - 1
            },
            upper_suffix_bits: suffix_len.saturating_sub(address_bits / 2),
            tables: LookupTableKind::<RISCV_XLEN>::iter().collect(),
        }
    }

    /// Scans the trace in parallel tasks of consecutive blocks, condensing
    /// `u_evals` in place.
    fn run(
        &self,
        blocks: &[ScanBlock],
        range: &mut [Option<RangePrefixSums<F>>],
        rows: &[InstructionCycleRow],
        u_evals: &mut [F],
    ) -> PhaseSums<F> {
        let task_blocks = scan_chunk_size(rows.len()).div_ceil(SCAN_TASKS_PER_THREAD * SCAN_BLOCK);
        let task_rows = task_blocks * SCAN_BLOCK;
        #[cfg(feature = "parallel")]
        {
            blocks
                .par_chunks(task_blocks)
                .zip(range.par_chunks_mut(task_blocks))
                .zip(rows.par_chunks(task_rows))
                .zip(u_evals.par_chunks_mut(task_rows))
                .map(|(((blocks, range), rows), u_evals)| self.scan(blocks, range, rows, u_evals))
                .reduce(PhaseSums::zero, PhaseSums::merge)
        }
        #[cfg(not(feature = "parallel"))]
        {
            blocks
                .chunks(task_blocks)
                .zip(range.chunks_mut(task_blocks))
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
        let mut task = TaskScan::new(self);
        for (((block, cache), rows), u_evals) in blocks
            .iter()
            .zip(range)
            .zip(rows.chunks(SCAN_BLOCK))
            .zip(u_evals.chunks_mut(SCAN_BLOCK))
        {
            task.block(block, cache, rows, u_evals);
        }
        task.finish()
    }

    #[inline]
    fn accumulate<R: ScanRow>(
        &self,
        raf_flag: bool,
        offsets: &[u16],
        rows: &[R],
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

/// One scan task's sums over its consecutive blocks.
struct TaskScan<'a, F: JoltField> {
    phase: &'a PhaseScan<'a, F>,
    raf: RafScan<F>,
    table_scans: Vec<Option<TableScan<F>>>,
    range_sums: Option<[F::SumAccumulator; 2]>,
    range_class: usize,
    cacheable_suffixes: bool,
}

impl<'a, F: JoltField> TaskScan<'a, F> {
    fn new(phase: &'a PhaseScan<'a, F>) -> Self {
        Self {
            phase,
            raf: RafScan::new(),
            table_scans: (0..LookupTableKind::<RISCV_XLEN>::COUNT)
                .map(|_| None)
                .collect(),
            range_sums: None,
            range_class: ScanBlock::range_class(),
            cacheable_suffixes: RangePrefixSums::<F>::table()
                .suffixes()
                .iter()
                .all(|suffix| matches!(suffix, Suffixes::One | Suffixes::LowerWord)),
        }
    }

    /// Condenses one block's weights, then accumulates its class runs.
    fn block<R: ScanRow>(
        &mut self,
        block: &ScanBlock,
        cache: &mut Option<RangePrefixSums<F>>,
        rows: &[R],
        u_evals: &mut [F],
    ) {
        let phase = self.phase;
        if let Some((shift, v_prev)) = phase.condense {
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
            let constant_prefix = key_bits < phase.suffix_len
                || (key_bits <= phase.suffix_len && phase.upper_suffix_bits == 0);
            if self.cacheable_suffixes && class == self.range_class && constant_prefix {
                if let (Some(sums), Some((_, previous))) = (&mut *cache, phase.condense) {
                    sums.scale(previous[0]);
                }
                let sums = cache.get_or_insert_with(|| {
                    RangePrefixSums::new(rows, u_evals, offsets, phase.suffix_len)
                });
                self.raf.shift_full[0].add(sums.mass);
                self.raf.identity[0].add(sums.identity);
                if CANONICAL_INSTRUCTION_ADDRESS && phase.upper_suffix_bits == 0 {
                    self.raf.upper_all_ones[0].add(sums.mass);
                }
                let table_sums = self
                    .range_sums
                    .get_or_insert_with(|| [F::SumAccumulator::default(); 2]);
                table_sums[0].add(sums.mass);
                table_sums[1].add(sums.lower_word);
                continue;
            }
            let table_scan = (class / 2).checked_sub(1).map(|table| {
                self.table_scans[table].get_or_insert_with(|| TableScan::new(phase.tables[table]))
            });
            phase.accumulate(
                class % 2 == 1,
                offsets,
                rows,
                u_evals,
                &mut self.raf,
                table_scan,
            );
        }
    }

    fn finish(self) -> PhaseSums<F> {
        let range_table = RangePrefixSums::<F>::table();
        let mut suffixes: Vec<_> = self
            .table_scans
            .into_iter()
            .map(|scan| scan.map(TableScan::reduce))
            .collect();
        if let Some([mass, lower_word]) = self.range_sums {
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
            raf: self.raf.reduce(),
            suffixes,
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
    rows: ScanRows,
    /// Each scan block's cached range-check sums, kept out of the block
    /// stride that ordinary scans read.
    range: Vec<Option<RangePrefixSums<F>>>,
    /// The final weight aggregates the constant row suffix. After coalescing,
    /// only offsets retained in the blocks are live; merged-away weights are
    /// stale.
    u_evals: Vec<F>,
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
    /// Packed per-cycle output-claim facts ([`claim_byte`]), snapped at the
    /// address/cycle handoff (by the constructor over resident rows) and
    /// shared with the combined value's index source — the final flag walk
    /// needs only this byte per cycle.
    claim_columns: Arc<ConstantSuffix<u8>>,
    /// The output claims' flag masses over the claim bytes, if
    /// [`Self::push_cycle_challenge`] started them on a dedicated thread;
    /// otherwise the output claims compute them inline.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    early_flag_masses: Option<JoinHandle<Vec<F>>>,
    progress: RoundProgress,
    /// The backend installs the address-phase sums through `metal_install_address_phase`.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    external_address_phases: bool,
    /// With `external_address_phases`: the first phase's sums are still owed.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    initial_phase_pending: bool,
}

impl<F: JoltField> OptimizedInstructionReadRafKernel<F> {
    pub(crate) fn new(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
    ) -> Result<Self, KernelError<F>> {
        Self::build(dimensions, r_reduction, rows, gamma, None, None)
    }

    /// The kernel for a backend that supplies every address phase's sums
    /// itself ([`Self::metal_install_address_phase`]), the first included.
    /// The host keeps scan state for the first `host_rows` scanned rows only
    /// (clamped below the constant suffix's row), which the backend adds to
    /// its own sums over the rest ([`Self::metal_host_phase_scan`]); the
    /// rows' weights are `PrefixCycleWeights` over the reduction point and
    /// the rows' prefix.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn new_with_external_address_phases(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
        host_rows: usize,
        present_tables: Option<u64>,
    ) -> Result<Self, KernelError<F>> {
        Self::build(
            dimensions,
            r_reduction,
            rows,
            gamma,
            Some(host_rows),
            present_tables,
        )
    }

    /// The lookup tables the rows of `rows` select, as bits by
    /// `LookupTableKind::index()`.
    fn present_tables(scan_rows: &[InstructionCycleRow]) -> Result<u64, KernelError<F>> {
        let num_tables = LookupTableKind::<RISCV_XLEN>::COUNT;
        map_reduce_chunks(
            scan_rows.len(),
            scan_chunk_size(scan_rows.len()),
            |range| {
                let mut present = 0u64;
                for row in &scan_rows[range] {
                    if let Some(table) = row.table_index() {
                        if table >= num_tables {
                            return Err(KernelError::InvariantViolation {
                                reason: UNKNOWN_TABLE,
                            });
                        }
                        present |= 1 << table;
                    }
                }
                Ok(present)
            },
            |a, b| Ok(a? | b?),
            || Ok(0),
        )
    }

    fn build(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        rows: Arc<ConstantSuffix<InstructionCycleRow>>,
        gamma: F,
        external_host_rows: Option<usize>,
        known_present_tables: Option<u64>,
    ) -> Result<Self, KernelError<F>> {
        Self::check_geometry(dimensions)?;
        let log_t = dimensions.log_t();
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

        let weights = PrefixCycleWeights::new(r_reduction, rows.prefix_len());
        let mut u_evals = match external_host_rows {
            None => weights.to_dense(),
            Some(host_rows) => map_indices(host_rows.min(weights.rows() - 1), |row| {
                weights.evaluate(row)
            }),
        };
        let scan_rows = &rows.representatives()[..weights.rows()];
        let present_tables = match known_present_tables {
            Some(present_tables) => present_tables,
            None => Self::present_tables(scan_rows)?,
        };

        let scan_rows = &scan_rows[..u_evals.len()];
        let blocks = if ScanBlock::should_coalesce(scan_rows) {
            #[cfg(feature = "parallel")]
            let chunks = u_evals.par_chunks_mut(SCAN_BLOCK);
            #[cfg(not(feature = "parallel"))]
            let chunks = u_evals.chunks_mut(SCAN_BLOCK);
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
        let mut kernel = Self::assemble(
            dimensions,
            r_reduction,
            gamma,
            ScanRows::Collected { rows, blocks },
            u_evals,
            Arc::new(Vec::new().into()),
            present_tables,
        )?;
        if external_host_rows.is_none() {
            kernel.init_phase(0)?;
        } else {
            #[cfg(all(feature = "metal", target_os = "macos"))]
            {
                kernel.external_address_phases = true;
                kernel.initial_phase_pending = true;
            }
        }
        Ok(kernel)
    }

    fn check_geometry(dimensions: InstructionReadRafDimensions) -> Result<(), KernelError<F>> {
        let address_bits = dimensions.instruction_address_bits();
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
        Ok(())
    }

    /// The kernel at its first address phase. `u_evals` weighs the rows that
    /// `rows` serves the scans, `present_tables` marks the lookup tables those
    /// rows select (bit `LookupTableKind::index()`), and `claim_columns` is
    /// their claim column where the source has already packed it.
    fn start(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        gamma: F,
        rows: ScanRows,
        u_evals: Vec<F>,
        claim_columns: Arc<ConstantSuffix<u8>>,
        present_tables: u64,
    ) -> Result<Self, KernelError<F>> {
        let mut kernel = Self::assemble(
            dimensions,
            r_reduction,
            gamma,
            rows,
            u_evals,
            claim_columns,
            present_tables,
        )?;
        kernel.init_phase(0)?;
        Ok(kernel)
    }

    fn assemble(
        dimensions: InstructionReadRafDimensions,
        r_reduction: &[F],
        gamma: F,
        rows: ScanRows,
        u_evals: Vec<F>,
        claim_columns: Arc<ConstantSuffix<u8>>,
        present_tables: u64,
    ) -> Result<Self, KernelError<F>> {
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
        Ok(Self {
            dimensions,
            gamma,
            r_reduction: r_reduction.to_vec(),
            rows,
            range: (0..u_evals.len().div_ceil(SCAN_BLOCK))
                .map(|_| None)
                .collect(),
            u_evals,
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
            early_flag_masses: None,
            progress: RoundProgress::new(dimensions.sumcheck_rounds()),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            external_address_phases: false,
            #[cfg(all(feature = "metal", target_os = "macos"))]
            initial_phase_pending: false,
        })
    }

    fn address_bits(&self) -> usize {
        self.dimensions.instruction_address_bits()
    }

    /// Records a bound cycle challenge. The output claims' flag masses read
    /// only the claim bytes and the inner factor of
    /// `eq(r_cycle, j) = E_out[j_out] · E_in[j_in]`, which the low half of the
    /// challenges fixes, so under `parallel` and outside a Rayon worker they
    /// start here on a dedicated thread, beside the remaining rounds.
    fn push_cycle_challenge(&mut self, challenge: F) {
        self.cycle_challenges.push(challenge);
        let log_t = self.dimensions.log_t();
        if !cfg!(feature = "parallel") || self.cycle_challenges.len() != log_t - log_t / 2 {
            return;
        }
        #[cfg(feature = "parallel")]
        if rayon::current_thread_index().is_some() {
            // The flag scan uses Rayon. Joining it from a pool worker can
            // block the only thread available to run the scan.
            return;
        }
        let low_point: Vec<F> = self.cycle_challenges.iter().rev().copied().collect();
        let claim_columns = Arc::clone(&self.claim_columns);
        self.early_flag_masses = Builder::new()
            .name("read-raf-flag-masses".to_owned())
            .spawn(move || {
                let _span = tracing::info_span!("InstructionReadRaf::early_flag_masses").entered();
                let e_in = eq_table(&low_point);
                Self::flag_block_masses(&e_in, &claim_columns)
            })
            .ok();
    }

    /// Per `x_out` block of `e_in`, the masses `Σ_{x_in} E_in[x_in] · flag(row)`
    /// of the `num_tables` table flags and then the RAF flag, over the claim
    /// bytes' explicit prefix.
    fn flag_block_masses(e_in: &[F], claim_columns: &ConstantSuffix<u8>) -> Vec<F> {
        let num_tables = LookupTableKind::<RISCV_XLEN>::COUNT;
        let stride = num_tables + 1;
        let prefix_len = claim_columns.prefix_len();
        let in_len = e_in.len();
        let outer_len = prefix_len.div_ceil(in_len);
        if outer_len == 0 {
            return Vec::new();
        }
        let prefix = &claim_columns.representatives()[..prefix_len];
        let mut masses = vec![F::zero(); outer_len * stride];
        let fill_block = |accumulators: &mut Vec<F::SumAccumulator>,
                          (x_out, out_block): (usize, &mut [F])| {
            let start = x_out * in_len;
            let end = (start + in_len).min(prefix_len);
            for (&packed, &w) in prefix[start..end].iter().zip(e_in) {
                if packed & 0x7f != 0 {
                    accumulators[usize::from(packed & 0x7f) - 1].add(w);
                }
                if packed & 0x80 != 0 {
                    accumulators[num_tables].add(w);
                }
            }
            for (dst, acc) in out_block.iter_mut().zip(accumulators.iter_mut()) {
                *dst = std::mem::take(acc).reduce();
            }
        };
        #[cfg(feature = "parallel")]
        masses
            .par_chunks_exact_mut(stride)
            .enumerate()
            .for_each_init(|| vec![F::SumAccumulator::default(); stride], fill_block);
        #[cfg(not(feature = "parallel"))]
        {
            let mut accumulators = vec![F::SumAccumulator::default(); stride];
            for entry in masses.chunks_exact_mut(stride).enumerate() {
                fill_block(&mut accumulators, entry);
            }
        }
        masses
    }

    fn phases(&self) -> usize {
        self.address_bits() / CHUNK_LEN
    }

    fn suffix_len(&self, phase: usize) -> usize {
        self.address_bits() - (phase + 1) * CHUNK_LEN
    }

    fn init_phase(&mut self, phase: usize) -> Result<(), WitnessError> {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if self.external_address_phases {
            return Ok(());
        }
        let sums = self.scan_phase(phase)?;
        self.install_phase(phase, sums);
        Ok(())
    }

    /// The phase's suffix and RAF sums over the trace, condensing the cycle
    /// weights by the previous phase's challenges first.
    fn scan_phase(&mut self, phase: usize) -> Result<PhaseSums<F>, WitnessError> {
        let suffix_len = self.suffix_len(phase);
        let previous = phase
            .checked_sub(1)
            .map(|previous| (previous, self.suffix_len(previous)));
        let scan = PhaseScan::new(
            previous.map(|(previous, shift)| (shift, self.v_tables[previous].as_slice())),
            suffix_len,
            self.address_bits(),
        );
        Ok(match &self.rows {
            ScanRows::Collected { rows, blocks } => scan.run(
                blocks,
                &mut self.range,
                &rows.representatives()[..self.u_evals.len()],
                &mut self.u_evals,
            ),
            ScanRows::Resident { rows, .. } => {
                scan.run_resident(rows, &mut self.range, &mut self.u_evals)?
            }
        })
    }

    fn install_phase(&mut self, phase: usize, sums: PhaseSums<F>) {
        let PhaseSums { raf, suffixes } = sums;
        let suffix_len = self.suffix_len(phase);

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
        let prefix_table = |position: usize| {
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
        };
        self.prefix_tables = (0..prefix_indices.len()).map(prefix_table).collect();

        self.phase_challenges.clear();
    }

    /// The address-round quadratic, evaluated at `c ∈ {0, 2}` with
    /// `s(1) = previous_claim − s(0)` (the engine-checked hint), emitted
    /// through the same `from_evals` constructor as the reference.
    fn address_message(&self, previous_claim: F) -> UnivariatePoly<F> {
        let half = self.raf_left.prefix.evals().len() / 2;
        let mut sums = [F::zero(); 10];
        let mut p0 = vec![PrefixEval::from(F::zero()); self.prefix_checkpoints.len()];
        let mut p2 = vec![PrefixEval::from(F::zero()); self.prefix_checkpoints.len()];
        let mut s0: Vec<SuffixEval<F>> = Vec::new();
        let mut s2: Vec<SuffixEval<F>> = Vec::new();
        for b in 0..half {
            for (&index, table) in self.prefix_indices.iter().zip(&self.prefix_tables) {
                let (lo, ext) = extension_pair(table.evals(), b, half);
                p0[index] = PrefixEval::from(lo);
                p2[index] = PrefixEval::from(ext);
            }
            for (table, suffixes) in &self.suffix_tables {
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
            let (left0, left2) = self.raf_left.message_evals(b, half);
            let (right0, right2) = self.raf_right.message_evals(b, half);
            let (id0, id2) = self.raf_identity.message_evals(b, half);
            sums[2] += left0;
            sums[3] += left2;
            sums[4] += right0;
            sums[5] += right2;
            sums[6] += id0;
            sums[7] += id2;
            if CANONICAL_INSTRUCTION_ADDRESS {
                let (upper0, upper2) = self.raf_upper_all_ones.message_evals(b, half);
                sums[8] += upper0;
                sums[9] += upper2;
            }
        }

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
        let ra_tables = match &cycle.ra {
            CycleRa::Lazy(ra) => ra,
            CycleRa::Streamed(ra) => {
                return self.streamed_cycle_message(cycle, ra, round, previous_claim);
            }
        };
        let factors = 1 + self.dimensions.num_virtual_ra_polys();
        let tail_products = TailFactorProducts::new(ra_tables.tail_values());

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
            .max(ra_tables.prefix_len())
            .div_ceil(2);
        let tail_mass = cycle.gruen.suffix_weight(prefix_pairs)
            * cycle
                .combined_val
                .tail_values()
                .first()
                .copied()
                .unwrap_or(F::zero())
            * ra_tables.tail_values().iter().copied().product::<F>();
        let groups = match (ra_tables, &cycle.combined_val) {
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
            ra_tables.lo_hi_all(row, ra);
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
                            ra_tables.lo_hi_all(row, ra);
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
        let num_tables = LookupTableKind::<RISCV_XLEN>::COUNT;
        let claim_columns = &self.claim_columns;
        let masses = if let Some(job) = self.early_flag_masses.take() {
            match job.join() {
                Ok(masses) => masses,
                Err(payload) => std::panic::resume_unwind(payload),
            }
        } else {
            let e_in = eq_table(&r_cycle[r_cycle.len() / 2..]);
            Self::flag_block_masses(&e_in, claim_columns)
        };
        let e_out = eq_table(&r_cycle[..r_cycle.len() / 2]);
        let mut flags = vec![F::Accumulator::default(); num_tables + 1];
        for (block, e_out) in masses.chunks(num_tables + 1).zip(&e_out) {
            for (flag, mass) in flags.iter_mut().zip(block) {
                if !mass.is_zero() {
                    flag.fmadd(*e_out, *mass);
                }
            }
        }
        let mut lookup_table_flags: Vec<F> = flags.into_iter().map(Accumulator::reduce).collect();
        let mut instruction_raf_flag = lookup_table_flags.pop().unwrap_or_else(F::zero);

        let tail = claim_columns[claim_columns.prefix_len()];
        let tail_mass = EqPolynomial::suffix_sum(&r_cycle, claim_columns.prefix_len());
        if tail & 0x7f != 0 {
            lookup_table_flags[usize::from(tail & 0x7f) - 1] += tail_mass;
        }
        if tail & 0x80 != 0 {
            instruction_raf_flag += tail_mass;
        }

        Self::final_claims(cycle, lookup_table_flags, instruction_raf_flag)
    }
}

impl<F: JoltField> OptimizedInstructionReadRafKernel<F> {
    fn final_claims(
        cycle: &CycleState<F>,
        lookup_table_flags: Vec<F>,
        instruction_raf_flag: F,
    ) -> Result<InstructionReadRafOutputClaims<F>, SumcheckKernelError<F>> {
        let CycleRa::Lazy(ra) = &cycle.ra else {
            return Err(SumcheckKernelError::InvariantViolation {
                reason: "cycle tables streamed after full binding",
            });
        };
        Ok(InstructionReadRafOutputClaims {
            lookup_table_flags,
            instruction_ra: ra.final_values(),
            instruction_raf_flag,
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests;
