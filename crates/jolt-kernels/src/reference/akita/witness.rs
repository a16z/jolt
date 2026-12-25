//! Packed trace assembly for the reference Akita commitment kernel.

#[cfg(feature = "field-inline")]
use crate::field_inline::FieldIncrementColumn;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::optimized::constant_suffix::ConstantSuffix;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::optimized::instruction_read_raf::InstructionCycleRow;
use crate::{KernelError, ProofSession};
use jolt_akita::{no_selected_row, PackedK16Layout, TraceOneHotRows};
#[cfg(all(feature = "metal", target_os = "macos"))]
use jolt_akita::{PackedCycleRowsView, PooledCycleRows};
use jolt_claims::protocols::jolt::geometry::ra::JoltRaPolynomialLayout;
use jolt_claims::protocols::jolt::lattice::strategy::OneHotTraceLayoutPlan;
use jolt_field::JoltField;
use jolt_witness::witnesses::{BytecodePc, LookupIndex, RemappedRamAddress};
use jolt_witness::{
    collect_bundles, JoltWitnessPlane, RandomAccessRows, WitnessBundle, WitnessError,
};
#[cfg(all(feature = "field-inline", feature = "parallel"))]
use rayon::prelude::*;
#[cfg(not(feature = "field-inline"))]
use std::marker::PhantomData;
#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::Weak;
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct OneHotTraceSourceRow {
    lookup_index: LookupIndex,
    bytecode_pc: BytecodePc,
    ram_address: RemappedRamAddress,
}

/// The RAM access of [`OneHotTraceSourceRow`] alone: whether the RAM columns
/// commit row zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, WitnessBundle)]
struct RamAccessRow {
    ram_address: RemappedRamAddress,
}

pub(super) struct AssembledTrace<F: JoltField> {
    pub(super) rows: Arc<OneHotTraceRows>,
    #[cfg(feature = "field-inline")]
    pub(super) increments: FieldIncrementColumn<F>,
    #[cfg(not(feature = "field-inline"))]
    field: PhantomData<F>,
}

#[derive(Clone, Copy)]
enum TraceChunkBits {
    Four,
    Eight,
}

/// Canonical column order: instruction RA, bytecode RA, then RAM RA.
struct OneHotTraceColumns {
    layout: JoltRaPolynomialLayout,
    bits: TraceChunkBits,
}

impl OneHotTraceColumns {
    fn new<F: JoltField>(
        plan: &OneHotTraceLayoutPlan,
        layout: JoltRaPolynomialLayout,
        log_k_chunk: usize,
    ) -> Result<Self, KernelError<F>> {
        if !plan
            .ids()
            .iter()
            .copied()
            .eq(layout.committed_polynomials())
        {
            return Err(KernelError::InvariantViolation {
                reason: "OneHotTrace plan disagrees with the canonical RA layout",
            });
        }
        let bits = match log_k_chunk {
            4 => TraceChunkBits::Four,
            8 => TraceChunkBits::Eight,
            _ => {
                return Err(KernelError::Unsupported {
                    reason: "native one-hot trace chunk width must be 4 or 8 bits",
                })
            }
        };
        if [layout.instruction(), layout.bytecode(), layout.ram()]
            .into_iter()
            .any(|chunks| chunks > 128 / log_k_chunk)
        {
            return Err(KernelError::InvariantViolation {
                reason: "OneHotTrace address decomposition exceeds 128 bits",
            });
        }
        Ok(Self { layout, bits })
    }

    fn len(&self) -> usize {
        self.layout.total()
    }

    fn fill(&self, row: OneHotTraceSourceRow, selected_rows: &mut [u8]) -> bool {
        match self.bits {
            TraceChunkBits::Four => self.fill_with_width::<4>(row, selected_rows),
            TraceChunkBits::Eight => self.fill_with_width::<8>(row, selected_rows),
        }
    }

    fn fill_with_width<const BITS: usize>(
        &self,
        row: OneHotTraceSourceRow,
        selected_rows: &mut [u8],
    ) -> bool {
        let (instruction, rest) = selected_rows.split_at_mut(self.layout.instruction());
        let (bytecode, ram) = rest.split_at_mut(self.layout.bytecode());
        let lookup = row.lookup_index.0;
        if BITS == 4 && instruction.len() == 32 {
            let (high, low) = instruction.split_at_mut(16);
            high.copy_from_slice(&nibbles_msb_first((lookup >> 64) as u64));
            low.copy_from_slice(&nibbles_msb_first(lookup as u64));
        } else {
            let mut value = lookup;
            for column in instruction.iter_mut().rev() {
                *column = (value & ((1 << BITS) - 1)) as u8;
                value >>= BITS;
            }
        }
        for (mut value, columns) in [
            (row.bytecode_pc.0 as u64, bytecode),
            (row.ram_address.0.unwrap_or(0), ram),
        ] {
            for column in columns.iter_mut().rev() {
                *column = (value & ((1 << BITS) - 1)) as u8;
                value = value.checked_shr(BITS as u32).unwrap_or(0);
            }
        }
        row.ram_address.0.is_some()
    }
}

#[inline]
fn nibbles_msb_first(word: u64) -> [u8; 16] {
    let mut spread = u128::from(word);
    spread = (spread | (spread << 32)) & 0x0000_0000_ffff_ffff_0000_0000_ffff_ffff;
    spread = (spread | (spread << 16)) & 0x0000_ffff_0000_ffff_0000_ffff_0000_ffff;
    spread = (spread | (spread << 8)) & 0x00ff_00ff_00ff_00ff_00ff_00ff_00ff_00ff;
    spread = (spread | (spread << 4)) & 0x0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f_0f0f;
    spread.to_be_bytes()
}

/// Extracts rows on every read from the witness plane's compact
/// trace, so no trace-sized row matrix lives from the commitment to the
/// opening. The row trait cannot return extraction errors, so the first error
/// is retained for [`OneHotTraceRows::check_extraction`]. The commitment reads
/// every row of this immutable source, so it observes any error a later read could.
struct ExtractedRows {
    access: RandomAccessRows,
    extraction_error: OnceLock<WitnessError>,
    /// Set by [`attach_committed_trace_cycle_rows`]: the session's packed
    /// per-cycle rows, which carry the three values a selector row is made
    /// of. Reads made after that slice them instead of extracting.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    cycle_rows: OnceLock<Arc<ConstantSuffix<InstructionCycleRow>>>,
}

impl ExtractedRows {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn cycle_row(&self, row: usize) -> Option<OneHotTraceSourceRow> {
        let rows = self.cycle_rows.get()?;
        (row < rows.len()).then(|| {
            let row = &rows[row];
            OneHotTraceSourceRow {
                lookup_index: LookupIndex(row.lookup_index()),
                bytecode_pc: BytecodePc(row.bytecode_pc()),
                ram_address: RemappedRamAddress(row.remapped_ram_address()),
            }
        })
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn source_row(&self, row: usize) -> Option<OneHotTraceSourceRow> {
        self.cycle_row(row).or_else(|| self.window(row))
    }

    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    fn source_row(&self, row: usize) -> Option<OneHotTraceSourceRow> {
        self.window(row)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct CommittedTraceRows(
    #[cfg_attr(feature = "allocative", allocative(skip))] Weak<OneHotTraceRows>,
);

/// Has the committed trace's later reads slice their selector rows from
/// `rows`, the packed per-cycle rows stage 5 collects and stages 6-7 keep,
/// instead of extracting each row from the trace again. `rows` must be the
/// same trace's rows; a length other than the trace's is ignored.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn attach_committed_trace_cycle_rows(
    session: &mut ProofSession,
    rows: &Arc<ConstantSuffix<InstructionCycleRow>>,
) {
    let Some(committed) = session
        .take::<CommittedTraceRows>()
        .and_then(|source| source.0.upgrade())
    else {
        return;
    };
    if let SelectedRows::Extracted(extracted) = &committed.selected_rows {
        if rows.len() == committed.num_rows {
            let _ = extracted.cycle_rows.set(Arc::clone(rows));
        }
    }
}

struct MaterializedRows {
    selected_rows: Vec<u8>,
    ram_active_rows: Vec<u64>,
}

impl MaterializedRows {
    fn fill_rows(&self, num_columns: usize, row_start: usize, selected_rows: &mut [u8]) {
        let start = row_start * num_columns;
        selected_rows.copy_from_slice(&self.selected_rows[start..start + selected_rows.len()]);
    }

    fn ram_active(&self, row: usize) -> bool {
        self.ram_active_rows[row / u64::BITS as usize] & (1u64 << (row % u64::BITS as usize)) != 0
    }
}

impl ExtractedRows {
    fn window<B: WitnessBundle>(&self, row: usize) -> Option<B> {
        self.access
            .window(row)
            .map_err(|error| {
                let _ = self.extraction_error.set(error);
            })
            .ok()
    }
}

enum SelectedRows {
    Extracted(ExtractedRows),
    /// Materialized for witness planes without random access.
    Packed(MaterializedRows),
}

/// Row-major `OneHotTrace` rows in the plan's canonical semantic-column order.
pub(super) struct OneHotTraceRows {
    num_rows: usize,
    columns: OneHotTraceColumns,
    ram_digit_zero_mask: u64,
    selected_rows: SelectedRows,
}

impl OneHotTraceRows {
    fn validate_dimensions<F: JoltField>(
        plan: &OneHotTraceLayoutPlan,
        log_k_chunk: usize,
        log_t: usize,
    ) -> Result<(), KernelError<F>> {
        if !matches!(log_k_chunk, 4 | 8) {
            return Err(KernelError::Unsupported {
                reason: "native one-hot trace chunk width must be 4 or 8 bits",
            });
        }
        let logical_num_vars = log_t
            .checked_add(log_k_chunk)
            .ok_or(KernelError::Unsupported {
                reason: "native one-hot trace dimensions overflow",
            })?;
        if plan.num_vars() != logical_num_vars {
            return Err(KernelError::InvariantViolation {
                reason: "OneHotTrace plan dimensions disagree with the witness dimensions",
            });
        }
        Ok(())
    }

    /// Returns the first extraction error any read has hit.
    pub(super) fn check_extraction(&self) -> Result<(), WitnessError> {
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => {
                rows.extraction_error.get().cloned().map_or(Ok(()), Err)
            }
            SelectedRows::Packed(_) => Ok(()),
        }
    }
}

impl TraceOneHotRows for OneHotTraceRows {
    fn nonzero_prefix_len(&self) -> usize {
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => rows.access.physical_cycles(),
            SelectedRows::Packed(_) => self.num_rows,
        }
    }

    fn num_rows(&self) -> usize {
        self.num_rows
    }

    fn num_columns(&self) -> usize {
        self.columns.len()
    }

    fn fill_row(&self, row: usize, selected_rows: &mut [u8]) {
        self.fill_rows(row, selected_rows);
    }

    fn fill_rows(&self, row_start: usize, selected_rows: &mut [u8]) {
        let num_columns = self.columns.len();
        debug_assert_eq!(selected_rows.len() % num_columns, 0);
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => {
                for (row_offset, selected_rows) in
                    selected_rows.chunks_exact_mut(num_columns).enumerate()
                {
                    match rows.source_row(row_start + row_offset) {
                        Some(row) => {
                            let _ = self.columns.fill(row, selected_rows);
                        }
                        None => selected_rows.fill(no_selected_row()),
                    }
                }
            }
            SelectedRows::Packed(packed) => packed.fill_rows(num_columns, row_start, selected_rows),
        }
    }

    fn fill_rows_with_masks(&self, row_start: usize, selected_rows: &mut [u8], masks: &mut [u64]) {
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => {
                for (offset, (selected, mask)) in selected_rows
                    .chunks_exact_mut(self.columns.len())
                    .zip(masks)
                    .enumerate()
                {
                    let ram_active = if let Some(row) = rows.source_row(row_start + offset) {
                        self.columns.fill(row, selected)
                    } else {
                        selected.fill(no_selected_row());
                        false
                    };
                    *mask = if ram_active {
                        self.ram_digit_zero_mask
                    } else {
                        0
                    };
                }
            }
            SelectedRows::Packed(_) => {
                self.fill_rows(row_start, selected_rows);
                self.fill_committed_digit_zero_masks(row_start, masks);
            }
        }
    }

    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        let ram_active = match &self.selected_rows {
            SelectedRows::Extracted(rows) => rows
                .window::<RamAccessRow>(row)
                .is_some_and(|row| row.ram_address.0.is_some()),
            SelectedRows::Packed(packed) => packed.ram_active(row),
        };
        if ram_active {
            self.ram_digit_zero_mask
        } else {
            0
        }
    }

    fn packed_k16_layout(&self) -> Option<PackedK16Layout> {
        if !matches!(self.selected_rows, SelectedRows::Extracted(_))
            || !matches!(self.columns.bits, TraceChunkBits::Four)
        {
            return None;
        }
        let instruction_cols = self.columns.layout.instruction();
        let bytecode_cols = self.columns.layout.bytecode();
        let ram_cols = self.columns.layout.ram();
        if instruction_cols > 32 || bytecode_cols > 16 || ram_cols > 15 {
            return None;
        }
        let expected_ram_mask = if ram_cols == 0 {
            0
        } else {
            ((1u64 << ram_cols) - 1) << (instruction_cols + bytecode_cols)
        };
        if self.ram_digit_zero_mask != expected_ram_mask {
            return None;
        }
        Some(PackedK16Layout {
            instruction_cols,
            bytecode_cols,
            ram_cols,
        })
    }

    fn fill_packed_k16_planes(
        &self,
        row_start: usize,
        lookup_hi: &mut [u64],
        lookup_lo: &mut [u64],
        bytecode: &mut [u64],
        ram: &mut [u64],
    ) {
        let len = lookup_hi.len();
        let SelectedRows::Extracted(rows) = &self.selected_rows else {
            unreachable!("packed_k16_layout only accepts Extracted rows");
        };
        const RAM_ACTIVE_BIT: u64 = 1u64 << 63;
        const RAM_ADDR_MASK: u64 = (1u64 << 60) - 1;
        let zero_from =
            |start: usize, hi: &mut [u64], lo: &mut [u64], bc: &mut [u64], rm: &mut [u64]| {
                if start < len {
                    hi[start..].fill(0);
                    lo[start..].fill(0);
                    bc[start..].fill(0);
                    rm[start..].fill(0);
                }
            };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(cycle_rows) = rows.cycle_rows.get() {
            let valid = cycle_rows.len().saturating_sub(row_start).min(len);
            let reps = cycle_rows.representatives();
            let encode_ram = |p1: u64| {
                if p1 != 0 {
                    ((p1 - 1) & RAM_ADDR_MASK) | RAM_ACTIVE_BIT
                } else {
                    0
                }
            };
            let rep_n = reps.len().saturating_sub(row_start).min(valid);
            if rep_n > 0 {
                for (row, (((hi, lo), bc), rm)) in reps[row_start..row_start + rep_n].iter().zip(
                    lookup_hi[..rep_n]
                        .iter_mut()
                        .zip(lookup_lo[..rep_n].iter_mut())
                        .zip(bytecode[..rep_n].iter_mut())
                        .zip(ram[..rep_n].iter_mut()),
                ) {
                    *hi = row.lookup_index_hi();
                    *lo = row.lookup_index_lo();
                    *bc = row.bytecode_pc() as u64;
                    *rm = encode_ram(row.ram_address_plus_one());
                }
            }
            if rep_n < valid {
                if let Some(last) = reps.last() {
                    lookup_hi[rep_n..valid].fill(last.lookup_index_hi());
                    lookup_lo[rep_n..valid].fill(last.lookup_index_lo());
                    bytecode[rep_n..valid].fill(last.bytecode_pc() as u64);
                    ram[rep_n..valid].fill(encode_ram(last.ram_address_plus_one()));
                }
            }
            zero_from(valid, lookup_hi, lookup_lo, bytecode, ram);
            return;
        }
        let end = (row_start + len).min(rows.access.cycles());
        let valid = end.saturating_sub(row_start);
        if valid > 0 {
            let res =
                rows.access
                    .for_each_bundle::<OneHotTraceSourceRow>(row_start..end, |c, row| {
                        let i = c - row_start;
                        lookup_hi[i] = (row.lookup_index.0 >> 64) as u64;
                        lookup_lo[i] = row.lookup_index.0 as u64;
                        bytecode[i] = row.bytecode_pc.0 as u64;
                        ram[i] = row
                            .ram_address
                            .0
                            .map_or(0, |a| (a & RAM_ADDR_MASK) | RAM_ACTIVE_BIT);
                    });
            if let Err(error) = res {
                let _ = rows.extraction_error.set(error);
                zero_from(0, lookup_hi, lookup_lo, bytecode, ram);
                return;
            }
        }
        zero_from(valid, lookup_hi, lookup_lo, bytecode, ram);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn packed_cycle_rows(&self) -> Option<PackedCycleRowsView<'_>> {
        let _ = self.packed_k16_layout()?;
        let SelectedRows::Extracted(rows) = &self.selected_rows else {
            return None;
        };
        let cycle_rows = rows.cycle_rows.get()?;
        let reps = cycle_rows.representatives();
        if reps.is_empty() {
            return None;
        }
        let words = InstructionCycleRow::as_u64_words_slice(reps);
        // SAFETY: the only pooled rows that reach `cycle_rows`, through
        // `attach_committed_trace_cycle_rows`, come from `pooled_rows::collect`
        // (optimized/instruction_read_raf.rs). Its drop hook `return_instruction_cycle_rows` and
        // every eviction through `drop_instruction_cycle_rows` call `release_pooled_cycle_rows_pin`
        // before the rows are refilled or freed.
        let pooled = cycle_rows
            .is_pooled()
            .then(|| unsafe { PooledCycleRows::new(words) });
        Some(PackedCycleRowsView {
            words,
            stride_u64: InstructionCycleRow::AKITA_STRIDE_U64,
            lookup_hi_off: InstructionCycleRow::AKITA_LOOKUP_HI_OFF,
            lookup_lo_off: InstructionCycleRow::AKITA_LOOKUP_LO_OFF,
            bytecode_off: InstructionCycleRow::AKITA_BYTECODE_OFF,
            bytecode_mask: InstructionCycleRow::AKITA_BYTECODE_MASK,
            ram_plus_one_off: InstructionCycleRow::AKITA_RAM_PLUS_ONE_OFF,
            num_reps: reps.len(),
            pooled,
        })
    }
}

/// Builds the row-major source for the native `OneHotTrace` commitment in the
/// plan's canonical semantic-column order. Witness planes with random access
/// yield a view that extracts rows on demand; others are materialized once.
#[tracing::instrument(skip_all, name = "assemble_one_hot_trace")]
pub(super) fn assemble_one_hot_trace_rows<F: JoltField>(
    _session: &mut ProofSession,
    witness: &dyn JoltWitnessPlane<F>,
    plan: &OneHotTraceLayoutPlan,
    ra_layout: JoltRaPolynomialLayout,
    log_k_chunk: usize,
    log_t: usize,
) -> Result<AssembledTrace<F>, KernelError<F>> {
    OneHotTraceRows::validate_dimensions::<F>(plan, log_k_chunk, log_t)?;
    let num_rows = 1usize << log_t;
    let num_columns = plan.ids().len();
    let ram_digit_zero_mask = plan
        .ranges()
        .ram
        .clone()
        .fold(0u64, |mask, column| mask | (1u64 << column));
    let columns = OneHotTraceColumns::new(plan, ra_layout, log_k_chunk)?;

    #[cfg(feature = "field-inline")]
    let field_oracle = witness.field_inline().ok_or(KernelError::Unsupported {
        reason: "field-inline trace assembly requires its witness oracle",
    })?;
    #[cfg(feature = "field-inline")]
    let increments = {
        const CHUNK_SIZE: usize = 1 << 14;
        let prefix = field_oracle.rd_increment_prefix_len()?;
        if prefix > num_rows {
            return Err(KernelError::TableSizeMismatch {
                table: "FieldRdInc prefix".to_owned(),
                expected: num_rows,
                got: prefix,
            });
        }
        let mut increments = jolt_utils::unsafe_allocate_zero_vec(prefix);
        #[cfg(feature = "parallel")]
        let chunks = increments.par_chunks_mut(CHUNK_SIZE);
        #[cfg(not(feature = "parallel"))]
        let chunks = increments.chunks_mut(CHUNK_SIZE);
        chunks.enumerate().try_for_each(|(chunk, values)| {
            field_oracle.fill_rd_increments(chunk * CHUNK_SIZE, values)
        })?;
        increments
    };

    let random_access = witness
        .random_access()
        .filter(|access| num_rows <= access.cycles());
    let selected_rows = if let Some(access) = random_access {
        // Increment commitments precede the trace commitment, so retain only
        // their shared column; the one-hot rows stay lazy.
        SelectedRows::Extracted(ExtractedRows {
            access,
            extraction_error: OnceLock::new(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            cycle_rows: OnceLock::new(),
        })
    } else {
        let mut selected_rows = vec![0u8; num_rows * num_columns];
        let mut ram_active_rows = vec![0u64; num_rows.div_ceil(u64::BITS as usize)];
        let rows: Vec<OneHotTraceSourceRow> = collect_bundles(witness, num_rows)?;
        for (row_index, (row, selected_rows)) in rows
            .into_iter()
            .zip(selected_rows.chunks_exact_mut(num_columns))
            .enumerate()
        {
            if columns.fill(row, selected_rows) {
                ram_active_rows[row_index / u64::BITS as usize] |=
                    1u64 << (row_index % u64::BITS as usize);
            }
        }
        SelectedRows::Packed(MaterializedRows {
            selected_rows,
            ram_active_rows,
        })
    };
    let rows = Arc::new(OneHotTraceRows {
        num_rows,
        columns,
        ram_digit_zero_mask,
        selected_rows,
    });
    #[cfg(all(feature = "metal", target_os = "macos"))]
    _session.park(CommittedTraceRows(Arc::downgrade(&rows)));
    Ok(AssembledTrace {
        rows,
        #[cfg(feature = "field-inline")]
        increments: FieldIncrementColumn::from_prefix(increments, num_rows)?,
        #[cfg(not(feature = "field-inline"))]
        field: PhantomData,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    #[cfg(all(feature = "metal", target_os = "macos", not(feature = "field-inline")))]
    #[test]
    fn interleaved_trace_rows_attach_to_their_own_opening() -> Result<(), Box<dyn Error>> {
        use crate::optimized::testing::{ram_fixture, FixtureShape, RamOp};
        use jolt_claims::protocols::jolt::lattice::{OneHotTraceShape, ONE_HOT_TRACE_LAYOUT};
        use jolt_field::Fr;

        let shape = OneHotTraceShape {
            log_t: 2,
            log_k_chunk: 4,
            ra_layout: JoltRaPolynomialLayout::new(32, 1, 1)?,
        };
        let plan = ONE_HOT_TRACE_LAYOUT.plan(&shape)?;
        let fshape = FixtureShape {
            log_t: shape.log_t,
            ram_k: 16,
        };
        let first = ram_fixture(fshape, vec![], vec![RamOp::Read { word: 2 }]);
        let second = ram_fixture(fshape, vec![], vec![RamOp::Read { word: 7 }]);
        let (mut s1, mut s2) = (ProofSession::default(), ProofSession::default());
        let src1 =
            assemble_one_hot_trace_rows::<Fr>(&mut s1, &first, &plan, shape.ra_layout, 4, 2)?.rows;
        let src2 =
            assemble_one_hot_trace_rows::<Fr>(&mut s2, &second, &plan, shape.ra_layout, 4, 2)?.rows;
        let row0 = |s: &OneHotTraceRows| {
            let mut r = vec![0; s.num_columns()];
            s.fill_row(0, &mut r);
            r
        };
        let (r1, r2) = (row0(&src1), row0(&src2));
        assert_ne!(r1, r2);
        let rows = Arc::new(InstructionCycleRow::collect::<Fr>(&first, src1.num_rows())?);
        attach_committed_trace_cycle_rows(&mut s1, &rows);
        assert_eq!((row0(&src1), row0(&src2)), (r1, r2));
        assert!(matches!(&src1.selected_rows, SelectedRows::Extracted(e)
            if e.cycle_rows.get().is_some_and(|a| Arc::ptr_eq(a, &rows))));
        Ok(())
    }

    #[test]
    fn chunk_order_and_ram_presence_match_frozen_encodings() -> Result<(), Box<dyn Error>> {
        let lookup = 0x0123_4567_89ab_cdef_fedc_ba98_7654_3210;
        for (bits, instruction, bytecode, ram, expected) in [
            (
                TraceChunkBits::Four,
                32,
                3,
                4,
                vec![
                    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 15, 14, 13, 12, 11, 10,
                    9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2, 3, 4, 5, 6, 7,
                ],
            ),
            (
                TraceChunkBits::Eight,
                16,
                2,
                2,
                vec![
                    0x01, 0x23, 0x45, 0x67, 0x89, 0xab, 0xcd, 0xef, 0xfe, 0xdc, 0xba, 0x98, 0x76,
                    0x54, 0x32, 0x10, 0x01, 0x23, 0x45, 0x67,
                ],
            ),
        ] {
            let columns = OneHotTraceColumns {
                layout: JoltRaPolynomialLayout::new(instruction, bytecode, ram)?,
                bits,
            };
            let mut output = vec![0xff; columns.len()];
            let mut row = OneHotTraceSourceRow {
                lookup_index: LookupIndex(lookup),
                bytecode_pc: BytecodePc(0x123),
                ram_address: RemappedRamAddress(Some(0x4567)),
            };
            assert!(columns.fill(row, &mut output));
            assert_eq!(output, expected);
            for address in [None, Some(0)] {
                row.ram_address = RemappedRamAddress(address);
                assert_eq!(columns.fill(row, &mut output), address.is_some());
                assert_eq!(
                    &output[..expected.len() - ram],
                    &expected[..expected.len() - ram]
                );
                assert_eq!(&output[expected.len() - ram..], vec![0; ram]);
            }
        }
        Ok(())
    }
}
