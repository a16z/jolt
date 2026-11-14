//! Packed trace assembly for the reference Akita commitment kernel.

mod compact;

use crate::constant_suffix::ConstantSuffix;
#[cfg(feature = "field-inline")]
use crate::field_inline::FieldIncrementColumn;
use crate::instruction_rows::{CommitRows, InstructionCycleRow};
use crate::KernelError;
use jolt_akita::{no_selected_row, TraceOneHotRows};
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
        for (mut value, columns) in [
            (row.lookup_index.0, instruction),
            (row.bytecode_pc.0 as u128, bytecode),
            (row.ram_address.0.unwrap_or(0) as u128, ram),
        ] {
            for column in columns.iter_mut().rev() {
                *column = (value & ((1 << BITS) - 1)) as u8;
                value >>= BITS;
            }
        }
        row.ram_address.0.is_some()
    }
}

/// Projects a prepared immutable row owner when available; otherwise extracts
/// from the witness plane's compact trace. Only the proof carry retains the
/// optional CPU projection, so opening hints do not prolong its lifetime. The row trait cannot return extraction errors, so the first error
/// is retained for [`OneHotTraceRows::check_extraction`]. The commitment reads
/// every row of this immutable source, so it observes any error a later read could.
struct ExtractedRows {
    access: RandomAccessRows,
    // The proof carry owns the allocation. Opening hints must not prolong it.
    prepared: CommitRows,
    extraction_error: OnceLock<WitnessError>,
}

impl ExtractedRows {
    fn one_hot_window(
        &self,
        row: usize,
        prepared: Option<&ConstantSuffix<InstructionCycleRow>>,
    ) -> Option<OneHotTraceSourceRow> {
        if let Some(rows) = prepared {
            let row = &rows[row];
            return Some(OneHotTraceSourceRow {
                lookup_index: LookupIndex(row.lookup_index()),
                bytecode_pc: BytecodePc(row.bytecode_pc()),
                ram_address: RemappedRamAddress(row.remapped_ram_address()),
            });
        }
        self.window(row)
    }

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
    Packed {
        selected_rows: Vec<u8>,
        ram_active_rows: Vec<u64>,
    },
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
            SelectedRows::Packed { .. } => Ok(()),
        }
    }
}

impl TraceOneHotRows for OneHotTraceRows {
    fn compact_k16_source(&self) -> Option<Box<dyn jolt_akita::CompactTraceRows>> {
        if !matches!(self.columns.bits, TraceChunkBits::Four) {
            return None;
        }
        let groups = [
            self.columns.layout.instruction(),
            self.columns.layout.bytecode(),
            self.columns.layout.ram(),
        ];
        if groups[0] > 32 || groups[1] > 14 || groups[2] > 16 {
            return None;
        }
        let SelectedRows::Extracted(source) = &self.selected_rows else {
            return None;
        };
        let prefix = source.access.physical_cycles();
        if let Some(rows) = source.prepared.get() {
            return Some(Box::new(compact::PreparedCompactRows {
                rows,
                prefix,
                groups,
            }));
        }
        // Rows still being collected: the same compact rows straight from the
        // witness, so a commitment that started early packs one source kind.
        #[cfg(feature = "metal")]
        if source.prepared.is_pending() {
            return Some(Box::new(compact::WitnessCompactRows {
                access: source.access.clone(),
                prefix,
                groups,
            }));
        }
        None
    }

    fn nonzero_prefix_len(&self) -> usize {
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => rows.access.physical_cycles(),
            SelectedRows::Packed { .. } => self.num_rows,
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
                let prepared = rows.prepared.get();
                for (row_offset, selected_rows) in
                    selected_rows.chunks_exact_mut(num_columns).enumerate()
                {
                    match rows.one_hot_window(row_start + row_offset, prepared.as_deref()) {
                        Some(row) => {
                            let _ = self.columns.fill(row, selected_rows);
                        }
                        None => selected_rows.fill(no_selected_row()),
                    }
                }
            }
            SelectedRows::Packed {
                selected_rows: packed,
                ..
            } => {
                let start = row_start * num_columns;
                selected_rows.copy_from_slice(&packed[start..start + selected_rows.len()]);
            }
        }
    }

    fn fill_rows_with_masks(&self, row_start: usize, selected_rows: &mut [u8], masks: &mut [u64]) {
        match &self.selected_rows {
            SelectedRows::Extracted(rows) => {
                let prepared = rows.prepared.get();
                for (offset, (selected, mask)) in selected_rows
                    .chunks_exact_mut(self.columns.len())
                    .zip(masks)
                    .enumerate()
                {
                    let ram_active = if let Some(row) =
                        rows.one_hot_window(row_start + offset, prepared.as_deref())
                    {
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
            SelectedRows::Packed { .. } => {
                self.fill_rows(row_start, selected_rows);
                self.fill_committed_digit_zero_masks(row_start, masks);
            }
        }
    }

    fn committed_digit_zero_mask(&self, row: usize) -> u64 {
        let ram_active = match &self.selected_rows {
            SelectedRows::Extracted(rows) => match rows.prepared.get() {
                Some(prepared) => prepared[row].remapped_ram_address().is_some(),
                None => rows
                    .window::<RamAccessRow>(row)
                    .is_some_and(|row| row.ram_address.0.is_some()),
            },
            SelectedRows::Packed {
                ram_active_rows, ..
            } => {
                ram_active_rows[row / u64::BITS as usize] & (1u64 << (row % u64::BITS as usize))
                    != 0
            }
        };
        if ram_active {
            self.ram_digit_zero_mask
        } else {
            0
        }
    }
}

/// Builds the row-major source for the native `OneHotTrace` commitment in the
/// plan's canonical semantic-column order. Witness planes with random access
/// yield a view that extracts rows on demand; others are materialized once.
#[tracing::instrument(skip_all, name = "assemble_one_hot_trace")]
pub(super) fn assemble_one_hot_trace_rows<F: JoltField>(
    witness: &dyn JoltWitnessPlane<F>,
    prepared: CommitRows,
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
            prepared,
            extraction_error: OnceLock::new(),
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
        SelectedRows::Packed {
            selected_rows,
            ram_active_rows,
        }
    };
    Ok(AssembledTrace {
        rows: Arc::new(OneHotTraceRows {
            num_rows,
            columns,
            ram_digit_zero_mask,
            selected_rows,
        }),
        #[cfg(feature = "field-inline")]
        increments: FieldIncrementColumn::from_prefix(increments, num_rows)?,
        #[cfg(not(feature = "field-inline"))]
        field: PhantomData,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use jolt_field::Fr;
    use jolt_witness::{testing::with_sample_backend, RowSource};
    use std::error::Error;
    use std::sync::Weak;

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
        with_sample_backend(|backend| -> Result<(), Box<dyn Error>> {
            let access = backend
                .random_access()
                .ok_or("sample backend has no random access")?;
            let cycles = access.cycles();
            let physical = access.physical_cycles();
            let cached = Arc::new(InstructionCycleRow::collect::<Fr>(backend, cycles)?);
            let mut provider = OneHotTraceRows {
                num_rows: cycles,
                columns: OneHotTraceColumns {
                    layout: JoltRaPolynomialLayout::new(32, 3, 4)?,
                    bits: TraceChunkBits::Four,
                },
                ram_digit_zero_mask: 15 << 35,
                selected_rows: SelectedRows::Extracted(ExtractedRows {
                    access,
                    prepared: CommitRows::Ready(Weak::new()),
                    extraction_error: OnceLock::new(),
                }),
            };
            let mut expected = vec![0; cycles * provider.num_columns()];
            let mut expected_masks = vec![0; cycles];
            provider.fill_rows_with_masks(0, &mut expected, &mut expected_masks);
            if let SelectedRows::Extracted(rows) = &mut provider.selected_rows {
                rows.prepared = CommitRows::Ready(Arc::downgrade(&cached));
            }
            let weak = Arc::downgrade(&cached);
            {
                let mut actual = vec![0; expected.len()];
                let mut masks = vec![0; cycles];
                provider.fill_rows_with_masks(0, &mut actual, &mut masks);
                assert_eq!(actual, expected);
                assert_eq!(masks, expected_masks);
                assert_eq!(provider.nonzero_prefix_len(), physical);
                let compact = provider
                    .compact_k16_source()
                    .ok_or("missing compact source")?;
                assert_eq!(compact.column_groups(), [32, 3, 4]);
                let mut packed = vec![[0; 4]; physical];
                compact.fill_rows(0, &mut packed)?;
                assert!(compact.fill_rows(physical, &mut [[0; 4]]).is_err());
                for (row, words) in packed.iter().enumerate() {
                    let semantic = OneHotTraceSourceRow {
                        lookup_index: LookupIndex(
                            u128::from(words[0]) | (u128::from(words[1]) << 64),
                        ),
                        bytecode_pc: BytecodePc((words[2] & ((1u64 << 56) - 1)) as usize),
                        ram_address: RemappedRamAddress(words[3].checked_sub(1)),
                    };
                    let start = row * provider.num_columns();
                    let mut selected = vec![0; provider.num_columns()];
                    let active = provider.columns.fill(semantic, &mut selected);
                    assert_eq!(selected, expected[start..start + selected.len()]);
                    assert_eq!(active, expected_masks[row] != 0);
                }
                for (row, &mask) in expected_masks.iter().enumerate() {
                    assert_eq!(provider.committed_digit_zero_mask(row), mask);
                }
            }
            drop(cached);
            assert!(weak.upgrade().is_none());
            assert!(provider.compact_k16_source().is_none());
            let mut fallback = vec![0; expected.len()];
            let mut fallback_masks = vec![0; cycles];
            provider.fill_rows_with_masks(0, &mut fallback, &mut fallback_masks);
            assert_eq!(fallback, expected);
            assert_eq!(fallback_masks, expected_masks);
            provider.check_extraction()?;
            Ok(())
        })?;
        Ok(())
    }
}
