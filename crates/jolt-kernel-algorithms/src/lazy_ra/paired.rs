//! Sums of adjacent lazy branches keyed by both branch rows' index digits.
//!
//! Pair `p` covers branches `2p` and `2p + 1` of a lazy branch set over a
//! 16-address base table. Its entry `p * 289 + lo * 17 + hi` holds
//! `T[2p][lo] + T[2p + 1][hi]`, where digit 16 stands for a cold row whose
//! branch contributes zero. One lookup replaces two branch gathers; field
//! addition is exact, so every bound value is unchanged.
//!
//! The visits sum each column's two to four lookups with plain field
//! additions: a deferred `F::Accumulator` reduction costs more than it saves
//! at that length, and the round messages call these visits every row.

use std::ops::Range;

use crate::TableError;

use jolt_field::JoltField;

use super::ChunkIndexSource;

/// Base-table addresses a paired digit selects; digit `PAIR_ADDRESSES` is cold.
pub(super) const PAIR_ADDRESSES: usize = 16;
const RADIX: usize = PAIR_ADDRESSES + 1;
const STATES: usize = RADIX * RADIX;
/// Building the tables must cost at most one entry per this many live rows.
const MIN_ROWS_PER_CACHED_VALUE: usize = 16;

/// Choose a source-specific gather for cached adjacent-branch sums.
pub trait PairedGather<S: ChunkIndexSource> {
    /// Visit each cached column sum once for the given consecutive cycles.
    fn visit<F: JoltField, const BRANCHES: usize>(
        row: PairedRow<'_, F, S, BRANCHES>,
        visit: impl FnMut(usize, F),
    );
}

pub(crate) struct IndexedPairedGather;

impl<S: ChunkIndexSource> PairedGather<S> for IndexedPairedGather {
    #[inline]
    #[expect(
        clippy::expect_used,
        reason = "the caller admits the cached rows and columns"
    )]
    fn visit<F: JoltField, const BRANCHES: usize>(
        row: PairedRow<'_, F, S, BRANCHES>,
        visit: impl FnMut(usize, F),
    ) {
        row.visit_indexed(0..row.columns(), visit)
            .expect("admitted indexed paired gather");
    }
}

pub(super) struct PairedBranchTables<F> {
    tables: Vec<Vec<F>>,
}

impl<F: JoltField> PairedBranchTables<F> {
    /// Entries per column for a set of `branches` lazy branches.
    pub(crate) const fn entries(branches: usize) -> usize {
        branches / 2 * STATES
    }

    /// `tables[c]` holds an even number of 16-address branch blocks.
    pub(crate) fn new(tables: &[Vec<F>]) -> Self {
        let tables = tables
            .iter()
            .map(|table| {
                let mut paired = Vec::with_capacity(Self::entries(table.len() / PAIR_ADDRESSES));
                for branches in table.as_chunks::<{ 2 * PAIR_ADDRESSES }>().0 {
                    let (low, high) = branches.split_at(PAIR_ADDRESSES);
                    for lo in low.iter().copied().chain([F::zero()]) {
                        for hi in high.iter().copied().chain([F::zero()]) {
                            paired.push(lo + hi);
                        }
                    }
                }
                paired
            })
            .collect();
        Self { tables }
    }

    fn columns(&self) -> usize {
        self.tables.len()
    }
}

/// A row of cached adjacent-branch sums tied to the family's admitted source.
pub struct PairedRow<'a, F, S, const BRANCHES: usize> {
    tables: &'a PairedBranchTables<F>,
    source: &'a S,
    start: usize,
}

impl<'a, F: JoltField, S: ChunkIndexSource, const BRANCHES: usize> PairedRow<'a, F, S, BRANCHES> {
    /// The materializer or pair gather has admitted this source, width, and row.
    pub(super) fn new(tables: &'a PairedBranchTables<F>, source: &'a S, start: usize) -> Self {
        Self {
            tables,
            source,
            start,
        }
    }

    /// Number of cached columns available to a source's gather callback.
    #[inline]
    pub fn columns(&self) -> usize {
        self.tables.columns()
    }

    /// The stable source and first cycle of the row for decoding packed digits.
    #[inline]
    pub fn source_and_start(&self) -> (&'a S, usize) {
        (self.source, self.start)
    }

    /// Sum the cached branch pairs for each selected column using its admitted indices.
    #[inline]
    pub fn visit_indexed(
        &self,
        columns: Range<usize>,
        mut visit: impl FnMut(usize, F),
    ) -> Result<(), TableError> {
        let tables = self
            .tables
            .tables
            .get(columns.clone())
            .ok_or(TableError::ColumnCount)?;
        for (column, table) in columns.zip(tables) {
            let sum = (0..BRANCHES / 2)
                .map(|pair| {
                    let lo = self
                        .source
                        .index(column, self.start + 2 * pair)
                        .unwrap_or(PAIR_ADDRESSES);
                    let hi = self
                        .source
                        .index(column, self.start + 2 * pair + 1)
                        .unwrap_or(PAIR_ADDRESSES);
                    table[pair * STATES + lo * RADIX + hi]
                })
                .sum();
            visit(column, sum);
        }
        Ok(())
    }

    /// Columns `0..columns` read consecutive 4-bit digits of each branch
    /// row's packed index, column `columns - 1` in the lowest digit.
    /// `packed(branch)` is that row's index with any lower digits shifted out;
    /// `columns` is at most 32, so every digit lies inside the `u128`.
    #[inline]
    pub fn visit_four_bit(
        &self,
        columns: usize,
        packed: impl Fn(usize) -> u128,
        mut visit: impl FnMut(usize, F),
    ) -> Result<(), TableError> {
        if columns > u128::BITS as usize / 4 || columns > self.columns() {
            return Err(TableError::ColumnCount);
        }
        const DIGITS_PER_LIMB: usize = u64::BITS as usize / 4;
        // Four-bit digits never cross a 64-bit limb boundary.
        for limb in 0..columns.div_ceil(DIGITS_PER_LIMB) {
            let end = columns - limb * DIGITS_PER_LIMB;
            let start = end.saturating_sub(DIGITS_PER_LIMB);
            let mut indices = [0u64; BRANCHES];
            for (branch, index) in indices.iter_mut().enumerate() {
                *index = (packed(branch) >> (limb * u64::BITS as usize)) as u64;
            }
            for column in (start..end).rev() {
                let table = &self.tables.tables[column];
                let sum = indices
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .enumerate()
                    .map(|(pair, indices)| {
                        let lo = (indices[0] & 15) as usize;
                        let hi = (indices[1] & 15) as usize;
                        let value = table[pair * STATES + lo * RADIX + hi];
                        indices[0] >>= 4;
                        indices[1] >>= 4;
                        value
                    })
                    .sum();
                visit(column, sum);
            }
        }
        Ok(())
    }
}

/// `(lo, hi)` row pairs of a single-factor lazy set at branch width four or
/// eight, read through adjacent-branch sum tables.
pub struct PairedLoHi<'a, F: JoltField, S> {
    source: &'a S,
    width: PairWidth,
    rows: usize,
    tables: PairedBranchTables<F>,
}

#[derive(Clone, Copy)]
enum PairWidth {
    Four,
    Eight,
}

impl<'a, F: JoltField, S: ChunkIndexSource + PairedGather<S>> PairedLoHi<'a, F, S> {
    /// `tables` are leading columns of a single-factor lazy set at `width`
    /// branches over `source`.
    pub(super) fn new(tables: &[Vec<F>], width: usize, source: &'a S) -> Option<Self> {
        let pair_width = match width {
            4 => PairWidth::Four,
            8 => PairWidth::Eight,
            _ => return None,
        };
        if tables
            .iter()
            .any(|table| table.len() != width * PAIR_ADDRESSES)
            || PairedBranchTables::<F>::entries(width)
                > source.constant_suffix_start() / MIN_ROWS_PER_CACHED_VALUE
        {
            return None;
        }
        Some(Self {
            source,
            width: pair_width,
            rows: source.cycles() / (2 * width),
            tables: PairedBranchTables::new(tables),
        })
    }

    /// Fill one pair per cached column, leaving extra output slots untouched.
    #[inline]
    pub fn gather(&self, row: usize, out: &mut [(F, F)]) -> Result<(), TableError> {
        if row >= self.rows {
            return Err(TableError::PairOutOfRange {
                row,
                pairs: self.rows,
            });
        }
        if out.len() < self.tables.columns() {
            return Err(TableError::RowShape);
        }
        match self.width {
            PairWidth::Four => self.gather_width::<4>(row, out),
            PairWidth::Eight => self.gather_width::<8>(row, out),
        }
        Ok(())
    }

    #[inline(always)]
    fn gather_width<const WIDTH: usize>(&self, row: usize, out: &mut [(F, F)]) {
        for side in 0..2 {
            S::visit::<F, WIDTH>(
                PairedRow::new(&self.tables, self.source, (2 * row + side) * WIDTH),
                |column, value| {
                    if side == 0 {
                        out[column].0 = value;
                    } else {
                        out[column].1 = value;
                    }
                },
            );
        }
    }
}
