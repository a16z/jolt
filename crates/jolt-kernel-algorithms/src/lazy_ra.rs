//! Lazily bound one-hot selectors over a per-cycle index source.
//!
//! Each selector value starts as one scale-table lookup per cycle. Binding
//! pre-scales one table block per branch, keeping single-factor gathers to
//! one lookup and addition per branch. When the next doubling would cost
//! more than storing the bound evaluations, the bind materializes them.
//! A constant suffix needs one tail value per selector regardless of length.

#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{bind_prefix_in_place, bind_prefix_rows_in_place, BindingOrder, Polynomial};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::alloc::Layout;
use std::sync::OnceLock;
use thiserror::Error;

use crate::TableError;

#[cfg(test)]
mod branch_tests;
mod paired;

use paired::{IndexedPairedGather, PairedBranchTables, PAIR_ADDRESSES};
pub use paired::{PairedGather, PairedLoHi, PairedRow};

/// The default widest lazy branch set. A fourth bind stores up to `T/16` rows.
pub const DEFAULT_MAX_WIDTH: usize = 8;

/// Stable table indices for one-hot columns.
///
/// The column count, cycle count, suffix boundary, and indices must stay
/// stable while [`LazyFoldedRa`] holds the source. Construction checks
/// dimensions and index ranges but trusts the source's stability.
pub trait ChunkIndexSource: Send + Sync + 'static {
    /// Number of columns, unchanged throughout the source's lifetime.
    fn num_columns(&self) -> usize;

    /// Unbound cycle count, unchanged throughout the source's lifetime.
    fn cycles(&self) -> usize;

    /// All columns promise a constant index on this suffix, within `0..=cycles()`.
    /// The default retains the full table for sources without this guarantee.
    /// Construction checks the boundary but trusts the constant-index promise.
    fn constant_suffix_start(&self) -> usize {
        self.cycles()
    }

    /// Table index for column `i` at unbound cycle `j`, or `None` for zero.
    ///
    /// Calls made by a valid bound-column sequence have `i < num_columns()` and
    /// `j < cycles()`. The returned index must remain unchanged on repeated calls.
    fn index(&self, i: usize, j: usize) -> Option<usize>;

    /// Minimum table length required for each column's address digit.
    /// Sources with a fixed digit width can check table capacity without a trace scan.
    fn minimum_table_len(&self) -> Option<usize> {
        None
    }

    /// Optional exclusive bound on every index of column `i`.
    ///
    /// `Some(bound)` promises every returned `Some(index)` has `index < bound`.
    /// Construction trusts this promise without scanning; a false promise can
    /// cause reads to panic or access an entry of another branch table.
    fn index_bound(&self, _i: usize) -> Option<usize> {
        None
    }

    /// Visit `(column, lo, hi)` once for each of the first `columns` columns,
    /// in unspecified order. The default implementation visits in ascending
    /// order. The two sides use bound rows `2 * row` and `2 * row + 1`, with
    /// branch `b` of each bound row at cycle `bound_row * width + b`.
    /// For width one or two, encode each side's branch indices in radix
    /// `radix`, least significant branch first. Each hot index must be
    /// below `radix - 1`, the digit reserved for `None`.
    /// The source rows and columns must be in range, the radix must be
    /// positive, and each side's encoding must fit in `usize`.
    fn for_each_category_pair(
        &self,
        width: usize,
        row: usize,
        radix: usize,
        columns: usize,
        mut visit: impl FnMut(usize, usize, usize),
    ) where
        Self: Sized,
    {
        debug_assert!(width == 1 || width == 2);
        for column in 0..columns {
            let mut states = [0; 2];
            for (branch, weight) in [1, radix].into_iter().take(width).enumerate() {
                for (side, state) in states.iter_mut().enumerate() {
                    *state += weight
                        * self
                            .index(column, (2 * row + side) * width + branch)
                            .unwrap_or(radix - 1);
                }
            }
            visit(column, states[0], states[1]);
        }
    }

    /// Write the scalar gather for bound row `row` into `out[column][output_row]`.
    /// For each branch `b` in `0..width`, read `index(column, row * width + b)`.
    /// Add `tables[column][b * stride + index]` for each `Some(index)`. A
    /// `None` contributes zero.
    ///
    /// The tables and output slices correspond to the same leading source
    /// columns, in order. `output_row` indexes those slices locally and may
    /// differ from the bound row `row`.
    ///
    /// `width` must be positive. Each table consists of `width` consecutive
    /// branches with the same stride, which may vary across columns. The
    /// selected source cycles and `output_row` must be in range, and every
    /// selected index must be below its column's stride.
    fn gather_values<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [&mut [F]],
        output_row: usize,
    ) -> Result<(), LazyRaError>
    where
        Self: Sized,
    {
        if tables.len() != out.len() || out.iter().any(|column| output_row >= column.len()) {
            return Err(TableError::RowShape.into());
        }
        check_gather(self, tables, width, row, 1)?;
        gather_values(self, tables, width, row, out, output_row);
        Ok(())
    }

    /// Write one pair per table, in source column order. Each pair contains
    /// the scalar gathers from [`Self::gather_values`] at bound rows `2 * row`
    /// and `2 * row + 1`, respectively.
    ///
    /// `tables` and `out` must have the same length and correspond to the
    /// first `tables.len()` source columns.
    /// The same positive width, branch strides, and source cycle and index
    /// bounds apply to both gathers.
    fn gather_pairs<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) -> Result<(), LazyRaError>
    where
        Self: Sized,
    {
        if tables.len() != out.len() {
            return Err(TableError::RowShape.into());
        }
        check_gather(self, tables, width, row, 2)?;
        gather_pairs(self, tables, width, row, out);
        Ok(())
    }

    /// Use the source's packed representation for a validated scalar gather.
    /// Return `false` to let [`Self::gather_values`] use the indexed fallback.
    fn gather_packed_values<F: JoltField>(
        &self,
        _row: GatherRow<'_, F, (&mut [&mut [F]], usize)>,
    ) -> bool {
        false
    }

    /// Use the source's packed representation for a validated pair gather.
    /// Return `false` to let [`Self::gather_pairs`] use the indexed fallback.
    fn gather_packed_pairs<F: JoltField>(&self, _row: GatherRow<'_, F, &mut [(F, F)]>) -> bool {
        false
    }
}

/// Admitted branch dimensions and output for a source-specific gather.
pub struct GatherRow<'a, F, O> {
    tables: &'a [Vec<F>],
    width: usize,
    row: usize,
    out: O,
}

impl<'a, F, O> GatherRow<'a, F, O> {
    /// Destructure the admitted request to run a packed gather.
    #[inline]
    pub fn into_parts(self) -> (&'a [Vec<F>], usize, usize, O) {
        (self.tables, self.width, self.row, self.out)
    }
}

fn check_gather<F, S: ChunkIndexSource>(
    source: &S,
    tables: &[Vec<F>],
    width: usize,
    row: usize,
    rows_per_gather: usize,
) -> Result<(), LazyRaError> {
    if width == 0 {
        return Err(TableError::BranchWidth.into());
    }
    if tables.len() > source.num_columns() {
        return Err(TableError::ColumnCount.into());
    }
    let rows = source.cycles() / width / rows_per_gather;
    if row >= rows {
        return Err(LazyRaError::RowOutOfRange { row, rows });
    }
    let span = rows_per_gather
        .checked_mul(width)
        .ok_or(TableError::Capacity)?;
    let first = row.checked_mul(span).ok_or(TableError::Capacity)?;
    let end = first.checked_add(span).ok_or(TableError::Capacity)?;
    for (column, table) in tables.iter().enumerate() {
        if !table.len().is_multiple_of(width) {
            return Err(TableError::RowShape.into());
        }
        let len = table.len() / width;
        for cycle in first..end {
            if let Some(index) = source.index(column, cycle).filter(|&index| index >= len) {
                return Err(LazyRaError::IndexOutOfRange {
                    column,
                    cycle,
                    index,
                    len,
                });
            }
        }
    }
    Ok(())
}

/// Check whether a packed gather can use one stride for every column.
pub fn can_gather_packed<F>(tables: &[Vec<F>], width: usize, stride: usize) -> bool {
    width == 1
        || width
            .checked_mul(stride)
            .is_some_and(|len| tables.iter().all(|table| table.len() == len))
}

/// Gather the requested columns independently when their base table strides differ.
fn gather_values<F: JoltField, S: ChunkIndexSource>(
    source: &S,
    tables: &[Vec<F>],
    width: usize,
    row: usize,
    out: &mut [&mut [F]],
    output_row: usize,
) {
    if source.gather_packed_values(GatherRow {
        tables,
        width,
        row,
        out: (&mut *out, output_row),
    }) {
        return;
    }
    assert_eq!(out.len(), tables.len());
    for (i, (column, table)) in out.iter_mut().zip(tables).enumerate() {
        let stride = table.len() / width;
        let mut sum = F::Accumulator::default();
        for branch in 0..width {
            if let Some(index) = source.index(i, row * width + branch) {
                sum.add(table[branch * stride + index]);
            }
        }
        column[output_row] = sum.reduce();
    }
}

/// Gather both rows of a pair when the packed layout does not apply.
fn gather_pairs<F: JoltField, S: ChunkIndexSource>(
    source: &S,
    tables: &[Vec<F>],
    width: usize,
    row: usize,
    out: &mut [(F, F)],
) {
    if source.gather_packed_pairs(GatherRow {
        tables,
        width,
        row,
        out: &mut *out,
    }) {
        return;
    }
    assert_eq!(out.len(), tables.len());
    for (i, (out, table)) in out.iter_mut().zip(tables).enumerate() {
        *out = (
            gather(table, width, source, i, 2 * row),
            gather(table, width, source, i, 2 * row + 1),
        );
    }
}

/// How [`LazyFoldedRa::bind`] proceeds from `width` branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub enum LazyBind {
    /// Double the branch tables and stay lazy.
    Double,
    /// Double the branch tables, then materialize at twice the width.
    DoubleThenMaterialize,
    /// Materialize at the current width, binding each gathered pair. Doubling
    /// would match or exceed the dense element count or exceed a vector's size limit.
    FusedMaterialize,
}

impl LazyBind {
    /// The step for branch tables of `table_lens` entries, in polynomial
    /// order with `factors` tables per polynomial (only each polynomial's
    /// first table doubles), over `cycles` cycles at `width` of at most
    /// `max_width` branches. Both projected element counts saturate at
    /// `usize::MAX`.
    pub fn new<F: JoltField>(
        width: usize,
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Self, TableError> {
        Self::check_geometry(width, max_width, factors, cycles, table_lens.len())?;
        if width >= cycles {
            return Err(TableError::CycleDomain);
        }
        Ok(Self::plan::<F>(
            width, max_width, factors, cycles, table_lens,
        ))
    }

    /// Plan the first bind that must materialize a family from base table lengths.
    /// A one-cycle family has no materializing bind.
    pub fn materialization<F: JoltField>(
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize> + Clone,
    ) -> Result<Option<(usize, Self)>, TableError> {
        Self::check_geometry(1, max_width, factors, cycles, table_lens.len())?;
        let mut width = 1;
        while width < cycles {
            let lengths = table_lens.clone().enumerate().map(|(column, len)| {
                if column.is_multiple_of(factors) {
                    len.saturating_mul(width)
                } else {
                    len
                }
            });
            let step = Self::plan::<F>(width, max_width, factors, cycles, lengths);
            if step != Self::Double {
                return Ok(Some((width, step)));
            }
            width *= 2;
        }
        Ok(None)
    }

    fn check_geometry(
        width: usize,
        max_width: usize,
        factors: usize,
        cycles: usize,
        columns: usize,
    ) -> Result<(), TableError> {
        if !width.is_power_of_two()
            || !max_width.is_power_of_two()
            || width > max_width
            || max_width.checked_mul(2).is_none()
        {
            return Err(TableError::BranchWidth);
        }
        if !cycles.is_power_of_two() {
            return Err(TableError::CycleDomain);
        }
        if factors == 0 || !columns.is_multiple_of(factors) {
            return Err(TableError::FactorCount);
        }
        Ok(())
    }

    fn plan<F: JoltField>(
        width: usize,
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Self {
        let dense_elements = (cycles / (2 * width)).saturating_mul(table_lens.len() / factors);
        if dense_elements == 0 {
            return Self::FusedMaterialize;
        }
        let mut branch_elements = 0usize;
        for (column, len) in table_lens.enumerate() {
            let entries = if column.is_multiple_of(factors) {
                let Some(doubled) = len.checked_mul(2) else {
                    return Self::FusedMaterialize;
                };
                if Layout::array::<F>(doubled).is_err() {
                    return Self::FusedMaterialize;
                }
                doubled
            } else {
                len
            };
            branch_elements = branch_elements.saturating_add(entries);
            if branch_elements >= dense_elements {
                return Self::FusedMaterialize;
            }
        }
        if width < max_width {
            Self::Double
        } else {
            Self::DoubleThenMaterialize
        }
    }
}

/// Failure to construct, read, scale, or bind lazily bound one-hot columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LazyRaError {
    /// Materialization has released the lazy tables and index source.
    #[error("lazy branch tables are no longer available")]
    BranchesReleased,
    /// A branch request named a column outside the family.
    #[error("column {column} is out of range for {columns} columns")]
    ColumnOutOfRange {
        /// Requested base-table column.
        column: usize,
        /// Number of columns in the family.
        columns: usize,
    },
    /// A branch request named an offset outside the selected column.
    #[error("branch {branch} is out of range for {branches} branches")]
    BranchOutOfRange {
        /// Requested branch within the column.
        branch: usize,
        /// Number of retained branches for this column.
        branches: usize,
    },
    /// Invalid dimensions or lifecycle state shared with other kernel tables.
    #[error(transparent)]
    Table(#[from] TableError),
    /// The table count differs from the source's column count.
    #[error("{tables} tables supplied for {columns} columns")]
    TableCount {
        /// Number of supplied tables.
        tables: usize,
        /// Number of columns reported by the source.
        columns: usize,
    },
    /// The source reports zero columns.
    #[error("at least one column is required")]
    NoColumns,
    /// The unbound cycle count is zero or is not a power of two.
    #[error("cycle count {cycles} is not a power of two")]
    CyclesNotPowerOfTwo {
        /// Number of cycles reported by the source.
        cycles: usize,
    },
    /// The promised constant suffix starts beyond the cycle domain.
    #[error("constant suffix starts at {start} beyond cycle count {cycles}")]
    SuffixStartOutOfRange {
        /// First row of the promised constant suffix.
        start: usize,
        /// Length of the unbound cycle domain.
        cycles: usize,
    },
    /// A promised exclusive index bound exceeds its table's length.
    #[error("column {column} index bound {bound} exceeds table length {len}")]
    IndexBoundExceedsTable {
        /// Column with the invalid bound.
        column: usize,
        /// Promised exclusive upper bound.
        bound: usize,
        /// Length of the column's table.
        len: usize,
    },
    /// The least failing cycle of a scanned column names an invalid table index.
    #[error(
        "column {column}, cycle {cycle}: index {index} is out of range for table length {len}"
    )]
    IndexOutOfRange {
        /// Column with the invalid index.
        column: usize,
        /// First cycle in that column with an invalid index.
        cycle: usize,
        /// Index reported for that cycle.
        index: usize,
        /// Length of the column's table.
        len: usize,
    },
    /// The materialized prefix needs a vector whose layout cannot be represented.
    #[error("cannot store {rows} rows with {columns} entries per row in one vector")]
    MaterializationTooLarge {
        /// Stored rows after the materializing bind.
        rows: usize,
        /// Entries per row in that vector.
        columns: usize,
    },
    /// Final values, the constant tail, or full-domain polynomial descriptors
    /// exceed a vector's size limit.
    #[error(
        "cannot store final values, the tail, or polynomial descriptors for {columns} columns"
    )]
    ColumnStorageTooLarge {
        /// Number of polynomials in the family.
        columns: usize,
    },
    /// A request named a polynomial outside the family.
    #[error("polynomial {polynomial} is out of range for {polynomials} polynomials")]
    PolynomialOutOfRange {
        /// Requested polynomial index.
        polynomial: usize,
        /// Number of polynomials in the family.
        polynomials: usize,
    },
    /// A read requested a row outside its scalar or pair domain.
    #[error("row {row} is out of range for {rows} rows")]
    RowOutOfRange {
        /// Requested scalar or pair row.
        row: usize,
        /// Number of scalar or pair rows in the current domain.
        rows: usize,
    },
    /// The table and round driver disagree on the bound domain length.
    #[error("expected {expected} rows in the bound domain, got {actual}")]
    DomainLengthMismatch {
        /// Number of rows required by the round driver.
        expected: usize,
        /// Number of rows in the bound table.
        actual: usize,
    },
    /// A pair gather requires exactly one output slot per polynomial.
    #[error("expected {expected} output pairs, got {actual}")]
    OutputLengthMismatch {
        /// Number of polynomials in the family.
        expected: usize,
        /// Number of supplied output slots.
        actual: usize,
    },
    /// A scaling request named the same polynomial more than once.
    #[error("polynomial {polynomial} appears more than once in the scaling request")]
    RepeatedPolynomial {
        /// Repeated polynomial index.
        polynomial: usize,
    },
}

/// Allocator policy when a lazy family releases its tables and index source.
/// The `parallel` feature queues destruction. Other builds drop on the caller.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetainedMemoryPolicy {
    /// Request allocator pressure relief for large domains.
    #[default]
    Purge,
    /// Leave released allocations available for reuse.
    Retain,
}

/// Address-folded selector polynomials bound in low-to-high order.
/// [`Self::try_new`] creates one polynomial per table with a maximum lazy
/// width of eight branches. When the domain has at least four variables, the
/// explicit prefix materializes by the fourth bind. A bind materializes earlier
/// if doubling matches or exceeds the dense element count or exceeds a vector's
/// size limit. A shorter domain can finish binding without materializing.
///
/// At construction, polynomial `i` at cycle `j` has value
/// `tables[i][index]` for `source.index(i, j) == Some(index)`, or zero for `None`.
/// Reads require a valid polynomial index and an index below the current length;
/// at most `log2(source.cycles())` binds are permitted. Source stability and
/// promised index bounds are the caller's responsibility.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField, S: Allocative")
)]
pub enum LazyFoldedRa<F: JoltField, S> {
    /// Per-column branch tables and their stable index source.
    Lazy(LazyRaBranches<F, S>),
    /// Polynomials materialized over the full bound domain.
    Dense(LazyRaDense<F>),
    /// Per-polynomial prefix values followed by an implicit constant suffix.
    Prefix(LazyRaPrefix<F>),
    /// Row-major values for a prefix or the full bound domain.
    Rows(LazyRaRows<F>),
}

/// Borrows a selector table for repeated reads during a sumcheck round.
/// Obtain it with [`LazyFoldedRa::round_reader`] to validate the table dimensions
/// before entering the row loop.
pub struct RoundReader<'a, F: JoltField, S> {
    table: &'a LazyFoldedRa<F, S>,
    rows: usize,
    columns: usize,
}

// Compressed rows have no backing slice for their constant suffix. Zero-sized
// elements let slice indexing enforce the logical bounds without allocating it.
const ROUND_INDICES: &[()] = &[(); usize::MAX];

impl<F: JoltField, S: ChunkIndexSource> RoundReader<'_, F, S> {
    #[inline]
    fn check_read(row: usize, rows: usize, valid_width: bool) {
        // An invalid polynomial or buffer width admits no rows, so one slice
        // index enforces both bounds before reading or writing anything.
        let rows = rows * usize::from(valid_width);
        let () = ROUND_INDICES[..rows][row];
    }

    /// Reads a polynomial at a row of the validated domain.
    ///
    /// # Panics
    ///
    /// Panics if `polynomial` or `row` is outside the validated domain.
    #[inline]
    pub fn value(&self, polynomial: usize, row: usize) -> F {
        Self::check_read(row, self.rows, polynomial < self.columns);
        self.table.value_unchecked(polynomial, row)
    }

    /// Reads one polynomial at the adjacent rows `2 * row` and `2 * row + 1`.
    ///
    /// # Panics
    ///
    /// Panics if `polynomial` or the pair row is out of range.
    #[inline]
    pub fn lo_hi(&self, polynomial: usize, row: usize) -> (F, F) {
        Self::check_read(row, self.rows / 2, polynomial < self.columns);
        self.table.lo_hi_unchecked(polynomial, row)
    }

    /// Writes one pair per polynomial into `out` in polynomial order.
    ///
    /// # Panics
    ///
    /// Panics if the pair row is out of range or `out` has a different width
    /// from the one validated for this round.
    #[inline]
    pub fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) {
        Self::check_read(row, self.rows / 2, out.len() == self.columns);
        self.table.lo_hi_all_unchecked(row, out);
    }
}

/// Opaque branch tables and stable source of a lazy one-hot column family.
///
/// Instances are produced by [`LazyFoldedRa`] constructors and binds.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField, S: Allocative")
)]
pub struct LazyRaBranches<F: JoltField, S> {
    /// Up to `log2(max_width)` binds: per-column scale tables. Polynomial `i`
    /// is the product of columns `i·factors … (i+1)·factors − 1`; its lead
    /// column's table holds the branch tables (the base table pre-scaled by
    /// each bound-bit pattern's eq weight), flattened offset-major as
    /// `tables[c][offset · stride_c + k]`, with
    /// `stride_c = tables[c].len() / width`. Trailing columns keep their
    /// unscaled base tables.
    tables: Vec<Vec<F>>,
    /// Bound-bit branch count (`2^binds`: 1, 2, …, `max_width`).
    width: usize,
    plan: Materialization,
    /// Point-mass columns per polynomial.
    factors: usize,
    prefix_len: usize,
    tail: OnceLock<Vec<F>>,
    source: S,
}

impl<F: JoltField, S> LazyRaBranches<F, S> {
    /// Read one branch block after checking its column, ordinal, and length.
    /// Lead columns have [`Self::width`] blocks. Trailing factors have one unscaled block.
    pub fn branch(
        &self,
        column: usize,
        branch: usize,
        expected_len: usize,
    ) -> Result<&[F], LazyRaError> {
        let table = self
            .tables
            .get(column)
            .ok_or(LazyRaError::ColumnOutOfRange {
                column,
                columns: self.tables.len(),
            })?;
        let branches = if column.is_multiple_of(self.factors) {
            self.width
        } else {
            1
        };
        if branch >= branches {
            return Err(LazyRaError::BranchOutOfRange { branch, branches });
        }
        let stride = table.len() / branches;
        if stride != expected_len {
            return Err(TableError::BaseTableLength {
                column,
                expected: expected_len,
                got: stride,
            }
            .into());
        }
        // The ordinal check bounds both offsets by the existing table length.
        let start = branch.checked_mul(stride).ok_or(TableError::Capacity)?;
        let end = start.checked_add(stride).ok_or(TableError::Capacity)?;
        table
            .get(start..end)
            .ok_or_else(|| TableError::Capacity.into())
    }

    /// Borrow all packed blocks for bulk gathers that already know the layout.
    pub fn tables(&self) -> &[Vec<F>] {
        &self.tables
    }

    /// Number of pre-scaled blocks per lead column for the current bind depth.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of consecutive point-mass columns that form one polynomial.
    pub fn factors(&self) -> usize {
        self.factors
    }

    /// Borrow the stable source to map cycle indices to table entries.
    pub fn source(&self) -> &S {
        &self.source
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
struct Materialization {
    width: usize,
    step: LazyBind,
    row_major: bool,
}

/// Opaque storage for polynomials materialized over the full bound domain.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField")
)]
pub struct LazyRaDense<F: JoltField> {
    polys: Vec<Polynomial<F>>,
}

/// Opaque storage for an explicit prefix and one suffix value per polynomial.
/// Stored prefix entries may equal the suffix value.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField")
)]
pub struct LazyRaPrefix<F: JoltField> {
    values: Vec<Vec<F>>,
    tail: Vec<F>,
    len: usize,
}

/// Opaque storage for explicit rows, with one entry per polynomial in each row.
/// The stored rows cover a prefix or the full bound domain. Each remaining row
/// uses the same vector of suffix values, one per polynomial.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField")
)]
pub struct LazyRaRows<F: JoltField> {
    values: Vec<F>,
    tail: Vec<F>,
    len: usize,
}

impl<F: JoltField> LazyRaRows<F> {
    /// Row-major `values` over the first `values.len() / tail.len()` rows of a
    /// `len`-row domain whose remaining rows equal `tail`.
    fn new(values: Vec<F>, tail: Vec<F>, len: usize) -> Self {
        Self { values, tail, len }
    }
}

impl<F: JoltField> LazyRaDense<F> {
    fn new(polys: Vec<Polynomial<F>>) -> Self {
        Self { polys }
    }

    fn bind(&mut self, challenge: F) {
        let bind = |poly: &mut Polynomial<F>| {
            poly.bind_with_order(challenge, BindingOrder::LowToHigh);
        };
        #[cfg(feature = "parallel")]
        if self.polys.first().is_some_and(|poly| poly.len() >= 1 << 10) {
            self.polys.par_iter_mut().for_each(bind);
        } else {
            self.polys.iter_mut().for_each(bind);
        }
        #[cfg(not(feature = "parallel"))]
        self.polys.iter_mut().for_each(bind);
    }
}

impl<F: JoltField, S> LazyFoldedRa<F, S> {
    /// Construct from explicit prefix rows and one suffix value per polynomial.
    pub fn from_rows(values: Vec<F>, tail: Vec<F>, cycles: usize) -> Result<Self, TableError> {
        if !cycles.is_power_of_two() {
            return Err(TableError::CycleDomain);
        }
        if tail.is_empty() || !values.len().is_multiple_of(tail.len()) {
            return Err(TableError::RowShape);
        }
        if values.len() / tail.len() > cycles {
            return Err(TableError::PrefixLength);
        }
        Ok(Self::Rows(LazyRaRows::new(values, tail, cycles)))
    }

    /// Borrow the branch tables and source for use in specialized gathers.
    /// Returns [`LazyRaError::BranchesReleased`] once the family materializes.
    pub fn lazy_branches(&self) -> Result<&LazyRaBranches<F, S>, LazyRaError> {
        match self {
            Self::Lazy(branches) => Ok(branches),
            _ => Err(LazyRaError::BranchesReleased),
        }
    }
}

impl<F: JoltField, S: ChunkIndexSource> LazyFoldedRa<F, S> {
    /// Construct a single-factor family with the default retained branch width.
    /// The source must already satisfy the index contract in [`Self::factored`].
    pub fn new(tables: Vec<Vec<F>>, source: S) -> Result<Self, TableError> {
        Self::factored(tables, 1, DEFAULT_MAX_WIDTH, source)
    }

    /// Construct a family with one base table per source column. Each group of
    /// `factors` columns forms a polynomial. The family materializes by the
    /// bind past the power-of-two `max_width`.
    ///
    /// The source must supply stable geometry and indices that fit its tables.
    /// Use [`Self::try_new`] to validate individual indices for a single-factor family.
    pub fn factored(
        tables: Vec<Vec<F>>,
        factors: usize,
        max_width: usize,
        source: S,
    ) -> Result<Self, TableError> {
        let cycles = source.cycles();
        let prefix_len = source.constant_suffix_start();
        if tables.is_empty() || tables.len() != source.num_columns() {
            return Err(TableError::ColumnCount);
        }
        LazyBind::check_geometry(1, max_width, factors, cycles, tables.len())?;
        if prefix_len > cycles {
            return Err(TableError::PrefixLength);
        }
        if let Some(expected) = source.minimum_table_len() {
            for (column, table) in tables.iter().enumerate() {
                if table.len() < expected {
                    return Err(TableError::BaseTableLength {
                        column,
                        expected,
                        got: table.len(),
                    });
                }
            }
        }
        let plan = Self::validate_materialization(
            tables.iter().map(Vec::len),
            cycles,
            prefix_len,
            factors,
            max_width,
        )
        .map_err(|_| TableError::Capacity)?;
        Ok(Self::assemble(tables, factors, prefix_len, plan, source))
    }

    fn assemble(
        tables: Vec<Vec<F>>,
        factors: usize,
        prefix_len: usize,
        plan: Materialization,
        source: S,
    ) -> Self {
        Self::Lazy(LazyRaBranches {
            tables,
            width: 1,
            plan,
            factors,
            prefix_len,
            tail: OnceLock::new(),
            source,
        })
    }

    /// Validate tables and their stable index source before constructing columns.
    ///
    /// Checks the table count, a nonzero column count, a power-of-two cycle
    /// count, the suffix boundary, and the layouts needed by subsequent binds
    /// and [`Self::final_values`].
    /// Then checks each column's indices in order.
    /// A supplied [`ChunkIndexSource::index_bound`] is trusted
    /// and avoids a scan; otherwise the least out-of-range cycle is reported.
    /// Tables need no particular length. An empty table requires a supplied
    /// bound of zero or, if the source supplies no bound, a scan that finds no
    /// index in that column. Stability of the source and the truth of its
    /// index-bound promises cannot be checked here.
    pub fn try_new(tables: Vec<Vec<F>>, source: S) -> Result<Self, LazyRaError> {
        let columns = source.num_columns();
        if tables.len() != columns {
            return Err(LazyRaError::TableCount {
                tables: tables.len(),
                columns,
            });
        }
        if columns == 0 {
            return Err(LazyRaError::NoColumns);
        }
        let cycles = source.cycles();
        if !cycles.is_power_of_two() {
            return Err(LazyRaError::CyclesNotPowerOfTwo { cycles });
        }
        let start = source.constant_suffix_start();
        if start > cycles {
            return Err(LazyRaError::SuffixStartOutOfRange { start, cycles });
        }
        let plan = Self::validate_materialization(
            tables.iter().map(Vec::len),
            cycles,
            start,
            1,
            DEFAULT_MAX_WIDTH,
        )?;
        for (column, table) in tables.iter().enumerate() {
            let len = table.len();
            if let Some(bound) = source.index_bound(column) {
                if bound > len {
                    return Err(LazyRaError::IndexBoundExceedsTable { column, bound, len });
                }
            } else {
                let invalid = |cycle| {
                    source
                        .index(column, cycle)
                        .filter(|&index| index >= len)
                        .map(|index| (cycle, index))
                };
                #[cfg(feature = "parallel")]
                let first = (0..cycles)
                    .into_par_iter()
                    .filter_map(invalid)
                    .find_first(|_| true);
                #[cfg(not(feature = "parallel"))]
                let first = (0..cycles).find_map(invalid);
                if let Some((cycle, index)) = first {
                    return Err(LazyRaError::IndexOutOfRange {
                        column,
                        cycle,
                        index,
                        len,
                    });
                }
            }
        }
        Ok(Self::assemble(tables, 1, start, plan, source))
    }

    fn validate_materialization(
        table_lens: impl ExactSizeIterator<Item = usize> + Clone,
        cycles: usize,
        prefix_len: usize,
        factors: usize,
        max_width: usize,
    ) -> Result<Materialization, LazyRaError> {
        let num_polys = table_lens.len() / factors;
        if Layout::array::<F>(num_polys).is_err() {
            return Err(LazyRaError::ColumnStorageTooLarge { columns: num_polys });
        }
        let Some((width, step)) =
            LazyBind::materialization::<F>(max_width, factors, cycles, table_lens.clone())
                .map_err(LazyRaError::Table)?
        else {
            return Ok(Materialization {
                width: max_width,
                step: LazyBind::DoubleThenMaterialize,
                row_major: false,
            });
        };
        let next_width = width * 2;
        let rows = prefix_len.div_ceil(next_width);
        let row_major = step == LazyBind::DoubleThenMaterialize
            && num_polys >= ROW_ORDER_MIN_POLYS
            && factors == 1
            && can_pair_materialize::<F>(
                table_lens.map(|len| len * next_width),
                factors,
                next_width,
                rows,
            );
        if !row_major && prefix_len == cycles && Layout::array::<Polynomial<F>>(num_polys).is_err()
        {
            return Err(LazyRaError::ColumnStorageTooLarge { columns: num_polys });
        }
        let columns = if row_major { num_polys } else { 1 };
        let _ = rows
            .checked_mul(columns)
            .and_then(|entries| Layout::array::<F>(entries).ok())
            .ok_or(LazyRaError::MaterializationTooLarge { rows, columns })?;
        Ok(Materialization {
            width,
            step,
            row_major,
        })
    }

    /// Borrow the original index source while values still use branch gathers.
    /// Returns `None` after materialization.
    pub fn source(&self) -> Option<&S> {
        match self {
            Self::Lazy(branches) => Some(&branches.source),
            Self::Dense(_) | Self::Prefix(_) | Self::Rows(_) => None,
        }
    }

    /// Number of polynomials in this family.
    pub fn num_polys(&self) -> usize {
        match self {
            Self::Lazy(LazyRaBranches {
                tables, factors, ..
            }) => tables.len() / factors,
            Self::Dense(LazyRaDense { polys, .. }) => polys.len(),
            Self::Prefix(LazyRaPrefix { values, .. }) => values.len(),
            Self::Rows(LazyRaRows { tail, .. }) => tail.len(),
        }
    }

    fn domain_len(&self) -> usize {
        match self {
            Self::Lazy(branches) => branches.source.cycles() / branches.width,
            Self::Dense(dense) => dense.polys.first().map_or(0, Polynomial::len),
            Self::Prefix(prefix) => prefix.len,
            Self::Rows(rows) => rows.len,
        }
    }

    fn check_polynomial(&self, polynomial: usize) -> Result<(), LazyRaError> {
        let polynomials = self.num_polys();
        if polynomial >= polynomials {
            return Err(LazyRaError::PolynomialOutOfRange {
                polynomial,
                polynomials,
            });
        }
        Ok(())
    }

    fn check_row(row: usize, rows: usize) -> Result<(), LazyRaError> {
        if row >= rows {
            return Err(LazyRaError::RowOutOfRange { row, rows });
        }
        Ok(())
    }

    /// Checks the round driver's bound domain length and pair output width once
    /// so row reads can reuse those dimensions for the duration of the round.
    ///
    /// # Errors
    ///
    /// Returns [`LazyRaError::DomainLengthMismatch`] if `expected_len` differs
    /// from the bound domain length, or [`LazyRaError::OutputLengthMismatch`]
    /// if `out_len` differs from the number of polynomials.
    pub fn round_reader(
        &self,
        expected_len: usize,
        out_len: usize,
    ) -> Result<RoundReader<'_, F, S>, LazyRaError> {
        let actual = self.domain_len();
        if expected_len != actual {
            return Err(LazyRaError::DomainLengthMismatch {
                expected: expected_len,
                actual,
            });
        }
        let expected = self.num_polys();
        if out_len != expected {
            return Err(LazyRaError::OutputLengthMismatch {
                expected,
                actual: out_len,
            });
        }
        Ok(RoundReader {
            table: self,
            rows: expected_len,
            columns: out_len,
        })
    }

    /// First constant row in the current, partially bound domain.
    pub fn prefix_len(&self) -> usize {
        match self {
            Self::Lazy(LazyRaBranches {
                prefix_len, width, ..
            }) => prefix_len.div_ceil(*width),
            Self::Dense(LazyRaDense { polys, .. }) => polys.first().map_or(0, Polynomial::len),
            Self::Prefix(LazyRaPrefix { values, .. }) => values.first().map_or(0, Vec::len),
            Self::Rows(LazyRaRows { values, tail, .. }) => values.len() / tail.len(),
        }
    }

    /// Borrow constant suffix values for rounds that sum the suffix in bulk.
    pub fn tail_values(&self) -> &[F] {
        match self {
            Self::Lazy(branches) => branches
                .tail
                .get_or_init(|| gather_tails(&branches.tables, branches.factors, &branches.source)),
            Self::Prefix(LazyRaPrefix { tail, .. }) | Self::Rows(LazyRaRows { tail, .. }) => tail,
            Self::Dense(_) => &[],
        }
    }

    /// Read polynomial `i` at row `j` of the current bound domain.
    ///
    /// # Errors
    ///
    /// Returns [`LazyRaError::PolynomialOutOfRange`] if `i >= num_polys()`,
    /// or [`LazyRaError::RowOutOfRange`] if `j` is outside the current domain.
    pub fn value(&self, i: usize, j: usize) -> Result<F, LazyRaError> {
        self.check_polynomial(i)?;
        Self::check_row(j, self.domain_len())?;
        Ok(self.value_unchecked(i, j))
    }

    #[inline]
    fn value_unchecked(&self, i: usize, j: usize) -> F {
        match self {
            Self::Lazy(LazyRaBranches {
                tables,
                width,
                factors,
                source,
                ..
            }) => gather_poly(tables, *factors, *width, source, i, j),
            Self::Dense(LazyRaDense { polys, .. }) => polys[i].evals()[j],
            Self::Prefix(LazyRaPrefix { values, tail, .. }) => {
                values[i].get(j).copied().unwrap_or(tail[i])
            }
            Self::Rows(LazyRaRows { values, tail, .. }) => {
                let offset = j.saturating_mul(tail.len()).saturating_add(i);
                values.get(offset).copied().unwrap_or(tail[i])
            }
        }
    }

    /// Read polynomial `i` at the two adjacent rows `2 * row` and `2 * row + 1`.
    ///
    /// # Errors
    ///
    /// Returns [`LazyRaError::PolynomialOutOfRange`] if `i >= num_polys()`,
    /// or [`LazyRaError::RowOutOfRange`] if `row` is at least half the current length.
    pub fn lo_hi(&self, i: usize, row: usize) -> Result<(F, F), LazyRaError> {
        self.check_polynomial(i)?;
        Self::check_row(row, self.domain_len() / 2)?;
        Ok(self.lo_hi_unchecked(i, row))
    }

    #[inline]
    fn lo_hi_unchecked(&self, i: usize, row: usize) -> (F, F) {
        (
            self.value_unchecked(i, 2 * row),
            self.value_unchecked(i, 2 * row + 1),
        )
    }

    /// Prepare a pair gather for leading columns with a compatible lazy layout.
    /// A column count outside the family or an incompatible layout returns `None`.
    pub fn paired_lo_hi(&self, columns: usize) -> Option<PairedLoHi<'_, F, S>>
    where
        S: PairedGather<S>,
    {
        let Self::Lazy(LazyRaBranches {
            tables,
            width,
            factors: 1,
            source,
            ..
        }) = self
        else {
            return None;
        };
        PairedLoHi::new(tables.get(..columns)?, *width, source)
    }

    /// Write every polynomial's pair at `row` in polynomial order.
    ///
    /// # Errors
    ///
    /// Returns [`LazyRaError::RowOutOfRange`] if `row` is at least half the current
    /// length, or [`LazyRaError::OutputLengthMismatch`] if the slice does not have
    /// exactly one slot per polynomial. On error, `out` is unchanged.
    pub fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) -> Result<(), LazyRaError> {
        Self::check_row(row, self.domain_len() / 2)?;
        let expected = self.num_polys();
        if out.len() != expected {
            return Err(LazyRaError::OutputLengthMismatch {
                expected,
                actual: out.len(),
            });
        }
        self.lo_hi_all_unchecked(row, out);
        Ok(())
    }

    #[inline]
    fn lo_hi_all_unchecked(&self, row: usize, out: &mut [(F, F)]) {
        match self {
            Self::Lazy(LazyRaBranches {
                tables,
                width,
                factors,
                source,
                ..
            }) => {
                let (width, factors) = (*width, *factors);
                if factors == 1 {
                    gather_pairs(source, tables, width, row, out);
                } else {
                    for (i, (out, tables)) in
                        out.iter_mut().zip(tables.chunks_exact(factors)).enumerate()
                    {
                        let column = i * factors;
                        *out = (
                            gather_product(tables, width, source, column, 2 * row),
                            gather_product(tables, width, source, column, 2 * row + 1),
                        );
                    }
                }
            }
            Self::Dense(LazyRaDense { polys, .. }) => {
                for (out, poly) in out.iter_mut().zip(polys) {
                    let evals = poly.evals();
                    *out = (evals[2 * row], evals[2 * row + 1]);
                }
            }
            Self::Rows(LazyRaRows { values, tail, .. }) => {
                let columns = tail.len();
                if 2 * row + 1 < values.len() / columns {
                    let lo = &values[2 * row * columns..(2 * row + 1) * columns];
                    let hi = &values[(2 * row + 1) * columns..(2 * row + 2) * columns];
                    for ((out, &lo), &hi) in out.iter_mut().zip(lo).zip(hi) {
                        *out = (lo, hi);
                    }
                } else {
                    for (i, out) in out.iter_mut().enumerate() {
                        *out = self.lo_hi_unchecked(i, row);
                    }
                }
            }
            Self::Prefix(LazyRaPrefix { values, tail, .. }) => {
                if values.first().is_some_and(|v| 2 * row + 1 < v.len()) {
                    for (out, values) in out.iter_mut().zip(values) {
                        *out = (values[2 * row], values[2 * row + 1]);
                    }
                } else {
                    for ((out, values), tail) in out.iter_mut().zip(values).zip(tail) {
                        *out = (
                            values.get(2 * row).copied().unwrap_or(*tail),
                            values.get(2 * row + 1).copied().unwrap_or(*tail),
                        );
                    }
                }
            }
        }
    }

    /// Scale distinct polynomials before their first cycle bind.
    ///
    /// Returns `Ok(true)` after applying all scales and `Ok(false)` if the family
    /// has started binding or is already materialized. Only the lead factor
    /// carries each scale, so the product is scaled once.
    ///
    /// # Errors
    ///
    /// Returns [`LazyRaError::PolynomialOutOfRange`] for an out-of-range index
    /// and [`LazyRaError::RepeatedPolynomial`] for a repeated index. Validation
    /// precedes any mutation, even when scaling is unavailable.
    pub fn try_scale_initial_polynomials(
        &mut self,
        scales: &[(usize, F)],
    ) -> Result<bool, LazyRaError> {
        for (index, &(polynomial, _)) in scales.iter().enumerate() {
            self.check_polynomial(polynomial)?;
            if scales[..index]
                .iter()
                .any(|&(other, _)| other == polynomial)
            {
                return Err(LazyRaError::RepeatedPolynomial { polynomial });
            }
        }
        let Self::Lazy(branches) = self else {
            return Ok(false);
        };
        if branches.width != 1 {
            return Ok(false);
        }
        for &(polynomial, scale) in scales {
            if let Some(tail) = branches.tail.get_mut() {
                tail[polynomial] *= scale;
            }
            for value in &mut branches.tables[polynomial * branches.factors] {
                *value *= scale;
            }
        }
        Ok(true)
    }

    /// Extract one value per polynomial after all cycle variables are bound.
    pub fn final_values(&self) -> Result<Vec<F>, TableError> {
        if self.domain_len() != 1 {
            return Err(TableError::VariablesRemain);
        }
        Ok((0..self.num_polys())
            .map(|i| self.value_unchecked(i, 0))
            .collect())
    }

    /// Bind the next cycle variable in low-to-high order. After the prefix
    /// materializes, each bind folds the stored values directly.
    ///
    /// # Errors
    ///
    /// Returns `TableError::NoVariablesLeft` if all cycle variables are bound.
    pub fn bind(&mut self, challenge: F) -> Result<(), LazyRaError> {
        self.bind_with_memory_policy(challenge, RetainedMemoryPolicy::Purge)
    }

    /// Bind with an explicit allocator policy for materialization.
    ///
    /// The policy controls whether materialization requests allocator pressure
    /// relief. [`RetainedMemoryPolicy`] describes when destruction is queued.
    ///
    /// # Errors
    ///
    /// Returns `TableError::NoVariablesLeft` if all cycle variables are bound.
    pub fn bind_with_memory_policy(
        &mut self,
        challenge: F,
        policy: RetainedMemoryPolicy,
    ) -> Result<(), LazyRaError> {
        if self.domain_len() <= 1 {
            return Err(LazyRaError::Table(TableError::NoVariablesLeft));
        }
        self.bind_with_gather::<IndexedPairedGather>(challenge, policy);
        Ok(())
    }

    /// Bind one cycle variable using the source’s specialized paired gather.
    pub fn bind_with_paired_gather(&mut self, challenge: F) -> Result<(), LazyRaError>
    where
        S: PairedGather<S>,
    {
        if self.domain_len() <= 1 {
            return Err(LazyRaError::Table(TableError::NoVariablesLeft));
        }
        self.bind_with_gather::<S>(challenge, RetainedMemoryPolicy::Purge);
        Ok(())
    }

    fn bind_with_gather<G: PairedGather<S>>(&mut self, challenge: F, policy: RetainedMemoryPolicy) {
        *self = match std::mem::replace(self, Self::Dense(LazyRaDense::new(Vec::new()))) {
            Self::Lazy(LazyRaBranches {
                mut tables,
                width,
                plan,
                factors,
                prefix_len,
                tail,
                source,
            }) => {
                // Initialize before expanding branch tables; binds preserve constant tails.
                let tail = tail
                    .into_inner()
                    .unwrap_or_else(|| gather_tails(&tables, factors, &source));
                let next_width = width * 2;
                if width < plan.width {
                    double_admitted_branches(&mut tables, factors, challenge);
                    Self::Lazy(LazyRaBranches {
                        tables,
                        width: next_width,
                        plan,
                        factors,
                        prefix_len,
                        tail: OnceLock::from(tail),
                        source,
                    })
                } else {
                    let log_t = source.cycles().ilog2() as usize;
                    // Gather and bind directly before a wide address table would expand.
                    let (tables, branches, bind) = if plan.step == LazyBind::FusedMaterialize {
                        (tables, width, Some(challenge))
                    } else {
                        double_admitted_branches(&mut tables, factors, challenge);
                        (tables, next_width, None)
                    };
                    let materialized_rows = prefix_len.div_ceil(next_width);
                    let dense = if plan.row_major {
                        Self::Rows(LazyRaRows {
                            values: materialize_paired_rows::<F, S, G>(
                                &tables,
                                &source,
                                materialized_rows,
                            ),
                            tail,
                            len: source.cycles() / next_width,
                        })
                    } else if prefix_len < source.cycles() {
                        Self::Prefix(LazyRaPrefix {
                            values: materialize_values::<F, S, G>(
                                &tables,
                                factors,
                                &source,
                                branches,
                                materialized_rows,
                                bind,
                            ),
                            tail,
                            len: source.cycles() / next_width,
                        })
                    } else {
                        Self::Dense(LazyRaDense::new(materialize::<F, S, G>(
                            &tables, factors, &source, branches, bind,
                        )))
                    };
                    crate::mem::drop_in_background_thread(tables);
                    crate::mem::drop_in_background_thread(source);
                    if policy == RetainedMemoryPolicy::Purge {
                        crate::mem::purge_retained_memory(log_t);
                    }
                    dense
                }
            }
            Self::Dense(mut dense) => {
                dense.bind(challenge);
                Self::Dense(dense)
            }
            Self::Prefix(LazyRaPrefix {
                mut values,
                tail,
                len,
            }) => {
                #[cfg(feature = "parallel")]
                values
                    .par_iter_mut()
                    .zip(&tail)
                    .for_each(|(values, &tail)| {
                        let _ = bind_prefix_in_place(values, challenge, tail);
                    });
                #[cfg(not(feature = "parallel"))]
                for (values, &tail) in values.iter_mut().zip(&tail) {
                    let _ = bind_prefix_in_place(values, challenge, tail);
                }
                Self::Prefix(LazyRaPrefix {
                    values,
                    tail,
                    len: len / 2,
                })
            }
            Self::Rows(LazyRaRows {
                mut values,
                tail,
                len,
            }) => {
                let _ = bind_prefix_rows_in_place(&mut values, challenge, &tail);
                Self::Rows(LazyRaRows {
                    values,
                    tail,
                    len: len / 2,
                })
            }
        };
    }
}

fn gather_tails<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    factors: usize,
    source: &S,
) -> Vec<F> {
    (0..tables.len() / factors)
        .map(|i| gather_poly(tables, factors, 1, source, i, source.cycles() - 1))
        .collect()
}

/// Polynomial `i`'s gather at unbound width `width`.
#[inline]
fn gather_poly<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    factors: usize,
    width: usize,
    source: &S,
    i: usize,
    j: usize,
) -> F {
    if factors == 1 {
        gather(&tables[i], width, source, i, j)
    } else {
        let column = i * factors;
        gather_product(&tables[column..column + factors], width, source, column, j)
    }
}

/// The eq-weighted branch gather at unbound width `width`: one lookup and
/// one add per hot branch, no multiplications (the weights are pre-scaled
/// into the branch tables).
#[inline]
fn gather<F: JoltField, S: ChunkIndexSource>(
    table: &[F],
    width: usize,
    source: &S,
    i: usize,
    j: usize,
) -> F {
    if width == 1 {
        return source.index(i, j).map_or_else(F::zero, |k| table[k]);
    }
    let stride = table.len() / width;
    let mut sum = F::zero();
    let mut base = 0;
    for offset in 0..width {
        if let Some(k) = source.index(i, j * width + offset) {
            sum += table[base + k];
        }
        base += stride;
    }
    sum
}

#[inline(never)]
fn gather_product<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    width: usize,
    source: &S,
    column: usize,
    j: usize,
) -> F {
    let (lead, middle, last) = (
        &tables[0],
        &tables[1..tables.len() - 1],
        &tables[tables.len() - 1],
    );
    let last_column = column + tables.len() - 1;
    let stride = lead.len() / width;
    let mut sum = F::Accumulator::default();
    'branches: for offset in 0..width {
        let cycle = j * width + offset;
        let Some(k) = source.index(column, cycle) else {
            continue;
        };
        let mut term = lead[offset * stride + k];
        for (next, table) in middle.iter().enumerate() {
            let Some(k) = source.index(column + 1 + next, cycle) else {
                continue 'branches;
            };
            term *= table[k];
        }
        if let Some(k) = source.index(last_column, cycle) {
            sum.fmadd(term, last[k]);
        }
    }
    sum.reduce()
}

/// Double the lead branch tables for a low-to-high bind.
/// The first half receives the weight `1 - challenge` and the second half
/// receives `challenge`. Trailing factors keep their unscaled tables.
pub fn double_branches<F: JoltField>(
    tables: &mut [Vec<F>],
    factors: usize,
    challenge: F,
) -> Result<(), TableError> {
    if factors == 0 || !tables.len().is_multiple_of(factors) {
        return Err(TableError::FactorCount);
    }
    for table in tables.iter().step_by(factors) {
        let doubled = table.len().checked_mul(2).ok_or(TableError::Capacity)?;
        let _ = Layout::array::<F>(doubled).map_err(|_| TableError::Capacity)?;
    }
    double_admitted_branches(tables, factors, challenge);
    Ok(())
}

// The eager planner has already checked each lead table's next allocation.
fn double_admitted_branches<F: JoltField>(tables: &mut [Vec<F>], factors: usize, challenge: F) {
    let one_minus = F::one() - challenge;
    let double = |(column, table): (usize, &mut Vec<F>)| {
        if !column.is_multiple_of(factors) {
            return;
        }
        let mut next = Vec::with_capacity(table.len() * 2);
        next.extend(table.iter().map(|value| one_minus * *value));
        next.extend(table.iter().map(|value| challenge * *value));
        *table = next;
    };
    #[cfg(feature = "parallel")]
    {
        tables.par_iter_mut().enumerate().for_each(double);
    }
    #[cfg(not(feature = "parallel"))]
    {
        tables.iter_mut().enumerate().for_each(double);
    }
}

/// Materializes branch gathers, optionally fusing the next low-to-high bind
/// to avoid expanding the address tables at the storage crossover.
fn materialize<F: JoltField, S: ChunkIndexSource, G: PairedGather<S>>(
    tables: &[Vec<F>],
    factors: usize,
    source: &S,
    branches: usize,
    bind: Option<F>,
) -> Vec<Polynomial<F>> {
    debug_assert!(source.cycles() >= branches);
    let len = source.cycles() / branches / if bind.is_some() { 2 } else { 1 };
    materialize_values::<F, S, G>(tables, factors, source, branches, len, bind)
        .into_iter()
        .map(Polynomial::new)
        .collect()
}

/// Above this many bytes of branch tables, [`materialize_values`] gathers
/// one polynomial at a time instead of filling every polynomial row by row:
/// the row-major fill touches all tables per row, which only pays while they
/// stay cache-resident.
const ROW_MAJOR_FILL_MAX_TABLE_BYTES: usize = 1 << 20;
const PAIRED_MATERIALIZE_BRANCHES: usize = 16;
const PAIRED_MATERIALIZE_MIN_ROWS: usize = 1 << 12;
const PAIRED_MATERIALIZE_MAX_BYTES: usize = 2 << 20;
/// Round messages read every polynomial at a row; once a row spans this many
/// polynomials, row-major storage keeps those reads contiguous.
const ROW_ORDER_MIN_POLYS: usize = 16;

/// Row-major fill ranges longer than this are split across rayon tasks.
#[cfg(feature = "parallel")]
const ROW_MAJOR_FILL_SPLIT_ROWS: usize = 1024;

/// The first `len` bound values of every polynomial at width `branches`.
/// With `bind`, the tables are still at the pre-switch width: each output
/// gathers the pair `(2j, 2j + 1)` and applies `lo + r·(hi − lo)` once.
fn materialize_values<F: JoltField, S: ChunkIndexSource, G: PairedGather<S>>(
    tables: &[Vec<F>],
    factors: usize,
    source: &S,
    branches: usize,
    len: usize,
    bind: Option<F>,
) -> Vec<Vec<F>> {
    fn fill<F: JoltField, S: ChunkIndexSource>(
        mut columns: Vec<&mut [F]>,
        start: usize,
        tables: &[Vec<F>],
        factors: usize,
        source: &S,
        branches: usize,
        #[cfg(feature = "parallel")] workers: usize,
    ) {
        let Some(first) = columns.first() else {
            return;
        };
        let len = first.len();
        #[cfg(feature = "parallel")]
        if len > ROW_MAJOR_FILL_SPLIT_ROWS && workers > 1 {
            let mid = len / 2;
            let (left, right): (Vec<_>, Vec<_>) = columns
                .into_iter()
                .map(|column| column.split_at_mut(mid))
                .unzip();
            let _ = rayon::join(
                || fill(left, start, tables, factors, source, branches, workers / 2),
                || {
                    fill(
                        right,
                        start + mid,
                        tables,
                        factors,
                        source,
                        branches,
                        workers - workers / 2,
                    );
                },
            );
            return;
        }
        for row in 0..len {
            if factors == 1 {
                gather_values(source, tables, branches, start + row, &mut columns, row);
            } else {
                for (i, column) in columns.iter_mut().enumerate() {
                    column[row] = gather_poly(tables, factors, branches, source, i, start + row);
                }
            }
        }
    }

    if bind.is_none()
        && can_pair_materialize::<F>(tables.iter().map(Vec::len), factors, branches, len)
    {
        return materialize_paired_values::<F, S, G>(tables, source, len);
    }
    if bind.is_some()
        || tables
            .iter()
            .map(Vec::len)
            .fold(0, usize::saturating_add)
            .saturating_mul(size_of::<F>())
            > ROW_MAJOR_FILL_MAX_TABLE_BYTES
    {
        return (0..tables.len() / factors)
            .map(|i| {
                let eval = |j: usize| match bind {
                    Some(challenge) => {
                        let lo = gather_poly(tables, factors, branches, source, i, 2 * j);
                        let hi = gather_poly(tables, factors, branches, source, i, 2 * j + 1);
                        lo + challenge * (hi - lo)
                    }
                    None => gather_poly(tables, factors, branches, source, i, j),
                };
                #[cfg(feature = "parallel")]
                let values = (0..len).into_par_iter().map(eval).collect();
                #[cfg(not(feature = "parallel"))]
                let values = (0..len).map(eval).collect();
                values
            })
            .collect();
    }
    // `vec![column; n]` would clone one column n times on this thread.
    #[cfg(feature = "parallel")]
    let mut values: Vec<Vec<F>> = (0..tables.len() / factors)
        .into_par_iter()
        .map(|_| vec![F::zero(); len])
        .collect();
    #[cfg(not(feature = "parallel"))]
    let mut values = vec![vec![F::zero(); len]; tables.len() / factors];
    let columns = values.iter_mut().map(Vec::as_mut_slice).collect();
    // Bound temporary column descriptors by available workers, not trace length.
    fill(
        columns,
        0,
        tables,
        factors,
        source,
        branches,
        #[cfg(feature = "parallel")]
        rayon::current_num_threads(),
    );
    values
}

fn can_pair_materialize<F: JoltField>(
    mut table_lens: impl ExactSizeIterator<Item = usize>,
    factors: usize,
    branches: usize,
    len: usize,
) -> bool {
    let paired_bytes = table_lens.len().saturating_mul(
        PairedBranchTables::<F>::entries(PAIRED_MATERIALIZE_BRANCHES)
            .saturating_mul(size_of::<F>()),
    );
    table_lens.len() != 0
        && factors == 1
        && branches == PAIRED_MATERIALIZE_BRANCHES
        && len >= PAIRED_MATERIALIZE_MIN_ROWS
        && paired_bytes <= PAIRED_MATERIALIZE_MAX_BYTES
        && table_lens.all(|len| len == PAIRED_MATERIALIZE_BRANCHES * PAIR_ADDRESSES)
}

fn materialize_paired_values<F: JoltField, S: ChunkIndexSource, G: PairedGather<S>>(
    tables: &[Vec<F>],
    source: &S,
    len: usize,
) -> Vec<Vec<F>> {
    let paired = PairedBranchTables::new(tables);
    #[cfg(feature = "parallel")]
    let mut values: Vec<Vec<F>> = (0..tables.len())
        .into_par_iter()
        .map(|_| vec![F::zero(); len])
        .collect();
    #[cfg(not(feature = "parallel"))]
    let mut values: Vec<Vec<F>> = (0..tables.len()).map(|_| vec![F::zero(); len]).collect();
    #[expect(
        clippy::needless_range_loop,
        reason = "`row` indexes each column slice inside `out`, not `out` itself"
    )]
    fn fill<F: JoltField, S: ChunkIndexSource, G: PairedGather<S>>(
        mut out: Vec<&mut [F]>,
        start: usize,
        paired: &PairedBranchTables<F>,
        source: &S,
        #[cfg(feature = "parallel")] workers: usize,
    ) {
        let len = out[0].len();
        #[cfg(feature = "parallel")]
        if len > ROW_MAJOR_FILL_SPLIT_ROWS && workers > 1 {
            let mid = len / 2;
            let (left, right): (Vec<_>, Vec<_>) =
                out.into_iter().map(|c| c.split_at_mut(mid)).unzip();
            let _ = rayon::join(
                || fill::<F, S, G>(left, start, paired, source, workers / 2),
                || fill::<F, S, G>(right, start + mid, paired, source, workers - workers / 2),
            );
            return;
        }
        for row in 0..len {
            G::visit::<F, PAIRED_MATERIALIZE_BRANCHES>(
                PairedRow::new(paired, source, (start + row) * PAIRED_MATERIALIZE_BRANCHES),
                |column, value| out[column][row] = value,
            );
        }
    }
    // Bound temporary column descriptors by available workers, not trace length.
    fill::<F, S, G>(
        values.iter_mut().map(Vec::as_mut_slice).collect(),
        0,
        &paired,
        source,
        #[cfg(feature = "parallel")]
        rayon::current_num_threads(),
    );
    values
}

fn materialize_paired_rows<F: JoltField, S: ChunkIndexSource, G: PairedGather<S>>(
    tables: &[Vec<F>],
    source: &S,
    len: usize,
) -> Vec<F> {
    let columns = tables.len();
    assert!(len <= usize::MAX / columns, "row-major table size overflow");
    let entries = len * columns;
    let paired = PairedBranchTables::new(tables);
    #[cfg(feature = "parallel")]
    let mut values: Vec<F> = (0..entries).into_par_iter().map(|_| F::zero()).collect();
    #[cfg(not(feature = "parallel"))]
    let mut values = vec![F::zero(); entries];
    let fill = |(row, out): (usize, &mut [F])| {
        G::visit::<F, PAIRED_MATERIALIZE_BRANCHES>(
            PairedRow::new(&paired, source, row * PAIRED_MATERIALIZE_BRANCHES),
            |column, value| out[column] = value,
        );
    };
    #[cfg(feature = "parallel")]
    values
        .par_chunks_mut(columns)
        .enumerate()
        .with_min_len(ROW_MAJOR_FILL_SPLIT_ROWS)
        .for_each(fill);
    #[cfg(not(feature = "parallel"))]
    values.chunks_mut(columns).enumerate().for_each(fill);
    values
}

#[cfg(test)]
#[expect(clippy::expect_used, reason = "checked constructor fixtures")]
mod boundary_tests {
    use super::{
        ChunkIndexSource, LazyBind, LazyFoldedRa, LazyRaError, RetainedMemoryPolicy, TableError,
    };
    use jolt_field::{Fr, One, F8};
    use jolt_poly::{BindingOrder, Polynomial};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    struct BoundedIndices {
        cycles: usize,
        columns: usize,
        prefix: usize,
        exceptional_cycle: Option<usize>,
    }

    impl ChunkIndexSource for BoundedIndices {
        fn num_columns(&self) -> usize {
            self.columns
        }

        fn cycles(&self) -> usize {
            self.cycles
        }

        fn constant_suffix_start(&self) -> usize {
            self.prefix
        }

        fn index(&self, _: usize, cycle: usize) -> Option<usize> {
            Some(usize::from(self.exceptional_cycle == Some(cycle)))
        }

        fn index_bound(&self, _: usize) -> Option<usize> {
            Some(1 + usize::from(self.exceptional_cycle.is_some()))
        }
    }

    #[test]
    fn category_pair_accepts_full_width_radix() {
        let source = BoundedIndices {
            cycles: 4,
            columns: 1,
            prefix: 4,
            exceptional_cycle: None,
        };
        let radix = 1usize << (usize::BITS / 2);
        let mut pairs = Vec::new();
        source.for_each_category_pair(2, 0, radix, 1, |column, lo, hi| {
            pairs.push((column, lo, hi));
        });
        assert_eq!(pairs, [(0, 0, 0)]);
    }

    #[test]
    fn checked_construction_rejects_unrepresentable_materialization() {
        let cycles = 1usize << (usize::BITS - 1);
        let columns = 32;
        let result = LazyFoldedRa::try_new(
            vec![vec![F8::one(); 16]; columns],
            BoundedIndices {
                cycles,
                columns,
                prefix: cycles,
                exceptional_cycle: None,
            },
        );
        assert!(matches!(
            result,
            Err(LazyRaError::MaterializationTooLarge { .. })
        ));
    }

    #[test]
    fn checked_construction_accepts_a_short_prefix_in_a_large_domain() {
        let cycles = 1usize << (usize::BITS - 1);
        let columns = 32;
        let prefix_value = F8::from_raw(0x42);
        let tail_value = F8::one();
        let mut table = vec![tail_value; 16];
        table[1] = prefix_value;
        let mut family = LazyFoldedRa::try_new(
            vec![table; columns],
            BoundedIndices {
                cycles,
                columns,
                prefix: 17,
                exceptional_cycle: Some(16),
            },
        )
        .expect("the stored prefix fits in memory");
        for _ in 0..4 {
            family
                .bind_with_memory_policy(F8::from_raw(0), RetainedMemoryPolicy::Retain)
                .expect("unbound variable");
        }
        assert_eq!(family.value(columns - 1, 1), Ok(prefix_value));
        assert_eq!(family.value(columns - 1, 2), Ok(tail_value));
        assert_eq!(family.value(columns - 1, cycles / 16 - 1), Ok(tail_value));
    }

    #[test]
    fn checked_layout_rejects_oversized_column_storage() {
        let columns = isize::MAX as usize / size_of::<Fr>() + 1;
        for cycles in [1, 2] {
            let result = LazyFoldedRa::<Fr, BoundedIndices>::validate_materialization(
                std::iter::repeat_n(0, columns),
                cycles,
                0,
                1,
                8,
            );
            assert_eq!(result, Err(LazyRaError::ColumnStorageTooLarge { columns }));
        }

        let columns = isize::MAX as usize / size_of::<Polynomial<F8>>() + 1;
        let lengths = (0..columns).map(|i| if i == 0 { columns } else { 0 });
        let dense =
            LazyFoldedRa::<F8, BoundedIndices>::validate_materialization(lengths, 2, 2, 1, 8);
        assert_eq!(dense, Err(LazyRaError::ColumnStorageTooLarge { columns }));
    }

    #[test]
    fn storage_crossover_fuses_when_doubled_table_exceeds_layout_limit() {
        let cycles = 1usize << (usize::BITS - 1);
        let first_oversized = cycles / 2;
        for width in [1, 8] {
            let mut lengths = [0; 17];
            lengths[0] = (first_oversized - 1) / width;
            assert_eq!(
                LazyFoldedRa::<F8, BoundedIndices>::validate_materialization(
                    lengths.into_iter(),
                    cycles,
                    0,
                    1,
                    8,
                )
                .map(|_| ()),
                Ok(())
            );
            lengths[0] = first_oversized;
            assert_eq!(
                LazyBind::new::<F8>(width, 8, 1, cycles, lengths.into_iter()),
                Ok(LazyBind::FusedMaterialize)
            );
        }

        let cycles = 1024;
        for (binds, table_len) in [(1, 255), (4, 3)] {
            let source = BoundedIndices {
                cycles,
                columns: 1,
                prefix: cycles,
                exceptional_cycle: Some(17),
            };
            let mut table = vec![F8::one(); table_len];
            table[1] = F8::from_raw(0x42);
            let mut dense = Polynomial::new(
                (0..cycles)
                    .map(|row| table[usize::from(row == 17)])
                    .collect::<Vec<_>>(),
            );
            let mut family = LazyFoldedRa::try_new(vec![table], source).expect("valid indices");
            for _ in 0..binds {
                let challenge = F8::from_raw(0x53);
                family.bind(challenge).expect("unbound variable");
                dense.bind_with_order(challenge, BindingOrder::LowToHigh);
            }
            for (row, &value) in dense.evals().iter().enumerate() {
                assert_eq!(family.value(0, row), Ok(value));
            }
        }
    }

    #[test]
    fn public_lazy_ra_rejects_invalid_reads_and_binds() {
        let entry = F8::one();
        let sentinel = F8::from_raw(0x42);
        let overflowing_pair_row = 1usize << (usize::BITS - 1);
        for (cycles, columns, prefix) in [
            (1usize, 2, 0),
            (128, 2, 128),
            (128, 2, 17),
            (1 << 17, 16, (1 << 17) - 16),
        ] {
            let source = BoundedIndices {
                cycles,
                columns,
                prefix,
                exceptional_cycle: None,
            };
            let mut family = LazyFoldedRa::try_new(vec![vec![entry; 16]; columns], source)
                .expect("valid indices");
            let mut pairs = vec![(sentinel, sentinel); columns];
            let bad_polynomial = LazyRaError::PolynomialOutOfRange {
                polynomial: columns,
                polynomials: columns,
            };
            for round in 0..cycles.ilog2() {
                let rows = cycles >> round;
                let bad_pair_row = LazyRaError::RowOutOfRange {
                    row: overflowing_pair_row,
                    rows: rows / 2,
                };
                assert_eq!(family.value(columns, 0), Err(bad_polynomial));
                assert_eq!(family.lo_hi(columns, 0), Err(bad_polynomial));
                assert_eq!(
                    family.value(0, rows),
                    Err(LazyRaError::RowOutOfRange { row: rows, rows })
                );
                assert_eq!(family.lo_hi(0, overflowing_pair_row), Err(bad_pair_row));
                assert_eq!(
                    family.lo_hi_all(overflowing_pair_row, &mut pairs),
                    Err(bad_pair_row)
                );
                assert_eq!(
                    family.lo_hi_all(0, &mut pairs[..columns - 1]),
                    Err(LazyRaError::OutputLengthMismatch {
                        expected: columns,
                        actual: columns - 1,
                    })
                );
                assert!(pairs.iter().all(|&pair| pair == (sentinel, sentinel)));
                assert_eq!(family.value(columns - 1, rows - 1), Ok(entry));
                family.bind(sentinel).expect("unbound variable");
            }
            assert_eq!(
                family.bind(sentinel),
                Err(LazyRaError::Table(TableError::NoVariablesLeft))
            );
            assert_eq!(
                family.bind_with_memory_policy(sentinel, RetainedMemoryPolicy::Retain),
                Err(LazyRaError::Table(TableError::NoVariablesLeft))
            );
            assert_eq!(
                family.lo_hi(0, 0),
                Err(LazyRaError::RowOutOfRange { row: 0, rows: 0 })
            );
            assert_eq!(family.final_values(), Ok(vec![entry; columns]));
        }
    }

    #[test]
    fn round_reader_checks_bound_length_and_output_width() {
        let mut family =
            LazyFoldedRa::<_, BoundedIndices>::from_rows(Vec::new(), vec![F8::one(); 2], 8)
                .expect("valid constant rows");
        family.bind(F8::one()).expect("unbound variable");

        for expected_len in [0, 2, 8, usize::MAX] {
            assert_eq!(
                family.round_reader(expected_len, 2).err(),
                Some(LazyRaError::DomainLengthMismatch {
                    expected: expected_len,
                    actual: 4,
                })
            );
        }
        for out_len in [0, 1, 3, usize::MAX] {
            assert_eq!(
                family.round_reader(4, out_len).err(),
                Some(LazyRaError::OutputLengthMismatch {
                    expected: 2,
                    actual: out_len,
                })
            );
        }
        assert!(family.round_reader(4, 2).is_ok());
    }

    #[test]
    fn round_reader_checks_indices_and_buffers_for_compressed_rows() {
        let tail = [F8::one(), F8::from_raw(0x42)];
        let family = LazyFoldedRa::<_, BoundedIndices>::from_rows(Vec::new(), tail.to_vec(), 4)
            .expect("valid constant rows");
        let reader = family
            .round_reader(4, 2)
            .expect("matching round dimensions");
        let sentinel = (tail[1], tail[0]);
        let mut pairs = [sentinel; 2];
        assert_eq!(reader.value(1, 3), tail[1]);
        assert_eq!(reader.lo_hi(1, 1), (tail[1], tail[1]));
        reader.lo_hi_all(1, &mut pairs);
        assert_eq!(pairs, tail.map(|v| (v, v)));

        let mut pairs = [sentinel; 3];
        assert!(catch_unwind(|| reader.value(0, 4)).is_err());
        assert!(catch_unwind(|| reader.value(2, 0)).is_err());
        assert!(catch_unwind(|| reader.lo_hi(0, 2)).is_err());
        assert!(catch_unwind(|| reader.lo_hi(2, 0)).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| reader.lo_hi_all(2, &mut pairs[..2]))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| reader.lo_hi_all(0, &mut pairs[..1]))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| reader.lo_hi_all(0, &mut pairs))).is_err());
        assert_eq!(pairs, [sentinel; 3]);
    }

    #[test]
    fn storage_crossover_saturates_projected_branch_count() {
        let cycles = 1usize << (usize::BITS - 1);
        let len = cycles / 4;
        let step =
            |table_lens: [usize; 4]| LazyBind::new::<F8>(1, 8, 1, cycles, table_lens.into_iter());
        assert_eq!(step([len; 4]), Ok(LazyBind::FusedMaterialize));
        assert_eq!(step([cycles, 0, 0, 0]), Ok(LazyBind::FusedMaterialize));
    }

    #[test]
    fn checked_construction_reports_the_first_invalid_cycle() {
        struct UnboundedIndices([usize; 4]);

        impl ChunkIndexSource for UnboundedIndices {
            fn num_columns(&self) -> usize {
                1
            }

            fn cycles(&self) -> usize {
                self.0.len()
            }

            fn index(&self, _: usize, cycle: usize) -> Option<usize> {
                Some(self.0[cycle])
            }
        }

        let result = LazyFoldedRa::try_new(vec![vec![F8::one()]], UnboundedIndices([0, 3, 0, 2]));
        assert_eq!(
            result.err(),
            Some(LazyRaError::IndexOutOfRange {
                column: 0,
                cycle: 1,
                index: 3,
                len: 1,
            })
        );
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "valid selector fixtures")]
mod prefix_tests {
    use super::{ChunkIndexSource, LazyBind, LazyFoldedRa, LazyRaError, TableError};
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField, Ring};

    struct Source {
        cycles: usize,
        prefix: usize,
        columns: usize,
    }
    impl ChunkIndexSource for Source {
        fn num_columns(&self) -> usize {
            self.columns
        }
        fn cycles(&self) -> usize {
            self.cycles
        }
        fn constant_suffix_start(&self) -> usize {
            self.prefix
        }
        fn index(&self, i: usize, j: usize) -> Option<usize> {
            if j < self.prefix {
                if i == 1 && j.is_multiple_of(11) {
                    return None;
                }
                let mixed = (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                Some((((mixed ^ (mixed >> 27)).wrapping_add(i as u64)) & 15) as usize)
            } else if i == 0 {
                Some(0)
            } else {
                None
            }
        }
    }
    fn check<F: JoltField>() {
        let small = [0, 1, 2, 15, 16, 17, 63, 64, 65, 111, 127, 128]
            .into_iter()
            .map(|prefix| (128usize, prefix, 2));
        for (cycles, prefix, columns) in small.chain([
            (32768, 32761, 2),
            (32768, 32768, 2),
            (65536, 65529, 2),
            (65536, 65536, 2),
            (131_072, 131_041, 3),
            (131_072, 131_041, 16),
            (131_072, 131_072, 16),
        ]) {
            let source = Source {
                cycles,
                prefix,
                columns,
            };
            let tables: Vec<Vec<F>> = (0..columns)
                .map(|i| {
                    (0..16)
                        .map(|j| F::from_u64((5 + i * 13 + j) as u64))
                        .collect()
                })
                .collect();
            let mut dense: Vec<Vec<F>> = (0..columns)
                .map(|i| {
                    (0..cycles)
                        .map(|j| source.index(i, j).map_or(F::zero(), |k| tables[i][k]))
                        .collect()
                })
                .collect();
            let mut lazy = LazyFoldedRa::new(tables, source).unwrap();
            let rounds = cycles.ilog2() as usize;
            for round in 0..=rounds {
                assert_eq!(lazy.prefix_len(), prefix.div_ceil(1 << round));
                for (i, values) in dense.iter().enumerate() {
                    for (j, value) in values.iter().enumerate() {
                        assert_eq!(lazy.value_unchecked(i, j), *value);
                    }
                }
                let mut pairs = vec![(F::zero(), F::zero()); columns];
                for row in 0..dense[0].len() / 2 {
                    lazy.lo_hi_all_unchecked(row, &mut pairs);
                    for (pair, values) in pairs.iter().zip(&dense) {
                        assert_eq!(*pair, (values[2 * row], values[2 * row + 1]));
                    }
                }
                if round == rounds {
                    break;
                }
                let challenge = F::from_u64([0, 1, 13, 29, 41, 53, 67][round % 7]);
                for values in &mut dense {
                    *values = values
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|p| p[0] + challenge * (p[1] - p[0]))
                        .collect();
                }
                lazy.bind(challenge).unwrap();
            }
        }
    }
    #[test]
    fn constant_tail_binds_match_dense_multilinears() {
        check::<Fr>();
    }
    #[test]
    fn one_cycle_constant_tail_rejects_over_binding() {
        let a = Fr::from_u64(2);
        let b = Fr::from_u64(3);
        let mut ra = LazyFoldedRa::<_, Source>::from_rows(vec![a], vec![b], 1).unwrap();
        assert_eq!(
            ra.bind(Fr::from_u64(1)),
            Err(LazyRaError::Table(TableError::NoVariablesLeft))
        );
        assert_eq!(
            ra.bind(Fr::from_u64(1)),
            Err(LazyRaError::Table(TableError::NoVariablesLeft))
        );
        assert_eq!(ra.final_values(), Ok(vec![a]));
    }

    #[test]
    fn rejects_unrepresentable_materialized_column() {
        struct AlwaysHot;

        impl ChunkIndexSource for AlwaysHot {
            fn num_columns(&self) -> usize {
                1
            }

            fn cycles(&self) -> usize {
                1 << (usize::BITS - 1)
            }

            fn index(&self, _: usize, _: usize) -> Option<usize> {
                Some(0)
            }
        }

        assert_eq!(
            LazyFoldedRa::new(vec![vec![Fr::from_u64(1)]], AlwaysHot).err(),
            Some(TableError::Capacity)
        );
    }

    #[test]
    fn two_cycle_constant_tail_rejects_early_extraction() {
        let tail = Fr::from_u64(3);
        let mut ra = LazyFoldedRa::<_, Source>::from_rows(vec![], vec![tail], 2).unwrap();
        assert_eq!(ra.final_values(), Err(TableError::VariablesRemain));
        ra.bind(Fr::from_u64(1)).unwrap();
        assert_eq!(ra.final_values(), Ok(vec![tail]));
    }

    #[test]
    fn invalid_geometry_returns_typed_errors() {
        let source = || Source {
            cycles: 8,
            prefix: 8,
            columns: 1,
        };
        let value = Fr::from_u64(1);
        assert_eq!(
            LazyFoldedRa::<_, Source>::from_rows(vec![], vec![value], 3).err(),
            Some(TableError::CycleDomain)
        );
        assert_eq!(
            LazyFoldedRa::<Fr, _>::new(vec![], source()).err(),
            Some(TableError::ColumnCount)
        );
        assert_eq!(
            LazyFoldedRa::factored(vec![vec![value]], 2, 8, source()).err(),
            Some(TableError::FactorCount)
        );
        assert_eq!(
            LazyBind::new::<Fr>(1, 8, 0, 8, [1].into_iter()),
            Err(TableError::FactorCount)
        );
    }
    #[cfg(feature = "akita")]
    #[test]
    fn constant_tail_binds_match_dense_multilinears_fp128() {
        check::<Prime128Offset6A23801F>();
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "valid selector fixtures")]
mod tests {
    use jolt_field::{Fr, Ring};
    use jolt_poly::EqPolynomial;

    use super::{ChunkIndexSource, LazyFoldedRa};

    struct SelectorRows {
        columns: usize,
    }

    impl ChunkIndexSource for SelectorRows {
        fn num_columns(&self) -> usize {
            self.columns
        }

        fn cycles(&self) -> usize {
            4096
        }

        fn index(&self, column: usize, cycle: usize) -> Option<usize> {
            (!cycle.is_multiple_of(11)).then_some((cycle + column) % 16)
        }
    }

    #[test]
    fn storage_crossover_preserves_factored_selector_evaluations() {
        for factors in [1, 2, 4] {
            for (domain, switching_bind) in [(16, 4), (64, 3), (256, 2), (1024, 1)] {
                let source = SelectorRows {
                    columns: 2 * factors,
                };
                let tables: Vec<Vec<Fr>> = (0..source.columns)
                    .map(|column| {
                        (0..domain)
                            .map(|i| Fr::from_u64((i + column + 1) as u64))
                            .collect()
                    })
                    .collect();
                let mut ra = LazyFoldedRa::factored(tables.clone(), factors, 8, source).unwrap();
                let challenges: Vec<Fr> = (0..12).map(|i| Fr::from_u64(i + 2)).collect();
                for (round, &challenge) in challenges.iter().enumerate() {
                    ra.bind(challenge).unwrap();
                    assert_eq!(
                        matches!(ra, LazyFoldedRa::Dense(_)),
                        round + 1 >= switching_bind,
                        "factors={factors}, domain={domain}, round={round}"
                    );
                }
                let point: Vec<_> = challenges.iter().copied().rev().collect();
                let weights = EqPolynomial::<Fr>::evals(&point, None);
                let source = SelectorRows {
                    columns: 2 * factors,
                };
                for (poly, actual) in ra.final_values().unwrap().into_iter().enumerate() {
                    let expected: Fr = weights
                        .iter()
                        .enumerate()
                        .map(|(cycle, &weight)| {
                            let product: Fr = (0..factors)
                                .map(|factor| {
                                    let column = poly * factors + factor;
                                    source
                                        .index(column, cycle)
                                        .map_or(Fr::from_u64(0), |index| tables[column][index])
                                })
                                .product();
                            weight * product
                        })
                        .sum();
                    assert_eq!(
                        actual, expected,
                        "factors={factors}, domain={domain}, poly={poly}"
                    );
                }
            }
        }
    }
}
