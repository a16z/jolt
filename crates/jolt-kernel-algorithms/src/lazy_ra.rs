//! Lazily bound address-folded one-hot selectors over a per-cycle index source.
//!
//! Dense evaluation of `N` selectors over `T` cycles stores `N × T` field
//! elements. An unbound selector `ra_i(·, j) = eq(r_chunk_i, chunk_i(j))`
//! uses one scale-table lookup per cycle. After `b` lazy binds, the value
//! at index `j` is
//!
//! ```text
//! value(i, j) = Σ_{offset < 2^b} branch_tables[i][offset][index(i, j·2^b + offset)]
//! ```
//!
//! where branch table `offset` is the base scale table pre-scaled by that
//! offset's bound-bit eq weight. Pre-scaling leaves one lookup and one
//! addition per branch in each single-factor gather.
//!
//! The caller sets `max_width`, the largest branch count to retain between
//! binds. The next bind materializes the evaluations. The planner can
//! materialize earlier when doubled branch tables would hold at least as
//! many field elements as the bound dense tables. The branch-table cache
//! threshold selects the fill order during materialization.
//!
//! After `b` binds, a constant suffix starting at cycle `P` needs
//! `ceil(P / 2^b)` explicit evaluations per polynomial and one tail value.
//! Otherwise each polynomial needs `T / 2^b` evaluations. Large families
//! eligible for paired gathers store the evaluations row-major.
//!
//! A polynomial whose base table is too large to tensor out (a virtual RA
//! over a wide lookup-index chunk) is served as the product of `factors`
//! point-mass columns: only its lead column's table carries the branch
//! weights, and every branch multiplies in the trailing columns' unscaled
//! entries.
//!
//! Each gather equals the iterated dense bind `lo + r·(hi − lo)`.

use std::alloc::Layout;

use jolt_field::{Accumulator, JoltField};
use jolt_poly::{bind_prefix_in_place, bind_prefix_rows_in_place, BindingOrder, Polynomial};
#[cfg(feature = "parallel")]
use rayon::prelude::*;

mod paired;

use paired::PAIR_ADDRESSES;
pub use paired::{PairedBranchTables, PairedLoHi};

use crate::TableError;

/// The default maximum retained branch width. The storage crossover in
/// [`LazyBind`] can materialize the family at an earlier bind.
pub const DEFAULT_MAX_WIDTH: usize = 8;

/// Per-cycle hot indices of `N` point-mass columns (one per committed
/// one-hot selector, or `factors` per factored polynomial) over a shared
/// compact backing store (typed witness rows, packed columns).
///
/// # Source contract
///
/// Column and cycle counts, indices, and the suffix start must stay fixed.
/// The suffix start lies in `0..=cycles()`, and each column has the same
/// index throughout that suffix. Calls to `index(i, j)` use
/// `i < num_columns()` and `j < cycles()`. Each hot index must be within
/// its column's base table. Gather and visitor overrides must produce
/// the same values as the defaults, visiting each requested column once.
pub trait ChunkIndexSource: Send + Sync + 'static {
    /// Number of source columns. A factored selector uses one column per factor.
    fn num_columns(&self) -> usize;

    /// The unbound cycle-domain length, a nonzero power of two.
    fn cycles(&self) -> usize;

    /// All columns have a constant index on this suffix. The default retains
    /// the full table for sources that cannot establish such a suffix.
    fn constant_suffix_start(&self) -> usize {
        self.cycles()
    }

    /// The scale-table index of column `i`'s hot address at unbound cycle
    /// `j`; `None` when the cycle is cold for that column.
    fn index(&self, i: usize, j: usize) -> Option<usize>;

    /// Select the uniform base table length required by a specialized gather.
    /// Called once with the first base table's length in a nonempty family.
    /// The source can store that stride. Construction checks every table
    /// against it.
    fn prepare_base_table_len(&mut self, _first_len: usize) -> Option<usize> {
        None
    }

    /// Select `(count, shift)` for the leading packed columns among the
    /// `columns` selected for paired tables. A count of zero disables packed
    /// visits. Otherwise `count <= columns` and `shift + 4 * count <= 128`.
    /// After shifting each row's packed index right by `shift`, its lowest
    /// `count` digits must be the hot indices of columns `0..count` in
    /// most-significant-first order. Preparation disables packed visits
    /// when the count or shift is out of bounds.
    fn paired_packed_layout(&self, _columns: usize) -> (usize, usize) {
        (0, 0)
    }

    /// Visit paired categorical states for the first one or two cycle binds.
    /// Cold rows occupy the final radix digit, distinct from hot address zero.
    ///
    /// # Panics
    ///
    /// Require `columns <= num_columns()`, `width` equal to one or two,
    /// and `row < cycles() / (2 * width)`. Require `radix > 0`, each hot
    /// index below `radix - 1`, and `radix.pow(width)` to fit in `usize`.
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
            let mut weight = 1;
            for branch in 0..width {
                for (side, state) in states.iter_mut().enumerate() {
                    *state += weight
                        * self
                            .index(column, (2 * row + side) * width + branch)
                            .unwrap_or(radix - 1);
                }
                weight *= radix;
            }
            visit(column, states[0], states[1]);
        }
    }

    /// Gather the leading columns at a bound row.
    ///
    /// # Panics
    ///
    /// Require `width > 0`, `width` dividing `cycles()`, and
    /// `row < cycles() / width`. Each column table holds
    /// `width` consecutive blocks of its base table length, including any
    /// length selected by [`Self::prepare_base_table_len`]. The table count fits
    /// the source. Pass one output slice per table, each containing `output_row`.
    /// Packed overrides can require the complete source column set.
    fn gather_values<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [&mut [F]],
        output_row: usize,
    ) where
        Self: Sized,
    {
        for (i, (column, table)) in out.iter_mut().zip(tables).enumerate() {
            let stride = table.len() / width;
            let mut sum = F::Accumulator::default();
            for branch in 0..width {
                if let Some(index) = self.index(i, row * width + branch) {
                    sum.add(table[branch * stride + index]);
                }
            }
            column[output_row] = sum.reduce();
        }
    }

    /// Visit each prepared table column's sum over `BRANCHES` cycles.
    ///
    /// # Panics
    ///
    /// Require `BRANCHES` positive and even, at most the branch count of
    /// the prepared tables, and `start + BRANCHES <= cycles()`. Use the
    /// source for which the tables were prepared, with every hot index below 16.
    fn visit_paired_branches<F: JoltField, const BRANCHES: usize>(
        &self,
        tables: &PairedBranchTables<F>,
        start: usize,
        visit: impl FnMut(usize, F),
    ) where
        Self: Sized,
    {
        tables.visit_indexed(self, 0..tables.columns(), start, BRANCHES / 2, visit);
    }

    /// Gather bound rows `2 * row` and `2 * row + 1`.
    ///
    /// # Panics
    ///
    /// Require `row < cycles() / width / 2` and the width and table layout
    /// of [`Self::gather_values`]. Pass one output pair per table.
    /// Packed overrides can require the complete source column set.
    fn gather_pairs<F: JoltField>(
        &self,
        tables: &[Vec<F>],
        width: usize,
        row: usize,
        out: &mut [(F, F)],
    ) where
        Self: Sized,
    {
        gather_pairs_by_index(self, tables, width, row, out);
    }
}

/// Gather two rows by index.
///
/// # Panics
///
/// Require `width > 0`, `width` dividing `source.cycles()`, and
/// `row < source.cycles() / width / 2`. Pass at most `source.num_columns()`
/// tables in leading column order and one output pair per table. Each table
/// must contain `width` blocks of its base table length, with each hot
/// index below that length.
pub fn gather_pairs_by_index<F: JoltField, S: ChunkIndexSource>(
    source: &S,
    tables: &[Vec<F>],
    width: usize,
    row: usize,
    out: &mut [(F, F)],
) {
    for (i, (out, table)) in out.iter_mut().zip(tables).enumerate() {
        *out = (
            gather(table, width, source, i, 2 * row),
            gather(table, width, source, i, 2 * row + 1),
        );
    }
}

/// How [`LazyFoldedRa::bind`] proceeds from `width` branches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub enum LazyBind {
    /// Double the branch tables and stay lazy.
    Double,
    /// Double the branch tables, then materialize at twice the width.
    DoubleThenMaterialize,
    /// Materialize at the current width, binding each gathered pair, because
    /// the doubled branch tables would hold at least as many field elements as
    /// the dense tables.
    FusedMaterialize,
}

impl LazyBind {
    /// The step for branch tables of `table_lens` entries, in polynomial
    /// order with `factors` tables per polynomial (only each polynomial's
    /// first table doubles). The widths are powers of two with
    /// `width <= max_width`, and the power-of-two cycle domain has at least
    /// two rows at `width`. Both widths can be doubled in `usize`.
    pub fn new(
        width: usize,
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Self, TableError> {
        if !width.is_power_of_two() || width > max_width {
            return Err(TableError::BranchWidth);
        }
        if width > cycles / 2 {
            return Err(TableError::CycleDomain);
        }
        let (polys, lead, trailing) = Self::table_elements(max_width, factors, cycles, table_lens)?;
        Self::at_width(
            width,
            max_width,
            cycles / (2 * width),
            polys,
            lead,
            trailing,
            2,
        )
    }

    /// The branch width and step of the first materializing bind for the
    /// given base tables. Returns `None` when the domain has no such bind.
    pub fn materialization(
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Result<Option<(usize, Self)>, TableError> {
        let (polys, lead, trailing) = Self::table_elements(max_width, factors, cycles, table_lens)?;
        let mut width = 1;
        while width <= cycles / 2 {
            let next_width = 2 * width;
            let step = Self::at_width(
                width,
                max_width,
                cycles / next_width,
                polys,
                lead,
                trailing,
                next_width,
            )?;
            if step != Self::Double {
                return Ok(Some((width, step)));
            }
            width = next_width;
        }
        Ok(None)
    }

    fn table_elements(
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Result<(usize, u128, u128), TableError> {
        if !max_width.is_power_of_two() || max_width > usize::MAX / 2 {
            return Err(TableError::BranchWidth);
        }
        if !cycles.is_power_of_two() {
            return Err(TableError::CycleDomain);
        }
        let columns = table_lens.len();
        if factors == 0 || !columns.is_multiple_of(factors) {
            return Err(TableError::FactorCount);
        }
        let mut lead = 0;
        let mut trailing = 0;
        for (column, len) in table_lens.enumerate() {
            if column.is_multiple_of(factors) {
                lead += len as u128;
            } else {
                trailing += len as u128;
            }
        }
        Ok((columns / factors, lead, trailing))
    }

    fn at_width(
        width: usize,
        max_width: usize,
        rows: usize,
        polys: usize,
        lead: u128,
        trailing: u128,
        copies: usize,
    ) -> Result<Self, TableError> {
        let dense_elements = rows as u128 * polys as u128;
        let branch_elements = lead
            .checked_mul(copies as u128)
            .and_then(|element_count| element_count.checked_add(trailing))
            .ok_or(TableError::Capacity)?;
        Ok(if branch_elements >= dense_elements {
            Self::FusedMaterialize
        } else if width < max_width {
            Self::Double
        } else {
            Self::DoubleThenMaterialize
        })
    }
}

/// `N` address-folded selector polynomials bound `LowToHigh`, lazily until
/// the bind past `max_width` branches (by default the fourth) materializes
/// the explicit prefix, or earlier once doubling the branch tables would cost
/// at least as many field elements as the dense tables.
///
/// # Binding
///
/// Call `bind` once per cycle variable and extract the claims after the last
/// bind. Evaluation indices must lie in the current domain and polynomial
/// indices must be below `num_polys()`. Pair gathers require both rows to
/// fit. `lo_hi_all` takes one output pair per polynomial.
#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField, S: allocative::Allocative")
)]
pub struct LazyFoldedRa<F: JoltField, S> {
    remaining_cycles: usize,
    storage: Storage<F, S>,
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "F: JoltField, S: allocative::Allocative")
)]
enum Storage<F: JoltField, S> {
    /// Up to `log2(max_width)` binds: per-column scale tables plus the compact
    /// index source. Polynomial `i` is the product of columns
    /// `i·factors … (i+1)·factors − 1`; its lead column's table holds the
    /// branch tables (the base table pre-scaled by each bound-bit pattern's
    /// eq weight) in offset-major order. Trailing columns keep their
    /// unscaled base tables.
    Lazy {
        tables: Vec<Vec<F>>,
        /// Bound-bit branch count (`2^binds`: 1, 2, …, `max_width`).
        width: usize,
        materialize_width: usize,
        materialize_step: LazyBind,
        row_major: bool,
        /// Point-mass columns per polynomial.
        factors: usize,
        prefix_len: usize,
        tail: Vec<F>,
        source: S,
    },
    /// Narrow families without a constant-suffix guarantee retain the dense path.
    Dense(Vec<Polynomial<F>>),
    /// Explicit nonconstant evaluations followed by one constant per column.
    Prefix { values: Vec<Vec<F>>, tail: Vec<F> },
    /// `Prefix` stored row-major: `values[row * tail.len() + poly]`. Without a
    /// constant suffix the rows cover the domain and `tail` is never read.
    Rows { values: Vec<F>, tail: Vec<F> },
}

impl<F: JoltField, S> LazyFoldedRa<F, S> {
    /// Construct from row-major prefix evaluations and one tail value per
    /// polynomial. `cycles` is the current power-of-two domain length, and
    /// the last row's flattened index must fit in `usize`.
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
        if !row_offsets_fit(cycles, tail.len()) {
            return Err(TableError::Capacity);
        }
        Ok(Self {
            remaining_cycles: cycles,
            storage: Storage::Rows { values, tail },
        })
    }

    /// Borrow the lazy branch tables, branch width, factor count and source.
    /// Each lead table stores its branch blocks consecutively. Trailing
    /// factor tables each hold one unscaled block.
    pub fn lazy_branches(&self) -> Option<(&[Vec<F>], usize, usize, &S)> {
        match &self.storage {
            Storage::Lazy {
                tables,
                width,
                factors,
                source,
                ..
            } => Some((tables, *width, *factors, source)),
            _ => None,
        }
    }
}

impl<F: JoltField, S: ChunkIndexSource> LazyFoldedRa<F, S> {
    /// One scale table per selector polynomial, in polynomial order, with
    /// [`DEFAULT_MAX_WIDTH`] as the maximum retained branch width.
    pub fn new(tables: Vec<Vec<F>>, source: S) -> Result<Self, TableError> {
        Self::factored(tables, 1, DEFAULT_MAX_WIDTH, source)
    }

    /// One base table per source column, in column order. Each run of
    /// `factors` consecutive columns is one polynomial. The factor count
    /// must be positive and divide the column count. The maximum branch
    /// width must be a power of two that can be doubled in `usize`.
    pub fn factored(
        tables: Vec<Vec<F>>,
        factors: usize,
        max_width: usize,
        mut source: S,
    ) -> Result<Self, TableError> {
        let cycles = source.cycles();
        let columns = tables.len();
        if columns != source.num_columns() {
            return Err(TableError::ColumnCount);
        }
        if let Some(expected) = tables
            .first()
            .and_then(|table| source.prepare_base_table_len(table.len()))
        {
            for (column, table) in tables.iter().enumerate() {
                if table.len() != expected {
                    return Err(TableError::BaseTableLength {
                        column,
                        expected,
                        got: table.len(),
                    });
                }
            }
        }
        let materialization =
            LazyBind::materialization(max_width, factors, cycles, tables.iter().map(Vec::len))?;
        let prefix_len = source.constant_suffix_start();
        if prefix_len > cycles {
            return Err(TableError::PrefixLength);
        }
        let polys = columns / factors;
        if let Some((width, step)) = materialization {
            let next_width = 2 * width;
            let branches = if step == LazyBind::FusedMaterialize {
                width
            } else {
                next_width
            };
            let mut branch_elements = 0usize;
            for (column, table) in tables.iter().enumerate() {
                let copies = if column.is_multiple_of(factors) {
                    branches
                } else {
                    1
                };
                let len = table
                    .len()
                    .checked_mul(copies)
                    .ok_or(TableError::Capacity)?;
                let _ = Layout::array::<F>(len).map_err(|_| TableError::Capacity)?;
                branch_elements = branch_elements
                    .checked_add(len)
                    .ok_or(TableError::Capacity)?;
            }
            // The column-wise materializer uses the total byte count to select its fill order.
            let _ = branch_elements
                .checked_mul(size_of::<F>())
                .ok_or(TableError::Capacity)?;
            if polys != 0 {
                let _ = Layout::array::<F>(prefix_len.div_ceil(next_width))
                    .map_err(|_| TableError::Capacity)?;
                if prefix_len == cycles {
                    let _ =
                        Layout::array::<Polynomial<F>>(polys).map_err(|_| TableError::Capacity)?;
                }
            }
        }
        let (materialize_width, materialize_step) =
            materialization.unwrap_or((max_width, LazyBind::DoubleThenMaterialize));
        let row_major = columns >= ROW_ORDER_MIN_POLYS
            && cycles >= PAIRED_MATERIALIZE_BRANCHES
            && row_offsets_fit(cycles / PAIRED_MATERIALIZE_BRANCHES, columns)
            && prefix_len
                .div_ceil(PAIRED_MATERIALIZE_BRANCHES)
                .checked_mul(columns)
                .is_some_and(|len| Layout::array::<F>(len).is_ok());
        let tail = (0..polys)
            .map(|i| gather_poly(&tables, factors, 1, &source, i, cycles - 1))
            .collect();
        Ok(Self {
            remaining_cycles: cycles,
            storage: Storage::Lazy {
                tables,
                width: 1,
                materialize_width,
                materialize_step,
                row_major,
                factors,
                prefix_len,
                tail,
                source,
            },
        })
    }

    /// Number of selector polynomials, one per group of source columns.
    pub fn num_polys(&self) -> usize {
        match &self.storage {
            Storage::Lazy {
                tables, factors, ..
            } => tables.len() / factors,
            Storage::Dense(polys) => polys.len(),
            Storage::Prefix { values, .. } => values.len(),
            Storage::Rows { tail, .. } => tail.len(),
        }
    }

    /// First constant row in the current, partially bound domain.
    pub fn prefix_len(&self) -> usize {
        match &self.storage {
            Storage::Lazy {
                prefix_len, width, ..
            } => prefix_len.div_ceil(*width),
            Storage::Dense(polys) => polys.first().map_or(0, Polynomial::len),
            Storage::Prefix { values, .. } => values.first().map_or(0, Vec::len),
            Storage::Rows { values, tail } => values.len() / tail.len(),
        }
    }

    /// One value per polynomial on the constant suffix. Dense storage
    /// returns an empty slice. If the explicit prefix covers the current
    /// domain, the stored values do not participate in evaluation.
    pub fn tail_values(&self) -> &[F] {
        match &self.storage {
            Storage::Lazy { tail, .. }
            | Storage::Prefix { tail, .. }
            | Storage::Rows { tail, .. } => tail,
            Storage::Dense(_) => &[],
        }
    }

    /// The current evaluation of polynomial `i` at index `j`.
    ///
    /// # Panics
    ///
    /// Require `i < num_polys()` and `j` below the remaining cycle count.
    #[inline]
    pub fn value(&self, i: usize, j: usize) -> F {
        match &self.storage {
            Storage::Lazy {
                tables,
                width,
                factors,
                source,
                ..
            } => gather_poly(tables, *factors, *width, source, i, j),
            Storage::Dense(polys) => polys[i].evals()[j],
            Storage::Prefix { values, tail, .. } => values[i].get(j).copied().unwrap_or(tail[i]),
            Storage::Rows { values, tail } => {
                values.get(j * tail.len() + i).copied().unwrap_or(tail[i])
            }
        }
    }

    /// The pair of evaluations of polynomial `i` at `2 * row` and `2 * row + 1`.
    ///
    /// # Panics
    ///
    /// Require `i < num_polys()` and `row` below half the remaining cycle count.
    #[inline]
    pub fn lo_hi(&self, i: usize, row: usize) -> (F, F) {
        (self.value(i, 2 * row), self.value(i, 2 * row + 1))
    }

    /// Build paired branch tables for the leading `columns` polynomials.
    /// Returns `None` if the column count or lazy table layout is ineligible.
    pub fn paired_lo_hi(&self, columns: usize) -> Option<PairedLoHi<'_, F, S>> {
        let Storage::Lazy {
            tables,
            width,
            factors: 1,
            source,
            ..
        } = &self.storage
        else {
            return None;
        };
        PairedLoHi::new(tables.get(..columns)?, *width, source)
    }

    /// Write the pair at `row` for each polynomial into `out`.
    ///
    /// # Panics
    ///
    /// Require `row` below half the remaining cycle count and
    /// `out.len() == num_polys()`.
    #[inline]
    pub fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) {
        match &self.storage {
            Storage::Lazy {
                tables,
                width,
                factors,
                source,
                ..
            } => {
                let (width, factors) = (*width, *factors);
                if factors == 1 {
                    source.gather_pairs(tables, width, row, out);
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
            Storage::Dense(polys) => {
                for (out, poly) in out.iter_mut().zip(polys) {
                    let evals = poly.evals();
                    *out = (evals[2 * row], evals[2 * row + 1]);
                }
            }
            Storage::Rows { values, tail } => {
                let columns = tail.len();
                if 2 * row + 1 < values.len() / columns {
                    let lo = &values[2 * row * columns..(2 * row + 1) * columns];
                    let hi = &values[(2 * row + 1) * columns..(2 * row + 2) * columns];
                    for ((out, &lo), &hi) in out.iter_mut().zip(lo).zip(hi) {
                        *out = (lo, hi);
                    }
                } else {
                    for (i, out) in out.iter_mut().enumerate() {
                        *out = (self.value(i, 2 * row), self.value(i, 2 * row + 1));
                    }
                }
            }
            Storage::Prefix { values, tail, .. } => {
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

    /// The fully bound claims in polynomial order.
    pub fn final_values(&self) -> Result<Vec<F>, TableError> {
        if self.remaining_cycles != 1 {
            return Err(TableError::VariablesRemain);
        }
        Ok((0..self.num_polys()).map(|i| self.value(i, 0)).collect())
    }

    /// Bind the next cycle variable low-to-high. Materialize when the
    /// storage crossover in [`LazyBind`] applies or doubling would exceed
    /// the retained width, then use plain multilinear binds.
    pub fn bind(&mut self, challenge: F) -> Result<(), TableError> {
        if self.remaining_cycles == 1 {
            return Err(TableError::NoVariablesLeft);
        }
        self.remaining_cycles /= 2;
        self.storage = match std::mem::replace(&mut self.storage, Storage::Dense(Vec::new())) {
            Storage::Lazy {
                tables,
                width,
                materialize_width,
                materialize_step,
                row_major,
                factors,
                prefix_len,
                tail,
                source,
            } => {
                let next_width = width * 2;
                if width < materialize_width {
                    Storage::Lazy {
                        tables: double_branches(tables, factors, challenge),
                        width: next_width,
                        materialize_width,
                        materialize_step,
                        row_major,
                        factors,
                        prefix_len,
                        tail,
                        source,
                    }
                } else {
                    let cycles = self.remaining_cycles * next_width;
                    // Gather and bind directly before a wide address table would expand.
                    let (tables, branches, bind) = if materialize_step == LazyBind::FusedMaterialize
                    {
                        (tables, width, Some(challenge))
                    } else {
                        (
                            double_branches(tables, factors, challenge),
                            next_width,
                            None,
                        )
                    };
                    let materialized_rows = prefix_len.div_ceil(next_width);
                    let dense = if row_major
                        && can_pair_materialize(&tables, factors, branches, materialized_rows, bind)
                    {
                        Storage::Rows {
                            values: materialize_paired_rows(&tables, &source, materialized_rows),
                            tail,
                        }
                    } else if prefix_len < cycles {
                        Storage::Prefix {
                            values: materialize_values(
                                &tables,
                                factors,
                                &source,
                                branches,
                                materialized_rows,
                                bind,
                            ),
                            tail,
                        }
                    } else {
                        Storage::Dense(materialize(
                            &tables,
                            factors,
                            &source,
                            branches,
                            self.remaining_cycles,
                            bind,
                        ))
                    };
                    crate::mem::drop_in_background_thread(tables);
                    crate::mem::drop_in_background_thread(source);
                    crate::mem::purge_retained_memory(cycles.ilog2() as usize);
                    dense
                }
            }
            Storage::Dense(mut polys) => {
                let bind = |poly: &mut Polynomial<F>| {
                    poly.bind_with_order(challenge, BindingOrder::LowToHigh);
                };
                #[cfg(feature = "parallel")]
                if polys.first().is_some_and(|poly| poly.len() >= 1 << 10) {
                    polys.par_iter_mut().for_each(bind);
                } else {
                    polys.iter_mut().for_each(bind);
                }
                #[cfg(not(feature = "parallel"))]
                polys.iter_mut().for_each(bind);
                Storage::Dense(polys)
            }
            Storage::Prefix { mut values, tail } => {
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
                Storage::Prefix { values, tail }
            }
            Storage::Rows { mut values, tail } => {
                let _ = bind_prefix_rows_in_place(&mut values, challenge, &tail);
                Storage::Rows { values, tail }
            }
        };
        Ok(())
    }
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

/// Doubles every polynomial's branch set for the next bound bit: the first
/// half keeps the existing branches scaled by `1 − challenge` (bit 0), the
/// second half by `challenge` (bit 1) — offset layout
/// `b0 + 2·b1 + 4·b2`, matching the low bits of the original cycle index.
/// Only lead columns carry branches; trailing columns pass through.
///
/// # Panics
///
/// Panics if twice the length of a lead table overflows or exceeds the
/// `Vec<F>` allocation limit. The caller supplies a positive `factors` that
/// divides `tables.len()`.
pub fn double_branches<F: JoltField>(
    tables: Vec<Vec<F>>,
    factors: usize,
    challenge: F,
) -> Vec<Vec<F>> {
    let one_minus = F::one() - challenge;
    let double = |(column, table): (usize, Vec<F>)| -> Vec<F> {
        if !column.is_multiple_of(factors) {
            return table;
        }
        let mut next = Vec::with_capacity(table.len() * 2);
        next.extend(table.iter().map(|value| one_minus * *value));
        next.extend(table.iter().map(|value| challenge * *value));
        next
    };
    #[cfg(feature = "parallel")]
    {
        tables.into_par_iter().enumerate().map(double).collect()
    }
    #[cfg(not(feature = "parallel"))]
    {
        tables.into_iter().enumerate().map(double).collect()
    }
}

/// Materializes branch gathers, optionally fusing the next low-to-high bind
/// to avoid expanding the address tables at the storage crossover.
fn materialize<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    factors: usize,
    source: &S,
    branches: usize,
    len: usize,
    bind: Option<F>,
) -> Vec<Polynomial<F>> {
    materialize_values(tables, factors, source, branches, len, bind)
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
fn materialize_values<F: JoltField, S: ChunkIndexSource>(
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
    ) {
        let Some(first) = columns.first() else {
            return;
        };
        let len = first.len();
        #[cfg(feature = "parallel")]
        if len > ROW_MAJOR_FILL_SPLIT_ROWS {
            let mid = len / 2;
            let (left, right): (Vec<_>, Vec<_>) = columns
                .into_iter()
                .map(|column| column.split_at_mut(mid))
                .unzip();
            let _ = rayon::join(
                || fill(left, start, tables, factors, source, branches),
                || fill(right, start + mid, tables, factors, source, branches),
            );
            return;
        }
        for row in 0..len {
            if factors == 1 {
                source.gather_values(tables, branches, start + row, &mut columns, row);
            } else {
                for (i, column) in columns.iter_mut().enumerate() {
                    column[row] = gather_poly(tables, factors, branches, source, i, start + row);
                }
            }
        }
    }

    if can_pair_materialize(tables, factors, branches, len, bind) {
        return materialize_paired_values(tables, source, len);
    }
    let table_bytes = tables.iter().map(Vec::len).sum::<usize>() * std::mem::size_of::<F>();
    if bind.is_some() || table_bytes > ROW_MAJOR_FILL_MAX_TABLE_BYTES {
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
    fill(columns, 0, tables, factors, source, branches);
    values
}

fn row_offsets_fit(cycles: usize, columns: usize) -> bool {
    (cycles - 1)
        .checked_mul(columns)
        .and_then(|offset| offset.checked_add(columns - 1))
        .is_some()
}

fn can_pair_materialize<F: JoltField>(
    tables: &[Vec<F>],
    factors: usize,
    branches: usize,
    len: usize,
    bind: Option<F>,
) -> bool {
    let paired_bytes = tables.len().saturating_mul(
        PairedBranchTables::<F>::entries(PAIRED_MATERIALIZE_BRANCHES) * std::mem::size_of::<F>(),
    );
    bind.is_none()
        && !tables.is_empty()
        && factors == 1
        && branches == PAIRED_MATERIALIZE_BRANCHES
        && len >= PAIRED_MATERIALIZE_MIN_ROWS
        && paired_bytes <= PAIRED_MATERIALIZE_MAX_BYTES
        && tables
            .iter()
            .all(|table| table.len() == PAIRED_MATERIALIZE_BRANCHES * PAIR_ADDRESSES)
}

fn materialize_paired_values<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    source: &S,
    len: usize,
) -> Vec<Vec<F>> {
    let paired = PairedBranchTables::new(tables, source);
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
    fn fill<F: JoltField, S: ChunkIndexSource>(
        mut out: Vec<&mut [F]>,
        start: usize,
        paired: &PairedBranchTables<F>,
        source: &S,
    ) {
        let len = out[0].len();
        #[cfg(feature = "parallel")]
        if len > ROW_MAJOR_FILL_SPLIT_ROWS {
            let mid = len / 2;
            let (left, right): (Vec<_>, Vec<_>) =
                out.into_iter().map(|c| c.split_at_mut(mid)).unzip();
            let _ = rayon::join(
                || fill(left, start, paired, source),
                || fill(right, start + mid, paired, source),
            );
            return;
        }
        for row in 0..len {
            source.visit_paired_branches::<F, PAIRED_MATERIALIZE_BRANCHES>(
                paired,
                (start + row) * PAIRED_MATERIALIZE_BRANCHES,
                |column, value| out[column][row] = value,
            );
        }
    }
    fill(
        values.iter_mut().map(Vec::as_mut_slice).collect(),
        0,
        &paired,
        source,
    );
    values
}

fn materialize_paired_rows<F: JoltField, S: ChunkIndexSource>(
    tables: &[Vec<F>],
    source: &S,
    len: usize,
) -> Vec<F> {
    let paired = PairedBranchTables::new(tables, source);
    let columns = tables.len();
    #[cfg(feature = "parallel")]
    let mut values: Vec<F> = (0..len * columns)
        .into_par_iter()
        .map(|_| F::zero())
        .collect();
    #[cfg(not(feature = "parallel"))]
    let mut values = vec![F::zero(); len * columns];
    let fill = |(row, out): (usize, &mut [F])| {
        source.visit_paired_branches::<F, PAIRED_MATERIALIZE_BRANCHES>(
            &paired,
            row * PAIRED_MATERIALIZE_BRANCHES,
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
#[expect(clippy::unwrap_used, reason = "checked selector fixtures")]
mod prefix_tests {
    use super::{ChunkIndexSource, LazyBind, LazyFoldedRa, TableError};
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
                        assert_eq!(lazy.value(i, j), *value);
                    }
                }
                let mut pairs = vec![(F::zero(), F::zero()); columns];
                for row in 0..dense[0].len() / 2 {
                    lazy.lo_hi_all(row, &mut pairs);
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
        assert_eq!(ra.bind(Fr::from_u64(1)), Err(TableError::NoVariablesLeft));
        assert_eq!(ra.bind(Fr::from_u64(1)), Err(TableError::NoVariablesLeft));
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
            LazyBind::new(1, 8, 0, 8, [1].into_iter()),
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
#[expect(clippy::unwrap_used, reason = "checked selector fixtures")]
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
            for domain in [16, 64, 256, 1024] {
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
                for &challenge in &challenges {
                    ra.bind(challenge).unwrap();
                }
                let point: Vec<_> = challenges.iter().copied().rev().collect();
                let weights = EqPolynomial::<Fr>::evals(&point, None);
                let source = SelectorRows {
                    columns: 2 * factors,
                };
                let expected: [Fr; 2] = std::array::from_fn(|poly| {
                    weights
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
                        .sum()
                });
                assert_eq!(
                    ra.final_values().unwrap(),
                    expected,
                    "factors={factors}, domain={domain}"
                );
            }
        }
    }
}
