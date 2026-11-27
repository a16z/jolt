//! Lazily bound one-hot columns for sumcheck kernels over fields implementing
//! [`JoltField`].
//!
//! [`ChunkIndexSource`] supplies stable table indices. External callers use
//! [`LazyFoldedRa::try_new`] to validate construction.
//!
//! The direct shape materializes every committed selector dense over the
//! cycle domain at prepare: `N × T` field elements, the stage-6b memory wall
//! at scale (the committed instruction RA family alone is `8 × T`). But an
//! unbound selector column is a point mass — `ra_i(·, j)` is
//! `eq(r_chunk_i, chunk_i(j))`, one scale-table lookup per cycle — and the
//! first cycle binds preserve that structure: after `b < 4` binds the bound
//! value at index `j` is the gather
//!
//! ```text
//! value(i, j) = Σ_{offset < 2^b} branch_tables[i][offset][index(i, j·2^b + offset)]
//! ```
//!
//! where branch table `offset` is the base scale table pre-scaled by that
//! offset's bound-bit eq weight (legacy `SharedRaRound1→2→3` pre-scaling).
//! Pre-scaling keeps the round-loop gathers multiplication-free — one table
//! lookup and one addition per branch — because the eq weights are folded
//! into the `N × 2^b × 2^w` tables at bind time (a few thousand entries)
//! instead of multiplied per cycle. By default the fourth bind materializes
//! the explicit prefix and drops the index source. If the source establishes
//! a constant suffix starting at `P`, each polynomial holds `ceil(P/16)`
//! elements and one implicit tail value; otherwise it holds `T/16`. Families
//! of at least `ROW_ORDER_MIN_POLYS` paired-eligible polynomials store those
//! elements row-major in one vector instead of one vector each. Low-bit binding
//! preserves a constant suffix and rounds its boundary upward. A consumer
//! whose base tables are too large to stay cache-resident materializes a bind
//! earlier, at branch width eight (`max_width`). Large address domains switch
//! sooner when expanding the branch tables would cost at least as many field
//! elements as the bound dense tables.
//! The default bind requests retained-memory purging; an explicit
//! [`RetainedMemoryPolicy`] can skip that request.
//!
//! A polynomial whose base table is too large to tensor out (a virtual RA
//! over a wide lookup-index chunk) is served as the product of `factors`
//! point-mass columns: only its lead column's table carries the branch
//! weights, and every branch multiplies in the trailing columns' unscaled
//! entries — `factors − 1` multiplications per branch.
//!
//! Byte parity: every gathered value is the same polynomial of the same
//! table entries and challenges as the iterated `lo + r·(hi − lo)` dense
//! bind — identical monomials, exact field algebra (pre-scaling only
//! reassociates the weight product) — so round messages and output claims
//! are bit-identical. The consumers' in-module parity tests pin this
//! against the naive dense path.

#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_field::{Accumulator, JoltField};
use jolt_poly::{bind_prefix_in_place, bind_prefix_rows_in_place, BindingOrder, Polynomial};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::OnceLock;
use thiserror::Error;

mod paired;

pub(crate) use paired::PairedBranchTables;
use paired::{PairedLoHi, PAIR_ADDRESSES};

/// The default widest lazy branch set: the fourth bind materializes `T/16`.
pub(super) const DEFAULT_MAX_WIDTH: usize = 8;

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

    /// Optional exclusive bound on every index of column `i`.
    ///
    /// `Some(bound)` promises every returned `Some(index)` has `index < bound`.
    /// Construction trusts this promise without scanning; a false promise can
    /// cause reads to panic or access an entry of another branch table.
    fn index_bound(&self, _i: usize) -> Option<usize> {
        None
    }

    /// Visit `(column, lo, hi)` for each of the first `columns` columns.
    /// For width one or two, encode each side's branch indices in radix
    /// `radix`, least significant branch first. Use digit `radix - 1`
    /// for cold rows and reserve smaller digits for hot indices.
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

    /// Write each column's gathered value at `row` into its `output_row` slot.
    /// Each table contains `width` equally sized branch tables in branch order.
    /// A hot index selects from its branch table and a cold index adds zero.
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

    /// Visit each column once with its sum over the `BRANCHES` consecutive
    /// source rows starting at `start`. Visit order may vary. The prepared
    /// tables use 16 hot indices per branch and a separate cold entry.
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

    /// Write the gathered values at `2 * row` and `2 * row + 1` for every
    /// output column, using the same branch layout as [`Self::gather_values`].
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

pub(super) fn gather_pairs_by_index<F: JoltField, S: ChunkIndexSource>(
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
pub(super) enum LazyBind {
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
    /// first table doubles), over `cycles` cycles at `width` of at most
    /// `max_width` branches. A dense element count past `usize` saturates:
    /// it exceeds every branch table that fits in memory.
    pub(super) fn new(
        width: usize,
        max_width: usize,
        factors: usize,
        cycles: usize,
        table_lens: impl ExactSizeIterator<Item = usize>,
    ) -> Self {
        let dense_elements = (cycles / (2 * width)).saturating_mul(table_lens.len() / factors);
        let branch_elements = table_lens
            .enumerate()
            .map(|(column, len)| len * if column.is_multiple_of(factors) { 2 } else { 1 })
            .sum::<usize>();
        if branch_elements >= dense_elements {
            Self::FusedMaterialize
        } else if width < max_width {
            Self::Double
        } else {
            Self::DoubleThenMaterialize
        }
    }
}

/// Construction failure for lazily bound one-hot columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum LazyRaError {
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
    #[error("column {column}, cycle {cycle}: index {index} exceeds table length {len}")]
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
}

/// Allocator policy when a lazy family releases its tables and index source.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RetainedMemoryPolicy {
    /// Queue destruction, then request allocator pressure relief for large domains.
    #[default]
    Purge,
    /// Queue destruction and leave released allocations available for reuse.
    Retain,
}

/// `N` address-folded selector polynomials bound `LowToHigh`, lazily until
/// the bind past `max_width` branches (by default the fourth) materializes
/// the explicit prefix, or earlier at the branch-table storage crossover.
///
/// Polynomial `i` initially equals the product of its `factors` point-mass
/// columns, each with value `tables[c][source.index(c, j)]`, or zero for `None`.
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
    /// Dense polynomials after the bind past the configured branch width.
    Dense(LazyRaDense<F>),
    /// Explicit nonconstant evaluations followed by a constant suffix.
    Prefix(LazyRaPrefix<F>),
    /// `Prefix` stored row-major, for wide families.
    Rows(LazyRaRows<F>),
}

/// Opaque branch tables and stable source of a lazy one-hot column family.
///
/// Instances are produced by [`LazyFoldedRa::try_new`] and its binds.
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
    pub(crate) tables: Vec<Vec<F>>,
    /// Bound-bit branch count (`2^binds`: 1, 2, …, `max_width`).
    pub(crate) width: usize,
    /// The widest lazy branch set; the next bind materializes dense.
    pub(crate) max_width: usize,
    /// Point-mass columns per polynomial.
    pub(crate) factors: usize,
    pub(crate) prefix_len: usize,
    tail: OnceLock<Vec<F>>,
    pub(crate) source: S,
}

/// Opaque dense polynomials reached after the configured switching bind.
#[cfg_attr(
    feature = "allocative",
    derive(Allocative),
    allocative(bound = "F: JoltField")
)]
pub struct LazyRaDense<F: JoltField> {
    polys: Vec<Polynomial<F>>,
}

/// Opaque prefix columns reached after the configured switching bind.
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

/// Opaque row-major prefix columns reached after the configured switching bind:
/// `values[row * tail.len() + poly]`. Without a constant suffix the rows cover
/// the domain and `tail` is never read.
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
    pub(crate) fn new(values: Vec<F>, tail: Vec<F>, len: usize) -> Self {
        Self { values, tail, len }
    }
}

impl<F: JoltField> LazyRaDense<F> {
    pub(crate) fn new(polys: Vec<Polynomial<F>>) -> Self {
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

impl<F: JoltField, S: ChunkIndexSource> LazyFoldedRa<F, S> {
    /// One scale table per selector polynomial, in polynomial order; the
    /// fourth bind materializes dense unless the storage crossover occurs earlier.
    pub(crate) fn new(tables: Vec<Vec<F>>, source: S) -> Self {
        Self::factored(tables, 1, DEFAULT_MAX_WIDTH, source)
    }

    /// One base table per column, in column order; each run of `factors`
    /// consecutive columns is one polynomial. The bind past branch width
    /// `max_width` (a power of two) materializes dense.
    pub(crate) fn factored(
        tables: Vec<Vec<F>>,
        factors: usize,
        max_width: usize,
        source: S,
    ) -> Self {
        debug_assert_eq!(tables.len(), source.num_columns());
        debug_assert!(factors > 0 && tables.len().is_multiple_of(factors));
        debug_assert!(max_width.is_power_of_two());
        let prefix_len = source.constant_suffix_start();
        assert!(prefix_len <= source.cycles());
        Self::Lazy(LazyRaBranches {
            tables,
            width: 1,
            max_width,
            factors,
            prefix_len,
            tail: OnceLock::new(),
            source,
        })
    }

    /// Validate tables and their stable index source before constructing columns.
    ///
    /// Checks the table count, a nonzero column count, a power-of-two cycle
    /// count, and the suffix boundary, then each column's indices in order.
    /// A supplied [`ChunkIndexSource::index_bound`] is trusted
    /// and avoids a scan; otherwise the least out-of-range cycle is reported.
    /// Tables need no particular length, and an empty table is accepted when
    /// its column has no index. Stability of the source and the truth of its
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
        Ok(Self::new(tables, source))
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

    /// First constant row in the current, partially bound domain.
    pub(crate) fn prefix_len(&self) -> usize {
        match self {
            Self::Lazy(LazyRaBranches {
                prefix_len, width, ..
            }) => prefix_len.div_ceil(*width),
            Self::Dense(LazyRaDense { polys, .. }) => polys.first().map_or(0, Polynomial::len),
            Self::Prefix(LazyRaPrefix { values, .. }) => values.first().map_or(0, Vec::len),
            Self::Rows(LazyRaRows { values, tail, .. }) => values.len() / tail.len(),
        }
    }

    pub(crate) fn tail_values(&self) -> &[F] {
        match self {
            Self::Lazy(branches) => branches
                .tail
                .get_or_init(|| gather_tails(&branches.tables, branches.factors, &branches.source)),
            Self::Prefix(LazyRaPrefix { tail, .. }) | Self::Rows(LazyRaRows { tail, .. }) => tail,
            Self::Dense(_) => &[],
        }
    }

    /// The current (bound) evaluation of polynomial `i` at index `j` —
    /// exactly the value a dense representation would hold after the same
    /// binds.
    ///
    /// Requires `i < num_polys()` and `j` below the current length. These
    /// conditions are not explicitly checked; invalid indices may panic.
    #[inline]
    pub fn value(&self, i: usize, j: usize) -> F {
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

    /// The `(lo, hi) = (value(i, 2·row), value(i, 2·row + 1))` pair the
    /// round messages consume.
    ///
    /// Requires `i < num_polys()` and `row` below half the current length,
    /// without an explicit precondition check.
    #[inline]
    pub fn lo_hi(&self, i: usize, row: usize) -> (F, F) {
        (self.value(i, 2 * row), self.value(i, 2 * row + 1))
    }

    /// The leading `columns` polynomials' `(lo, hi)` pairs through paired
    /// branch tables, when [`PairedLoHi`] admits this single-factor lazy set.
    pub(crate) fn paired_lo_hi(&self, columns: usize) -> Option<PairedLoHi<'_, F, S>> {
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
        PairedLoHi::new(&tables[..columns], *width, source)
    }

    /// Write every polynomial's pair at `row` in polynomial order.
    /// Requires `out.len() == num_polys()` and `row` below half the current length.
    #[inline]
    pub fn lo_hi_all(&self, row: usize, out: &mut [(F, F)]) {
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
                        *out = (self.value(i, 2 * row), self.value(i, 2 * row + 1));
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
    /// Returns false without mutation when the family is already bound or the
    /// requested polynomials are repeated or out of range. Only the lead factor
    /// carries each scale, so the product is scaled once.
    pub fn try_scale_initial_polynomials(&mut self, scales: &[(usize, F)]) -> bool {
        let Self::Lazy(branches) = self else {
            return false;
        };
        if branches.width != 1
            || scales.iter().enumerate().any(|(index, (polynomial, _))| {
                *polynomial >= branches.tables.len() / branches.factors
                    || scales[..index].iter().any(|(other, _)| other == polynomial)
            })
        {
            return false;
        }
        for &(polynomial, scale) in scales {
            if let Some(tail) = branches.tail.get_mut() {
                tail[polynomial] *= scale;
            }
            for value in &mut branches.tables[polynomial * branches.factors] {
                *value *= scale;
            }
        }
        true
    }

    /// Return the remaining value of each fully bound polynomial in order.
    /// Before the last bind, returns entry zero of each current polynomial.
    pub fn final_values(&self) -> Vec<F> {
        (0..self.num_polys()).map(|i| self.value(i, 0)).collect()
    }

    /// Bind the next cycle variable `LowToHigh`: re-scale the branch tables
    /// until the bind past `max_width` materializes dense, then use plain
    /// multilinear binds.
    ///
    /// # Panics
    ///
    /// Panics in release builds if all `log2(cycles())` variables are bound.
    pub fn bind(&mut self, challenge: F) {
        self.bind_with_memory_policy(challenge, RetainedMemoryPolicy::Purge);
    }

    /// Bind with an explicit allocator policy at the lazy-to-dense transition.
    ///
    /// The policy controls whether materialization requests allocator pressure
    /// relief. The polynomial values and background destruction follow
    /// [`Self::bind`].
    ///
    /// # Panics
    ///
    /// Panics if every cycle variable has already been bound.
    pub fn bind_with_memory_policy(&mut self, challenge: F, policy: RetainedMemoryPolicy) {
        let has_round = match self {
            Self::Lazy(branches) => branches.width < branches.source.cycles(),
            Self::Dense(dense) => dense.polys.first().is_none_or(|poly| poly.len() > 1),
            Self::Prefix(prefix) => prefix.len > 1,
            Self::Rows(rows) => rows.len > 1,
        };
        assert!(has_round, "no variables left to bind");

        *self = match std::mem::replace(self, Self::Dense(LazyRaDense::new(Vec::new()))) {
            Self::Lazy(LazyRaBranches {
                tables,
                width,
                max_width,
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
                let step = LazyBind::new(
                    width,
                    max_width,
                    factors,
                    source.cycles(),
                    tables.iter().map(Vec::len),
                );
                if step == LazyBind::Double {
                    Self::Lazy(LazyRaBranches {
                        tables: double_branches(tables, factors, challenge),
                        width: next_width,
                        max_width,
                        factors,
                        prefix_len,
                        tail: OnceLock::from(tail),
                        source,
                    })
                } else {
                    let log_t = source.cycles().ilog2() as usize;
                    // Gather and bind directly before a wide address table would expand.
                    let (tables, branches, bind) = if step == LazyBind::FusedMaterialize {
                        (tables, width, Some(challenge))
                    } else {
                        (
                            double_branches(tables, factors, challenge),
                            next_width,
                            None,
                        )
                    };
                    let materialized_rows = prefix_len.div_ceil(next_width);
                    let dense = if tables.len() >= ROW_ORDER_MIN_POLYS
                        && can_pair_materialize(&tables, factors, branches, materialized_rows, bind)
                    {
                        Self::Rows(LazyRaRows {
                            values: materialize_paired_rows(&tables, &source, materialized_rows),
                            tail,
                            len: source.cycles() / next_width,
                        })
                    } else if prefix_len < source.cycles() {
                        Self::Prefix(LazyRaPrefix {
                            values: materialize_values(
                                &tables,
                                factors,
                                &source,
                                branches,
                                prefix_len.div_ceil(next_width),
                                bind,
                            ),
                            tail,
                            len: source.cycles() / next_width,
                        })
                    } else {
                        Self::Dense(LazyRaDense::new(materialize(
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

/// Doubles every polynomial's branch set for the next bound bit: the first
/// half keeps the existing branches scaled by `1 − challenge` (bit 0), the
/// second half by `challenge` (bit 1) — offset layout
/// `b0 + 2·b1 + 4·b2`, matching the low bits of the original cycle index.
/// Only lead columns carry branches; trailing columns pass through.
pub(super) fn double_branches<F: JoltField>(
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
    bind: Option<F>,
) -> Vec<Polynomial<F>> {
    debug_assert!(source.cycles() >= branches);
    let len = source.cycles() / branches / if bind.is_some() { 2 } else { 1 };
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
    fn fill<F: JoltField, S: ChunkIndexSource>(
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
                || fill(left, start, paired, source, workers / 2),
                || fill(right, start + mid, paired, source, workers - workers / 2),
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
    // Bound temporary column descriptors by available workers, not trace length.
    fill(
        values.iter_mut().map(Vec::as_mut_slice).collect(),
        0,
        &paired,
        source,
        #[cfg(feature = "parallel")]
        rayon::current_num_threads(),
    );
    values
}

fn materialize_paired_rows<F: JoltField, S: ChunkIndexSource>(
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
mod prefix_tests {
    use super::{ChunkIndexSource, LazyFoldedRa};
    #[cfg(feature = "akita")]
    use jolt_field::Prime128Offset6A23801F;
    use jolt_field::{Fr, JoltField};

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
            let mut lazy = LazyFoldedRa::new(tables, source);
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
                lazy.bind(challenge);
            }
        }
    }
    #[test]
    fn constant_tail_binds_match_dense_multilinears() {
        check::<Fr>();
    }
    #[cfg(feature = "akita")]
    #[test]
    fn constant_tail_binds_match_dense_multilinears_fp128() {
        check::<Prime128Offset6A23801F>();
    }
}

#[cfg(test)]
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
                let mut ra = LazyFoldedRa::factored(tables.clone(), factors, 8, source);
                let challenges: Vec<Fr> = (0..12).map(|i| Fr::from_u64(i + 2)).collect();
                for (round, &challenge) in challenges.iter().enumerate() {
                    ra.bind(challenge);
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
                for (poly, actual) in ra.final_values().into_iter().enumerate() {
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
