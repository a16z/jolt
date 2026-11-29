//! Lazy one-hot selector tables, split less-than tables, and memory release.

use std::error::Error;
use std::fmt::{Display, Formatter, Result};

pub mod lazy_ra;
pub mod mem;
pub mod split_lt;

/// Invalid geometry or binding state for a kernel table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    /// The cycle count is zero or is not a power of two, or the requested
    /// planner step has fewer than two remaining cycles.
    CycleDomain,
    /// A branch width is outside the supported powers of two, or the
    /// current width exceeds the retained maximum.
    BranchWidth,
    /// The factor count is zero or does not divide the number of base tables.
    FactorCount,
    /// The number of base tables differs from the number of source columns.
    ColumnCount,
    /// A base table has a different length from the source's prepared stride.
    BaseTableLength {
        column: usize,
        expected: usize,
        got: usize,
    },
    /// The explicit prefix extends past the cycle domain.
    PrefixLength,
    /// Row-major input has no polynomials or contains an incomplete row.
    RowShape,
    /// A planned allocation, dimension, or flattened index is unrepresentable.
    Capacity,
    /// A bind was requested after every variable was bound.
    NoVariablesLeft,
    /// A final value was requested before every variable was bound.
    VariablesRemain,
}

impl Display for TableError {
    fn fmt(&self, f: &mut Formatter<'_>) -> Result {
        let message = match self {
            Self::CycleDomain => "invalid cycle domain",
            Self::BranchWidth => "invalid branch width",
            Self::FactorCount => "invalid selector factor count",
            Self::ColumnCount => "table count differs from source column count",
            Self::BaseTableLength {
                column,
                expected,
                got,
            } => {
                return write!(
                    f,
                    "base table {column} has {got} entries, expected {expected}"
                );
            }
            Self::PrefixLength => "prefix exceeds the cycle domain",
            Self::RowShape => "values must contain complete rows for a nonempty family",
            Self::Capacity => "table dimensions exceed capacity",
            Self::NoVariablesLeft => "no variables left to bind",
            Self::VariablesRemain => "variables remain to be bound",
        };
        f.write_str(message)
    }
}

impl Error for TableError {}
