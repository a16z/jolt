//! Lazy one-hot selector tables, split less-than tables, and memory release.

use std::error::Error;
use std::fmt::{Display, Formatter, Result};

pub mod lazy_ra;
pub mod mem;
pub mod split_lt;

/// Invalid geometry or binding state for a kernel table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableError {
    CycleDomain,
    BranchWidth,
    FactorCount,
    ColumnCount,
    BaseTableLength {
        column: usize,
        expected: usize,
        got: usize,
    },
    PrefixLength,
    RowShape,
    Capacity,
    NoVariablesLeft,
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
