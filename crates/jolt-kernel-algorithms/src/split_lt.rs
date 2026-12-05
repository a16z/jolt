//! Less-than tables bound low-to-high from split high and low halves.

use std::alloc::Layout;

use jolt_field::JoltField;
use jolt_poly::{EqPolynomial, LtPolynomial};

use crate::TableError;

/// `LT(·, r) + constant` stored in split tables and bound low-to-high.
///
/// Big-endian index `j = j_hi ‖ j_lo` with `r = r_hi ‖ r_lo`:
/// `LT(j, r) = LT(j_hi, r_hi) + eq(j_hi, r_hi) · LT(j_lo, r_lo)`.
/// Low-to-high binding acts on `lt_lo` until one entry remains, then folds
/// that entry into `lt_hi` and continues on the resulting dense table.
///
/// # Binding
///
/// Bind once per variable, then extract the single value.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub struct SplitLt<F> {
    tables: Tables<F>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum Tables<F> {
    Split {
        lt_lo: Vec<F>,
        lt_hi: Vec<F>,
        eq_hi: Vec<F>,
    },
    Dense(Vec<F>),
}

impl<F: JoltField> SplitLt<F> {
    /// Variables of `lt_lo` over a `vars`-variable point; `lt_hi` and
    /// `eq_hi` take the rest.
    const fn lo_vars(vars: usize) -> usize {
        vars / 2
    }

    fn half_lengths(vars: usize) -> Option<(usize, usize)> {
        let _ = 1usize.checked_shl(u32::try_from(vars).ok()?)?;
        let lo_vars = Self::lo_vars(vars);
        let lo = 1usize.checked_shl(u32::try_from(lo_vars).ok()?)?;
        let hi = 1usize.checked_shl(u32::try_from(vars - lo_vars).ok()?)?;
        Some((lo, hi))
    }

    /// Bytes the tables hold at their largest over `vars >= 2` variables, or
    /// `None` past `usize::MAX`: the three split tables, then the dense table
    /// the last `lt_lo` bind builds beside them, `lt_lo` keeping its capacity.
    pub fn peak_bytes(vars: usize) -> Option<usize> {
        let (lo, hi) = Self::half_lengths(vars)?;
        lo.checked_add(hi.checked_mul(3)?)?
            .checked_mul(size_of::<F>())
    }

    /// Build `LT(·, r_cycle)` from a point in most-significant-first order.
    /// The empty point gives the constant zero. Each half's evaluation table
    /// must fit a vector layout and the allocations must fit available memory.
    pub fn new(r_cycle: &[F]) -> Result<Self, TableError> {
        Self::new_plus_constant(r_cycle, F::zero())
    }

    /// Build `LT(·, r_cycle) + constant` from a most-significant-first point.
    /// The empty point gives `constant`. The allocation requirements are the
    /// same as for [`Self::new`].
    pub fn new_plus_constant(r_cycle: &[F], constant: F) -> Result<Self, TableError> {
        let mid = Self::lo_vars(r_cycle.len());
        let (r_hi, r_lo) = r_cycle.split_at(r_cycle.len() - mid);
        let (_, hi_len) = Self::half_lengths(r_cycle.len()).ok_or(TableError::Capacity)?;
        let _ = Layout::array::<F>(hi_len).map_err(|_| TableError::Capacity)?;
        let tables = if r_lo.is_empty() {
            Tables::Dense(
                LtPolynomial::evaluations(r_hi)
                    .into_iter()
                    .map(|lt| lt + constant)
                    .collect(),
            )
        } else {
            Tables::Split {
                lt_lo: LtPolynomial::evaluations(r_lo),
                lt_hi: LtPolynomial::evaluations(r_hi)
                    .into_iter()
                    .map(|lt| lt + constant)
                    .collect(),
                eq_hi: EqPolynomial::<F>::evals(r_hi, None),
            }
        };
        Ok(Self { tables })
    }

    /// Read the two adjacent evaluations in pair `y` for a low-to-high round.
    #[inline]
    pub fn pair(&self, y: usize) -> Result<(F, F), TableError> {
        match &self.tables {
            Tables::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                let lo_pairs = lt_lo.len() / 2;
                let hi = y / lo_pairs;
                let base = *lt_hi.get(hi).ok_or_else(|| TableError::PairOutOfRange {
                    row: y,
                    pairs: lt_hi.len() * lo_pairs,
                })?;
                let scale = eq_hi[hi];
                let lo = 2 * (y % lo_pairs);
                Ok((base + scale * lt_lo[lo], base + scale * lt_lo[lo + 1]))
            }
            Tables::Dense(table) => {
                let pairs = table.as_chunks::<2>().0;
                let &[lo, hi] = pairs.get(y).ok_or(TableError::PairOutOfRange {
                    row: y,
                    pairs: pairs.len(),
                })?;
                Ok((lo, hi))
            }
        }
    }

    /// Bind the next variable, or return an error when the table is scalar.
    pub fn bind(&mut self, r: F) -> Result<(), TableError> {
        match &mut self.tables {
            Tables::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                bind_pairs(lt_lo, r)?;
                if lt_lo.len() == 1 {
                    let lo_scalar = lt_lo[0];
                    let dense: Vec<F> = lt_hi
                        .iter()
                        .zip(eq_hi.iter())
                        .map(|(&lt, &eq)| lt + eq * lo_scalar)
                        .collect();
                    self.tables = Tables::Dense(dense);
                }
            }
            Tables::Dense(table) => {
                bind_pairs(table, r)?;
            }
        }
        Ok(())
    }

    /// Extract the scalar after every variable is bound.
    pub fn final_value(&self) -> Result<F, TableError> {
        match &self.tables {
            Tables::Dense(table) if table.len() == 1 => Ok(table[0]),
            _ => Err(TableError::VariablesRemain),
        }
    }
}

/// In-place low-to-high bind of a raw table:
/// `t[y] ← t[2y] + r·(t[2y+1] − t[2y])`.
/// The input must have an even length of at least two entries.
pub fn bind_pairs<F: JoltField>(table: &mut Vec<F>, r: F) -> Result<(), TableError> {
    if table.len() < 2 {
        return Err(TableError::NoVariablesLeft);
    }
    if !table.len().is_multiple_of(2) {
        return Err(TableError::RowShape);
    }
    let half = table.len() / 2;
    for y in 0..half {
        let even = table[2 * y];
        table[y] = r.mul_add(table[2 * y + 1] - even, even);
    }
    table.truncate(half);
    Ok(())
}

#[cfg(test)]
mod tests {
    use jolt_field::{Fr, One, Ring, Zero};

    use super::{bind_pairs, SplitLt, TableError};

    #[test]
    fn peak_bytes_rejects_oversized_dimension() {
        assert_eq!(SplitLt::<Fr>::peak_bytes(2 * usize::BITS as usize), None);
    }

    #[test]
    fn rejects_split_lt_lifecycle_misuse() -> Result<(), TableError> {
        let mut scalar = SplitLt::new_plus_constant(&[], Fr::one())?;
        assert_eq!(scalar.bind(Fr::zero()), Err(TableError::NoVariablesLeft));
        assert_eq!(scalar.final_value(), Ok(Fr::one()));

        let mut split = SplitLt::new(&[Fr::one(), Fr::one()])?;
        assert_eq!(split.final_value(), Err(TableError::VariablesRemain));
        split.bind(Fr::one())?;
        assert_eq!(split.final_value(), Err(TableError::VariablesRemain));
        split.bind(Fr::one())?;
        assert_eq!(split.final_value(), Ok(Fr::zero()));
        Ok(())
    }

    #[test]
    fn split_lt_pair_checks_both_storage_layouts() -> Result<(), TableError> {
        let mut table = SplitLt::new(&[Fr::one(), Fr::one()])?;
        for pairs in [2, 1, 0] {
            for row in [0, 1, 2, usize::MAX / 2, usize::MAX] {
                let actual = table.pair(row);
                if row < pairs {
                    assert!(actual.is_ok());
                } else {
                    assert_eq!(actual, Err(TableError::PairOutOfRange { row, pairs }));
                }
            }
            if pairs != 0 {
                table.bind(Fr::one())?;
            }
        }
        Ok(())
    }

    #[test]
    fn split_lt_pair_binding_checks_complete_rows() {
        for len in 0..16 {
            let original: Vec<_> = (0..len).map(Fr::from_u64).collect();
            let mut table = original.clone();
            let result = bind_pairs(&mut table, Fr::one());
            if len < 2 {
                assert_eq!(result, Err(TableError::NoVariablesLeft));
            } else if len % 2 == 1 {
                assert_eq!(result, Err(TableError::RowShape));
            } else {
                assert_eq!(result, Ok(()));
                assert!(table
                    .iter()
                    .copied()
                    .eq(original.iter().copied().skip(1).step_by(2)));
                continue;
            }
            assert_eq!(table, original);
        }
    }
}
