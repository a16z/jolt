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
/// With `n` variables left, `pair(y)` requires `2y + 1` to fit in `usize`
/// and be below `2^n`.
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

    /// `(LT[2y], LT[2y + 1])` under low-to-high pairing.
    #[inline]
    pub fn pair(&self, y: usize) -> (F, F) {
        match &self.tables {
            Tables::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                let lo_len = lt_lo.len();
                let j = 2 * y;
                let hi = j / lo_len;
                let base = lt_hi[hi];
                let scale = eq_hi[hi];
                debug_assert!(lo_len >= 2, "adjacent lo indices share the hi part");
                (
                    base + scale * lt_lo[j % lo_len],
                    base + scale * lt_lo[(j + 1) % lo_len],
                )
            }
            Tables::Dense(table) => (table[2 * y], table[2 * y + 1]),
        }
    }

    /// Bind the next variable, or return an error when the table is scalar.
    pub fn bind(&mut self, r: F) -> Result<(), TableError> {
        self.bind_inner::<true>(r)
    }

    /// Bind the next variable when the round driver guarantees one remains.
    pub fn bind_unchecked(&mut self, r: F) {
        let _ = self.bind_inner::<false>(r);
    }

    fn bind_inner<const CHECK: bool>(&mut self, r: F) -> Result<(), TableError> {
        match &mut self.tables {
            Tables::Split {
                lt_lo,
                lt_hi,
                eq_hi,
            } => {
                bind_pairs(lt_lo, r);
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
                if CHECK && table.len() == 1 {
                    return Err(TableError::NoVariablesLeft);
                }
                bind_pairs(table, r);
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

    /// Extract the scalar after a round driver has bound every variable.
    pub fn final_value_unchecked(&self) -> F {
        match &self.tables {
            Tables::Dense(table) => {
                debug_assert_eq!(table.len(), 1);
                table[0]
            }
            Tables::Split { .. } => unreachable!("variables remain to be bound"),
        }
    }
}

/// In-place low-to-high bind of a raw table:
/// `t[y] ← t[2y] + r·(t[2y+1] − t[2y])`.
/// The input must have an even length of at least two entries.
pub fn bind_pairs<F: JoltField>(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    for y in 0..half {
        let even = table[2 * y];
        table[y] = r.mul_add(table[2 * y + 1] - even, even);
    }
    table.truncate(half);
}

#[cfg(test)]
mod tests {
    use jolt_field::{Fr, One, Zero};

    use super::{SplitLt, TableError};

    #[test]
    fn peak_bytes_rejects_oversized_dimension() {
        assert_eq!(SplitLt::<Fr>::peak_bytes(2 * usize::BITS as usize), None);
    }

    #[test]
    fn rejects_split_lt_lifecycle_misuse() -> Result<(), TableError> {
        let mut lt = SplitLt::new(&[Fr::one()])?;
        assert_eq!(lt.final_value(), Err(TableError::VariablesRemain));
        lt.bind(Fr::one())?;
        assert_eq!(lt.bind(Fr::zero()), Err(TableError::NoVariablesLeft));
        assert_eq!(lt.final_value(), Ok(Fr::zero()));
        Ok(())
    }
}
