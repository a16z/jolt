//! Less-than tables bound low-to-high from split high and low halves.

use jolt_field::JoltField;
use jolt_poly::{EqPolynomial, LtPolynomial};

/// `LT(·, r) + constant` served from split tables and bound low-to-high
/// (legacy `LtPolynomial` port).
///
/// Big-endian index `j = j_hi ‖ j_lo` with `r = r_hi ‖ r_lo`:
/// `LT(j, r) = LT(j_hi, r_hi) + eq(j_hi, r_hi) · LT(j_lo, r_lo)`, so an
/// additive constant folds into the `~√T` hi table and low-to-high binding
/// touches only `lt_lo`; once the lo variables are exhausted the lo scalar
/// folds into `lt_hi` and binding continues densely. Values equal the dense
/// `LtPolynomial::evaluations(r)` table (plus the constant) bound identically
/// — binding acts linearly on the `j_lo` tensor factor. (jolt-poly's
/// `LtPolynomial` binds high-to-low only, so the low-to-high variant lives
/// here.)
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub enum SplitLt<F> {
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

    /// Bytes the tables hold at their largest over `vars >= 2` variables, or
    /// `None` past `usize::MAX`: the three split tables, then the dense table
    /// the last `lt_lo` bind builds beside them, `lt_lo` keeping its capacity.
    pub fn peak_bytes(vars: usize) -> Option<usize> {
        let hi = 1usize << (vars - Self::lo_vars(vars));
        (1usize << Self::lo_vars(vars))
            .checked_add(hi.checked_mul(3)?)?
            .checked_mul(size_of::<F>())
    }

    pub fn new(r_cycle: &[F]) -> Self {
        Self::new_plus_constant(r_cycle, F::zero())
    }

    /// `LT(·, r_cycle) + constant` — the constant rides in the hi table.
    pub fn new_plus_constant(r_cycle: &[F], constant: F) -> Self {
        let mid = Self::lo_vars(r_cycle.len());
        let (r_hi, r_lo) = r_cycle.split_at(r_cycle.len() - mid);
        if r_lo.is_empty() {
            return Self::Dense(
                LtPolynomial::evaluations(r_hi)
                    .into_iter()
                    .map(|lt| lt + constant)
                    .collect(),
            );
        }
        Self::Split {
            lt_lo: LtPolynomial::evaluations(r_lo),
            lt_hi: LtPolynomial::evaluations(r_hi)
                .into_iter()
                .map(|lt| lt + constant)
                .collect(),
            eq_hi: EqPolynomial::<F>::evals(r_hi, None),
        }
    }

    /// `(LT[2y], LT[2y + 1])` under low-to-high pairing.
    #[inline]
    pub fn pair(&self, y: usize) -> (F, F) {
        match self {
            Self::Split {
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
            Self::Dense(table) => (table[2 * y], table[2 * y + 1]),
        }
    }

    pub fn bind(&mut self, r: F) {
        match self {
            Self::Split {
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
                    *self = Self::Dense(dense);
                }
            }
            Self::Dense(table) => bind_pairs(table, r),
        }
    }

    pub fn final_value(&self) -> F {
        match self {
            Self::Dense(table) => {
                debug_assert_eq!(table.len(), 1);
                table[0]
            }
            Self::Split { .. } => unreachable!("split state always has lo variables to bind"),
        }
    }
}

/// In-place low-to-high bind of a raw table:
/// `t[y] ← t[2y] + r·(t[2y+1] − t[2y])`.
pub fn bind_pairs<F: JoltField>(table: &mut Vec<F>, r: F) {
    let half = table.len() / 2;
    for y in 0..half {
        let even = table[2 * y];
        table[y] = r.mul_add(table[2 * y + 1] - even, even);
    }
    table.truncate(half);
}
