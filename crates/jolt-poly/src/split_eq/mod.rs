mod gruen;
mod recovery;
mod tensor;
pub use gruen::{GruenRound, GruenRoundMut, GruenSplitEqPolynomial};
pub use recovery::{gruen_mul_linear, gruen_recover_endpoint, PreparedLinearRecovery};
pub use tensor::TensorEqTable;

/// The split of `num_vars` equality variables that [`split_eq_vars`]
/// returns: the `high = num_vars / 2` most significant variables and the
/// `low` rest. [`TensorEqTable::new`] tables the high variables as its outer
/// factor and the low ones as its inner factor. [`GruenSplitEqPolynomial`]
/// leaves the variable it binds first out of both tables. Bound low-to-high,
/// `e_out` holds the high variables and `e_in` all low ones but the last.
/// Bound high-to-low, `e_in` holds the `high` variables after the first and
/// `e_out` the remaining `low - 1`.
#[derive(Clone, Copy, Debug)]
pub struct SplitEqVars {
    pub high: usize,
    pub low: usize,
}

pub const fn split_eq_vars(num_vars: usize) -> SplitEqVars {
    let high = num_vars / 2;
    SplitEqVars {
        high,
        low: num_vars - high,
    }
}

fn build_factors<Out: Send, In: Send>(
    out_vars: usize,
    in_vars: usize,
    build_out: impl FnOnce() -> Out + Send,
    build_in: impl FnOnce() -> In + Send,
) -> (Out, In) {
    #[cfg(feature = "parallel")]
    {
        const PAR_FACTOR_MIN_VARS: usize = 10;
        if out_vars.min(in_vars) >= PAR_FACTOR_MIN_VARS {
            return rayon::join(build_out, build_in);
        }
    }
    #[cfg(not(feature = "parallel"))]
    let _ = (out_vars, in_vars);
    (build_out(), build_in())
}
