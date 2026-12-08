mod gruen;
mod recovery;
mod tensor;
pub use gruen::{GruenRound, GruenRoundMut, GruenSplitEqPolynomial};
pub use recovery::{gruen_mul_linear, gruen_recover_endpoint, PreparedLinearRecovery};
pub use tensor::TensorEqTable;

/// Builds the two factor tables, joining only when the smaller factor has at
/// least `PAR_FACTOR_MIN_VARS` variables; below that, Rayon's fork/join costs
/// more than building that factor on the other thread saves.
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
