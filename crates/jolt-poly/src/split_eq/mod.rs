mod gruen;
mod recovery;
mod tensor;
pub use gruen::{GruenRound, GruenRoundMut, GruenSplitEqPolynomial};
pub use recovery::{gruen_mul_linear, gruen_recover_endpoint, PreparedLinearRecovery};
pub use tensor::TensorEqTable;

#[cfg(feature = "parallel")]
const PAR_FACTOR_MIN_VARS: usize = 10;
