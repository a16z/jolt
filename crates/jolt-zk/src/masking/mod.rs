//! The shared masking front end (Whiteout §3.2 and §4.1;
//! `specs/akita-zk-masking.md`).
//!
//! Every private field message goes out as m̂ = m + p, with the pads p
//! committed before the first challenge. The verifier records each masked
//! value with its pad slot and, instead of checking it, lowers its checks
//! into the [`ResidualRelation`], which a [`ZkBackend`] proves over the
//! committed pads.

mod backend;
mod channels;
mod lowering;
pub mod opening;
mod pads;
#[cfg(feature = "masking-prover")]
mod recorder;
mod residual;
#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "tests may panic on assertion failures"
)]
mod tests;

#[cfg(feature = "masking-prover")]
pub use backend::{CommittedPadsWith, ZkBackendProver};
pub use backend::{ErasedSource, ZkBackend, ZkError};
pub use channels::{
    FinishedMaskedSession, MaskedProver, MaskedReader, MaskedSession, MaskedVerifier,
};
pub use lowering::{
    lower_factored, lower_sumcheck, sumcheck_rows, LoweringDomain, OperandShapeDomain, ProductMemo,
    ProductSum, RoundFormat, RowsDomain, ValuesDomain,
};
pub use opening::{
    DenseSource, MaskedGroupClaim, MaskedGroupOpening, MaskedOpeningShape, PadPayload,
    PrecommittedShape,
};
pub use pads::{
    CommittedPads, CommittedPadsView, MaskedMessages, MaskedMessagesBounds, MaskedMessagesSeed,
    PadIndex, PadLayout, MAX_MASKED_NONCES, MAX_MASKED_VALUES,
};
#[cfg(feature = "masking-prover")]
pub use recorder::{prove_uniskip_masked, InputClaims, MaskedUniskip, MaskingRecorder};
pub use residual::{
    AffineRow, MaskedOperand, OperandRule, ProductOperand, ProductPair, ProductRow,
    ResidualRelation, ResidualRows, ResidualVar, Row,
};
