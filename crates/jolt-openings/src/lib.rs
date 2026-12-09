//! PCS traits and batch openings for the Jolt zkVM.
//!
//! Abstract interfaces for polynomial commitment schemes (PCS) and batching
//! adapters. Protocol code is written generically over the PCS with zero
//! implementation leakage.
//!
//! # Design
//!
//! - **Stateless.** No accumulators. A batch opening receives an explicit
//!   statement plus borrowed prover-side source data needed to open it.
//! - **Batch openings are an extension trait.** [`BatchOpeningScheme`] lets a
//!   protocol adapter own its batching strategy while preserving the ordinary
//!   single-opening API for the underlying PCS.
//! - **Fixed prefix packing.** [`PrefixPackedLayout`] reduces equal-point
//!   logical claims to one physical opening. Protocol crates own semantic
//!   column order and any zero-prefix embeddings.
//!
//! # Trait hierarchy
//!
//! Each arrow points from a trait to its required supertraits.
//!
//! ```text
//! VerifierCommitmentScheme      → Commitment
//! VerifierAdditivelyHomomorphic → VerifierCommitmentScheme
//! VerifierGroupBatchOpening     → VerifierCommitmentScheme
//! VerifierZkOpeningScheme       → VerifierCommitmentScheme
//!
//! CommitmentScheme              → VerifierCommitmentScheme
//! AdditivelyHomomorphic         → CommitmentScheme + VerifierAdditivelyHomomorphic
//! GroupBatchOpening             → CommitmentScheme + VerifierGroupBatchOpening
//! ZkOpeningScheme               → CommitmentScheme + VerifierZkOpeningScheme
//! StreamingCommitment           → CommitmentScheme
//! TransparentObjectSetup        → CommitmentScheme
//! ZkStreamingCommitment         → StreamingCommitment + ZkOpeningScheme
//! ```
//!
//! [`HomomorphicBatch`] implements [`BatchOpeningScheme`] for
//! [`AdditivelyHomomorphic`] schemes.
//!
// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::indexing_slicing,
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::wildcard_enum_match_arm
)]

mod claims;
mod error;
mod prefix;
mod schemes;

pub use claims::{VerifierOpeningClaim, ZkEvaluationClaim};
pub use error::OpeningsError;
pub use jolt_poly::EvaluationClaim;
pub use prefix::{PrefixPackedClaims, PrefixPackedLayout};

pub use schemes::{
    AdditivelyHomomorphic, BatchOpeningScheme, CommitmentGroupRole, CommitmentScheme,
    GroupBatchOpening, GroupCommitmentMetadata, GroupOpeningClaim, GroupOpeningWithHint,
    GroupSetupMetadata, HomomorphicBatch, StreamingCommitment, TaggedGroupOpeningClaim,
    TransparentObjectSetup, VerifierAdditivelyHomomorphic, VerifierCommitmentScheme,
    VerifierGroupBatchOpening, VerifierZkOpeningScheme, ZkBatchOpening, ZkBatchOpeningScheme,
    ZkOpeningScheme, ZkStreamingCommitment,
};
