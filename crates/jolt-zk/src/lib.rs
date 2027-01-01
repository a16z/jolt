//! Zero knowledge for Jolt: generic BlindFold claim, protocol, layout and
//! verifier-equation types, and the masking front end ([`masking`]).
//!
//! # Deprecation
//!
//! The BlindFold and elliptic-curve zero-knowledge components in this crate
//! (gated behind the `blindfold` and `prover` Cargo features, including
//! `protocol`, `r1cs`, `BlindFoldProof`, `BlindFoldProtocol`, and the
//! BlindFold prover and verifier) are deprecated and scheduled for removal in
//! [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). The
//! December 30, 2026 USG Follow-Up Joint Statement on Post-Quantum
//! Cryptography (ODNI, ONCD, NSA, CISA, and NIST) advises immediate mitigation
//! of pairing-based cryptography and deprecation of elliptic curves below
//! 384 bits, alongside NIST's accelerated transition schedule ("Accelerating
//! Cryptographic Algorithm Transition Timelines"). Jolt is migrating to prove
//! exclusively with the post-quantum Akita lattice PCS and Whiteout zero
//! knowledge.
//!
//! The [`masking`] and [`secret`] modules (and the `masking-prover` feature)
//! are **not** deprecated. They are retained for Whiteout zero knowledge over
//! Akita.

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

#[cfg(feature = "blindfold")]
mod assignment;
#[cfg(feature = "blindfold")]
mod builder;
#[cfg(feature = "blindfold")]
mod error;
pub mod masking;
#[cfg(feature = "blindfold")]
mod proof;
#[cfg(feature = "blindfold")]
pub mod protocol;
#[cfg(feature = "prover")]
mod prove;
#[cfg(feature = "blindfold")]
pub mod r1cs;
#[cfg(feature = "blindfold")]
mod relaxed;
pub mod secret;
#[cfg(feature = "blindfold")]
mod statements;
#[cfg(feature = "blindfold")]
mod verify;

#[cfg(feature = "blindfold")]
pub use assignment::AssignedBlindFoldWitness;
#[cfg(feature = "blindfold")]
pub use builder::{BlindFoldProtocolBuilder, BlindFoldStageBuilder};
#[cfg(feature = "blindfold")]
pub use error::{Error, LayoutError, ProverError, RelaxedError, VerificationError};
#[cfg(feature = "blindfold")]
pub use proof::BlindFoldProof;
#[cfg(feature = "blindfold")]
pub use protocol::{
    BlindFoldDimensions, BlindFoldProtocol, FinalOpeningWitnessCoordinates, RowDimensions,
    WitnessCoordinate, WitnessRowLayout,
};
#[cfg(feature = "prover")]
pub use prove::{
    prove, prove_with_row_committer, BlindFoldRowCommitter, BlindFoldWitness,
    DirectBlindFoldRowCommitter,
};
#[cfg(feature = "blindfold")]
pub use relaxed::{RelaxedInstance, RelaxedWitness};
#[cfg(feature = "blindfold")]
pub use statements::{
    BlindFoldStage, BlindFoldStatement, CommittedClaimRows, FinalOpeningBinding, OpeningAlias,
};
