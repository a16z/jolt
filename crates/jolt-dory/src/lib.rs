//! Dory polynomial commitment scheme implementation for the Jolt zkVM.
//!
//! **Deprecated:** `jolt-dory` is deprecated and scheduled for removal in
//! [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). Use
//! `jolt-akita` for clear (non-ZK) commitments and openings; `jolt-akita`
//! does not expose a hiding/ZK opening API yet (tracked under
//! [Whiteout](https://github.com/a16z/jolt/pull/2657)).
//!
//! Wraps the [Dory](https://eprint.iacr.org/2020/1274) polynomial commitment
//! scheme with transparent setup, logarithmic proof size, and logarithmic
//! verification. Supports streaming commitment and additive homomorphism for
//! batch opening reduction.
//!
//! Implements [`CommitmentScheme`](jolt_openings::CommitmentScheme),
//! [`AdditivelyHomomorphic`](jolt_openings::AdditivelyHomomorphic),
//! [`StreamingCommitment`](jolt_openings::StreamingCommitment), and
//! [`ZkOpeningScheme`](jolt_openings::ZkOpeningScheme) from `jolt-openings`.
//!
//! # Curves
//!
//! Every type is generic over a [`DoryCurve`] (currently BN254, feature
//! `bn254`, on by default). The unsuffixed names are the BN254 instances.
//!
//! # Public API
//!
//! - [`DorySchemeOf`] — implements the four PCS traits. Static methods:
//!   `setup_prover` and `setup_verifier`. Use
//!   [`ZkOpeningScheme::commit_zk`](jolt_openings::ZkOpeningScheme::commit_zk)
//!   for hiding commitments. Also implements
//!   [`DeriveSetup<DoryProverSetupOf<C>>`](jolt_crypto::DeriveSetup) for
//!   [`PedersenSetup<C::G1>`](jolt_crypto::PedersenSetup) (use
//!   `PedersenSetup::derive(&prover_setup, capacity)`).
//! - [`DoryCommitmentOf`] — pairing target element (GT).
//! - [`DoryProofOf`] — single opening proof.
//! - [`DoryProverSetupOf`] / [`DoryVerifierSetupOf`] — prover and verifier SRS.
//! - [`DoryPartialCommitmentOf`] — intermediate state for streaming commitment.
//! - [`DoryHintOf`] — row commitments and commitment blind reusable as opening proof hint.

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![deny(unsafe_op_in_unsafe_fn)]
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

/// Instantiates the named generic `fn name<C: DoryCurve>()` tests once per
/// enabled curve.
#[cfg(test)]
macro_rules! per_curve_tests {
    ($($name:ident),* $(,)?) => {
        #[cfg(feature = "bn254")]
        mod bn254 {
            $(#[test]
            fn $name() {
                super::$name::<jolt_crypto::Bn254>();
            })*
        }
    };
}
#[cfg(test)]
pub(crate) use per_curve_tests;

#[cfg(not(feature = "bn254"))]
compile_error!("jolt-dory requires the `bn254` feature");

mod curve;
mod routines;
mod scheme;
mod streaming;
mod transcript;
mod types;
#[cfg(not(target_arch = "wasm32"))]
mod urs_lock;

pub use curve::DoryCurve;
pub use scheme::DorySchemeOf;
pub use types::{
    DoryCommitmentOf, DoryHintOf, DoryPartialCommitmentOf, DoryProofOf, DoryProverSetupOf,
    DoryVerifierSetupOf,
};

#[cfg(feature = "bn254")]
pub use bn254_names::*;

#[cfg(feature = "bn254")]
mod bn254_names {
    use jolt_crypto::Bn254;

    use crate::{
        DoryCommitmentOf, DoryHintOf, DoryPartialCommitmentOf, DoryProofOf, DoryProverSetupOf,
        DorySchemeOf, DoryVerifierSetupOf,
    };

    /// Dory over BN254.
    pub type DoryScheme = DorySchemeOf<Bn254>;
    pub type DoryCommitment = DoryCommitmentOf<Bn254>;
    pub type DoryHint = DoryHintOf<Bn254>;
    pub type DoryPartialCommitment = DoryPartialCommitmentOf<Bn254>;
    pub type DoryProof = DoryProofOf<Bn254>;
    pub type DoryProverSetup = DoryProverSetupOf<Bn254>;
    pub type DoryVerifierSetup = DoryVerifierSetupOf<Bn254>;
}
