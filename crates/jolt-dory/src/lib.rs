//! Dory polynomial commitment scheme implementation for the Jolt zkVM.
//!
//! # Deprecation
//!
//! **Deprecated:** `jolt-dory` (BN254 and BLS12-381) is deprecated and
//! scheduled for removal in [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675).
//! The December 30, 2026 USG Follow-Up Joint Statement on Post-Quantum
//! Cryptography (ODNI, ONCD, NSA, CISA, and NIST) advises immediate mitigation
//! of pairing-based cryptography and deprecation of elliptic curves below
//! 384 bits, alongside NIST's accelerated transition schedule ("Accelerating
//! Cryptographic Algorithm Transition Timelines"). Jolt is migrating to prove
//! exclusively with the post-quantum Akita lattice PCS and Whiteout zero
//! knowledge. Use `jolt-akita` for new work.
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
//! Every type is generic over a [`DoryCurve`]: BN254 (feature `bn254`, on by
//! default) and BLS12-381 (feature `bls12-381`). The unsuffixed names are the
//! BN254 instances; the `Bls12381`-prefixed names are the BLS12-381 ones.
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

        #[cfg(feature = "bls12-381")]
        mod bls12_381 {
            $(#[test]
            fn $name() {
                super::$name::<jolt_crypto::Bls12381>();
            })*
        }
    };
}
#[cfg(test)]
pub(crate) use per_curve_tests;

#[cfg(not(any(feature = "bn254", feature = "bls12-381")))]
compile_error!("jolt-dory requires at least one curve feature (`bn254` or `bls12-381`)");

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

#[cfg(feature = "bls12-381")]
pub use bls12_381_names::*;

#[cfg(feature = "bls12-381")]
mod bls12_381_names {
    use jolt_crypto::Bls12381;

    use crate::{
        DoryCommitmentOf, DoryHintOf, DoryPartialCommitmentOf, DoryProofOf, DoryProverSetupOf,
        DorySchemeOf, DoryVerifierSetupOf,
    };

    /// Dory over BLS12-381.
    pub type Bls12381DoryScheme = DorySchemeOf<Bls12381>;
    pub type Bls12381DoryCommitment = DoryCommitmentOf<Bls12381>;
    pub type Bls12381DoryHint = DoryHintOf<Bls12381>;
    pub type Bls12381DoryPartialCommitment = DoryPartialCommitmentOf<Bls12381>;
    pub type Bls12381DoryProof = DoryProofOf<Bls12381>;
    pub type Bls12381DoryProverSetup = DoryProverSetupOf<Bls12381>;
    pub type Bls12381DoryVerifierSetup = DoryVerifierSetupOf<Bls12381>;
}
