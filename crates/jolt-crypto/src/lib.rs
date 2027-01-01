//! Elliptic-curve, pairing, and generic commitment primitives for Jolt.
//!
//! # Deprecation
//!
//! **Deprecated:** This crate's elliptic-curve and pairing modules ([`ec`],
//! BN254, and BLS12-381) are deprecated and scheduled for removal in
//! [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). The
//! December 30, 2026 USG Follow-Up Joint Statement on Post-Quantum
//! Cryptography (ODNI, ONCD, NSA, CISA, and NIST) advises immediate mitigation
//! of pairing-based cryptography and deprecation of elliptic curves below
//! 384 bits, alongside NIST's accelerated transition schedule ("Accelerating
//! Cryptographic Algorithm Transition Timelines"). Jolt is migrating to prove
//! exclusively with the post-quantum Akita lattice PCS and Whiteout zero
//! knowledge.
//!
//! The generic [`Commitment`] trait will move to `jolt-openings` when the
//! curve modules are removed.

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

pub mod ec;
pub use ec::{JoltGroup, PairingGroup, Pedersen, PedersenSetup};

mod commitment;
pub use commitment::{
    Commitment, DeriveSetup, HomomorphicCommitment, NoCommitment, NoVectorCommitment,
    VectorCommitment, VectorCommitmentOpening, VectorOpeningError,
};

#[cfg(feature = "bn254")]
pub use ec::bn254::{Bn254, Bn254G1, Bn254G2, Bn254GT};

#[cfg(feature = "bls12-381")]
pub use ec::bls12_381::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT};
