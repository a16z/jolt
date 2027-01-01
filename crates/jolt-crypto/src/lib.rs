//! Elliptic-curve, pairing, and generic commitment primitives for Jolt.
//!
//! **Deprecated:** `jolt-crypto` is scheduled for removal in
//! [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). Its
//! [`Commitment`] trait will move to `jolt-openings`; everything else in this
//! crate, including [`ec`], [`VectorCommitment`], and
//! [`HomomorphicCommitment`], will be deleted along with Dory and BlindFold.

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
