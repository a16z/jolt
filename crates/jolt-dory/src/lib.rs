//! Dory polynomial commitment scheme implementation for the Jolt zkVM.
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
    use std::marker::PhantomData;

    use jolt_crypto::{Bn254, Bn254GT};

    use crate::curve::ArkProof;
    use crate::{
        DoryCommitmentOf, DoryCurve, DoryHintOf, DoryPartialCommitmentOf, DoryProofOf,
        DoryProverSetupOf, DorySchemeOf, DoryVerifierSetupOf,
    };

    /// Dory over BN254.
    pub type DoryScheme = DorySchemeOf<Bn254>;
    /// The scheme value, for passing `DoryScheme` as an expression the way a
    /// unit struct's name is passed.
    #[expect(
        non_upper_case_globals,
        reason = "shares the type alias's name, as a unit struct's value does"
    )]
    pub const DoryScheme: DoryScheme = DorySchemeOf(PhantomData);
    pub type DoryCommitment = DoryCommitmentOf<Bn254>;
    pub type DoryHint = DoryHintOf<Bn254>;
    pub type DoryPartialCommitment = DoryPartialCommitmentOf<Bn254>;
    pub type DoryProof = DoryProofOf<Bn254>;
    pub type DoryProverSetup = DoryProverSetupOf<Bn254>;
    pub type DoryVerifierSetup = DoryVerifierSetupOf<Bn254>;

    // A type alias cannot construct a tuple struct, so each tuple-struct
    // alias gets a same-named constructor function.
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn DoryCommitment(inner: Bn254GT) -> DoryCommitment {
        DoryCommitmentOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn DoryProof(inner: ArkProof<Bn254>) -> DoryProof {
        DoryProofOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn DoryProverSetup(inner: <Bn254 as DoryCurve>::ArkProverSetup) -> DoryProverSetup {
        DoryProverSetupOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn DoryVerifierSetup(
        inner: <Bn254 as DoryCurve>::ArkVerifierSetup,
    ) -> DoryVerifierSetup {
        DoryVerifierSetupOf(inner)
    }
}

#[cfg(feature = "bls12-381")]
pub use bls12_381_names::*;

#[cfg(feature = "bls12-381")]
mod bls12_381_names {
    use std::marker::PhantomData;

    use jolt_crypto::{Bls12381, Bls12381GT};

    use crate::curve::ArkProof;
    use crate::{
        DoryCommitmentOf, DoryCurve, DoryHintOf, DoryPartialCommitmentOf, DoryProofOf,
        DoryProverSetupOf, DorySchemeOf, DoryVerifierSetupOf,
    };

    /// Dory over BLS12-381.
    pub type Bls12381DoryScheme = DorySchemeOf<Bls12381>;
    #[expect(
        non_upper_case_globals,
        reason = "shares the type alias's name, as a unit struct's value does"
    )]
    pub const Bls12381DoryScheme: Bls12381DoryScheme = DorySchemeOf(PhantomData);
    pub type Bls12381DoryCommitment = DoryCommitmentOf<Bls12381>;
    pub type Bls12381DoryHint = DoryHintOf<Bls12381>;
    pub type Bls12381DoryPartialCommitment = DoryPartialCommitmentOf<Bls12381>;
    pub type Bls12381DoryProof = DoryProofOf<Bls12381>;
    pub type Bls12381DoryProverSetup = DoryProverSetupOf<Bls12381>;
    pub type Bls12381DoryVerifierSetup = DoryVerifierSetupOf<Bls12381>;

    // A type alias cannot construct a tuple struct, so each tuple-struct
    // alias gets a same-named constructor function.
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn Bls12381DoryCommitment(inner: Bls12381GT) -> Bls12381DoryCommitment {
        DoryCommitmentOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn Bls12381DoryProof(inner: ArkProof<Bls12381>) -> Bls12381DoryProof {
        DoryProofOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn Bls12381DoryProverSetup(
        inner: <Bls12381 as DoryCurve>::ArkProverSetup,
    ) -> Bls12381DoryProverSetup {
        DoryProverSetupOf(inner)
    }
    #[expect(non_snake_case, reason = "constructs the type alias of the same name")]
    pub const fn Bls12381DoryVerifierSetup(
        inner: <Bls12381 as DoryCurve>::ArkVerifierSetup,
    ) -> Bls12381DoryVerifierSetup {
        DoryVerifierSetupOf(inner)
    }
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "bn254")]
    #[test]
    fn bn254_tuple_aliases_are_value_constructors() {
        use crate::{DoryCommitment, DoryProof, DoryProverSetup, DoryVerifierSetup};

        let _: fn(_) -> DoryCommitment = DoryCommitment;
        let _: fn(_) -> DoryProof = DoryProof;
        let _: fn(_) -> DoryProverSetup = DoryProverSetup;
        let _: fn(_) -> DoryVerifierSetup = DoryVerifierSetup;
    }

    #[cfg(feature = "bls12-381")]
    #[test]
    fn bls12_381_tuple_aliases_are_value_constructors() {
        use crate::{
            Bls12381DoryCommitment, Bls12381DoryProof, Bls12381DoryProverSetup,
            Bls12381DoryVerifierSetup,
        };

        let _: fn(_) -> Bls12381DoryCommitment = Bls12381DoryCommitment;
        let _: fn(_) -> Bls12381DoryProof = Bls12381DoryProof;
        let _: fn(_) -> Bls12381DoryProverSetup = Bls12381DoryProverSetup;
        let _: fn(_) -> Bls12381DoryVerifierSetup = Bls12381DoryVerifierSetup;
    }
}
