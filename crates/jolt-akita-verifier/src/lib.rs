//! Akita PCS verification for Jolt.

//!
//! # Verifier setup wire compatibility
//!
//! `AkitaVerifierSetup` now encodes catalog and prepared payloads as optional
//! byte strings and includes an optional prepared-verifier record and the
//! setup-prefix commitments its catalogs require. This breaks
//! older bincode setup encodings, including the legacy single-profile encoding
//! and enclosing verifier preprocessing. Serde defaults do not make positional
//! bincode structs backward compatible. Discard saved setups/preprocessing,
//! rerun preprocessing with compatible catalogs, and rebuild recursion images.
//! This setup encoding has no independent format-version constant; applications
//! persisting it must associate it with the producing implementation revision.
//!
//! # Untrusted input
//!
//! Decode untrusted bytes of [`AkitaCommitment`], [`AkitaBatchProof`],
//! [`AkitaVerifierSetup`] or a proof that holds them with a slice decoder
//! (`bincode::serde::decode_from_slice`): a reader-backed bincode decoder
//! allocates a byte payload's announced length before it reads the payload.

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

#[doc(hidden)]
pub mod adapters;
mod byte_string;
pub mod configs;
pub mod deferred;
pub mod family_contract;
#[doc(hidden)]
pub mod native_batching;
#[doc(hidden)]
pub mod one_hot_family;
#[doc(hidden)]
pub mod pool;
#[doc(hidden)]
pub mod prepared;
mod schedule_artifacts;
pub mod schedule_registry;
mod scheme;
mod shape_guard;
#[doc(hidden)]
pub mod verifier_resources;
mod verifier_setup;
#[cfg(feature = "zk")]
pub mod zk;

pub use akita_error::AkitaError;
pub use akita_serialization::TrustedBytes;

pub use adapters::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaCommitment, AkitaField, AkitaSetupParams,
    AkitaVerifierSetup,
};
pub use configs::AkitaChunkProfile;
pub use deferred::AkitaVerificationContext;
pub use family_contract::{AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256};
pub use schedule_artifacts::{AkitaOneHotScheduleArtifact, AkitaScheduleArtifacts};
pub use schedule_registry::{DenseGroupLayout, GroupedScheduleParams};
pub use scheme::{AkitaVerifierScheme, AkitaVerifierTranscript};
pub use verifier_resources::AkitaVerifierResources;
