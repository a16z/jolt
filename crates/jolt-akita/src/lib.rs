//! Akita PCS proving and schedule provisioning for Jolt.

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

mod adapters;
mod native_batching;
pub mod schedule_registry;
pub mod schedules;
mod scheme;
mod trace_onehot;
mod verifier_resources;
mod verifier_setup;
#[cfg(feature = "zk")]
pub mod zk;

use jolt_akita_verifier::one_hot_family;
pub use jolt_akita_verifier::{configs, deferred, family_contract};
pub use jolt_akita_verifier::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaChunkProfile, AkitaCommitment, AkitaError,
    AkitaField, AkitaOneHotScheduleArtifact, AkitaScheduleArtifacts, AkitaSetupParams,
    AkitaVerificationContext, AkitaVerifierResources, AkitaVerifierScheme, AkitaVerifierSetup,
    AkitaVerifierTranscript, DenseGroupLayout, GroupedScheduleParams, TrustedBytes,
    AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};

#[cfg(feature = "parallel")]
#[doc(hidden)]
pub use jolt_akita_verifier::pool::verifier_pool;

#[cfg(feature = "profiling")]
#[doc(hidden)]
pub use jolt_akita_verifier::pool::{
    host_parallel_verifier_threads, with_host_parallel_verifier_backend,
    with_single_threaded_verifier_backend,
};

pub use adapters::{AkitaProverHint, AkitaProverSetup};
pub use native_batching::{
    AkitaNativeBatchPolynomials, AkitaNativeBatchStatement, AkitaNativeBatching,
};
pub use scheme::{AkitaProverTranscript, AkitaScheme, TraceOneHotCommitment};
pub use trace_onehot::{no_selected_row, TraceOneHotColumn, TraceOneHotRows};

/// Jolt↔Akita basis-order bridging for adapter and backend benchmarks.
#[doc(hidden)]
pub use adapters::jolt_to_akita_evals;
#[doc(hidden)]
pub use jolt_akita_verifier::adapters::reverse_point;

pub use verifier_resources::prepare_verifier_resources;
