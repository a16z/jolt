//! Akita PCS adapter for Jolt.
//!
//! Wraps the upstream Akita PCS over its fp128 field using Jolt's
//! `CommitmentScheme` trait plus an adapter delegating same-point batches to
//! Akita's native batched opening protocol.

//!
//! # Verifier setup wire compatibility
//!
//! `AkitaVerifierSetup` now encodes catalog and prepared payloads as optional
//! byte strings and includes an optional prepared-verifier record. This breaks
//! older bincode setup encodings, including the legacy single-profile encoding
//! and enclosing verifier preprocessing. Serde defaults do not make positional
//! bincode structs backward compatible. Discard saved setups/preprocessing,
//! rerun preprocessing with compatible catalogs, and rebuild recursion images.
//! This setup encoding has no independent format-version constant; applications
//! persisting it must associate it with the producing implementation revision.

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![cfg_attr(not(feature = "metal"), forbid(unsafe_code))]
#![cfg_attr(feature = "metal", deny(unsafe_code))]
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
pub mod configs;
pub mod deferred;
pub mod family_contract;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_capacity;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_cyclic_quotient;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_decompose_fold;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_digit_range;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_matvec;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_packing_dense;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_relation_prefix;
#[cfg(all(feature = "metal", target_os = "macos"))]
mod metal_stage3;
mod native_batching;
mod one_hot_family;
mod prepared;
mod schedule_artifacts;
pub mod schedule_registry;
pub mod schedules;
mod scheme;
mod shape_guard;
mod trace_onehot;
mod verifier_resources;
mod verifier_setup;

pub use akita_pcs::{AkitaError, TrustedBytes};

#[cfg(feature = "profiling")]
#[doc(hidden)]
pub use adapters::{
    host_parallel_verifier_threads, with_host_parallel_verifier_backend,
    with_single_threaded_verifier_backend,
};
pub use adapters::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaCommitment, AkitaField, AkitaProverHint,
    AkitaProverSetup, AkitaSetupParams, AkitaVerifierSetup, AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};
pub use configs::AkitaChunkProfile;
pub use deferred::AkitaVerificationContext;
#[cfg(all(feature = "metal", feature = "test-utils", target_os = "macos"))]
pub use jolt_metal::runtime::{inspect_pipeline_binary_archive, PipelineArchiveInspection};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal_capacity::release_pooled_cycle_rows_pin;
pub use native_batching::{
    AkitaNativeBatchPolynomials, AkitaNativeBatchStatement, AkitaNativeBatching,
};
pub use schedule_artifacts::{AkitaOneHotScheduleArtifact, AkitaScheduleArtifacts};
pub use schedule_registry::{DenseGroupLayout, GroupedScheduleParams};
pub use scheme::{
    AkitaProverTranscript, AkitaScheme, AkitaVerifierTranscript, TraceOneHotCommitment,
};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use trace_onehot::set_metal_pcs;
pub use trace_onehot::{
    no_selected_row, PackedCycleRowsView, PackedK16Layout, TraceOneHotColumn, TraceOneHotRows,
};

/// Jolt↔Akita basis-order bridging, exposed so benchmarks measuring the raw
/// backend use the exact transform the adapter uses.
#[doc(hidden)]
pub use adapters::{jolt_to_akita_evals, reverse_point};

pub use verifier_resources::AkitaVerifierResources;
