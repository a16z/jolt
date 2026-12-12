//! Akita PCS proving and schedule provisioning for Jolt.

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
pub mod schedule_registry;
pub mod schedules;
mod scheme;
mod trace_onehot;
mod verifier_resources;
mod verifier_setup;

use jolt_akita_verifier::one_hot_family;
pub use jolt_akita_verifier::{configs, deferred, family_contract};
pub use jolt_akita_verifier::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaChunkProfile, AkitaCommitment, AkitaError,
    AkitaField, AkitaOneHotScheduleArtifact, AkitaScheduleArtifacts, AkitaSetupParams,
    AkitaVerificationContext, AkitaVerifierResources, AkitaVerifierScheme, AkitaVerifierSetup,
    AkitaVerifierTranscript, DenseGroupLayout, GroupedScheduleParams, TrustedBytes,
    AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};

#[cfg(feature = "profiling")]
#[doc(hidden)]
pub use jolt_akita_verifier::pool::{
    host_parallel_verifier_threads, with_host_parallel_verifier_backend,
    with_single_threaded_verifier_backend,
};

pub use adapters::{AkitaProverHint, AkitaProverSetup};
#[cfg(all(feature = "metal", feature = "test-utils", target_os = "macos"))]
pub use jolt_metal::runtime::{inspect_pipeline_binary_archive, PipelineArchiveInspection};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use metal_capacity::release_pooled_cycle_rows_pin;
pub use native_batching::{
    AkitaNativeBatchPolynomials, AkitaNativeBatchStatement, AkitaNativeBatching,
};
pub use scheme::{AkitaProverTranscript, AkitaScheme, TraceOneHotCommitment};
#[cfg(all(feature = "metal", target_os = "macos"))]
pub use trace_onehot::set_metal_pcs;
pub use trace_onehot::{
    no_selected_row, PackedCycleRowsView, PackedK16Layout, TraceOneHotColumn, TraceOneHotRows,
};

/// Jolt↔Akita basis-order bridging for adapter and backend benchmarks.
#[doc(hidden)]
pub use adapters::jolt_to_akita_evals;
#[doc(hidden)]
pub use jolt_akita_verifier::adapters::reverse_point;

pub use verifier_resources::prepare_verifier_resources;
