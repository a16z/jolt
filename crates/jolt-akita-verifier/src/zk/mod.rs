//! Verifier-side Akita ZK adapter for Jolt.

#[doc(hidden)]
pub mod config;
#[doc(hidden)]
pub mod opening;
#[doc(hidden)]
pub mod pad_schedule;
#[doc(hidden)]
pub mod setup;
#[doc(hidden)]
pub mod tail;
#[doc(hidden)]
pub mod zk_schedule_artifacts;

pub use zk_schedule_artifacts::{AkitaZkScheduleArtifacts, CompletionMode};

/// Preprocessing fixes this contract independently of proof commitment headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AkitaZkFinalGroup {
    OneHotK16,
    OneHotK256,
    Dense(DenseSource),
}

pub use akita_zk_verifier::{measure_verification, AkitaZkVerifyTimingsNs};
pub use opening::{AkitaZkOpening, AkitaZkProof};
pub use setup::{AkitaZkVerifierSetup, AkitaZkVerifierShape};

use jolt_zk::masking::{DenseSource, ErasedSource, ZkError};

fn backend_error(error: impl Into<ErasedSource>) -> ZkError {
    ZkError::Whiteout(error.into())
}
