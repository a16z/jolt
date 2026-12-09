//! Akita's masked opening and Whiteout response proof in Jolt's NARG.

use jolt_zk::masking::{ErasedSource, ZkError};

mod offline;
mod opening;
mod prover;
mod setup;
#[cfg(doctest)]
mod tests;
mod zk_schedule_artifacts;

#[doc(hidden)]
pub use offline::{generate_zk_schedules, ZkScheduleCase, ZkScheduleGroup};
pub use opening::{AkitaWhiteoutOpening, AkitaWhiteoutProof};
pub use prover::{AkitaPadOpening, AkitaWhiteoutProverPads, AkitaWhiteoutProverPrefix};
pub use setup::{AkitaWhiteoutFinalGroup, AkitaWhiteoutSetup, AkitaWhiteoutShape};
pub use zk_schedule_artifacts::AkitaZkScheduleArtifacts;

fn backend_error(error: impl Into<ErasedSource>) -> ZkError {
    ZkError::Whiteout(error.into())
}
