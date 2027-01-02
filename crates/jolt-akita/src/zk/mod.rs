//! Akita's masked opening and residual response proof in Jolt's NARG.

use jolt_zk::masking::{ErasedSource, ZkError};

mod offline;
mod prover;
mod setup;
#[cfg(doctest)]
mod tests;

pub use jolt_akita_verifier::zk::{
    config::DEFAULT_CUT_LEVEL, measure_verification, AkitaZkFinalGroup, AkitaZkOpening,
    AkitaZkProof, AkitaZkScheduleArtifacts, AkitaZkVerifierSetup, AkitaZkVerifierShape,
    CompletionMode,
};
#[doc(hidden)]
pub use offline::{generate_zk_schedules, ZkScheduleCase, ZkScheduleGroup};
pub use prover::{AkitaPadOpening, AkitaZkProverPads, AkitaZkProverPrefix};
pub use setup::{AkitaZkSetup, AkitaZkShape};

fn backend_error(error: impl Into<ErasedSource>) -> ZkError {
    ZkError::Whiteout(error.into())
}
