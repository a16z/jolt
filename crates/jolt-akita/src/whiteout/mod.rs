//! Akita's masked opening and Whiteout response proof in Jolt's NARG.

use jolt_zk::masking::{ErasedSource, ZkError};

mod opening;
mod prover;
mod setup;
#[cfg(doctest)]
mod tests;

pub use opening::{AkitaWhiteoutOpening, AkitaWhiteoutProof};
pub use prover::{AkitaPadOpening, AkitaWhiteoutProverPads, AkitaWhiteoutProverPrefix};
pub use setup::{AkitaWhiteoutFinalGroup, AkitaWhiteoutSetup, AkitaWhiteoutShape};

fn backend_error(error: impl Into<ErasedSource>) -> ZkError {
    ZkError::Whiteout(error.into())
}
