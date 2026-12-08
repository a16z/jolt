mod commit;
mod preprocessing;
mod prove;

pub use jolt_akita::whiteout::{AkitaWhiteoutFinalGroup, AkitaWhiteoutOpening, AkitaWhiteoutSetup};
pub use jolt_verifier::stages::zk::whiteout::verify_whiteout;
pub use preprocessing::{commit_trusted_advice, preprocess_committed};
pub use prove::{prove, WhiteoutJoltProof};
