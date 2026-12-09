//! Whiteout verification requires a checked transcript.
//!
//! ```compile_fail,E0277
//! use akita_whiteout::{
//!     backend::{WhiteoutBackend, WhiteoutResidualCommitment, WhiteoutSetup},
//!     completion::{AkitaCompletionVerifier, CompletionAux2},
//!     pad_commit::WhiteoutPadCommitment,
//! };
//! use jolt_akita::{whiteout::AkitaWhiteoutProof, AkitaField as F};
//! use jolt_transcript::{Keccak, ShapeTranscript};
//! use jolt_zk::masking::{FinishedMaskedSession, ResidualRelation, ZkBackend};
//!
//! type Pcs = AkitaCompletionVerifier<CompletionAux2>;
//! fn cannot_verify(
//!     setup: &WhiteoutSetup<F, Pcs>,
//!     relation: &ResidualRelation<F>,
//!     session: &FinishedMaskedSession<WhiteoutPadCommitment<F>>,
//!     claim: &WhiteoutResidualCommitment<F>,
//!     proof: &AkitaWhiteoutProof,
//!     transcript: &mut ShapeTranscript<Keccak>,
//! ) {
//!     let _ = WhiteoutBackend::verify_residual(setup, relation, session, claim, proof, transcript);
//! }
//! ```
