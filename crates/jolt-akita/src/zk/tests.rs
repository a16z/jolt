//! Whiteout verification requires a checked transcript.
//!
//! ```compile_fail,E0277
//! use akita_zk::{
//!     backend::{AkitaZkBackend, AkitaZkResidualCommitment, AkitaZkSetup},
//!     completion::{AkitaCompletionVerifier, CompletionAux2},
//!     pad_commit::AkitaZkPadCommitment,
//!     Q128Profile,
//! };
//! use jolt_akita::{zk::AkitaZkProof, AkitaField as F};
//! use jolt_transcript::{Keccak, ShapeTranscript};
//! use jolt_zk::masking::{FinishedMaskedSession, ResidualRelation, ZkBackend};
//!
//! type Pcs = AkitaCompletionVerifier<CompletionAux2>;
//! fn cannot_verify(
//!     setup: &AkitaZkSetup<Q128Profile, Pcs>,
//!     relation: &ResidualRelation<F>,
//!     session: &FinishedMaskedSession<AkitaZkPadCommitment<F>>,
//!     claim: &AkitaZkResidualCommitment<F>,
//!     proof: &AkitaZkProof,
//!     transcript: &mut ShapeTranscript<Keccak>,
//! ) {
//!     let _ = AkitaZkBackend::<Q128Profile, Pcs>::verify_residual(setup, relation, session, claim, proof, transcript);
//! }
//! ```
