//! Fiat-Shamir transcripts for Jolt, backed by spongefish.
//!
//! The prover runs spongefish's `ProverState` and the verifier its
//! `VerifierState`. [`Transcript`] and [`FieldTranscript`] are the operations
//! both sides share: public messages, field challenges through each field's
//! [`ChallengeCodec`], and proof-of-work steps whose nonce the proof carries.
//! [`ProverTranscript`] and [`VerifierTranscript`] add the NARG string;
//! [`CheckedTranscript`] is required by the [`VerifierInit`]-bound Jolt
//! verifiers, `SpartanKey::verify`, `BlindFoldProtocol::verify`, and
//! `ZkBackend::verify` / `ZkBackend::verify_residual`, and [`ShapeTranscript`]
//! does not implement it.
//! [`PrivateChannel`] absorbs witness-dependent values, which a masked mode
//! hides behind pads; on a clear transcript they are public messages.
//! [`ClaimDomain`] is what a verifier check on witness-dependent values is
//! written over, so every verifier that runs the check evaluates one formula.
//! `prover_transcript` (under `prover-entropy`) and [`verifier_transcript`] bind
//! the session and public statement before the first message.
//!
//! The transcript is positional and word aligned: no message carries a label,
//! and every absorb and squeeze is a whole number of eight-byte words
//! ([`PROTOCOL_ID`] lists the layout).
//!
//! Three sponges are feature-gated: `transcript-keccak` (spongefish `Keccak`,
//! the default), `transcript-blake2b` (Jolt's `Blake2b512`) and
//! `transcript-poseidon` (a Circom-compatible BN254 [`PoseidonSponge`]).
//! Field challenges need uniform squeezed bytes ([`UniformBytes`]), which
//! Poseidon does not give, so a Poseidon transcript cannot draw them.

#![deny(missing_docs)]
// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![deny(unsafe_code)]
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

mod challenge;
mod claim_domain;
mod codec;
#[cfg(feature = "prover-coins")]
mod coins;
mod digest_hash;
mod grind_bits;
#[cfg(feature = "transcript-blake2b")]
mod hash_bridge;
#[cfg(feature = "keccak-precompile")]
mod keccak_precompile;
mod no_commitment;
#[cfg(feature = "transcript-poseidon")]
mod poseidon;
mod pow;
#[cfg(all(
    feature = "test-utils",
    feature = "prover-entropy",
    feature = "prover-grinding"
))]
mod pow_test_utils;
mod private;
mod prover;
#[cfg(feature = "prover-grinding")]
mod public_trial;
#[cfg(feature = "test-utils")]
mod scripted;
mod setup;
mod shake128;
mod shape;
mod transcript;
mod verifier;
#[cfg(feature = "test-utils")]
mod work;

pub use challenge::{
    ChallengeCodec, RuntimePrimeChallenge, UniformBytes, MAX_CHALLENGE_BYTES,
    RUNTIME_PRIME_WIDE_BYTES,
};
pub use claim_domain::{ClaimDomain, ClaimMismatch, ClearDomain};
pub use codec::{protocol_tag, word_padding, BytesMsg, NargMessage, TAG_BYTES, WORD_BYTES};
#[cfg(feature = "test-utils")]
pub use digest_hash::CountingDigestHasher;
pub use digest_hash::{DigestHash, DigestHasher, DIGEST_HASH};
pub use grind_bits::{
    grind_bits_for_loss, require_no_pow, ChallengeSetSize, GrindBitsError, MAX_POW_BITS,
    SECURITY_BITS,
};
pub use no_commitment::NoCommitment;
#[cfg(feature = "transcript-poseidon")]
pub use poseidon::PoseidonSponge;
pub use pow::PowSponge;
#[cfg(feature = "prover-grinding")]
pub use pow::{evaluate_candidate, search, search_suffix, Candidates, SpongePow};
#[cfg(all(
    feature = "test-utils",
    feature = "prover-entropy",
    feature = "prover-grinding"
))]
pub use pow_test_utils::sponge_checks;
pub use private::PrivateChannel;
#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
pub use prover::ParallelProverTranscript;
#[cfg(feature = "prover-coins")]
pub use prover::{OwnedCoins, ProverCoins};
pub use prover::{ProverInit, ProverTranscript};
#[cfg(feature = "prover-grinding")]
pub use public_trial::{PublicTrial, PublicTrialTranscript};
#[cfg(all(feature = "test-utils", feature = "prover-grinding"))]
pub use scripted::RegrindingTranscript;
#[cfg(feature = "test-utils")]
pub use scripted::{
    KeepChallenges, RecordedDraw, RecordedGrind, Script, ScriptedTranscript, TranscriptEvent,
};
#[cfg(feature = "prover-entropy")]
pub use setup::prover_transcript;
pub use setup::{session_id, verifier_transcript, PROTOCOL_ID};
pub use shake128::{ProverState, Shake128, Shake128Hasher};
pub use shape::ShapeTranscript;
pub use spongefish::{DuplexSpongeInit, Encoding, VerificationError, VerifierState};
pub use transcript::{CheckedTranscript, FieldTranscript, Transcript};
pub use verifier::{VerifierInit, VerifierTranscript};
#[cfg(all(feature = "test-utils", feature = "transcript-keccak"))]
pub use work::CountingKeccak;
#[cfg(feature = "test-utils")]
pub use work::{
    record_digest_work, record_static_transcript, DigestRecordingActive, DigestWork,
    IdentityHasher, IdentityReader, LaneWork,
};

#[cfg(all(
    feature = "transcript-blake2b",
    not(all(feature = "blake2-inline", target_arch = "riscv64"))
))]
use blake2::Blake2b512 as Blake2b512Digest;
#[cfg(feature = "transcript-blake2b")]
use hash_bridge::HashBridge;
#[cfg(all(
    feature = "transcript-blake2b",
    feature = "blake2-inline",
    target_arch = "riscv64"
))]
use jolt_inlines_blake2::digest_adapter::{Blake2b, U64};
#[cfg(all(
    feature = "transcript-blake2b",
    feature = "blake2-inline",
    target_arch = "riscv64"
))]
type Blake2b512Digest = Blake2b<U64>;

/// Blake2b-512 duplex sponge with portable squeeze counts.
///
/// This alias changed from `spongefish::instantiations::Hash<_>` to Jolt's own
/// digest bridge. If you used that type for field challenges, switch to
/// `jolt_transcript::Blake2b512` for its [`UniformBytes`] implementation.
#[cfg(feature = "transcript-blake2b")]
pub type Blake2b512 = HashBridge<Blake2b512Digest>;

/// Spongefish's Keccak-f[1600] duplex sponge.
#[cfg(feature = "transcript-keccak")]
pub use spongefish::instantiations::Keccak;
