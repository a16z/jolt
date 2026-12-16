//! Jolt guest entry points for [`mldsa_verifier`], one per backend so each
//! compiled program carries only the code it proves.

#![cfg_attr(feature = "guest", no_std)]

pub use mldsa_verifier::{Message, PreHash};

/// `pk`, `message` and `sig` share the 16 KiB input region, which caps the
/// message plus context near 12.6 KB for ML-DSA-44, 10.5 KB for ML-DSA-65 and
/// 9.1 KB for ML-DSA-87 (every ACVP sigVer vector fits); longer inputs are
/// refused on the host before the guest runs.
#[jolt::provable(
    stack_size = 131_072,
    heap_size = 16_384,
    max_input_size = 16_384,
    max_trace_length = 16_777_216
)]
fn mldsa_verify_software(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> bool {
    mldsa_verifier::verify_software(level, pk, &message, sig)
}

/// `mldsa_verify_software` with the plain backend (no inlines, with SHAKE,
/// the NTT and the dot product written for the guest); same input limits.
#[jolt::provable(
    stack_size = 131_072,
    heap_size = 16_384,
    max_input_size = 16_384,
    max_trace_length = 16_777_216
)]
fn mldsa_verify_plain(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> bool {
    mldsa_verifier::verify_plain(level, pk, &message, sig)
}

/// `mldsa_verify_software` with the inline backend; same input limits.
#[jolt::provable(
    stack_size = 131_072,
    heap_size = 16_384,
    max_input_size = 16_384,
    max_trace_length = 16_777_216
)]
fn mldsa_verify_inlines(level: u8, pk: &[u8], message: Message<'_>, sig: &[u8]) -> bool {
    mldsa_verifier::verify_inlines(level, pk, &message, sig)
}
