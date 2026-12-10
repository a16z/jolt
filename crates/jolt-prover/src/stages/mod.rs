//! The protocol-agnostic per-stage prover recipes (stages 1–7), mirroring
//! `jolt-verifier`'s `stages/` layout, plus the generated stage-driver
//! expansions. Shared by both prove paths — the protocol differences inside
//! these stages are carried by `jolt-verifier`'s feature-swapped batch
//! internals (and the small cfg blocks here that mirror the verifier's own),
//! so the recipes compile under either feature. The protocol-specific ends of
//! the pipeline — stage 0 (witness commitment) and stage 8 (the joint
//! opening) — live with their paths (`crate::dory`, `crate::akita`).

use jolt_claims::protocols::jolt::geometry::dimensions::JoltFormulaDimensions;
use jolt_claims::protocols::jolt::JoltRelationId;
use jolt_transcript::{FieldTranscript, ProverTranscript};
use jolt_verifier::stages::formula_dimensions_from_parts;
use jolt_verifier::stages::pow::{site_pow_bits, PowSite};
use jolt_verifier::{CheckedInputs, VerifierError};

use crate::ProverConfig;

mod drivers;
#[cfg(all(test, feature = "field-inline"))]
pub(crate) mod field_inline_fixtures;
pub mod stage1;
pub mod stage2;
pub mod stage3;
pub mod stage4;
pub mod stage5;
pub mod stage6a;
pub mod stage6b;
pub mod stage7;

/// Records on `$span` the `JoltBackend` slot a call dispatches through,
/// named by its registry field, and the implementation installed there. The
/// span must declare `slot` and `prepared_by`; [`slot_span!`] does.
macro_rules! record_slot {
    ($span:expr, $kernels:expr, $slot:ident) => {{
        let _ = $span
            .record("slot", ::tracing::field::display(stringify!($slot)))
            .record(
                "prepared_by",
                ::tracing::field::display($kernels.registry().$slot.implementation()),
            );
    }};
}

/// An `INFO` span named `$name` around one call into the `JoltBackend` slot
/// `$slot`, recorded by [`record_slot!`]; trailing tokens are further fields.
macro_rules! slot_span {
    ($name:literal, $kernels:expr, $slot:ident $(, $($field:tt)+)?) => {{
        let span = ::tracing::info_span!(
            $name,
            slot = ::tracing::field::Empty,
            prepared_by = ::tracing::field::Empty
            $(, $($field)+)?
        );
        $crate::stages::record_slot!(span, $kernels, $slot);
        span
    }};
}

pub(crate) use {record_slot, slot_span};

/// Grinds the nonce of the burst at `site` right before its first draw, the
/// prover's side of `jolt_verifier::stages::pow::check_pow`. Returns `None`
/// when the difficulty is zero.
///
/// # Errors
/// [`VerifierError::PowDifficulty`] as for [`site_pow_bits`], and
/// [`VerifierError::ProofOfWorkRejected`] if the nonce search fails.
pub(crate) fn grind_pow<F, T>(
    site: PowSite,
    transcript: &mut T,
) -> Result<Option<u64>, VerifierError>
where
    T: FieldTranscript<F> + ProverTranscript,
{
    transcript
        .public_grind(site_pow_bits::<F, T>()?)
        .map_err(|_| VerifierError::ProofOfWorkRejected { site })
}

/// The one-hot formula dimensions, built by the same core constructor as the
/// verifier's `build_formula_dimensions` (which reads the one-hot config off
/// the proof; the prover reads it off its own derived config — stage 0 wrote
/// that same value to the wire). `stage` attributes a geometry failure to the
/// consuming relation.
pub(crate) fn formula_dimensions(
    checked: &CheckedInputs,
    config: &ProverConfig,
    bytecode_len: usize,
    stage: JoltRelationId,
) -> Result<JoltFormulaDimensions, VerifierError> {
    let log_t = checked.trace_length.ilog2() as usize;
    formula_dimensions_from_parts(
        config.one_hot_config,
        log_t,
        bytecode_len,
        checked.ram_K,
        stage,
    )
}
