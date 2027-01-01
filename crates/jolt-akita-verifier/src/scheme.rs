use akita_transcript::TranscriptSponge;
use akita_types::PendingEof;
use jolt_crypto::Commitment;
use jolt_openings::{
    CommitmentGroupRole, EvaluationClaim, GroupOpeningClaim, OpeningsError,
    TaggedGroupOpeningClaim, VerifierCommitmentScheme, VerifierGroupBatchOpening,
    VerifierOpeningClaim,
};
use jolt_transcript::{FieldTranscript, VerifierState};
use serde::{Deserialize, Serialize};

use crate::adapters::invalid_batch;
use crate::deferred::SetupMode;
use crate::native_batching::AkitaNativeBatching;
use crate::prepared::PreparedBytes;
use crate::{
    AkitaBatchProof, AkitaCommitment, AkitaField, AkitaVerificationContext, AkitaVerifierSetup,
};

/// Jolt's verifier transcript over the sponge Akita's opening runs in.
pub type AkitaVerifierTranscript<'a> = VerifierState<'a, TranscriptSponge>;

/// Clear Akita PCS verification over the same wire types as the prover adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaVerifierScheme;

impl Commitment for AkitaVerifierScheme {
    type Output = AkitaCommitment;
}

impl VerifierCommitmentScheme for AkitaVerifierScheme {
    type Field = AkitaField;
    type Proof = AkitaBatchProof;
    type VerifierSetup = AkitaVerifierSetup;
    type VerificationContext<'a> = AkitaVerificationContext<'a>;

    const INSTANCE_TAG: &'static [u8] = b"";

    fn prepare_verifier_setup(setup: &Self::VerifierSetup) -> Result<(), OpeningsError> {
        // Recursion transports the record before the authenticated bodies.
        // Only attach_prepared_payloads can finish loading that key. Until
        // then require_prepared rejects the record, including inline copies.
        if setup.prepared.as_ref().is_some_and(|record| {
            matches!(
                record.key,
                PreparedBytes::Detached | PreparedBytes::Decoded(_)
            )
        }) {
            return Ok(());
        }
        setup.prepare()
    }

    fn check_verifier_setup_prepared(setup: &Self::VerifierSetup) -> Result<(), OpeningsError> {
        setup.require_prepared()
    }

    fn verify(
        commitment: &Self::Output,
        point: &[Self::Field],
        eval: Self::Field,
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError> {
        let statement = [VerifierOpeningClaim {
            commitment: commitment.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), eval),
        }];
        AkitaNativeBatching::verify_batch(setup, &statement, proof, transcript)
    }
}

impl VerifierGroupBatchOpening for AkitaVerifierScheme {
    type Sponge = TranscriptSponge;
    type PendingEof = PendingEof;

    fn verify_batch(
        setup: &Self::VerifierSetup,
        auxiliary_groups: &[TaggedGroupOpeningClaim<Self::Field, Self::Output>],
        final_group: &GroupOpeningClaim<Self::Field, Self::Output>,
        proof: &Self::Proof,
        transcript: &mut VerifierState<'_, Self::Sponge>,
        context: &mut Self::VerificationContext<'_>,
    ) -> Result<PendingEof, OpeningsError> {
        if context.mode == SetupMode::Defer && context.accumulator.is_none() {
            return Err(invalid_batch(
                "deferred verification requires a setup accumulator",
            ));
        }
        if let Some(marker) = context.cycle_marker {
            jolt_platform::start_cycle_tracking(marker);
        }
        let result = AkitaNativeBatching::verify_trace_batch(
            setup,
            auxiliary_groups,
            final_group,
            proof,
            transcript,
            context,
        );
        if let Some(marker) = context.cycle_marker {
            jolt_platform::end_cycle_tracking(marker);
        }
        result
    }

    fn check_eof(
        pending: PendingEof,
        transcript: VerifierState<'_, Self::Sponge>,
    ) -> Result<(), OpeningsError> {
        pending
            .check_eof(transcript)
            .map(|_| ())
            .map_err(|_| OpeningsError::VerificationFailed)
    }
}

/// Strictly ascending roles make the ordered commitment group list
/// unambiguous and forbid duplicate or permuted groups.
pub fn validate_group_order(
    roles: impl IntoIterator<Item = CommitmentGroupRole>,
) -> Result<(), OpeningsError> {
    let mut previous: Option<CommitmentGroupRole> = None;
    for role in roles {
        if let Some(previous) = previous {
            if role.order() <= previous.order() {
                return Err(invalid_batch(format!(
                    "Akita commitment groups must be in canonical ascending order, found {} after {}",
                    role.diagnostic_name(),
                    previous.diagnostic_name()
                )));
            }
        }
        previous = Some(role);
    }
    Ok(())
}
