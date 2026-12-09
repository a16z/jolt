use core::convert::Infallible;

use akita_transcript::TranscriptSponge;
use akita_types::PendingEof;
use jolt_crypto::Commitment;
use jolt_openings::{
    CommitmentGroupRole, CommitmentScheme, EvaluationClaim, GroupBatchOpening, GroupOpeningClaim,
    GroupOpeningWithHint, OpeningsError, TaggedGroupOpeningClaim, TransparentObjectSetup,
    VerifierOpeningClaim,
};
use jolt_poly::{MultilinearPoly, Polynomial};
use jolt_transcript::{FieldTranscript, ProverState, VerifierState};
use serde::{Deserialize, Serialize};

use crate::adapters::invalid_batch;
use crate::deferred::SetupMode;
use crate::native_batching::AkitaNativeBatching;
use crate::verifier_resources::PrefixGenerator;
use crate::{
    AkitaBatchProof, AkitaCommitment, AkitaField, AkitaSetupParams, AkitaVerificationContext,
    AkitaVerifierSetup,
};

/// Jolt's verifier transcript over the sponge Akita's opening runs in.
pub type AkitaVerifierTranscript<'a> = VerifierState<'a, TranscriptSponge>;

/// Clear Akita PCS verification over the same wire types as the prover adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaVerifierScheme;

const VERIFIER_ONLY: &str =
    "AkitaVerifierScheme is verifier-only; use jolt_akita::AkitaScheme to prove";

impl AkitaVerifierScheme {
    pub fn commit_group(
        setup: &Infallible,
        _layout_digest: [u8; 32],
        _polynomials: &[Polynomial<AkitaField>],
    ) -> Result<(AkitaCommitment, ()), OpeningsError> {
        match *setup {}
    }
}

impl AkitaVerifierScheme {
    #[doc(hidden)]
    pub fn verify_with_prefix_generator(
        commitment: &AkitaCommitment,
        point: &[AkitaField],
        eval: AkitaField,
        proof: &AkitaBatchProof,
        setup: &AkitaVerifierSetup,
        transcript: &mut impl FieldTranscript<AkitaField>,
        generate_prefixes: Option<PrefixGenerator>,
    ) -> Result<(), OpeningsError> {
        let statement = [VerifierOpeningClaim {
            commitment: commitment.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), eval),
        }];
        AkitaNativeBatching::verify_batch_with_prefix_generator(
            setup,
            &statement,
            proof,
            transcript,
            generate_prefixes,
        )
    }

    #[doc(hidden)]
    pub fn verify_trace_with_prefix_generator(
        setup: &AkitaVerifierSetup,
        auxiliary_groups: &[TaggedGroupOpeningClaim<AkitaField, AkitaCommitment>],
        final_group: &GroupOpeningClaim<AkitaField, AkitaCommitment>,
        proof: &AkitaBatchProof,
        transcript: &mut AkitaVerifierTranscript<'_>,
        context: &mut AkitaVerificationContext<'_>,
        generate_prefixes: Option<PrefixGenerator>,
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
            generate_prefixes,
        );
        if let Some(marker) = context.cycle_marker {
            jolt_platform::end_cycle_tracking(marker);
        }
        result
    }
}

impl Commitment for AkitaVerifierScheme {
    type Output = AkitaCommitment;
}

impl CommitmentScheme for AkitaVerifierScheme {
    type Field = AkitaField;
    type Proof = AkitaBatchProof;
    type ProverSetup = Infallible;
    type VerifierSetup = AkitaVerifierSetup;
    type VerificationContext<'a> = AkitaVerificationContext<'a>;
    type OpeningHint = ();
    type SetupParams = AkitaSetupParams;

    fn setup(
        _params: Self::SetupParams,
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError> {
        Err(invalid_batch(VERIFIER_ONLY))
    }

    fn verifier_setup(setup: &Self::ProverSetup) -> Self::VerifierSetup {
        match *setup {}
    }

    fn commit<P: MultilinearPoly<Self::Field> + ?Sized>(
        _poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        match *setup {}
    }

    fn open<P: MultilinearPoly<Self::Field> + ?Sized>(
        _poly: &P,
        _point: &[Self::Field],
        _eval: Self::Field,
        setup: &Self::ProverSetup,
        _hint: Option<Self::OpeningHint>,
        _transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::Proof, OpeningsError> {
        match *setup {}
    }

    fn commit_batch(
        _polynomials: &[&dyn MultilinearPoly<Self::Field>],
        _layout_digest: [u8; 32],
        _setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        Err(invalid_batch(VERIFIER_ONLY))
    }

    fn verify(
        commitment: &Self::Output,
        point: &[Self::Field],
        eval: Self::Field,
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError> {
        Self::verify_with_prefix_generator(commitment, point, eval, proof, setup, transcript, None)
    }
}
impl GroupBatchOpening for AkitaVerifierScheme {
    type Sponge = TranscriptSponge;
    type PendingEof = PendingEof;

    fn prove_batch(
        setup: &Self::ProverSetup,
        _groups: Vec<GroupOpeningWithHint<Self::Field, Self::Output, Self::OpeningHint>>,
        _final_group: GroupOpeningClaim<Self::Field, Self::Output>,
        _final_hint: Self::OpeningHint,
        _transcript: &mut ProverState<Self::Sponge>,
    ) -> Result<Self::Proof, OpeningsError> {
        match *setup {}
    }

    fn verify_batch(
        setup: &Self::VerifierSetup,
        auxiliary_groups: &[TaggedGroupOpeningClaim<Self::Field, Self::Output>],
        final_group: &GroupOpeningClaim<Self::Field, Self::Output>,
        proof: &Self::Proof,
        transcript: &mut VerifierState<'_, Self::Sponge>,
        context: &mut Self::VerificationContext<'_>,
    ) -> Result<PendingEof, OpeningsError> {
        Self::verify_trace_with_prefix_generator(
            setup,
            auxiliary_groups,
            final_group,
            proof,
            transcript,
            context,
            None,
        )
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

impl TransparentObjectSetup for AkitaVerifierScheme {
    type SetupContext = ();

    fn transparent_object_setup(
        _context: &Self::SetupContext,
        _num_vars: usize,
        _layout_digest: [u8; 32],
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError> {
        Err(invalid_batch(VERIFIER_ONLY))
    }

    fn commit_full_width_object<P: MultilinearPoly<Self::Field> + ?Sized>(
        setup: &Self::ProverSetup,
        _poly: &P,
        _layout_digest: [u8; 32],
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        match *setup {}
    }

    fn transparent_setup_context(setup: &Self::ProverSetup) -> &Self::SetupContext {
        match *setup {}
    }

    fn retag_transparent_object_setup(
        _setup: &Self::ProverSetup,
        _layout_digest: [u8; 32],
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError> {
        Err(invalid_batch(VERIFIER_ONLY))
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
