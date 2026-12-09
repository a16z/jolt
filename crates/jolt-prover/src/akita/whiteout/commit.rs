use std::sync::Arc;

use jolt_akita::{
    whiteout::AkitaWhiteoutShape, AkitaBatchProof, AkitaChunkProfile, AkitaCommitment, AkitaField,
    AkitaProverHint, AkitaProverSetup, AkitaScheme, AkitaSetupParams, AkitaVerifierSetup,
    TraceOneHotCommitment, TraceOneHotRows,
};
use jolt_crypto::Commitment;
#[cfg(feature = "field-inline")]
use jolt_kernels::akita::commitment::FieldIncObject;
use jolt_kernels::{
    akita::commitment::{CommitWitness, FusedIncObject, WitnessCommitRequest, WitnessCommitment},
    KernelError, ProofSession, ReferenceBackend,
};
use jolt_openings::{CommitmentScheme, GroupSetupMetadata, OpeningsError, TransparentObjectSetup};
use jolt_poly::{MultilinearPoly, Polynomial};
use jolt_transcript::FieldTranscript;
use jolt_witness::JoltWitnessPlane;
use jolt_zk::masking::ZkError;

#[derive(Clone, Debug, PartialEq, Eq)]
struct WitnessScheme;

#[derive(Clone)]
struct Setup {
    clear: AkitaProverSetup,
    whiteout: Arc<AkitaWhiteoutShape>,
    fused_inc_index: usize,
    #[cfg(feature = "field-inline")]
    field_inc_index: usize,
}

pub(super) struct CommitTrace {
    pub shape: Arc<AkitaWhiteoutShape>,
    pub fused_inc_index: usize,
    #[cfg(feature = "field-inline")]
    pub field_inc_index: usize,
}

impl CommitWitness<AkitaField, AkitaScheme> for CommitTrace {
    fn commit_witness(
        &self,
        session: &mut ProofSession,
        witness: &dyn JoltWitnessPlane<AkitaField>,
        request: WitnessCommitRequest<'_, AkitaScheme>,
    ) -> Result<WitnessCommitment<AkitaScheme>, KernelError<AkitaField>> {
        let setup = Setup {
            clear: request.setup().clone(),
            whiteout: Arc::clone(&self.shape),
            fused_inc_index: self.fused_inc_index,
            #[cfg(feature = "field-inline")]
            field_inc_index: self.field_inc_index,
        };
        let request = WitnessCommitRequest::<WitnessScheme>::new(
            &setup,
            *request.shape(),
            request.advice_hints(),
            request.program_hints(),
        )?;
        let committed = ReferenceBackend.commit_witness(session, witness, request)?;
        Ok(WitnessCommitment {
            commitment: committed.commitment,
            hint: committed.hint,
            fused_inc: FusedIncObject {
                commitment: committed.fused_inc.commitment,
                hint: committed.fused_inc.hint,
            },
            #[cfg(feature = "field-inline")]
            field_inc: FieldIncObject {
                commitment: committed.field_inc.commitment,
                hint: committed.field_inc.hint,
            },
        })
    }
}

impl Commitment for WitnessScheme {
    type Output = AkitaCommitment;
}

fn incompatible() -> OpeningsError {
    OpeningsError::InvalidSetup(
        "use Whiteout's grouped opening with the witness commitment adapter".into(),
    )
}

fn commit_failed(error: ZkError) -> OpeningsError {
    OpeningsError::CommitFailed(error.to_string())
}

impl CommitmentScheme for WitnessScheme {
    type Field = AkitaField;
    type Proof = AkitaBatchProof;
    type ProverSetup = Setup;
    type VerifierSetup = AkitaVerifierSetup;
    type VerificationContext<'a> = ();
    type OpeningHint = AkitaProverHint;
    type SetupParams = AkitaSetupParams;

    fn setup(_: Self::SetupParams) -> Result<(Setup, AkitaVerifierSetup), OpeningsError> {
        Err(incompatible())
    }

    fn verifier_setup(setup: &Setup) -> AkitaVerifierSetup {
        AkitaScheme::verifier_setup(&setup.clear)
    }

    fn commit<P: MultilinearPoly<AkitaField> + ?Sized>(
        _: &P,
        _: &Setup,
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        Err(incompatible())
    }

    fn open<P: MultilinearPoly<AkitaField> + ?Sized>(
        _: &P,
        _: &[AkitaField],
        _: AkitaField,
        _: &Setup,
        _: Option<AkitaProverHint>,
        _: &mut impl FieldTranscript<AkitaField>,
    ) -> Result<AkitaBatchProof, OpeningsError> {
        Err(incompatible())
    }

    fn verify(
        _: &AkitaCommitment,
        _: &[AkitaField],
        _: AkitaField,
        _: &AkitaBatchProof,
        _: &AkitaVerifierSetup,
        _: &mut impl FieldTranscript<AkitaField>,
    ) -> Result<(), OpeningsError> {
        Err(incompatible())
    }
}

impl TransparentObjectSetup for WitnessScheme {
    type SetupContext = <AkitaScheme as TransparentObjectSetup>::SetupContext;

    fn transparent_object_setup(
        _: &Self::SetupContext,
        _: usize,
        _: [u8; 32],
    ) -> Result<(Setup, AkitaVerifierSetup), OpeningsError> {
        Err(incompatible())
    }

    fn transparent_setup_context(setup: &Setup) -> &Self::SetupContext {
        AkitaScheme::transparent_setup_context(&setup.clear)
    }

    fn retag_transparent_object_setup(
        _: &Setup,
        _: [u8; 32],
    ) -> Result<(Setup, AkitaVerifierSetup), OpeningsError> {
        Err(incompatible())
    }

    fn commit_bounded_object(
        setup: &Setup,
        num_vars: usize,
        mut values: Vec<AkitaField>,
        digest: [u8; 32],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let len = u32::try_from(num_vars)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .ok_or_else(incompatible)?;
        if values.len() > len {
            return Err(incompatible());
        }
        values.resize(len, AkitaField::default());
        setup
            .whiteout
            .commit_group(setup.fused_inc_index, digest, &[Polynomial::new(values)])
            .map_err(commit_failed)
    }

    fn commit_full_width_object<P: MultilinearPoly<AkitaField> + ?Sized>(
        _setup: &Setup,
        _poly: &P,
        _digest: [u8; 32],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        #[cfg(feature = "field-inline")]
        {
            let mut values = Vec::new();
            _poly.for_each_row(_poly.num_vars(), &mut |_, row| {
                values.extend_from_slice(row);
            });
            _setup
                .whiteout
                .commit_group(_setup.field_inc_index, _digest, &[Polynomial::new(values)])
                .map_err(commit_failed)
        }
        #[cfg(not(feature = "field-inline"))]
        Err(incompatible())
    }
}

impl TraceOneHotCommitment for WitnessScheme {
    fn akita_chunk_profile(setup: &AkitaVerifierSetup) -> AkitaChunkProfile {
        AkitaScheme::akita_chunk_profile(setup)
    }

    fn commit_trace_one_hot(
        setup: &Setup,
        digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        _: &[&AkitaProverHint],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        setup
            .whiteout
            .commit_trace(digest, rows)
            .map_err(commit_failed)
    }

    fn release_post_commit_residency(setup: &Setup) -> Result<(), OpeningsError> {
        setup
            .whiteout
            .release_post_commit_residency()
            .map_err(commit_failed)
    }
}

impl GroupSetupMetadata for Setup {
    fn max_num_vars(&self) -> usize {
        self.clear.max_num_vars()
    }
    fn max_num_polys_per_commitment_group(&self) -> usize {
        self.clear.max_num_polys_per_commitment_group()
    }
    fn max_total_batch_polys(&self) -> usize {
        self.clear.max_total_batch_polys()
    }
    fn default_layout_digest(&self) -> [u8; 32] {
        self.clear.default_layout_digest()
    }
    fn one_hot_k(&self) -> usize {
        self.clear.one_hot_k()
    }
    fn one_hot_num_chunks(&self) -> usize {
        self.clear.one_hot_num_chunks()
    }
    fn one_hot_num_chunked_levels(&self) -> usize {
        self.clear.one_hot_num_chunked_levels()
    }
}
