use std::sync::{Arc, PoisonError};

use akita_config::CommitmentConfig;
use akita_error::AkitaError;
use akita_params::{zk::AkitaZkConfig, BasisMode, PolynomialGroupLayout};
use akita_transcript::TranscriptSponge;
use akita_types::{
    GroupBatchStatement, MaskedOpeningClaims, OpeningClaims, PolynomialGroupClaims, RingVec,
    Stage2OracleWeights,
};
use akita_verifier::MaskedPrefix;
use akita_zk_common::{
    backend::{AkitaZkProof as BackendProof, ProfileSetup},
    completion::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionPcsVerifier},
    pad_commit::PadCommitmentSetup,
    AkitaZkProfile, Q128Profile, ResidualCommitment,
};
use akita_zk_verifier::{
    receive_pad_payload, residual_commitment_from_claim, AkitaZkVerifierBackend,
};
use jolt_field::Zero;
use jolt_sumcheck::PadSlots;
use jolt_transcript::{
    protocol_tag, verifier_transcript, BytesMsg, Encoding, VerificationError, VerifierState,
};
use jolt_zk::masking::{
    CommittedPadsView, DenseSource, FinishedMaskedSession, MaskedGroupClaim, MaskedGroupOpening,
    MaskedOpeningShape, OperandShapeDomain, PadLayout, PadPayload, ResidualRelation, ResidualRows,
    ZkError,
};

use crate::{
    adapters::{
        reverse_point, serialize_akita, AkitaBackendCommitment, AkitaBackendCommitmentPayload,
        AkitaBackendFlavor,
    },
    pool::with_backend_pool,
    shape_guard::deserialize_checked_grouped_backend_payload,
    AkitaCommitment, AkitaField, AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};

use super::{
    backend_error,
    setup::{with_opening, PlannedOpening, VerifierOpening},
    AkitaZkFinalGroup, AkitaZkVerifierSetup, AkitaZkVerifierShape,
};

pub const TAIL_DOMAIN: [u8; 32] = protocol_tag(b"jolt-akita-zk/tail/v3");
pub const MAX_TAIL_BYTES: usize = 64 * 1024 * 1024;
pub(super) type GroupClaim = MaskedGroupClaim<AkitaField, AkitaCommitment>;

pub type AkitaZkProof = BackendProof<AkitaField, AkitaCompletionCommitment, AkitaCompletionProof>;

pub(super) trait TailVerifier: Send + Sync {
    fn pad_setup(&self) -> &PadCommitmentSetup<AkitaField>;

    fn verify(
        &self,
        relation: &ResidualRelation<AkitaField>,
        commitment: &[AkitaField],
        residual: Option<&ResidualCommitment<AkitaField>>,
        proof: &AkitaZkProof,
        transcript: &mut VerifierState<'_, TranscriptSponge>,
    ) -> Result<(), ZkError>;
}

impl<Pcs> TailVerifier
    for ProfileSetup<
        AkitaField,
        AkitaField,
        Pcs,
        { Q128Profile::FIRST_MSG_RING_DIM },
        { Q128Profile::COMPRESSION_D1 },
        { Q128Profile::COMPRESSION_D2 },
        { Q128Profile::CRT_NUM_PRIMES },
        { Q128Profile::FIRST_MSG_SLICES },
    >
where
    Pcs: CompletionPcsVerifier<
            AkitaField,
            Commitment = AkitaCompletionCommitment,
            OpeningProof = AkitaCompletionProof,
        > + Send
        + Sync,
{
    fn pad_setup(&self) -> &PadCommitmentSetup<AkitaField> {
        self.pad_setup()
    }

    fn verify(
        &self,
        relation: &ResidualRelation<AkitaField>,
        commitment: &[AkitaField],
        residual: Option<&ResidualCommitment<AkitaField>>,
        proof: &AkitaZkProof,
        transcript: &mut VerifierState<'_, TranscriptSponge>,
    ) -> Result<(), ZkError> {
        AkitaZkVerifierBackend::<Q128Profile, Pcs>::verify_residual_inner(
            self,
            relation,
            &relation.layout,
            commitment,
            residual,
            proof,
            transcript,
        )
    }
}

/// Opens a batch over one-time pads and proves the resulting residual relation.
pub struct AkitaZkOpening;

impl AkitaZkOpening {
    /// Lower a locally proved prefix using its Stage 2 weights and check its cut commitment.
    /// Verify received proofs with `MaskedGroupOpening::verify_masked`.
    pub fn lower_proved_masked<P: Send>(
        shape: &AkitaZkVerifierShape,
        groups: Vec<GroupClaim>,
        pads: &mut CommittedPadsView<P>,
        transcript: &mut VerifierState<'_, TranscriptSponge>,
        proved_stage2: &[Stage2OracleWeights<AkitaField>],
        residual: &ResidualCommitment<AkitaField>,
    ) -> Result<MaskedPrefix<AkitaField, AkitaField>, ZkError> {
        if proved_stage2.is_empty() {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK prover prefix has no Stage 2 oracle weights",
            });
        }
        shape.validate_groups(&groups)?;
        let prefix = with_opening!(&shape.opening, |opening| opening.replay(
            groups,
            |statement, forms| {
                with_backend_pool(|| {
                    opening.verifier.lower_proved_masked_prefix(
                        transcript,
                        pads,
                        statement,
                        forms,
                        &shape.compressor,
                        BasisMode::Lagrange,
                        proved_stage2,
                    )
                })
                .map_err(backend_error)
            }
        ))?;
        if residual_commitment_from_claim(prefix.residual_claim()) != *residual {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK prover and lowered prefix disagree on the cut commitment",
            });
        }
        Ok(prefix)
    }
}

pub struct TailContext<'a> {
    pub(super) bridge: [u8; 32],
    pub(super) manifest: Option<[u8; 32]>,
    pub(super) config: AkitaZkConfig,
    pub(super) final_group: AkitaZkFinalGroup,
    pub(super) layout: &'a PadLayout,
}

impl Encoding for TailContext<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let group = match self.final_group {
            AkitaZkFinalGroup::OneHotK16 => 0,
            AkitaZkFinalGroup::OneHotK256 => 1,
            AkitaZkFinalGroup::Dense(DenseSource::Bounded) => 2,
            AkitaZkFinalGroup::Dense(DenseSource::FullField) => 3,
        };
        let layout = self.layout;
        let words = [
            u64::from(self.config.cut_level()),
            u64::from(self.config.response_digits()),
            self.config.residual_ring_dimension() as u64,
            group,
            layout.num_pads as u64,
            layout.auxiliary.start as u64,
            layout.auxiliary.end as u64,
            layout.operand_pads.len() as u64,
        ];
        let mut bytes = self.bridge.to_vec();
        bytes.push(u8::from(self.manifest.is_some()));
        if let Some(manifest) = self.manifest {
            bytes.extend(manifest);
        }
        bytes.extend(words.into_iter().flat_map(u64::to_le_bytes));
        bytes.extend(
            layout
                .operand_pads
                .iter()
                .flat_map(|pad| (pad.0 as u64).to_le_bytes()),
        );
        bytes
    }
}

impl MaskedGroupOpening<AkitaField> for AkitaZkOpening {
    type Sponge = TranscriptSponge;
    type Setup = AkitaZkVerifierSetup;
    type GroupCommitment = AkitaCommitment;
    type Shape = Arc<AkitaZkVerifierShape>;
    type Prefix = MaskedPrefix<AkitaField, AkitaField>;

    fn shape(setup: &Self::Setup, groups: &MaskedOpeningShape) -> Result<Self::Shape, ZkError> {
        setup.prepared_shape(groups)
    }

    fn cached_pad_schedule(shape: &Self::Shape, key: [u8; 32]) -> Option<(PadLayout, usize)> {
        shape
            .pad_schedules
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(key)
    }

    fn cache_pad_schedule(
        shape: &Self::Shape,
        key: [u8; 32],
        layout: &PadLayout,
        prefix_auxiliary: usize,
    ) -> Result<(), ZkError> {
        shape
            .pad_schedules
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(key, layout.clone(), prefix_auxiliary);
        Ok(())
    }

    fn receive_pads(
        shape: &Self::Shape,
        layout: PadLayout,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<CommittedPadsView<PadPayload<AkitaField>>, ZkError> {
        let tail = shape.tail(&layout)?;
        receive_pad_payload(tail.pad_setup(), &layout, transcript)
    }

    fn verify_masked<P>(
        shape: &Self::Shape,
        groups: Vec<GroupClaim>,
        pads: &mut CommittedPadsView<P>,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<Self::Prefix, ZkError>
    where
        P: Send,
    {
        shape.validate_groups(&groups)?;
        with_opening!(&shape.opening, |opening| opening.replay(
            groups,
            |statement, forms| {
                with_backend_pool(|| {
                    opening.verifier.verify_masked_prefix(
                        transcript,
                        pads,
                        statement,
                        forms,
                        &shape.compressor,
                        BasisMode::Lagrange,
                    )
                })
                .map_err(backend_error)
            }
        ))
    }

    fn count_masked(
        shape: &Self::Shape,
        groups: Vec<GroupClaim>,
        view: &mut CommittedPadsView<()>,
        _transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<OperandShapeDomain, ZkError> {
        shape.validate_groups(&groups)?;
        // Akita's counting channel synthesizes its own messages and challenges.
        let prefix = with_opening!(&shape.opening, |opening| opening.replay(
            groups,
            |statement, forms| {
                opening
                    .verifier
                    .count_masked_prefix(
                        view,
                        statement,
                        forms,
                        &shape.compressor,
                        BasisMode::Lagrange,
                    )
                    .map_err(backend_error)
            }
        ))?;
        let mut domain = OperandShapeDomain::new(view.used());
        prefix.shape(&mut domain)?;
        Ok(domain)
    }

    fn append_prefix_rows(
        prefix: &Self::Prefix,
        masked_auxiliary: &[AkitaField],
        relation: &mut ResidualRelation<AkitaField>,
    ) -> Result<(), ZkError> {
        if masked_auxiliary.len() > relation.layout.auxiliary.len() {
            return Err(ZkError::InvalidLayout {
                reason: "Akita ZK auxiliary block exceeds the relation's auxiliary range",
            });
        }
        let slots = PadSlots {
            start: relation.layout.auxiliary.start,
            len: masked_auxiliary.len(),
        };
        prefix.rows(masked_auxiliary, slots).append_rows(relation)
    }

    fn verify_tail(
        shape: &Self::Shape,
        prefix: &Self::Prefix,
        relation: &ResidualRelation<AkitaField>,
        session: &FinishedMaskedSession<PadPayload<AkitaField>>,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<(), ZkError> {
        let layout = session.pads().layout();
        if &relation.layout != layout || prefix.layout() != layout {
            return Err(ZkError::InvalidLayout {
                reason: "Akita ZK relation, prefix and committed pads require the same layout",
            });
        }
        let tail = shape.tail(layout)?;
        let bridge = transcript.verifier_message::<[u8; 32]>();
        // Enforce the wire limit before copying the length-prefixed BytesMsg.
        let bytes: BytesMsg = transcript.prover_message_with(
            |reader| {
                let len = u64::from_le_bytes(reader.take_array::<8>()?);
                if len > MAX_TAIL_BYTES as u64 {
                    return Err(VerificationError);
                }
                let len = usize::try_from(len).map_err(|_| VerificationError)?;
                Ok(BytesMsg(reader.take(len)?.to_vec()))
            },
            |bytes| bytes.encode().as_ref().to_vec(),
        )?;
        let (proof, used): (AkitaZkProof, _) = bincode::serde::decode_from_slice(
            bytes.as_slice(),
            bincode::config::standard().with_limit::<MAX_TAIL_BYTES>(),
        )
        .map_err(|_| ZkError::TranscriptRejected)?;
        if used != bytes.as_slice().len() {
            return Err(ZkError::TranscriptRejected);
        }
        let residual = residual_commitment_from_claim(prefix.residual_claim());
        let context = shape.tail_context(bridge, layout);
        let mut tail_transcript =
            verifier_transcript::<TranscriptSponge>(&TAIL_DOMAIN, &context, &[]);
        with_backend_pool(|| {
            tail.verify(
                relation,
                &session.pads().commitment().payload,
                Some(&residual),
                &proof,
                &mut tail_transcript,
            )
        })?;
        tail_transcript.check_eof()?;
        Ok(())
    }
}

impl AkitaZkVerifierShape {
    /// Commitment metadata and zero coefficients for public pad-shape replay.
    pub fn counting_commitment(
        &self,
        index: usize,
        layout_digest: [u8; 32],
    ) -> Result<AkitaCommitment, ZkError> {
        let (layout, backend_flavor, one_hot_k) = self.group_metadata(index)?;
        let profile = if let Some(profile) = self.precommitted.get(index) {
            *profile
        } else {
            with_opening!(&self.opening, |opening| opening
                .catalog
                .resolve_selection(opening.selection)
                .map(|row| row.profiles().final_group))
            .map_err(backend_error)?
        };
        let backend_coeff_len = profile
            .outer_compression_plan()
            .map_err(backend_error)?
            .terminal_coefficients();
        let payload = AkitaBackendCommitmentPayload::new(RingVec::from_coeffs(vec![
                AkitaField::zero();
                backend_coeff_len
            ]));
        Ok(AkitaCommitment {
            backend_flavor,
            layout_digest,
            num_vars: layout.num_vars(),
            poly_count: layout.num_polynomials(),
            one_hot_k,
            backend_coeff_len,
            serialized_backend_bytes: serialize_akita(&payload).map_err(backend_error)?,
        })
    }

    pub fn tail_context<'a>(&self, bridge: [u8; 32], layout: &'a PadLayout) -> TailContext<'a> {
        TailContext {
            bridge,
            manifest: self.manifest_digest(),
            config: self.geometry.config,
            final_group: self.final_group,
            layout,
        }
    }

    pub fn group_metadata(
        &self,
        index: usize,
    ) -> Result<(PolynomialGroupLayout, AkitaBackendFlavor, usize), ZkError> {
        if let Some(group) = self.groups.precommitted.get(index) {
            return Ok((
                PolynomialGroupLayout::new(group.num_vars, 1),
                AkitaBackendFlavor::Dense,
                0,
            ));
        }
        if index != self.groups.precommitted.len() {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK group index is out of range",
            });
        }
        let (flavor, k) = match self.final_group {
            AkitaZkFinalGroup::OneHotK16 => (AkitaBackendFlavor::OneHot, AKITA_ONE_HOT_K16),
            AkitaZkFinalGroup::OneHotK256 => (AkitaBackendFlavor::OneHot, AKITA_ONE_HOT_K256),
            AkitaZkFinalGroup::Dense(_) => (AkitaBackendFlavor::Dense, 0),
        };
        Ok((
            PolynomialGroupLayout::new(self.groups.num_vars, self.groups.num_polys),
            flavor,
            k,
        ))
    }

    pub fn validate_groups(&self, groups: &[GroupClaim]) -> Result<(), ZkError> {
        if groups.len().checked_sub(1) != Some(self.groups.precommitted.len()) {
            return Err(ZkError::InvalidRelation {
                reason: "wrong Akita ZK group count",
            });
        }
        for (index, claim) in groups.iter().enumerate() {
            let (layout, flavor, k) = self.group_metadata(index)?;
            let cm = &claim.commitment;
            if cm.num_vars() != layout.num_vars()
                || cm.poly_count() != layout.num_polynomials()
                || cm.backend_flavor() != flavor
                || cm.one_hot_k() != k
                || claim.point.len() != layout.num_vars()
                || claim.evaluations.len() != layout.num_polynomials()
            {
                return Err(ZkError::InvalidRelation {
                    reason: "commitment or claim metadata disagrees with the Akita ZK shape",
                });
            }
        }
        Ok(())
    }
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PlannedOpening<Cfg> {
    fn replay<R>(
        &self,
        mut groups: Vec<GroupClaim>,
        run: impl FnOnce(
            GroupBatchStatement<'_, AkitaField, AkitaField>,
            MaskedOpeningClaims<AkitaField>,
        ) -> Result<R, ZkError>,
    ) -> Result<R, ZkError> {
        let final_group = groups.pop().ok_or(ZkError::InvalidRelation {
            reason: "missing final Akita ZK group",
        })?;
        let precommitted = groups
            .iter()
            .map(|group| &group.commitment)
            .collect::<Vec<_>>();
        let (mut commitments, final_commitment) = deserialize_checked_grouped_backend_payload(
            &self.catalog,
            &precommitted,
            &final_group.commitment,
            self.selection,
        )
        .map_err(backend_error)?;
        commitments.push(final_commitment);
        groups.push(final_group);
        let mut forms = Vec::new();
        let mut claims = Vec::new();
        for (group, commitment) in groups.into_iter().zip(&commitments) {
            claims.push(placeholder_claim(&group, commitment).map_err(backend_error)?);
            forms.extend(group.evaluations);
        }
        let claims = OpeningClaims::from_groups(claims).map_err(backend_error)?;
        let statement = GroupBatchStatement::new(self.selection, claims).map_err(backend_error)?;
        run(statement, forms)
    }
}

fn placeholder_claim<'a>(
    group: &GroupClaim,
    commitment: &'a AkitaBackendCommitment,
) -> Result<PolynomialGroupClaims<'a, AkitaField, &'a AkitaBackendCommitment>, AkitaError> {
    PolynomialGroupClaims::new(
        reverse_point(&group.point),
        vec![AkitaField::zero(); group.evaluations.len()],
        commitment,
    )
}
