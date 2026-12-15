use std::sync::Arc;

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{BasisMode, PrecommittedGroupProfiles};
use akita_pcs::{
    custom_source::SignedBlockPoly, AkitaError, CommitOutput, GroupContext,
    SelectedProverOpeningData,
};
use akita_prover::{prove_masked_prefix, FoldResponseError, ResidualOpening, SecretFieldVec};
use akita_transcript::TranscriptSponge;
use akita_types::{
    setup_claims::{SetupBatchStatement, SetupPolynomialId},
    AkitaExpandedSetup, OpeningClaims, PolynomialGroupClaims,
};
use akita_zk::{
    backend::{AkitaZkProveTimingsNs, ResidualCommitment, ResidualWitness},
    completion::{
        AkitaCompletionCommitment, AkitaCompletionHint, AkitaCompletionProof,
        AkitaCompletionProver, AkitaCompletionVerifier, CompletionPcsProver, CompletionPcsVerifier,
        CompletionZ26, CompletionZ27, SharedCompletionCoordinates, TailMatrixMode,
        TailSetupQueries,
    },
    pad_commit::{commit_pad_payload, PadOpening},
    FusedSumcheckVerification,
};
use akita_zk_prover::{prove_with_timings, residual_commitment_from_opening, PreparedCompression};
use jolt_akita_verifier::zk::{
    opening::{MAX_TAIL_BYTES, TAIL_DOMAIN},
    tail::CompletionAux,
    AkitaZkOpening, AkitaZkVerifierShape,
};
use jolt_poly::MultilinearPoly;
use jolt_transcript::{prover_transcript, BytesMsg, ProverTranscript, Transcript};
use jolt_zk::masking::{
    CommittedPads, CommittedPadsView, MaskedGroupClaim, MaskedGroupOpening, PadLayout, PadPayload,
    ResidualRelation, ZkError,
};
use rand_core::{CryptoRng, RngCore};

use crate::{
    adapters::{
        akita_ordered_evaluations, one_hot_polynomial, reverse_point, serialize_akita,
        with_backend_pool, AkitaBackendDensePoly, AkitaBackendFlavor, AkitaBackendHint,
        AkitaHintSource, AKITA_SOURCE_RING_DIMENSION,
    },
    AkitaCommitment, AkitaField, AkitaProverHint, AkitaProverTranscript, AkitaVerifierTranscript,
    TraceOneHotColumn, TraceOneHotRows,
};

use super::{
    backend_error,
    setup::{with_opening, Opening, PlannedOpening, Precommit, PreparedPcs, Producer},
    AkitaZkProof, AkitaZkShape,
};

type GroupClaim = MaskedGroupClaim<AkitaField, AkitaCommitment>;

pub type AkitaPadOpening = PadOpening<AkitaField>;
pub type AkitaZkProverPads = CommittedPads<AkitaField, AkitaPadOpening>;

/// Prover state at the cut, including the private auxiliary values to mask.
pub struct AkitaZkProverPrefix {
    residual: ResidualOpening<AkitaField, AkitaField>,
    commitment: ResidualCommitment<AkitaField>,
    auxiliary: SecretFieldVec<AkitaField>,
}

impl AkitaZkProverPrefix {
    pub fn auxiliary(&self) -> &[AkitaField] {
        self.auxiliary.as_slice()
    }

    pub fn lower_masked<P: Send>(
        &self,
        shape: &AkitaZkVerifierShape,
        groups: Vec<GroupClaim>,
        pads: &mut CommittedPadsView<P>,
        transcript: &mut AkitaVerifierTranscript<'_>,
    ) -> Result<<AkitaZkOpening as MaskedGroupOpening<AkitaField>>::Prefix, ZkError> {
        AkitaZkOpening::lower_proved_masked(
            shape,
            groups,
            pads,
            transcript,
            self.residual
                .stage2_oracle_weights
                .as_deref()
                .unwrap_or_default(),
            &self.commitment,
        )
    }
}

impl AkitaZkShape {
    /// Commit one group in statement order with fresh Akita hiding randomness.
    /// The returned hint is needed for this group's prefix proof.
    pub fn commit_group(
        &self,
        index: usize,
        layout_digest: [u8; 32],
        polynomials: &[impl MultilinearPoly<AkitaField>],
    ) -> Result<(AkitaCommitment, AkitaProverHint), ZkError> {
        let (group, flavor, k) = self.verifier.group_metadata(index)?;
        let num_vars = group.num_vars();
        let poly_count = group.num_polynomials();
        if polynomials.len() != poly_count
            || polynomials.iter().any(|poly| poly.num_vars() != num_vars)
        {
            return Err(ZkError::InvalidRelation {
                reason: "witness polynomials disagree with the Akita ZK group shape",
            });
        }
        let output = with_backend_pool(|| {
            with_opening!(&self.opening, |opening| {
                if let Some(producer) = self.precommitted.get(index) {
                    return match producer {
                        Precommit::Bounded(producer) => {
                            opening.commit_precommit(producer, polynomials)
                        }
                        Precommit::FullField(producer) => {
                            opening.commit_precommit(producer, polynomials)
                        }
                    };
                }
                let backend = &opening.pcs.prover().map_err(backend_error)?.backend;
                let source = match flavor {
                    AkitaBackendFlavor::Dense => backend.import_source(dense_sources(polynomials)?),
                    AkitaBackendFlavor::OneHot => {
                        let columns = polynomials
                            .iter()
                            .map(|poly| {
                                one_hot_polynomial(poly, k)
                                    .map_err(backend_error)?
                                    .ok_or(ZkError::InvalidRelation {
                                    reason:
                                        "Akita ZK trace group requires row-major one-hot columns",
                                })
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        backend.import_source(columns)
                    }
                }
                .map_err(backend_error)?;
                let row = tracing::info_span!("akita_schedule_lookup")
                    .in_scope(|| opening.pcs.catalog.resolve_selection(opening.selection))
                    .map_err(backend_error)?;
                backend
                    .commit(
                        &opening.pcs.catalog,
                        &source,
                        GroupContext::explicit(&row.profiles().final_group),
                    )
                    .map_err(backend_error)
            })
        })?;
        package_group(output, layout_digest, num_vars, poly_count, flavor, k)
    }

    /// Commit one bounded precommitment over a zero-padded evaluation domain.
    pub fn commit_bounded_prefix(
        &self,
        index: usize,
        layout_digest: [u8; 32],
        num_vars: usize,
        values: Vec<AkitaField>,
    ) -> Result<(AkitaCommitment, AkitaProverHint), ZkError> {
        let Some(Precommit::Bounded(producer)) = self.precommitted.get(index) else {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK prefix requires a bounded precommitted group",
            });
        };
        if producer.profile.group.num_vars() != num_vars {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK prefix has the wrong domain",
            });
        }
        let dense =
            AkitaBackendDensePoly::from_field_prefix(num_vars, values).map_err(backend_error)?;
        let output = with_backend_pool(|| {
            with_opening!(&self.opening, |opening| {
                let backend = &opening.pcs.prover()?.backend;
                let source = backend.import_source(vec![dense])?;
                backend.commit(
                    &producer.catalog,
                    &source,
                    GroupContext::explicit(&producer.profile),
                )
            })
        })
        .map_err(backend_error)?;
        package_group(
            output,
            layout_digest,
            num_vars,
            1,
            AkitaBackendFlavor::Dense,
            0,
        )
    }

    /// Commits the kernel's native row source without materializing its columns.
    pub fn commit_trace(
        &self,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
    ) -> Result<(AkitaCommitment, AkitaProverHint), ZkError> {
        let (group, flavor, k) = self.verifier.group_metadata(self.precommitted.len())?;
        let poly_count = group.num_polynomials();
        let num_vars = group.num_vars();
        if flavor != AkitaBackendFlavor::OneHot
            || rows.num_columns() != poly_count
            || rows.num_rows().checked_mul(k)
                != u32::try_from(num_vars)
                    .ok()
                    .and_then(|bits| 1usize.checked_shl(bits))
        {
            return Err(ZkError::InvalidRelation {
                reason: "invalid Akita ZK trace source shape",
            });
        }
        let output = with_backend_pool(|| {
            let columns = TraceOneHotColumn::new(k, AKITA_SOURCE_RING_DIMENSION, rows)?;
            with_opening!(&self.opening, |opening| {
                let backend = &opening.pcs.prover()?.backend;
                let source = backend.import_source(columns)?;
                let row = tracing::info_span!("akita_schedule_lookup")
                    .in_scope(|| opening.pcs.catalog.resolve_selection(opening.selection))?;
                backend.commit(
                    &opening.pcs.catalog,
                    &source,
                    GroupContext::explicit(&row.profiles().final_group),
                )
            })
        })
        .map_err(backend_error)?;
        package_group(output, layout_digest, num_vars, poly_count, flavor, k)
    }
}

fn package_group(
    output: CommitOutput<AkitaField, AkitaField>,
    layout_digest: [u8; 32],
    num_vars: usize,
    poly_count: usize,
    flavor: AkitaBackendFlavor,
    k: usize,
) -> Result<(AkitaCommitment, AkitaProverHint), ZkError> {
    let commitment = AkitaCommitment {
        backend_flavor: flavor,
        layout_digest,
        num_vars,
        poly_count,
        one_hot_k: k,
        backend_coeff_len: output.committed_group.rows().coeff_len(),
        serialized_backend_bytes: serialize_akita(output.committed_group.commitment())
            .map_err(backend_error)?,
    };
    let source = match flavor {
        AkitaBackendFlavor::Dense => AkitaHintSource::Dense { poly_count },
        AkitaBackendFlavor::OneHot => AkitaHintSource::OneHot {
            poly_count,
            one_hot_k: k,
        },
    };
    let hint = AkitaProverHint {
        commitment: commitment.clone(),
        backend: Some((output.committed_group, output.private_handle)),
        source,
    };
    Ok((commitment, hint))
}

impl AkitaZkShape {
    pub fn commit_pads<R: RngCore + CryptoRng + Send>(
        &self,
        layout: &PadLayout,
        transcript: &mut AkitaProverTranscript,
        rng: &mut R,
    ) -> Result<(AkitaZkProverPads, PadPayload<AkitaField>), ZkError> {
        let tail = self.tail(layout)?;
        with_backend_pool(|| commit_pad_payload(tail.pad_setup(), layout, transcript, rng))
    }

    /// Prove through the cut. The caller absorbs the masked evaluations
    /// and advances the pad cursor before calling this method.
    pub fn prove_masked(
        &self,
        groups: Vec<GroupClaim>,
        hints: Vec<AkitaProverHint>,
        pads: &mut AkitaZkProverPads,
        transcript: &mut AkitaProverTranscript,
    ) -> Result<AkitaZkProverPrefix, ZkError> {
        let tail = self.tail(pads.layout())?;
        let residual_setup = tail.residual_setup().ok_or(ZkError::InvalidLayout {
            reason: "Akita ZK masked opening requires a residual commitment setup",
        })?;
        let compressor = PreparedCompression(residual_setup.u_res_compression());
        self.verifier.validate_groups(&groups)?;
        if groups.len() != hints.len() {
            return Err(ZkError::InvalidRelation {
                reason: "wrong number of Akita ZK hints",
            });
        }
        let mut claims = Vec::with_capacity(groups.len());
        let mut handles = Vec::with_capacity(groups.len());
        let mut forms = Vec::new();
        for (group, hint) in groups.into_iter().zip(hints) {
            if group.commitment != hint.commitment {
                return Err(ZkError::InvalidRelation {
                    reason: "Akita ZK hint differs from its public commitment",
                });
            }
            let (commitment, handle) = hint.backend.ok_or(ZkError::InvalidRelation {
                reason: "Akita ZK hint has no backend source",
            })?;
            let evaluations = group
                .evaluations
                .iter()
                .map(|row| row.evaluate(pads.pads(), &[]))
                .collect::<Result<Vec<_>, _>>()?;
            claims.push(
                PolynomialGroupClaims::new(reverse_point(&group.point), evaluations, commitment)
                    .map_err(backend_error)?,
            );
            handles.push(handle);
            forms.extend(group.evaluations);
        }
        let claims = OpeningClaims::from_groups(claims).map_err(backend_error)?;
        let (residual, auxiliary) = with_backend_pool(|| {
            with_opening!(&self.opening, |opening| {
                let pcs = &opening.pcs;
                let prover = pcs.prover().map_err(backend_error)?;
                let opening_data = SelectedProverOpeningData::from_committed_claims_with_selection(
                    claims,
                    handles,
                    &pcs.catalog,
                    opening.selection,
                )
                .map_err(backend_error)?;
                prove_masked_prefix(
                    pcs.expanded.expanded.descriptor(),
                    &pcs.catalog,
                    &prover.backend,
                    &prover.prefixes,
                    opening_data,
                    &forms,
                    pads,
                    transcript,
                    &compressor,
                    BasisMode::Lagrange,
                )
                .map_err(|err| match err {
                    FoldResponseError::FoldOverflow { level } => ZkError::FoldOverflow { level },
                    FoldResponseError::Akita(error) => backend_error(error),
                })
            })
        })?;
        Ok(AkitaZkProverPrefix {
            commitment: residual_commitment_from_opening(&residual),
            residual,
            auxiliary,
        })
    }

    /// Finish the opening over the rows the caller assembled from a prefix
    /// replay and any Jolt checks. Sends the structured Akita ZK proof as
    /// one framed message in the live NARG.
    pub fn prove_tail<R: RngCore + CryptoRng + Send>(
        &self,
        prefix: AkitaZkProverPrefix,
        relation: &ResidualRelation<AkitaField>,
        pads: AkitaZkProverPads,
        transcript: &mut AkitaProverTranscript,
        rng: &mut R,
    ) -> Result<(AkitaZkProof, AkitaZkProveTimingsNs), ZkError> {
        let tail = self.tail(pads.layout())?;
        let witness = ResidualWitness::from_residual_opening(prefix.residual);
        // The structured proof carries the tail's messages. Replay them on
        // a subtranscript bound to the prefix before absorbing the frame.
        let bridge = transcript.verifier_message::<[u8; 32]>();
        let context = self.verifier.tail_context(bridge, pads.layout());
        let mut tail_transcript = prover_transcript::<TranscriptSponge>(&TAIL_DOMAIN, &context);
        let (proof, timings) = with_backend_pool(|| {
            prove_with_timings(
                &tail,
                relation,
                pads,
                Some(&prefix.commitment),
                Some(&witness),
                &mut tail_transcript,
                rng,
            )
        })?;
        if !tail_transcript.narg_string().is_empty() {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK tail wrote unframed proof bytes",
            });
        }
        let bytes = bincode::serde::encode_to_vec(&proof, bincode::config::standard())
            .map_err(backend_error)?;
        if bytes.len() > MAX_TAIL_BYTES {
            return Err(ZkError::InvalidRelation {
                reason: "Akita ZK tail exceeds its wire limit",
            });
        }
        transcript.send(&BytesMsg(bytes));
        Ok((proof, timings))
    }
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PlannedOpening<Cfg> {
    fn commit_precommit<
        ProducerCfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>,
    >(
        &self,
        producer: &Producer<ProducerCfg>,
        polys: &[impl MultilinearPoly<AkitaField>],
    ) -> Result<CommitOutput<AkitaField, AkitaField>, ZkError> {
        let dense = dense_sources(polys)?;
        let backend = &self.pcs.prover().map_err(backend_error)?.backend;
        let source = backend.import_source(dense).map_err(backend_error)?;
        backend
            .commit(
                &producer.catalog,
                &source,
                GroupContext::explicit(&producer.profile),
            )
            .map_err(backend_error)
    }
}

fn dense_sources(
    polys: &[impl MultilinearPoly<AkitaField>],
) -> Result<Vec<AkitaBackendDensePoly>, ZkError> {
    polys
        .iter()
        .map(|poly| {
            let evals = akita_ordered_evaluations(poly).map_err(backend_error)?;
            AkitaBackendDensePoly::from_field_evals(poly.num_vars(), evals).map_err(backend_error)
        })
        .collect()
}

type CompletionHint = AkitaCompletionHint<AkitaField, AkitaBackendHint>;

pub(super) enum ZCatalog {
    Z26(TrustedScheduleCatalog<CompletionZ26>),
    Z27(TrustedScheduleCatalog<CompletionZ27>),
}

pub(super) struct Completion {
    pub(super) cat_z: ZCatalog,
    pub(super) pcs: PreparedPcs<CompletionAux>,
    verifier: AkitaCompletionVerifier<CompletionAux>,
}

impl Completion {
    pub(super) fn new(
        cat_z: ZCatalog,
        pcs: PreparedPcs<CompletionAux>,
        verifier: AkitaCompletionVerifier<CompletionAux>,
    ) -> Self {
        Self {
            cat_z,
            pcs,
            verifier,
        }
    }

    fn prover(
        &self,
    ) -> Result<
        impl CompletionPcsProver<
                AkitaField,
                Commitment = AkitaCompletionCommitment,
                OpeningProof = AkitaCompletionProof,
                OpeningHint = CompletionHint,
            > + '_,
        AkitaError,
    > {
        let prover = self.pcs.prover()?;
        Ok(AkitaCompletionProver::new(
            self.verifier.clone(),
            self.pcs.expanded.expanded.descriptor().clone(),
            self.pcs.catalog.clone(),
            &prover.backend,
            &prover.prefixes,
            |z: SharedCompletionCoordinates<i32>,
             aux: SharedCompletionCoordinates<i8>,
             nu_z,
             nu_aux| {
                let backend = &prover.backend;
                let source_z = backend
                    .import_source(vec![SignedBlockPoly::shared_i32(z.into_shared(), nu_z)?])?;
                let context = GroupContext::scheduler_without_precommitted_groups();
                let z = match &self.cat_z {
                    ZCatalog::Z26(cat) => backend.commit(cat, &source_z, context),
                    ZCatalog::Z27(cat) => backend.commit(cat, &source_z, context),
                }?;
                let profiles =
                    PrecommittedGroupProfiles::from_profiles(vec![*z.committed_group.profile()])?;
                let source_aux = backend
                    .import_source(vec![SignedBlockPoly::shared_i8(aux.into_shared(), nu_aux)?])?;
                let aux = backend.commit(
                    &self.pcs.catalog,
                    &source_aux,
                    GroupContext::scheduler_with_precommitted_groups(&profiles),
                )?;
                Ok(CompletionHint {
                    cm_z: z.committed_group,
                    handle_z: z.private_handle,
                    cm_aux: aux.committed_group,
                    handle_aux: aux.private_handle,
                })
            },
        ))
    }
}

impl CompletionPcsVerifier<AkitaField> for Completion {
    type Commitment = AkitaCompletionCommitment;
    type OpeningProof = AkitaCompletionProof;

    fn tail_matrix_mode(&self) -> TailMatrixMode {
        self.verifier.tail_matrix_mode()
    }

    fn tail_polynomial(
        &self,
        setup: &AkitaExpandedSetup<AkitaField>,
    ) -> Result<Option<SetupPolynomialId>, AkitaError> {
        self.verifier.tail_polynomial(setup)
    }

    fn tail_values(&self, proof: &Self::OpeningProof) -> Result<[AkitaField; 2], AkitaError> {
        self.verifier.tail_values(proof)
    }

    fn prepare_opening<'a, T: Transcript>(
        &'a self,
        commitment: &'a Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        transcript: &mut T,
    ) -> Result<
        impl FnOnce(
                &FusedSumcheckVerification<AkitaField>,
                &Self::OpeningProof,
                Option<SetupBatchStatement<AkitaField>>,
                &[u8; 32],
            ) -> Result<(), AkitaError>
            + 'a,
        AkitaError,
    > {
        self.verifier
            .prepare_opening(commitment, nu_z, nu_aux, transcript)
    }

    fn absorb_commitment<T: Transcript>(
        &self,
        commitment: &Self::Commitment,
        transcript: &mut T,
    ) -> Result<(), AkitaError> {
        self.verifier.absorb_commitment(commitment, transcript)
    }

    fn verify_opening(
        &self,
        commitment: &Self::Commitment,
        nu_z: usize,
        nu_aux: usize,
        r_z: &[AkitaField],
        v_z: AkitaField,
        r_aux: &[AkitaField],
        v_aux: AkitaField,
        proof: &Self::OpeningProof,
        session_tag: &[u8; 32],
    ) -> Result<(), AkitaError> {
        self.verifier.verify_opening(
            commitment,
            nu_z,
            nu_aux,
            r_z,
            v_z,
            r_aux,
            v_aux,
            proof,
            session_tag,
        )
    }
}

impl CompletionPcsProver<AkitaField> for Completion {
    type OpeningHint = CompletionHint;

    fn commit_completion_groups(
        &self,
        z: Vec<i32>,
        aux: Vec<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.commit_shared_completion_groups(z.into(), aux.into(), nu_z, nu_aux)
    }

    fn commit_shared_completion_groups(
        &self,
        z: SharedCompletionCoordinates<i32>,
        aux: SharedCompletionCoordinates<i8>,
        nu_z: usize,
        nu_aux: usize,
    ) -> Result<(Self::Commitment, Self::OpeningHint), AkitaError> {
        self.prover()?
            .commit_shared_completion_groups(z, aux, nu_z, nu_aux)
    }

    fn prove_opening(
        &self,
        commitment: &Self::Commitment,
        hint: Self::OpeningHint,
        r_z: &[AkitaField],
        v_z: AkitaField,
        r_aux: &[AkitaField],
        v_aux: AkitaField,
        tail: Option<TailSetupQueries<AkitaField>>,
        session_tag: &[u8; 32],
    ) -> Result<Self::OpeningProof, AkitaError> {
        self.prover()?
            .prove_opening(commitment, hint, r_z, v_z, r_aux, v_aux, tail, session_tag)
    }
}
