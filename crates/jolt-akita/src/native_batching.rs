//! Adapts Akita's native batched opening protocols to Jolt.
//!
//! Two kinds of batching meet at this seam:
//!
//! - **Jolt-side batching** happens upstream in the PIOP: the opening
//!   accumulator reduces the claims produced by the sumcheck stages (via RLC
//!   combination, claim reductions, or prefix packing) down to evaluation
//!   claims about committed polynomials at a common point.
//! - **Akita-native batching** is what this module delegates to: the Akita
//!   backend proves one group at a common point, or a heterogeneous sequence
//!   of independently committed groups at their group-local points, in one
//!   backend proof.
//!
//! This adapter performs no claim combination of its own. It validates the
//! statement shape and runs Akita's argument. Jolt's trace batch runs inside
//! Jolt's own Fiat-Shamir sponge: Akita absorbs its statement and writes its
//! messages into Jolt's argument string. The generic [`BatchOpeningScheme`]
//! and single-polynomial paths run Akita standalone (see
//! [`standalone_session`]).

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{BasisMode, OpeningScheduleSelection};
use akita_pcs::{AkitaCommitmentScheme, AkitaError, SelectedProverOpeningData};
use akita_transcript::ProverChannel;
use akita_types::{OpeningClaims, PolynomialGroupClaims};
use jolt_openings::{BatchOpeningScheme, GroupOpeningClaim, GroupOpeningWithHint, OpeningsError};
use jolt_poly::MultilinearPoly;
use jolt_transcript::FieldTranscript;
use tracing::info_span;

use crate::adapters::{
    akita_error, invalid_batch, prove_failed, reverse_point, with_backend_pool,
    AkitaBackendCommitment, AkitaBackendExtField, AkitaBackendHint, AkitaBatchProof,
    AkitaCommitment, AkitaConfig, AkitaField, AkitaHintSource, AkitaProverHint, AkitaProverSetup,
    AkitaVerifierSetup,
};
use crate::one_hot_family::with_one_hot_family;
pub use jolt_akita_verifier::native_batching::AkitaNativeBatchStatement;
use jolt_akita_verifier::native_batching::{
    standalone_session, validate_statement, validate_trace_batch_statement,
    AkitaNativeBatching as VerifierBatching, ValidatedStatement,
};

/// Marker adapter selecting Akita's native batched opening as the Jolt batch
/// opening protocol.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AkitaNativeBatching;

type AkitaOpening<'a> =
    SelectedProverOpeningData<'a, AkitaBackendExtField, AkitaBackendHint, AkitaField>;

fn validate_grouped_hint(
    role: &'static str,
    claim: &GroupOpeningClaim<AkitaField, AkitaCommitment>,
    hint: &AkitaProverHint,
) -> Result<(), OpeningsError> {
    if hint.commitment != claim.commitment {
        return Err(invalid_batch(format!(
            "Akita {role} hint does not match its public commitment"
        )));
    }
    Ok(())
}

fn prove_one_hot_opening<'a>(
    setup: &'a AkitaProverSetup,
    opening: AkitaOpening<'a>,
    session: &[u8],
) -> Result<Vec<u8>, OpeningsError> {
    let (backend_prover_setup, backend) = setup.one_hot_backend()?;
    let _span = info_span!("AkitaNativeBatching::backend_batched_prove").entered();
    let scheme = setup.verifier.typed_one_hot_catalog()?;
    with_backend_pool(|| {
        let proof = with_one_hot_family!(scheme scheme, |scheme| AkitaCommitmentScheme::new(scheme.clone()).batched_prove(
            backend_prover_setup,
            opening,
            backend,
            session,
            BasisMode::Lagrange,
        ))?;
        if !setup.resident_ntt_caches {
            let _ = backend.trim_caches()?;
        }
        Ok::<_, AkitaError>(proof)
    })
    .map_err(prove_failed)
}

impl AkitaNativeBatching {
    /// Proves Jolt's trace batch inside Jolt's sponge. Akita writes its whole
    /// argument into `transcript`, so the returned proof carries only the
    /// schedule selection.
    pub(crate) fn prove_trace_batch(
        setup: &AkitaProverSetup,
        auxiliary_groups: Vec<GroupOpeningWithHint<AkitaField, AkitaCommitment, AkitaProverHint>>,
        main: GroupOpeningClaim<AkitaField, AkitaCommitment>,
        main_hint: AkitaProverHint,
        transcript: &mut ProverChannel,
    ) -> Result<AkitaBatchProof, OpeningsError> {
        let auxiliary_claims = auxiliary_groups
            .iter()
            .map(|(entry, _)| entry.clone())
            .collect::<Vec<_>>();
        validate_trace_batch_statement(&setup.verifier, &auxiliary_claims, &main)?;
        for (entry, hint) in &auxiliary_groups {
            validate_grouped_hint(entry.role.diagnostic_name(), &entry.claim, hint)?;
        }
        validate_grouped_hint("main-trace", &main, &main_hint)?;

        // Group order is canonical: every auxiliary group, then the final
        // trace group. Claims and backend handles stay index-aligned.
        let mut group_claims = Vec::with_capacity(auxiliary_groups.len() + 1);
        let mut handles = Vec::with_capacity(auxiliary_groups.len() + 1);
        for (entry, hint) in auxiliary_groups {
            if !matches!(hint.source, AkitaHintSource::Dense { poly_count: 1 }) {
                return Err(invalid_batch(format!(
                    "Akita {} hint must retain one dense source",
                    entry.role.diagnostic_name()
                )));
            }
            let (backend_commitment, backend_hint) = hint.backend.ok_or_else(|| {
                invalid_batch(format!(
                    "Akita {} hint has no backend payload",
                    entry.role.diagnostic_name()
                ))
            })?;
            group_claims.push(
                PolynomialGroupClaims::new(
                    reverse_point(&entry.claim.point),
                    entry.claim.evaluations,
                    backend_commitment,
                )
                .map_err(akita_error)?,
            );
            handles.push(backend_hint);
        }
        if !matches!(
            main_hint.source,
            AkitaHintSource::TraceOneHot { .. } | AkitaHintSource::OneHot { .. }
        ) {
            return Err(invalid_batch(
                "Akita main-trace hint must retain the one-hot batch",
            ));
        }
        let (main_backend_commitment, main_backend_hint) = main_hint
            .backend
            .ok_or_else(|| invalid_batch("Akita main-trace hint has no backend payload"))?;
        group_claims.push(
            PolynomialGroupClaims::new(
                reverse_point(&main.point),
                main.evaluations,
                main_backend_commitment,
            )
            .map_err(akita_error)?,
        );
        // A handle only proves on the backend that owns it, and the grouped
        // argument runs on the trace backend. FusedInc and full-width objects
        // are committed on that backend already, so their import returns the
        // same handle. Akita re-derives any foreign handle from its retained
        // source and checks the recomputed commitment against this setup's
        // public matrix (shared by every Jolt setup through the deterministic
        // setup seed).
        let (backend_prover_setup, backend) = setup.one_hot_backend()?;
        let mut handles = with_backend_pool(|| {
            let _span = info_span!("AkitaNativeBatching::import_auxiliary_handles").entered();
            handles
                .iter()
                .map(|handle| backend.import_commitment(handle))
                .collect::<Result<Vec<_>, _>>()
        })
        .map_err(prove_failed)?;
        handles.push(main_backend_hint);
        let claims = OpeningClaims::from_groups(group_claims).map_err(akita_error)?;
        let scheme = setup.verifier.typed_one_hot_catalog()?;
        let opening = with_one_hot_family!(scheme scheme, |scheme, Cfg| {
            SelectedProverOpeningData::from_committed_claims::<Cfg>(
                claims,
                handles,
                scheme,
            ).and_then(|opening| {
                if let Some(inherited) = &setup.inherited_setup {
                    opening.with_setup_batch(inherited.level, &inherited.statement, scheme)
                } else { Ok(opening) }
            })
        })
        .map_err(akita_error)?;
        let selection = opening.selection();
        let _span = info_span!("AkitaNativeBatching::backend_batched_prove_embedded").entered();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            crate::trace_onehot::metal::commit::join_background_prewarm();
            if crate::trace_onehot::metal::commit::enabled() {
                crate::metal::digit_range::offer(backend);
                crate::metal::relation_prefix::offer(backend);
            }
            crate::adapters::install_small_work_scopes();
        }
        with_backend_pool(|| {
            with_one_hot_family!(scheme scheme, |scheme| AkitaCommitmentScheme::new(scheme.clone()).batched_prove_embedded(
                backend_prover_setup,
                opening,
                backend,
                transcript,
                BasisMode::Lagrange,
            ))
        })
        .map_err(prove_failed)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        setup.retain_proving_transforms();
        if !setup.resident_ntt_caches {
            let _ = with_backend_pool(|| backend.trim_caches()).map_err(prove_failed)?;
        }
        Ok(AkitaBatchProof::new(selection, Vec::new()))
    }
}

pub type AkitaNativeBatchPolynomials<'a> = Vec<&'a (dyn MultilinearPoly<AkitaField> + 'a)>;

/// The commitment and retained witness must describe the same ordered group.
fn validate_witness(
    hint: &AkitaProverHint,
    commitment: &AkitaCommitment,
    polynomials: &[&(dyn MultilinearPoly<AkitaField> + '_)],
) -> Result<(), OpeningsError> {
    if hint.commitment != *commitment {
        return Err(invalid_batch(
            "Akita prover hint does not match the statement commitment",
        ));
    }
    if polynomials.len() != commitment.poly_count {
        return Err(invalid_batch(format!(
            "Akita prover received {} polynomials for {} commitment slots",
            polynomials.len(),
            commitment.poly_count
        )));
    }
    for polynomial in polynomials {
        if polynomial.num_vars() != commitment.num_vars {
            return Err(invalid_batch(format!(
                "Akita witness polynomial has {} variables but commitment has {}",
                polynomial.num_vars(),
                commitment.num_vars
            )));
        }
    }
    if matches!(
        hint.source,
        AkitaHintSource::OneHot { .. } | AkitaHintSource::TraceOneHot { .. }
    ) && !polynomials.iter().all(|polynomial| polynomial.is_one_hot())
    {
        return Err(invalid_batch(format!(
            "Akita {} prover hint requires one-hot witness polynomials",
            hint.source.kind()
        )));
    }
    Ok(())
}

fn single_group_batch<'a, Cfg>(
    schedules: &TrustedScheduleCatalog<Cfg>,
    point: &[AkitaField],
    evaluations: &[AkitaField],
    backend_commitment: AkitaBackendCommitment,
    backend_hint: AkitaBackendHint,
) -> Result<AkitaOpening<'a>, AkitaError>
where
    Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>,
{
    // All source tables retain Jolt's order; Akita reads coordinates low-bit first.
    let group = PolynomialGroupClaims::new(
        reverse_point(point),
        evaluations.to_vec(),
        backend_commitment,
    )?;
    let claims = OpeningClaims::from_groups(vec![group])?;
    SelectedProverOpeningData::from_committed_claims::<Cfg>(claims, vec![backend_hint], schedules)
}

/// Uses the dedicated one-hot setup pair. The shared opening builder converts
/// coordinates for both dense and one-hot sources.
fn prove_one_hot(
    setup: &AkitaProverSetup,
    point: &[AkitaField],
    evaluations: &[AkitaField],
    backend_commitment: AkitaBackendCommitment,
    backend_hint: AkitaBackendHint,
    session: &[u8],
) -> Result<(OpeningScheduleSelection, Vec<u8>), OpeningsError> {
    let opening =
        with_one_hot_family!(scheme setup.verifier.typed_one_hot_catalog()?, |scheme, Cfg| {
            single_group_batch::<Cfg>(
                scheme,
                point,
                evaluations,
                backend_commitment,
                backend_hint,
            ).and_then(|opening| {
                if let Some(inherited) = &setup.inherited_setup {
                    opening.with_setup_batch(inherited.level, &inherited.statement, scheme)
                } else { Ok(opening) }
            })
        })
        .map_err(akita_error)?;
    let selection = opening.selection();
    let proof = prove_one_hot_opening(setup, opening, session)?;
    Ok((selection, proof))
}

impl BatchOpeningScheme for AkitaNativeBatching {
    type Field = AkitaField;
    type ProverSetup = AkitaProverSetup;
    type VerifierSetup = AkitaVerifierSetup;
    type Statement = AkitaNativeBatchStatement;
    type Polynomials<'a>
        = AkitaNativeBatchPolynomials<'a>
    where
        Self: 'a;
    type Hints = AkitaProverHint;
    type Proof = AkitaBatchProof;

    /// Runs Akita standalone under [`standalone_session`].
    fn prove_batch<'a, T>(
        setup: &Self::ProverSetup,
        statement: Self::Statement,
        polynomials: Self::Polynomials<'a>,
        hint: Self::Hints,
        transcript: &mut T,
    ) -> Result<Self::Proof, OpeningsError>
    where
        Self: 'a,
        T: FieldTranscript<Self::Field>,
    {
        let ValidatedStatement { commitment, point } = validate_statement(
            &statement,
            setup.max_num_vars(),
            setup.max_num_polys_per_commitment_group(),
            setup.one_hot_k(),
        )?;
        let _span = info_span!(
            "AkitaNativeBatching::prove_batch",
            source_kind = hint.source.kind(),
            num_vars = point.len(),
            num_claims = statement.len(),
            poly_count = commitment.poly_count,
        )
        .entered();
        validate_witness(&hint, commitment, &polynomials)?;
        let (backend_commitment, backend_hint) = hint
            .backend
            .ok_or_else(|| invalid_batch("Akita prover hint is missing backend opening data"))?;
        let session = standalone_session(transcript, &setup.verifier, commitment)?;

        let evaluations: Vec<AkitaField> = statement
            .iter()
            .map(|claim| claim.evaluation.value)
            .collect();
        let (selection, backend_proof) = match hint.source {
            AkitaHintSource::Dense { .. } => {
                let scheme = setup.verifier.dense_catalog()?;
                let opening = single_group_batch::<AkitaConfig>(
                    scheme,
                    point,
                    &evaluations,
                    backend_commitment,
                    backend_hint,
                )
                .map_err(akita_error)?;
                let selection = opening.selection();
                let (backend_prover_setup, backend) = setup.dense_backend()?;
                let _span = info_span!("AkitaNativeBatching::backend_batched_prove").entered();
                let proof = with_backend_pool(|| {
                    let proof = AkitaCommitmentScheme::new(scheme.clone()).batched_prove(
                        backend_prover_setup,
                        opening,
                        backend,
                        &session,
                        BasisMode::Lagrange,
                    )?;
                    if !setup.resident_ntt_caches {
                        let _ = backend.trim_caches()?;
                    }
                    Ok::<_, AkitaError>(proof)
                })
                .map_err(prove_failed)?;
                (selection, proof)
            }
            AkitaHintSource::OneHot { .. } | AkitaHintSource::TraceOneHot { .. } => prove_one_hot(
                setup,
                point,
                &evaluations,
                backend_commitment,
                backend_hint,
                &session,
            )?,
        };
        Ok(AkitaBatchProof::new(selection, backend_proof))
    }

    fn verify_batch<T>(
        setup: &Self::VerifierSetup,
        statement: &Self::Statement,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<Self::Field>,
    {
        VerifierBatching::verify_batch(setup, statement, proof, transcript)
    }
}
