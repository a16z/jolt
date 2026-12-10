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

use crate::deferred::SetupMode;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{BasisMode, OpeningScheduleSelection};
use akita_pcs::{AkitaError, SelectedProverOpeningData};
use akita_transcript::{ProverChannel, VerifierChannel};
use akita_types::{GroupBatchStatement, OpeningClaims, PendingEof, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::CanonicalBytes;
use jolt_openings::{
    BatchOpeningScheme, GroupOpeningClaim, GroupOpeningWithHint, OpeningsError,
    TaggedGroupOpeningClaim, VerifierOpeningClaim,
};
use jolt_poly::MultilinearPoly;
use jolt_transcript::FieldTranscript;
use tracing::info_span;

use crate::adapters::{
    akita_error, invalid_batch, prove_failed, reverse_point, validate_one_hot_k, with_backend_pool,
    AkitaBackendCommitment, AkitaBackendExtField, AkitaBackendFlavor, AkitaBackendHint,
    AkitaBatchProof, AkitaCommitment, AkitaConfig, AkitaField, AkitaHintSource, AkitaProverHint,
    AkitaProverSetup, AkitaVerifierSetup, AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};
use crate::one_hot_family::with_one_hot_family;
use crate::scheme::validate_group_order;
use crate::AkitaVerificationContext;

/// Marker adapter selecting Akita's native batched opening as the Jolt batch
/// opening protocol.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AkitaNativeBatching;

/// Domain label of an opening that runs outside Jolt's sponge; see
/// [`standalone_session`].
const STANDALONE_SESSION: &[u8] = b"jolt-akita/batch";

/// Akita session for an opening that runs outside Jolt's sponge.
///
/// Such an opening is a standalone argument: Akita's own transcript binds its
/// setup, schedule selection, points, evaluations and commitment digest. The
/// session adds what Akita does not see: Jolt's layout digests of the
/// commitment and of the setup default, the trusted catalog's digest, and two
/// challenges from the caller's transcript, which bind the opening to the
/// caller's state. Every part has a fixed length. Jolt's trace batch never
/// takes this path.
fn standalone_session<T>(
    transcript: &mut T,
    setup: &AkitaVerifierSetup,
    commitment: &AkitaCommitment,
) -> Result<Vec<u8>, OpeningsError>
where
    T: FieldTranscript<AkitaField>,
{
    let catalog_digest = match commitment.backend_flavor {
        AkitaBackendFlavor::Dense => setup.dense_scheme()?.schedules().catalog_digest(),
        AkitaBackendFlavor::OneHot => {
            with_one_hot_family!(scheme setup.one_hot_scheme()?, |scheme| scheme
                .schedules()
                .catalog_digest())
        }
    };
    // Two field elements, so that finding two caller states with one bridge
    // costs about 2^128 hash calls, not 2^64.
    let bridge: Vec<u8> = transcript
        .challenge_vector(2)?
        .iter()
        .flat_map(|challenge| challenge.to_bytes_le_vec())
        .collect();
    Ok([
        STANDALONE_SESSION,
        &commitment.layout_digest,
        &setup.default_layout_digest,
        &catalog_digest,
        &bridge,
    ]
    .concat())
}

type AkitaOpening<'a> =
    SelectedProverOpeningData<'a, AkitaBackendExtField, AkitaBackendHint, AkitaField>;

fn validate_grouped_claim(
    role: &'static str,
    claim: &GroupOpeningClaim<AkitaField, AkitaCommitment>,
) -> Result<(), OpeningsError> {
    if claim.point.len() != claim.commitment.num_vars {
        return Err(invalid_batch(format!(
            "Akita {role} point has {} variables but commitment has {}",
            claim.point.len(),
            claim.commitment.num_vars
        )));
    }
    if claim.evaluations.len() != claim.commitment.poly_count {
        return Err(invalid_batch(format!(
            "Akita {role} group has {} evaluations but commitment covers {} polynomials",
            claim.evaluations.len(),
            claim.commitment.poly_count
        )));
    }
    Ok(())
}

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

fn validate_trace_batch_statement(
    setup: &AkitaVerifierSetup,
    auxiliary_groups: &[TaggedGroupOpeningClaim<AkitaField, AkitaCommitment>],
    main: &GroupOpeningClaim<AkitaField, AkitaCommitment>,
) -> Result<(), OpeningsError> {
    validate_group_order(auxiliary_groups.iter().map(|entry| entry.role))?;
    for entry in auxiliary_groups {
        validate_grouped_claim(entry.role.diagnostic_name(), &entry.claim)?;
        if entry.claim.commitment.backend_flavor != AkitaBackendFlavor::Dense
            || entry.claim.commitment.one_hot_k != 0
            || entry.claim.commitment.poly_count != 1
        {
            return Err(invalid_batch(format!(
                "Akita {} group must be one dense polynomial",
                entry.role.diagnostic_name()
            )));
        }
        // Only an object above the final arity needs the catalog-derived
        // capacity; the common case stays a pure shape check.
        if entry.claim.commitment.num_vars > setup.max_num_vars
            && entry.claim.commitment.num_vars > setup.one_hot_backend_num_vars()?
        {
            return Err(invalid_batch(format!(
                "Akita {} arity exceeds grouped setup capacity",
                entry.role.diagnostic_name()
            )));
        }
    }
    validate_grouped_claim("main-trace", main)?;
    if main.commitment.backend_flavor != AkitaBackendFlavor::OneHot
        || main.commitment.one_hot_k != setup.one_hot_k
        || main.commitment.poly_count != setup.max_num_polys_per_commitment_group
    {
        return Err(invalid_batch(
            "Akita final trace group must be a setup-matched one-hot batch",
        ));
    }
    let supported_grouped_config =
        setup.one_hot_k == AKITA_ONE_HOT_K256 || setup.one_hot_k == AKITA_ONE_HOT_K16;
    if !supported_grouped_config
        || main.commitment.num_vars != setup.max_num_vars
        || main.commitment.layout_digest != setup.default_layout_digest
    {
        return Err(invalid_batch(
            "Akita final trace commitment does not match the grouped final setup",
        ));
    }
    if main.commitment.poly_count > setup.max_num_polys_per_commitment_group
        || auxiliary_groups.iter().any(|entry| {
            entry.claim.commitment.poly_count > setup.max_num_polys_per_commitment_group
        })
    {
        return Err(invalid_batch(
            "Akita grouped commitment exceeds the group-local polynomial capacity",
        ));
    }
    let total = main
        .commitment
        .poly_count
        .checked_add(auxiliary_groups.len())
        .ok_or_else(|| invalid_batch("Akita grouped polynomial count overflows"))?;
    if total > setup.max_total_batch_polys {
        return Err(invalid_batch(format!(
            "Akita grouped opening has {total} polynomials but setup supports {}",
            setup.max_total_batch_polys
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
    let scheme = setup.verifier.one_hot_scheme()?;
    with_backend_pool(|| {
        let proof = with_one_hot_family!(scheme scheme, |scheme| scheme.batched_prove(
            backend_prover_setup,
            opening,
            backend,
            session,
            BasisMode::Lagrange,
        ))?;
        let _ = backend.trim_caches()?;
        Ok::<_, AkitaError>(proof)
    })
    .map_err(prove_failed)
}

fn verify_one_hot_statement(
    setup: &AkitaVerifierSetup,
    proof: &AkitaBatchProof,
    statement: GroupBatchStatement<'_, AkitaBackendExtField, AkitaField>,
    session: &[u8],
) -> Result<(), OpeningsError> {
    let verifier = setup.one_hot_verifier()?;
    let verified = with_backend_pool(|| {
        with_one_hot_family!(verifier verifier, |verifier| verifier.batched_verify(
            &proof.backend_proof,
            session,
            statement,
            BasisMode::Lagrange,
            SetupPolicy::Check(None),
        ))
    });
    verified.map_err(|_| OpeningsError::VerificationFailed)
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
        let scheme = setup.verifier.one_hot_scheme()?;
        let opening = with_one_hot_family!(scheme scheme, |scheme, Cfg| {
            SelectedProverOpeningData::from_committed_claims::<Cfg>(
                claims,
                handles,
                scheme.schedules(),
            ).and_then(|opening| {
                if let Some(inherited) = &setup.inherited_setup {
                    opening.with_setup_batch(inherited.level, &inherited.statement, scheme.schedules())
                } else { Ok(opening) }
            })
        })
        .map_err(akita_error)?;
        let selection = opening.selection();
        let _span = info_span!("AkitaNativeBatching::backend_batched_prove_embedded").entered();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            crate::trace_onehot::metal_commit::join_background_prewarm();
            crate::adapters::install_small_work_scopes();
        }
        with_backend_pool(|| {
            with_one_hot_family!(scheme scheme, |scheme| scheme.batched_prove_embedded(
                backend_prover_setup,
                opening,
                backend,
                transcript,
                BasisMode::Lagrange,
            ))
        })
        .map_err(prove_failed)?;
        if !AkitaProverSetup::holds_ntt_caches() {
            let _ = with_backend_pool(|| backend.trim_caches()).map_err(prove_failed)?;
        }
        Ok(AkitaBatchProof::new(selection, Vec::new()))
    }

    /// Verifies Jolt's trace batch inside Jolt's sponge. The caller completes
    /// the verification with [`PendingEof::check_eof`] after its own last
    /// message.
    pub(crate) fn verify_trace_batch(
        setup: &AkitaVerifierSetup,
        auxiliary_groups: &[TaggedGroupOpeningClaim<AkitaField, AkitaCommitment>],
        main: &GroupOpeningClaim<AkitaField, AkitaCommitment>,
        proof: &AkitaBatchProof,
        transcript: &mut VerifierChannel<'_>,
        context: &mut AkitaVerificationContext<'_>,
    ) -> Result<PendingEof, OpeningsError> {
        validate_trace_batch_statement(setup, auxiliary_groups, main)?;
        // Akita's argument lives in Jolt's argument string. Bytes here would be
        // an unbound second encoding of the same proof.
        if !proof.backend_proof.is_empty() {
            return Err(invalid_batch(
                "Akita embedded trace batch carries a standalone argument",
            ));
        }
        let auxiliary_commitments = auxiliary_groups
            .iter()
            .map(|entry| &entry.claim.commitment)
            .collect::<Vec<_>>();
        let (auxiliary_backend, main_backend) = with_one_hot_family!(scheme setup.one_hot_scheme()?, |scheme| {
            crate::shape_guard::deserialize_checked_grouped_backend_payload(
                scheme.schedules(),
                &auxiliary_commitments,
                &main.commitment,
                proof.selection(),
            )
        })?;
        let mut group_claims = Vec::with_capacity(auxiliary_groups.len() + 1);
        for (entry, backend) in auxiliary_groups.iter().zip(&auxiliary_backend) {
            group_claims.push(
                PolynomialGroupClaims::new(
                    reverse_point(&entry.claim.point),
                    entry.claim.evaluations.clone(),
                    backend,
                )
                .map_err(akita_error)?,
            );
        }
        group_claims.push(
            PolynomialGroupClaims::new(
                reverse_point(&main.point),
                main.evaluations.clone(),
                &main_backend,
            )
            .map_err(akita_error)?,
        );
        let claims = OpeningClaims::from_groups(group_claims).map_err(akita_error)?;
        let statement = GroupBatchStatement::new(proof.selection(), claims).map_err(akita_error)?;
        let verifier = setup.one_hot_verifier()?;
        let verified = if let Some(accumulator) = context.accumulator.as_mut() {
            let policy = match context.mode {
                SetupMode::Check => SetupPolicy::Check(Some(accumulator)),
                SetupMode::Defer => SetupPolicy::Defer(accumulator),
            };
            with_one_hot_family!(verifier verifier, |verifier| verifier.batched_verify_embedded(
                transcript,
                statement,
                BasisMode::Lagrange,
                policy,
            ))
        } else {
            if context.mode == SetupMode::Defer {
                return Err(invalid_batch(
                    "deferred setup verification requires an accumulator",
                ));
            }
            with_backend_pool(|| {
                with_one_hot_family!(verifier verifier, |verifier| verifier.batched_verify_embedded(
                    transcript,
                    statement,
                    BasisMode::Lagrange,
                    SetupPolicy::Check(None),
                ))
            })
        };
        verified.map_err(|_| OpeningsError::VerificationFailed)
    }
}

pub type AkitaNativeBatchStatement = Vec<VerifierOpeningClaim<AkitaField, AkitaCommitment>>;

pub type AkitaNativeBatchPolynomials<'a> = Vec<&'a (dyn MultilinearPoly<AkitaField> + 'a)>;

struct ValidatedStatement<'a> {
    commitment: &'a AkitaCommitment,
    point: &'a [AkitaField],
}

fn validate_statement(
    statement: &[VerifierOpeningClaim<AkitaField, AkitaCommitment>],
    max_num_vars: usize,
    max_num_polys_per_commitment_group: usize,
    one_hot_k: usize,
) -> Result<ValidatedStatement<'_>, OpeningsError> {
    let first = statement
        .first()
        .ok_or_else(|| invalid_batch("Akita native batching requires at least one claim"))?;
    let commitment = &first.commitment;
    let point = first.evaluation.point.as_slice();

    if point.len() != commitment.num_vars {
        return Err(invalid_batch(format!(
            "Akita opening point has {} variables but commitment has {}",
            point.len(),
            commitment.num_vars
        )));
    }
    if commitment.poly_count != statement.len() {
        return Err(invalid_batch(format!(
            "Akita commitment covers {} polynomials but statement has {} claims",
            commitment.poly_count,
            statement.len()
        )));
    }
    if commitment.num_vars != max_num_vars {
        return Err(invalid_batch(format!(
            "Akita commitment dimension {} does not match exact setup dimension {max_num_vars}",
            commitment.num_vars
        )));
    }
    if commitment.poly_count > max_num_polys_per_commitment_group {
        return Err(invalid_batch(format!(
            "Akita commitment covers {} polynomials but setup supports {}",
            commitment.poly_count, max_num_polys_per_commitment_group
        )));
    }
    match commitment.backend_flavor {
        AkitaBackendFlavor::Dense if commitment.one_hot_k != 0 => {
            return Err(invalid_batch(
                "Akita dense commitment has invalid one-hot metadata",
            ));
        }
        AkitaBackendFlavor::OneHot => {
            let _ = validate_one_hot_k(one_hot_k)?;
            if commitment.one_hot_k != one_hot_k {
                return Err(invalid_batch(format!(
                    "Akita commitment one-hot K={} does not match setup K={one_hot_k}",
                    commitment.one_hot_k
                )));
            }
        }
        AkitaBackendFlavor::Dense => {}
    }
    for claim in statement {
        if claim.commitment != *commitment {
            return Err(invalid_batch(
                "Akita batch statement must use exactly one commitment group",
            ));
        }
        if claim.evaluation.point.as_slice() != point {
            return Err(invalid_batch(
                "Akita native batching claims must use one common point",
            ));
        }
    }
    Ok(ValidatedStatement { commitment, point })
}

/// Checks that the prover hint and witness polynomials match the statement's
/// commitment group. The hint's backend handle needs no shape checks: hints
/// are only constructible by this crate's commit paths, which derive the
/// commitment's shape from the source the handle retains.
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
    let opening = with_one_hot_family!(scheme setup.verifier.one_hot_scheme()?, |scheme, Cfg| {
        single_group_batch::<Cfg>(
            scheme.schedules(),
            point,
            evaluations,
            backend_commitment,
            backend_hint,
        ).and_then(|opening| {
            if let Some(inherited) = &setup.inherited_setup {
                opening.with_setup_batch(inherited.level, &inherited.statement, scheme.schedules())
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
                let scheme = setup.verifier.dense_scheme()?;
                let opening = single_group_batch::<AkitaConfig>(
                    scheme.schedules(),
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
                    let proof = scheme.batched_prove(
                        backend_prover_setup,
                        opening,
                        backend,
                        &session,
                        BasisMode::Lagrange,
                    )?;
                    let _ = backend.trim_caches()?;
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

    /// Verifies a standalone Akita argument under [`standalone_session`].
    fn verify_batch<T>(
        setup: &Self::VerifierSetup,
        statement: &Self::Statement,
        proof: &Self::Proof,
        transcript: &mut T,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<Self::Field>,
    {
        let ValidatedStatement { commitment, point } = validate_statement(
            statement,
            setup.max_num_vars,
            setup.max_num_polys_per_commitment_group,
            setup.one_hot_k,
        )?;
        let backend_point = reverse_point(point);
        // Deserializes the proof-controlled backend commitment only after its
        // shape is validated against the trusted schedule, so a malformed
        // proof cannot drive shape-backed allocations (see `shape_guard`).
        let backend_commitment = match commitment.backend_flavor {
            AkitaBackendFlavor::Dense => crate::shape_guard::deserialize_checked_backend_payload(
                setup.dense_scheme()?.schedules(),
                commitment,
                proof.selection(),
                statement.len(),
                &backend_point,
            ),
            AkitaBackendFlavor::OneHot => {
                with_one_hot_family!(scheme setup.one_hot_scheme()?, |scheme| {
                    crate::shape_guard::deserialize_checked_backend_payload(
                        scheme.schedules(),
                        commitment,
                        proof.selection(),
                        statement.len(),
                        &backend_point,
                    )
                })
            }
        }?;
        let session = standalone_session(transcript, setup, commitment)?;
        let openings: Vec<AkitaField> = statement
            .iter()
            .map(|claim| claim.evaluation.value)
            .collect();
        let group = PolynomialGroupClaims::new(backend_point, openings, &backend_commitment)
            .map_err(akita_error)?;
        let claims = OpeningClaims::from_groups(vec![group]).map_err(akita_error)?;
        let batch_statement =
            GroupBatchStatement::new(proof.selection(), claims).map_err(akita_error)?;
        match commitment.backend_flavor {
            AkitaBackendFlavor::Dense => {
                let verifier = setup.dense_verifier()?;
                with_backend_pool(|| {
                    verifier.batched_verify(
                        &proof.backend_proof,
                        &session,
                        batch_statement,
                        BasisMode::Lagrange,
                        SetupPolicy::Check(None),
                    )
                })
                .map_err(|_| OpeningsError::VerificationFailed)
            }
            AkitaBackendFlavor::OneHot => {
                verify_one_hot_statement(setup, proof, batch_statement, &session)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::unwrap_used,
        clippy::expect_used,
        reason = "tests assert successful fixture construction and verifier rejection"
    )]

    use super::*;
    use jolt_field::Zero;
    use jolt_openings::{CommitmentGroupRole, EvaluationClaim};
    use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};

    use crate::adapters::AkitaVerifierScheduleArtifacts;
    use crate::configs::AkitaChunkProfile;
    use crate::prepared::PreparedBytes;
    use crate::AkitaScheduleArtifacts;

    fn commitment(
        backend_flavor: AkitaBackendFlavor,
        num_vars: usize,
        layout_digest: [u8; 32],
        one_hot_k: usize,
    ) -> AkitaCommitment {
        AkitaCommitment {
            backend_flavor,
            layout_digest,
            num_vars,
            poly_count: 1,
            one_hot_k,
            backend_coeff_len: 0,
            serialized_backend_bytes: Vec::new(),
        }
    }

    fn claim(commitment: AkitaCommitment) -> GroupOpeningClaim<AkitaField, AkitaCommitment> {
        GroupOpeningClaim::new(
            commitment.clone(),
            vec![AkitaField::zero(); commitment.num_vars],
            vec![AkitaField::zero()],
        )
    }

    #[test]
    fn verifier_rejects_transported_unsupported_one_hot_setup() {
        let setup = AkitaVerifierSetup {
            max_num_vars: 4,
            max_num_polys_per_commitment_group: 1,
            max_total_batch_polys: 1,
            default_layout_digest: [9; 32],
            one_hot_k: AKITA_ONE_HOT_K16,
            schedule_artifacts: AkitaVerifierScheduleArtifacts::OneHot {
                profile: AkitaChunkProfile::default(),
                one_hot: PreparedBytes::Owned(Vec::new()),
            }
            .into(),
            prepared: None,
            backend_cache: Default::default(),
        };
        let mut serialized = serde_json::to_value(setup).unwrap();
        *serialized.get_mut("one_hot_k").unwrap() = serde_json::json!(8);
        let transported: AkitaVerifierSetup = serde_json::from_value(serialized).unwrap();
        let statement = vec![VerifierOpeningClaim {
            commitment: commitment(AkitaBackendFlavor::OneHot, 4, [9; 32], 8),
            evaluation: EvaluationClaim::new(vec![AkitaField::zero(); 4], AkitaField::zero()),
        }];
        let proof = AkitaBatchProof {
            schedule_selection: [0; 32],
            backend_proof: Vec::new(),
        };
        let mut transcript =
            prover_transcript::<Blake2b512>(&protocol_tag(b"invalid-transported-setup"), b"");
        let error = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &transported,
            &statement,
            &proof,
            &mut transcript,
        )
        .expect_err("unsupported setup K must reject before backend dispatch");
        assert!(matches!(error, OpeningsError::InvalidBatch(_)));
    }

    #[test]
    fn verifier_shape_enforces_the_260_group_limit() {
        let layout_digest = [9; 32];
        let mut setup = AkitaVerifierSetup {
            max_num_vars: 34,
            max_num_polys_per_commitment_group: 1,
            max_total_batch_polys: 260,
            default_layout_digest: layout_digest,
            one_hot_k: AKITA_ONE_HOT_K256,
            schedule_artifacts: AkitaVerifierScheduleArtifacts::Both {
                dense_profile: AkitaChunkProfile::new(8, 2),
                profile: AkitaChunkProfile::default(),
                dense: PreparedBytes::Owned(Vec::new()),
                one_hot: PreparedBytes::Owned(Vec::new()),
            }
            .into(),
            prepared: None,
            backend_cache: Default::default(),
        };
        let dense = || commitment(AkitaBackendFlavor::Dense, 14, [7; 32], 0);
        let auxiliary_groups = (0_u64..259)
            .map(|order| {
                TaggedGroupOpeningClaim::new(
                    CommitmentGroupRole::new(order, b"precommitted", "auxiliary group"),
                    claim(dense()),
                )
            })
            .collect::<Vec<_>>();
        let main = claim(commitment(
            AkitaBackendFlavor::OneHot,
            34,
            layout_digest,
            AKITA_ONE_HOT_K256,
        ));

        assert!(validate_trace_batch_statement(&setup, &auxiliary_groups, &main).is_ok());
        setup.max_total_batch_polys = 259;
        assert!(validate_trace_batch_statement(&setup, &auxiliary_groups, &main).is_err());
    }

    #[test]
    fn standalone_session_binds_jolt_metadata_and_the_caller_state() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let setup = AkitaVerifierSetup {
            max_num_vars: 14,
            max_num_polys_per_commitment_group: 1,
            max_total_batch_polys: 1,
            default_layout_digest: [7; 32],
            one_hot_k: AKITA_ONE_HOT_K256,
            schedule_artifacts: AkitaVerifierScheduleArtifacts::Both {
                dense_profile: artifacts.dense_profile(),
                profile: AkitaChunkProfile::default(),
                dense: artifacts
                    .dense_catalog()
                    .unwrap()
                    .to_artifact_bytes()
                    .unwrap()
                    .into(),
                one_hot: artifacts
                    .one_hot_catalog(AKITA_ONE_HOT_K256)
                    .unwrap()
                    .to_artifact_bytes()
                    .unwrap()
                    .into(),
            }
            .into(),
            prepared: None,
            backend_cache: Default::default(),
        };
        let dense = commitment(AkitaBackendFlavor::Dense, 14, [7; 32], 0);
        let session = |domain: &[u8], setup: &AkitaVerifierSetup, commitment: &AkitaCommitment| {
            let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(domain), b"");
            standalone_session(&mut transcript, setup, commitment).unwrap()
        };
        let baseline = session(b"standalone-session", &setup, &dense);
        assert_eq!(baseline, session(b"standalone-session", &setup, &dense));

        assert_ne!(baseline, session(b"another-caller", &setup, &dense));
        let mut changed_layout = dense.clone();
        changed_layout.layout_digest = [8; 32];
        assert_ne!(
            baseline,
            session(b"standalone-session", &setup, &changed_layout)
        );
        let mut changed_default = setup.clone();
        changed_default.default_layout_digest = [8; 32];
        assert_ne!(
            baseline,
            session(b"standalone-session", &changed_default, &dense)
        );
        // The flavor selects the catalog whose digest the session binds.
        let one_hot = commitment(AkitaBackendFlavor::OneHot, 14, [7; 32], AKITA_ONE_HOT_K256);
        assert_ne!(baseline, session(b"standalone-session", &setup, &one_hot));
    }
}
