use akita_params::BasisMode;
use akita_transcript::VerifierChannel;
use akita_types::{GroupBatchStatement, OpeningClaims, PendingEof, PolynomialGroupClaims};
use akita_verifier::SetupPolicy;
use jolt_field::CanonicalBytes;
use jolt_openings::{
    GroupOpeningClaim, OpeningsError, TaggedGroupOpeningClaim, VerifierOpeningClaim,
};
use jolt_transcript::FieldTranscript;

use crate::adapters::{akita_error, invalid_batch, reverse_point, validate_one_hot_k, AkitaConfig};
use crate::deferred::SetupMode;
use crate::one_hot_family::with_one_hot_family;
use crate::pool::with_backend_pool;
use crate::scheme::validate_group_order;
use crate::shape_guard::{
    deserialize_checked_backend_payload, deserialize_checked_grouped_backend_payload,
};
use crate::verifier_resources::PrefixGenerator;
use crate::{
    AkitaBackendFlavor, AkitaBatchProof, AkitaCommitment, AkitaField, AkitaVerificationContext,
    AkitaVerifierSetup, AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};
use akita_config::CommitmentConfig;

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
pub fn standalone_session<T>(
    transcript: &mut T,
    setup: &AkitaVerifierSetup,
    commitment: &AkitaCommitment,
) -> Result<Vec<u8>, OpeningsError>
where
    T: FieldTranscript<AkitaField>,
{
    let catalog_digest = match commitment.backend_flavor {
        AkitaBackendFlavor::Dense => setup.dense_catalog()?.catalog_digest(),
        AkitaBackendFlavor::OneHot => {
            with_one_hot_family!(scheme setup.typed_one_hot_catalog()?, |scheme| scheme.catalog_digest())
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

pub fn validate_trace_batch_statement(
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

fn verify_one_hot_statement(
    setup: &AkitaVerifierSetup,
    proof: &AkitaBatchProof,
    statement: GroupBatchStatement<'_, <AkitaConfig as CommitmentConfig>::ExtField, AkitaField>,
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
        generate_prefixes: Option<PrefixGenerator>,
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
        let (auxiliary_backend, main_backend) = with_one_hot_family!(scheme setup.typed_one_hot_catalog()?, |scheme| {
            deserialize_checked_grouped_backend_payload(
                scheme,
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
        if let Some(generate_prefixes) = generate_prefixes {
            setup.prepare_backend_with(AkitaBackendFlavor::OneHot, generate_prefixes)?;
        }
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

pub struct ValidatedStatement<'a> {
    pub commitment: &'a AkitaCommitment,
    pub point: &'a [AkitaField],
}

pub fn validate_statement(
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

impl AkitaNativeBatching {
    /// Verifies a standalone Akita argument under [`standalone_session`].
    #[cfg(test)]
    fn verify_batch<T>(
        setup: &AkitaVerifierSetup,
        statement: &[VerifierOpeningClaim<AkitaField, AkitaCommitment>],
        proof: &AkitaBatchProof,
        transcript: &mut T,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<AkitaField>,
    {
        Self::verify_batch_with_prefix_generator(setup, statement, proof, transcript, None)
    }

    pub fn verify_batch_with_prefix_generator<T>(
        setup: &AkitaVerifierSetup,
        statement: &[VerifierOpeningClaim<AkitaField, AkitaCommitment>],
        proof: &AkitaBatchProof,
        transcript: &mut T,
        generate_prefixes: Option<PrefixGenerator>,
    ) -> Result<(), OpeningsError>
    where
        T: FieldTranscript<AkitaField>,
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
            AkitaBackendFlavor::Dense => deserialize_checked_backend_payload(
                setup.dense_catalog()?,
                commitment,
                proof.selection(),
                statement.len(),
                &backend_point,
            ),
            AkitaBackendFlavor::OneHot => {
                with_one_hot_family!(scheme setup.typed_one_hot_catalog()?, |scheme| {
                    deserialize_checked_backend_payload(
                        scheme,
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
        if let Some(generate_prefixes) = generate_prefixes {
            setup.prepare_backend_with(commitment.backend_flavor, generate_prefixes)?;
        }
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
        let error =
            AkitaNativeBatching::verify_batch(&transported, &statement, &proof, &mut transcript)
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
