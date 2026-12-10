use crate::{AkitaScheduleArtifacts, AkitaVerificationContext};
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    commit_only_setup_field_elements, GroupCommitPhaseParams, PolynomialGroupLayout,
    PrecommittedGroupProfiles, ScheduleLookupKey, SUPPORTED_COMMITMENT_RING_DIMS,
};
use akita_pcs::custom_source::RootPolyMeta;
use akita_pcs::{AkitaError, CommitOutput, CpuBackend, GroupContext, SourceHandle};
use akita_transcript::TranscriptSponge;
use akita_types::PendingEof;
use jolt_crypto::Commitment;
use jolt_openings::{
    BatchOpeningScheme, CommitmentGroupRole, CommitmentScheme, EvaluationClaim, GroupBatchOpening,
    GroupOpeningClaim, GroupOpeningWithHint, OpeningsError, TaggedGroupOpeningClaim,
    TransparentObjectSetup, VerifierCommitmentScheme, VerifierGroupBatchOpening,
    VerifierOpeningClaim,
};
use jolt_poly::{MultilinearPoly, OneHotPolynomial, Polynomial};
use jolt_transcript::{FieldTranscript, ProverState, VerifierState};
use serde::{Deserialize, Serialize};
use std::{
    collections::{btree_map::Entry, BTreeMap},
    sync::Arc,
    thread,
};

use crate::adapters::{
    akita_error, akita_ordered_evaluations, commit_failed, dense_polynomials, invalid_batch,
    invalid_setup, one_hot_polynomial, owned_one_hot_polynomial, serialize_akita,
    validate_one_hot_k, with_backend_pool, with_beside_pool, with_prover_backend_pool,
    AkitaBackend, AkitaBackendCommitment, AkitaBackendDensePoly, AkitaBackendExtField,
    AkitaBackendFlavor, AkitaBackendHint, AkitaBackendOneHotPoly, AkitaBatchProof, AkitaCommitment,
    AkitaField, AkitaHintSource, AkitaLayoutDigest, AkitaProverHint, AkitaProverSetup,
    AkitaSetupFlavor, AkitaSetupParams, AkitaVerifierSetup, FullWidthBackendSetup,
    AKITA_SOURCE_RING_DIMENSION,
};
use crate::configs::AkitaChunkProfile;
use crate::deferred::SetupMode;
use crate::native_batching::{AkitaNativeBatchPolynomials, AkitaNativeBatching};
use crate::one_hot_family::with_one_hot_family;
#[cfg(all(feature = "metal", target_os = "macos"))]
use crate::trace_onehot::no_selected_row;
use crate::trace_onehot::{TraceOneHotColumn, TraceOneHotRows};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AkitaScheme;

/// Jolt's prover transcript over the sponge Akita's opening runs in.
pub type AkitaProverTranscript = ProverState<TranscriptSponge>;
/// Jolt's verifier transcript over the sponge Akita's opening runs in.
pub type AkitaVerifierTranscript<'a> = VerifierState<'a, TranscriptSponge>;

fn split_commit_output(
    output: CommitOutput<AkitaField, AkitaBackendExtField>,
) -> (AkitaBackendCommitment, AkitaBackendHint) {
    (output.committed_group, output.private_handle)
}

/// Commits one imported one-hot source group under the setup's K-specific
/// scheme; `context` names the precommitted groups the row is keyed on.
fn commit_one_hot_source(
    setup: &AkitaProverSetup,
    backend: &AkitaBackend,
    source: &SourceHandle<AkitaField, AkitaBackendExtField>,
    context: GroupContext<'_>,
) -> Result<(AkitaBackendCommitment, AkitaBackendHint), AkitaError> {
    let scheme = setup
        .verifier
        .one_hot_scheme()
        .map_err(|error| AkitaError::InvalidSetup(error.to_string()))?;
    with_one_hot_family!(scheme scheme, |scheme| backend.commit(
        scheme.schedules(),
        source,
        context
    ))
    .map(split_commit_output)
}

/// Prover seam for committing the native trace columns directly from selected one-hot rows.
pub trait TraceOneHotCommitment: CommitmentScheme {
    /// Witness chunk profile fixed by preprocessing.
    fn akita_chunk_profile(setup: &Self::VerifierSetup) -> AkitaChunkProfile;

    fn commit_trace_one_hot(
        setup: &Self::ProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        group_hints: &[&Self::OpeningHint],
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError>;

    /// Commits the trace together with the auxiliary group that follows
    /// `group_hints` in the canonical order: `last_group` commits that group
    /// and `last_hint` reads its opening hint. The result equals committing
    /// the group first and the trace after it; an implementation may run the
    /// two side by side when it can tell the group's profile in advance.
    fn commit_trace_one_hot_beside<T: Send, E: Send>(
        setup: &Self::ProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        group_hints: &[&Self::OpeningHint],
        last_group: impl FnOnce() -> Result<T, E> + Send,
        last_hint: impl Fn(&T) -> &Self::OpeningHint,
    ) -> Result<(T, TraceCommitResult<Self>), E> {
        let last = last_group()?;
        let mut hints = group_hints.to_vec();
        hints.push(last_hint(&last));
        let committed = Self::commit_trace_one_hot(setup, layout_digest, rows, &hints);
        Ok((last, committed))
    }

    /// Releases backend state that can be rebuilt before the opening proof.
    fn release_post_commit_residency(setup: &Self::ProverSetup) -> Result<(), OpeningsError>;
}

/// The trace result is separate from the last auxiliary group's result.
pub type TraceCommitResult<PCS> = Result<
    (
        <PCS as Commitment>::Output,
        <PCS as CommitmentScheme>::OpeningHint,
    ),
    OpeningsError,
>;

/// Strictly ascending roles make the ordered commitment group list
/// unambiguous and forbid duplicate or permuted groups.
pub(crate) fn validate_group_order(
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

impl AkitaScheme {
    pub fn commit_group(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
        polynomials: &[Polynomial<AkitaField>],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let first = polynomials
            .first()
            .ok_or_else(|| invalid_batch("Akita commitment group must contain a polynomial"))?;
        let num_vars = first.num_vars();

        Self::validate_commit_shape(setup, num_vars, polynomials.len())?;
        for polynomial in polynomials {
            if polynomial.num_vars() != num_vars {
                return Err(invalid_batch(format!(
                    "Akita commitment group mixes {}-variable and {num_vars}-variable polynomials",
                    polynomial.num_vars()
                )));
            }
        }

        let dense = dense_polynomials(polynomials)?;
        Self::commit_dense_backend(
            setup.dense_backend()?.1,
            setup.verifier.dense_scheme()?.schedules(),
            layout_digest,
            num_vars,
            dense,
        )
    }

    /// Commits a group of row-major one-hot polynomials through the
    /// backend's one-hot flavor as one commitment object whose members are
    /// opened together at a shared point.
    pub fn commit_one_hot_group(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
        polynomials: &[OneHotPolynomial],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let first = polynomials
            .first()
            .ok_or_else(|| invalid_batch("Akita commitment group must contain a polynomial"))?;
        let num_vars = first.num_vars();
        Self::validate_commit_shape(setup, num_vars, polynomials.len())?;
        let backend_polynomials = polynomials
            .iter()
            .map(|polynomial| {
                if polynomial.num_vars() != num_vars {
                    return Err(invalid_batch(format!(
                        "Akita commitment group mixes {}-variable and {num_vars}-variable polynomials",
                        polynomial.num_vars()
                    )));
                }
                one_hot_polynomial(polynomial, setup.one_hot_k())?
                .ok_or_else(|| {
                    invalid_batch(format!(
                        "Akita one-hot commitment group requires row-major K={} one-hot polynomials",
                        setup.one_hot_k()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let poly_count = backend_polynomials.len();
        let (backend_commitment, backend_hint) =
            Self::commit_one_hot_backend(setup, backend_polynomials)?;
        Self::package_commitment(
            layout_digest,
            num_vars,
            backend_commitment,
            backend_hint,
            AkitaHintSource::OneHot {
                poly_count,
                one_hot_k: setup.one_hot_k(),
            },
        )
    }

    /// Commits owned one-hot columns without cloning their hot-index buffers
    /// at the Jolt/Akita boundary. The opening hint retains the backend
    /// representations needed by the prover.
    pub fn commit_one_hot_group_owned(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
        polynomials: Vec<OneHotPolynomial>,
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let first = polynomials
            .first()
            .ok_or_else(|| invalid_batch("Akita commitment group must contain a polynomial"))?;
        let num_vars = first.num_vars();
        Self::validate_commit_shape(setup, num_vars, polynomials.len())?;
        let backend_polynomials = polynomials
            .into_iter()
            .map(|polynomial| {
                if polynomial.num_vars() != num_vars {
                    return Err(invalid_batch(format!(
                        "Akita commitment group mixes {}-variable and {num_vars}-variable polynomials",
                        polynomial.num_vars()
                    )));
                }
                owned_one_hot_polynomial(polynomial, setup.one_hot_k())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let poly_count = backend_polynomials.len();
        let (backend_commitment, backend_hint) =
            Self::commit_one_hot_backend(setup, backend_polynomials)?;
        Self::package_commitment(
            layout_digest,
            num_vars,
            backend_commitment,
            backend_hint,
            AkitaHintSource::OneHot {
                poly_count,
                one_hot_k: setup.one_hot_k(),
            },
        )
    }

    /// Commits the native trace batch without constructing per-column
    /// index vectors or Akita's generic one-hot block representation.
    pub fn commit_trace_one_hot(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        group_hints: &[&AkitaProverHint],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let profiles = if group_hints.is_empty() {
            None
        } else {
            Some(Self::group_profiles(setup, group_hints, None)?)
        };
        Self::commit_trace_one_hot_under(setup, layout_digest, rows, profiles, false)
    }

    /// Caches the first validated catalog profile for a bounded dense object over `num_vars` variables.
    /// Without a cached profile, [`TraceOneHotCommitment::commit_trace_one_hot_beside`] runs sequentially.
    pub fn predict_bounded_object_profile(setup: &AkitaProverSetup, num_vars: usize) {
        let Some(backend_setup) = setup
            .one_hot_backend_prover_setup
            .as_deref()
            .or(setup.backend_prover_setup.as_deref())
        else {
            return;
        };
        let Ok(scheme) = setup.prover_bounded_dense_scheme() else {
            return;
        };
        let desc = backend_setup.expanded.descriptor();
        if desc.max_num_batched_polys == 0 || num_vars > desc.max_num_vars {
            return;
        }
        let key = ScheduleLookupKey::single(PolynomialGroupLayout::singleton(num_vars));
        let Ok(row) = scheme.schedules().resolve_key(&key) else {
            return;
        };
        let profile = row.profiles().final_group;
        if profile
            .validate_frozen_precommit(profile.inner.matrix.sis_modulus_profile().field_bits())
            .is_err()
        {
            return;
        }
        let Ok(required) = commit_only_setup_field_elements(
            &profile.inner.matrix,
            &profile.outer.matrix,
            profile.outer_slice_count,
        ) else {
            return;
        };
        if required > backend_setup.expanded.shared_matrix().num_field_elements() {
            return;
        }
        let _retained = setup.bounded_object_profile.get_or_init(|| profile);
    }

    /// Tries to prepare the Metal trace matrix transforms using the cached auxiliary group profile.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub fn prepare_trace_commit_matrix(
        setup: &AkitaProverSetup,
        num_rows: usize,
        num_columns: usize,
    ) {
        struct TraceShape {
            num_rows: usize,
            num_columns: usize,
        }
        impl TraceOneHotRows for TraceShape {
            fn num_rows(&self) -> usize {
                self.num_rows
            }
            fn num_columns(&self) -> usize {
                self.num_columns
            }
            fn fill_row(&self, _row: usize, selected_rows: &mut [u8]) {
                selected_rows.fill(no_selected_row());
            }
        }
        let Some(Ok(profiles)) = setup
            .bounded_object_profile
            .get()
            .copied()
            .map(|predicted| Self::group_profiles(setup, &[], Some(&predicted)))
        else {
            return;
        };
        let stopped = Self::commit_trace_one_hot_under(
            setup,
            [0; 32],
            Arc::new(TraceShape {
                num_rows,
                num_columns,
            }),
            Some(profiles),
            true,
        );
        debug_assert!(stopped.is_err());
    }

    fn hint_profile(hint: &AkitaProverHint) -> Option<GroupCommitPhaseParams> {
        hint.backend.as_ref().map(|(group, _)| *group.profile())
    }

    fn commit_trace_one_hot_under(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        profiles: Option<PrecommittedGroupProfiles>,
        prepare_matrix: bool,
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let source = TraceOneHotColumn::new(setup.one_hot_k(), AKITA_SOURCE_RING_DIMENSION, rows)
            .map_err(commit_failed)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let source = {
            let verified_generation = setup.verified_matrix_generation.get().copied();
            let mut source = source;
            for column in &mut source {
                column.prepare_commit_matrix = prepare_matrix;
                column.verified_matrix_generation = verified_generation;
            }
            source
        };
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let _ = prepare_matrix;
        let num_vars = RootPolyMeta::num_vars(
            source
                .first()
                .ok_or_else(|| commit_failed("empty trace batch"))?,
        );
        let poly_count = source.len();
        Self::validate_commit_shape(setup, num_vars, poly_count)?;
        let one_hot_k = setup.one_hot_k();
        let (_, backend) = setup.one_hot_backend()?;
        let run_commit = || {
            let source = backend.import_source(source)?;
            let context = profiles.as_ref().map_or_else(
                GroupContext::scheduler_without_precommitted_groups,
                GroupContext::scheduler_with_precommitted_groups,
            );
            commit_one_hot_source(setup, backend, &source, context)
        };
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if !prepare_matrix {
            crate::trace_onehot::metal_commit::spawn_background_prewarm();
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let commit_result = if prepare_matrix {
            thread::scope(|scope| {
                let pools = scope.spawn(crate::adapters::warm_backend_pools);
                let result = run_commit();
                pools
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                result
            })
        } else {
            with_prover_backend_pool(run_commit)
        };
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let commit_result = with_prover_backend_pool(run_commit);
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if !prepare_matrix {
            crate::trace_onehot::metal_commit::join_background_prewarm();
        }
        let (backend_commitment, backend_hint) = commit_result.map_err(commit_failed)?;
        Self::package_commitment(
            layout_digest,
            num_vars,
            backend_commitment,
            backend_hint,
            AkitaHintSource::TraceOneHot {
                poly_count,
                one_hot_k,
            },
        )
    }

    fn commit_one_hot_backend(
        setup: &AkitaProverSetup,
        polynomials: Vec<AkitaBackendOneHotPoly>,
    ) -> Result<(AkitaBackendCommitment, AkitaBackendHint), OpeningsError> {
        let (_, backend) = setup.one_hot_backend()?;
        with_prover_backend_pool(|| {
            let source = backend.import_source(polynomials)?;
            commit_one_hot_source(
                setup,
                backend,
                &source,
                GroupContext::scheduler_without_precommitted_groups(),
            )
        })
        .map_err(commit_failed)
    }

    /// Freezes the ordered group profiles the final trace group commits
    /// against. Order is the caller's canonical role order; the backend keys the
    /// grouped row on this exact sequence.
    /// Appends `last`, when supplied, as the final auxiliary group's predicted profile.
    fn group_profiles(
        setup: &AkitaProverSetup,
        group_hints: &[&AkitaProverHint],
        last: Option<&GroupCommitPhaseParams>,
    ) -> Result<PrecommittedGroupProfiles, OpeningsError> {
        let groups = group_hints.len() + usize::from(last.is_some());
        if groups == 0 {
            return Err(invalid_batch(
                "Akita grouped trace opening requires at least one auxiliary group",
            ));
        }
        let required = groups
            .checked_add(1)
            .ok_or_else(|| invalid_batch("Akita auxiliary group count overflows"))?;
        if setup.max_total_batch_polys() < required {
            return Err(invalid_batch(format!(
                "Akita grouped trace opening requires total polynomial capacity {required}, setup has {}",
                setup.max_total_batch_polys()
            )));
        }
        let mut profiles = Vec::with_capacity(groups);
        for hint in group_hints {
            if hint.commitment.backend_flavor != AkitaBackendFlavor::Dense
                || hint.commitment.poly_count != 1
                || !matches!(hint.source, AkitaHintSource::Dense { .. })
            {
                return Err(invalid_batch(
                    "Akita auxiliary group must contain one dense polynomial",
                ));
            }
            let (auxiliary_group, _) = hint.backend.as_ref().ok_or_else(|| {
                invalid_batch("Akita auxiliary group is missing backend opening data")
            })?;
            profiles.push(*auxiliary_group.profile());
        }
        profiles.extend(last.copied());
        PrecommittedGroupProfiles::from_profiles(profiles).map_err(akita_error)
    }

    fn validate_commit_shape(
        setup: &AkitaProverSetup,
        num_vars: usize,
        poly_count: usize,
    ) -> Result<(), OpeningsError> {
        if num_vars != setup.max_num_vars() {
            return Err(invalid_batch(format!(
                "Akita commitment dimension {num_vars} does not match exact setup dimension {}",
                setup.max_num_vars()
            )));
        }
        if poly_count > setup.max_num_polys_per_commitment_group() {
            return Err(invalid_batch(format!(
                "Akita commitment group has {poly_count} polynomials but setup supports {}",
                setup.max_num_polys_per_commitment_group()
            )));
        }
        Ok(())
    }

    fn package_commitment(
        layout_digest: AkitaLayoutDigest,
        num_vars: usize,
        backend_commitment: AkitaBackendCommitment,
        backend_hint: AkitaBackendHint,
        source: AkitaHintSource,
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let backend_flavor = source.backend_flavor();
        let one_hot_k = match source {
            AkitaHintSource::Dense { .. } => 0,
            AkitaHintSource::OneHot { one_hot_k, .. }
            | AkitaHintSource::TraceOneHot { one_hot_k, .. } => one_hot_k,
        };
        let commitment = AkitaCommitment {
            backend_flavor,
            layout_digest,
            num_vars,
            poly_count: source.len(),
            one_hot_k,
            backend_coeff_len: backend_commitment.rows().coeff_len(),
            serialized_backend_bytes: serialize_akita(backend_commitment.commitment())?,
        };
        Ok((
            commitment.clone(),
            AkitaProverHint {
                commitment,
                backend: Some((backend_commitment, backend_hint)),
                source,
            },
        ))
    }

    fn commit_dense_backend<Cfg>(
        backend: &AkitaBackend,
        schedules: &TrustedScheduleCatalog<Cfg>,
        layout_digest: AkitaLayoutDigest,
        num_vars: usize,
        dense: Vec<AkitaBackendDensePoly>,
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError>
    where
        Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaBackendExtField>,
    {
        let poly_count = dense.len();
        let (backend_commitment, backend_hint) = with_prover_backend_pool(|| {
            let source = backend.import_source(dense)?;
            backend.commit(
                schedules,
                &source,
                GroupContext::scheduler_without_precommitted_groups(),
            )
        })
        .map(split_commit_output)
        .map_err(commit_failed)?;
        Self::package_commitment(
            layout_digest,
            num_vars,
            backend_commitment,
            backend_hint,
            AkitaHintSource::Dense { poly_count },
        )
    }
}

impl TraceOneHotCommitment for AkitaScheme {
    fn akita_chunk_profile(setup: &Self::VerifierSetup) -> AkitaChunkProfile {
        setup.akita_chunk_profile()
    }

    fn commit_trace_one_hot(
        setup: &Self::ProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        group_hints: &[&Self::OpeningHint],
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        Self::commit_trace_one_hot(setup, layout_digest, rows, group_hints)
    }

    fn commit_trace_one_hot_beside<T: Send, E: Send>(
        setup: &Self::ProverSetup,
        layout_digest: [u8; 32],
        rows: Arc<dyn TraceOneHotRows>,
        group_hints: &[&Self::OpeningHint],
        last_group: impl FnOnce() -> Result<T, E> + Send,
        last_hint: impl Fn(&T) -> &Self::OpeningHint,
    ) -> Result<(T, TraceCommitResult<Self>), E> {
        let sequential = |last: T| {
            let mut hints = group_hints.to_vec();
            hints.push(last_hint(&last));
            let committed =
                Self::commit_trace_one_hot(setup, layout_digest, Arc::clone(&rows), &hints);
            (last, committed)
        };
        let Some(predicted) = setup.bounded_object_profile.get().copied() else {
            return Ok(sequential(last_group()?));
        };
        let (last, committed) = thread::scope(|scope| {
            let group = scope.spawn(move || with_beside_pool(last_group));
            let committed =
                Self::group_profiles(setup, group_hints, Some(&predicted)).and_then(|profiles| {
                    Self::commit_trace_one_hot_under(
                        setup,
                        layout_digest,
                        Arc::clone(&rows),
                        Some(profiles),
                        false,
                    )
                });
            let last = group
                .join()
                .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            last.map(|last| (last, committed))
        })?;
        // The trace schedule is keyed by the exact auxiliary profiles, so a mismatch requires recommitting.
        if Self::hint_profile(last_hint(&last)) == Some(predicted) {
            Ok((last, committed))
        } else {
            tracing::warn!("auxiliary group profile differs from its prediction; recommitting");
            Ok(sequential(last))
        }
    }

    fn release_post_commit_residency(setup: &Self::ProverSetup) -> Result<(), OpeningsError> {
        setup.release_post_commit_ntt_residency()
    }
}

impl Commitment for AkitaScheme {
    type Output = AkitaCommitment;
}

impl AkitaScheme {
    /// [`CommitmentScheme::setup`] that rejects a request whose flat public
    /// matrix needs more than `matrix_byte_limit` bytes with
    /// [`OpeningsError::SetupExceedsBudget`], before allocating the one-hot
    /// backend setup. Only the one-hot single-chunk setup is priced,
    /// including grouped rows, which that matrix covers because it is sized
    /// from the grouped catalog. Full-width dense groups build separate,
    /// unpriced backend setups, so they and every other shape fail with
    /// [`OpeningsError::InvalidSetup`] before any setup work.
    ///
    /// Passing prices only that matrix, not the complete setup: schedule
    /// catalogs, backend caches, the setup-prefix export's buffers,
    /// commitments and hints, and verifier preparation are not counted.
    /// [`CommitmentScheme::setup`] checks no limit.
    pub fn setup_with_matrix_byte_limit(
        params: AkitaSetupParams,
        matrix_byte_limit: usize,
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        if params.flavor != AkitaSetupFlavor::OneHot
            || params.akita_chunk_profile != AkitaChunkProfile::default()
            || params
                .grouped_schedule
                .as_ref()
                .is_some_and(|request| request.full_width_arities().next().is_some())
        {
            return Err(OpeningsError::InvalidSetup(
                "a matrix byte limit prices only the one-hot single-chunk setup without full-width dense groups".into(),
            ));
        }
        Self::build_setup(params, Some(matrix_byte_limit))
    }

    fn build_setup(
        params: AkitaSetupParams,
        matrix_byte_limit: Option<usize>,
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        let verifier = Self::verifier_setup_from_params(&params)?;
        let artifacts = &params.schedule_artifacts;
        let one_hot_log_k = validate_one_hot_k(params.one_hot_k).map_err(invalid_setup)?;
        let (backend_prover_setup, cpu_backend, backend_verifier_setup) =
            if params.flavor == AkitaSetupFlavor::OneHot {
                (None, None, None)
            } else {
                let scheme = verifier.dense_scheme()?;
                let backend_prover_setup = with_backend_pool(|| {
                    scheme.setup_prover(params.max_num_vars, params.max_total_batch_polys)
                })
                .map_err(invalid_setup)?;
                let cpu_backend = CpuBackend::new(Arc::clone(&backend_prover_setup.expanded))
                    .map_err(invalid_setup)?;
                let backend_verifier_setup =
                    with_backend_pool(|| scheme.setup_verifier(&backend_prover_setup))
                        .map_err(invalid_setup)?;
                (
                    Some(Arc::new(backend_prover_setup)),
                    Some(Arc::new(cpu_backend)),
                    Some(backend_verifier_setup),
                )
            };
        let (one_hot_backend_prover_setup, one_hot_cpu_backend, one_hot_backend_verifier_setup) =
            if params.max_num_vars >= one_hot_log_k && params.flavor != AkitaSetupFlavor::Dense {
                let backend_prover_setup =
                    crate::adapters::one_hot_setup_prover(&verifier, matrix_byte_limit)?;
                let cpu_backend = CpuBackend::new(Arc::clone(&backend_prover_setup.expanded))
                    .map_err(invalid_setup)?;
                let backend_verifier_setup =
                    crate::adapters::one_hot_setup_verifier(&verifier, &backend_prover_setup)?;
                (
                    Some(Arc::new(backend_prover_setup)),
                    Some(Arc::new(cpu_backend)),
                    Some(backend_verifier_setup),
                )
            } else {
                (None, None, None)
            };
        let mut full_width = BTreeMap::new();
        if let Some(request) = &params.grouped_schedule {
            let arities = request.full_width_arities().collect::<Vec<_>>();
            if !arities.is_empty() {
                let scheme = artifacts.full_dense_scheme().map_err(invalid_setup)?;
                for num_vars in arities {
                    if let Entry::Vacant(entry) = full_width.entry(num_vars) {
                        // The grouped catalog provisions each admitted precommitted
                        // group's matrix, including full-width dense commitments.
                        let (expanded, backend) = if let (Some(setup), Some(backend)) =
                            (&one_hot_backend_prover_setup, &one_hot_cpu_backend)
                        {
                            (Arc::clone(&setup.expanded), Arc::clone(backend))
                        } else {
                            let setup = with_backend_pool(|| scheme.setup_prover(num_vars, 1))
                                .map_err(invalid_setup)?;
                            let backend = CpuBackend::new(Arc::clone(&setup.expanded))
                                .map_err(invalid_setup)?;
                            (setup.expanded, Arc::new(backend))
                        };
                        let _ = entry.insert(Arc::new(FullWidthBackendSetup {
                            scheme: scheme.clone(),
                            expanded,
                            backend,
                        }));
                    }
                }
            }
        }
        verifier.prime_backend_cache(backend_verifier_setup, one_hot_backend_verifier_setup)?;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let one_hot_matrix_seed_key = one_hot_backend_prover_setup.as_ref().map(|setup| {
            (
                setup.expanded.descriptor().setup_seed.clone(),
                setup.expanded.shared_matrix().num_field_elements(),
            )
        });
        let prover = AkitaProverSetup {
            bounded_object_profile: Default::default(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            verified_matrix_generation: Default::default(),
            #[cfg(all(feature = "metal", target_os = "macos"))]
            one_hot_matrix_seed_key,
            bounded_dense_scheme: Default::default(),
            inherited_setup: None,
            full_width,
            backend_prover_setup,
            cpu_backend,
            one_hot_backend_prover_setup,
            one_hot_cpu_backend,
            schedule_artifacts: params.schedule_artifacts,
            verifier: verifier.clone(),
        };
        Ok((prover, verifier))
    }
}

impl VerifierCommitmentScheme for AkitaScheme {
    type Field = AkitaField;
    type Proof = AkitaBatchProof;
    type VerifierSetup = AkitaVerifierSetup;
    type VerificationContext<'a> = AkitaVerificationContext<'a>;

    fn verify(
        commitment: &Self::Output,
        point: &[Self::Field],
        eval: Self::Field,
        proof: &Self::Proof,
        setup: &Self::VerifierSetup,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<(), OpeningsError> {
        let statement = vec![VerifierOpeningClaim {
            commitment: commitment.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), eval),
        }];
        <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            setup, &statement, proof, transcript,
        )
    }
}

impl CommitmentScheme for AkitaScheme {
    type ProverSetup = AkitaProverSetup;
    type OpeningHint = AkitaProverHint;
    type SetupParams = AkitaSetupParams;

    fn setup(
        params: Self::SetupParams,
    ) -> Result<(Self::ProverSetup, Self::VerifierSetup), OpeningsError> {
        Self::build_setup(params, None)
    }

    fn verifier_setup(prover_setup: &Self::ProverSetup) -> Self::VerifierSetup {
        prover_setup.verifier.clone()
    }

    fn commit<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        let num_vars = poly.num_vars();
        Self::validate_commit_shape(setup, num_vars, 1)?;
        if let Some(one_hot) = one_hot_polynomial(poly, setup.one_hot_k())? {
            let (backend_commitment, backend_hint) =
                Self::commit_one_hot_backend(setup, vec![one_hot])?;
            return Self::package_commitment(
                setup.default_layout_digest(),
                num_vars,
                backend_commitment,
                backend_hint,
                AkitaHintSource::OneHot {
                    poly_count: 1,
                    one_hot_k: setup.one_hot_k(),
                },
            );
        }

        if poly.is_one_hot() {
            return Err(invalid_batch(format!(
                "Akita one-hot commitments require row-major K={}",
                setup.one_hot_k()
            )));
        }

        let evals = akita_ordered_evaluations(poly)?;
        let dense =
            vec![AkitaBackendDensePoly::from_field_evals(num_vars, evals).map_err(akita_error)?];
        Self::commit_dense_backend(
            setup.dense_backend()?.1,
            setup.verifier.dense_scheme()?.schedules(),
            setup.default_layout_digest(),
            num_vars,
            dense,
        )
    }

    fn open<P: MultilinearPoly<Self::Field> + ?Sized>(
        poly: &P,
        point: &[Self::Field],
        eval: Self::Field,
        setup: &Self::ProverSetup,
        hint: Option<Self::OpeningHint>,
        transcript: &mut impl FieldTranscript<Self::Field>,
    ) -> Result<Self::Proof, OpeningsError> {
        let hint = match hint {
            Some(hint) => hint,
            None => Self::commit(poly, setup)?.1,
        };
        let statement = vec![VerifierOpeningClaim {
            commitment: hint.commitment.clone(),
            evaluation: EvaluationClaim::new(point.to_vec(), eval),
        }];
        let polynomials: AkitaNativeBatchPolynomials<'_> =
            vec![&poly as &(dyn MultilinearPoly<AkitaField> + '_)];
        <AkitaNativeBatching as BatchOpeningScheme>::prove_batch(
            setup,
            statement,
            polynomials,
            hint,
            transcript,
        )
    }

    /// Commits a group of row-major one-hot polynomials through the backend's
    /// one-hot flavor — [`AkitaScheme::commit_one_hot_group`] behind the
    /// scheme-generic seam (the trait object's `one_hot_indices` accessor
    /// feeds the same backend representation, so the commitment is
    /// byte-identical to the inherent paths).
    fn commit_batch(
        polynomials: &[&dyn MultilinearPoly<Self::Field>],
        layout_digest: [u8; 32],
        setup: &Self::ProverSetup,
    ) -> Result<(Self::Output, Self::OpeningHint), OpeningsError> {
        let first = polynomials
            .first()
            .ok_or_else(|| invalid_batch("Akita commitment group must contain a polynomial"))?;
        let num_vars = first.num_vars();
        Self::validate_commit_shape(setup, num_vars, polynomials.len())?;
        let backend_polynomials = polynomials
            .iter()
            .map(|polynomial| {
                if polynomial.num_vars() != num_vars {
                    return Err(invalid_batch(format!(
                        "Akita commitment group mixes {}-variable and {num_vars}-variable polynomials",
                        polynomial.num_vars()
                    )));
                }
                one_hot_polynomial(*polynomial, setup.one_hot_k())?
                .ok_or_else(|| {
                    invalid_batch(format!(
                        "Akita one-hot commitment group requires row-major K={} one-hot polynomials",
                        setup.one_hot_k()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let poly_count = backend_polynomials.len();
        let (backend_commitment, backend_hint) =
            Self::commit_one_hot_backend(setup, backend_polynomials)?;
        Self::package_commitment(
            layout_digest,
            num_vars,
            backend_commitment,
            backend_hint,
            AkitaHintSource::OneHot {
                poly_count,
                one_hot_k: setup.one_hot_k(),
            },
        )
    }
}

/// Jolt's trace batch, run inside Jolt's own sponge.
impl VerifierGroupBatchOpening for AkitaScheme {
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

impl GroupBatchOpening for AkitaScheme {
    fn prove_batch(
        setup: &Self::ProverSetup,
        auxiliary_groups: Vec<GroupOpeningWithHint<Self::Field, Self::Output, Self::OpeningHint>>,
        final_group: GroupOpeningClaim<Self::Field, Self::Output>,
        final_hint: Self::OpeningHint,
        transcript: &mut ProverState<Self::Sponge>,
    ) -> Result<Self::Proof, OpeningsError> {
        AkitaNativeBatching::prove_trace_batch(
            setup,
            auxiliary_groups,
            final_group,
            final_hint,
            transcript,
        )
    }
}

fn commit_bounded_poly(
    setup: &AkitaProverSetup,
    num_vars: usize,
    poly: AkitaBackendDensePoly,
    layout_digest: [u8; 32],
) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
    let backend = setup
        .one_hot_cpu_backend
        .as_deref()
        .or(setup.cpu_backend.as_deref())
        .ok_or_else(|| invalid_setup("bounded object has no prepared backend owner"))?;
    let scheme = setup.prover_bounded_dense_scheme()?;
    AkitaScheme::commit_dense_backend(
        backend,
        scheme.schedules(),
        layout_digest,
        num_vars,
        vec![poly],
    )
}

impl TransparentObjectSetup for AkitaScheme {
    type SetupContext = Arc<AkitaScheduleArtifacts>;

    /// The singleton commitment-object setup convention for advice and direct
    /// committed-program objects: one polynomial at `num_vars`, seeded by the
    /// object plan's layout digest. Every bounded-dense object commits through
    /// the dense flavor, so the costly one-hot backend setup is never built.
    fn transparent_object_setup(
        context: &Self::SetupContext,
        num_vars: usize,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        Self::setup(AkitaSetupParams::dense_only(
            num_vars,
            1,
            layout_digest,
            context.clone(),
        ))
    }

    fn commit_bounded_object(
        setup: &Self::ProverSetup,
        num_vars: usize,
        values: Vec<Self::Field>,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let poly =
            AkitaBackendDensePoly::from_field_prefix(num_vars, values).map_err(akita_error)?;
        commit_bounded_poly(setup, num_vars, poly, layout_digest)
    }

    fn commit_bounded_u64_diffs(
        setup: &Self::ProverSetup,
        num_vars: usize,
        prefix_len: usize,
        diff: impl Fn(usize) -> (u64, u64) + Send + Sync,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let poly = AkitaBackendDensePoly::from_signed_u64_diffs(num_vars, prefix_len, diff)
            .map_err(akita_error)?;
        commit_bounded_poly(setup, num_vars, poly, layout_digest)
    }

    fn commit_full_width_object<P: MultilinearPoly<Self::Field> + ?Sized>(
        setup: &Self::ProverSetup,
        poly: &P,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaCommitment, AkitaProverHint), OpeningsError> {
        let num_vars = poly.num_vars();
        let cached = setup.full_width.get(&num_vars).ok_or_else(|| {
            invalid_setup("full-width object arity was not admitted during preprocessing")
        })?;
        let dense = vec![match poly.dense_evaluation_prefix() {
            Some(prefix) => {
                // `from_field_prefix` pads to a multiple of the largest supported
                // commitment ring dimension (Akita's private `MIN_FLAT_COEFF_LEN`);
                // this capacity keeps that padding from growing the copy.
                let [.., alignment] = SUPPORTED_COMMITMENT_RING_DIMS;
                let mut values = Vec::with_capacity(prefix.len().next_multiple_of(alignment));
                values.extend_from_slice(prefix);
                AkitaBackendDensePoly::from_field_prefix(num_vars, values)
            }
            None => {
                AkitaBackendDensePoly::from_field_evals(num_vars, akita_ordered_evaluations(poly)?)
            }
        }
        .map_err(akita_error)?];
        Self::commit_dense_backend(
            &cached.backend,
            cached.scheme.schedules(),
            layout_digest,
            num_vars,
            dense,
        )
    }

    fn transparent_setup_context(setup: &Self::ProverSetup) -> &Self::SetupContext {
        &setup.schedule_artifacts
    }

    fn retag_transparent_object_setup(
        setup: &AkitaProverSetup,
        layout_digest: [u8; 32],
    ) -> Result<(AkitaProverSetup, AkitaVerifierSetup), OpeningsError> {
        let _ = setup.dense_backend()?;
        if setup.max_num_polys_per_commitment_group() != 1 || setup.max_total_batch_polys() != 1 {
            return Err(invalid_batch(
                "a transparent object setup must admit one polynomial",
            ));
        }
        let mut retagged = setup.clone();
        retagged.verifier.default_layout_digest = layout_digest;
        let verifier = retagged.verifier.clone();
        Ok((retagged, verifier))
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests unwrap successful PCS operations")]
    #![expect(clippy::expect_used, reason = "tests assert successful proof setup")]
    #![expect(clippy::indexing_slicing, reason = "tests index fixture data")]
    #![expect(clippy::panic, reason = "tests reject impossible fixture variants")]

    use super::*;
    use crate::adapters::{AkitaVerifierScheduleArtifacts, AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256};
    use crate::configs::JoltDenseBounded;
    use crate::one_hot_family::OneHotFamily;
    use crate::AkitaOneHotScheduleArtifact;
    use akita_config::CommitmentConfig;
    use akita_params::PolynomialGroupLayout;
    use akita_schedules::ValidatedScheduleCatalog;
    use jolt_field::{Ring, Zero};
    use jolt_transcript::{prover_transcript, Blake2b512};

    #[test]
    fn full_width_objects_do_not_widen_bounded_dense_commitments() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        use crate::schedule_registry::{DenseGroupLayout, GroupedScheduleParams};
        let mut params = AkitaSetupParams::dense_only(14, 1, [7; 32], artifacts);
        params.grouped_schedule = Some(GroupedScheduleParams::new(
            None,
            None,
            vec![DenseGroupLayout::FullWidth { num_vars: 14 }],
            PolynomialGroupLayout::new(14, 1),
        ));
        let (bounded, _) = AkitaScheme::setup(params).unwrap();
        let polynomial = Polynomial::new(vec![AkitaField::pow2(80); 1 << 14]);
        assert!(AkitaScheme::commit(&polynomial, &bounded).is_err());
        assert!(AkitaScheme::commit_bounded_object(
            &bounded,
            14,
            vec![AkitaField::pow2(80)],
            [7; 32],
        )
        .is_err());
        let (commitment, hint) =
            AkitaScheme::commit_full_width_object(&bounded, &polynomial, [7; 32]).unwrap();
        assert_eq!(commitment, hint.commitment);
        assert_eq!(commitment.num_vars, polynomial.num_vars());

        for live in [0, 1, 4097, 1 << 14] {
            let prefix = vec![AkitaField::from_u64(3); live];
            let (compact, _) =
                AkitaScheme::commit_bounded_object(&bounded, 14, prefix.clone(), [7; 32]).unwrap();
            let mut full = prefix;
            full.resize(1 << 14, AkitaField::zero());
            let (expected, _) = AkitaScheme::commit(&Polynomial::new(full), &bounded).unwrap();
            assert_eq!(compact, expected);
        }

        for pairs in [
            vec![],
            vec![(u64::MAX, 0), (0, u64::MAX), (0, 0), (17, 999)],
            (0..4097usize)
                .map(|i| {
                    (
                        (i as u64).wrapping_mul(1_000_003),
                        (i as u64).wrapping_mul(65537),
                    )
                })
                .collect(),
        ] {
            let expected: Vec<AkitaField> = pairs
                .iter()
                .map(|&(a, b)| AkitaField::from_i128(i128::from(a) - i128::from(b)))
                .collect();
            let (ref_c, _) =
                AkitaScheme::commit_bounded_object(&bounded, 14, expected, [7; 32]).unwrap();
            let (fast_c, _) = AkitaScheme::commit_bounded_u64_diffs(
                &bounded,
                14,
                pairs.len(),
                |i| pairs[i],
                [7; 32],
            )
            .unwrap();
            assert_eq!(fast_c, ref_c);
        }
    }

    #[test]
    fn transparent_object_setup_reuses_backend_for_a_new_layout() {
        let context =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let (base, _) = <AkitaScheme as TransparentObjectSetup>::transparent_object_setup(
            &context, 14, [3; 32],
        )
        .unwrap();
        let (retagged, verifier) =
            <AkitaScheme as TransparentObjectSetup>::retag_transparent_object_setup(&base, [4; 32])
                .unwrap();

        assert!(Arc::ptr_eq(
            base.backend_prover_setup.as_ref().unwrap(),
            retagged.backend_prover_setup.as_ref().unwrap()
        ));
        assert!(Arc::ptr_eq(
            base.cpu_backend.as_ref().unwrap(),
            retagged.cpu_backend.as_ref().unwrap()
        ));
        assert_eq!(retagged.default_layout_digest(), [4; 32]);
        assert_eq!(verifier.default_layout_digest(), [4; 32]);
    }

    fn one_hot_roundtrip(
        one_hot_k: usize,
        profile: AkitaChunkProfile,
        num_vars: usize,
        num_polys: usize,
    ) {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let setup_params =
            AkitaSetupParams::one_hot_only(num_vars, num_polys, [4; 32], one_hot_k, artifacts)
                .with_akita_chunk_profile(profile);
        let (prover_setup, verifier_setup) = AkitaScheme::setup(setup_params).unwrap();
        let row_count = 1usize << (num_vars - one_hot_k.ilog2() as usize);
        let polynomials = (0..num_polys)
            .map(|poly| {
                let indices = (0..row_count)
                    .map(|row| {
                        if row == 2 {
                            None
                        } else {
                            Some(((row + poly) % one_hot_k) as u8)
                        }
                    })
                    .collect::<Vec<_>>();
                OneHotPolynomial::new(one_hot_k, indices)
            })
            .collect::<Vec<_>>();
        let (commitment, hint) =
            AkitaScheme::commit_one_hot_group(&prover_setup, [4; 32], &polynomials).unwrap();
        assert_eq!(commitment.one_hot_k(), one_hot_k);

        let point = vec![AkitaField::from_u64(3); num_vars];
        let statement = polynomials
            .iter()
            .map(|polynomial| VerifierOpeningClaim {
                commitment: commitment.clone(),
                evaluation: EvaluationClaim::new(point.clone(), polynomial.evaluate(&point)),
            })
            .collect::<Vec<_>>();
        let mut prover_state = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-one-hot-k"),
            b"",
        );
        let proof = <AkitaNativeBatching as BatchOpeningScheme>::prove_batch(
            &prover_setup,
            statement.clone(),
            polynomials
                .iter()
                .map(|poly| poly as &dyn MultilinearPoly<AkitaField>)
                .collect(),
            hint,
            &mut prover_state,
        )
        .unwrap();
        let mut verifier_transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-one-hot-k"),
            b"",
        );
        <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &verifier_setup,
            &statement,
            &proof,
            &mut verifier_transcript,
        )
        .unwrap();
        assert_eq!(
            prover_state.verifier_message::<[u8; 32]>(),
            verifier_transcript.verifier_message::<[u8; 32]>()
        );

        if num_vars == 16 && num_polys == 1 {
            let one_hot = match verifier_setup.schedule_artifacts.as_ref() {
                AkitaVerifierScheduleArtifacts::OneHot { one_hot, .. } => one_hot.clone(),
                AkitaVerifierScheduleArtifacts::Dense { .. }
                | AkitaVerifierScheduleArtifacts::Both { .. } => {
                    panic!("one-hot fixture must carry a one-hot-only catalog")
                }
            };
            let wrong_profile = if profile == AkitaChunkProfile::new(4, 2) {
                AkitaChunkProfile::new(8, 2)
            } else {
                AkitaChunkProfile::new(4, 2)
            };
            for schedule_artifacts in [
                AkitaVerifierScheduleArtifacts::OneHot {
                    profile: wrong_profile,
                    one_hot: one_hot.clone(),
                },
                AkitaVerifierScheduleArtifacts::OneHot {
                    profile: AkitaChunkProfile::default(),
                    one_hot,
                },
            ] {
                if &schedule_artifacts == verifier_setup.schedule_artifacts.as_ref() {
                    continue;
                }
                let mut tampered = verifier_setup.clone();
                tampered.schedule_artifacts = schedule_artifacts.into();
                // Transport drops the honest setup's primed backend caches.
                let bytes = serde_json::to_vec(&tampered).unwrap();
                let transported: AkitaVerifierSetup = serde_json::from_slice(&bytes).unwrap();
                let mut transcript = prover_transcript::<Blake2b512>(
                    &jolt_transcript::protocol_tag(b"akita-one-hot-k"),
                    b"",
                );
                let error = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
                    &transported,
                    &statement,
                    &proof,
                    &mut transcript,
                )
                .expect_err("a verifier profile must match its embedded catalog");
                assert!(matches!(error, OpeningsError::InvalidSetup(_)));
            }
        }

        let mut wrong_k_statement = statement;
        wrong_k_statement[0].commitment.one_hot_k = if one_hot_k == AKITA_ONE_HOT_K16 {
            AKITA_ONE_HOT_K256
        } else {
            AKITA_ONE_HOT_K16
        };
        let mut verifier_transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-one-hot-k"),
            b"",
        );
        let _ = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &verifier_setup,
            &wrong_k_statement,
            &proof,
            &mut verifier_transcript,
        )
        .expect_err("commitment K must match verifier setup K");
    }

    #[test]
    fn one_hot_k16_roundtrip() {
        for profile in [AkitaChunkProfile::new(1, 0), AkitaChunkProfile::new(8, 2)] {
            let family = OneHotFamily::from_parts(AKITA_ONE_HOT_K16, profile).unwrap();
            for num_polys in [1, 2] {
                for num_vars in family.num_vars_range(num_polys).0..=16 {
                    one_hot_roundtrip(AKITA_ONE_HOT_K16, profile, num_vars, num_polys);
                }
            }
        }
    }

    #[test]
    fn one_hot_k256_roundtrip() {
        for profile in [AkitaChunkProfile::new(1, 0), AkitaChunkProfile::new(8, 2)] {
            let family = OneHotFamily::from_parts(AKITA_ONE_HOT_K256, profile).unwrap();
            for num_polys in [1, 2] {
                for num_vars in family.num_vars_range(num_polys).0..=16 {
                    one_hot_roundtrip(AKITA_ONE_HOT_K256, profile, num_vars, num_polys);
                }
            }
        }
    }

    /// A serde roundtrip drops the primed key cache; the transported setup
    /// re-derives a verifier-sized backend key from its shape. Proofs verified
    /// through such keys are covered in `verifier_resources::tests`.
    #[test]
    fn serde_transported_setup_rederives_the_backend_key() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let (_, verifier_setup) =
            AkitaScheme::setup(AkitaSetupParams::new(14, 1, [3; 32], artifacts)).unwrap();
        let json = serde_json::to_string(&verifier_setup).unwrap();
        let transported: AkitaVerifierSetup = serde_json::from_str(&json).unwrap();
        assert_eq!(transported, verifier_setup);
        let binary = bincode::serde::encode_to_vec(&verifier_setup, bincode::config::standard())
            .expect("verifier setup must encode with Jolt's binary transport");
        let (binary_transport, consumed): (AkitaVerifierSetup, usize) =
            bincode::serde::decode_from_slice(&binary, bincode::config::standard())
                .expect("verifier setup must decode with Jolt's binary transport");
        assert_eq!(consumed, binary.len());
        assert_eq!(binary_transport, verifier_setup);
        assert!(
            transported.dense_verifier().is_ok(),
            "shape-only setup re-derives its backend key"
        );
    }

    #[test]
    fn serde_transported_recursive_grouped_setup_restores_its_schedule_rows() {
        use crate::schedule_registry::{GroupedScheduleParams, FIXTURE_TRUSTED_ADVICE_GROUP};
        use crate::schedules::emit::{K16_COLUMN_VARIABLES, RECURSIVE_TRACE_LOG_T_CUTOVER};

        // This admitted width exercises setup offloading; narrower groups at
        // the same arity may remain direct under the planner's cost objective.
        let final_group =
            PolynomialGroupLayout::new(RECURSIVE_TRACE_LOG_T_CUTOVER + K16_COLUMN_VARIABLES, 51);
        let grouped_schedule = GroupedScheduleParams::new(
            None,
            Some(FIXTURE_TRUSTED_ADVICE_GROUP.num_vars()),
            Vec::new(),
            final_group,
        );
        let (_, verifier_setup) = AkitaScheme::setup(AkitaSetupParams::one_hot_only_grouped(
            final_group.num_vars(),
            final_group.num_polynomials(),
            final_group.num_polynomials() + 1,
            [3; 32],
            AKITA_ONE_HOT_K16,
            Some(grouped_schedule),
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
        ))
        .unwrap();
        let selection = with_one_hot_family!(scheme verifier_setup.one_hot_scheme().unwrap(), |scheme| {
            scheme
                .schedules()
                .rows()
                .find(|row| !row.profiles().precommitteds.is_empty())
                .unwrap()
                .selection()
        });
        let json = serde_json::to_string(&verifier_setup).unwrap();

        let transported: AkitaVerifierSetup = serde_json::from_str(&json).unwrap();
        let resolved = with_one_hot_family!(scheme transported.one_hot_scheme().unwrap(), |scheme| {
            scheme
                .schedules()
                .resolve_selection(selection)
                .expect("transported grouped setup must carry its schedule row")
        });
        assert_ne!(resolved.profiles().precommitteds, []);
        assert!(resolved
            .schedule()
            .recursive_folds
            .iter()
            .any(|fold| fold.params.setup_prefix().is_some()));
    }

    #[test]
    fn grouped_setup_rejects_a_final_arity_different_from_the_main_setup() {
        use crate::schedule_registry::GroupedScheduleParams;

        let request = GroupedScheduleParams::new(
            None,
            Some(14),
            Vec::new(),
            PolynomialGroupLayout::new(15, 1),
        );
        let error = AkitaScheme::setup(AkitaSetupParams::one_hot_only_grouped(
            14,
            1,
            2,
            [3; 32],
            AKITA_ONE_HOT_K16,
            Some(request),
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
        ))
        .expect_err("a grouped request for another final arity must fail during setup");
        assert!(error
            .to_string()
            .contains("final shape must equal setup shape"));
    }

    #[test]
    fn catalog_digest_prevents_cross_verification_with_the_same_selected_row() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let (prover_setup, verifier_setup) = AkitaScheme::setup(AkitaSetupParams::dense_only(
            14,
            1,
            [7; 32],
            Arc::clone(&artifacts),
        ))
        .unwrap();
        let polynomial = Polynomial::new(
            (0..(1u64 << 14))
                .map(|i| AkitaField::from_u64(2 + 5 * i))
                .collect(),
        );
        let (commitment, hint) = AkitaScheme::commit(&polynomial, &prover_setup).unwrap();
        let point = (3..17).map(AkitaField::from_u64).collect::<Vec<_>>();
        let value = polynomial.evaluate(&point);
        let statement = vec![VerifierOpeningClaim {
            commitment,
            evaluation: EvaluationClaim::new(point, value),
        }];
        let mut prover_state =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"catalog-replay"), b"");
        let proof = <AkitaNativeBatching as BatchOpeningScheme>::prove_batch(
            &prover_setup,
            statement.clone(),
            vec![&polynomial],
            hint,
            &mut prover_state,
        )
        .unwrap();

        let selected = proof.selection();
        let full_catalog = artifacts.dense_catalog().unwrap();
        let omitted = full_catalog
            .rows()
            .find(|row| row.selection() != selected)
            .expect("the base catalog must contain an unused row")
            .selection();
        let reduced_catalog = ValidatedScheduleCatalog::try_new(
            JoltDenseBounded::schedule_family_name(),
            full_catalog
                .rows()
                .filter(|row| row.selection() != omitted)
                .map(|row| (row.profiles().clone(), row.schedule().clone())),
            full_catalog.policy(),
            JoltDenseBounded::ring_challenge_config,
        )
        .unwrap();
        assert!(reduced_catalog.resolve_selection(selected).is_ok());
        assert_ne!(
            full_catalog.catalog_digest(),
            reduced_catalog.catalog_digest()
        );
        let alternate_artifacts = Arc::new(
            AkitaScheduleArtifacts::new(
                artifacts.dense_profile(),
                reduced_catalog.to_artifact_bytes().unwrap(),
                artifacts
                    .full_dense_catalog()
                    .unwrap()
                    .to_artifact_bytes()
                    .unwrap(),
                [AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256]
                    .into_iter()
                    .map(|k| AkitaOneHotScheduleArtifact {
                        k,
                        profile: AkitaChunkProfile::default(),
                        bytes: artifacts
                            .one_hot_catalog(k)
                            .unwrap()
                            .to_artifact_bytes()
                            .unwrap(),
                    })
                    .collect(),
            )
            .unwrap(),
        );
        let (_, alternate_verifier_setup) = AkitaScheme::setup(AkitaSetupParams::dense_only(
            14,
            1,
            [7; 32],
            alternate_artifacts,
        ))
        .unwrap();
        let mut verifier_transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"catalog-replay"), b"");
        let _ = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &alternate_verifier_setup,
            &statement,
            &proof,
            &mut verifier_transcript,
        )
        .expect_err("a proof must not replay across catalogs with different digests");

        let mut original_transcript =
            prover_transcript::<Blake2b512>(&jolt_transcript::protocol_tag(b"catalog-replay"), b"");
        <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &verifier_setup,
            &statement,
            &proof,
            &mut original_transcript,
        )
        .unwrap();
    }

    #[test]
    fn prepared_verifier_verifies_the_selected_row_after_transport() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let (prover_setup, verifier_setup) = AkitaScheme::setup(AkitaSetupParams::dense_only(
            14,
            1,
            [7; 32],
            Arc::clone(&artifacts),
        ))
        .unwrap();
        let polynomial = Polynomial::new(
            (0..(1u64 << 14))
                .map(|i| AkitaField::from_u64(3 + 7 * i))
                .collect(),
        );
        let (commitment, hint) = AkitaScheme::commit(&polynomial, &prover_setup).unwrap();
        let point = (5..19).map(AkitaField::from_u64).collect::<Vec<_>>();
        let value = polynomial.evaluate(&point);
        let statement = vec![VerifierOpeningClaim {
            commitment,
            evaluation: EvaluationClaim::new(point, value),
        }];
        let mut prover_transcript = jolt_transcript::prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"prepared"),
            b"",
        );
        let proof = <AkitaNativeBatching as BatchOpeningScheme>::prove_batch(
            &prover_setup,
            statement.clone(),
            vec![&polynomial],
            hint,
            &mut prover_transcript,
        )
        .unwrap();

        let mut prepared = verifier_setup.clone();
        assert!(prepared.prepare_verifier([0; 32]).is_err());
        prepared
            .prepare_verifier(proof.schedule_row_digest())
            .unwrap();
        let full_digest = verifier_setup
            .dense_scheme()
            .unwrap()
            .schedules()
            .catalog_digest();
        let encoded =
            bincode::serde::encode_to_vec(&prepared, bincode::config::standard()).unwrap();
        let (mut transported, _): (AkitaVerifierSetup, _) =
            bincode::serde::decode_from_slice(&encoded, bincode::config::standard()).unwrap();
        let verify = |setup: &AkitaVerifierSetup| {
            let mut transcript = jolt_transcript::prover_transcript::<Blake2b512>(
                &jolt_transcript::protocol_tag(b"prepared"),
                b"",
            );
            <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
                setup,
                &statement,
                &proof,
                &mut transcript,
            )
        };
        // The view keeps the complete catalog's transcript identity.
        for setup in [&prepared, &transported] {
            assert_eq!(
                setup.dense_scheme().unwrap().schedules().catalog_digest(),
                full_digest
            );
        }
        verify(&prepared).unwrap();
        // A decoded record's inline key is never used unchecked.
        assert!(verify(&transported).is_err());

        // Detached bodies serve again only once attached in place
        // (`tests/prepared_transport.rs`).
        let _ = transported.detach_prepared_payloads().unwrap();
        assert!(verify(&transported).is_err());
    }

    #[test]
    fn direct_opening_requires_statement_commitment_layout_digest() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let setup_params = AkitaSetupParams::new(14, 1, [7; 32], artifacts);
        let (prover_setup, verifier_setup) = AkitaScheme::setup(setup_params).unwrap();
        let polynomial = Polynomial::new(
            (0..(1u64 << 14))
                .map(|i| AkitaField::from_u64(2 + 5 * i))
                .collect(),
        );
        let commitment_digest = [9; 32];
        let (commitment, hint) = AkitaScheme::commit_group(
            &prover_setup,
            commitment_digest,
            std::slice::from_ref(&polynomial),
        )
        .expect("direct commitment may use its own layout digest");
        assert_eq!(commitment.layout_digest, commitment_digest);

        let point = (3..17).map(AkitaField::from_u64).collect::<Vec<_>>();
        let claim = polynomial.evaluate(&point);
        let statement = vec![VerifierOpeningClaim {
            commitment: commitment.clone(),
            evaluation: EvaluationClaim::new(point.clone(), claim),
        }];

        let mut prover_state = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-direct-layout"),
            b"",
        );
        let proof = <AkitaNativeBatching as BatchOpeningScheme>::prove_batch(
            &prover_setup,
            statement.clone(),
            vec![&polynomial],
            hint,
            &mut prover_state,
        )
        .expect("direct proof should prove");

        let mut verifier_transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-direct-layout"),
            b"",
        );
        <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &verifier_setup,
            &statement,
            &proof,
            &mut verifier_transcript,
        )
        .expect("direct proof should verify");
        assert_eq!(
            prover_state.verifier_message::<[u8; 32]>(),
            verifier_transcript.verifier_message::<[u8; 32]>()
        );

        let mut changed_commitment_statement = statement.clone();
        changed_commitment_statement[0].commitment.layout_digest = [15; 32];
        let mut verifier_transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-direct-layout"),
            b"",
        );
        let _error = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &verifier_setup,
            &changed_commitment_statement,
            &proof,
            &mut verifier_transcript,
        )
        .expect_err("changed direct commitment digest should reject");

        let mut changed_setup = verifier_setup;
        changed_setup.default_layout_digest = commitment_digest;
        let mut verifier_transcript = prover_transcript::<Blake2b512>(
            &jolt_transcript::protocol_tag(b"akita-direct-layout"),
            b"",
        );
        let _error = <AkitaNativeBatching as BatchOpeningScheme>::verify_batch(
            &changed_setup,
            &statement,
            &proof,
            &mut verifier_transcript,
        )
        .expect_err("direct commitment layout must not be accepted through setup default");
    }

    /// The flat public matrix an unbudgeted setup generates bounds the
    /// matrix byte limit exactly: one byte less is rejected, and the
    /// admitted setup equals the unbudgeted one. The shape is the narrowest
    /// K=16 trace at the recursive cutover, whose Single row offloads setup
    /// contributions, so the admitted setup also exports prefix slots.
    #[test]
    fn matrix_byte_limit_admits_exactly_the_generated_matrix() {
        use crate::schedules::emit::{K16_COLUMN_VARIABLES, RECURSIVE_TRACE_LOG_T_CUTOVER};

        let params = || {
            AkitaSetupParams::one_hot_only(
                RECURSIVE_TRACE_LOG_T_CUTOVER + K16_COLUMN_VARIABLES,
                51,
                [5; 32],
                AKITA_ONE_HOT_K16,
                AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2)),
            )
        };
        let (unbudgeted, unbudgeted_verifier) = AkitaScheme::setup(params()).unwrap();
        let generated = unbudgeted.one_hot_backend_prover_setup.unwrap();
        assert!(
            !generated.prefix_slots.is_empty(),
            "the fixture must export prefix slots"
        );
        let required =
            generated.expanded.shared_matrix().num_field_elements() * size_of::<AkitaField>();

        assert_eq!(
            AkitaScheme::setup_with_matrix_byte_limit(params(), required - 1).err(),
            Some(OpeningsError::SetupExceedsBudget {
                required,
                limit: required - 1
            })
        );
        let (budgeted, budgeted_verifier) =
            AkitaScheme::setup_with_matrix_byte_limit(params(), required).unwrap();
        assert_eq!(budgeted_verifier, unbudgeted_verifier);
        assert_eq!(
            budgeted.one_hot_backend_prover_setup.unwrap().prefix_slots,
            generated.prefix_slots
        );
    }

    /// Shapes whose setup allocates beyond the priced one-hot backend are
    /// rejected under any limit, though each builds unbudgeted.
    #[test]
    fn matrix_byte_limit_rejects_shapes_it_does_not_price() {
        use crate::schedule_registry::{DenseGroupLayout, GroupedScheduleParams};

        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let chunked_vars =
            OneHotFamily::from_parts(AKITA_ONE_HOT_K16, AkitaChunkProfile::new(8, 2))
                .unwrap()
                .num_vars_range(1)
                .0;
        for params in [
            AkitaSetupParams::new(14, 1, [5; 32], Arc::clone(&artifacts)),
            AkitaSetupParams::dense_only(14, 1, [5; 32], Arc::clone(&artifacts)),
            AkitaSetupParams::one_hot_only(
                chunked_vars,
                1,
                [5; 32],
                AKITA_ONE_HOT_K16,
                Arc::clone(&artifacts),
            )
            .with_akita_chunk_profile(AkitaChunkProfile::new(8, 2)),
            AkitaSetupParams::one_hot_only_grouped(
                16,
                2,
                2,
                [5; 32],
                AKITA_ONE_HOT_K16,
                Some(GroupedScheduleParams::new(
                    None,
                    None,
                    vec![DenseGroupLayout::FullWidth { num_vars: 14 }],
                    PolynomialGroupLayout::new(16, 2),
                )),
                Arc::clone(&artifacts),
            ),
        ] {
            assert!(matches!(
                AkitaScheme::setup_with_matrix_byte_limit(params.clone(), usize::MAX),
                Err(OpeningsError::InvalidSetup(_))
            ));
            let _unbudgeted = AkitaScheme::setup(params).unwrap();
        }
    }

    #[test]
    fn prover_bounded_dense_scheme_cache_reuses_exact_match_and_rejects_mismatches() {
        use crate::configs::JoltDenseFull;
        let setup_with = |artifacts: Arc<AkitaScheduleArtifacts>| {
            AkitaScheme::setup(AkitaSetupParams::one_hot_only(
                14,
                1,
                [9; 32],
                AKITA_ONE_HOT_K16,
                artifacts,
            ))
            .unwrap()
            .0
        };
        let a = AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let b = AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        assert!(!Arc::ptr_eq(&a, &b));
        let (sa, sb) = (setup_with(Arc::clone(&a)), setup_with(b));
        let s1 = sa.prover_bounded_dense_scheme().unwrap();
        assert!(Arc::ptr_eq(&s1, &sa.prover_bounded_dense_scheme().unwrap()));
        assert!(Arc::ptr_eq(&s1, &sb.prover_bounded_dense_scheme().unwrap()));

        let pkg = AkitaScheduleArtifacts::packaged_directory();
        let mut tampered =
            std::fs::read(pkg.join(format!("{}.aks", JoltDenseBounded::schedule_family_name())))
                .unwrap();
        let full =
            std::fs::read(pkg.join(format!("{}.aks", JoltDenseFull::schedule_family_name())))
                .unwrap();
        *tampered.last_mut().unwrap() ^= 0xFF;
        let mut ts = setup_with(Arc::clone(&a));
        ts.schedule_artifacts = Arc::new(
            AkitaScheduleArtifacts::new(
                AkitaChunkProfile::new(8, 2),
                tampered,
                full,
                a.one_hot_artifacts().to_vec(),
            )
            .unwrap(),
        );
        assert!(ts.prover_bounded_dense_scheme().is_err());

        let mut os = setup_with(a);
        os.schedule_artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(1, 0));
        assert!(os.prover_bounded_dense_scheme().is_err());
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn commit_bounded_object_stays_on_beside_pool() {
        use std::sync::Mutex;
        use tracing::span::{Attributes, Id, Record};
        use tracing::subscriber::with_default;
        use tracing::{Event, Metadata, Subscriber};

        struct Recorder(Arc<Mutex<Vec<(String, String)>>>);
        impl Subscriber for Recorder {
            fn enabled(&self, _: &Metadata<'_>) -> bool {
                true
            }
            fn new_span(&self, span: &Attributes<'_>) -> Id {
                self.0.lock().unwrap().push((
                    span.metadata().name().to_owned(),
                    thread::current().name().unwrap_or("").to_owned(),
                ));
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, _: &Event<'_>) {}
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let (bounded, _) =
            AkitaScheme::setup(AkitaSetupParams::dense_only(14, 1, [7; 32], artifacts)).unwrap();
        let observed = Arc::new(Mutex::new(Vec::new()));
        with_beside_pool(|| {
            with_default(Recorder(Arc::clone(&observed)), || {
                let _ = AkitaScheme::commit_bounded_object(
                    &bounded,
                    14,
                    vec![AkitaField::from_u64(3); 64],
                    [7; 32],
                )
                .unwrap();
            });
        });
        let spans = observed.lock().unwrap();
        assert!(!spans.is_empty());
        assert!(spans
            .iter()
            .all(|(_, t)| t.starts_with("jolt-akita-beside-")));
    }
}
