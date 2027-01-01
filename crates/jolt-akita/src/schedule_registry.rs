//! Setup-owned grouped schedule catalog construction.
//!
//! Base scalar rows come from checked-in external artifacts. Program-specific
//! advice and committed-program shapes are guided from the approved scalar row
//! during preprocessing. Chunked advice or a field increment with optional
//! advice may require a new grouped schedule when that scalar row's fixed
//! recursion geometry is infeasible. Every planned row is audited and merged
//! into the setup's immutable catalog; runtime proving and verification never
//! plan schedules.

use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    CommittedGroupBatchProfile, GroupCommitPhaseParams, PolynomialGroupLayout, ScheduleLookupKey,
    ScheduleRowDigest,
};
use akita_pcs::AkitaError;
use akita_planner::emit::{GroupedGenerationRequest, PrecommittedProducer};
use akita_planner::find_adapted_schedule;
use akita_schedules::{ResolvedScheduleRow, ValidatedScheduleCatalog};
use std::error::Error;
use std::fmt::{Display, Formatter, Result as FormatResult};

use crate::configs::{AkitaChunkProfile, JoltDenseBounded, JoltDenseFull};
use jolt_akita_verifier::adapters::{invalid_setup, ShapeSetupError};
use jolt_akita_verifier::one_hot_family::{with_one_hot_family, OneHotFamily, AKITA_ONE_HOT_K256};

const MAX_PROVISIONED_ROWS: usize = 128;

/// Provisioning distinguishes a known scalar-guide limitation from other failures.
#[derive(Debug)]
pub enum GroupedScheduleError {
    MissingRecursiveGuide {
        k: usize,
        profile: AkitaChunkProfile,
        final_group: PolynomialGroupLayout,
    },
    Backend(AkitaError),
}

impl From<AkitaError> for GroupedScheduleError {
    fn from(error: AkitaError) -> Self {
        Self::Backend(error)
    }
}

impl Display for GroupedScheduleError {
    fn fmt(&self, f: &mut Formatter<'_>) -> FormatResult {
        match self {
            Self::MissingRecursiveGuide { k, profile, final_group } => write!(f,
                "one-hot K={k} profile {profile} final shape {final_group:?} has no recursive child fold in its scalar guide; bounded grouped provisioning requires one"
            ),
            Self::Backend(error) => Display::fmt(error, f),
        }
    }
}

impl Error for GroupedScheduleError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MissingRecursiveGuide { .. } => None,
            Self::Backend(error) => Some(error),
        }
    }
}

pub use jolt_akita_verifier::schedule_registry::{DenseGroupLayout, GroupedScheduleParams};

fn dense_producer(
    layout: DenseGroupLayout,
    bounded: &ValidatedScheduleCatalog,
    full_width: &ValidatedScheduleCatalog,
) -> Result<PrecommittedProducer, AkitaError> {
    match layout {
        DenseGroupLayout::Bounded { num_vars } => producer::<JoltDenseBounded>(
            &dense_group_profile(bounded, PolynomialGroupLayout::new(num_vars, 1))?,
        ),
        DenseGroupLayout::FullWidth { num_vars } => producer::<JoltDenseFull>(
            &dense_group_profile(full_width, PolynomialGroupLayout::new(num_vars, 1))?,
        ),
    }
}

fn producer<Cfg: CommitmentConfig>(
    profile: &GroupCommitPhaseParams,
) -> Result<PrecommittedProducer, AkitaError> {
    PrecommittedProducer::try_new(*profile, Cfg::committed_source_contract()?)
}

pub trait GroupedSchedulePlanner {
    /// Keep just this final group's base and planned rows. Every additional
    /// group could require extra setup-prefix commitments in a merged key.
    fn catalog_for_shape(
        &self,
        dense_catalog: &ValidatedScheduleCatalog,
        full_dense_catalog: &ValidatedScheduleCatalog,
        one_hot_catalog: &ValidatedScheduleCatalog,
        one_hot_k: usize,
        profile: AkitaChunkProfile,
    ) -> Result<ValidatedScheduleCatalog, ShapeSetupError>;

    /// Provision and audit the exact grouped rows before constructing backend matrices.
    /// Used by preprocessing and the offline grouped-schedule diagnostic.
    fn extend_catalog(
        &self,
        dense_catalog: &ValidatedScheduleCatalog,
        full_dense_catalog: &ValidatedScheduleCatalog,
        one_hot_catalog: &ValidatedScheduleCatalog,
        one_hot_k: usize,
        profile: AkitaChunkProfile,
    ) -> Result<ValidatedScheduleCatalog, GroupedScheduleError>;
}

impl GroupedSchedulePlanner for GroupedScheduleParams {
    fn catalog_for_shape(
        &self,
        dense_catalog: &ValidatedScheduleCatalog,
        full_dense_catalog: &ValidatedScheduleCatalog,
        one_hot_catalog: &ValidatedScheduleCatalog,
        one_hot_k: usize,
        profile: AkitaChunkProfile,
    ) -> Result<ValidatedScheduleCatalog, ShapeSetupError> {
        let family = OneHotFamily::from_parts(one_hot_k, profile)?;
        let missing_row = |error| ShapeSetupError::Unsupported(invalid_setup(error));
        let _ =
            scalar_guide(one_hot_catalog, one_hot_k, self.final_group()).map_err(missing_row)?;
        for layout in self.mandatory_dense_layouts.iter().copied().chain(
            [self.untrusted_physical_arity, self.trusted_physical_arity]
                .into_iter()
                .flatten()
                .map(|num_vars| DenseGroupLayout::Bounded { num_vars }),
        ) {
            let (catalog, num_vars) = match layout {
                DenseGroupLayout::Bounded { num_vars } => (dense_catalog, num_vars),
                DenseGroupLayout::FullWidth { num_vars } => (full_dense_catalog, num_vars),
            };
            let _ = dense_group_profile(catalog, PolynomialGroupLayout::singleton(num_vars))
                .map_err(missing_row)?;
        }
        let scoped = with_one_hot_family!(family, |Cfg| {
            one_hot_catalog.validate_binding(
                Cfg::schedule_family_name(),
                &policy_of::<Cfg>(profile.witness_cfg()),
                Cfg::ring_challenge_config,
            )?;
            let rows = one_hot_catalog
                .rows()
                .filter(|row| row.profiles().final_group.group == self.final_group())
                .map(|row| (row.profiles().clone(), row.schedule().clone()))
                .collect::<Vec<_>>();
            ValidatedScheduleCatalog::try_new(
                Cfg::schedule_family_name(),
                rows,
                one_hot_catalog.policy(),
                Cfg::ring_challenge_config,
            )
        })?;
        self.extend_catalog(
            dense_catalog,
            full_dense_catalog,
            &scoped,
            one_hot_k,
            profile,
        )
        .map_err(|error| match error {
            GroupedScheduleError::MissingRecursiveGuide { .. } => {
                ShapeSetupError::Unsupported(invalid_setup(error))
            }
            GroupedScheduleError::Backend(error) => error.into(),
        })
    }

    /// Provision and audit the exact grouped rows before constructing backend matrices.
    /// Used by preprocessing and the offline grouped-schedule diagnostic.
    fn extend_catalog(
        &self,
        dense_catalog: &ValidatedScheduleCatalog,
        full_dense_catalog: &ValidatedScheduleCatalog,
        one_hot_catalog: &ValidatedScheduleCatalog,
        one_hot_k: usize,
        profile: AkitaChunkProfile,
    ) -> Result<ValidatedScheduleCatalog, GroupedScheduleError> {
        let family = OneHotFamily::from_parts(one_hot_k, profile)?;
        family.validate_num_vars(
            self.final_group().num_vars(),
            self.final_group().num_polynomials(),
        )?;
        with_one_hot_family!(family, |Cfg| {
            let catalog =
                TrustedScheduleCatalog::<Cfg>::new(one_hot_catalog.clone(), profile.witness_cfg())?;
            let rows = provision_groups_for_config::<Cfg>(
                dense_catalog,
                full_dense_catalog,
                &catalog,
                self,
                one_hot_k,
            )?;
            Ok(extend_catalog::<Cfg>(&catalog, &rows)?)
        })
    }
}

/// Rows adapted for one concrete setup before they are frozen into a catalog.
#[derive(Clone, Debug, Default)]
pub struct RegisteredRows {
    by_digest: HashMap<ScheduleRowDigest, ResolvedScheduleRow>,
}

impl RegisteredRows {
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &ResolvedScheduleRow> {
        self.by_digest.values()
    }

    fn insert(&mut self, row: ResolvedScheduleRow) -> Result<(), AkitaError> {
        match self.by_digest.entry(row.selection().row_digest) {
            Entry::Vacant(entry) => {
                let _ = entry.insert(row);
                Ok(())
            }
            Entry::Occupied(_) => Err(AkitaError::InvalidSetup(
                "duplicate schedule row digest in provisioned rows".to_owned(),
            )),
        }
    }
}

/// Freeze base and setup-specific rows into one validated immutable catalog.
pub fn extend_catalog<Cfg: CommitmentConfig>(
    base: &TrustedScheduleCatalog<Cfg>,
    extra: &RegisteredRows,
) -> Result<ValidatedScheduleCatalog, AkitaError> {
    let rows = base
        .rows()
        .chain(extra.rows())
        .map(|row| (row.profiles().clone(), row.schedule().clone()))
        .collect::<Vec<_>>();
    ValidatedScheduleCatalog::try_new(
        Cfg::schedule_family_name(),
        rows,
        base.policy(),
        Cfg::ring_challenge_config,
    )
}

/// Merge one-hot catalogs in canonical order, including each row once.
pub(crate) fn union_one_hot_catalogs(
    one_hot_k: usize,
    profile: AkitaChunkProfile,
    catalogs: &[&[u8]],
) -> Result<Vec<u8>, AkitaError> {
    let family = OneHotFamily::from_parts(one_hot_k, profile)?;
    with_one_hot_family!(family, |Cfg| {
        let decoded = catalogs
            .iter()
            .map(|bytes| {
                TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(bytes, profile.witness_cfg())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let first = decoded.first().ok_or_else(|| {
            AkitaError::InvalidSetup("a catalog union needs at least one catalog".to_owned())
        })?;
        let mut seen = HashSet::new();
        let rows = decoded
            .iter()
            .flat_map(|catalog| catalog.catalog().rows())
            .filter(|row| seen.insert(row.selection().row_digest))
            .map(|row| (row.profiles().clone(), row.schedule().clone()))
            .collect::<Vec<_>>();
        ValidatedScheduleCatalog::try_new(
            Cfg::schedule_family_name(),
            rows,
            first.catalog().policy(),
            Cfg::ring_challenge_config,
        )?
        .to_artifact_bytes()
    })
}

/// Check that the merged catalog includes every row available to the prover.
pub(crate) fn one_hot_catalog_covers(
    one_hot_k: usize,
    profile: AkitaChunkProfile,
    catalog: &[u8],
    rows: &[u8],
) -> Result<bool, AkitaError> {
    let family = OneHotFamily::from_parts(one_hot_k, profile)?;
    with_one_hot_family!(family, |Cfg| {
        let digests = |bytes: &[u8]| {
            TrustedScheduleCatalog::<Cfg>::from_artifact_bytes(bytes, profile.witness_cfg()).map(
                |catalog| {
                    catalog
                        .catalog()
                        .rows()
                        .map(|row| row.selection().row_digest)
                        .collect::<HashSet<_>>()
                },
            )
        };
        Ok(digests(rows)?.is_subset(&digests(catalog)?))
    })
}

fn plan_row<Cfg: CommitmentConfig>(
    base: &TrustedScheduleCatalog<Cfg>,
    final_group: PolynomialGroupLayout,
    producers: &[PrecommittedProducer],
) -> Result<Option<ResolvedScheduleRow>, AkitaError> {
    let request = GroupedGenerationRequest::new(final_group, producers.to_vec());
    let key = request.key();
    if base.resolve_key(&key).is_ok() {
        return Ok(None);
    }
    let main_row = base.resolve_key(&ScheduleLookupKey::single(key.final_group))?;
    let mut full_width_positions = producers
        .iter()
        .enumerate()
        .filter_map(|(index, producer)| {
            (!producer
                .source_contract()
                .decomposition()
                .has_bounded_committed_source())
            .then_some(index)
        });
    if let Some(field_index) = full_width_positions.next() {
        // With advice and a committed program the suffix is field, bytecode, image, fused.
        let committed_field_suffix = field_index <= 2 && producers.len() - field_index == 4;
        if full_width_positions.next().is_some() || (producers.len() > 4 && !committed_field_suffix)
        {
            return Err(AkitaError::UnsupportedSchedule(
                "unsupported group order or count for a full-width field increment".to_owned(),
            ));
        }
    }
    let schedule = find_adapted_schedule(
        main_row,
        &request,
        Cfg::committed_source_contract()?,
        base.policy(),
        Cfg::ring_challenge_config,
    )?
    .schedule;
    let profiles = CommittedGroupBatchProfile {
        final_group: GroupCommitPhaseParams::try_from_params(
            key.final_group,
            &schedule.root.params,
        )?,
        precommitteds: key.precommitteds,
    };
    ResolvedScheduleRow::try_new(profiles, schedule, base.policy()).map(Some)
}

fn provision_producers<Cfg: CommitmentConfig>(
    base: &TrustedScheduleCatalog<Cfg>,
    group_combinations: &[Vec<PrecommittedProducer>],
    final_group: PolynomialGroupLayout,
) -> Result<RegisteredRows, AkitaError> {
    if group_combinations.iter().any(Vec::is_empty) {
        return Err(AkitaError::InvalidSetup(
            "a grouped row must have at least one auxiliary group".to_owned(),
        ));
    }
    if group_combinations.len() > MAX_PROVISIONED_ROWS {
        return Err(AkitaError::InvalidSetup(format!(
            "provisioning {} rows exceeds the {MAX_PROVISIONED_ROWS}-row cap",
            group_combinations.len()
        )));
    }

    let workers = akita_planner::emit::offline_planning_worker_count(group_combinations.len());
    let planned = akita_planner::emit::bounded_parallel_filter_map(
        group_combinations,
        workers,
        |producers| {
            plan_row::<Cfg>(base, final_group, producers).map_err(|error| error.to_string())
        },
    )
    .map_err(AkitaError::InvalidSetup)?;

    let mut rows = RegisteredRows::default();
    for row in planned {
        rows.insert(row)?;
    }
    Ok(rows)
}

/// Resolve the frozen profile of an independently committed dense object.
pub fn dense_group_profile(
    dense_catalog: &ValidatedScheduleCatalog,
    layout: PolynomialGroupLayout,
) -> Result<GroupCommitPhaseParams, AkitaError> {
    Ok(dense_catalog
        .resolve_key(&ScheduleLookupKey::single(layout))?
        .profiles()
        .final_group)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AdvicePrecommitLayouts {
    untrusted: Option<PolynomialGroupLayout>,
    trusted: Option<PolynomialGroupLayout>,
}

impl AdvicePrecommitLayouts {
    fn precommit_combinations(
        self,
        dense_catalog: &ValidatedScheduleCatalog,
    ) -> Result<Vec<Vec<GroupCommitPhaseParams>>, AkitaError> {
        let untrusted = self
            .untrusted
            .map(|layout| dense_group_profile(dense_catalog, layout))
            .transpose()?;
        let trusted = self
            .trusted
            .map(|layout| dense_group_profile(dense_catalog, layout))
            .transpose()?;
        let mut combinations = Vec::with_capacity(3);
        let mut push_unique = |combination: Vec<GroupCommitPhaseParams>| {
            if !combinations.contains(&combination) {
                combinations.push(combination);
            }
        };
        if let Some(untrusted) = untrusted {
            push_unique(vec![untrusted]);
        }
        if let Some(trusted) = trusted {
            push_unique(vec![trusted]);
        }
        if let (Some(untrusted), Some(trusted)) = (untrusted, trusted) {
            push_unique(vec![untrusted, trusted]);
        }
        Ok(combinations)
    }
}

pub const FIXTURE_TRUSTED_ADVICE_GROUP: PolynomialGroupLayout = PolynomialGroupLayout::new(14, 1);
pub const FIXTURE_K16_FINAL_NUM_VARS: (usize, usize) = (22, 26);

fn scalar_guide(
    catalog: &ValidatedScheduleCatalog,
    one_hot_k: usize,
    final_group: PolynomialGroupLayout,
) -> Result<&ResolvedScheduleRow, AkitaError> {
    catalog
        .resolve_key(&ScheduleLookupKey::single(final_group))
        .map_err(|error| {
            let guidance = if one_hot_k == AKITA_ONE_HOT_K256 {
                "; shipped K=256 trace catalogs cover fixture and benchmark shapes only; use K=16 for production traces or supply a catalog containing the exact K=256 shape"
            } else {
                ""
            };
            AkitaError::InvalidSetup(format!(
                "one-hot K={} final shape (num_vars={}, num_polys={}) is outside the admitted catalog{guidance}: {error}",
                one_hot_k, final_group.num_vars(), final_group.num_polynomials(),
            ))
        })
}

fn provision_groups_for_config<Cfg: CommitmentConfig>(
    dense_catalog: &ValidatedScheduleCatalog,
    full_dense_catalog: &ValidatedScheduleCatalog,
    one_hot_catalog: &TrustedScheduleCatalog<Cfg>,
    params: &GroupedScheduleParams,
    one_hot_k: usize,
) -> Result<RegisteredRows, GroupedScheduleError> {
    let final_group = params.final_group();
    akita_config::validate_config_policy::<JoltDenseBounded>(dense_catalog.policy().witness_chunk)?;
    dense_catalog.validate_binding(
        JoltDenseBounded::schedule_family_name(),
        &policy_of::<JoltDenseBounded>(dense_catalog.policy().witness_chunk),
        JoltDenseBounded::ring_challenge_config,
    )?;
    full_dense_catalog.validate_binding(
        JoltDenseFull::schedule_family_name(),
        &policy_of::<JoltDenseFull>(full_dense_catalog.policy().witness_chunk),
        JoltDenseFull::ring_challenge_config,
    )?;
    let layouts = AdvicePrecommitLayouts {
        untrusted: params
            .untrusted_physical_arity
            .map(|vars| PolynomialGroupLayout::new(vars, 1)),
        trusted: params
            .trusted_physical_arity
            .map(|vars| PolynomialGroupLayout::new(vars, 1)),
    };
    let mandatory = params
        .mandatory_dense_layouts
        .iter()
        .map(|layout| dense_producer(*layout, dense_catalog, full_dense_catalog))
        .collect::<Result<Vec<_>, _>>()?;
    let mut combinations = layouts
        .precommit_combinations(dense_catalog)?
        .into_iter()
        .map(|profiles| profiles.iter().map(producer::<JoltDenseBounded>).collect())
        .collect::<Result<Vec<Vec<_>>, _>>()?;
    if mandatory.is_empty() {
        if combinations.is_empty() {
            return Ok(RegisteredRows::default());
        }
    } else {
        for combination in &mut combinations {
            combination.extend(mandatory.iter().copied());
        }
        if !combinations.contains(&mandatory) {
            combinations.push(mandatory);
        }
    }
    let main_row = scalar_guide(one_hot_catalog.catalog(), one_hot_k, final_group)?;
    let chunking = one_hot_catalog.policy().witness_chunk;
    let profile = AkitaChunkProfile::new(chunking.num_chunks, chunking.num_activated_levels);
    if profile == AkitaChunkProfile::default()
        && params.full_width_arities().next().is_none()
        && main_row.schedule().recursive_folds.is_empty()
    {
        // Bounded-only single-chunk admission follows the scalar guide's child-fold
        // capability; full planner search is intentionally not attempted here.
        return Err(GroupedScheduleError::MissingRecursiveGuide {
            k: one_hot_k,
            profile,
            final_group,
        });
    }
    Ok(provision_producers::<Cfg>(
        one_hot_catalog,
        &combinations,
        final_group,
    )?)
}

/// Adapt grouped rows for the standard single-chunk one-hot family.
pub fn provision_groups_for_k(
    dense_catalog: &ValidatedScheduleCatalog,
    full_dense_catalog: &ValidatedScheduleCatalog,
    one_hot_catalog: &ValidatedScheduleCatalog,
    params: &GroupedScheduleParams,
    one_hot_k: usize,
) -> Result<RegisteredRows, GroupedScheduleError> {
    let family = OneHotFamily::from_parts(one_hot_k, AkitaChunkProfile::new(1, 0))?;
    family.validate_num_vars(
        params.final_group().num_vars(),
        params.final_group().num_polynomials(),
    )?;
    with_one_hot_family!(family, |Cfg| {
        let catalog = TrustedScheduleCatalog::<Cfg>::new(
            one_hot_catalog.clone(),
            AkitaChunkProfile::default().witness_cfg(),
        )?;
        provision_groups_for_config::<Cfg>(
            dense_catalog,
            full_dense_catalog,
            &catalog,
            params,
            one_hot_k,
        )
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "schedule tests should fail loudly")]
mod tests {
    use super::*;
    use crate::{AkitaScheduleArtifacts, AkitaScheme, AkitaSetupParams};
    use crate::{AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256};
    use jolt_openings::OpeningsError;
    use std::sync::Arc;

    #[test]
    fn sparse_catalog_skips_only_unsupported_candidates() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let request = |arity| {
            AkitaSetupParams::one_hot_only_grouped(
                arity,
                20,
                21,
                [0; 32],
                AKITA_ONE_HOT_K256,
                Some(GroupedScheduleParams::new(
                    None,
                    None,
                    vec![],
                    PolynomialGroupLayout::new(arity, 20),
                )),
                Arc::clone(&artifacts),
            )
        };
        let candidate = AkitaScheme::candidate_verifier_setup;
        assert!(candidate(&request(20)).unwrap().is_some());
        assert!(candidate(&request(21)).unwrap().is_none());
        assert!(AkitaScheme::verifier_setup_shape(&request(21)).is_err());

        let mut inconsistent = request(20);
        inconsistent.max_num_vars = 21;
        assert!(matches!(
            candidate(&inconsistent),
            Err(OpeningsError::InvalidSetup(_))
        ));
    }

    #[test]
    fn provisioning_rejects_geometry_mismatch_with_and_without_advice() {
        let profile = AkitaChunkProfile::new(8, 2);
        let artifacts = AkitaScheduleArtifacts::shared_from_default_directory(profile);
        let dense = artifacts.dense_catalog().unwrap();
        let full_dense = artifacts.full_dense_catalog().unwrap();
        let base = artifacts
            .one_hot_catalog_for_profile(AKITA_ONE_HOT_K16, profile)
            .unwrap();
        for advice in [None, Some(14)] {
            let params = GroupedScheduleParams::new(
                None,
                advice,
                Vec::new(),
                PolynomialGroupLayout::singleton(20),
            );
            for requested in [AkitaChunkProfile::new(2, 3), AkitaChunkProfile::new(8, 3)] {
                let error = params
                    .extend_catalog(&dense, &full_dense, &base, AKITA_ONE_HOT_K16, requested)
                    .unwrap_err();
                assert!(matches!(
                    error,
                    GroupedScheduleError::Backend(AkitaError::InvalidSetup(_))
                ));
            }
            let admitted = params
                .extend_catalog(&dense, &full_dense, &base, AKITA_ONE_HOT_K16, profile)
                .unwrap();
            assert_eq!(admitted.policy().witness_chunk, profile.witness_cfg());
            let precommitteds = advice
                .map(|arity| {
                    dense_group_profile(&dense, PolynomialGroupLayout::singleton(arity)).unwrap()
                })
                .into_iter()
                .collect();
            let row = admitted
                .resolve_key(&ScheduleLookupKey {
                    root_accumulated_setup_prefix_len: 0,
                    final_group: params.final_group(),
                    precommitteds,
                })
                .unwrap();
            assert_eq!(
                row.schedule().root.params.witness_chunk,
                profile.witness_cfg()
            );
        }
    }

    #[test]
    fn grouped_extension_preserves_existing_schedule_selections() {
        let profile = AkitaChunkProfile::new(8, 2);
        let artifacts = AkitaScheduleArtifacts::shared_from_default_directory(profile);
        let dense = artifacts.dense_catalog().unwrap();
        let full_dense = artifacts.full_dense_catalog().unwrap();
        let mut catalog = artifacts
            .one_hot_catalog_for_profile(AKITA_ONE_HOT_K16, profile)
            .unwrap();
        for arity in [20, 22] {
            let params = GroupedScheduleParams::new(
                None,
                Some(14),
                Vec::new(),
                PolynomialGroupLayout::singleton(arity),
            );
            let extended = params
                .extend_catalog(&dense, &full_dense, &catalog, AKITA_ONE_HOT_K16, profile)
                .unwrap();
            for row in catalog.rows() {
                let key = ScheduleLookupKey {
                    root_accumulated_setup_prefix_len: row
                        .schedule()
                        .root_accumulated_setup_prefix_len,
                    final_group: row.profiles().final_group.group,
                    precommitteds: row.profiles().precommitteds.clone(),
                };
                assert_eq!(
                    extended.resolve_key(&key).unwrap().selection(),
                    row.selection(),
                );
            }
            catalog = extended;
        }
    }

    #[test]
    fn merged_catalog_preserves_schedule_selections_for_each_shape() {
        let profile = AkitaChunkProfile::new(8, 2);
        let artifacts = AkitaScheduleArtifacts::shared_from_default_directory(profile);
        let dense = artifacts.dense_catalog().unwrap();
        let full_dense = artifacts.full_dense_catalog().unwrap();
        let base = artifacts
            .one_hot_catalog_for_profile(AKITA_ONE_HOT_K16, profile)
            .unwrap();
        let resolves_same = |catalog: &ValidatedScheduleCatalog, row: &ResolvedScheduleRow| {
            let key = ScheduleLookupKey {
                root_accumulated_setup_prefix_len: row.schedule().root_accumulated_setup_prefix_len,
                final_group: row.profiles().final_group.group,
                precommitteds: row.profiles().precommitteds.clone(),
            };
            catalog.resolve_key(&key).unwrap().selection() == row.selection()
        };
        let extended = [20, 22].map(|arity| {
            let params = GroupedScheduleParams::new(
                None,
                Some(14),
                Vec::new(),
                PolynomialGroupLayout::singleton(arity),
            );
            let extended = params
                .catalog_for_shape(&dense, &full_dense, &base, AKITA_ONE_HOT_K16, profile)
                .unwrap();
            assert!(extended
                .rows()
                .all(|row| row.profiles().final_group.group == params.final_group()));
            for row in base
                .rows()
                .filter(|row| row.profiles().final_group.group == params.final_group())
            {
                assert!(resolves_same(&extended, row));
            }
            extended
        });
        let bytes = extended
            .iter()
            .map(|catalog| catalog.to_artifact_bytes().unwrap())
            .collect::<Vec<_>>();
        let union = union_one_hot_catalogs(
            AKITA_ONE_HOT_K16,
            profile,
            &bytes.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        )
        .unwrap();
        for catalog in &bytes {
            assert!(one_hot_catalog_covers(AKITA_ONE_HOT_K16, profile, &union, catalog).unwrap());
        }
    }

    #[test]
    fn single_grouped_advice_rejects_small_scalar_arities() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let dense = artifacts.dense_catalog().unwrap();
        let full_dense = artifacts.full_dense_catalog().unwrap();
        for (k, last_scalar_arity) in [(AKITA_ONE_HOT_K16, 17), (AKITA_ONE_HOT_K256, 17)] {
            let base = artifacts.one_hot_catalog(k).unwrap();
            for final_arity in 12..=last_scalar_arity {
                let params = GroupedScheduleParams::new(
                    None,
                    Some(14),
                    Vec::new(),
                    PolynomialGroupLayout::new(final_arity, 1),
                );
                let error = params
                    .extend_catalog(&dense, &full_dense, &base, k, AkitaChunkProfile::new(1, 0))
                    .unwrap_err();
                assert!(matches!(
                    error,
                    GroupedScheduleError::MissingRecursiveGuide { .. }
                ));
                let message = error.to_string();
                assert!(message.contains("has no recursive child fold in its scalar guide"));
            }
        }
    }

    #[test]
    fn grouped_advice_rows_cover_recursive_cutover() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let dense = artifacts.dense_catalog().unwrap();
        let full_dense = artifacts.full_dense_catalog().unwrap();
        for profile in [AkitaChunkProfile::new(8, 2)] {
            let base = artifacts
                .one_hot_catalog_for_profile(AKITA_ONE_HOT_K16, profile)
                .unwrap();
            for (final_num_vars, num_polys) in [(31, 1), (32, 1), (25, 34), (26, 34)] {
                for untrusted in [21, 22] {
                    for trusted in [21, 22] {
                        let params = GroupedScheduleParams::new(
                            Some(untrusted),
                            Some(trusted),
                            Vec::new(),
                            PolynomialGroupLayout::new(final_num_vars, num_polys),
                        );
                        let catalog = params
                            .extend_catalog(&dense, &full_dense, &base, AKITA_ONE_HOT_K16, profile)
                            .unwrap();
                        let key = ScheduleLookupKey {
                            root_accumulated_setup_prefix_len: 0,
                            final_group: PolynomialGroupLayout::new(final_num_vars, num_polys),
                            precommitteds: [untrusted, trusted]
                                .into_iter()
                                .map(|num_vars| {
                                    dense_group_profile(
                                        &dense,
                                        PolynomialGroupLayout::new(num_vars, 1),
                                    )
                                    .unwrap()
                                })
                                .collect(),
                        };
                        let row = catalog.resolve_key(&key).unwrap();
                        assert_eq!(row.profiles().precommitteds, key.precommitteds);
                        assert_eq!(
                            row.schedule().root.params.witness_chunk,
                            profile.witness_cfg()
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn grouped_rows_preserve_chunk_independent_producer_profiles() {
        let artifacts =
            AkitaScheduleArtifacts::shared_from_default_directory(AkitaChunkProfile::new(8, 2));
        let dense = artifacts.dense_catalog().unwrap();
        let producers = [14, 22].map(|num_vars| {
            dense_group_profile(&dense, PolynomialGroupLayout::new(num_vars, 1)).unwrap()
        });
        let full_dense = artifacts.full_dense_catalog().unwrap();
        let full_producer =
            dense_group_profile(&full_dense, PolynomialGroupLayout::new(14, 1)).unwrap();
        for profile in [AkitaChunkProfile::new(1, 0), AkitaChunkProfile::new(8, 2)] {
            for (one_hot_k, final_num_vars) in [(AKITA_ONE_HOT_K16, 22), (AKITA_ONE_HOT_K256, 20)] {
                let base = artifacts
                    .one_hot_catalog_for_profile(one_hot_k, profile)
                    .unwrap();
                for mandatory in [
                    Vec::new(),
                    vec![DenseGroupLayout::FullWidth { num_vars: 14 }],
                ] {
                    let has_full_producer = !mandatory.is_empty();
                    let params = GroupedScheduleParams::new(
                        Some(14),
                        Some(22),
                        mandatory,
                        PolynomialGroupLayout::new(final_num_vars, 1),
                    );
                    let catalog = params
                        .extend_catalog(&dense, &full_dense, &base, one_hot_k, profile)
                        .unwrap();
                    for mut precommitteds in
                        [vec![producers[0]], vec![producers[1]], producers.to_vec()]
                    {
                        if has_full_producer {
                            precommitteds.push(full_producer);
                        }
                        let key = ScheduleLookupKey {
                            root_accumulated_setup_prefix_len: 0,
                            final_group: PolynomialGroupLayout::new(final_num_vars, 1),
                            precommitteds,
                        };
                        let row = catalog.resolve_key(&key).unwrap();
                        assert_eq!(row.profiles().precommitteds, key.precommitteds);
                        assert_eq!(
                            row.schedule().root.params.witness_chunk,
                            profile.witness_cfg()
                        );
                    }
                }
            }
        }
    }
}
