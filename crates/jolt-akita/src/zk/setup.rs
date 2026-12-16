use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use akita_config::{policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{
    active_setup_field_len,
    sis::{CommittedSourceClass, CommittedSourceContract},
    suffix_opening_layout,
    zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule},
    CommittedGroupBatchProfile, FoldSchedule, GroupCommitPhaseParams, OpeningScheduleSelection,
    PlannedFoldSchedule, PolynomialGroupLayout, ScheduleLookupKey, SetupMatrixCapacity,
};
use akita_pcs::AkitaError;
use akita_planner::{find_zk_schedule, find_zk_schedule_offloading_the_root_for_test};
use akita_zk::{
    AkitaZkSetup as BackendZkSetup, CompletionPcsVerifier, Q128Profile, ResidualCommitmentSetup,
};
use jolt_akita_verifier::zk::{
    config::{opening_row, producer_config, same_parameters_except_cut, Zk, CHUNKING},
    tail::TailPlan,
    AkitaZkFinalGroup,
};
use jolt_akita_verifier::zk::{
    setup::{PlannedOpening as VerifierPlan, VerifierOpening},
    AkitaZkVerifierShape,
};
use jolt_field::CanonicalEncoding;
use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PadLayout, ZkError};

use crate::{
    adapters::{with_backend_pool, AkitaBackendProverSetup},
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16, JoltOneHotK256},
    AkitaField,
};

use super::{backend_error, prover::Completion, AkitaZkScheduleArtifacts};

mod completion;
mod metadata;
mod pcs;

pub(super) use completion::{planned_response, resolve_completion};
use metadata::OFFLINE_MATRIX_ELEMENTS;
pub(super) use pcs::PreparedPcs;

pub struct AkitaZkSetup {
    final_group: AkitaZkFinalGroup,
    config: AkitaZkConfig,
    shapes: Mutex<BTreeMap<MaskedOpeningShape, Arc<AkitaZkShape>>>,
    artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
}

impl AkitaZkSetup {
    pub fn from_zk_schedule_artifacts(
        final_group: AkitaZkFinalGroup,
        artifacts: Arc<AkitaZkScheduleArtifacts>,
    ) -> Self {
        Self {
            final_group,
            config: artifacts.config(),
            shapes: Mutex::new(BTreeMap::new()),
            artifacts: Some(artifacts),
        }
    }

    pub fn manifest_digest(&self) -> Option<[u8; 32]> {
        self.artifacts
            .as_ref()
            .map(|artifacts| artifacts.manifest_digest())
    }

    #[doc(hidden)]
    pub fn new_on_demand(
        final_group: AkitaZkFinalGroup,
        config: AkitaZkConfig,
    ) -> Result<Self, ZkError> {
        Ok(Self {
            final_group,
            config,
            shapes: Mutex::new(BTreeMap::new()),
            artifacts: None,
        })
    }

    pub fn prepare_shape(&self, groups: &MaskedOpeningShape) -> Result<Arc<AkitaZkShape>, ZkError> {
        let mut shapes = self.shapes.lock().map_err(|_| poisoned_setup())?;
        if let Some(shape) = shapes.get(groups) {
            return Ok(Arc::clone(shape));
        }
        let shape = tracing::info_span!("akita_zk_shape_setup")
            .in_scope(|| with_backend_pool(|| self.plan(groups)))
            .map_err(backend_error)?;
        let shape = Arc::new(shape);
        let _ = shapes.insert(groups.clone(), Arc::clone(&shape));
        Ok(shape)
    }

    fn plan(&self, groups: &MaskedOpeningShape) -> Result<AkitaZkShape, AkitaError> {
        let zk = ZkOpeningSchedule::from_config(self.config);
        let producer_zk = ZkOpeningSchedule::from_config(producer_config(self.config)?);
        let mut precommitted = Vec::with_capacity(groups.precommitted.len());
        for group in &groups.precommitted {
            let layout = PolynomialGroupLayout::new(group.num_vars, 1);
            let producer = match group.source {
                DenseSource::Bounded => Precommit::Bounded(Producer::resolve(
                    layout,
                    producer_zk,
                    self.artifacts.as_ref().map(|a| &a.bounded),
                )?),
                DenseSource::FullField => Precommit::FullField(Producer::resolve(
                    layout,
                    producer_zk,
                    self.artifacts.as_ref().map(|a| &a.full),
                )?),
            };
            precommitted.push(producer);
        }
        let key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: PolynomialGroupLayout::new(groups.num_vars, groups.num_polys),
            precommitteds: precommitted.iter().map(Precommit::profile).collect(),
        };
        let contracts = groups
            .precommitted
            .iter()
            .map(|group| match group.source {
                DenseSource::Bounded => JoltDenseBounded::committed_source_contract(),
                DenseSource::FullField => JoltDenseFull::committed_source_contract(),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let artifacts = self.artifacts.as_deref();
        macro_rules! resolve {
            ($variant:ident, $catalog:ident) => {
                Opening::$variant(resolve_opening(
                    &key,
                    &contracts,
                    zk,
                    artifacts.map(|a| &a.$catalog),
                    artifacts,
                )?)
            };
        }
        let opening = match self.final_group {
            AkitaZkFinalGroup::OneHotK16 => resolve!(K16, k16),
            AkitaZkFinalGroup::OneHotK256 => resolve!(K256, k256),
            AkitaZkFinalGroup::Dense(DenseSource::Bounded) => resolve!(Bounded, bounded),
            AkitaZkFinalGroup::Dense(DenseSource::FullField) => resolve!(FullField, full),
        };
        let (geometry, witness_len) = with_opening!(&opening, |opening| (
            opening.geometry.clone(),
            opening.witness_len
        ));
        let verifier_opening = match &opening {
            Opening::K16(plan) => VerifierOpening::K16(plan.verifier_plan()),
            Opening::K256(plan) => VerifierOpening::K256(plan.verifier_plan()),
            Opening::Bounded(plan) => VerifierOpening::Bounded(plan.verifier_plan()),
            Opening::FullField(plan) => VerifierOpening::FullField(plan.verifier_plan()),
        };
        let verifier = Arc::new(AkitaZkVerifierShape::from_opening(
            groups.clone(),
            self.final_group,
            verifier_opening,
            precommitted.iter().map(Precommit::profile).collect(),
            self.artifacts.clone(),
        )?);
        Ok(AkitaZkShape {
            opening,
            precommitted,
            geometry,
            witness_len,
            verifier,
            tails: Mutex::new(Vec::new()),
            artifacts: self.artifacts.clone(),
        })
    }
}

pub struct AkitaZkShape {
    pub(super) opening: Opening,
    pub(super) precommitted: Vec<Precommit>,
    pub(super) verifier: Arc<AkitaZkVerifierShape>,
    geometry: ResidualGeometry,
    witness_len: usize,
    artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
    tails: Mutex<Vec<(PadLayout, Arc<TailSetup>)>>,
}

pub(super) type TailSetup = BackendZkSetup<Q128Profile, Completion>;

impl AkitaZkShape {
    pub fn verifier_shape(&self) -> &Arc<AkitaZkVerifierShape> {
        &self.verifier
    }

    fn prepare_tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
        if layout.auxiliary.start > layout.auxiliary.end || layout.auxiliary.end != layout.num_pads
        {
            return Err(ZkError::InvalidLayout {
                reason: "Akita ZK auxiliary pads must end the pad schedule",
            });
        }
        let mut tails = self.tails.lock().map_err(|_| poisoned_setup())?;
        if let Some((_, tail)) = tails.iter().find(|(cached, _)| cached == layout) {
            return Ok(Arc::clone(tail));
        }
        let tail = tracing::info_span!("akita_zk_tail_setup")
            .in_scope(|| with_backend_pool(|| self.build_tail(layout)))
            .map_err(backend_error)?;
        let tail = Arc::new(tail);
        self.verifier.install_tail(layout, Arc::clone(&tail));
        tails.push((layout.clone(), Arc::clone(&tail)));
        Ok(tail)
    }

    pub(super) fn tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
        self.prepare_tail(layout)
    }

    pub fn retain_tail(&self, layout: &PadLayout) -> Result<Arc<impl Send + Sync>, ZkError> {
        self.prepare_tail(layout)
    }

    pub fn release_tail(&self, layout: &PadLayout) -> Result<(), ZkError> {
        let mut tails = self.tails.lock().map_err(|_| poisoned_setup())?;
        tails.retain(|(cached, tail)| {
            // Both shapes cache the setup. A proof in progress holds an extra reference.
            if cached == layout && Arc::strong_count(tail) == 2 {
                self.verifier.release_tail(layout);
                false
            } else {
                true
            }
        });
        Ok(())
    }

    pub fn prepare_tail_prover(&self, layout: &PadLayout) -> Result<(), ZkError> {
        let _tail = self.prepare_tail(layout)?;
        with_backend_pool(|| {
            with_opening!(&self.opening, |opening| opening.pcs.prover().map(|_| ()))?;
            Ok::<(), AkitaError>(())
        })
        .map_err(backend_error)
    }

    pub fn release_post_commit_residency(&self) -> Result<(), ZkError> {
        with_opening!(&self.opening, |opening| opening.pcs.trim_caches()).map_err(backend_error)
    }

    pub(super) fn tail_plan(
        &self,
        layout: &PadLayout,
    ) -> Result<(ResidualCommitmentSetup<AkitaField>, TailPlan), AkitaError> {
        let (expanded, row_digest) = with_opening!(&self.opening, |opening| (
            Arc::clone(&opening.pcs.expanded.expanded),
            opening.selection.row_digest
        ));
        let residual =
            ResidualCommitmentSetup::new(self.geometry.clone(), expanded, self.witness_len)?;
        let plan = TailPlan::new(&residual, layout, row_digest)?;
        Ok((residual, plan))
    }

    fn build_tail(&self, layout: &PadLayout) -> Result<TailSetup, AkitaError> {
        let (residual, plan) = self.tail_plan(layout)?;
        let expanded = with_opening!(&self.opening, |opening| opening.pcs.expanded.clone());
        let completion = resolve_completion(&plan, expanded, self.artifacts.as_deref())?;
        if let Some(artifacts) = &self.artifacts {
            let entry = plan.entry(completion.tail_matrix_mode());
            if artifacts.tail(entry.tail_key())? != &entry {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK tail parameters differ from the manifest".into(),
                ));
            }
        }
        TailSetup::new(plan.pad_setup, Some(residual), plan.sigma, completion)
    }
}

pub(super) fn poisoned_setup() -> ZkError {
    ZkError::InvalidLayout {
        reason: "Akita ZK setup cache lock is poisoned",
    }
}

pub(super) enum Opening {
    K16(PlannedOpening<Zk<JoltOneHotK16>>),
    K256(PlannedOpening<Zk<JoltOneHotK256>>),
    Bounded(PlannedOpening<Zk<JoltDenseBounded>>),
    FullField(PlannedOpening<Zk<JoltDenseFull>>),
}

macro_rules! with_opening {
    ($opening:expr, |$typed:ident| $body:expr) => {
        match $opening {
            Opening::K16($typed) => $body,
            Opening::K256($typed) => $body,
            Opening::Bounded($typed) => $body,
            Opening::FullField($typed) => $body,
        }
    };
}
pub(super) use with_opening;

pub(super) struct PlannedOpening<Cfg: CommitmentConfig> {
    pub(super) pcs: PreparedPcs<Cfg>,
    pub(super) selection: OpeningScheduleSelection,
    geometry: ResidualGeometry,
    witness_len: usize,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PlannedOpening<Cfg> {
    fn verifier_plan(&self) -> VerifierPlan<Cfg> {
        VerifierPlan::from_prepared(Arc::clone(&self.pcs.verifier), self.selection)
    }
}

fn resolve_opening<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>>(
    key: &ScheduleLookupKey,
    contracts: &[CommittedSourceContract],
    zk: ZkOpeningSchedule,
    catalog: Option<&TrustedScheduleCatalog<Cfg>>,
    artifacts: Option<&AkitaZkScheduleArtifacts>,
) -> Result<PlannedOpening<Cfg>, AkitaError> {
    let contract = Cfg::committed_source_contract()?;
    let catalog = match catalog {
        Some(catalog) => catalog.clone(),
        None => planned_catalog::<Cfg>(key, contracts, zk)?,
    };
    let row = tracing::info_span!("akita_schedule_lookup")
        .in_scope(|| opening_row(&catalog, key, zk.cut_level()))?;
    let schedule = row.schedule();
    let admitted = AdmittedZkSchedule::new(schedule, contract, Cfg::EXT_DEGREE)?;
    let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
    let witness_len = schedule
        .recursive_folds
        .get(geometry.config.cut_level() as usize - 1)
        .ok_or_else(|| AkitaError::InvalidSetup("missing Akita ZK cut fold".into()))?
        .output_witness_len;
    let selection = row.selection();
    let mut max_vars = key
        .precommitteds
        .iter()
        .map(|profile| profile.group.num_vars())
        .fold(key.final_group.num_vars(), usize::max);
    let max_polys = key.opening_layout()?.num_total_polynomials().max(2);
    if let Some(artifacts) = artifacts {
        max_vars = max_vars.max(
            artifacts
                .completion_max_vars(selection.row_digest)
                .unwrap_or(0),
        );
    }
    let mut requirements = SetupRequirements::from_catalog(&catalog, max_vars, max_polys)?;
    let min_matrix_len = match artifacts {
        Some(artifacts) => {
            // The row's cut level may differ from the requested one when the
            // bundle holds a single row for the shape.
            if !same_parameters_except_cut(geometry.config, zk.config()) {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK opening configuration differs from the manifest".into(),
                ));
            }
            // Z19 and Z20 need not start at the same arity. A small setup
            // must cover every reachable producer, but one family can be
            // entirely above its variable limit. Tail replay still resolves
            // the exact Z row and the matching joint Aux row.
            let has_z19 = !artifacts
                .z19
                .rows_within_setup_capacity(max_vars, max_polys)?
                .is_empty();
            let has_z20 = !artifacts
                .z20
                .rows_within_setup_capacity(max_vars, max_polys)?
                .is_empty();
            if !has_z19 && !has_z20 {
                return Err(AkitaError::InvalidSetup(
                    "no response producer fits the Akita ZK setup".into(),
                ));
            }
            if has_z19 {
                requirements = requirements.union(SetupRequirements::from_catalog(
                    &artifacts.z19,
                    max_vars,
                    max_polys,
                )?)?;
            }
            if has_z20 {
                requirements = requirements.union(SetupRequirements::from_catalog(
                    &artifacts.z20,
                    max_vars,
                    max_polys,
                )?)?;
            }
            requirements = requirements.union(SetupRequirements::from_catalog(
                &artifacts.aux,
                max_vars,
                max_polys,
            )?)?;
            artifacts
                .tail_capacity(selection.row_digest)
                .ok_or_else(|| {
                    AkitaError::UnsupportedSchedule(
                        "missing Akita ZK tail for the opening row".into(),
                    )
                })?
        }
        None => OFFLINE_MATRIX_ELEMENTS,
    };
    let expanded = AkitaBackendProverSetup::generate_with_capacity(
        max_vars,
        max_polys,
        SetupMatrixCapacity {
            num_field_elements: requirements
                .matrix_capacity()
                .num_field_elements
                .max(min_matrix_len),
        },
    )?;
    let pcs = PreparedPcs::new(catalog.clone(), key, row, expanded)?;
    Ok(PlannedOpening {
        pcs,
        selection,
        geometry,
        witness_len,
    })
}

pub(super) fn planned_catalog<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>>(
    key: &ScheduleLookupKey,
    contracts: &[CommittedSourceContract],
    zk: ZkOpeningSchedule,
) -> Result<TrustedScheduleCatalog<Cfg>, AkitaError> {
    const ZK_OFFLOAD_LOG_T: usize = 22;

    let offload_root = matches!(
        Cfg::committed_source_class(),
        CommittedSourceClass::UnitOneHot { source_chunk_size }
            if key.final_group.num_vars() >= ZK_OFFLOAD_LOG_T + source_chunk_size.ilog2() as usize
    ) && Cfg::recursive_setup_planning()
        && zk.config().allows_setup_prefix_at(1);
    let plan = if offload_root {
        find_zk_schedule_offloading_the_root_for_test
    } else {
        find_zk_schedule
    };
    let contract = Cfg::committed_source_contract()?;
    let plan = |policy| {
        plan(
            key,
            contract,
            contracts,
            policy,
            Cfg::ring_challenge_config,
            zk,
        )
    };
    let policy = policy_of::<Cfg>(CHUNKING);
    let mut selected = plan(&policy)?;
    if offload_root
        && policy
            .ring_dimension_schedule
            .potential_a_dimensions
            .contains(&512)
    {
        let mut narrowed = policy;
        narrowed.ring_dimension_schedule.potential_a_dimensions = &[64, 512];
        match plan(&narrowed) {
            Ok(candidate) if prefer_narrowed_root(&selected, &candidate, zk)? => {
                selected = candidate;
            }
            Ok(_) | Err(_) => {}
        }
    }
    let schedule = selected.schedule;
    TrustedScheduleCatalog::try_from_rows([(profiles(key, &schedule), schedule)], CHUNKING)
}

fn prefer_narrowed_root(
    baseline: &PlannedFoldSchedule,
    candidate: &PlannedFoldSchedule,
    zk: ZkOpeningSchedule,
) -> Result<bool, AkitaError> {
    let root_inner_cost = |schedule: &FoldSchedule| {
        // Price each group's A matrix-vector product once per live block.
        schedule
            .root
            .params
            .groups()
            .iter()
            .map(|group| {
                let matrix = group.profile.inner.matrix;
                matrix.output_rank() as u128
                    * matrix.input_width() as u128
                    * matrix.ring_dimension() as u128
                    * group.profile.blocks.live_blocks as u128
            })
            .sum::<u128>()
    };
    let direct_masked_extent = |schedule: &FoldSchedule| {
        let folds = &schedule.recursive_folds;
        folds
            .iter()
            .zip(folds.iter().skip(1))
            .take(zk.cut_level() as usize)
            .filter(|(_, successor)| successor.incoming_setup_prefix().is_none())
            .try_fold(0u128, |sum, (fold, _)| {
                let prefix_len = fold
                    .incoming_setup_prefix()
                    .and_then(|prefix| prefix.setup_natural_len);
                let layout = suffix_opening_layout(fold.input_witness_len, prefix_len)?;
                Ok::<_, AkitaError>(sum + active_setup_field_len(&fold.params, &layout)? as u128)
            })
    };
    Ok(
        root_inner_cost(&candidate.schedule) < root_inner_cost(&baseline.schedule)
            && 100 * candidate.estimate.estimated_proof_payload_bytes()? as u128
                <= 102 * baseline.estimate.estimated_proof_payload_bytes()? as u128
            && 100 * direct_masked_extent(&candidate.schedule)?
                <= 110 * direct_masked_extent(&baseline.schedule)?,
    )
}

pub(super) enum Precommit {
    Bounded(Producer<Zk<JoltDenseBounded>>),
    FullField(Producer<Zk<JoltDenseFull>>),
}

impl Precommit {
    pub(super) fn profile(&self) -> GroupCommitPhaseParams {
        match self {
            Self::Bounded(producer) => producer.profile,
            Self::FullField(producer) => producer.profile,
        }
    }
}

pub(super) struct Producer<Cfg: CommitmentConfig> {
    pub(super) profile: GroupCommitPhaseParams,
    pub(super) catalog: TrustedScheduleCatalog<Cfg>,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> Producer<Cfg> {
    fn resolve(
        layout: PolynomialGroupLayout,
        zk: ZkOpeningSchedule,
        catalog: Option<&TrustedScheduleCatalog<Cfg>>,
    ) -> Result<Self, AkitaError> {
        let key = ScheduleLookupKey::single(layout);
        let catalog = match catalog {
            Some(catalog) => catalog.clone(),
            None => planned_catalog::<Cfg>(&key, &[], zk)?,
        };
        let profile = catalog
            .resolve_key_at_cut(&key, zk.cut_level())?
            .profiles()
            .final_group;
        Ok(Self { profile, catalog })
    }
}

fn profiles(key: &ScheduleLookupKey, schedule: &FoldSchedule) -> CommittedGroupBatchProfile {
    CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: key.precommitteds.clone(),
    }
}
