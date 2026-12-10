use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

use akita_config::{policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{
    sis::CommittedSourceContract,
    zk::{AdmittedZkSchedule, AkitaZkConfig, ResidualGeometry, ZkOpeningSchedule},
    CommittedGroupBatchProfile, FoldSchedule, GroupCommitPhaseParams, OpeningScheduleSelection,
    PolynomialGroupLayout, ScheduleLookupKey, SetupMatrixCapacity,
};
use akita_pcs::AkitaError;
use akita_planner::find_zk_schedule;
use akita_zk::{AkitaZkSetup as BackendZkSetup, ResidualAnchorSetup, ZkTailManifestEntry};
use jolt_akita_verifier::zk::{
    config::{producer_config, Zk, CHUNKING},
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
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16Direct, JoltOneHotK256Direct},
    AkitaField,
};

use super::{backend_error, prover::Completion, AkitaZkScheduleArtifacts};

mod completion;
mod metadata;
mod pcs;
pub(super) use completion::planned_completion;
use completion::resolve_completion;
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
        if !matches!(config.residual_ring_dimension(), 256 | 512) {
            return Err(ZkError::InvalidLayout {
                reason: "Jolt Whiteout requires a residual ring dimension of 256 or 512",
            });
        }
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

pub(super) type TailSetup = BackendZkSetup<AkitaField, Completion>;

impl AkitaZkShape {
    pub fn verifier_shape(&self) -> &Arc<AkitaZkVerifierShape> {
        &self.verifier
    }

    fn prepare_tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
        if layout.auxiliary.start > layout.auxiliary.end || layout.auxiliary.end != layout.num_pads
        {
            return Err(ZkError::InvalidLayout {
                reason: "Whiteout auxiliary pads must end the pad schedule",
            });
        }
        let mut tails = self.tails.lock().map_err(|_| poisoned_setup())?;
        if let Some((_, tail)) = tails.iter().find(|(cached, _)| cached == layout) {
            return Ok(Arc::clone(tail));
        }
        let tail = tracing::info_span!("akita_zk_tail_setup")
            .in_scope(|| with_backend_pool(|| self.plan_tail(layout)))
            .map_err(backend_error)?;
        let tail = Arc::new(tail.0);
        tails.push((layout.clone(), Arc::clone(&tail)));
        Ok(tail)
    }

    pub(super) fn tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
        self.prepare_tail(layout)
    }

    pub fn release_tail(&self, layout: &PadLayout) -> Result<(), ZkError> {
        self.tails
            .lock()
            .map_err(|_| poisoned_setup())?
            .retain(|(cached, _)| cached != layout);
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

    pub(super) fn plan_tail(
        &self,
        layout: &PadLayout,
    ) -> Result<(TailSetup, ZkTailManifestEntry), AkitaError> {
        let expanded = with_opening!(&self.opening, |opening| opening.pcs.expanded.clone());
        let anchor = ResidualAnchorSetup::new(
            self.geometry.clone(),
            Arc::clone(&expanded.expanded),
            self.witness_len,
        )?;
        let row_digest = with_opening!(&self.opening, |opening| opening.selection.row_digest);
        let TailPlan {
            pad_setup,
            sigma,
            entry,
        } = TailPlan::new(&anchor, layout, row_digest)?;
        if let Some(artifacts) = &self.artifacts {
            if artifacts.tail(entry.tail_key())? != &entry {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK tail parameters differ from the manifest".into(),
                ));
            }
        }
        let verification_pad = TailPlan::new(&anchor, layout, row_digest)?;
        let verification_anchor = ResidualAnchorSetup::new(
            self.geometry.clone(),
            Arc::clone(&expanded.expanded),
            self.witness_len,
        )?;
        let completion = resolve_completion(
            entry.nu_z,
            entry.nu_aux,
            expanded,
            self.artifacts.as_deref(),
        )?;
        self.verifier.install_tail(
            layout,
            BackendZkSetup::new(
                verification_pad.pad_setup,
                Some(verification_anchor),
                verification_pad.sigma,
                completion.verifier(),
            )?,
        );
        Ok((
            BackendZkSetup::new(pad_setup, Some(anchor), sigma, completion)?,
            entry,
        ))
    }
}

pub(super) fn poisoned_setup() -> ZkError {
    ZkError::InvalidLayout {
        reason: "Whiteout setup cache lock is poisoned",
    }
}

pub(super) enum Opening {
    K16(PlannedOpening<Zk<JoltOneHotK16Direct>>),
    K256(PlannedOpening<Zk<JoltOneHotK256Direct>>),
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
    let row = catalog.resolve_key(key)?;
    let schedule = row.schedule();
    let admitted = AdmittedZkSchedule::new(schedule, contract, Cfg::EXT_DEGREE)?;
    let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
    let witness_len = schedule
        .recursive_folds
        .get(geometry.config.cut_level() as usize - 1)
        .ok_or_else(|| AkitaError::InvalidSetup("missing Whiteout cut fold".into()))?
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
            if geometry.config != zk.config() && geometry.config != producer_config(zk.config())? {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK opening configuration differs from the manifest".into(),
                ));
            }
            requirements = requirements
                .union(SetupRequirements::from_catalog(
                    &artifacts.z,
                    max_vars,
                    max_polys,
                )?)?
                .union(SetupRequirements::from_catalog(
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
    let capacity = requirements.matrix_capacity();
    let expanded = if capacity.num_field_elements >= min_matrix_len {
        akita_setup::new_prover_setup(&requirements)?
    } else if requirements.prefix_slot_ids().is_empty() {
        AkitaBackendProverSetup::generate_with_capacity(
            max_vars,
            max_polys,
            SetupMatrixCapacity {
                num_field_elements: min_matrix_len,
            },
        )?
    } else {
        return Err(AkitaError::InvalidSetup(
            "Akita ZK tail exceeds the catalog setup capacity".into(),
        ));
    };
    let pcs = PreparedPcs::new(catalog.clone(), key, row.schedule(), expanded)?;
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
    let schedule = find_zk_schedule(
        key,
        Cfg::committed_source_contract()?,
        contracts,
        &policy_of::<Cfg>(CHUNKING),
        Cfg::ring_challenge_config,
        zk,
    )?
    .schedule;
    TrustedScheduleCatalog::try_from_rows([(profiles(key, &schedule), schedule)], CHUNKING)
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
        let profile = catalog.resolve_key(&key)?.profiles().final_group;
        Ok(Self { profile, catalog })
    }
}

fn profiles(key: &ScheduleLookupKey, schedule: &FoldSchedule) -> CommittedGroupBatchProfile {
    CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: key.precommitteds.clone(),
    }
}
