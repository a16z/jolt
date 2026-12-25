use std::{
    collections::{BTreeMap, VecDeque},
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{
    verifier_setup_matrix_capacity_for_schedule,
    zk::{AdmittedZkSchedule, ResidualGeometry},
    FlatMatrix, GroupCommitPhaseParams, OpeningClaimsLayout, OpeningScheduleSelection,
    PolynomialGroupLayout, ScheduleLookupKey, ScheduleRowDigest, SetupMode,
};
use akita_schedules::ResolvedScheduleRow;
use akita_types::{
    derive_public_matrix_range, AkitaExpandedSetup, AkitaSetupDescriptor, AkitaSetupSeed,
};
use akita_verifier::AkitaVerifier;
use akita_zk_common::{
    completion::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionPcsVerifier},
    AkitaZkSetup, Q128Profile, ResidualCommitmentSetup, TwoLevelBinaryCompression,
    ZkTailManifestEntry,
};
use akita_zk_verifier::AkitaCompletionVerifier;
use jolt_field::{CanonicalEncoding, Zero};
use jolt_openings::OpeningsError;
use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PadLayout, ZkError};

use crate::{
    adapters::{AkitaBackendVerifierSetup, AkitaVerifierScheduleArtifacts, BackendVerifierCache},
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16, JoltOneHotK256},
    pool::with_backend_pool,
    AkitaChunkProfile, AkitaField, AkitaVerifierResources, AkitaVerifierSetup, AKITA_ONE_HOT_K16,
    AKITA_ONE_HOT_K256,
};

use super::{
    backend_error,
    config::{opening_row, Zk, PRODUCER_CUT_LEVEL},
    opening::TailVerifier,
    pad_schedule::PadScheduleCache,
    tail::{pad_layout_digest, CompletionAux, TailPlan, ZWidth},
    AkitaZkFinalGroup, AkitaZkScheduleArtifacts, CompletionMode,
};

const MAX_CACHED_SHAPES: usize = 8;

type ShapePreparation = Result<Arc<AkitaZkVerifierShape>, AkitaError>;

#[derive(Default)]
struct ShapeCache {
    ready: VecDeque<(MaskedOpeningShape, Arc<AkitaZkVerifierShape>)>,
    // Keep active preparations discoverable even when the ready LRU evicts an entry.
    pending: BTreeMap<MaskedOpeningShape, Arc<OnceLock<ShapePreparation>>>,
}

impl ShapeCache {
    fn get(&mut self, groups: &MaskedOpeningShape) -> Option<Arc<AkitaZkVerifierShape>> {
        let index = self.ready.iter().position(|(key, _)| key == groups)?;
        let entry = self.ready.remove(index)?;
        let shape = Arc::clone(&entry.1);
        self.ready.push_back(entry);
        Some(shape)
    }
}

/// A verifier's trusted mode catalogs and prepared public shapes.
pub struct AkitaZkVerifierSetup {
    final_group: AkitaZkFinalGroup,
    artifacts: Arc<AkitaZkScheduleArtifacts>,
    shapes: Mutex<ShapeCache>,
    expanded: Mutex<Option<Arc<AkitaExpandedSetup<AkitaField>>>>,
}

impl AkitaZkVerifierSetup {
    pub fn from_zk_schedule_artifacts(
        final_group: AkitaZkFinalGroup,
        artifacts: Arc<AkitaZkScheduleArtifacts>,
    ) -> Self {
        Self {
            final_group,
            artifacts,
            shapes: Mutex::new(ShapeCache::default()),
            expanded: Mutex::new(None),
        }
    }

    /// Derive the selected public matrix and prepare just the opening row.
    /// At most eight prepared shapes are retained. After eviction, prepare
    /// the shape and its tail again before verification.
    pub fn prepare_shape(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaZkVerifierShape>, ZkError> {
        self.prepare(groups, || self.plan(groups).map(Arc::new))
            .map_err(backend_error)
    }

    fn prepare(
        &self,
        groups: &MaskedOpeningShape,
        plan: impl FnOnce() -> ShapePreparation,
    ) -> ShapePreparation {
        let pending = {
            let mut shapes = self.shapes.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(shape) = shapes.get(groups) {
                return Ok(shape);
            }
            Arc::clone(shapes.pending.entry(groups.clone()).or_default())
        };
        let result = pending.get_or_init(plan);

        let mut shapes = self.shapes.lock().unwrap_or_else(PoisonError::into_inner);
        if shapes
            .pending
            .get(groups)
            .is_some_and(|current| Arc::ptr_eq(current, &pending))
        {
            let _ = shapes.pending.remove(groups);
            if let Ok(shape) = result {
                if shapes.ready.len() == MAX_CACHED_SHAPES {
                    let _ = shapes.ready.pop_front();
                }
                shapes.ready.push_back((groups.clone(), Arc::clone(shape)));
            }
        }
        result.clone()
    }

    pub(super) fn prepared_shape(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaZkVerifierShape>, ZkError> {
        self.shapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(groups)
            .ok_or(ZkError::InvalidLayout {
                reason: "Akita ZK opening shape has not been prepared",
            })
    }

    fn plan(&self, groups: &MaskedOpeningShape) -> Result<AkitaZkVerifierShape, AkitaError> {
        let artifacts = &self.artifacts;
        let precommitted = groups
            .precommitted
            .iter()
            .map(|group| {
                let key = ScheduleLookupKey::single(PolynomialGroupLayout::new(group.num_vars, 1));
                match group.source {
                    DenseSource::Bounded => artifacts
                        .bounded
                        .resolve_key_at_cut(&key, PRODUCER_CUT_LEVEL)
                        .map(|row| row.profiles().final_group),
                    DenseSource::FullField => artifacts
                        .full
                        .resolve_key_at_cut(&key, PRODUCER_CUT_LEVEL)
                        .map(|row| row.profiles().final_group),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let key = ScheduleLookupKey {
            root_accumulated_setup_prefix_len: 0,
            final_group: PolynomialGroupLayout::new(groups.num_vars, groups.num_polys),
            precommitteds: precommitted.clone(),
        };
        let opening = match self.final_group {
            AkitaZkFinalGroup::OneHotK16 => {
                VerifierOpening::K16(PlannedOpening::resolve(&artifacts.k16, &key, self)?)
            }
            AkitaZkFinalGroup::OneHotK256 => {
                VerifierOpening::K256(PlannedOpening::resolve(&artifacts.k256, &key, self)?)
            }
            AkitaZkFinalGroup::Dense(DenseSource::Bounded) => {
                VerifierOpening::Bounded(PlannedOpening::resolve(&artifacts.bounded, &key, self)?)
            }
            AkitaZkFinalGroup::Dense(DenseSource::FullField) => {
                VerifierOpening::FullField(PlannedOpening::resolve(&artifacts.full, &key, self)?)
            }
        };
        with_backend_pool(|| {
            AkitaZkVerifierShape::from_opening(
                groups.clone(),
                self.final_group,
                opening,
                precommitted,
                Some(Arc::clone(artifacts)),
            )
        })
    }

    fn expanded_for<Cfg: CommitmentConfig>(
        &self,
        catalog: &TrustedScheduleCatalog<Cfg>,
        setup_seed: &AkitaSetupSeed,
        num_field_elements: usize,
    ) -> Result<Arc<AkitaExpandedSetup<AkitaField>>, AkitaError> {
        let mut cached = self.expanded.lock().unwrap_or_else(PoisonError::into_inner);
        let expanded = if let Some(previous) = cached.as_ref() {
            if &previous.descriptor().setup_seed != setup_seed {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK shapes use different public matrix seeds".into(),
                ));
            }
            let prefix = previous.shared_matrix().as_field_slice();
            if prefix.len() >= num_field_elements {
                return Ok(Arc::clone(previous));
            }
            let mut data = Vec::new();
            data.try_reserve_exact(num_field_elements)
                .map_err(|error| {
                    AkitaError::InvalidSetup(format!("cannot grow Akita ZK public matrix: {error}"))
                })?;
            data.extend_from_slice(prefix);
            data.resize(num_field_elements, AkitaField::zero());
            let suffix = data.get_mut(prefix.len()..).ok_or_else(|| {
                AkitaError::InvalidSetup(
                    "Akita ZK public matrix prefix exceeds its capacity".into(),
                )
            })?;
            derive_public_matrix_range(prefix.len(), suffix, setup_seed)?;
            Arc::new(
                AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(
                    AkitaSetupDescriptor {
                        num_field_elements,
                        ..previous.descriptor().clone()
                    },
                    FlatMatrix::from_flat_data(data),
                ),
            )
        } else {
            // Check mode treats these as upper bounds. The transcript binds the
            // seed and the selected schedule, so all rows can share these bounds.
            let mut max_num_vars = 0;
            let mut max_num_batched_polys = 0;
            for row in catalog.rows().chain(self.artifacts.aux.rows()) {
                let layout = row
                    .profiles()
                    .opening_layout()?
                    .aggregate_polynomial_group_layout()?;
                max_num_vars = max_num_vars.max(layout.num_vars());
                max_num_batched_polys = max_num_batched_polys.max(layout.num_polynomials());
            }
            with_backend_pool(|| {
                AkitaVerifierResources::derive_matrix(AkitaSetupDescriptor {
                    max_num_vars,
                    max_num_batched_polys,
                    num_field_elements,
                    setup_seed: setup_seed.clone(),
                })
            })
        };
        *cached = Some(Arc::clone(&expanded));
        Ok(expanded)
    }
}

pub struct AkitaZkVerifierShape {
    pub(super) groups: MaskedOpeningShape,
    pub(super) final_group: AkitaZkFinalGroup,
    pub(super) opening: VerifierOpening,
    pub(super) precommitted: Vec<GroupCommitPhaseParams>,
    pub(super) geometry: ResidualGeometry,
    pub(super) compressor: TwoLevelBinaryCompression<AkitaField>,
    pub(super) pad_schedules: Mutex<PadScheduleCache>,
    artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
    witness_len: usize,
    tails: Mutex<Vec<(PadLayout, Arc<dyn TailVerifier>)>>,
}

impl AkitaZkVerifierShape {
    #[doc(hidden)]
    pub fn from_opening(
        groups: MaskedOpeningShape,
        final_group: AkitaZkFinalGroup,
        opening: VerifierOpening,
        precommitted: Vec<GroupCommitPhaseParams>,
        artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
    ) -> Result<Self, AkitaError> {
        let (geometry, witness_len) = with_opening!(&opening, |plan| plan.geometry())?;
        let expanded = with_opening!(&opening, |plan| Arc::clone(
            plan.verifier.setup().expanded()
        ));
        let compressor =
            TwoLevelBinaryCompression::from_expanded(expanded, geometry.commitment_len()?)?;
        Ok(Self {
            groups,
            final_group,
            opening,
            precommitted,
            geometry,
            compressor,
            artifacts,
            witness_len,
            pad_schedules: Mutex::new(PadScheduleCache::default()),
            tails: Mutex::new(Vec::new()),
        })
    }

    pub fn manifest_digest(&self) -> Option<[u8; 32]> {
        self.artifacts
            .as_ref()
            .map(|artifacts| artifacts.manifest_digest())
    }

    #[doc(hidden)]
    pub fn witness_metadata(
        &self,
        layout_digest: [u8; 32],
    ) -> Result<AkitaVerifierSetup, OpeningsError> {
        let one_hot_k = match self.final_group {
            AkitaZkFinalGroup::OneHotK16 => AKITA_ONE_HOT_K16,
            AkitaZkFinalGroup::OneHotK256 => AKITA_ONE_HOT_K256,
            AkitaZkFinalGroup::Dense(_) => {
                return Err(OpeningsError::InvalidSetup(
                    "Jolt requires a one-hot trace group in Akita ZK mode".into(),
                ));
            }
        };
        let bytes = with_opening!(&self.opening, |opening| opening.catalog.to_artifact_bytes())
            .map_err(|error| OpeningsError::InvalidSetup(error.to_string()))?;
        Ok(AkitaVerifierSetup {
            // The trace arity is separate from the larger precommit arities in the catalog.
            max_num_vars: self.groups.num_vars,
            max_num_polys_per_commitment_group: self.groups.num_polys,
            max_total_batch_polys: self.groups.num_polys + self.groups.precommitted.len(),
            default_layout_digest: layout_digest,
            one_hot_k,
            schedule_artifacts: Arc::new(AkitaVerifierScheduleArtifacts::OneHot {
                profile: AkitaChunkProfile::default(),
                one_hot: bytes.into(),
            }),
            prepared: None,
            setup_prefixes: None,
            backend_cache: BackendVerifierCache::default(),
        })
    }

    pub fn prepare_tail(&self, layout: &PadLayout) -> Result<(), ZkError> {
        if self.tail(layout).is_ok() {
            return Ok(());
        }
        let tail = with_backend_pool(|| self.resolve_tail(layout)).map_err(backend_error)?;
        self.install_tail(layout, Arc::new(tail));
        Ok(())
    }

    pub(super) fn tail(&self, layout: &PadLayout) -> Result<Arc<dyn TailVerifier>, ZkError> {
        self.tails
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .find(|(key, _)| key == layout)
            .map(|(_, tail)| Arc::clone(tail))
            .ok_or(ZkError::InvalidLayout {
                reason: "Akita ZK tail has not been prepared",
            })
    }

    #[doc(hidden)]
    pub fn install_tail<Pcs>(&self, layout: &PadLayout, tail: Arc<AkitaZkSetup<Q128Profile, Pcs>>)
    where
        Pcs: CompletionPcsVerifier<
                AkitaField,
                Commitment = AkitaCompletionCommitment,
                OpeningProof = AkitaCompletionProof,
            > + Send
            + Sync
            + 'static,
    {
        let mut tails = self.tails.lock().unwrap_or_else(PoisonError::into_inner);
        if tails.iter().all(|(key, _)| key != layout) {
            tails.push((layout.clone(), tail));
        }
    }

    /// Drop an idle verifier-only layout. For a shared setup use the prover
    /// shape's release method so both caches can be updated together.
    #[doc(hidden)]
    pub fn release_tail(&self, layout: &PadLayout) {
        self.tails
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(key, tail)| key != layout || Arc::strong_count(tail) != 1);
    }

    /// Called with the prover cache locked. A verifier prepared first owns a
    /// different allocation for this layout and must keep it.
    #[doc(hidden)]
    pub fn release_prover_tail<T>(&self, layout: &PadLayout, prover: &Arc<T>) -> bool {
        let mut tails = self.tails.lock().unwrap_or_else(PoisonError::into_inner);
        let shared = tails.iter().position(|(key, tail)| {
            key == layout && std::ptr::addr_eq(Arc::as_ptr(tail), Arc::as_ptr(prover))
        });
        if Arc::strong_count(prover) != 1 + usize::from(shared.is_some()) {
            return false;
        }
        if let Some(index) = shared {
            let _ = tails.swap_remove(index);
        }
        true
    }

    fn resolve_tail(
        &self,
        layout: &PadLayout,
    ) -> Result<AkitaZkSetup<Q128Profile, AkitaCompletionVerifier<CompletionAux>>, AkitaError> {
        let artifacts = self.artifacts.as_ref().ok_or_else(|| {
            AkitaError::InvalidSetup("Akita ZK verifier tail requires a prepared schedule".into())
        })?;
        let (opening_digest, setup) = with_opening!(&self.opening, |plan| (
            plan.selection.row_digest,
            plan.verifier.setup().clone()
        ));
        let entry = artifacts.tail((opening_digest, pad_layout_digest(layout)))?;
        let residual = ResidualCommitmentSetup::new(
            self.geometry.clone(),
            Arc::clone(setup.expanded()),
            self.witness_len,
        )?;
        let plan = TailPlan::new(&residual, layout, opening_digest)?;
        let key = match plan.width {
            ZWidth::Z19 => completion_key(&artifacts.z19, &plan),
            ZWidth::Z20 => completion_key(&artifacts.z20, &plan),
        }?;
        let row = artifacts.aux.resolve_key(&key)?;
        let slots = artifacts.prefixes_for(row.schedule(), &key.opening_layout()?)?;
        let verifier = AkitaVerifier::for_selection(
            AkitaBackendVerifierSetup::from_parts(Arc::clone(setup.expanded()), slots)?,
            artifacts.aux.clone(),
            row.selection(),
            None,
            SetupMode::Check,
        )?;
        let completion = completion_verifier(Arc::new(verifier), row, artifacts.completion_mode())?;
        if plan.entry(completion.tail_matrix_mode()) != *entry {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK tail parameters differ from the manifest".into(),
            ));
        }
        AkitaZkSetup::<Q128Profile, _>::new(plan.pad_setup, Some(residual), plan.sigma, completion)
    }
}

#[doc(hidden)]
pub enum VerifierOpening {
    K16(PlannedOpening<Zk<JoltOneHotK16>>),
    K256(PlannedOpening<Zk<JoltOneHotK256>>),
    Bounded(PlannedOpening<Zk<JoltDenseBounded>>),
    FullField(PlannedOpening<Zk<JoltDenseFull>>),
}

macro_rules! with_opening {
    ($opening:expr, |$plan:ident| $body:expr) => {
        match $opening {
            VerifierOpening::K16($plan) => $body,
            VerifierOpening::K256($plan) => $body,
            VerifierOpening::Bounded($plan) => $body,
            VerifierOpening::FullField($plan) => $body,
        }
    };
}
pub(super) use with_opening;

#[doc(hidden)]
pub struct PlannedOpening<Cfg: CommitmentConfig> {
    pub(super) catalog: TrustedScheduleCatalog<Cfg>,
    pub(super) selection: OpeningScheduleSelection,
    pub(super) verifier: Arc<AkitaVerifier<Cfg>>,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PlannedOpening<Cfg> {
    pub fn from_prepared(
        verifier: Arc<AkitaVerifier<Cfg>>,
        selection: OpeningScheduleSelection,
    ) -> Self {
        Self {
            catalog: verifier.schedules().clone(),
            verifier,
            selection,
        }
    }

    fn resolve(
        catalog: &TrustedScheduleCatalog<Cfg>,
        key: &ScheduleLookupKey,
        setup: &AkitaZkVerifierSetup,
    ) -> Result<Self, AkitaError> {
        let artifacts = &setup.artifacts;
        let row = opening_row(catalog, key, artifacts.config())?;
        let layout = key.opening_layout()?;
        let selection = row.selection();
        let fields = artifacts.opening_capacity(row, &layout)?;
        let slots = artifacts.prefixes_for(row.schedule(), &layout)?;
        let expanded = setup.expanded_for(catalog, slots.setup_seed(), fields)?;
        let verifier = with_backend_pool(|| {
            AkitaVerifier::for_selection(
                AkitaBackendVerifierSetup::from_parts(expanded, slots)?,
                catalog.clone(),
                selection,
                None,
                SetupMode::Check,
            )
        })?;
        if !verifier.admits(selection.row_digest) {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK opening row does not fit the prepared public matrix".into(),
            ));
        }
        Ok(Self {
            catalog: catalog.clone(),
            selection,
            verifier: Arc::new(verifier),
        })
    }

    fn geometry(&self) -> Result<(ResidualGeometry, usize), AkitaError> {
        opening_geometry::<Cfg>(self.catalog.resolve_selection(self.selection)?)
    }
}

pub fn opening_geometry<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>>(
    row: &ResolvedScheduleRow,
) -> Result<(ResidualGeometry, usize), AkitaError> {
    let schedule = row.schedule();
    let admitted =
        AdmittedZkSchedule::new(schedule, Cfg::committed_source_contract()?, Cfg::EXT_DEGREE)?;
    let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
    let witness_len = schedule
        .recursive_folds
        .get(geometry.config.cut_level() as usize - 1)
        .ok_or_else(|| AkitaError::InvalidSetup("missing Akita ZK cut fold".into()))?
        .output_witness_len;
    Ok((geometry, witness_len))
}

pub fn completion_verifier(
    verifier: Arc<AkitaVerifier<CompletionAux>>,
    row: &ResolvedScheduleRow,
    mode: CompletionMode,
) -> Result<AkitaCompletionVerifier<CompletionAux>, AkitaError> {
    let pcs = AkitaCompletionVerifier::new(verifier);
    match mode {
        CompletionMode::Direct => Ok(pcs),
        CompletionMode::Offload => pcs.with_tail_offload(row.selection()),
    }
}

pub fn completion_key<C: CommitmentConfig>(
    cat_z: &TrustedScheduleCatalog<C>,
    plan: &TailPlan,
) -> Result<ScheduleLookupKey, AkitaError> {
    let row = cat_z.resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
        plan.nu_z, 1,
    )))?;
    Ok(ScheduleLookupKey {
        precommitteds: vec![row.profiles().final_group],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(plan.nu_aux, 1))
    })
}

impl AkitaZkScheduleArtifacts {
    pub(super) fn tails_for_row(
        &self,
        row: ScheduleRowDigest,
    ) -> impl Iterator<Item = &ZkTailManifestEntry> {
        self.manifest_tails()
            .iter()
            .filter(move |entry| entry.opening_row_digest == row)
    }

    fn opening_capacity(
        &self,
        row: &ResolvedScheduleRow,
        layout: &OpeningClaimsLayout,
    ) -> Result<usize, AkitaError> {
        let capacity =
            verifier_setup_matrix_capacity_for_schedule(row.schedule(), layout, SetupMode::Check)?;
        let mut fields = capacity.num_field_elements;
        for entry in self.tails_for_row(row.selection().row_digest) {
            fields = fields
                .max(entry.required_stream_len)
                .max(self.completion_capacity(entry)?);
        }
        Ok(fields)
    }

    fn completion_capacity(&self, entry: &ZkTailManifestEntry) -> Result<usize, AkitaError> {
        // Before pad replay the manifest exposes only arities. Reserve for either Z profile.
        let mut capacity: Option<usize> = None;
        for row in self.aux.rows() {
            let profiles = row.profiles();
            if profiles.final_group.group.num_vars() == entry.nu_aux
                && matches!(profiles.precommitteds.as_slice(), [z] if z.group.num_vars() == entry.nu_z)
            {
                let cap = verifier_setup_matrix_capacity_for_schedule(
                    row.schedule(),
                    &profiles.opening_layout()?,
                    SetupMode::Check,
                )?;
                capacity = Some(capacity.unwrap_or_default().max(cap.num_field_elements));
            }
        }
        capacity.ok_or_else(|| AkitaError::InvalidSetup("missing Akita ZK completion row".into()))
    }
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::panic,
        clippy::unwrap_used,
        reason = "an unexpected opening family or setup error fails the test"
    )]

    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            Barrier,
        },
        thread,
    };

    use akita_config::transcript_instance_descriptor;
    use akita_params::{zk::AkitaZkConfig, BasisMode};
    use jolt_zk::masking::PrecommittedShape;

    use super::*;
    use crate::{zk::config::DEFAULT_CUT_LEVEL, AkitaScheduleArtifacts};

    fn setup() -> AkitaZkVerifierSetup {
        let config = AkitaZkConfig::new(DEFAULT_CUT_LEVEL, 7, 256).unwrap();
        let artifacts = AkitaZkScheduleArtifacts::shared_from_directory(
            &AkitaScheduleArtifacts::packaged_directory(),
            config,
            CompletionMode::Direct,
        )
        .unwrap();
        AkitaZkVerifierSetup::from_zk_schedule_artifacts(AkitaZkFinalGroup::OneHotK16, artifacts)
    }

    fn openings_by_capacity(setup: &AkitaZkVerifierSetup) -> BTreeMap<usize, MaskedOpeningShape> {
        setup
            .artifacts
            .k16
            .rows()
            .filter(|row| row.schedule().root_accumulated_setup_prefix_len == 0)
            .filter(|row| {
                // Keep the rows the configured cut level selects.
                let profiles = row.profiles();
                let key = ScheduleLookupKey {
                    root_accumulated_setup_prefix_len: 0,
                    final_group: profiles.final_group.group,
                    precommitteds: profiles.precommitteds.clone(),
                };
                opening_row(&setup.artifacts.k16, &key, setup.artifacts.config())
                    .is_ok_and(|selected| selected.selection() == row.selection())
            })
            .filter_map(|row| {
                let profiles = row.profiles();
                let precommitted = profiles
                    .precommitteds
                    .iter()
                    .map(|profile| {
                        let key = ScheduleLookupKey::single(profile.group);
                        let source = if setup
                            .artifacts
                            .bounded
                            .resolve_key_at_cut(&key, PRODUCER_CUT_LEVEL)
                            .is_ok_and(|row| row.profiles().final_group == *profile)
                        {
                            DenseSource::Bounded
                        } else if setup
                            .artifacts
                            .full
                            .resolve_key_at_cut(&key, PRODUCER_CUT_LEVEL)
                            .is_ok_and(|row| row.profiles().final_group == *profile)
                        {
                            DenseSource::FullField
                        } else {
                            return None;
                        };
                        Some(PrecommittedShape {
                            num_vars: profile.group.num_vars(),
                            source,
                        })
                    })
                    .collect::<Option<Vec<_>>>()?;
                let layout = profiles.opening_layout().unwrap();
                let fields = setup.artifacts.opening_capacity(row, &layout).unwrap();
                let group = profiles.final_group.group;
                Some((
                    fields,
                    MaskedOpeningShape {
                        precommitted,
                        num_vars: group.num_vars(),
                        num_polys: group.num_polynomials(),
                    },
                ))
            })
            .collect()
    }

    #[test]
    fn concurrent_shape_misses_prepare_once() {
        let setup = setup();
        let (_, groups) = openings_by_capacity(&setup).pop_first().unwrap();
        let callers = Barrier::new(8);
        let preparations = AtomicUsize::new(0);
        let shapes = thread::scope(|scope| {
            let workers: Vec<_> = (0..8)
                .map(|_| {
                    scope.spawn(|| {
                        let _ = callers.wait();
                        setup
                            .prepare(&groups, || {
                                let _ = preparations.fetch_add(1, Ordering::Relaxed);
                                setup.plan(&groups).map(Arc::new)
                            })
                            .unwrap()
                    })
                })
                .collect();
            workers
                .into_iter()
                .map(|worker| worker.join().unwrap())
                .collect::<Vec<_>>()
        });
        assert_eq!(preparations.load(Ordering::Relaxed), 1);
        let prepared = setup.prepared_shape(&groups).unwrap();
        assert!(shapes.iter().all(|shape| Arc::ptr_eq(shape, &prepared)));
    }

    #[test]
    fn shorter_opening_reuses_expanded_matrix_with_its_own_check_descriptor() {
        let verifier = setup();
        let mut openings = openings_by_capacity(&verifier).into_iter();
        let (short_len, short) = openings.next().unwrap();
        let (long_len, long) = openings.next().unwrap();
        let long_prepared = verifier.prepare_shape(&long).unwrap();
        let short_prepared = verifier.prepare_shape(&short).unwrap();
        let (VerifierOpening::K16(long_opening), VerifierOpening::K16(short_opening)) =
            (&long_prepared.opening, &short_prepared.opening)
        else {
            panic!("expected K16 openings");
        };
        let shared = short_opening.verifier.setup().expanded();
        assert!(Arc::ptr_eq(
            shared,
            long_opening.verifier.setup().expanded()
        ));
        assert_eq!(shared.shared_matrix().num_field_elements(), long_len);
        assert_ne!(short_opening.selection, long_opening.selection);
        assert_eq!(
            short_opening.verifier.admitted_rows(),
            &[short_opening.selection.row_digest]
        );

        let fresh = setup();
        let short_exact = fresh.prepare_shape(&short).unwrap();
        let VerifierOpening::K16(exact_opening) = &short_exact.opening else {
            panic!("expected a K16 opening");
        };
        let exact_setup = exact_opening.verifier.setup();
        let exact = exact_setup.expanded();
        assert_eq!(exact.shared_matrix().num_field_elements(), short_len);
        assert_eq!(
            short_opening.verifier.setup().prefix_slots(),
            exact_setup.prefix_slots()
        );
        let row = short_opening
            .catalog
            .resolve_selection(short_opening.selection)
            .unwrap();
        let layout = row.profiles().opening_layout().unwrap();
        let bounds = layout.aggregate_polynomial_group_layout().unwrap();
        let short_descriptor = AkitaSetupDescriptor {
            max_num_vars: bounds.num_vars(),
            max_num_batched_polys: bounds.num_polynomials(),
            ..exact.descriptor().clone()
        };
        let descriptor = |setup| {
            transcript_instance_descriptor::<AkitaField, Zk<JoltOneHotK16>>(
                setup,
                &layout,
                row.selection(),
                row.schedule(),
                BasisMode::Lagrange,
                None,
            )
            .unwrap()
            .1
        };
        assert_eq!(
            descriptor(shared.descriptor()),
            descriptor(&short_descriptor)
        );

        let grown = fresh.prepare_shape(&long).unwrap();
        let VerifierOpening::K16(grown_opening) = &grown.opening else {
            panic!("expected a K16 opening");
        };
        assert_eq!(
            grown_opening.verifier.setup().expanded().shared_matrix(),
            shared.shared_matrix()
        );
    }

    #[test]
    fn ninth_prepared_shape_evicts_least_recently_used() {
        let verifier = setup();
        let (_, groups) = openings_by_capacity(&verifier).pop_first().unwrap();
        let shape = verifier.prepare_shape(&groups).unwrap();
        let key = |num_vars| MaskedOpeningShape {
            num_vars,
            ..groups.clone()
        };
        let cache = setup();
        for num_vars in 0..8 {
            let _ = cache
                .prepare(&key(num_vars), || Ok(Arc::clone(&shape)))
                .unwrap();
        }
        assert!(cache.prepared_shape(&key(0)).is_ok());
        assert!(cache
            .prepare(&key(8), || Err(AkitaError::InvalidProof))
            .is_err());
        assert_eq!(cache.shapes.lock().unwrap().ready.len(), 8);
        let _ = cache.prepare(&key(8), || Ok(Arc::clone(&shape))).unwrap();
        assert_eq!(cache.shapes.lock().unwrap().ready.len(), 8);
        assert!(cache.prepared_shape(&key(0)).is_ok());
        assert!(cache.prepared_shape(&key(1)).is_err());
        for num_vars in 2..=8 {
            assert!(cache.prepared_shape(&key(num_vars)).is_ok());
        }
    }
}
