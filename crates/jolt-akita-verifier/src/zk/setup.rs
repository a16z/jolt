use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{
    verifier_setup_matrix_capacity_for_schedule,
    zk::{AdmittedZkSchedule, ResidualGeometry},
    GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout, ScheduleLookupKey,
    ScheduleRowDigest, SetupMode,
};
use akita_types::AkitaSetupDescriptor;
use akita_verifier::AkitaVerifier;
use akita_zk_common::{
    completion::{AkitaCompletionCommitment, AkitaCompletionProof, CompletionPcsVerifier},
    AkitaZkSetup, CompletionAux2, CompletionZ31, Q128Profile, ResidualCommitmentSetup,
    TwoLevelBinaryCompression, ZkTailManifestEntry,
};
use akita_zk_verifier::AkitaCompletionVerifier;
use jolt_field::CanonicalEncoding;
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
    config::Zk,
    opening::TailVerifier,
    pad_schedule::PadScheduleCache,
    tail::{pad_layout_digest, TailPlan},
    AkitaZkFinalGroup, AkitaZkScheduleArtifacts,
};

/// A verifier's trusted mode catalogs and prepared public shapes.
pub struct AkitaZkVerifierSetup {
    final_group: AkitaZkFinalGroup,
    artifacts: Arc<AkitaZkScheduleArtifacts>,
    shapes: Mutex<BTreeMap<MaskedOpeningShape, Arc<AkitaZkVerifierShape>>>,
}

impl AkitaZkVerifierSetup {
    pub fn from_zk_schedule_artifacts(
        final_group: AkitaZkFinalGroup,
        artifacts: Arc<AkitaZkScheduleArtifacts>,
    ) -> Self {
        Self {
            final_group,
            artifacts,
            shapes: Mutex::new(BTreeMap::new()),
        }
    }

    /// Derive the selected public matrix and prepare just the opening row.
    pub fn prepare_shape(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaZkVerifierShape>, ZkError> {
        if let Ok(shape) = self.prepared_shape(groups) {
            return Ok(shape);
        }
        let shape = Arc::new(with_backend_pool(|| self.plan(groups)).map_err(backend_error)?);
        let mut shapes = self.shapes.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(shapes.entry(groups.clone()).or_insert(shape)))
    }

    pub(super) fn prepared_shape(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaZkVerifierShape>, ZkError> {
        self.shapes
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(groups)
            .cloned()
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
                        .resolve_key(&key)
                        .map(|row| row.profiles().final_group),
                    DenseSource::FullField => artifacts
                        .full
                        .resolve_key(&key)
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
                VerifierOpening::K16(PlannedOpening::resolve(&artifacts.k16, &key, artifacts)?)
            }
            AkitaZkFinalGroup::OneHotK256 => {
                VerifierOpening::K256(PlannedOpening::resolve(&artifacts.k256, &key, artifacts)?)
            }
            AkitaZkFinalGroup::Dense(DenseSource::Bounded) => VerifierOpening::Bounded(
                PlannedOpening::resolve(&artifacts.bounded, &key, artifacts)?,
            ),
            AkitaZkFinalGroup::Dense(DenseSource::FullField) => VerifierOpening::FullField(
                PlannedOpening::resolve(&artifacts.full, &key, artifacts)?,
            ),
        };
        AkitaZkVerifierShape::from_opening(
            groups.clone(),
            self.final_group,
            opening,
            precommitted,
            Some(Arc::clone(artifacts)),
        )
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

    #[doc(hidden)]
    pub fn release_tail(&self, layout: &PadLayout) {
        self.tails
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .retain(|(key, _)| key != layout);
    }

    fn resolve_tail(
        &self,
        layout: &PadLayout,
    ) -> Result<AkitaZkSetup<Q128Profile, AkitaCompletionVerifier<CompletionAux2>>, AkitaError>
    {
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
        if plan.entry != *entry {
            return Err(AkitaError::InvalidSetup(
                "Akita ZK tail parameters differ from the manifest".into(),
            ));
        }
        let key = completion_key(&artifacts.z, entry.nu_z, entry.nu_aux)?;
        let selection = artifacts.aux.resolve_key(&key)?.selection();
        let verifier = AkitaVerifier::for_selection(
            setup,
            artifacts.aux.clone(),
            selection,
            None,
            SetupMode::Check,
        )?;
        AkitaZkSetup::<Q128Profile, _>::new(
            plan.pad_setup,
            Some(residual),
            plan.sigma,
            AkitaCompletionVerifier::new(Arc::new(verifier)),
        )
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
        artifacts: &AkitaZkScheduleArtifacts,
    ) -> Result<Self, AkitaError> {
        let row = catalog.resolve_key(key)?;
        let layout = key.opening_layout()?;
        let capacity =
            verifier_setup_matrix_capacity_for_schedule(row.schedule(), &layout, SetupMode::Check)?;
        let selection = row.selection();
        let mut max_num_vars = key
            .precommitteds
            .iter()
            .map(|p| p.group.num_vars())
            .fold(key.final_group.num_vars(), usize::max);
        let mut max_num_batched_polys = layout.num_total_polynomials();
        let mut fields = capacity.num_field_elements;
        for entry in artifacts.tails_for_row(selection.row_digest) {
            max_num_vars = max_num_vars.max(entry.nu_z).max(entry.nu_aux);
            max_num_batched_polys = max_num_batched_polys.max(2);
            fields = fields
                .max(entry.required_stream_len)
                .max(artifacts.completion_capacity(entry)?);
        }
        let slots = artifacts.prefixes_for(row.schedule(), &layout)?;
        let expanded = AkitaVerifierResources::derive_matrix(AkitaSetupDescriptor {
            max_num_vars,
            max_num_batched_polys,
            num_field_elements: fields,
            setup_seed: slots.setup_seed().clone(),
        });
        let setup = AkitaBackendVerifierSetup::from_parts(expanded, slots)?;
        let verifier = AkitaVerifier::for_selection(
            setup,
            catalog.clone(),
            selection,
            None,
            SetupMode::Check,
        )?;
        Ok(Self {
            catalog: catalog.clone(),
            selection,
            verifier: Arc::new(verifier),
        })
    }

    fn geometry(&self) -> Result<(ResidualGeometry, usize), AkitaError> {
        let schedule = self.catalog.resolve_selection(self.selection)?.schedule();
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
}

pub fn completion_key(
    cat_z: &TrustedScheduleCatalog<CompletionZ31>,
    nu_z: usize,
    nu_aux: usize,
) -> Result<ScheduleLookupKey, AkitaError> {
    let row = cat_z.resolve_key(&ScheduleLookupKey::single(PolynomialGroupLayout::new(
        nu_z, 1,
    )))?;
    Ok(ScheduleLookupKey {
        precommitteds: vec![row.profiles().final_group],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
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

    fn completion_capacity(&self, entry: &ZkTailManifestEntry) -> Result<usize, AkitaError> {
        let key = completion_key(&self.z, entry.nu_z, entry.nu_aux)?;
        let row = self.aux.resolve_key(&key)?;
        let cap = verifier_setup_matrix_capacity_for_schedule(
            row.schedule(),
            &key.opening_layout()?,
            SetupMode::Check,
        )?;
        Ok(cap.num_field_elements)
    }
}
