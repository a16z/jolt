use std::{
    collections::{BTreeMap, VecDeque},
    marker::PhantomData,
    sync::{Arc, Mutex},
};

use akita_challenges::SparseChallengeConfig;
use akita_config::{policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{
    digest_descriptor_bytes,
    sis::{CommittedSourceClass, CommittedSourceContract, SisModulusProfileId},
    whiteout::{
        AdmittedZkSchedule, ResidualGeometry, WhiteoutConfig, WhiteoutL2Input, WhiteoutL2Plan,
        ZkOpeningSchedule, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
        DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
        MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
    },
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout, ScheduleLookupKey,
    SetupMatrixCapacity,
};
use akita_pcs::AkitaError;
use akita_planner::find_zk_schedule;
use akita_schedules::RingDimensionSchedule;
use akita_whiteout::{
    backend::{required_zk_shared_matrix_elements, WhiteoutSetup},
    pad_commit::{
        PadCommitmentParams, PadCommitmentSetup, TwoLevelBinaryCompression, PAD_DIGITS_PER_SCALAR,
    },
    sigma::{FirstMessageCommitSetup, ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout},
    zk_schedule_manifest::{compute_zk_tail_digest, ZkTailManifestEntry},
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
pub(super) use pcs::PreparedPcs;

pub(super) const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
/// Preprocessing fixes this contract independently of proof commitment headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AkitaWhiteoutFinalGroup {
    OneHotK16,
    OneHotK256,
    Dense(DenseSource),
}

pub struct AkitaWhiteoutSetup {
    final_group: AkitaWhiteoutFinalGroup,
    config: WhiteoutConfig,
    shapes: Mutex<BTreeMap<MaskedOpeningShape, Arc<AkitaWhiteoutShape>>>,
    artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
}

impl AkitaWhiteoutSetup {
    pub fn from_zk_schedule_artifacts(
        final_group: AkitaWhiteoutFinalGroup,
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
        final_group: AkitaWhiteoutFinalGroup,
        config: WhiteoutConfig,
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

    pub fn prepare_shape(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaWhiteoutShape>, ZkError> {
        let mut shapes = self.shapes.lock().map_err(|_| poisoned_setup())?;
        if let Some(shape) = shapes.get(groups) {
            return Ok(Arc::clone(shape));
        }
        let shape = tracing::info_span!("whiteout_shape_setup")
            .in_scope(|| with_backend_pool(|| self.plan(groups)))
            .map_err(backend_error)?;
        let shape = Arc::new(shape);
        let _ = shapes.insert(groups.clone(), Arc::clone(&shape));
        Ok(shape)
    }

    pub(super) fn derive(
        &self,
        groups: &MaskedOpeningShape,
    ) -> Result<Arc<AkitaWhiteoutShape>, ZkError> {
        if self.artifacts.is_none() {
            return self.prepare_shape(groups);
        }
        self.shapes
            .lock()
            .map_err(|_| poisoned_setup())?
            .get(groups)
            .cloned()
            .ok_or(ZkError::InvalidLayout {
                reason: "Akita ZK opening shape has not been prepared",
            })
    }

    fn plan(&self, groups: &MaskedOpeningShape) -> Result<AkitaWhiteoutShape, AkitaError> {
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
            AkitaWhiteoutFinalGroup::OneHotK16 => resolve!(K16, k16),
            AkitaWhiteoutFinalGroup::OneHotK256 => resolve!(K256, k256),
            AkitaWhiteoutFinalGroup::Dense(DenseSource::Bounded) => resolve!(Bounded, bounded),
            AkitaWhiteoutFinalGroup::Dense(DenseSource::FullField) => resolve!(FullField, full),
        };
        let (geometry, witness_len) = with_opening!(&opening, |opening| (
            opening.geometry.clone(),
            opening.witness_len
        ));
        let compressor =
            with_opening!(
                &opening,
                |opening| TwoLevelBinaryCompression::from_expanded(
                    Arc::clone(&opening.pcs.expanded.expanded),
                    geometry.commitment_len()?,
                )
            )?;
        Ok(AkitaWhiteoutShape {
            groups: groups.clone(),
            final_group: self.final_group,
            opening,
            precommitted,
            geometry,
            witness_len,
            compressor,
            tails: Mutex::new(Vec::new()),
            pad_schedules: Mutex::new(PadScheduleCache::default()),
            artifacts: self.artifacts.clone(),
        })
    }
}

const MAX_CACHED_PAD_SCHEDULES: usize = 64;

#[derive(Default)]
pub(super) struct PadScheduleCache {
    entries: BTreeMap<[u8; 32], (PadLayout, usize)>,
    order: VecDeque<[u8; 32]>,
}

impl PadScheduleCache {
    pub(super) fn get(&self, key: [u8; 32]) -> Option<(PadLayout, usize)> {
        self.entries.get(&key).cloned()
    }

    pub(super) fn insert(&mut self, key: [u8; 32], layout: PadLayout, prefix_auxiliary: usize) {
        if let Some(existing) = self.entries.get_mut(&key) {
            *existing = (layout, prefix_auxiliary);
            return;
        }
        while self.entries.len() >= MAX_CACHED_PAD_SCHEDULES {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            let _ = self.entries.remove(&oldest);
        }
        self.order.push_back(key);
        let _ = self.entries.insert(key, (layout, prefix_auxiliary));
    }
}

pub struct AkitaWhiteoutShape {
    pub(super) groups: MaskedOpeningShape,
    pub(super) final_group: AkitaWhiteoutFinalGroup,
    pub(super) opening: Opening,
    pub(super) precommitted: Vec<Precommit>,
    pub(super) compressor: TwoLevelBinaryCompression<AkitaField>,
    geometry: ResidualGeometry,
    witness_len: usize,
    artifacts: Option<Arc<AkitaZkScheduleArtifacts>>,
    tails: Mutex<Vec<(PadLayout, Arc<TailSetup>)>>,
    pub(super) pad_schedules: Mutex<PadScheduleCache>,
}

pub(super) type TailSetup = WhiteoutSetup<AkitaField, Completion>;

impl AkitaWhiteoutShape {
    pub(super) fn manifest_digest(&self) -> Option<[u8; 32]> {
        self.artifacts
            .as_ref()
            .map(|artifacts| artifacts.manifest_digest())
    }

    pub(super) fn config(&self) -> WhiteoutConfig {
        self.geometry.config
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
        let tail = tracing::info_span!("whiteout_tail_setup")
            .in_scope(|| with_backend_pool(|| self.plan_tail(layout)))
            .map_err(backend_error)?;
        let tail = Arc::new(tail.0);
        tails.push((layout.clone(), Arc::clone(&tail)));
        Ok(tail)
    }

    pub(super) fn tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
        if self.artifacts.is_none() {
            return self.prepare_tail(layout);
        }
        self.tails
            .lock()
            .map_err(|_| poisoned_setup())?
            .iter()
            .find(|(cached, _)| cached == layout)
            .map(|(_, tail)| Arc::clone(tail))
            .ok_or(ZkError::InvalidLayout {
                reason: "Akita ZK tail has not been prepared for this pad layout",
            })
    }

    pub fn prepare_tail_verifier(&self, layout: &PadLayout) -> Result<(), ZkError> {
        self.prepare_tail(layout).map(|_| ())
    }

    pub fn prepare_tail_prover(&self, layout: &PadLayout) -> Result<(), ZkError> {
        let tail = self.prepare_tail(layout)?;
        with_backend_pool(|| {
            with_opening!(&self.opening, |opening| opening.pcs.prover().map(|_| ()))?;
            tail.completion_pcs().prepare_prover()?;
            self.compressor.prepare_prover();
            tail.prepare_prover();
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
        if anchor.n_a() < MIN_RESIDUAL_SIGMA_BINDING_RANK
            || anchor.n_b() < MIN_RESIDUAL_SIGMA_BINDING_RANK
        {
            return Err(AkitaError::InvalidSetup(
                "Whiteout anchor ranks are below the residual binding minimum".into(),
            ));
        }
        let d = anchor.ring_dim();
        let pad_geometry = PadCommitmentParams::new(d, MIN_RESIDUAL_SIGMA_BINDING_RANK, layout)?;
        let const_ops_cells = pad_geometry.const_op_ring_cols * d;
        let half = 1u64 << (RESIDUAL_RANDOMNESS_LOG_BASIS - 1);
        let config = anchor.geometry().config;
        let mut input = WhiteoutL2Input {
            modulus: SisModulusProfileId::Q128Offset6A23801F,
            rej1_alpha: config.rej1_alpha(),
            ring_dimension: Some(d),
            residual_witness_priv_len: anchor.w_k_padded_len(),
            residual_witness_pub_len: 0,
            residual_witness_abs_bound: 1 << (anchor.geometry().witness_log_basis - 1),
            residual_block_count: anchor.live_blocks(),
            residual_block_cells: anchor.cols_a() * d,
            residual_pub_block_count: 0,
            min_inner_rows: anchor.inner_image_len() / anchor.live_blocks(),
            outer_slices: 1,
            outer_digits: anchor.outer_digits(),
            outer_digit_abs_bound: 1 << (anchor.outer_log_basis() - 1),
            pad_cells: (pad_geometry.pad_ring_cols + pad_geometry.mask_g_ring_cols) * d,
            const_ops_cells,
            const_ops_l2_sq: (pad_geometry.num_operand_pads as u128)
                * (PAD_DIGITS_PER_SCALAR as u128)
                * u128::from(half * half),
            challenge_op_norm: DEFAULT_CHALLENGE_OP_NORM,
            weak_opening_factor: DEFAULT_WEAK_OPENING_FACTOR,
            projection_honest_abort_bits: DEFAULT_PROJECTION_HONEST_ABORT_BITS,
            box_cap_failure_bits: DEFAULT_BOX_CAP_FAILURE_BITS,
        };
        let mut plan = WhiteoutL2Plan::select(&input)?;
        // Budget the prefix's excess anchor salt as private radix-16 cells.
        let insufficient_salt = || {
            AkitaError::InvalidSetup(
                "Whiteout anchor salt is shorter than the L2 plan requires".into(),
            )
        };
        let excess_salt = anchor
            .r_a_len()
            .checked_sub(plan.anchor_salt_columns * d)
            .ok_or_else(insufficient_salt)?;
        if excess_salt != 0 {
            input.pad_cells += excess_salt;
            let adjusted = WhiteoutL2Plan::select(&input)?;
            if anchor.r_a_len() < adjusted.anchor_salt_columns * d {
                return Err(insufficient_salt());
            }
            plan = adjusted;
        }
        let pad_params = PadCommitmentParams::from_l2_plan(&plan, layout)?;
        let v_len = SigmaWitnessLayout::required_v_len(Some(&self.geometry), &pad_params)?;
        let required =
            required_zk_shared_matrix_elements(Some(&self.geometry), &pad_params, v_len)?;
        if required > expanded.expanded.shared_matrix().num_field_elements() {
            return Err(AkitaError::InvalidSetup(format!(
                "Akita ZK tail requires {required} shared matrix elements"
            )));
        }
        let pad_setup = PadCommitmentSetup::from_l2_plan_expanded(
            Arc::clone(&expanded.expanded),
            &plan,
            layout,
        )?;
        let sigma = SigmaParams::from_l2_plan(&plan, f64::from(config.rej1_alpha()))?;
        let first = FirstMessageCommitSetup::from_expanded(Arc::clone(&expanded.expanded), v_len)?;
        let witness = SigmaWitnessLayout::compute(Some(&anchor), &pad_setup, &first)?;
        let nu_z = plan.projection.nu_z() as usize;
        let nu_aux = witness.nu_aux;
        let entry = self.tail_entry(layout, &plan, &pad_params, &sigma, v_len, nu_aux, required);
        if let Some(artifacts) = &self.artifacts {
            if artifacts.tail(entry.tail_key())? != &entry {
                return Err(AkitaError::InvalidSetup(
                    "Akita ZK tail parameters differ from the manifest".into(),
                ));
            }
        }
        let completion = resolve_completion(nu_z, nu_aux, expanded, self.artifacts.as_deref())?;
        Ok((
            WhiteoutSetup::new(pad_setup, Some(anchor), sigma, completion)?,
            entry,
        ))
    }
    #[expect(
        clippy::too_many_arguments,
        reason = "Binds the complete upstream tail digest inputs."
    )]
    fn tail_entry(
        &self,
        layout: &PadLayout,
        plan: &WhiteoutL2Plan,
        pad: &PadCommitmentParams,
        sigma: &SigmaParams,
        v_len: usize,
        nu_aux: usize,
        required_stream_len: usize,
    ) -> ZkTailManifestEntry {
        let nu_z = plan.projection.nu_z() as usize;
        ZkTailManifestEntry {
            opening_row_digest: with_opening!(&self.opening, |opening| opening
                .selection
                .row_digest),
            pad_layout_digest: pad_layout_digest(layout),
            nu_z,
            nu_aux,
            required_stream_len,
            tail_digest: compute_zk_tail_digest(
                plan,
                pad,
                sigma,
                v_len,
                nu_z,
                nu_aux,
                required_stream_len,
            ),
        }
    }
}

fn pad_layout_digest(layout: &PadLayout) -> [u8; 32] {
    let mut bytes = b"jolt/akita-zk-pad-layout/v1".to_vec();
    bytes.extend(
        [
            layout.num_pads,
            layout.auxiliary.start,
            layout.auxiliary.end,
        ]
        .into_iter()
        .chain(layout.operand_pads.iter().map(|pad| pad.0))
        .flat_map(|size| (size as u64).to_le_bytes()),
    );
    digest_descriptor_bytes(&bytes)
}

pub(super) fn producer_config(config: WhiteoutConfig) -> Result<WhiteoutConfig, AkitaError> {
    WhiteoutConfig::new(
        2,
        config.response_digits(),
        config.rej1_alpha(),
        config.residual_ring_dimension(),
    )
}

pub(super) fn poisoned_setup() -> ZkError {
    ZkError::InvalidLayout {
        reason: "Whiteout setup cache lock is poisoned",
    }
}

#[derive(Clone)]
pub(super) struct Zk<Cfg>(PhantomData<Cfg>);

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> CommitmentConfig
    for Zk<Cfg>
{
    type Field = AkitaField;
    type ExtField = AkitaField;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = Cfg::RING_DIMENSION_SCHEDULE;
    const IS_ZK: bool = true;

    #[expect(
        clippy::panic,
        reason = "a new base family needs an explicit mode catalog"
    )]
    fn schedule_family_name() -> &'static str {
        match Cfg::schedule_family_name() {
            "jolt-fp128-onehot-k16-direct-planner" => "jolt-fp128-zk-onehot-k16",
            "jolt-fp128-onehot-k256-direct-planner" => "jolt-fp128-zk-onehot-k256",
            "jolt-fp128-dense-bounded" => "jolt-fp128-zk-dense-bounded",
            "jolt-fp128-dense-full" => "jolt-fp128-zk-dense-full",
            unknown => panic!("unknown Akita ZK schedule family {unknown}"),
        }
    }
    fn decomposition() -> DecompositionParams {
        Cfg::decomposition()
    }
    fn ring_challenge_config(d: usize) -> Result<SparseChallengeConfig, AkitaError> {
        Cfg::ring_challenge_config(d)
    }
    fn sis_modulus_profile() -> SisModulusProfileId {
        Cfg::sis_modulus_profile()
    }
    fn committed_source_class() -> CommittedSourceClass {
        Cfg::committed_source_class()
    }
    fn inner_basis_range() -> (u32, u32) {
        Cfg::inner_basis_range()
    }
    fn opening_basis_range() -> (u32, u32) {
        Cfg::opening_basis_range()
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
    let max_vars = key
        .precommitteds
        .iter()
        .map(|profile| profile.group.num_vars())
        .fold(key.final_group.num_vars().max(27), usize::max);
    let max_polys = key.opening_layout()?.num_total_polynomials().max(2);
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
            artifacts.matrix_len(selection.row_digest).ok_or_else(|| {
                AkitaError::UnsupportedSchedule("missing Akita ZK tail for the opening row".into())
            })?
        }
        None => metadata::OFFLINE_MATRIX_ELEMENTS,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_schedule_cache_evicts_oldest_above_limit() {
        let mut cache = PadScheduleCache::default();
        let layout = PadLayout {
            num_pads: 1,
            auxiliary: 0..0,
            operand_pads: Vec::new(),
        };
        for i in 0..=MAX_CACHED_PAD_SCHEDULES {
            let mut key = [0u8; 32];
            key[..8].copy_from_slice(&(i as u64).to_le_bytes());
            cache.insert(key, layout.clone(), i);
        }
        assert_eq!(cache.entries.len(), MAX_CACHED_PAD_SCHEDULES);
        assert!(cache.get([0u8; 32]).is_none());
        let mut newest = [0u8; 32];
        newest[..8].copy_from_slice(&(MAX_CACHED_PAD_SCHEDULES as u64).to_le_bytes());
        assert_eq!(cache.get(newest), Some((layout, MAX_CACHED_PAD_SCHEDULES)));
    }
}
