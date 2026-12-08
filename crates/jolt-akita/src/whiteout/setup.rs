use std::{
    collections::BTreeMap,
    marker::PhantomData,
    sync::{Arc, Mutex},
};

use akita_challenges::SparseChallengeConfig;
use akita_config::{
    policy_of, required_setup_prefix_slot_ids_for_schedule, CommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_params::{
    sis::{CommittedSourceClass, CommittedSourceContract, SisModulusProfileId},
    whiteout::{
        AdmittedZkSchedule, ResidualGeometry, WhiteoutConfig, WhiteoutL2Input, WhiteoutL2Plan,
        ZkOpeningSchedule, DEFAULT_BOX_CAP_FAILURE_BITS, DEFAULT_CHALLENGE_OP_NORM,
        DEFAULT_PROJECTION_HONEST_ABORT_BITS, DEFAULT_WEAK_OPENING_FACTOR,
        MIN_RESIDUAL_SIGMA_BINDING_RANK, RESIDUAL_RANDOMNESS_LOG_BASIS,
    },
    ChunkedWitnessCfg, CommittedGroupBatchProfile, DecompositionParams, FoldSchedule,
    GroupCommitPhaseParams, OpeningScheduleSelection, PolynomialGroupLayout, ScheduleLookupKey,
};
use akita_pcs::{AkitaCommitmentScheme, AkitaError, AkitaVerifier, CpuBackend};
use akita_planner::{find_schedule, find_zk_schedule};
use akita_prover::SetupPrefixProverRegistry;
use akita_schedules::RingDimensionSchedule;
use akita_whiteout::{
    backend::WhiteoutSetup,
    completion::CompletionI16,
    pad_commit::{
        PadCommitmentParams, PadCommitmentSetup, TwoLevelBinaryCompression, PAD_DIGITS_PER_SCALAR,
    },
    sigma::{FirstMessageCommitSetup, ResidualAnchorSetup, SigmaParams, SigmaWitnessLayout},
};
use jolt_field::CanonicalEncoding;
use jolt_transcript::protocol_tag;
use jolt_zk::masking::{DenseSource, MaskedOpeningShape, PadLayout, ZkError};

use crate::{
    adapters::{with_backend_pool, AkitaBackend, AkitaBackendHint, AkitaBackendProverSetup},
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16Direct, JoltOneHotK256Direct},
    AkitaField,
};

use super::{backend_error, prover::Completion};

const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();
const ANCHOR_SEED: [u8; 32] = protocol_tag(b"jolt-whiteout/anchor/v1");
const PAD_SEED: [u8; 32] = protocol_tag(b"jolt-whiteout/pads/v1");
const FIRST_MESSAGE_SEED: [u8; 32] = protocol_tag(b"jolt-whiteout/first-message/v1");

/// Producer contract for the final masked group. Preprocessing fixes this
/// independently of commitment headers supplied by a proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AkitaWhiteoutFinalGroup {
    OneHotK16,
    OneHotK256,
    Dense(DenseSource),
}

/// Trusted Whiteout policy and the shapes derived from it. Reuse this setup
/// for proofs under the same policy to reuse Akita's planned rows.
pub struct AkitaWhiteoutSetup {
    final_group: AkitaWhiteoutFinalGroup,
    config: WhiteoutConfig,
    shapes: Mutex<BTreeMap<MaskedOpeningShape, Arc<AkitaWhiteoutShape>>>,
}

impl AkitaWhiteoutSetup {
    pub fn new(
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
        })
    }

    pub(super) fn derive(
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

    fn plan(&self, groups: &MaskedOpeningShape) -> Result<AkitaWhiteoutShape, AkitaError> {
        let zk = ZkOpeningSchedule::from_config(self.config);
        // A precommitment uses only the producer's root profile. Its
        // standalone cut is independent of the grouped opening's cut.
        let producer_zk = ZkOpeningSchedule::from_config(WhiteoutConfig::new(2, 7, 80, 256)?);
        let mut precommitted = Vec::with_capacity(groups.precommitted.len());
        for group in &groups.precommitted {
            let layout = PolynomialGroupLayout::new(group.num_vars, 1);
            let producer = match group.source {
                DenseSource::Bounded => Precommit::Bounded(Producer::plan(layout, producer_zk)?),
                DenseSource::FullField => {
                    Precommit::FullField(Producer::plan(layout, producer_zk)?)
                }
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
        let opening = match self.final_group {
            AkitaWhiteoutFinalGroup::OneHotK16 => Opening::K16(plan_opening(&key, &contracts, zk)?),
            AkitaWhiteoutFinalGroup::OneHotK256 => {
                Opening::K256(plan_opening(&key, &contracts, zk)?)
            }
            AkitaWhiteoutFinalGroup::Dense(DenseSource::Bounded) => {
                Opening::Bounded(plan_opening(&key, &contracts, zk)?)
            }
            AkitaWhiteoutFinalGroup::Dense(DenseSource::FullField) => {
                Opening::FullField(plan_opening(&key, &contracts, zk)?)
            }
        };
        let (geometry, witness_len) = with_opening!(&opening, |opening| (
            opening.geometry.clone(),
            opening.witness_len
        ));
        let compressor = TwoLevelBinaryCompression::new(ANCHOR_SEED, geometry.commitment_len()?)?;
        Ok(AkitaWhiteoutShape {
            groups: groups.clone(),
            final_group: self.final_group,
            opening,
            precommitted,
            geometry,
            witness_len,
            compressor,
            tails: Mutex::new(Vec::new()),
        })
    }
}

/// Public geometry for one ordered group shape, with reusable Akita setup.
pub struct AkitaWhiteoutShape {
    pub(super) groups: MaskedOpeningShape,
    pub(super) final_group: AkitaWhiteoutFinalGroup,
    pub(super) opening: Opening,
    pub(super) precommitted: Vec<Precommit>,
    pub(super) compressor: TwoLevelBinaryCompression<AkitaField>,
    geometry: ResidualGeometry,
    witness_len: usize,
    tails: Mutex<Vec<(PadLayout, Arc<TailSetup>)>>,
}

pub(super) type TailSetup = WhiteoutSetup<AkitaField, Completion>;

impl AkitaWhiteoutShape {
    pub(super) fn config(&self) -> WhiteoutConfig {
        self.geometry.config
    }

    pub(super) fn tail(&self, layout: &PadLayout) -> Result<Arc<TailSetup>, ZkError> {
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
        let tail = Arc::new(tail);
        tails.push((layout.clone(), Arc::clone(&tail)));
        Ok(tail)
    }

    fn plan_tail(&self, layout: &PadLayout) -> Result<TailSetup, AkitaError> {
        let anchor = with_opening!(&self.opening, |opening| ResidualAnchorSetup::new(
            self.geometry.clone(),
            &opening.pcs.expanded.expanded,
            self.witness_len,
            ANCHOR_SEED,
        ))?;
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
        // The prefix fixes the anchor before pad counting. Budget any excess
        // radix-16 anchor salt as additional private radix-16 cells.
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
        let pad_setup = PadCommitmentSetup::from_l2_plan(PAD_SEED, &plan, layout)?;
        let sigma =
            SigmaParams::from_l2_plan(&plan, f64::from(config.rej1_alpha()), FIRST_MESSAGE_SEED)?;
        let v_len = SigmaWitnessLayout::compute_v_len(Some(&anchor), &pad_setup);
        let first = FirstMessageCommitSetup::new(FIRST_MESSAGE_SEED, v_len)?;
        let witness = SigmaWitnessLayout::compute(Some(&anchor), &pad_setup, &first)?;
        let completion = Completion::new(plan.projection.nu_z() as usize, witness.nu_aux)?;
        WhiteoutSetup::new(pad_setup, Some(anchor), sigma, completion)
    }
}

fn poisoned_setup() -> ZkError {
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

    fn schedule_family_name() -> &'static str {
        Cfg::schedule_family_name()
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

fn plan_opening<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>>(
    key: &ScheduleLookupKey,
    contracts: &[CommittedSourceContract],
    zk: ZkOpeningSchedule,
) -> Result<PlannedOpening<Cfg>, AkitaError> {
    let contract = Cfg::committed_source_contract()?;
    let schedule = find_zk_schedule(
        key,
        contract,
        contracts,
        &policy_of::<Cfg>(CHUNKING),
        Cfg::ring_challenge_config,
        zk,
    )?
    .schedule;
    let admitted = AdmittedZkSchedule::new(&schedule, contract, Cfg::EXT_DEGREE)?;
    let geometry = ResidualGeometry::new(admitted, AkitaField::MODULUS_BITS)?;
    let witness_len = schedule
        .recursive_folds
        .get(zk.cut_level() as usize - 1)
        .ok_or_else(|| AkitaError::InvalidSetup("missing Whiteout cut fold".into()))?
        .output_witness_len;
    let profile = profiles(key, &schedule);
    let catalog = TrustedScheduleCatalog::try_from_rows([(profile, schedule)], CHUNKING)?;
    let row = catalog.resolve_key(key)?;
    let selection = row.selection();
    let pcs = PreparedPcs::new(catalog.clone(), key, row.schedule())?;
    Ok(PlannedOpening {
        pcs,
        selection,
        geometry,
        witness_len,
    })
}

pub(super) enum Precommit {
    Bounded(Producer<Zk<JoltDenseBounded>>),
    FullField(Producer<Zk<JoltDenseFull>>),
}

impl Precommit {
    fn profile(&self) -> GroupCommitPhaseParams {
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
    fn plan(layout: PolynomialGroupLayout, zk: ZkOpeningSchedule) -> Result<Self, AkitaError> {
        let key = ScheduleLookupKey::single(layout);
        let schedule = find_zk_schedule(
            &key,
            Cfg::committed_source_contract()?,
            &[],
            &policy_of::<Cfg>(CHUNKING),
            Cfg::ring_challenge_config,
            zk,
        )?
        .schedule;
        let profiles = profiles(&key, &schedule);
        let profile = profiles.final_group;
        let catalog = TrustedScheduleCatalog::try_from_rows([(profiles, schedule)], CHUNKING)?;
        Ok(Self { profile, catalog })
    }
}

pub(super) struct PreparedPcs<Cfg: CommitmentConfig> {
    pub(super) catalog: TrustedScheduleCatalog<Cfg>,
    pub(super) expanded: AkitaBackendProverSetup,
    pub(super) verifier: Arc<AkitaVerifier<Cfg>>,
    pub(super) backend: AkitaBackend,
    pub(super) prefixes: SetupPrefixProverRegistry<AkitaField, AkitaBackendHint>,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PreparedPcs<Cfg> {
    fn new(
        catalog: TrustedScheduleCatalog<Cfg>,
        key: &ScheduleLookupKey,
        schedule: &FoldSchedule,
    ) -> Result<Self, AkitaError> {
        let scheme = AkitaCommitmentScheme::new(catalog.clone());
        let layout = key.opening_layout()?;
        let max_vars = key
            .precommitteds
            .iter()
            .map(|profile| profile.group.num_vars())
            .fold(key.final_group.num_vars(), usize::max);
        let expanded = scheme.setup_prover(max_vars, layout.num_total_polynomials())?;
        let verifier = Arc::new(scheme.verifier(scheme.setup_verifier(&expanded)?)?);
        let backend = CpuBackend::new(Arc::clone(&expanded.expanded))?;
        let prefix_ids = required_setup_prefix_slot_ids_for_schedule(schedule, &layout)?;
        let prefixes = backend.import_setup_prefixes(&expanded.prefix_slots, &prefix_ids)?;
        Ok(Self {
            catalog,
            expanded,
            verifier,
            backend,
            prefixes,
        })
    }
}

fn profiles(key: &ScheduleLookupKey, schedule: &FoldSchedule) -> CommittedGroupBatchProfile {
    CommittedGroupBatchProfile {
        final_group: schedule.root.params.own_group().profile,
        precommitteds: key.precommitteds.clone(),
    }
}

pub(super) fn plan_completion(
    nu_z: usize,
    nu_aux: usize,
) -> Result<PreparedPcs<CompletionI16>, AkitaError> {
    let contract = CompletionI16::committed_source_contract()?;
    let policy = policy_of::<CompletionI16>(CHUNKING);
    let pre_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 2));
    let pre = find_schedule(
        &pre_key,
        contract,
        &[],
        &policy,
        CompletionI16::ring_challenge_config,
    )?
    .schedule;
    let pre_profiles = profiles(&pre_key, &pre);
    let key = ScheduleLookupKey {
        root_accumulated_setup_prefix_len: 0,
        final_group: PolynomialGroupLayout::new(nu_aux, 1),
        precommitteds: vec![pre_profiles.final_group],
    };
    let schedule = find_schedule(
        &key,
        contract,
        &[contract],
        &policy,
        CompletionI16::ring_challenge_config,
    )?
    .schedule;
    let catalog = TrustedScheduleCatalog::try_from_rows(
        [
            (pre_profiles, pre),
            (profiles(&key, &schedule), schedule.clone()),
        ],
        CHUNKING,
    )?;
    PreparedPcs::new(catalog, &key, &schedule)
}
