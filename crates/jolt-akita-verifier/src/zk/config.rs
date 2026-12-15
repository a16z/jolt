use std::marker::PhantomData;

use akita_challenges::SparseChallengeConfig;
use akita_config::{CommitmentConfig, RingDimensionSchedule, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{
    sis::{CommittedSourceClass, SisModulusProfileId},
    zk::AkitaZkConfig,
    ChunkedWitnessCfg, DecompositionParams, ScheduleLookupKey,
};
use akita_schedules::{ResolvedScheduleRow, SelectionPolicyId};

use crate::AkitaField;

pub const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

/// The cut level a generated bundle records as its default. A bundle may hold
/// opening rows at several cut levels for the same shape; callers choose one
/// through the cut level of the configuration they load the bundle with.
pub const DEFAULT_CUT_LEVEL: u32 = 3;

/// The cut level of a precommitted dense group's producer schedule.
pub const PRODUCER_CUT_LEVEL: u32 = 2;

/// The opening row for `key` at `cut_level`.
///
/// When the catalog holds rows for `key` at several cut levels, the row at
/// `cut_level` is required. When it holds one row, that row is used whatever
/// its cut level: the generator plans only cut level 2 below `2^14` cycles.
/// Prover and verifier both resolve rows through this rule.
pub fn opening_row<'c, Cfg: CommitmentConfig>(
    catalog: &'c TrustedScheduleCatalog<Cfg>,
    key: &ScheduleLookupKey,
    cut_level: u32,
) -> Result<&'c ResolvedScheduleRow, AkitaError> {
    if catalog.cut_levels(key).len() > 1 {
        catalog.resolve_key_at_cut(key, cut_level)
    } else {
        catalog.resolve_key(key)
    }
}

/// Whether two configurations agree in every parameter except the cut level.
pub fn same_parameters_except_cut(left: AkitaZkConfig, right: AkitaZkConfig) -> bool {
    left.response_digits() == right.response_digits()
        && left.rej1_alpha() == right.rej1_alpha()
        && left.residual_ring_dimension() == right.residual_ring_dimension()
}

#[derive(Clone)]
pub struct Zk<Cfg>(PhantomData<Cfg>);

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> CommitmentConfig
    for Zk<Cfg>
{
    type Field = AkitaField;
    type ExtField = AkitaField;
    const EXT_DEGREE: usize = Cfg::EXT_DEGREE;
    const RING_DIMENSION_SCHEDULE: RingDimensionSchedule = Cfg::RING_DIMENSION_SCHEDULE;
    const IS_ZK: bool = true;

    #[expect(
        clippy::panic,
        reason = "a new base family needs an explicit mode catalog"
    )]
    fn schedule_family_name() -> &'static str {
        match Cfg::schedule_family_name() {
            "jolt-fp128-onehot-k16" => "jolt-fp128-zk-onehot-k16",
            "jolt-fp128-onehot-k256" => "jolt-fp128-zk-onehot-k256",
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
    fn recursive_setup_planning() -> bool {
        Cfg::recursive_setup_planning()
    }
    fn selection_policy() -> SelectionPolicyId {
        Cfg::selection_policy()
    }
}

pub fn producer_config(config: AkitaZkConfig) -> Result<AkitaZkConfig, AkitaError> {
    AkitaZkConfig::new(
        PRODUCER_CUT_LEVEL,
        config.response_digits(),
        config.rej1_alpha(),
        config.residual_ring_dimension(),
    )
}
