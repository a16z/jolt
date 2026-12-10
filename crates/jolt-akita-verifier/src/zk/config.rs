use std::marker::PhantomData;

use akita_challenges::SparseChallengeConfig;
use akita_config::{CommitmentConfig, RingDimensionSchedule};
use akita_error::AkitaError;
use akita_params::{
    sis::{CommittedSourceClass, SisModulusProfileId},
    zk::AkitaZkConfig,
    ChunkedWitnessCfg, DecompositionParams,
};
use akita_schedules::SelectionPolicyId;

use crate::AkitaField;

pub const CHUNKING: ChunkedWitnessCfg = ChunkedWitnessCfg::default_non_chunked();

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
        2,
        config.response_digits(),
        config.rej1_alpha(),
        config.residual_ring_dimension(),
    )
}
