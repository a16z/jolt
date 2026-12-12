use std::sync::Arc;

use akita_config::{policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};
use akita_pcs::AkitaError;
use akita_planner::{find_root_setup_batch_schedule, find_schedule};
use akita_zk::completion::{CompletionAux2, CompletionZ31};

use jolt_akita_verifier::zk::{
    config::CHUNKING,
    setup::{completion_key, completion_verifier},
    tail::CompletionAux,
    zk_schedule_artifacts::DIRECT_TAIL,
};

use super::{profiles, PreparedPcs};
use crate::{
    adapters::AkitaBackendProverSetup,
    zk::{prover::Completion, AkitaZkScheduleArtifacts},
};

pub(in crate::zk) fn resolve_completion(
    nu_z: usize,
    nu_aux: usize,
    required: usize,
    expanded: AkitaBackendProverSetup,
    artifacts: Option<&AkitaZkScheduleArtifacts>,
) -> Result<Completion, AkitaError> {
    let (cat_z, cat_aux, expanded) = if let Some(artifacts) = artifacts {
        (artifacts.z.clone(), artifacts.aux.clone(), expanded)
    } else {
        let (cat_z, cat_aux) = planned_completion(nu_z, nu_aux, required)?;
        let max_vars = nu_z.max(nu_aux);
        let requirements = SetupRequirements::from_catalog(&cat_z, max_vars, 2)?
            .union(SetupRequirements::from_catalog(&cat_aux, max_vars, 2)?)?;
        let descriptor = expanded.expanded.descriptor();
        let expanded = if descriptor.max_num_vars >= max_vars
            && descriptor.max_num_batched_polys >= 2
            && descriptor.num_field_elements >= requirements.matrix_capacity().num_field_elements
            && requirements.prefix_slot_ids().is_empty()
        {
            expanded
        } else {
            akita_setup::new_prover_setup(&requirements)?
        };
        (cat_z, cat_aux, expanded)
    };
    let key = completion_key(&cat_z, nu_z, nu_aux)?;
    let row = cat_aux.resolve_key(&key)?;
    let schedule = row.schedule();
    let pcs = PreparedPcs::new(cat_aux.clone(), &key, schedule, expanded)?;
    let verifier = completion_verifier(Arc::clone(&pcs.verifier), row)?;
    Ok(Completion::new(cat_z, pcs, verifier))
}

type CompletionCatalogs = (
    TrustedScheduleCatalog<CompletionZ31>,
    TrustedScheduleCatalog<CompletionAux>,
);

fn planned_completion(
    nu_z: usize,
    nu_aux: usize,
    required: usize,
) -> Result<CompletionCatalogs, AkitaError> {
    let z_contract = CompletionZ31::committed_source_contract()?;
    let pre_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1));
    let pre = find_schedule(
        &pre_key,
        z_contract,
        &[],
        &policy_of::<CompletionZ31>(CHUNKING),
        CompletionZ31::ring_challenge_config,
    )?
    .schedule;
    let pre_profiles = profiles(&pre_key, &pre);
    let key = ScheduleLookupKey {
        precommitteds: vec![pre_profiles.final_group],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
    };
    let schedule = if *DIRECT_TAIL {
        find_schedule(
            &key,
            CompletionAux2::committed_source_contract()?,
            &[z_contract],
            &policy_of::<CompletionAux2>(CHUNKING),
            CompletionAux2::ring_challenge_config,
        )
    } else {
        find_root_setup_batch_schedule(
            &key,
            required,
            CompletionAux::committed_source_contract()?,
            &[z_contract],
            &policy_of::<CompletionAux>(CHUNKING),
            CompletionAux::ring_challenge_config,
        )
    }?
    .schedule;
    let cat_z = TrustedScheduleCatalog::try_from_rows([(pre_profiles, pre)], CHUNKING)?;
    let cat_aux =
        TrustedScheduleCatalog::try_from_rows([(profiles(&key, &schedule), schedule)], CHUNKING)?;
    Ok((cat_z, cat_aux))
}
