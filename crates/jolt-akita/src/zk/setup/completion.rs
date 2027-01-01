use std::sync::Arc;

use akita_config::{policy_of, CommitmentConfig, SetupRequirements, TrustedScheduleCatalog};
use akita_params::{PolynomialGroupLayout, ScheduleLookupKey};
use akita_pcs::AkitaError;
use akita_planner::{find_root_setup_batch_schedule, find_schedule};
use akita_zk::completion::{CompletionAux2, CompletionZ19, CompletionZ20};

use jolt_akita_verifier::zk::{
    config::CHUNKING,
    setup::{completion_key, completion_verifier},
    tail::{CompletionAux, TailPlan, ZWidth},
    CompletionMode,
};

use super::{profiles, PreparedPcs, ScheduleSource};
use crate::{
    adapters::AkitaBackendProverSetup,
    zk::prover::{Completion, ZCatalog},
    AkitaField,
};

pub(in crate::zk) fn resolve_completion(
    plan: &TailPlan,
    expanded: AkitaBackendProverSetup,
    source: &ScheduleSource,
) -> Result<Completion, AkitaError> {
    let artifacts = source.artifacts();
    match plan.width {
        ZWidth::Z19 => resolve::<CompletionZ19>(
            plan,
            expanded,
            source.mode(),
            artifacts.map(|a| (&a.z19, &a.aux)),
            ZCatalog::Z19,
        ),
        ZWidth::Z20 => resolve::<CompletionZ20>(
            plan,
            expanded,
            source.mode(),
            artifacts.map(|a| (&a.z20, &a.aux)),
            ZCatalog::Z20,
        ),
    }
}

fn resolve<C: CommitmentConfig<Field = AkitaField>>(
    plan: &TailPlan,
    expanded: AkitaBackendProverSetup,
    mode: CompletionMode,
    artifacts: Option<(
        &TrustedScheduleCatalog<C>,
        &TrustedScheduleCatalog<CompletionAux>,
    )>,
    wrap: fn(TrustedScheduleCatalog<C>) -> ZCatalog,
) -> Result<Completion, AkitaError> {
    let (cat_z, cat_aux, expanded) = if let Some((z, aux)) = artifacts {
        (z.clone(), aux.clone(), expanded)
    } else {
        let (cat_z, cat_aux) =
            planned_completion::<C>(plan.nu_z, plan.nu_aux, plan.required, mode)?;
        let max_vars = plan.nu_z.max(plan.nu_aux);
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
    let key = completion_key(&cat_z, plan)?;
    let row = cat_aux.resolve_key(&key)?;
    let pcs = PreparedPcs::new(cat_aux.clone(), &key, row, expanded)?;
    let verifier = completion_verifier(Arc::clone(&pcs.verifier), row, mode)?;
    Ok(Completion::new(wrap(cat_z), pcs, verifier))
}

type CompletionCatalogs<C> = (
    TrustedScheduleCatalog<C>,
    TrustedScheduleCatalog<CompletionAux>,
);

pub(in crate::zk) fn planned_response<C: CommitmentConfig>(
    nu_z: usize,
) -> Result<TrustedScheduleCatalog<C>, AkitaError> {
    let pre_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1));
    let pre = find_schedule(
        &pre_key,
        C::committed_source_contract()?,
        &[],
        &policy_of::<C>(CHUNKING),
        C::ring_challenge_config,
    )?
    .schedule;
    let pre_profiles = profiles(&pre_key, &pre);
    TrustedScheduleCatalog::try_from_rows([(pre_profiles, pre)], CHUNKING)
}

fn planned_completion<C: CommitmentConfig>(
    nu_z: usize,
    nu_aux: usize,
    required: usize,
    mode: CompletionMode,
) -> Result<CompletionCatalogs<C>, AkitaError> {
    let z_contract = C::committed_source_contract()?;
    let cat_z = planned_response::<C>(nu_z)?;
    let pre_key = ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_z, 1));
    let pre_profiles = cat_z.resolve_key(&pre_key)?.profiles();
    let key = ScheduleLookupKey {
        precommitteds: vec![pre_profiles.final_group],
        ..ScheduleLookupKey::single(PolynomialGroupLayout::new(nu_aux, 1))
    };
    let schedule = if mode == CompletionMode::Direct {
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
    let cat_aux =
        TrustedScheduleCatalog::try_from_rows([(profiles(&key, &schedule), schedule)], CHUNKING)?;
    Ok((cat_z, cat_aux))
}
