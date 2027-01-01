use akita_params::{setup_prefix_slot_field_elements, SetupPrefixSlotId};
use akita_pcs::CpuBackend;
use akita_types::{AkitaSetupDescriptor, SetupPrefixVerifierRegistry};
use jolt_akita_verifier::AkitaVerifierResources;
use jolt_openings::OpeningsError;

use crate::adapters::{invalid_setup, AkitaBackend};
use crate::{AkitaField, AkitaVerifierSetup};

pub(crate) struct ExpandedPrefixSource<'a> {
    pub(crate) backend: &'a AkitaBackend,
    pub(crate) field_elements: usize,
}

impl ExpandedPrefixSource<'_> {
    pub(crate) fn generate(
        &self,
        descriptor: &AkitaSetupDescriptor,
        ids: &[SetupPrefixSlotId],
    ) -> Result<SetupPrefixVerifierRegistry<AkitaField>, OpeningsError> {
        let (resident, larger): (Vec<_>, Vec<_>) = ids.iter().cloned().partition(|id| {
            setup_prefix_slot_field_elements(id).is_ok_and(|len| len <= self.field_elements)
        });
        let mut prefixes = generate_prefixes(descriptor, &larger)?;
        if !resident.is_empty() {
            let generated = self
                .backend
                .export_setup_prefixes(&resident)
                .map_err(invalid_setup)?;
            for slot in generated.verifier_slots() {
                prefixes.insert(slot).map_err(invalid_setup)?;
            }
        }
        Ok(prefixes)
    }
}

pub(crate) fn generate_prefixes(
    descriptor: &AkitaSetupDescriptor,
    ids: &[SetupPrefixSlotId],
) -> Result<SetupPrefixVerifierRegistry<AkitaField>, OpeningsError> {
    let mut prefixes = SetupPrefixVerifierRegistry::new(descriptor.setup_seed.clone());
    if !ids.is_empty() {
        let generated =
            CpuBackend::<AkitaField, AkitaField>::export_setup_prefixes_from_seed(descriptor, ids)
                .map_err(invalid_setup)?;
        for slot in generated.verifier_slots() {
            prefixes.insert(slot).map_err(invalid_setup)?;
        }
    }
    Ok(prefixes)
}

/// [`AkitaVerifierResources::prepare`] for hosts that link the prover: setup-prefix
/// commitments the joint capacity requires and no setup stores are derived from
/// the public seed instead of rejecting the setups.
pub fn prepare_verifier_resources(
    setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
) -> Result<AkitaVerifierResources, OpeningsError> {
    AkitaVerifierResources::prepare_with_prefix_generator(setups, generate_prefixes)
}

#[cfg(test)]
#[path = "verifier_resources_tests.rs"]
mod tests;
