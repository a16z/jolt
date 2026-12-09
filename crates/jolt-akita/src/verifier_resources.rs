use std::ops::Deref;

use akita_params::SetupPrefixSlotId;
use akita_pcs::CpuBackend;
use akita_types::{AkitaSetupDescriptor, SetupPrefixVerifierRegistry};
use jolt_akita_verifier::AkitaVerifierResources as VerifierResources;
use jolt_openings::OpeningsError;

use crate::adapters::invalid_setup;
use crate::{AkitaField, AkitaVerifierSetup, TrustedBytes};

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

/// Host provisioning of Akita verifier resources, including setup-prefix commitments.
#[derive(Clone)]
#[must_use = "setups attach to the prepared state only while it is alive"]
pub struct AkitaVerifierResources(VerifierResources);

impl AkitaVerifierResources {
    pub fn prepare(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
    ) -> Result<Self, OpeningsError> {
        VerifierResources::prepare_with_prefix_generator(setups, generate_prefixes).map(Self)
    }

    pub fn prepare_with_trusted_setup(
        setups: impl IntoIterator<Item = Result<AkitaVerifierSetup, OpeningsError>>,
        body: TrustedBytes,
    ) -> Result<Self, OpeningsError> {
        VerifierResources::prepare_with_trusted_setup(setups, body).map(Self)
    }
}

impl Deref for AkitaVerifierResources {
    type Target = VerifierResources;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

#[cfg(test)]
#[path = "verifier_resources_tests.rs"]
mod tests;
