use jolt_openings::OpeningsError;

use crate::adapters::invalid_setup;
use crate::schedule_registry::GroupedSchedulePlanner;
use crate::verifier_resources::generate_prefixes;
use crate::{AkitaScheme, AkitaSetupParams, AkitaVerifierSetup};

impl AkitaScheme {
    /// Build shape-specific public metadata and the setup-prefix commitments its
    /// catalogs require, without generating the public matrix.
    pub fn verifier_setup_from_params(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, OpeningsError> {
        let mut setup = Self::verifier_setup_shape(params)?;
        setup.store_setup_prefixes(&[], generate_prefixes)?;
        Ok(setup)
    }

    /// [`Self::verifier_setup_from_params`] before its setup-prefix commitments
    /// are stored.
    pub(crate) fn verifier_setup_shape(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, OpeningsError> {
        let _span = tracing::info_span!("akita_catalog_setup").entered();
        AkitaVerifierSetup::from_params_with(params, |base, dense| match &params.grouped_schedule {
            Some(request) => request
                .extend_catalog(
                    dense,
                    &params
                        .schedule_artifacts
                        .full_dense_catalog()
                        .map_err(invalid_setup)?,
                    &base,
                    params.one_hot_k(),
                    params.akita_chunk_profile(),
                )
                .map_err(invalid_setup),
            None => Ok(base),
        })
    }
}
