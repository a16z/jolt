use jolt_openings::OpeningsError;

use crate::adapters::invalid_setup;
use crate::schedule_registry::GroupedSchedulePlanner;
use crate::{AkitaScheme, AkitaSetupParams, AkitaVerifierSetup};

impl AkitaScheme {
    /// Build shape-specific public metadata without generating matrices or commitments.
    pub fn verifier_setup_from_params(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, OpeningsError> {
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
