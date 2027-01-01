use akita_error::AkitaError;
use akita_params::PolynomialGroupLayout;
use akita_schedules::ValidatedScheduleCatalog;
use jolt_openings::OpeningsError;

use crate::adapters::{
    invalid_setup, validate_one_hot_k, AkitaSetupFlavor, AkitaVerifierScheduleArtifacts,
    BackendVerifierCache,
};
use crate::one_hot_family::OneHotFamily;
use crate::{AkitaChunkProfile, AkitaSetupParams, AkitaVerifierSetup};

/// Only a capability gap can exclude a candidate from a universal key.
#[derive(Debug)]
pub enum ShapeSetupError {
    Unsupported(OpeningsError),
    Invalid(OpeningsError),
}

impl From<OpeningsError> for ShapeSetupError {
    fn from(error: OpeningsError) -> Self {
        Self::Invalid(error)
    }
}

impl From<AkitaError> for ShapeSetupError {
    fn from(error: AkitaError) -> Self {
        Self::Invalid(invalid_setup(error))
    }
}

impl AkitaVerifierSetup {
    /// Build shape-specific public metadata without generating matrices or commitments.
    #[doc(hidden)]
    pub fn from_params_with(
        params: &AkitaSetupParams,
        plan: impl FnOnce(
            ValidatedScheduleCatalog,
            &ValidatedScheduleCatalog,
        ) -> Result<ValidatedScheduleCatalog, ShapeSetupError>,
    ) -> Result<AkitaVerifierSetup, ShapeSetupError> {
        if params.max_num_polys_per_commitment_group == 0
            || params.max_num_polys_per_commitment_group > params.max_total_batch_polys
        {
            return Err(
                invalid_setup("verifier group width must fit its nonzero batch capacity").into(),
            );
        }
        if params.flavor == AkitaSetupFlavor::Dense
            && params.akita_chunk_profile != AkitaChunkProfile::default()
        {
            return Err(OpeningsError::InvalidSetup(
                "dense-only Akita setup cannot select one-hot witness chunking".to_owned(),
            )
            .into());
        }
        if params.grouped_schedule.as_ref().is_some_and(|request| {
            request.final_group()
                != PolynomialGroupLayout::new(
                    params.max_num_vars,
                    params.max_num_polys_per_commitment_group,
                )
        }) {
            return Err(OpeningsError::InvalidSetup(
                "the grouped schedule request final shape must equal setup shape".to_owned(),
            )
            .into());
        }
        if params.flavor != AkitaSetupFlavor::Dense {
            OneHotFamily::from_parts(params.one_hot_k, params.akita_chunk_profile)?
                .validate_num_vars(
                    params.max_num_vars,
                    params.max_num_polys_per_commitment_group,
                )
                .map_err(|error| ShapeSetupError::Unsupported(invalid_setup(error)))?;
        }
        let _ = validate_one_hot_k(params.one_hot_k).map_err(invalid_setup)?;
        let artifacts = &params.schedule_artifacts;
        let dense_catalog = artifacts.dense_catalog()?;
        let dense_schedule_artifact = || dense_catalog.to_artifact_bytes();
        let one_hot_schedule_artifact = || {
            let base = artifacts
                .one_hot_catalog_for_profile(params.one_hot_k, params.akita_chunk_profile)?;
            let catalog = plan(base, &dense_catalog)?;
            catalog.to_artifact_bytes().map_err(ShapeSetupError::from)
        };
        let profile = params.akita_chunk_profile;
        let schedule_artifacts = match params.flavor {
            AkitaSetupFlavor::Both => AkitaVerifierScheduleArtifacts::Both {
                dense_profile: artifacts.dense_profile(),
                profile,
                dense: dense_schedule_artifact()?.into(),
                one_hot: one_hot_schedule_artifact()?.into(),
            },
            AkitaSetupFlavor::OneHot => AkitaVerifierScheduleArtifacts::OneHot {
                profile,
                one_hot: one_hot_schedule_artifact()?.into(),
            },
            AkitaSetupFlavor::Dense => AkitaVerifierScheduleArtifacts::Dense {
                dense_profile: artifacts.dense_profile(),
                dense: dense_schedule_artifact()?.into(),
            },
        };
        Ok(AkitaVerifierSetup {
            max_num_vars: params.max_num_vars,
            max_num_polys_per_commitment_group: params.max_num_polys_per_commitment_group,
            max_total_batch_polys: params.max_total_batch_polys,
            default_layout_digest: params.default_layout_digest,
            one_hot_k: params.one_hot_k,
            schedule_artifacts: schedule_artifacts.into(),
            prepared: None,
            setup_prefixes: None,
            admitted_shapes: Vec::new(),
            backend_cache: BackendVerifierCache::default(),
        })
    }
}
