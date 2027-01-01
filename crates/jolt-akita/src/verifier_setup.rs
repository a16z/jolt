use jolt_akita_verifier::adapters::ShapeSetupError;
use jolt_openings::OpeningsError;

use crate::adapters::invalid_setup;
use crate::schedule_registry::GroupedSchedulePlanner;
use crate::verifier_resources::{generate_prefixes, ExpandedPrefixSource};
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
    pub fn verifier_setup_shape(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, OpeningsError> {
        Self::plan_verifier_shape(params).map_err(|error| match error {
            ShapeSetupError::Unsupported(error) | ShapeSetupError::Invalid(error) => error,
        })
    }

    /// Enumerate optional shapes. The configured prover must instead require
    /// its shape through [`Self::verifier_setup_shape`].
    pub fn candidate_verifier_setup(
        params: &AkitaSetupParams,
    ) -> Result<Option<AkitaVerifierSetup>, OpeningsError> {
        match Self::plan_verifier_shape(params) {
            Ok(setup) => Ok(Some(setup)),
            Err(ShapeSetupError::Unsupported(_)) => Ok(None),
            Err(ShapeSetupError::Invalid(error)) => Err(error),
        }
    }

    fn plan_verifier_shape(
        params: &AkitaSetupParams,
    ) -> Result<AkitaVerifierSetup, ShapeSetupError> {
        AkitaVerifierSetup::from_params_with(params, |base, dense| match &params.grouped_schedule {
            Some(request) => request.catalog_for_shape(
                dense,
                &params.schedule_artifacts.full_dense_catalog()?,
                &base,
                params.one_hot_k(),
                params.akita_chunk_profile(),
            ),
            None => Ok(base),
        })
    }
}

/// Preprocessing: one verifier setup that verifies every shape of `setups`.
/// Their one-hot catalogs merge into one, so the result stores a single catalog
/// and key load prepares a single backend key; its own fields describe the
/// largest shape, and it stores the setup-prefix commitments every shape needs,
/// committing to those no input stores from `expanded` where it holds them.
/// All of `setups` must share their dense catalog and one-hot family.
pub(crate) fn merge_verifier_setups(
    setups: &[AkitaVerifierSetup],
    expanded: Option<ExpandedPrefixSource<'_>>,
) -> Result<AkitaVerifierSetup, OpeningsError> {
    let first = setups
        .first()
        .ok_or_else(|| invalid_setup("no verifier setups to merge"))?;
    let mut catalogs = Vec::new();
    let mut known = Vec::new();
    for setup in setups {
        catalogs.extend(setup.one_hot_artifact()?);
        known.extend(setup.setup_prefixes());
    }
    if (!catalogs.is_empty() && catalogs.len() != setups.len())
        || setups.iter().any(|setup| {
            setup.one_hot_k != first.one_hot_k
                || setup.akita_chunk_profile() != first.akita_chunk_profile()
                || setup.schedule_artifacts.dense() != first.schedule_artifacts.dense()
        })
    {
        return Err(invalid_setup(
            "merged verifier setups must share their dense catalog and one-hot family",
        ));
    }
    let shapes = setups
        .iter()
        .flat_map(|setup| {
            std::iter::once(setup.shape()).chain(setup.admitted_shapes.iter().copied())
        })
        .collect();
    let mut merged = first.clone();
    merged.set_admitted_shapes(shapes)?;
    if !catalogs.is_empty() {
        let union = crate::schedule_registry::union_one_hot_catalogs(
            first.one_hot_k,
            first.akita_chunk_profile(),
            &catalogs,
        )
        .map_err(invalid_setup)?;
        merged.schedule_artifacts = first.schedule_artifacts.with_one_hot(union).into();
    }
    merged.store_setup_prefixes(&known, |descriptor, missing| match &expanded {
        Some(source) => source.generate(descriptor, missing),
        None => generate_prefixes(descriptor, missing),
    })?;
    Ok(merged)
}
