use std::sync::Arc;

use akita_config::{
    required_setup_prefix_slot_ids_for_schedule, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{FoldSchedule, ScheduleLookupKey};
use akita_pcs::{AkitaCommitmentScheme, AkitaError, AkitaVerifier, CpuBackend};
use akita_prover::SetupPrefixProverRegistry;

use crate::{
    adapters::{AkitaBackend, AkitaBackendHint, AkitaBackendProverSetup},
    AkitaField,
};

pub(in crate::whiteout) struct PreparedPcs<Cfg: CommitmentConfig> {
    pub(in crate::whiteout) catalog: TrustedScheduleCatalog<Cfg>,
    pub(in crate::whiteout) expanded: AkitaBackendProverSetup,
    pub(in crate::whiteout) verifier: Arc<AkitaVerifier<Cfg>>,
    pub(in crate::whiteout) backend: AkitaBackend,
    pub(in crate::whiteout) prefixes: SetupPrefixProverRegistry<AkitaField, AkitaBackendHint>,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PreparedPcs<Cfg> {
    pub(super) fn new(
        catalog: TrustedScheduleCatalog<Cfg>,
        key: &ScheduleLookupKey,
        schedule: &FoldSchedule,
        expanded: AkitaBackendProverSetup,
    ) -> Result<Self, AkitaError> {
        let scheme = AkitaCommitmentScheme::new(catalog.clone());
        let layout = key.opening_layout()?;
        let verifier = Arc::new(scheme.verifier(scheme.setup_verifier(&expanded)?)?);
        let backend = CpuBackend::new(Arc::clone(&expanded.expanded))?;
        let prefix_ids = required_setup_prefix_slot_ids_for_schedule(schedule, &layout)?;
        let prefixes = backend.import_setup_prefixes(&expanded.prefix_slots, &prefix_ids)?;
        Ok(Self {
            catalog,
            expanded,
            verifier,
            backend,
            prefixes,
        })
    }
}
