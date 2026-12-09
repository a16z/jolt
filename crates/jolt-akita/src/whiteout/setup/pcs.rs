use std::sync::{Arc, Mutex, OnceLock};

use akita_config::{
    required_setup_prefix_slot_ids_for_schedule, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{FoldSchedule, ScheduleLookupKey, SetupPrefixSlotId};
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
    prefix_ids: Vec<SetupPrefixSlotId>,
    prover: OnceLock<PreparedPcsProver>,
    prover_init: Mutex<()>,
}

pub(in crate::whiteout) struct PreparedPcsProver {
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
        let prefix_ids = required_setup_prefix_slot_ids_for_schedule(schedule, &layout)?;
        Ok(Self {
            catalog,
            expanded,
            verifier,
            prefix_ids,
            prover: OnceLock::new(),
            prover_init: Mutex::new(()),
        })
    }

    pub(in crate::whiteout) fn prover(&self) -> Result<&PreparedPcsProver, AkitaError> {
        if let Some(prover) = self.prover.get() {
            return Ok(prover);
        }
        let _guard = self.prover_init.lock().map_err(|_| {
            AkitaError::Internal("Akita PCS prover initialization lock is poisoned".into())
        })?;
        if let Some(prover) = self.prover.get() {
            return Ok(prover);
        }
        let backend = CpuBackend::new(Arc::clone(&self.expanded.expanded))?;
        let prefixes =
            backend.import_setup_prefixes(&self.expanded.prefix_slots, &self.prefix_ids)?;
        Ok(self
            .prover
            .get_or_init(|| PreparedPcsProver { backend, prefixes }))
    }

    pub(in crate::whiteout) fn trim_caches(&self) -> Result<(), AkitaError> {
        if let Some(prover) = self.prover.get() {
            let _ = prover.backend.trim_caches()?;
        }
        Ok(())
    }
}
