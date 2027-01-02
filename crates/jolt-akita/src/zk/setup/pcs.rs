use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use akita_config::{
    required_setup_prefix_slot_ids_for_schedule, CommitmentConfig, TrustedScheduleCatalog,
};
use akita_params::{ScheduleLookupKey, SetupMode, SetupPrefixSlotId};
use akita_pcs::{AkitaCommitmentScheme, AkitaError, AkitaVerifier, CpuBackend};
use akita_prover::SetupPrefixProverRegistry;
use akita_schedules::ResolvedScheduleRow;

use crate::{
    adapters::{AkitaBackend, AkitaBackendHint, AkitaBackendProverSetup},
    AkitaField,
};

pub(in crate::zk) struct PreparedPcs<Cfg: CommitmentConfig> {
    pub(in crate::zk) catalog: TrustedScheduleCatalog<Cfg>,
    pub(in crate::zk) expanded: AkitaBackendProverSetup,
    pub(in crate::zk) verifier: Arc<AkitaVerifier<Cfg>>,
    prefix_ids: Vec<SetupPrefixSlotId>,
    prover: OnceLock<PreparedPcsProver>,
    prover_init: Mutex<()>,
}

pub(in crate::zk) struct PreparedPcsProver {
    pub(in crate::zk) backend: AkitaBackend,
    pub(in crate::zk) prefixes: SetupPrefixProverRegistry<AkitaField, AkitaBackendHint>,
}

impl<Cfg: CommitmentConfig<Field = AkitaField, ExtField = AkitaField>> PreparedPcs<Cfg> {
    pub(super) fn new(
        catalog: TrustedScheduleCatalog<Cfg>,
        key: &ScheduleLookupKey,
        row: &ResolvedScheduleRow,
        mut expanded: AkitaBackendProverSetup,
    ) -> Result<Self, AkitaError> {
        let scheme = AkitaCommitmentScheme::new(catalog.clone());
        let layout = key.opening_layout()?;
        let selection = row.selection();
        let prefix_ids = required_setup_prefix_slot_ids_for_schedule(row.schedule(), &layout)?;
        if prefix_ids
            .iter()
            .any(|id| expanded.prefix_slots.get(id).is_none())
        {
            let backend =
                CpuBackend::<AkitaField, AkitaField>::new(Arc::clone(&expanded.expanded))?;
            expanded.prefix_slots = backend.export_setup_prefixes(&prefix_ids)?;
        }
        let verifier = Arc::new(AkitaVerifier::for_selection(
            scheme.setup_verifier(&expanded)?,
            catalog.clone(),
            selection,
            None,
            SetupMode::Check,
        )?);
        Ok(Self {
            catalog,
            expanded,
            verifier,
            prefix_ids,
            prover: OnceLock::new(),
            prover_init: Mutex::new(()),
        })
    }

    pub(in crate::zk) fn prover(&self) -> Result<&PreparedPcsProver, AkitaError> {
        if let Some(prover) = self.prover.get() {
            return Ok(prover);
        }
        let _guard = self
            .prover_init
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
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

    pub(in crate::zk) fn trim_caches(&self) -> Result<(), AkitaError> {
        if let Some(prover) = self.prover.get() {
            let _ = prover.backend.trim_caches()?;
        }
        Ok(())
    }
}
