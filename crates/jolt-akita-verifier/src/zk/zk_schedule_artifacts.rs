use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex, PoisonError},
};

use akita_config::{
    policy_of, required_setup_prefix_slot_ids_for_schedule, CommitmentConfig,
    TrustedScheduleCatalog,
};
use akita_error::AkitaError;
use akita_params::{
    digest_descriptor_bytes, zk::AkitaZkConfig, FoldSchedule, OpeningClaimsLayout,
    ScheduleRowDigest,
};
use akita_schedules::policy_digest;
use akita_types::{sample_akita_setup_seed, SetupPrefixVerifierRegistry};
use akita_zk_common::{
    completion::{CompletionAux2, CompletionZ19, CompletionZ20},
    zk_schedule_manifest::{AkitaZkScheduleManifest, ZkTailManifestEntry},
    Q128Profile,
};
use jolt_openings::OpeningsError;

use crate::{
    adapters::deserialize_akita,
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16, JoltOneHotK256},
    AkitaField, AkitaScheduleArtifacts,
};

use super::config::{Zk, CHUNKING};
use super::tail::CompletionAux;

#[doc(hidden)]
pub const MANIFEST_FILE: &str = "jolt-fp128-zk-mode.akzm";
#[doc(hidden)]
pub const Z19_FILE: &str = "jolt-fp128-zk-completion-z19.aks";
#[doc(hidden)]
pub const Z20_FILE: &str = "jolt-fp128-zk-completion-z20.aks";
#[doc(hidden)]
pub const AUX2_FILE: &str = "jolt-fp128-zk-completion-aux2.aks";
#[doc(hidden)]
pub const PREFIXES_FILE: &str = "jolt-fp128-zk-setup-prefixes.akp";

/// Admitted catalogs and tail parameters for Akita ZK mode.
pub struct AkitaZkScheduleArtifacts {
    #[doc(hidden)]
    pub k16: TrustedScheduleCatalog<Zk<JoltOneHotK16>>,
    #[doc(hidden)]
    pub k256: TrustedScheduleCatalog<Zk<JoltOneHotK256>>,
    #[doc(hidden)]
    pub bounded: TrustedScheduleCatalog<Zk<JoltDenseBounded>>,
    #[doc(hidden)]
    pub full: TrustedScheduleCatalog<Zk<JoltDenseFull>>,
    #[doc(hidden)]
    pub z19: TrustedScheduleCatalog<CompletionZ19>,
    #[doc(hidden)]
    pub z20: TrustedScheduleCatalog<CompletionZ20>,
    #[doc(hidden)]
    pub aux: TrustedScheduleCatalog<CompletionAux>,
    prefixes: SetupPrefixVerifierRegistry<AkitaField>,
    manifest: AkitaZkScheduleManifest,
    /// The caller's configuration. Its cut level selects the opening row when
    /// the bundle holds rows for a shape at several cut levels.
    config: AkitaZkConfig,
    mode: CompletionMode,
    digest: [u8; 32],
}

/// How the completion proof accounts for the two public matrix evaluations.
/// This choice is independent of the opening root's setup prefix.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum CompletionMode {
    Direct,
    Offload,
}

impl CompletionMode {
    pub fn tail_directory(self, directory: &Path) -> PathBuf {
        match self {
            Self::Direct => directory.to_owned(),
            Self::Offload => directory.join("offload"),
        }
    }

    pub fn policy_binding(self, prefixes: &[u8]) -> [u8; 32] {
        let digests = [
            policy_digest(&policy_of::<Zk<JoltOneHotK16>>(CHUNKING)),
            policy_digest(&policy_of::<Zk<JoltOneHotK256>>(CHUNKING)),
            policy_digest(&policy_of::<Zk<JoltDenseBounded>>(CHUNKING)),
            policy_digest(&policy_of::<Zk<JoltDenseFull>>(CHUNKING)),
            policy_digest(&policy_of::<CompletionZ19>(CHUNKING)),
            policy_digest(&policy_of::<CompletionZ20>(CHUNKING)),
            match self {
                Self::Direct => policy_digest(&policy_of::<CompletionAux2>(CHUNKING)),
                Self::Offload => policy_digest(&policy_of::<CompletionAux>(CHUNKING)),
            },
        ];
        let mut bytes = b"jolt/akita-zk-catalog-policies/v2".to_vec();
        bytes.extend(digests.into_iter().flatten());
        bytes.extend(digest_descriptor_bytes(prefixes));
        digest_descriptor_bytes(&bytes)
    }
}

fn read(directory: &Path, file: &str) -> Result<Vec<u8>, OpeningsError> {
    let path = directory.join(file);
    fs::read(&path)
        .map_err(|error| OpeningsError::InvalidSetup(format!("{}: {error}", path.display())))
}

fn load<C: CommitmentConfig>(
    directory: &Path,
    file: &str,
) -> Result<TrustedScheduleCatalog<C>, OpeningsError> {
    TrustedScheduleCatalog::<C>::from_artifact_bytes(&read(directory, file)?, CHUNKING)
        .map_err(|error| OpeningsError::InvalidSetup(format!("{file}: {error}")))
}

/// AKZKMD03 has a single Z catalog slot, named completion_z31_digest in Akita.
pub fn z_catalog_digest(z19: [u8; 32], z20: [u8; 32]) -> [u8; 32] {
    digest_descriptor_bytes(&[z19, z20].concat())
}

fn admit<C: CommitmentConfig>(
    directory: &Path,
    file: &str,
    expected: Option<&[u8; 32]>,
) -> Result<TrustedScheduleCatalog<C>, OpeningsError> {
    let catalog = load::<C>(directory, file)?;
    if expected != Some(&catalog.catalog_digest()) {
        return Err(OpeningsError::InvalidSetup(format!(
            "{file}: catalog digest mismatch"
        )));
    }
    Ok(catalog)
}

impl AkitaZkScheduleArtifacts {
    pub fn from_default_directory(
        config: AkitaZkConfig,
        mode: CompletionMode,
    ) -> Result<Self, OpeningsError> {
        Self::from_directory(&Self::default_directory(), config, mode)
    }

    pub fn shared_from_default_directory(
        config: AkitaZkConfig,
        mode: CompletionMode,
    ) -> Result<Arc<Self>, OpeningsError> {
        Self::shared_from_directory(&Self::default_directory(), config, mode)
    }

    pub fn shared_from_directory(
        directory: &Path,
        config: AkitaZkConfig,
        mode: CompletionMode,
    ) -> Result<Arc<Self>, OpeningsError> {
        type Bundles =
            HashMap<(PathBuf, AkitaZkConfig, CompletionMode), Arc<AkitaZkScheduleArtifacts>>;
        static BUNDLES: LazyLock<Mutex<Bundles>> = LazyLock::new(|| Mutex::new(HashMap::new()));

        let directory = directory.canonicalize().map_err(|error| {
            OpeningsError::InvalidSetup(format!("{}: {error}", directory.display()))
        })?;
        let key = (directory, config, mode);
        if let Some(bundle) = BUNDLES
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(bundle));
        }
        let bundle = Arc::new(Self::from_directory(&key.0, config, mode)?);
        let mut bundles = BUNDLES.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(bundles.entry(key).or_insert(bundle)))
    }

    fn default_directory() -> PathBuf {
        std::env::var_os("JOLT_AKITA_SCHEDULE_DIR")
            .map_or_else(AkitaScheduleArtifacts::packaged_directory, PathBuf::from)
    }

    /// Load a schedule bundle generated for `config`'s response digits
    /// and residual ring dimension. `config`'s cut level must be one the
    /// bundle's opening catalogs hold; it may differ from the manifest's
    /// default cut level.
    pub fn from_directory(
        directory: &Path,
        config: AkitaZkConfig,
        mode: CompletionMode,
    ) -> Result<Self, OpeningsError> {
        let tail_dir = mode.tail_directory(directory);
        let bytes = read(&tail_dir, MANIFEST_FILE)?;
        let prefix_bytes = read(&tail_dir, PREFIXES_FILE)?;
        let seed = sample_akita_setup_seed();
        let manifest = AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
            &bytes,
            &seed,
            mode.policy_binding(&prefix_bytes),
            config,
        )
        .map_err(|error| OpeningsError::InvalidSetup(error.to_string()))?;
        let prefixes: SetupPrefixVerifierRegistry<AkitaField> =
            deserialize_akita(&prefix_bytes, &()).map_err(|error| {
                OpeningsError::InvalidSetup(format!("{PREFIXES_FILE}: {error}"))
            })?;
        if prefixes.setup_seed() != &seed {
            return Err(OpeningsError::InvalidSetup(
                "Akita ZK setup prefixes use a different seed".into(),
            ));
        }
        let mut openings = manifest.opening_catalogs.clone();
        let k16 = Self::opening(directory, &mut openings)?;
        let k256 = Self::opening(directory, &mut openings)?;
        let bounded = Self::opening(directory, &mut openings)?;
        let full = Self::opening(directory, &mut openings)?;
        if !openings.is_empty() {
            return Err(OpeningsError::InvalidSetup(
                "unexpected Akita ZK opening catalog".into(),
            ));
        }
        let cut_levels = k16
            .rows()
            .chain(k256.rows())
            .chain(bounded.rows())
            .chain(full.rows())
            .filter_map(|row| row.schedule().zk.map(|zk| zk.cut_level()))
            .collect::<BTreeSet<_>>();
        if !cut_levels.contains(&config.cut_level()) {
            return Err(OpeningsError::InvalidSetup(format!(
                "Akita ZK schedule bundle has no rows at cut level {}; it holds cut levels {cut_levels:?}",
                config.cut_level()
            )));
        }
        let z19 = load(directory, Z19_FILE)?;
        let z20 = load(directory, Z20_FILE)?;
        if z_catalog_digest(z19.catalog_digest(), z20.catalog_digest())
            != manifest.completion_z31_digest
        {
            return Err(OpeningsError::InvalidSetup(
                "Akita ZK response catalog digest mismatch".into(),
            ));
        }
        let expected = Some(&manifest.completion_aux2_digest);
        let aux = if mode == CompletionMode::Direct {
            // Preserve the direct manifest's transcript binding while using the shared PCS adapter.
            let direct = admit::<CompletionAux2>(&tail_dir, AUX2_FILE, expected)?;
            TrustedScheduleCatalog::<CompletionAux>::try_from_rows(
                direct
                    .rows()
                    .map(|row| (row.profiles().clone(), row.schedule().clone())),
                CHUNKING,
            )
            .map_err(|error| OpeningsError::InvalidSetup(error.to_string()))?
        } else {
            admit(&tail_dir, AUX2_FILE, expected)?
        };
        Ok(Self {
            k16,
            k256,
            bounded,
            full,
            z19,
            z20,
            aux,
            prefixes,
            manifest,
            config,
            mode,
            digest: digest_descriptor_bytes(&bytes),
        })
    }

    pub(super) fn prefixes_for(
        &self,
        schedule: &FoldSchedule,
        layout: &OpeningClaimsLayout,
    ) -> Result<SetupPrefixVerifierRegistry<AkitaField>, AkitaError> {
        let mut prefixes = SetupPrefixVerifierRegistry::new(self.prefixes.setup_seed().clone());
        for id in required_setup_prefix_slot_ids_for_schedule(schedule, layout)? {
            let slot = self.prefixes.get(&id).ok_or_else(|| {
                AkitaError::InvalidSetup("Akita ZK bundle lacks a required setup prefix".into())
            })?;
            prefixes.insert(slot.clone())?;
        }
        Ok(prefixes)
    }

    fn opening<C: CommitmentConfig>(
        directory: &Path,
        digests: &mut BTreeMap<String, [u8; 32]>,
    ) -> Result<TrustedScheduleCatalog<C>, OpeningsError> {
        let family = C::schedule_family_name();
        admit(
            directory,
            &format!("{family}.aks"),
            digests.remove(family).as_ref(),
        )
    }

    pub fn completion_mode(&self) -> CompletionMode {
        self.mode
    }

    pub fn manifest_digest(&self) -> [u8; 32] {
        self.digest
    }

    /// The caller's configuration, whose cut level selects opening rows.
    #[doc(hidden)]
    pub fn config(&self) -> AkitaZkConfig {
        self.config
    }

    /// The configuration the bundle was generated with; its cut level is the
    /// bundle's default.
    #[doc(hidden)]
    pub fn default_config(&self) -> AkitaZkConfig {
        self.manifest.zk_config
    }

    #[doc(hidden)]
    pub fn tail(
        &self,
        key: (ScheduleRowDigest, [u8; 32]),
    ) -> Result<&ZkTailManifestEntry, AkitaError> {
        let entries = &self.manifest.tails;
        entries
            .binary_search_by_key(&key, ZkTailManifestEntry::tail_key)
            .ok()
            .and_then(|index| entries.get(index))
            .ok_or_else(|| AkitaError::UnsupportedSchedule("missing Akita ZK tail row".into()))
    }

    #[doc(hidden)]
    pub fn tail_capacity(&self, row: ScheduleRowDigest) -> Option<usize> {
        self.tails_for_row(row)
            .map(|entry| entry.required_stream_len)
            .max()
    }

    #[doc(hidden)]
    pub fn completion_max_vars(&self, row: ScheduleRowDigest) -> Option<usize> {
        self.tails_for_row(row)
            .map(|entry| entry.nu_z.max(entry.nu_aux))
            .max()
    }

    pub(super) fn manifest_tails(&self) -> &[ZkTailManifestEntry] {
        &self.manifest.tails
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "packaged Whiteout schedule fixtures")]

    use super::*;
    use crate::zk::config::opening_row;
    use akita_params::ScheduleLookupKey;

    #[test]
    fn shared_bundles_separate_completion_modes_and_cuts() {
        let directory = AkitaScheduleArtifacts::packaged_directory();
        let load = |cut, mode| {
            let config = AkitaZkConfig::new(cut, 7, 256).unwrap();
            AkitaZkScheduleArtifacts::shared_from_directory(&directory, config, mode)
        };
        let direct = load(3, CompletionMode::Direct).unwrap();
        let offload = load(3, CompletionMode::Offload).unwrap();
        assert_ne!(direct.manifest_digest(), offload.manifest_digest());
        for (mode, bundle) in [
            (CompletionMode::Direct, direct),
            (CompletionMode::Offload, offload),
        ] {
            assert_eq!(bundle.completion_mode(), mode);
            assert!(Arc::ptr_eq(&bundle, &load(3, mode).unwrap()));
            let other = load(2, mode).unwrap();
            assert_eq!(other.config().cut_level(), 2);
            assert_eq!(other.manifest_digest(), bundle.manifest_digest());
            assert!(load(4, mode).is_err());
        }
    }

    #[test]
    fn direct_manifest_rejects_offload_policy_and_wrong_prefixes() {
        let directory = AkitaScheduleArtifacts::packaged_directory();
        let bytes = read(&directory, MANIFEST_FILE).unwrap();
        let prefixes = read(&directory, PREFIXES_FILE).unwrap();
        let offloaded = read(
            &CompletionMode::Offload.tail_directory(&directory),
            PREFIXES_FILE,
        )
        .unwrap();
        let config = AkitaZkConfig::new(3, 7, 256).unwrap();
        let admit = |mode: CompletionMode, slots: &[u8]| {
            AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
                &bytes,
                &sample_akita_setup_seed(),
                mode.policy_binding(slots),
                config,
            )
        };
        assert!(admit(CompletionMode::Direct, &prefixes).is_ok());
        assert!(admit(CompletionMode::Offload, &prefixes).is_err());
        assert!(admit(CompletionMode::Direct, &offloaded).is_err());
    }

    #[test]
    fn packaged_k256_rows_cover_both_cuts_from_log_t_14() {
        let config = AkitaZkConfig::new(3, 7, 256).unwrap();
        let bundle = AkitaZkScheduleArtifacts::shared_from_directory(
            &AkitaScheduleArtifacts::packaged_directory(),
            config,
            CompletionMode::Direct,
        )
        .unwrap();
        let mut traces = BTreeSet::new();
        for row in bundle.k256.rows() {
            let profiles = row.profiles();
            let key = ScheduleLookupKey {
                root_accumulated_setup_prefix_len: 0,
                final_group: profiles.final_group.group,
                precommitteds: profiles.precommitteds.clone(),
            };
            let log_t = key.final_group.num_vars() - 8;
            if !traces.insert(log_t) {
                continue;
            }
            for cut in [2, 3] {
                let selected =
                    opening_row(&bundle.k256, &key, AkitaZkConfig::new(cut, 7, 256).unwrap())
                        .unwrap();
                let schedule = selected.schedule();
                assert_eq!(
                    schedule.zk.unwrap().cut_level(),
                    if log_t < 14 { 2 } else { cut }
                );
                if log_t >= 22 {
                    assert!(schedule
                        .recursive_folds
                        .first()
                        .unwrap()
                        .params
                        .setup_prefix()
                        .is_some());
                }
            }
        }
        assert_eq!(traces, (8..=26).collect());
    }
}
