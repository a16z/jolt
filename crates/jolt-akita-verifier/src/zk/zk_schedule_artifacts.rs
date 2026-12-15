use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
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
    completion::{CompletionAux2, CompletionZ26, CompletionZ27},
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
pub const Z26_FILE: &str = "jolt-fp128-zk-completion-z26.aks";
pub const Z27_FILE: &str = "jolt-fp128-zk-completion-z27.aks";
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
    pub z26: TrustedScheduleCatalog<CompletionZ26>,
    pub z27: TrustedScheduleCatalog<CompletionZ27>,
    #[doc(hidden)]
    pub aux: TrustedScheduleCatalog<CompletionAux>,
    prefixes: SetupPrefixVerifierRegistry<AkitaField>,
    manifest: AkitaZkScheduleManifest,
    /// The caller's configuration. Its cut level selects the opening row when
    /// the bundle holds rows for a shape at several cut levels.
    config: AkitaZkConfig,
    digest: [u8; 32],
}

#[doc(hidden)]
pub static OFFLOAD_TAIL: LazyLock<bool> =
    LazyLock::new(|| std::env::var("JOLT_ZK_OFFLOAD_TAIL").as_deref() == Ok("1"));

pub fn tail_directory(directory: &Path) -> PathBuf {
    if *OFFLOAD_TAIL {
        directory.join("offload")
    } else {
        directory.to_owned()
    }
}

pub fn policy_binding(prefixes: &[u8]) -> [u8; 32] {
    let digests = [
        policy_digest(&policy_of::<Zk<JoltOneHotK16>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltOneHotK256>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltDenseBounded>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltDenseFull>>(CHUNKING)),
        policy_digest(&policy_of::<CompletionZ26>(CHUNKING)),
        policy_digest(&policy_of::<CompletionZ27>(CHUNKING)),
        if !*OFFLOAD_TAIL {
            policy_digest(&policy_of::<CompletionAux2>(CHUNKING))
        } else {
            policy_digest(&policy_of::<CompletionAux>(CHUNKING))
        },
    ];
    let mut bytes = b"jolt/akita-zk-catalog-policies/v2".to_vec();
    bytes.extend(digests.into_iter().flatten());
    bytes.extend(digest_descriptor_bytes(prefixes));
    digest_descriptor_bytes(&bytes)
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

/// AKZKMD02 has a single Z catalog slot, named completion_z31_digest in Akita.
pub fn z_catalog_digest(z26: [u8; 32], z27: [u8; 32]) -> [u8; 32] {
    digest_descriptor_bytes(&[z26, z27].concat())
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
    pub fn from_default_directory(config: AkitaZkConfig) -> Result<Self, OpeningsError> {
        Self::from_directory(&Self::default_directory(), config)
    }

    pub fn shared_from_default_directory(
        config: AkitaZkConfig,
    ) -> Result<Arc<Self>, OpeningsError> {
        Self::shared_from_directory(&Self::default_directory(), config)
    }

    pub fn shared_from_directory(
        directory: &Path,
        config: AkitaZkConfig,
    ) -> Result<Arc<Self>, OpeningsError> {
        type Bundles = HashMap<(PathBuf, AkitaZkConfig), Arc<AkitaZkScheduleArtifacts>>;
        static BUNDLES: LazyLock<Mutex<Bundles>> = LazyLock::new(|| Mutex::new(HashMap::new()));

        let directory = directory.canonicalize().map_err(|error| {
            OpeningsError::InvalidSetup(format!("{}: {error}", directory.display()))
        })?;
        let key = (directory, config);
        if let Some(bundle) = BUNDLES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&key)
        {
            return Ok(Arc::clone(bundle));
        }
        let bundle = Arc::new(Self::from_directory(&key.0, config)?);
        let mut bundles = BUNDLES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Ok(Arc::clone(bundles.entry(key).or_insert(bundle)))
    }

    fn default_directory() -> PathBuf {
        std::env::var_os("JOLT_AKITA_SCHEDULE_DIR")
            .map_or_else(AkitaScheduleArtifacts::packaged_directory, PathBuf::from)
    }

    /// Load a schedule bundle generated for `config`'s response digits, `α`
    /// and residual ring dimension. `config`'s cut level must be one the
    /// bundle's opening catalogs hold; it may differ from the manifest's
    /// default cut level.
    pub fn from_directory(directory: &Path, config: AkitaZkConfig) -> Result<Self, OpeningsError> {
        let tail_dir = tail_directory(directory);
        let bytes = read(&tail_dir, MANIFEST_FILE)?;
        let prefix_bytes = read(&tail_dir, PREFIXES_FILE)?;
        let seed = sample_akita_setup_seed();
        let manifest = AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
            &bytes,
            &seed,
            policy_binding(&prefix_bytes),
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
            .collect::<std::collections::BTreeSet<_>>();
        if !cut_levels.contains(&config.cut_level()) {
            return Err(OpeningsError::InvalidSetup(format!(
                "Akita ZK schedule bundle has no rows at cut level {}; it holds cut levels {cut_levels:?}",
                config.cut_level()
            )));
        }
        let z26 = load(directory, Z26_FILE)?;
        let z27 = load(directory, Z27_FILE)?;
        if z_catalog_digest(z26.catalog_digest(), z27.catalog_digest())
            != manifest.completion_z31_digest
        {
            return Err(OpeningsError::InvalidSetup(
                "Akita ZK response catalog digest mismatch".into(),
            ));
        }
        let expected = Some(&manifest.completion_aux2_digest);
        let aux = if !*OFFLOAD_TAIL {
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
            z26,
            z27,
            aux,
            prefixes,
            manifest,
            config,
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
