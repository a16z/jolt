use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, LazyLock, Mutex},
};

use akita_config::{policy_of, CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{digest_descriptor_bytes, whiteout::WhiteoutConfig, ScheduleRowDigest};
use akita_pcs::AkitaError;
use akita_schedules::policy_digest;
use akita_types::sample_akita_setup_seed;
use akita_whiteout::{
    completion::{CompletionAux2, CompletionZ31},
    zk_schedule_manifest::{AkitaZkScheduleManifest, ZkTailManifestEntry},
};
use jolt_openings::OpeningsError;

use crate::{
    configs::{JoltDenseBounded, JoltDenseFull, JoltOneHotK16Direct, JoltOneHotK256Direct},
    AkitaScheduleArtifacts,
};

use super::setup::{Zk, CHUNKING};

pub(super) const MANIFEST_FILE: &str = "jolt-fp128-zk-mode.akzm";
pub(super) const Z31_FILE: &str = "jolt-fp128-zk-completion-z31.aks";
pub(super) const AUX2_FILE: &str = "jolt-fp128-zk-completion-aux2.aks";

/// Admitted catalogs and tail parameters for Akita ZK mode.
pub struct AkitaZkScheduleArtifacts {
    pub(super) k16: TrustedScheduleCatalog<Zk<JoltOneHotK16Direct>>,
    pub(super) k256: TrustedScheduleCatalog<Zk<JoltOneHotK256Direct>>,
    pub(super) bounded: TrustedScheduleCatalog<Zk<JoltDenseBounded>>,
    pub(super) full: TrustedScheduleCatalog<Zk<JoltDenseFull>>,
    pub(super) z: TrustedScheduleCatalog<CompletionZ31>,
    pub(super) aux: TrustedScheduleCatalog<CompletionAux2>,
    manifest: AkitaZkScheduleManifest,
    digest: [u8; 32],
}

pub(super) fn policy_binding() -> [u8; 32] {
    let digests = [
        policy_digest(&policy_of::<Zk<JoltOneHotK16Direct>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltOneHotK256Direct>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltDenseBounded>>(CHUNKING)),
        policy_digest(&policy_of::<Zk<JoltDenseFull>>(CHUNKING)),
        policy_digest(&policy_of::<CompletionZ31>(CHUNKING)),
        policy_digest(&policy_of::<CompletionAux2>(CHUNKING)),
    ];
    let mut bytes = b"jolt/akita-zk-catalog-policies/v1".to_vec();
    bytes.extend(digests.into_iter().flatten());
    digest_descriptor_bytes(&bytes)
}

fn read(directory: &Path, file: &str) -> Result<Vec<u8>, OpeningsError> {
    let path = directory.join(file);
    fs::read(&path)
        .map_err(|error| OpeningsError::InvalidSetup(format!("{}: {error}", path.display())))
}

fn admit<C: CommitmentConfig>(
    directory: &Path,
    file: &str,
    expected: Option<&[u8; 32]>,
) -> Result<TrustedScheduleCatalog<C>, OpeningsError> {
    let catalog =
        TrustedScheduleCatalog::<C>::from_artifact_bytes(&read(directory, file)?, CHUNKING)
            .map_err(|error| OpeningsError::InvalidSetup(format!("{file}: {error}")))?;
    if expected != Some(&catalog.catalog_digest()) {
        return Err(OpeningsError::InvalidSetup(format!(
            "{file}: catalog digest mismatch"
        )));
    }
    Ok(catalog)
}

impl AkitaZkScheduleArtifacts {
    pub fn from_default_directory(config: WhiteoutConfig) -> Result<Self, OpeningsError> {
        Self::from_directory(&Self::default_directory(), config)
    }

    pub fn shared_from_default_directory(
        config: WhiteoutConfig,
    ) -> Result<Arc<Self>, OpeningsError> {
        Self::shared_from_directory(&Self::default_directory(), config)
    }

    pub fn shared_from_directory(
        directory: &Path,
        config: WhiteoutConfig,
    ) -> Result<Arc<Self>, OpeningsError> {
        type Bundles = HashMap<(PathBuf, WhiteoutConfig), Arc<AkitaZkScheduleArtifacts>>;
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

    pub fn from_directory(directory: &Path, config: WhiteoutConfig) -> Result<Self, OpeningsError> {
        let bytes = read(directory, MANIFEST_FILE)?;
        let manifest = AkitaZkScheduleManifest::from_artifact_bytes(
            &bytes,
            &sample_akita_setup_seed(),
            policy_binding(),
            config,
        )
        .map_err(|error| OpeningsError::InvalidSetup(error.to_string()))?;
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
        let z = admit(directory, Z31_FILE, Some(&manifest.completion_z31_digest))?;
        let aux = admit(directory, AUX2_FILE, Some(&manifest.completion_aux2_digest))?;
        Ok(Self {
            k16,
            k256,
            bounded,
            full,
            z,
            aux,
            manifest,
            digest: digest_descriptor_bytes(&bytes),
        })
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

    pub(super) fn config(&self) -> WhiteoutConfig {
        self.manifest.zk_config
    }

    pub(super) fn tail(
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

    pub(super) fn matrix_len(&self, row: ScheduleRowDigest) -> Option<usize> {
        let entries = &self.manifest.tails;
        let start = entries.partition_point(|entry| entry.opening_row_digest < row);
        entries
            .get(start..)?
            .iter()
            .take_while(|entry| entry.opening_row_digest == row)
            .map(|entry| entry.required_stream_len)
            .max()
    }
}
