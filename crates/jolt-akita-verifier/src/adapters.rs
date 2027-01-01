use std::{
    borrow::Cow,
    fmt::{Debug, Formatter, Result as FmtResult},
    io::Cursor,
    sync::{Arc, OnceLock},
};

use akita_config::proof_optimized::fp128::Field;
use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_error::AkitaError;
use akita_params::{OpeningScheduleSelection, ScheduleRowDigest, SetupMode};
use akita_schedules::ValidatedScheduleCatalog;
use akita_serialization::{AkitaDeserialize, AkitaSerialize};
use akita_types::setup_claims::SetupPolynomialId;
use akita_types::{
    AkitaVerifierSetup as BackendVerifierSetup, Commitment as AkitaBackendRingCommitment,
    CommittedGroup as AkitaBackendCommittedGroup, SetupPrefixVerifierRegistry,
};
use akita_verifier::AkitaVerifier;
use jolt_openings::{GroupCommitmentMetadata, GroupSetupMetadata, OpeningsError};
use jolt_transcript::{BytesMsg, Encoding};
use serde::{Deserialize, Serialize};

use crate::configs::{AkitaChunkProfile, JoltDenseBounded};
use crate::one_hot_family::{
    with_one_hot_family, AkitaOneHotBackendVerifier, AkitaOneHotCatalog, OneHotFamily,
    AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256,
};
use crate::pool::with_backend_pool;
use crate::prepared::{PreparedBytes, PreparedVerifier};
use crate::schedule_artifacts::AkitaScheduleArtifacts;
use crate::schedule_registry::GroupedScheduleParams;
use crate::verifier_resources::PREPARED_VERIFIER_RESOURCES;

pub use crate::verifier_setup::ShapeSetupError;

pub type AkitaField = Field;
pub type AkitaConfig = JoltDenseBounded;
pub type AkitaDenseCatalog = TrustedScheduleCatalog<AkitaConfig>;
pub type AkitaBackendCommitment = AkitaBackendCommittedGroup<AkitaField>;
pub type AkitaBackendCommitmentPayload = AkitaBackendRingCommitment<AkitaField>;
pub type AkitaBackendVerifierSetup = BackendVerifierSetup<AkitaField>;
pub type AkitaSetupPrefixes = SetupPrefixVerifierRegistry<AkitaField>;
pub type AkitaLayoutDigest = [u8; 32];
pub const SCHEDULE_SELECTION_BYTES: usize = 32;

/// Regenerable recipe for constructing an Akita setup.
///
/// Its bincode representation is tied to the implementation version. The
/// multi-chunk profile and expanded [`AkitaScheduleArtifacts`] make older
/// serialized recipes incompatible; discard those caches and rerun preprocessing
/// with the current code and compatible catalogs. Serde defaults do not provide
/// bincode backward compatibility. [`AkitaVerifierSetup`] is also incompatible
/// with its legacy encoding; see the crate-level wire-compatibility notes.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaSetupParams {
    #[doc(hidden)]
    pub max_num_vars: usize,
    #[doc(hidden)]
    pub max_num_polys_per_commitment_group: usize,
    /// Capacity of the complete ordered group batch. This is passed to
    /// Akita's setup constructor; commitment entry points still enforce the
    /// separate group-local limit above.
    #[doc(hidden)]
    pub max_total_batch_polys: usize,
    #[doc(hidden)]
    pub default_layout_digest: AkitaLayoutDigest,
    #[doc(hidden)]
    pub one_hot_k: usize,
    #[doc(hidden)]
    pub akita_chunk_profile: AkitaChunkProfile,
    #[doc(hidden)]
    pub flavor: AkitaSetupFlavor,
    /// Recipe for the dynamic grouped rows accepted by this setup.
    ///
    /// Replaying serialized setup parameters intentionally reruns schedule
    /// planning. Verifier transport serializes [`AkitaVerifierSetup`]
    /// instead, which contains the finalized catalog and never replans.
    #[serde(default, rename = "advice_schedule")]
    #[doc(hidden)]
    pub grouped_schedule: Option<GroupedScheduleParams>,
    #[doc(hidden)]
    pub schedule_artifacts: Arc<AkitaScheduleArtifacts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AkitaSetupFlavor {
    Both,
    OneHot,
    Dense,
}

impl AkitaSetupParams {
    pub fn new(
        max_num_vars: usize,
        max_num_polys_per_commitment_group: usize,
        default_layout_digest: AkitaLayoutDigest,
        schedule_artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Self {
        Self {
            max_num_vars,
            max_num_polys_per_commitment_group,
            max_total_batch_polys: max_num_polys_per_commitment_group,
            default_layout_digest,
            one_hot_k: AKITA_ONE_HOT_K256,
            akita_chunk_profile: AkitaChunkProfile::new(1, 0),
            flavor: AkitaSetupFlavor::Both,
            grouped_schedule: None,
            schedule_artifacts,
        }
    }

    /// Setup parameters for a commitment object that only ever commits and
    /// opens through the one-hot flavor (the native `OneHotTrace` group): skips
    /// building the dense-flavor backend setup of the same shape.
    pub fn one_hot_only(
        max_num_vars: usize,
        max_num_polys_per_commitment_group: usize,
        default_layout_digest: AkitaLayoutDigest,
        one_hot_k: usize,
        schedule_artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Self {
        Self {
            max_num_vars,
            max_num_polys_per_commitment_group,
            max_total_batch_polys: max_num_polys_per_commitment_group,
            default_layout_digest,
            one_hot_k,
            akita_chunk_profile: AkitaChunkProfile::new(1, 0),
            flavor: AkitaSetupFlavor::OneHot,
            grouped_schedule: None,
            schedule_artifacts,
        }
    }

    /// Shape-exact one-hot final setup that can discharge a heterogeneous
    /// opening containing independently committed prefix groups.
    pub fn one_hot_only_grouped(
        max_num_vars: usize,
        max_num_polys_per_commitment_group: usize,
        max_total_batch_polys: usize,
        default_layout_digest: AkitaLayoutDigest,
        one_hot_k: usize,
        grouped_schedule: Option<GroupedScheduleParams>,
        schedule_artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Self {
        Self {
            max_num_vars,
            max_num_polys_per_commitment_group,
            max_total_batch_polys,
            default_layout_digest,
            one_hot_k,
            akita_chunk_profile: AkitaChunkProfile::new(1, 0),
            flavor: AkitaSetupFlavor::OneHot,
            grouped_schedule,
            schedule_artifacts,
        }
    }

    /// Setup parameters for objects that use only the dense flavor, omitting
    /// the one-hot backend setup.
    pub fn dense_only(
        max_num_vars: usize,
        max_num_polys_per_commitment_group: usize,
        default_layout_digest: AkitaLayoutDigest,
        schedule_artifacts: Arc<AkitaScheduleArtifacts>,
    ) -> Self {
        Self {
            max_num_vars,
            max_num_polys_per_commitment_group,
            max_total_batch_polys: max_num_polys_per_commitment_group,
            default_layout_digest,
            one_hot_k: AKITA_ONE_HOT_K256,
            akita_chunk_profile: AkitaChunkProfile::new(1, 0),
            flavor: AkitaSetupFlavor::Dense,
            grouped_schedule: None,
            schedule_artifacts,
        }
    }

    pub fn one_hot_k(&self) -> usize {
        self.one_hot_k
    }

    /// Selects the one-hot trace chunking policy, including runtime geometry.
    /// Constructors default to one chunk with no chunked folds.
    pub fn with_akita_chunk_profile(mut self, profile: AkitaChunkProfile) -> Self {
        self.akita_chunk_profile = profile;
        self
    }

    pub fn akita_chunk_profile(&self) -> AkitaChunkProfile {
        self.akita_chunk_profile
    }

    pub fn max_total_batch_polys(&self) -> usize {
        self.max_total_batch_polys
    }
}

/// The one-hot trace group shape a verifier setup's transcript binding and
/// statement checks are fixed to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[doc(hidden)]
pub struct AkitaSetupShape {
    pub(crate) max_num_vars: usize,
    pub(crate) max_num_polys_per_commitment_group: usize,
    pub(crate) default_layout_digest: AkitaLayoutDigest,
    pub(crate) max_total_batch_polys: usize,
}

/// Public setup for one or more trace shapes. Call [`Self::prepare`] after
/// transport, before verification. Each shape shares the catalog and backend.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaVerifierSetup {
    #[doc(hidden)]
    pub max_num_vars: usize,
    #[doc(hidden)]
    pub max_num_polys_per_commitment_group: usize,
    #[doc(hidden)]
    pub max_total_batch_polys: usize,
    #[doc(hidden)]
    pub default_layout_digest: AkitaLayoutDigest,
    #[doc(hidden)]
    pub one_hot_k: usize,
    #[doc(hidden)]
    pub schedule_artifacts: Arc<AkitaVerifierScheduleArtifacts>,
    /// Trusted host state for the single schedule row used by a guest.
    #[serde(default)]
    pub(crate) prepared: Option<Arc<PreparedVerifier>>,
    /// Commitments to the seed-derived setup prefixes that rows within this
    /// setup's capacity fold into; `None` when no row needs one. Computing them
    /// takes the prover's commitment code, so `jolt-akita` stores them when it
    /// builds the setup and the verifier takes them from this record as trusted
    /// setup constants, checking only their seed, slot ids and shapes.
    #[serde(with = "setup_prefix_bytes")]
    pub(crate) setup_prefixes: Option<AkitaSetupPrefixes>,
    /// Includes the primary shape. An empty list denotes a single-shape key.
    #[doc(hidden)]
    pub admitted_shapes: Vec<AkitaSetupShape>,
    #[serde(skip)]
    #[doc(hidden)]
    pub backend_cache: BackendVerifierCache,
}

/// The registry's uncompressed Akita encoding as an optional byte string.
mod setup_prefix_bytes {
    use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress};
    use serde::de::Error as _;
    use serde::ser::Error as _;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};
    use serde_bytes::{ByteBuf, Bytes};

    use super::AkitaSetupPrefixes;

    #[expect(
        clippy::ref_option,
        reason = "serde's `with` passes the field by reference"
    )]
    pub(super) fn serialize<S: Serializer>(
        prefixes: &Option<AkitaSetupPrefixes>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let bytes = prefixes
            .as_ref()
            .map(|prefixes| {
                let mut bytes = Vec::with_capacity(prefixes.serialized_size(Compress::No));
                prefixes
                    .serialize_uncompressed(&mut bytes)
                    .map(|()| bytes)
                    .map_err(S::Error::custom)
            })
            .transpose()?;
        bytes.as_deref().map(Bytes::new).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<AkitaSetupPrefixes>, D::Error> {
        Option::<ByteBuf>::deserialize(deserializer)?
            .map(|bytes| {
                AkitaSetupPrefixes::deserialize_uncompressed_exact(&bytes, &())
                    .map_err(D::Error::custom)
            })
            .transpose()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum AkitaVerifierScheduleArtifacts {
    Dense {
        dense_profile: AkitaChunkProfile,
        dense: PreparedBytes,
    },
    OneHot {
        profile: AkitaChunkProfile,
        one_hot: PreparedBytes,
    },
    Both {
        dense_profile: AkitaChunkProfile,
        profile: AkitaChunkProfile,
        dense: PreparedBytes,
        one_hot: PreparedBytes,
    },
}

impl AkitaVerifierScheduleArtifacts {
    pub fn dense(&self) -> Option<(AkitaChunkProfile, &PreparedBytes)> {
        match self {
            Self::Dense {
                dense_profile,
                dense,
            }
            | Self::Both {
                dense_profile,
                dense,
                ..
            } => Some((*dense_profile, dense)),
            Self::OneHot { .. } => None,
        }
    }

    pub(crate) fn one_hot(&self) -> Option<&PreparedBytes> {
        match self {
            Self::OneHot { one_hot, .. } | Self::Both { one_hot, .. } => Some(one_hot),
            Self::Dense { .. } => None,
        }
    }

    pub fn with_one_hot(&self, bytes: Vec<u8>) -> Self {
        let mut artifacts = self.clone();
        if let Self::OneHot { one_hot, .. } | Self::Both { one_hot, .. } = &mut artifacts {
            *one_hot = bytes.into();
        }
        artifacts
    }

    fn akita_chunk_profile(&self) -> AkitaChunkProfile {
        match self {
            Self::OneHot { profile, .. } | Self::Both { profile, .. } => *profile,
            Self::Dense { .. } => AkitaChunkProfile::default(),
        }
    }

    pub(crate) fn slots(&mut self) -> Vec<&mut PreparedBytes> {
        match self {
            Self::Dense { dense, .. } => vec![dense],
            Self::OneHot { one_hot, .. } => vec![one_hot],
            Self::Both { dense, one_hot, .. } => {
                vec![dense, one_hot]
            }
        }
    }
}

/// Where a flavor's schedule catalog comes from.
enum CatalogSource<'a> {
    /// The complete schedule artifact.
    Artifact(&'a [u8]),
    /// A prepared catalog view carrying only the prepared row.
    VerifierView(&'a [u8]),
}

impl AkitaVerifierSetup {
    pub fn setup_offloads(
        &self,
        proof: &AkitaBatchProof,
    ) -> Result<Vec<(u32, usize)>, OpeningsError> {
        let scheme = self.typed_one_hot_catalog()?;
        with_one_hot_family!(scheme scheme, |scheme| {
            scheme.resolve_selection(proof.selection()).and_then(|row| {
                row.schedule()
                    .recursive_folds
                    .iter()
                    .enumerate()
                    .filter_map(|(level, fold)| {
                        fold.params
                            .setup_prefix()
                            .and_then(|prefix| prefix.slot_id())
                            .map(|id| {
                                Ok((
                                    u32::try_from(level).map_err(|_| AkitaError::InvalidProof)?,
                                    id.n_prefix()?,
                                ))
                            })
                    })
                    .collect()
            })
        })
        .map_err(akita_error)
    }

    pub fn materialized_setup_field_len(&self) -> Result<usize, OpeningsError> {
        let verifier = self.one_hot_verifier()?;
        Ok(
            with_one_hot_family!(verifier verifier, |verifier| verifier.setup().expanded().descriptor().num_field_elements),
        )
    }

    pub fn setup_polynomial(&self, field_len: usize) -> Result<SetupPolynomialId, OpeningsError> {
        let verifier = self.one_hot_verifier()?;
        with_one_hot_family!(verifier verifier, |verifier| {
            SetupPolynomialId::new::<AkitaField, AkitaField>(verifier.setup().expanded(), field_len)
        })
        .map_err(akita_error)
    }

    #[doc(hidden)]
    pub fn clear_one_hot_backend(&mut self) {
        self.backend_cache.one_hot = Default::default();
    }

    pub fn max_num_vars(&self) -> usize {
        self.max_num_vars
    }

    pub fn max_num_polys_per_commitment_group(&self) -> usize {
        self.max_num_polys_per_commitment_group
    }

    pub fn max_total_batch_polys(&self) -> usize {
        self.max_total_batch_polys
    }

    pub fn default_layout_digest(&self) -> [u8; 32] {
        self.default_layout_digest
    }

    pub fn one_hot_k(&self) -> usize {
        self.one_hot_k
    }

    pub fn akita_chunk_profile(&self) -> AkitaChunkProfile {
        self.schedule_artifacts.akita_chunk_profile()
    }

    /// Number of distinct trace shapes admitted by this key.
    pub fn admitted_shape_count(&self) -> usize {
        self.admitted_shapes.len().max(1)
    }

    /// A single-row verifier view cannot authorize the other rows in its
    /// original catalog for merging or adoption.
    #[doc(hidden)]
    pub fn one_hot_artifact(&self) -> Result<Option<&[u8]>, OpeningsError> {
        if self.prepared.is_some() {
            return Err(invalid_setup("cannot merge a row-specific verifier"));
        }
        self.schedule_artifacts
            .one_hot()
            .map(PreparedBytes::bytes)
            .transpose()
    }

    #[doc(hidden)]
    pub fn setup_prefixes(&self) -> Option<&AkitaSetupPrefixes> {
        self.setup_prefixes.as_ref()
    }

    #[doc(hidden)]
    pub fn shape(&self) -> AkitaSetupShape {
        AkitaSetupShape {
            max_num_vars: self.max_num_vars,
            max_num_polys_per_commitment_group: self.max_num_polys_per_commitment_group,
            max_total_batch_polys: self.max_total_batch_polys,
            default_layout_digest: self.default_layout_digest,
        }
    }

    /// A transportable view for the admitted one-hot trace group with
    /// `num_polys` columns of arity `num_vars` and digest `layout_digest`.
    /// The view shares the catalog and prepared backend keys.
    pub fn for_shape(
        &self,
        num_vars: usize,
        num_polys: usize,
        layout_digest: [u8; 32],
    ) -> Option<Self> {
        let shape = self.matching_shape(num_vars, num_polys, layout_digest)?;
        let mut view = self.clone();
        view.select_shape(shape);
        Some(view)
    }

    fn matching_shape(
        &self,
        num_vars: usize,
        num_polys: usize,
        layout_digest: AkitaLayoutDigest,
    ) -> Option<AkitaSetupShape> {
        std::iter::once(&self.shape())
            .chain(&self.admitted_shapes)
            .find(|shape| {
                shape.max_num_vars == num_vars
                    && shape.max_num_polys_per_commitment_group == num_polys
                    && shape.default_layout_digest == layout_digest
            })
            .copied()
    }

    fn select_shape(&mut self, shape: AkitaSetupShape) {
        self.max_num_vars = shape.max_num_vars;
        self.max_num_polys_per_commitment_group = shape.max_num_polys_per_commitment_group;
        self.max_total_batch_polys = shape.max_total_batch_polys;
        self.default_layout_digest = shape.default_layout_digest;
    }

    /// Install a canonical shape list on a new catalog. Stage 8 selects by
    /// dimensions and digest alone, so that key must determine the batch limit.
    #[doc(hidden)]
    pub fn set_admitted_shapes(
        &mut self,
        mut shapes: Vec<AkitaSetupShape>,
    ) -> Result<(), OpeningsError> {
        shapes.sort_unstable();
        shapes.dedup();
        for pair in shapes.windows(2) {
            if let [a, b] = pair {
                if a.max_num_vars == b.max_num_vars
                    && a.max_num_polys_per_commitment_group == b.max_num_polys_per_commitment_group
                    && a.default_layout_digest == b.default_layout_digest
                {
                    return Err(invalid_setup(
                        "conflicting batch limits for one trace shape",
                    ));
                }
            }
        }
        let largest = shapes
            .last()
            .ok_or_else(|| invalid_setup("no trace shapes to admit"))?;
        self.select_shape(*largest);
        self.admitted_shapes = if shapes.len() > 1 { shapes } else { Vec::new() };
        self.backend_cache = BackendVerifierCache::default();
        Ok(())
    }

    /// Key load: build this setup's backend verifiers from its stored prefix
    /// commitments and a matrix prefix derived from the public seed, unless a
    /// live prepared state already covers it. Idempotent.
    pub fn prepare(&self) -> Result<(), OpeningsError> {
        if self.is_prepared()? {
            return Ok(());
        }
        if let Some(prepared) = &self.prepared {
            return match prepared.flavor {
                AkitaBackendFlavor::Dense => self.dense_verifier().map(|_| ()),
                AkitaBackendFlavor::OneHot => self.one_hot_verifier().map(|_| ()),
            };
        }
        PREPARED_VERIFIER_RESOURCES.attach(self)
    }

    fn needs_one_hot_verifier(&self) -> Result<bool, OpeningsError> {
        Ok(self.schedule_artifacts.one_hot().is_some()
            && self.max_num_vars >= validate_one_hot_k(self.one_hot_k)?)
    }

    fn is_prepared(&self) -> Result<bool, OpeningsError> {
        if let Some(prepared) = &self.prepared {
            return Ok(match prepared.flavor {
                AkitaBackendFlavor::Dense => self.backend_cache.dense.get().is_some(),
                AkitaBackendFlavor::OneHot => self.backend_cache.one_hot.get().is_some(),
            });
        }
        let dense =
            self.schedule_artifacts.dense().is_none() || self.backend_cache.dense.get().is_some();
        let one_hot = !self.needs_one_hot_verifier()? || self.backend_cache.one_hot.get().is_some();
        Ok(dense && one_hot)
    }

    /// Verification-time lookup: adopt a live prepared state if one covers this
    /// setup, otherwise fail. Building verifier state here would put seed
    /// derivation and prefix commitments on the verification path.
    pub(crate) fn require_prepared(&self) -> Result<(), OpeningsError> {
        if self.is_prepared()?
            || (self.prepared.is_none() && PREPARED_VERIFIER_RESOURCES.attach_prepared(self)?)
        {
            Ok(())
        } else {
            Err(invalid_setup(
                "Akita verifier setup was not prepared at key load; \
                 call AkitaVerifierSetup::prepare before verifying",
            ))
        }
    }

    /// Primes the lazy verifier cache from freshly built backend keys, so
    /// in-process setups never pay the shape→key re-derivation.
    #[doc(hidden)]
    pub fn prime_backend_cache(
        &self,
        dense: Option<AkitaBackendVerifierSetup>,
        one_hot: Option<AkitaBackendVerifierSetup>,
    ) -> Result<(), OpeningsError> {
        if let Some(dense) = dense {
            let verifier = with_backend_pool(|| {
                AkitaVerifier::new(dense, self.dense_catalog()?.clone()).map_err(invalid_setup)
            })?;
            let _ = self.backend_cache.dense.get_or_init(|| Arc::new(verifier));
        }
        if let Some(one_hot) = one_hot {
            let scheme = self.typed_one_hot_catalog()?;
            let verifier = with_backend_pool(|| scheme.verifier(one_hot)).map_err(invalid_setup)?;
            let _ = self
                .backend_cache
                .one_hot
                .get_or_init(|| Arc::new(verifier));
        }
        Ok(())
    }

    /// The prepared state, when this setup prepared `flavor`.
    fn prepared_for(&self, flavor: AkitaBackendFlavor) -> Option<&PreparedVerifier> {
        self.prepared
            .as_deref()
            .filter(|prepared| prepared.flavor == flavor)
    }

    /// The flavor's catalog: its prepared view when this setup prepared that
    /// flavor, else its schedule artifact.
    fn catalog_source(&self, flavor: AkitaBackendFlavor) -> Result<CatalogSource<'_>, String> {
        if let Some(prepared) = self.prepared_for(flavor) {
            return prepared
                .catalog
                .bytes()
                .map(CatalogSource::VerifierView)
                .map_err(|error| error.to_string());
        }
        let artifact = match flavor {
            AkitaBackendFlavor::Dense => self.schedule_artifacts.dense().map(|(_, bytes)| bytes),
            AkitaBackendFlavor::OneHot => self.schedule_artifacts.one_hot(),
        };
        artifact
            .ok_or_else(|| {
                format!(
                    "Akita verifier setup has no {} schedule artifact",
                    match flavor {
                        AkitaBackendFlavor::Dense => "dense",
                        AkitaBackendFlavor::OneHot => "one_hot",
                    }
                )
            })?
            .bytes()
            .map(CatalogSource::Artifact)
            .map_err(|error| error.to_string())
    }

    pub fn dense_catalog(&self) -> Result<&AkitaDenseCatalog, OpeningsError> {
        let result = self.backend_cache.dense_catalog.get_or_init(|| {
            if self.prepared_for(AkitaBackendFlavor::Dense).is_none() {
                if let Some(shared) = PREPARED_VERIFIER_RESOURCES.decoded_dense(self) {
                    return Ok(shared);
                }
            }
            let (profile, _) = self
                .schedule_artifacts
                .dense()
                .ok_or_else(|| "Akita verifier setup has no dense schedule artifact".to_string())?;
            match self.catalog_source(AkitaBackendFlavor::Dense)? {
                CatalogSource::Artifact(bytes) => {
                    AkitaDenseCatalog::from_artifact_bytes(bytes, profile.witness_cfg())
                }
                CatalogSource::VerifierView(view) => {
                    TrustedScheduleCatalog::<AkitaConfig>::from_verifier_view(
                        view,
                        profile.witness_cfg(),
                    )
                }
            }
            .map(Arc::new)
            .map_err(|error| error.to_string())
        });
        result
            .as_deref()
            .map_err(|error| OpeningsError::InvalidSetup(error.clone()))
    }

    pub fn typed_one_hot_catalog(&self) -> Result<&AkitaOneHotCatalog, OpeningsError> {
        let result = self.backend_cache.typed_one_hot_catalog.get_or_init(|| {
            if self.prepared_for(AkitaBackendFlavor::OneHot).is_none() {
                if let Some(shared) = PREPARED_VERIFIER_RESOURCES.decoded_one_hot(self) {
                    return Ok(shared);
                }
            }
            let source = self.catalog_source(AkitaBackendFlavor::OneHot)?;
            OneHotFamily::from_parts(self.one_hot_k, self.akita_chunk_profile())
                .and_then(|family| match source {
                    CatalogSource::Artifact(bytes) => {
                        AkitaOneHotCatalog::from_artifact(family, bytes)
                    }
                    CatalogSource::VerifierView(view) => {
                        AkitaOneHotCatalog::from_verifier_view(family, view)
                    }
                })
                .map(Arc::new)
                .map_err(|error| error.to_string())
        });
        result
            .as_deref()
            .map_err(|error| OpeningsError::InvalidSetup(error.clone()))
    }

    /// The audited one-hot catalog carried by this verifier's preprocessing.
    /// Prover backends use it to select exactly the rows admitted by the verifier.
    pub fn one_hot_catalog(&self) -> Result<ValidatedScheduleCatalog, OpeningsError> {
        Ok(
            with_one_hot_family!(scheme self.typed_one_hot_catalog()?, |scheme| {
                scheme.catalog().clone()
            }),
        )
    }

    /// Variables the one-hot backend setup covers: the exact final arity, or
    /// the largest precommitted group of this setup's grouped rows when that
    /// is larger. Akita sizes a setup only from the catalog rows whose every
    /// group fits its capacity (`SetupRequirements::from_catalog`), and an
    /// advice or committed-program object may exceed the trace group it is
    /// opened with.
    pub fn one_hot_backend_num_vars(&self) -> Result<usize, OpeningsError> {
        let largest_precommitted = with_one_hot_family!(scheme self.typed_one_hot_catalog()?, |scheme| {
            largest_precommitted_num_vars(scheme)
        });
        Ok(self.max_num_vars.max(largest_precommitted))
    }

    pub fn dense_verifier(&self) -> Result<&AkitaVerifier<AkitaConfig>, OpeningsError> {
        if self.backend_cache.dense.get().is_none() {
            if let Some(prepared) = self.prepared_for(AkitaBackendFlavor::Dense) {
                let scheme = self.dense_catalog()?;
                let verifier = with_backend_pool(|| {
                    AkitaVerifier::for_selection(
                        prepared.backend_key()?,
                        scheme.clone(),
                        prepared.selection(),
                        Some(prepared.terminal_cache()?),
                        SetupMode::Check,
                    )
                    .map_err(invalid_setup)
                })?;
                let _ = self.backend_cache.dense.get_or_init(|| Arc::new(verifier));
            } else {
                self.require_prepared()?;
            }
        }
        self.backend_cache
            .dense
            .get()
            .map(|verifier| &**verifier)
            .ok_or_else(|| invalid_setup("Akita verifier setup has no dense backend"))
    }

    /// One-hot backend verifier; see [`Self::dense_verifier`] for the sources
    /// and caching.
    pub fn one_hot_verifier(&self) -> Result<&AkitaOneHotBackendVerifier, OpeningsError> {
        if self.backend_cache.one_hot.get().is_none() {
            if let Some(prepared) = self.prepared_for(AkitaBackendFlavor::OneHot) {
                let scheme = self.typed_one_hot_catalog()?;
                let verifier = with_backend_pool(|| {
                    scheme
                        .verifier_for_selection(
                            prepared.backend_key()?,
                            prepared.selection(),
                            prepared.terminal_cache()?,
                        )
                        .map_err(invalid_setup)
                })?;
                let _ = self
                    .backend_cache
                    .one_hot
                    .get_or_init(|| Arc::new(verifier));
            } else {
                let log_k = validate_one_hot_k(self.one_hot_k)?;
                if self.max_num_vars < log_k {
                    return Err(invalid_batch("Akita verifier setup has no one-hot backend"));
                }
                self.require_prepared()?;
            }
        }
        self.backend_cache
            .one_hot
            .get()
            .map(|verifier| &**verifier)
            .ok_or_else(|| invalid_setup("Akita verifier setup has no one-hot backend"))
    }

    /// The validated catalog that resolves `flavor`'s rows, if this setup
    /// serves that flavor.
    pub(crate) fn schedule_catalog(
        &self,
        flavor: AkitaBackendFlavor,
    ) -> Result<Option<&ValidatedScheduleCatalog>, OpeningsError> {
        Ok(match flavor {
            AkitaBackendFlavor::Dense if self.schedule_artifacts.dense().is_none() => None,
            AkitaBackendFlavor::Dense => Some(self.dense_catalog()?.catalog()),
            AkitaBackendFlavor::OneHot if self.schedule_artifacts.one_hot().is_none() => None,
            AkitaBackendFlavor::OneHot => Some(with_one_hot_family!(
                scheme self.typed_one_hot_catalog()?,
                |scheme| scheme.catalog()
            )),
        })
    }
}

/// Backend verifiers (admitted rows plus their prepared terminal matrices),
/// shared with every setup attached to the same prepared state. Derived state:
/// ignored by equality and skipped by serde; clones share the cache.
#[derive(Clone, Default)]
pub struct BackendVerifierCache {
    #[doc(hidden)]
    pub dense: Arc<OnceLock<Arc<AkitaVerifier<AkitaConfig>>>>,
    #[doc(hidden)]
    pub one_hot: Arc<OnceLock<Arc<AkitaOneHotBackendVerifier>>>,
    dense_catalog: Arc<OnceLock<Result<Arc<AkitaDenseCatalog>, String>>>,
    #[doc(hidden)]
    pub typed_one_hot_catalog: Arc<OnceLock<Result<Arc<AkitaOneHotCatalog>, String>>>,
}

impl BackendVerifierCache {
    pub(crate) fn install_one_hot(
        &self,
        verifier: AkitaOneHotBackendVerifier,
    ) -> Result<(), OpeningsError> {
        self.one_hot
            .set(Arc::new(verifier))
            .map_err(|_| invalid_setup("one-hot verifier is already initialized"))
    }

    /// A cache keeping this one's decoded catalogs, with empty verifier slots.
    pub(crate) fn decoded_only(&self) -> Self {
        Self {
            dense_catalog: Arc::clone(&self.dense_catalog),
            typed_one_hot_catalog: Arc::clone(&self.typed_one_hot_catalog),
            ..Self::default()
        }
    }

    pub(crate) fn decoded_dense(&self) -> Option<Arc<AkitaDenseCatalog>> {
        self.dense_catalog.get()?.as_ref().ok().cloned()
    }

    pub(crate) fn decoded_one_hot(&self) -> Option<Arc<AkitaOneHotCatalog>> {
        self.typed_one_hot_catalog.get()?.as_ref().ok().cloned()
    }

    /// Take `prepared`'s verifiers, which own their matrix and prefix commitments.
    pub(crate) fn adopt(&self, prepared: &Self) {
        if let Some(catalog) = prepared.dense_catalog.get() {
            let _ = self.dense_catalog.get_or_init(|| catalog.clone());
        }
        if let Some(catalog) = prepared.typed_one_hot_catalog.get() {
            let _ = self.typed_one_hot_catalog.get_or_init(|| catalog.clone());
        }
        if let Some(verifier) = prepared.dense.get() {
            let _ = self.dense.get_or_init(|| Arc::clone(verifier));
        }
        if let Some(verifier) = prepared.one_hot.get() {
            let _ = self.one_hot.get_or_init(|| Arc::clone(verifier));
        }
    }
}

impl Debug for BackendVerifierCache {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.write_str("BackendVerifierCache")
    }
}

impl PartialEq for BackendVerifierCache {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for BackendVerifierCache {}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AkitaBackendFlavor {
    #[default]
    Dense,
    OneHot,
}

impl AkitaBackendFlavor {
    /// The flavor's absorbed `u64` word.
    pub(crate) const fn transcript_word(self) -> u64 {
        match self {
            Self::Dense => 0,
            Self::OneHot => 1,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaCommitment {
    #[doc(hidden)]
    pub backend_flavor: AkitaBackendFlavor,
    #[doc(hidden)]
    pub layout_digest: AkitaLayoutDigest,
    #[doc(hidden)]
    pub num_vars: usize,
    #[doc(hidden)]
    pub poly_count: usize,
    #[doc(hidden)]
    pub one_hot_k: usize,
    /// Field-coefficient count of the serialized backend commitment — the
    /// deserialization context [`akita_types::Commitment`] requires.
    #[doc(hidden)]
    pub backend_coeff_len: usize,
    // `serde_bytes` on byte payloads decodes them as one copy; bincode
    // otherwise walks a `Vec<u8>` element by element, ~27 guest cycles per byte.
    #[serde(with = "serde_bytes")]
    #[doc(hidden)]
    pub serialized_backend_bytes: Vec<u8>,
}

impl GroupCommitmentMetadata for AkitaCommitment {
    fn is_one_hot_backend(&self) -> bool {
        self.backend_flavor() == AkitaBackendFlavor::OneHot
    }

    fn layout_digest(&self) -> [u8; 32] {
        self.layout_digest()
    }

    fn num_vars(&self) -> usize {
        self.num_vars()
    }

    fn poly_count(&self) -> usize {
        self.poly_count()
    }

    fn one_hot_k(&self) -> usize {
        self.one_hot_k()
    }
}

impl GroupSetupMetadata for AkitaVerifierSetup {
    fn max_num_vars(&self) -> usize {
        self.max_num_vars()
    }

    fn for_shape(
        &self,
        num_vars: usize,
        num_polys: usize,
        layout_digest: [u8; 32],
    ) -> Option<Cow<'_, Self>> {
        let shape = self.matching_shape(num_vars, num_polys, layout_digest)?;
        if shape == self.shape() {
            return Some(Cow::Borrowed(self));
        }
        if !matches!(self.is_prepared(), Ok(true)) {
            return self
                .for_shape(num_vars, num_polys, layout_digest)
                .map(Cow::Owned);
        }
        // The live backend holds the prefix commitments. This verification
        // view needs only the selected shape and cannot replace a saved key.
        Some(Cow::Owned(Self {
            max_num_vars: shape.max_num_vars,
            max_num_polys_per_commitment_group: shape.max_num_polys_per_commitment_group,
            max_total_batch_polys: shape.max_total_batch_polys,
            default_layout_digest: shape.default_layout_digest,
            one_hot_k: self.one_hot_k,
            schedule_artifacts: Arc::clone(&self.schedule_artifacts),
            prepared: self.prepared.clone(),
            setup_prefixes: None,
            admitted_shapes: Vec::new(),
            backend_cache: self.backend_cache.clone(),
        }))
    }

    fn max_num_polys_per_commitment_group(&self) -> usize {
        self.max_num_polys_per_commitment_group()
    }

    fn max_total_batch_polys(&self) -> usize {
        self.max_total_batch_polys()
    }

    fn default_layout_digest(&self) -> [u8; 32] {
        self.default_layout_digest()
    }

    fn one_hot_k(&self) -> usize {
        self.one_hot_k()
    }

    fn one_hot_num_chunks(&self) -> usize {
        self.akita_chunk_profile().num_chunks()
    }

    fn one_hot_num_chunked_levels(&self) -> usize {
        self.akita_chunk_profile().levels
    }
}

impl AkitaCommitment {
    pub fn backend_flavor(&self) -> AkitaBackendFlavor {
        self.backend_flavor
    }

    pub fn layout_digest(&self) -> [u8; 32] {
        self.layout_digest
    }

    pub fn num_vars(&self) -> usize {
        self.num_vars
    }

    pub fn poly_count(&self) -> usize {
        self.poly_count
    }

    pub fn one_hot_k(&self) -> usize {
        self.one_hot_k
    }
}

impl Encoding for AkitaCommitment {
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut out = self.backend_flavor.transcript_word().to_le_bytes().to_vec();
        out.extend_from_slice(&self.layout_digest);
        for word in [
            self.num_vars,
            self.poly_count,
            self.one_hot_k,
            self.backend_coeff_len,
        ] {
            out.extend_from_slice(&(word as u64).to_le_bytes());
        }
        // The backend bytes keep their length word: nothing bound fixes it.
        let backend = BytesMsg(&self.serialized_backend_bytes);
        out.extend_from_slice(backend.encode().as_ref());
        out
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaBatchProof {
    /// Fixed-width public identity of the exact generated row selected by the
    /// prover. The verifier resolves this digest under its configured catalog;
    /// the backend proof body does not encode the selection itself.
    #[doc(hidden)]
    pub schedule_selection: [u8; SCHEDULE_SELECTION_BYTES],
    /// Akita's argument on the standalone paths. Empty for Jolt's trace batch,
    /// whose argument is in Jolt's argument string; its verifier rejects a
    /// non-empty body.
    #[serde(with = "serde_bytes")]
    #[doc(hidden)]
    pub backend_proof: Vec<u8>,
}

impl AkitaBatchProof {
    pub fn new(selection: OpeningScheduleSelection, backend_proof: Vec<u8>) -> Self {
        Self {
            schedule_selection: *selection.row_digest.as_bytes(),
            backend_proof,
        }
    }

    /// The exact admitted schedule row selected by this proof.
    pub fn selection(&self) -> OpeningScheduleSelection {
        OpeningScheduleSelection {
            row_digest: ScheduleRowDigest::from_bytes(self.schedule_selection),
        }
    }

    /// Identity of the schedule row this proof selected, for
    /// [`AkitaVerifierSetup::prepare_verifier`].
    pub fn schedule_row_digest(&self) -> [u8; SCHEDULE_SELECTION_BYTES] {
        self.schedule_selection
    }

    /// Headerless standalone argument size; zero for Jolt's trace batch.
    pub fn backend_proof_body_size(&self) -> usize {
        self.backend_proof.len()
    }
}

pub fn domain_size(num_vars: usize) -> Option<usize> {
    u32::try_from(num_vars)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
}

#[doc(hidden)]
pub fn reverse_point(point: &[AkitaField]) -> Vec<AkitaField> {
    point.iter().rev().copied().collect()
}

pub fn validate_one_hot_k(one_hot_k: usize) -> Result<usize, OpeningsError> {
    match one_hot_k {
        AKITA_ONE_HOT_K16 => Ok(4),
        AKITA_ONE_HOT_K256 => Ok(8),
        _ => Err(invalid_batch(format!(
            "Akita one-hot chunk size must be 16 or 256, got {one_hot_k}"
        ))),
    }
}

fn largest_precommitted_num_vars<Cfg: CommitmentConfig>(
    catalog: &TrustedScheduleCatalog<Cfg>,
) -> usize {
    catalog
        .rows()
        .flat_map(|row| &row.profiles().precommitteds)
        .map(|profile| profile.group.num_vars())
        .max()
        .unwrap_or(0)
}

pub fn serialize_akita<T>(value: &T) -> Result<Vec<u8>, OpeningsError>
where
    T: AkitaSerialize,
{
    let mut bytes = Vec::with_capacity(value.compressed_size());
    value
        .serialize_compressed(&mut bytes)
        .map_err(akita_error)?;
    Ok(bytes)
}

pub fn deserialize_akita<T>(bytes: &[u8], ctx: &T::Context) -> Result<T, OpeningsError>
where
    T: AkitaDeserialize,
{
    let mut cursor = Cursor::new(bytes);
    let value = T::deserialize_compressed(&mut cursor, ctx).map_err(akita_error)?;
    if cursor.position() != bytes.len() as u64 {
        return Err(invalid_batch(
            "Akita payload has trailing bytes after deserialization",
        ));
    }
    Ok(value)
}

pub fn invalid_batch(message: impl Into<String>) -> OpeningsError {
    OpeningsError::InvalidBatch(message.into())
}

pub fn invalid_setup(error: impl ToString) -> OpeningsError {
    OpeningsError::InvalidSetup(error.to_string())
}

pub fn akita_error(error: impl ToString) -> OpeningsError {
    OpeningsError::InvalidBatch(error.to_string())
}
