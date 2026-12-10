#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::{collections::BTreeMap, fmt, io::Cursor, sync::Arc, sync::OnceLock};

#[cfg(feature = "parallel")]
use std::{
    error::Error,
    io::{Error as IoError, ErrorKind},
};

#[cfg(feature = "parallel")]
use std::cell::Cell;
#[cfg(feature = "profiling")]
use std::num::NonZeroUsize;

use akita_config::{CommitmentConfig, TrustedScheduleCatalog};
use akita_params::{
    GroupCommitPhaseParams, OpeningScheduleSelection, ScheduleRowDigest, SetupMode,
};
#[cfg(all(feature = "metal", target_os = "macos"))]
use akita_pcs::PublicMatrixTransforms;
use akita_pcs::{
    new_prover_setup, AkitaCommitmentScheme, AkitaDeserialize, AkitaError,
    AkitaProverSetup as BackendProverSetup, AkitaSerialize, AkitaVerifier, CommitmentHandle,
    CpuBackend, DensePoly, OneHotPoly, SetupRequirements,
};
use akita_prover::backend::SetupBatchBackend;
use akita_schedules::ValidatedScheduleCatalog;
use akita_types::setup_claims::{SetupBatchMemory, SetupPolynomialId, SetupQuery};
#[cfg(all(feature = "metal", target_os = "macos"))]
use akita_types::AkitaSetupSeed;
use akita_types::{
    derive_public_matrix_prefix, AkitaExpandedSetup, AkitaVerifierSetup as BackendVerifierSetup,
    Commitment as AkitaBackendRingCommitment, CommittedGroup as AkitaBackendCommittedGroup,
    NttTransformDomain,
};
use jolt_field::Zero;
use jolt_openings::OpeningsError;
use jolt_poly::{MultilinearPoly, OneHotIndexOrder, OneHotPolynomial, Polynomial};
use jolt_transcript::{BytesMsg, Encoding};
#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuilder};
use serde::{Deserialize, Serialize};

use crate::configs::{AkitaChunkProfile, JoltDenseBounded, JoltDenseFull};
use crate::deferred::InheritedSetupClaims;
use crate::one_hot_family::{
    with_one_hot_family, AkitaOneHotBackendScheme, AkitaOneHotBackendVerifier, OneHotFamily,
};
pub use crate::one_hot_family::{AKITA_ONE_HOT_K16, AKITA_ONE_HOT_K256};
use crate::prepared::{PreparedBytes, PreparedVerifier};
use crate::schedule_artifacts::AkitaScheduleArtifacts;
use crate::schedule_registry::GroupedScheduleParams;
use crate::verifier_resources::PREPARED_VERIFIER_RESOURCES;

pub type AkitaField = akita_config::proof_optimized::fp128::Field;
pub(crate) type AkitaConfig = JoltDenseBounded;
/// Smallest A dimension accepted by the delegated adaptive policy. Source
/// objects use this only for dimension-independent flat storage metadata;
/// each generated schedule still selects its exact per-role dimensions.
pub(crate) const AKITA_SOURCE_RING_DIMENSION: usize =
    akita_config::proof_optimized::fp128::Dense::A_RING_DIMENSIONS[0];
const _: () = assert!(
    AKITA_SOURCE_RING_DIMENSION
        == akita_config::proof_optimized::fp128::OneHot::A_RING_DIMENSIONS[0]
);
pub(crate) type AkitaBackendExtField = <AkitaConfig as CommitmentConfig>::ExtField;

pub(crate) type AkitaBackendScheme = AkitaCommitmentScheme<AkitaConfig>;
pub(crate) type AkitaBackendCommitment = AkitaBackendCommittedGroup<AkitaField>;
pub(crate) type AkitaBackendCommitmentPayload = AkitaBackendRingCommitment<AkitaField>;
pub(crate) type AkitaBackendHint = CommitmentHandle<AkitaField, AkitaBackendExtField>;
pub(crate) type AkitaBackendVerifierSetup = BackendVerifierSetup<AkitaField>;
pub(crate) type AkitaBackendDensePoly = DensePoly<AkitaField>;
pub(crate) type AkitaBackendOneHotPoly = OneHotPoly<AkitaField, u8>;
/// The owning CPU backend: prepared setup transforms plus every commitment
/// handle's source. Handles only prove on the backend that committed them.
pub(crate) type AkitaBackend = CpuBackend<AkitaField, AkitaBackendExtField>;
pub(crate) type AkitaBackendProverSetup = BackendProverSetup<AkitaField>;

pub(crate) type AkitaLayoutDigest = [u8; 32];
pub(crate) const SCHEDULE_SELECTION_BYTES: usize = 32;

/// Worker stack size for [`with_backend_pool`]. Stacks are lazily committed,
/// so oversizing costs virtual address space only.
#[cfg(feature = "parallel")]
const BACKEND_WORKER_STACK_BYTES: usize = 64 * 1024 * 1024;

/// `None` where the platform cannot spawn threads at all (wasm32), the case in
/// which rayon itself runs its global pool on the current thread.
#[cfg(feature = "parallel")]
#[expect(
    clippy::panic,
    reason = "a pool that cannot spawn threads on a threaded platform is an unrecoverable environment failure"
)]
fn build_backend_pool(name: &'static str, num_threads: Option<usize>) -> Option<ThreadPool> {
    let mut builder = ThreadPoolBuilder::new()
        .thread_name(move |index| format!("{name}-{index}"))
        .stack_size(BACKEND_WORKER_STACK_BYTES);
    if let Some(num_threads) = num_threads {
        builder = builder.num_threads(num_threads);
    }
    match builder.build() {
        Ok(pool) => Some(pool),
        Err(error)
            if error
                .source()
                .and_then(|source| source.downcast_ref::<IoError>())
                .is_some_and(|source| source.kind() == ErrorKind::Unsupported) =>
        {
            None
        }
        Err(error) => panic!("the Akita backend thread pool must build: {error}"),
    }
}

#[cfg(feature = "parallel")]
fn backend_pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| build_backend_pool("jolt-akita", None))
        .as_ref()
}

#[cfg(feature = "parallel")]
const BESIDE_POOL_THREADS: usize = 6;

#[cfg(feature = "parallel")]
fn beside_pool() -> Option<&'static ThreadPool> {
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    POOL.get_or_init(|| build_backend_pool("jolt-akita-beside", Some(BESIDE_POOL_THREADS)))
        .as_ref()
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn warm_backend_pools() {
    #[cfg(feature = "parallel")]
    {
        let _ = backend_pool();
        let _ = beside_pool();
    }
}

#[cfg(feature = "parallel")]
thread_local! {
    static ON_BESIDE_POOL: Cell<bool> = const { Cell::new(false) };
}

/// Runs `f` and its backend calls on a dedicated pool so work concurrent with
/// another backend call does not stall behind or steal from the shared pool.
pub(crate) fn with_beside_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    if let Some(pool) = beside_pool() {
        return pool.install(|| {
            ON_BESIDE_POOL.with(|on| on.set(true));
            let result = f();
            ON_BESIDE_POOL.with(|on| on.set(false));
            result
        });
    }
    f()
}

#[cfg(all(feature = "metal", target_os = "macos"))]
struct BlockedOwnerFold<'a>(&'a mut dyn FnMut());

#[cfg(all(feature = "metal", target_os = "macos"))]
#[expect(
    unsafe_code,
    reason = "hand-off of a blocked owner's closure; argued below"
)]
// SAFETY: runs on one pool thread while the owner blocks in `ThreadPool::install`;
// Akita's CPU backend fold state holds no thread-affine values.
unsafe impl Send for BlockedOwnerFold<'_> {}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) fn install_small_work_scopes() {
    use akita_prover::protocol::execution::RECURSIVE_FOLD_SCOPE;
    fn pool() -> Option<&'static ThreadPool> {
        static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
        POOL.get_or_init(|| build_backend_pool("jolt-akita-small-fold", Some(6)))
            .as_ref()
    }
    fn fold_scope(index: usize, fold: &mut dyn FnMut()) {
        if index >= 2 {
            if let Some(pool) = pool() {
                let work = BlockedOwnerFold(fold);
                pool.install(move || {
                    let work = work;
                    (work.0)();
                });
                return;
            }
        }
        fold();
    }
    if pool().is_some() && RECURSIVE_FOLD_SCOPE.set(fold_scope).is_err() {}
}

#[cfg(feature = "profiling")]
#[expect(
    clippy::expect_used,
    reason = "the profiling harness measures a host thread pool and cannot run without one"
)]
fn host_parallel_verifier_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        let num_threads = std::thread::available_parallelism().map_or(1, NonZeroUsize::get);
        build_backend_pool("jolt-akita-verify-parallel", Some(num_threads))
            .expect("the profiling harness needs a platform that spawns threads")
    })
}

#[cfg(feature = "profiling")]
#[expect(
    clippy::expect_used,
    reason = "the profiling harness measures a host thread pool and cannot run without one"
)]
fn single_threaded_verifier_pool() -> &'static ThreadPool {
    static POOL: OnceLock<ThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        build_backend_pool("jolt-akita-verify-single", Some(1))
            .expect("the profiling harness needs a platform that spawns threads")
    })
}

#[cfg(feature = "profiling")]
#[derive(Clone, Copy)]
enum ProfileBackendPool {
    Default,
    HostParallel,
    SingleThreaded,
}

#[cfg(feature = "profiling")]
thread_local! {
    static PROFILE_BACKEND_POOL: Cell<ProfileBackendPool> = const {
        Cell::new(ProfileBackendPool::Default)
    };
}

#[cfg(feature = "profiling")]
struct ProfileBackendPoolGuard(ProfileBackendPool);

#[cfg(feature = "profiling")]
impl Drop for ProfileBackendPoolGuard {
    fn drop(&mut self) {
        PROFILE_BACKEND_POOL.with(|pool| pool.set(self.0));
    }
}

#[cfg(feature = "profiling")]
fn with_profile_backend_pool<R>(selection: ProfileBackendPool, f: impl FnOnce() -> R) -> R {
    let previous = PROFILE_BACKEND_POOL.with(|pool| pool.replace(selection));
    let _guard = ProfileBackendPoolGuard(previous);
    f()
}

/// Runs verifier backend calls in `f` on an explicit host-sized pool.
#[cfg(feature = "profiling")]
#[doc(hidden)]
pub fn with_host_parallel_verifier_backend<R>(f: impl FnOnce() -> R) -> R {
    let _ = host_parallel_verifier_pool();
    with_profile_backend_pool(ProfileBackendPool::HostParallel, f)
}

/// Runs verifier backend calls in `f` on exactly one worker.
#[cfg(feature = "profiling")]
#[doc(hidden)]
pub fn with_single_threaded_verifier_backend<R>(f: impl FnOnce() -> R) -> R {
    let _ = single_threaded_verifier_pool();
    with_profile_backend_pool(ProfileBackendPool::SingleThreaded, f)
}

#[cfg(feature = "profiling")]
#[doc(hidden)]
pub fn host_parallel_verifier_threads() -> usize {
    host_parallel_verifier_pool().current_num_threads()
}

/// Runs `f` with rayon parallelism on a dedicated pool whose workers have
/// large stacks.
///
/// The Akita backend kernels recurse deeply inside rayon parallel iterators
/// (the bridge splitter re-splits whenever a job migrates to a stealing
/// worker, and the fold kernels carry large frames), which overflows rayon's
/// default 2 MiB worker stacks nondeterministically — observed as SIGABRT in
/// the Akita prover at trace-scale shapes. Every backend setup/commit/
/// prove/verify entry funnels through this pool. Nested calls reuse it.
///
/// Without `parallel` (a single-core zkVM guest) `f` runs inline. Where the
/// platform cannot spawn threads (wasm32), no dedicated pool can exist: `f`
/// runs on the caller's pool, whose embedder sizes worker stacks.
pub(crate) fn with_backend_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(not(feature = "parallel"))]
    return f();
    #[cfg(feature = "profiling")]
    match PROFILE_BACKEND_POOL.with(Cell::get) {
        ProfileBackendPool::HostParallel => return host_parallel_verifier_pool().install(f),
        ProfileBackendPool::SingleThreaded => {
            return single_threaded_verifier_pool().install(f);
        }
        ProfileBackendPool::Default => {}
    }
    #[cfg(feature = "parallel")]
    match backend_pool() {
        Some(pool) => pool.install(f),
        None => f(),
    }
}

pub(crate) fn with_prover_backend_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    if ON_BESIDE_POOL.with(Cell::get) {
        return f();
    }
    with_backend_pool(f)
}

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
    pub(crate) max_num_vars: usize,
    pub(crate) max_num_polys_per_commitment_group: usize,
    /// Capacity of the complete ordered group batch. This is passed to
    /// Akita's setup constructor; commitment entry points still enforce the
    /// separate group-local limit above.
    pub(crate) max_total_batch_polys: usize,
    pub(crate) default_layout_digest: AkitaLayoutDigest,
    pub(crate) one_hot_k: usize,
    pub(crate) akita_chunk_profile: AkitaChunkProfile,
    pub(crate) flavor: AkitaSetupFlavor,
    /// Recipe for the dynamic grouped rows accepted by this setup.
    ///
    /// Replaying serialized setup parameters intentionally reruns schedule
    /// planning. Verifier transport serializes [`AkitaVerifierSetup`]
    /// instead, which contains the finalized catalog and never replans.
    #[serde(default, rename = "advice_schedule")]
    pub(crate) grouped_schedule: Option<GroupedScheduleParams>,
    pub(crate) schedule_artifacts: Arc<AkitaScheduleArtifacts>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) enum AkitaSetupFlavor {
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

#[derive(Debug)]
pub(crate) struct FullWidthBackendSetup {
    pub(crate) scheme: AkitaCommitmentScheme<JoltDenseFull>,
    /// The setup `backend` was built on.
    pub(crate) expanded: Arc<AkitaExpandedSetup<AkitaField>>,
    pub(crate) backend: Arc<AkitaBackend>,
}

#[derive(Clone, Debug)]
pub struct AkitaProverSetup {
    pub(crate) bounded_object_profile: OnceLock<GroupCommitPhaseParams>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) verified_matrix_generation: OnceLock<u64>,
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) one_hot_matrix_seed_key: Option<(AkitaSetupSeed, usize)>,
    pub(crate) bounded_dense_scheme: OnceLock<Arc<AkitaCommitmentScheme<JoltDenseBounded>>>,
    pub(crate) inherited_setup: Option<Arc<InheritedSetupClaims>>,
    pub(crate) full_width: BTreeMap<usize, Arc<FullWidthBackendSetup>>,
    pub(crate) backend_prover_setup: Option<Arc<AkitaBackendProverSetup>>,
    pub(crate) cpu_backend: Option<Arc<AkitaBackend>>,
    pub(crate) one_hot_backend_prover_setup: Option<Arc<AkitaBackendProverSetup>>,
    pub(crate) one_hot_cpu_backend: Option<Arc<AkitaBackend>>,
    pub(crate) schedule_artifacts: Arc<AkitaScheduleArtifacts>,
    pub(crate) verifier: AkitaVerifierSetup,
}

static RESIDENT_NTT_CACHES: AtomicBool = AtomicBool::new(false);

const WARM_NTT_RING_DIMENSIONS: [usize; 3] = [64, 128, 512];
const WARM_NTT_64_ELEMENTS: usize = 1 << 16;
const WARM_NTT_1024_ELEMENTS: usize = 1 << 11;
const WITNESS_COMMIT_DEVICE_PREFIXES: [(usize, usize); 2] = [(64, 1 << 16), (512, 1 << 13)];

#[cfg(all(feature = "metal", target_os = "macos"))]
struct RetainedPublicMatrix {
    generation: u64,
    transforms: PublicMatrixTransforms<AkitaField>,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
static NEXT_MATRIX_GENERATION: AtomicU64 = AtomicU64::new(1);
#[cfg(all(feature = "metal", target_os = "macos"))]
static LAST_PUBLIC_MATRIX: Mutex<Option<RetainedPublicMatrix>> = Mutex::new(None);

const MAX_PROVER_BOUNDED_DENSE_SCHEMES: usize = 4;

struct CachedProverBoundedDenseScheme {
    artifacts: Arc<AkitaScheduleArtifacts>,
    scheme: Arc<AkitaCommitmentScheme<JoltDenseBounded>>,
}

static PROVER_BOUNDED_DENSE_SCHEME_CACHE: Mutex<Vec<CachedProverBoundedDenseScheme>> =
    Mutex::new(Vec::new());

impl AkitaProverSetup {
    pub(crate) fn prover_bounded_dense_scheme(
        &self,
    ) -> Result<Arc<AkitaCommitmentScheme<JoltDenseBounded>>, OpeningsError> {
        if let Some(scheme) = self.bounded_dense_scheme.get() {
            return Ok(Arc::clone(scheme));
        }
        let find = |cache: &[CachedProverBoundedDenseScheme]| {
            cache
                .iter()
                .find(|e| {
                    Arc::ptr_eq(&e.artifacts, &self.schedule_artifacts)
                        || e.artifacts == self.schedule_artifacts
                })
                .map(|e| Arc::clone(&e.scheme))
        };
        let cached = find(
            &PROVER_BOUNDED_DENSE_SCHEME_CACHE
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        let scheme = if let Some(scheme) = cached {
            scheme
        } else {
            let parsed = Arc::new(
                self.schedule_artifacts
                    .bounded_dense_scheme()
                    .map_err(invalid_setup)?,
            );
            let mut cache = PROVER_BOUNDED_DENSE_SCHEME_CACHE
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(existing) = find(&cache) {
                existing
            } else {
                if cache.len() >= MAX_PROVER_BOUNDED_DENSE_SCHEMES {
                    let _ = cache.remove(0);
                }
                cache.push(CachedProverBoundedDenseScheme {
                    artifacts: Arc::clone(&self.schedule_artifacts),
                    scheme: Arc::clone(&parsed),
                });
                parsed
            }
        };
        let _ = self
            .bounded_dense_scheme
            .get_or_init(|| Arc::clone(&scheme));
        Ok(scheme)
    }

    /// Provision a power-of-two public prefix before making commitments.
    /// Reuse prepared state when it already covers the requested domain.
    pub fn with_setup_domain(mut self, field_len: usize) -> Result<Self, OpeningsError> {
        if !field_len.is_power_of_two() {
            return Err(invalid_batch("setup domain must be a power of two"));
        }
        let (prover, backend) = self.one_hot_backend()?;
        if prover.expanded.descriptor().num_field_elements >= field_len {
            return Ok(self);
        }
        let ring_switch_cache_limit = backend.max_cached_ring_switch_elements();
        let mut prover = prover.clone();
        let mut descriptor = prover.expanded.descriptor().clone();
        descriptor.num_field_elements = field_len;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let seed_key = (descriptor.setup_seed.clone(), field_len);
        let matrix = derive_public_matrix_prefix(field_len, &descriptor.setup_seed);
        prover.expanded = Arc::new(
            AkitaExpandedSetup::from_trusted_seed_derived_parts_unchecked(descriptor, matrix),
        );
        let public = one_hot_setup_verifier(&self.verifier, &prover)?;
        let backend = AkitaBackend::with_ring_switch_cache_limit(
            Arc::clone(&prover.expanded),
            ring_switch_cache_limit,
        )
        .map_err(akita_error)?;
        // Other flavors and decoded catalogs remain valid. Detach only this
        // setup's one-hot cache; clones keep their original prepared verifier.
        self.verifier.backend_cache.one_hot = Default::default();
        self.one_hot_cpu_backend = Some(Arc::new(backend));
        self.one_hot_backend_prover_setup = Some(Arc::new(prover));
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            self.verified_matrix_generation = OnceLock::new();
            self.one_hot_matrix_seed_key = Some(seed_key);
        }
        self.verifier.prime_backend_cache(None, Some(public))?;
        Ok(self)
    }

    /// Rebuilds every backend so that an opening streams its ring-switch NTT
    /// operations: a kernel transforms the public-matrix rows of a
    /// ring-switch relation as it reads them, where a default backend retains
    /// their NTT form until the opening returns. Openings hold less memory
    /// and take longer on large traces. Call before making commitments: a
    /// handle proves only on the backend that committed it. Proofs keep their
    /// bytes, because the route does not change the relation rows:
    /// akita-cpu-backend's `arithmetic/streamed_tests.rs` checks that both
    /// routes return equal rows.
    pub fn with_streamed_ring_switch(mut self) -> Result<Self, OpeningsError> {
        let streamed = |expanded: &Arc<AkitaExpandedSetup<AkitaField>>| {
            AkitaBackend::with_ring_switch_cache_limit(Arc::clone(expanded), 0)
                .map(Arc::new)
                .map_err(akita_error)
        };
        if let Some(setup) = &self.backend_prover_setup {
            self.cpu_backend = Some(streamed(&setup.expanded)?);
        }
        let cached_one_hot = self.one_hot_cpu_backend.clone();
        if let Some(setup) = &self.one_hot_backend_prover_setup {
            self.one_hot_cpu_backend = Some(streamed(&setup.expanded)?);
        }
        for full_width in self.full_width.values_mut() {
            let backend = match (&cached_one_hot, &self.one_hot_cpu_backend) {
                (Some(cached), Some(one_hot)) if Arc::ptr_eq(cached, &full_width.backend) => {
                    Arc::clone(one_hot)
                }
                _ => streamed(&full_width.expanded)?,
            };
            *full_width = Arc::new(FullWidthBackendSetup {
                scheme: full_width.scheme.clone(),
                expanded: Arc::clone(&full_width.expanded),
                backend,
            });
        }
        Ok(self)
    }

    pub fn required_setup_domain_len(&self) -> Result<usize, OpeningsError> {
        self.one_hot_backend()?
            .0
            .expanded
            .descriptor()
            .num_field_elements
            .checked_next_power_of_two()
            .ok_or_else(|| invalid_batch("setup domain overflows"))
    }

    pub fn with_inherited_setup(mut self, claims: InheritedSetupClaims) -> Self {
        self.inherited_setup = Some(Arc::new(claims));
        self
    }

    /// Host-side advice generation. Its answers remain unauthenticated until
    /// the outer opening discharges the guest's exported obligations.
    pub fn prepare_setup_answer(
        &self,
        polynomial: &SetupPolynomialId,
        query: &SetupQuery<AkitaField>,
    ) -> Result<AkitaField, AkitaError> {
        let (_, backend) = self
            .one_hot_backend()
            .map_err(|e| AkitaError::InvalidInput(e.to_string()))?;
        backend
            .prepare_setup_query(polynomial, query, 2, SetupBatchMemory::Regenerate)
            .map(|(value, _)| value)
    }

    pub fn max_num_vars(&self) -> usize {
        self.verifier.max_num_vars
    }

    pub fn max_num_polys_per_commitment_group(&self) -> usize {
        self.verifier.max_num_polys_per_commitment_group
    }

    pub fn max_total_batch_polys(&self) -> usize {
        self.verifier.max_total_batch_polys
    }

    pub fn default_layout_digest(&self) -> [u8; 32] {
        self.verifier.default_layout_digest
    }

    pub fn one_hot_k(&self) -> usize {
        self.verifier.one_hot_k
    }

    /// Builds the shared-matrix transforms and Metal digit mat-vec device
    /// prefixes ahead of proving and keeps them resident for the process.
    pub fn with_resident_ntt_caches(self) -> Self {
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(backend) = &self.one_hot_cpu_backend {
            crate::metal_digit_range::offer(backend);
            crate::metal_relation_prefix::offer(backend);
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let mut previous = self
            .one_hot_cpu_backend
            .is_some()
            .then(|| {
                LAST_PUBLIC_MATRIX
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
            })
            .flatten();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let mut matched_previous = false;
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let (Some(backend), Some(previous)) =
            (self.one_hot_cpu_backend.as_deref(), previous.as_mut())
        {
            let seed_key = self
                .one_hot_matrix_seed_key
                .as_ref()
                .map(|(seed, len)| (seed, *len));
            match backend.reuse_public_matrix_transforms_verified_with_seed_key(
                &mut previous.transforms,
                seed_key,
            ) {
                Ok(matched) => matched_previous = matched,
                Err(error) => tracing::debug!(%error, "resident matrix reuse skipped"),
            }
        }
        let backends: Vec<&AkitaBackend> = self.cpu_backends().collect();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let skip_overlap = matched_previous;
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let skip_overlap = true;
        let prewarm_cpu = || {
            for &backend in &backends {
                for ring_d in WARM_NTT_RING_DIMENSIONS {
                    let result = if ring_d == 64 {
                        let pre =
                            |d| backend.prewarm_shared_ntt_prefix(64, d, WARM_NTT_64_ELEMENTS);
                        if skip_overlap {
                            pre(NttTransformDomain::Negacyclic)
                                .and_then(|()| pre(NttTransformDomain::Cyclic))
                        } else {
                            std::thread::scope(|s| {
                                let cyc = s.spawn(|| pre(NttTransformDomain::Cyclic));
                                let neg = pre(NttTransformDomain::Negacyclic);
                                let cyc_res = cyc
                                    .join()
                                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
                                neg.and(cyc_res)
                            })
                        }
                    } else {
                        backend.prewarm_shared_ntt(ring_d)
                    };
                    if let Err(error) = result {
                        tracing::debug!(ring_d, %error, "shared NTT prewarm skipped");
                    }
                }
                for domain in [NttTransformDomain::Negacyclic, NttTransformDomain::Cyclic] {
                    if let Err(error) =
                        backend.prewarm_shared_ntt_prefix(1024, domain, WARM_NTT_1024_ELEMENTS)
                    {
                        tracing::debug!(%error, "shared NTT prefix prewarm skipped");
                    }
                }
            }
        };
        let prewarm_device = || {
            for &backend in &backends {
                for (ring_d, elements) in WITNESS_COMMIT_DEVICE_PREFIXES {
                    if let Err(error) = backend.prewarm_digit_mat_vec_device(ring_d, elements) {
                        tracing::debug!(ring_d, %error, "digit mat-vec device prewarm skipped");
                    }
                }
            }
            #[cfg(all(feature = "metal", target_os = "macos"))]
            if let Some(backend) = self.one_hot_cpu_backend.as_deref() {
                // Stage-0 outer SIS matrix (D_B = 128) on the one-hot backend only.
                if let Err(error) = backend.prewarm_digit_mat_vec_device(128, 1 << 17) {
                    tracing::debug!(ring_d = 128, %error, "trace outer digit mat-vec prewarm skipped");
                }
            }
        };
        if skip_overlap {
            prewarm_cpu();
            prewarm_device();
        } else {
            std::thread::scope(|scope| {
                let device_job = scope.spawn(prewarm_device);
                prewarm_cpu();
                device_job
                    .join()
                    .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
            });
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Some(backend) = self.one_hot_cpu_backend.as_deref() {
            let (generation, previous_transforms) = match previous {
                Some(prev) if matched_previous => (prev.generation, Some(prev.transforms)),
                _ => (NEXT_MATRIX_GENERATION.fetch_add(1, Ordering::Relaxed), None),
            };
            match backend.snapshot_public_matrix_transforms_with_seed_key(
                previous_transforms,
                self.one_hot_matrix_seed_key.clone(),
            ) {
                Ok(transforms) => {
                    *LAST_PUBLIC_MATRIX
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(RetainedPublicMatrix {
                        generation,
                        transforms,
                    });
                    if self.verified_matrix_generation.set(generation).is_err() {}
                }
                Err(error) => tracing::debug!(%error, "resident matrix snapshot skipped"),
            }
        }
        RESIDENT_NTT_CACHES.store(true, Ordering::Relaxed);
        self
    }

    /// Releases transformed setup slots after the trace commitment. Later
    /// opening work rebuilds the slots on first use.
    pub fn release_post_commit_ntt_residency(&self) -> Result<(), OpeningsError> {
        if Self::holds_ntt_caches() {
            return Ok(());
        }
        for backend in self.cpu_backends() {
            let _ = backend.trim_caches().map_err(invalid_setup)?;
        }
        Ok(())
    }

    pub(crate) fn holds_ntt_caches() -> bool {
        RESIDENT_NTT_CACHES.load(Ordering::Relaxed)
    }

    fn cpu_backends(&self) -> impl Iterator<Item = &AkitaBackend> {
        [
            self.cpu_backend.as_deref(),
            self.one_hot_cpu_backend.as_deref(),
        ]
        .into_iter()
        .flatten()
        .chain(
            self.full_width
                .values()
                .filter(|setup| {
                    !self
                        .one_hot_cpu_backend
                        .as_ref()
                        .is_some_and(|owner| Arc::ptr_eq(owner, &setup.backend))
                })
                .map(|setup| setup.backend.as_ref()),
        )
    }

    pub(crate) fn dense_backend(
        &self,
    ) -> Result<(&AkitaBackendProverSetup, &AkitaBackend), OpeningsError> {
        self.backend_prover_setup
            .as_deref()
            .zip(self.cpu_backend.as_deref())
            .ok_or_else(|| {
                OpeningsError::InvalidSetup(
                    "this Akita setup was built without the dense-flavor backend".to_string(),
                )
            })
    }

    pub(crate) fn one_hot_backend(
        &self,
    ) -> Result<(&AkitaBackendProverSetup, &AkitaBackend), OpeningsError> {
        let prover_setup = self
            .one_hot_backend_prover_setup
            .as_deref()
            .ok_or_else(|| invalid_batch("Akita setup has no one-hot backend"))?;
        let backend = self
            .one_hot_cpu_backend
            .as_deref()
            .ok_or_else(|| invalid_batch("Akita setup has no prepared one-hot backend"))?;
        Ok((prover_setup, backend))
    }
}

/// Serializable public inputs for deriving backend keys.
///
/// The exact validated schedule artifacts are serialized; derived scheme
/// objects, prepared keys, and caches are rebuilt lazily after transport.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AkitaVerifierSetup {
    pub(crate) max_num_vars: usize,
    pub(crate) max_num_polys_per_commitment_group: usize,
    pub(crate) max_total_batch_polys: usize,
    pub(crate) default_layout_digest: AkitaLayoutDigest,
    pub(crate) one_hot_k: usize,
    pub(crate) schedule_artifacts: Arc<AkitaVerifierScheduleArtifacts>,
    /// Trusted host state for the single schedule row used by a guest.
    #[serde(default)]
    pub(crate) prepared: Option<PreparedVerifier>,
    #[serde(skip)]
    pub(crate) backend_cache: BackendVerifierCache,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub(crate) enum AkitaVerifierScheduleArtifacts {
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
    pub(crate) fn dense(&self) -> Option<(AkitaChunkProfile, &PreparedBytes)> {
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
        let scheme = self.one_hot_scheme()?;
        with_one_hot_family!(scheme scheme, |scheme| {
            scheme.schedules().resolve_selection(proof.selection()).and_then(|row| {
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

    /// Primes the lazy verifier cache from freshly built backend keys, so
    /// in-process setups never pay the shape→key re-derivation.
    pub(crate) fn prime_backend_cache(
        &self,
        dense: Option<AkitaBackendVerifierSetup>,
        one_hot: Option<AkitaBackendVerifierSetup>,
    ) -> Result<(), OpeningsError> {
        if let Some(dense) = dense {
            let verifier =
                with_backend_pool(|| self.dense_scheme()?.verifier(dense).map_err(invalid_setup))?;
            let _ = self.backend_cache.dense.get_or_init(|| Arc::new(verifier));
        }
        if let Some(one_hot) = one_hot {
            let scheme = self.one_hot_scheme()?;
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
            .as_ref()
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

    pub(crate) fn dense_scheme(&self) -> Result<&AkitaBackendScheme, OpeningsError> {
        let result = self.backend_cache.dense_scheme.get_or_init(|| {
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
                    AkitaBackendScheme::from_schedule_artifact(bytes, profile.witness_cfg())
                }
                CatalogSource::VerifierView(view) => {
                    TrustedScheduleCatalog::<AkitaConfig>::from_verifier_view(
                        view,
                        profile.witness_cfg(),
                    )
                    .map(AkitaCommitmentScheme::new)
                }
            }
            .map(Arc::new)
            .map_err(|error| error.to_string())
        });
        result
            .as_deref()
            .map_err(|error| OpeningsError::InvalidSetup(error.clone()))
    }

    pub(crate) fn one_hot_scheme(&self) -> Result<&AkitaOneHotBackendScheme, OpeningsError> {
        let result = self.backend_cache.one_hot_scheme.get_or_init(|| {
            if self.prepared_for(AkitaBackendFlavor::OneHot).is_none() {
                if let Some(shared) = PREPARED_VERIFIER_RESOURCES.decoded_one_hot(self) {
                    return Ok(shared);
                }
            }
            let source = self.catalog_source(AkitaBackendFlavor::OneHot)?;
            OneHotFamily::from_parts(self.one_hot_k, self.akita_chunk_profile())
                .and_then(|family| match source {
                    CatalogSource::Artifact(bytes) => {
                        AkitaOneHotBackendScheme::from_artifact(family, bytes)
                    }
                    CatalogSource::VerifierView(view) => {
                        AkitaOneHotBackendScheme::from_verifier_view(family, view)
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
            with_one_hot_family!(scheme self.one_hot_scheme()?, |scheme| {
                scheme.schedules().catalog().clone()
            }),
        )
    }

    /// Variables the one-hot backend setup covers: the exact final arity, or
    /// the largest precommitted group of this setup's grouped rows when that
    /// is larger. Akita sizes a setup only from the catalog rows whose every
    /// group fits its capacity (`SetupRequirements::from_catalog`), and an
    /// advice or committed-program object may exceed the trace group it is
    /// opened with.
    pub(crate) fn one_hot_backend_num_vars(&self) -> Result<usize, OpeningsError> {
        let largest_precommitted = with_one_hot_family!(scheme self.one_hot_scheme()?, |scheme| {
            largest_precommitted_num_vars(scheme.schedules())
        });
        Ok(self.max_num_vars.max(largest_precommitted))
    }

    pub(crate) fn dense_verifier(&self) -> Result<&AkitaVerifier<AkitaConfig>, OpeningsError> {
        if self.backend_cache.dense.get().is_none() {
            if let Some(prepared) = self.prepared_for(AkitaBackendFlavor::Dense) {
                let scheme = self.dense_scheme()?;
                let verifier = with_backend_pool(|| {
                    AkitaVerifier::for_selection(
                        prepared.backend_key()?,
                        scheme.schedules().clone(),
                        prepared.selection(),
                        Some(prepared.terminal_cache()?),
                        SetupMode::Check,
                    )
                    .map_err(invalid_setup)
                })?;
                let _ = self.backend_cache.dense.get_or_init(|| Arc::new(verifier));
            } else {
                PREPARED_VERIFIER_RESOURCES.attach(self)?;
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
    pub(crate) fn one_hot_verifier(&self) -> Result<&AkitaOneHotBackendVerifier, OpeningsError> {
        if self.backend_cache.one_hot.get().is_none() {
            if let Some(prepared) = self.prepared_for(AkitaBackendFlavor::OneHot) {
                let scheme = self.one_hot_scheme()?;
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
                PREPARED_VERIFIER_RESOURCES.attach(self)?;
            }
        }
        self.backend_cache
            .one_hot
            .get()
            .map(|verifier| &**verifier)
            .ok_or_else(|| invalid_setup("Akita verifier setup has no one-hot backend"))
    }

    /// Re-derive the flavor's backend key from the setup seed.
    pub(crate) fn derive_backend_key(
        &self,
        flavor: AkitaBackendFlavor,
    ) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
        match flavor {
            AkitaBackendFlavor::Dense => {
                let scheme = self.dense_scheme()?;
                with_backend_pool(|| {
                    let prover_setup =
                        scheme.setup_prover(self.max_num_vars, self.max_total_batch_polys)?;
                    scheme.setup_verifier(&prover_setup)
                })
                .map_err(invalid_setup)
            }
            AkitaBackendFlavor::OneHot => {
                let log_k = validate_one_hot_k(self.one_hot_k)?;
                if self.max_num_vars < log_k {
                    return Err(invalid_batch("Akita verifier setup has no one-hot backend"));
                }
                let prover_setup = one_hot_setup_prover(self, None)?;
                one_hot_setup_verifier(self, &prover_setup)
            }
        }
    }

    /// The validated catalog that resolves `flavor`'s rows, if this setup
    /// serves that flavor.
    pub(crate) fn schedule_catalog(
        &self,
        flavor: AkitaBackendFlavor,
    ) -> Result<Option<&ValidatedScheduleCatalog>, OpeningsError> {
        Ok(match flavor {
            AkitaBackendFlavor::Dense if self.schedule_artifacts.dense().is_none() => None,
            AkitaBackendFlavor::Dense => Some(self.dense_scheme()?.schedules().catalog()),
            AkitaBackendFlavor::OneHot if self.schedule_artifacts.one_hot().is_none() => None,
            AkitaBackendFlavor::OneHot => Some(with_one_hot_family!(
                scheme self.one_hot_scheme()?,
                |scheme| scheme.schedules().catalog()
            )),
        })
    }
}

/// Backend verifiers (admitted rows plus their prepared terminal matrices),
/// shared with every setup attached to the same prepared state. Derived state:
/// ignored by equality and skipped by serde; clones share the cache.
#[derive(Clone, Default)]
pub(crate) struct BackendVerifierCache {
    dense: Arc<OnceLock<Arc<AkitaVerifier<AkitaConfig>>>>,
    one_hot: Arc<OnceLock<Arc<AkitaOneHotBackendVerifier>>>,
    dense_scheme: Arc<OnceLock<Result<Arc<AkitaBackendScheme>, String>>>,
    one_hot_scheme: Arc<OnceLock<Result<Arc<AkitaOneHotBackendScheme>, String>>>,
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
            dense_scheme: Arc::clone(&self.dense_scheme),
            one_hot_scheme: Arc::clone(&self.one_hot_scheme),
            ..Self::default()
        }
    }

    pub(crate) fn decoded_dense(&self) -> Option<Arc<AkitaBackendScheme>> {
        self.dense_scheme.get()?.as_ref().ok().cloned()
    }

    pub(crate) fn decoded_one_hot(&self) -> Option<Arc<AkitaOneHotBackendScheme>> {
        self.one_hot_scheme.get()?.as_ref().ok().cloned()
    }

    /// Take `prepared`'s verifiers, which own their matrix and prefix commitments.
    pub(crate) fn adopt(&self, prepared: &Self) {
        if let Some(verifier) = prepared.dense.get() {
            let _ = self.dense.get_or_init(|| Arc::clone(verifier));
        }
        if let Some(verifier) = prepared.one_hot.get() {
            let _ = self.one_hot.get_or_init(|| Arc::clone(verifier));
        }
    }
}

impl fmt::Debug for BackendVerifierCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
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
    pub(crate) backend_flavor: AkitaBackendFlavor,
    pub(crate) layout_digest: AkitaLayoutDigest,
    pub(crate) num_vars: usize,
    pub(crate) poly_count: usize,
    pub(crate) one_hot_k: usize,
    /// Field-coefficient count of the serialized backend commitment — the
    /// deserialization context [`akita_types::Commitment`] requires.
    pub(crate) backend_coeff_len: usize,
    // `serde_bytes` on byte payloads decodes them as one copy; bincode
    // otherwise walks a `Vec<u8>` element by element, ~27 guest cycles per byte.
    #[serde(with = "serde_bytes")]
    pub(crate) serialized_backend_bytes: Vec<u8>,
}

impl jolt_openings::GroupCommitmentMetadata for AkitaCommitment {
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

impl jolt_openings::GroupSetupMetadata for AkitaVerifierSetup {
    fn max_num_vars(&self) -> usize {
        self.max_num_vars()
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

impl jolt_openings::GroupSetupMetadata for AkitaProverSetup {
    fn max_num_vars(&self) -> usize {
        self.max_num_vars()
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
        self.verifier.akita_chunk_profile().num_chunks()
    }

    fn one_hot_num_chunked_levels(&self) -> usize {
        self.verifier.akita_chunk_profile().levels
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
    pub(crate) schedule_selection: [u8; SCHEDULE_SELECTION_BYTES],
    /// Akita's argument on the standalone paths. Empty for Jolt's trace batch,
    /// whose argument is in Jolt's argument string; its verifier rejects a
    /// non-empty body.
    #[serde(with = "serde_bytes")]
    pub(crate) backend_proof: Vec<u8>,
}

impl AkitaBatchProof {
    pub(crate) fn new(selection: OpeningScheduleSelection, backend_proof: Vec<u8>) -> Self {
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

#[derive(Clone, Debug, Default)]
pub struct AkitaProverHint {
    pub(crate) commitment: AkitaCommitment,
    /// The public committed group and the backend handle retaining its exact
    /// source, produced at commit time and consumed when opening.
    pub(crate) backend: Option<(AkitaBackendCommitment, AkitaBackendHint)>,
    pub(crate) source: AkitaHintSource,
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum AkitaHintSource {
    Dense { poly_count: usize },
    OneHot { poly_count: usize, one_hot_k: usize },
    TraceOneHot { poly_count: usize, one_hot_k: usize },
}

impl Default for AkitaHintSource {
    fn default() -> Self {
        Self::Dense { poly_count: 0 }
    }
}

impl AkitaHintSource {
    pub(crate) const fn backend_flavor(self) -> AkitaBackendFlavor {
        match self {
            Self::Dense { .. } => AkitaBackendFlavor::Dense,
            Self::OneHot { .. } | Self::TraceOneHot { .. } => AkitaBackendFlavor::OneHot,
        }
    }

    pub(crate) const fn kind(self) -> &'static str {
        match self {
            Self::Dense { .. } => "dense",
            Self::OneHot { .. } => "one_hot",
            Self::TraceOneHot { .. } => "trace_one_hot",
        }
    }

    pub(crate) const fn len(self) -> usize {
        match self {
            Self::Dense { poly_count }
            | Self::OneHot { poly_count, .. }
            | Self::TraceOneHot { poly_count, .. } => poly_count,
        }
    }
}

/// `2^num_vars`, or `None` when it does not fit in `usize`.
pub(crate) fn domain_size(num_vars: usize) -> Option<usize> {
    u32::try_from(num_vars)
        .ok()
        .and_then(|shift| 1usize.checked_shl(shift))
}

#[doc(hidden)]
pub fn reverse_point(point: &[AkitaField]) -> Vec<AkitaField> {
    point.iter().rev().copied().collect()
}

pub(crate) fn one_hot_polynomial<P>(
    polynomial: &P,
    one_hot_k: usize,
) -> Result<Option<AkitaBackendOneHotPoly>, OpeningsError>
where
    P: MultilinearPoly<AkitaField> + ?Sized,
{
    if !polynomial.is_one_hot()
        || polynomial.one_hot_k() != Some(one_hot_k)
        || polynomial.one_hot_index_order() != Some(OneHotIndexOrder::RowMajor)
    {
        return Ok(None);
    }

    let indices = polynomial
        .one_hot_indices()
        .ok_or_else(|| invalid_batch("Jolt one-hot polynomial did not expose its indices"))?;
    let _ = validate_one_hot_k(one_hot_k)?;
    AkitaBackendOneHotPoly::new(one_hot_k, indices.to_vec())
        .map(Some)
        .map_err(akita_error)
}

pub(crate) fn owned_one_hot_polynomial(
    polynomial: OneHotPolynomial,
    one_hot_k: usize,
) -> Result<AkitaBackendOneHotPoly, OpeningsError> {
    if polynomial.k() != one_hot_k || polynomial.index_order() != OneHotIndexOrder::RowMajor {
        return Err(invalid_batch(format!(
            "Akita owned one-hot polynomial requires row-major K={one_hot_k}"
        )));
    }
    let _ = validate_one_hot_k(one_hot_k)?;
    AkitaBackendOneHotPoly::new(one_hot_k, polynomial.into_indices()).map_err(akita_error)
}

pub(crate) fn validate_one_hot_k(one_hot_k: usize) -> Result<usize, OpeningsError> {
    match one_hot_k {
        AKITA_ONE_HOT_K16 => Ok(4),
        AKITA_ONE_HOT_K256 => Ok(8),
        _ => Err(invalid_batch(format!(
            "Akita one-hot chunk size must be 16 or 256, got {one_hot_k}"
        ))),
    }
}

/// The one-hot backend prover setup `setup` describes, sized by
/// [`AkitaVerifierSetup::one_hot_backend_num_vars`], rejected by
/// [`check_matrix_bytes`] before generation when `matrix_byte_limit` is set.
pub(crate) fn one_hot_setup_prover(
    setup: &AkitaVerifierSetup,
    matrix_byte_limit: Option<usize>,
) -> Result<AkitaBackendProverSetup, OpeningsError> {
    let max_num_vars = setup.one_hot_backend_num_vars()?;
    let max_num_polys = setup.max_total_batch_polys;
    let scheme = setup.one_hot_scheme()?;
    with_backend_pool(|| {
        with_one_hot_family!(scheme scheme, |scheme| {
            let requirements =
                SetupRequirements::from_catalog(scheme.schedules(), max_num_vars, max_num_polys)
                    .map_err(invalid_setup)?;
            if let Some(limit) = matrix_byte_limit {
                check_matrix_bytes::<AkitaField>(
                    requirements.matrix_capacity().num_field_elements,
                    limit,
                )?;
            }
            new_prover_setup(&requirements).map_err(invalid_setup)
        })
    })
}

/// Rejects a flat public matrix of `num_field_elements` `F` elements, the
/// `matrix_capacity` that [`new_prover_setup`] generates and the setup keeps,
/// when it needs more than `limit` bytes, with
/// [`OpeningsError::SetupExceedsBudget`]. A size past `usize::MAX` is an
/// [`OpeningsError::InvalidSetup`]: no address space holds it, limit or not.
/// Nothing else the setup allocates is counted: the setup-prefix export
/// streams each required slot's commitment from that matrix through per-slot
/// buffers, and keeps the commitments and hints.
///
/// This prices generation followed by export. With Akita's
/// `disk-persistence` feature, off in this build, a cache hit returns before
/// either, so enabling it requires gating or repricing this check.
fn check_matrix_bytes<F>(num_field_elements: usize, limit: usize) -> Result<(), OpeningsError> {
    match num_field_elements.checked_mul(size_of::<F>()) {
        Some(required) if required <= limit => Ok(()),
        Some(required) => Err(OpeningsError::SetupExceedsBudget { required, limit }),
        None => Err(OpeningsError::InvalidSetup(
            "Akita setup matrix bytes overflow usize".into(),
        )),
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

pub(crate) fn one_hot_setup_verifier(
    setup: &AkitaVerifierSetup,
    prover_setup: &AkitaBackendProverSetup,
) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
    let scheme = setup.one_hot_scheme()?;
    with_backend_pool(|| {
        with_one_hot_family!(scheme scheme, |scheme| scheme
            .setup_verifier(prover_setup)
            .map_err(invalid_setup))
    })
}

pub(crate) fn dense_polynomials(
    polynomials: &[Polynomial<AkitaField>],
) -> Result<Vec<AkitaBackendDensePoly>, OpeningsError> {
    polynomials
        .iter()
        .map(|poly| {
            let evals = jolt_to_akita_evals(poly.num_vars(), poly.evals())?;
            AkitaBackendDensePoly::from_field_evals(poly.num_vars(), evals).map_err(akita_error)
        })
        .collect()
}

/// Dense evaluations retain Jolt's row-major order, just like one-hot sources.
/// Opening adapters reverse the coordinates to match Akita's variable order.
#[doc(hidden)]
pub fn jolt_to_akita_evals(
    num_vars: usize,
    jolt_evals: &[AkitaField],
) -> Result<Vec<AkitaField>, OpeningsError> {
    let Some(expected) = domain_size(num_vars) else {
        return Err(invalid_batch(format!(
            "Akita polynomial dimension {num_vars} exceeds usize bit width"
        )));
    };
    if jolt_evals.len() != expected {
        return Err(invalid_batch(format!(
            "Akita polynomial has {} evaluations but dimension {num_vars} requires {expected}",
            jolt_evals.len()
        )));
    }
    Ok(jolt_evals.to_vec())
}

/// Materializes a polynomial's evaluations in Jolt's row-major order.
/// Both dense and one-hot openings reverse coordinates at the backend boundary.
#[expect(
    clippy::indexing_slicing,
    reason = "for_each_row yields exactly 2^num_vars evaluations"
)]
pub(crate) fn akita_ordered_evaluations<P>(polynomial: &P) -> Result<Vec<AkitaField>, OpeningsError>
where
    P: MultilinearPoly<AkitaField> + ?Sized,
{
    let num_vars = polynomial.num_vars();
    if let Some(evals) = polynomial.dense_evaluations() {
        return jolt_to_akita_evals(num_vars, evals);
    }
    let Some(len) = domain_size(num_vars) else {
        return Err(invalid_batch(format!(
            "Akita polynomial dimension {num_vars} exceeds usize bit width"
        )));
    };
    let mut evals = vec![AkitaField::zero(); len];
    let mut jolt_index = 0usize;
    polynomial.for_each_row(num_vars, &mut |_, row| {
        for &eval in row {
            evals[jolt_index] = eval;
            jolt_index += 1;
        }
    });
    Ok(evals)
}

pub(crate) fn serialize_akita<T>(value: &T) -> Result<Vec<u8>, OpeningsError>
where
    T: AkitaSerialize,
{
    let mut bytes = Vec::with_capacity(value.compressed_size());
    value
        .serialize_compressed(&mut bytes)
        .map_err(akita_error)?;
    Ok(bytes)
}

pub(crate) fn deserialize_akita<T>(bytes: &[u8], ctx: &T::Context) -> Result<T, OpeningsError>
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

pub(crate) fn invalid_batch(message: impl Into<String>) -> OpeningsError {
    OpeningsError::InvalidBatch(message.into())
}

pub(crate) fn invalid_setup(error: impl ToString) -> OpeningsError {
    OpeningsError::InvalidSetup(error.to_string())
}

pub(crate) fn akita_error(error: impl ToString) -> OpeningsError {
    OpeningsError::InvalidBatch(error.to_string())
}

pub(crate) fn commit_failed(error: impl ToString) -> OpeningsError {
    OpeningsError::CommitFailed(error.to_string())
}

pub(crate) fn prove_failed(error: impl ToString) -> OpeningsError {
    OpeningsError::ProveFailed(error.to_string())
}

#[cfg(test)]
mod tests {
    #![expect(
        clippy::expect_used,
        clippy::unwrap_used,
        reason = "tests assert successful conversions and exact error text"
    )]

    use super::*;
    use akita_types::RingVec;
    use jolt_field::Ring;

    fn af(value: u64) -> AkitaField {
        AkitaField::from_u64(value)
    }

    /// A matrix at the limit passes and one element more is a budget
    /// rejection carrying both sizes; a size past `usize::MAX` is a malformed
    /// setup at every limit.
    #[test]
    fn matrix_byte_check_rejects_above_the_limit_and_past_the_address_space() {
        assert_eq!(check_matrix_bytes::<u64>(4, 32), Ok(()));
        assert_eq!(
            check_matrix_bytes::<u64>(5, 32),
            Err(OpeningsError::SetupExceedsBudget {
                required: 40,
                limit: 32
            })
        );
        assert!(matches!(
            check_matrix_bytes::<u64>(usize::MAX, usize::MAX),
            Err(OpeningsError::InvalidSetup(_))
        ));
    }

    #[test]
    fn jolt_to_akita_evals_passes_zero_var_polynomials_through() {
        let jolt = [af(99)];
        assert_eq!(
            jolt_to_akita_evals(0, &jolt).expect("constant polynomial converts"),
            vec![af(99)],
        );
    }

    #[test]
    fn dense_ordering_preserves_row_major_evaluations() {
        for num_vars in [0, 1, 3, 9, 13, 14, 15, 18] {
            // f(x) = 7 + sum_j 3^j x_j identifies each Boolean assignment.
            // Dense sources keep Jolt's high-bit-first row-major indexing.
            let weights: Vec<_> = (0..num_vars).map(|j| 3u64.pow(j as u32)).collect();
            let value = |index: usize| {
                af(7 + weights
                    .iter()
                    .enumerate()
                    .filter_map(|(j, weight)| {
                        let bit = num_vars - 1 - j;
                        ((index >> bit) & 1 == 1).then_some(*weight)
                    })
                    .sum::<u64>())
            };
            let polynomial = Polynomial::new((0..1usize << num_vars).map(value).collect());
            let ordered = akita_ordered_evaluations(&polynomial).unwrap();
            assert_eq!(ordered.len(), 1usize << num_vars);
            for (index, actual) in ordered.into_iter().enumerate() {
                assert_eq!(actual, value(index), "dimension {num_vars}, index {index}");
            }
        }
    }

    #[test]
    fn jolt_to_akita_evals_rejects_length_domain_mismatch() {
        let error = jolt_to_akita_evals(2, &[af(1), af(2), af(3)]).unwrap_err();
        assert!(matches!(error, OpeningsError::InvalidBatch(_)));
        assert_eq!(
            error.to_string(),
            "invalid batch opening: Akita polynomial has 3 evaluations but dimension 2 requires 4",
        );
    }

    #[test]
    fn jolt_to_akita_evals_rejects_dimension_beyond_usize_width() {
        let error = jolt_to_akita_evals(usize::BITS as usize, &[]).unwrap_err();
        assert!(matches!(error, OpeningsError::InvalidBatch(_)));
        assert_eq!(
            error.to_string(),
            format!(
                "invalid batch opening: Akita polynomial dimension {} exceeds usize bit width",
                usize::BITS
            ),
        );
    }

    /// Jolt uses high-bit-first coordinates and Akita uses low-bit-first
    /// coordinates. Keep the table and reverse only the opening point.
    #[test]
    fn row_major_evals_and_reversed_point_preserve_mle_evaluation() {
        fn mle(evals: &[AkitaField], point: &[AkitaField], little_endian: bool) -> AkitaField {
            let one = af(1);
            let mut acc = af(0);
            for (index, &eval) in evals.iter().enumerate() {
                let mut weight = one;
                for (variable, &coordinate) in point.iter().enumerate() {
                    let bit_index = if little_endian {
                        variable
                    } else {
                        point.len() - 1 - variable
                    };
                    let bit = (index >> bit_index) & 1;
                    weight *= if bit == 1 {
                        coordinate
                    } else {
                        one - coordinate
                    };
                }
                acc += weight * eval;
            }
            acc
        }

        let evals: Vec<AkitaField> = (0..8).map(|value| af(100 + 7 * value)).collect();
        let point = vec![af(3), af(17), af(29)];
        let retained = jolt_to_akita_evals(3, &evals).expect("well-formed evaluations convert");

        assert_eq!(retained, evals);
        assert_eq!(
            mle(&retained, &reverse_point(&point), true),
            mle(&evals, &point, false),
        );
        // Asymmetric coordinates ensure omitting the point reversal fails.
        assert_ne!(mle(&retained, &point, true), mle(&evals, &point, false),);
    }

    struct HugeDimensionPoly;

    impl MultilinearPoly<AkitaField> for HugeDimensionPoly {
        fn num_vars(&self) -> usize {
            usize::BITS as usize
        }

        fn evaluate(&self, _point: &[AkitaField]) -> AkitaField {
            unreachable!("the dimension check rejects before any evaluation")
        }

        fn for_each_row(&self, _sigma: usize, _f: &mut dyn FnMut(usize, &[AkitaField])) {
            unreachable!("the dimension check rejects before any row is streamed")
        }
    }

    #[test]
    fn akita_ordered_evaluations_rejects_unrepresentable_domains() {
        let err = akita_ordered_evaluations(&HugeDimensionPoly)
            .expect_err("2^64 evaluation domain must overflow");
        assert!(
            matches!(&err, OpeningsError::InvalidBatch(message) if message.contains("bit width")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn deserialize_akita_rejects_trailing_bytes() {
        // The wire form carries coefficients only, so the fixture stays D-free.
        let payload = AkitaBackendCommitmentPayload::new(RingVec::from_coeffs(
            (1..=64).map(AkitaField::from_u64).collect(),
        ));
        let coeff_len = payload.rows().coeff_len();
        let mut bytes = serialize_akita(&payload).expect("payload serializes");
        let roundtrip: AkitaBackendCommitmentPayload =
            deserialize_akita(&bytes, &coeff_len).expect("exact bytes deserialize");
        assert_eq!(roundtrip, payload);

        bytes.push(0);
        let err = deserialize_akita::<AkitaBackendCommitmentPayload>(&bytes, &coeff_len)
            .expect_err("trailing bytes must be rejected");
        assert!(
            matches!(&err, OpeningsError::InvalidBatch(message) if message.contains("trailing bytes")),
            "unexpected error: {err}"
        );
    }
}

#[cfg(test)]
mod setup_tests;
