#[cfg(all(feature = "metal", target_os = "macos"))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::{collections::BTreeMap, sync::Arc, sync::OnceLock};

#[cfg(feature = "parallel")]
use std::cell::Cell;

use crate::configs::{JoltDenseBounded, JoltDenseFull};
use crate::deferred::InheritedSetupClaims;
use crate::AkitaScheduleArtifacts;
use akita_config::{CommitmentConfig, SetupRequirements};
use akita_params::{GroupCommitPhaseParams, SetupMatrixCapacity};
use akita_pcs::{
    new_prover_setup, AkitaCommitmentScheme, AkitaError, AkitaProverSetup as BackendProverSetup,
    CommitmentHandle, CpuBackend, DensePoly, OneHotPoly,
};
use akita_prover::backend::SetupBatchBackend;
use akita_types::setup_claims::{SetupBatchMemory, SetupPolynomialId, SetupQuery};
use akita_types::{derive_public_matrix_prefix, AkitaExpandedSetup, NttTransformDomain};
use jolt_akita_verifier::one_hot_family::with_one_hot_family;
use jolt_field::Zero;
use jolt_openings::{GroupSetupMetadata, OpeningsError};
use jolt_poly::{MultilinearPoly, OneHotIndexOrder, OneHotPolynomial, Polynomial};

pub(crate) use jolt_akita_verifier::adapters::{
    akita_error, domain_size, invalid_batch, invalid_setup, reverse_point, serialize_akita,
    validate_one_hot_k, AkitaBackendCommitment, AkitaBackendFlavor, AkitaBackendVerifierSetup,
    AkitaBatchProof, AkitaCommitment, AkitaConfig, AkitaField, AkitaLayoutDigest, AkitaSetupFlavor,
    AkitaSetupParams, AkitaVerifierSetup,
};
#[cfg(feature = "parallel")]
use jolt_akita_verifier::pool::build_backend_pool;
pub(crate) use jolt_akita_verifier::pool::with_backend_pool;
#[cfg(feature = "parallel")]
use rayon::ThreadPool;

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

pub(crate) type AkitaBackendHint = CommitmentHandle<AkitaField, AkitaBackendExtField>;
pub(crate) type AkitaBackendDensePoly = DensePoly<AkitaField>;
pub(crate) type AkitaBackendOneHotPoly = OneHotPoly<AkitaField, u8>;
/// The owning CPU backend: prepared setup transforms plus every commitment
/// handle's source. Handles only prove on the backend that committed them.
pub(crate) type AkitaBackend = CpuBackend<AkitaField, AkitaBackendExtField>;
pub(crate) type AkitaBackendProverSetup = BackendProverSetup<AkitaField>;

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
        let _ = jolt_akita_verifier::pool::backend_pool();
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
// SAFETY: `install` returns after the fold does, and Akita touches the fold's state
// only after the scope returns (`RECURSIVE_FOLD_SCOPE` contract). The state's only
// thread-scoped parts, checked-hint sessions and `logging-transcript`, are unused here.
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

pub(crate) fn with_prover_backend_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(feature = "parallel")]
    if ON_BESIDE_POOL.with(Cell::get) {
        return f();
    }
    with_backend_pool(f)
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

/// A backend over the one-hot public matrix that only holds its built
/// transforms across proofs; it never proves.
#[cfg(all(feature = "metal", target_os = "macos"))]
struct RetainedPublicMatrix {
    generation: u64,
    holder: AkitaBackend,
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
                    .bounded_dense_catalog()
                    .map(AkitaCommitmentScheme::new)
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
        self.verifier.clear_one_hot_backend();
        self.one_hot_cpu_backend = Some(Arc::new(backend));
        self.one_hot_backend_prover_setup = Some(Arc::new(prover));
        #[cfg(all(feature = "metal", target_os = "macos"))]
        {
            self.verified_matrix_generation = OnceLock::new();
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
            crate::metal::digit_range::offer(backend);
            crate::metal::relation_prefix::offer(backend);
        }
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let retained = self.one_hot_cpu_backend.as_deref().and_then(|backend| {
            let previous = LAST_PUBLIC_MATRIX
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()?;
            match backend.adopt_shared_transforms(&previous.holder) {
                Ok(matched) => matched.then_some(previous),
                Err(error) => {
                    tracing::debug!(%error, "resident matrix reuse skipped");
                    None
                }
            }
        });
        let backends: Vec<&AkitaBackend> = self.cpu_backends().collect();
        #[cfg(all(feature = "metal", target_os = "macos"))]
        let (skip_overlap, adopted) = (
            retained.is_some(),
            retained.as_ref().and(self.one_hot_cpu_backend.as_deref()),
        );
        #[cfg(not(all(feature = "metal", target_os = "macos")))]
        let (skip_overlap, adopted) = (true, None::<&AkitaBackend>);
        let prewarm_cpu = || {
            for &backend in &backends {
                for ring_d in WARM_NTT_RING_DIMENSIONS {
                    let (max_ring_elements, sequential) = if ring_d == 64 {
                        (WARM_NTT_64_ELEMENTS, skip_overlap)
                    } else {
                        // An adopted backend already holds these slots, so a second
                        // thread would only spawn to find them cached.
                        (
                            usize::MAX,
                            adopted.is_some_and(|adopted| std::ptr::eq(adopted, backend)),
                        )
                    };
                    let pre = |d| backend.prewarm_shared_ntt_prefix(ring_d, d, max_ring_elements);
                    let result = if sequential {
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
        // A match keeps the previous holder, so this window frees no matrix.
        #[cfg(all(feature = "metal", target_os = "macos"))]
        if let Ok((setup, backend)) = self.one_hot_backend() {
            let retained = match retained {
                Some(previous) => Ok(previous),
                None => AkitaBackend::new(Arc::clone(&setup.expanded)).and_then(|holder| {
                    let _ = holder.adopt_shared_transforms(backend)?;
                    Ok(RetainedPublicMatrix {
                        generation: NEXT_MATRIX_GENERATION.fetch_add(1, Ordering::Relaxed),
                        holder,
                    })
                }),
            };
            match retained {
                Ok(retained) => {
                    let generation = retained.generation;
                    *LAST_PUBLIC_MATRIX
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner) = Some(retained);
                    if self.verified_matrix_generation.set(generation).is_err() {}
                }
                Err(error) => tracing::debug!(%error, "resident matrix holder skipped"),
            }
        }
        RESIDENT_NTT_CACHES.store(true, Ordering::Relaxed);
        self
    }

    /// Hands the transforms the one-hot backend built while proving, such as
    /// the tiled commit matrix, to the resident holder, so the next proof over
    /// the same matrix adopts them instead of rebuilding them in its window.
    #[cfg(all(feature = "metal", target_os = "macos"))]
    pub(crate) fn retain_proving_transforms(&self) {
        let Ok((_, backend)) = self.one_hot_backend() else {
            return;
        };
        let resident = LAST_PUBLIC_MATRIX
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(retained) = resident.as_ref() {
            if let Err(error) = retained.holder.adopt_shared_transforms(backend) {
                tracing::debug!(%error, "resident matrix refresh skipped");
            }
        }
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

impl GroupSetupMetadata for AkitaProverSetup {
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

/// The one-hot backend prover setup `setup` describes, sized by
/// [`AkitaVerifierSetup::one_hot_backend_num_vars`], rejected by
/// [`check_matrix_bytes`] before generation when `matrix_byte_limit` is set.
pub(crate) fn one_hot_setup_prover(
    setup: &AkitaVerifierSetup,
    matrix_byte_limit: Option<usize>,
) -> Result<AkitaBackendProverSetup, OpeningsError> {
    let max_num_vars = setup.one_hot_backend_num_vars()?;
    let max_num_polys = setup.max_total_batch_polys;
    let scheme = setup.typed_one_hot_catalog()?;
    with_backend_pool(|| {
        with_one_hot_family!(scheme scheme, |scheme| {
            let requirements =
                SetupRequirements::from_catalog(scheme, max_num_vars, max_num_polys)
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

pub(crate) fn one_hot_setup_verifier(
    setup: &AkitaVerifierSetup,
    prover_setup: &AkitaBackendProverSetup,
) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
    let _ = setup.typed_one_hot_catalog()?;
    backend_verifier_setup(prover_setup)
}

pub(crate) fn backend_verifier_setup(
    prover_setup: &AkitaBackendProverSetup,
) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
    let capacity = SetupMatrixCapacity {
        num_field_elements: prover_setup.expanded.shared_matrix().num_field_elements(),
    };
    with_backend_pool(|| prover_setup.to_verifier_setup(capacity)).map_err(invalid_setup)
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
    use jolt_akita_verifier::adapters::{deserialize_akita, AkitaBackendCommitmentPayload};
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
