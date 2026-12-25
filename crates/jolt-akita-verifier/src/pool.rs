#[cfg(feature = "parallel")]
use std::{
    cell::Cell,
    error::Error,
    io::{Error as IoError, ErrorKind},
    num::NonZeroUsize,
    sync::OnceLock,
};

#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

/// Worker stack size for [`with_backend_pool`]. Stacks are lazily committed,
/// so oversizing costs virtual address space only.
#[cfg(feature = "parallel")]
const BACKEND_WORKER_STACK_BYTES: usize = 64 * 1024 * 1024;

#[cfg(feature = "parallel")]
thread_local! {
    static IN_VERIFIER_POOL: Cell<bool> = const { Cell::new(false) };
}

/// Run the entire verifier under `ThreadPool::install` for fixed-thread
/// benchmarks. Nested backend calls stay on these workers so the requested
/// count covers both the caller's replay and Akita's parallel kernels.
#[cfg(feature = "parallel")]
#[doc(hidden)]
pub fn verifier_pool(threads: NonZeroUsize) -> Result<ThreadPool, ThreadPoolBuildError> {
    ThreadPoolBuilder::new()
        .num_threads(threads.get())
        .stack_size(BACKEND_WORKER_STACK_BYTES)
        .start_handler(|_| IN_VERIFIER_POOL.set(true))
        .build()
}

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
pub fn with_backend_pool<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(not(feature = "parallel"))]
    return f();
    #[cfg(feature = "parallel")]
    if IN_VERIFIER_POOL.get() {
        return f();
    }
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
