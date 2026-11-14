//! Return allocator-retained pages to the OS at memory lifetime boundaries.

use std::sync::OnceLock;

#[cfg(unix)]
pub mod retained;

/// Queue destruction on Rayon; without parallel execution, drop on the caller.
pub fn drop_in_background_thread<T: Send + 'static>(data: T) {
    #[cfg(feature = "parallel")]
    rayon::spawn(move || drop(data));
    #[cfg(not(feature = "parallel"))]
    drop(data);
}

#[cfg(target_os = "macos")]
extern "C" {
    /// NULL zone targets all zones; zero goal releases as much as possible.
    fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
}

/// Evict macOS libmalloc's 64-slot large-allocation cache. Untouched 9 MiB
/// blocks enter the cache without adding RSS and displace retained prover
/// regions; 128 slots covers the ring twice.
#[cfg(target_os = "macos")]
fn pump_large_cache() {
    const PUMP_SLOTS: usize = 128;
    const PUMP_BYTES: usize = 9 << 20;

    let mut slots = [core::ptr::null_mut::<core::ffi::c_void>(); PUMP_SLOTS];
    for slot in &mut slots {
        // SAFETY: the allocation is never dereferenced and is freed below.
        *slot = unsafe { libc::malloc(PUMP_BYTES) };
    }
    for slot in slots {
        // SAFETY: `slot` came from `malloc`; `free` also accepts NULL.
        unsafe { libc::free(slot) };
    }
}

/// Page faults this process has taken that needed no I/O: first touches of
/// fresh pages. `None` where the platform does not report them.
pub fn minor_page_faults() -> Option<u64> {
    #[cfg(unix)]
    {
        let mut usage = core::mem::MaybeUninit::<libc::rusage>::zeroed();
        // SAFETY: `usage` is a writable `rusage` for the call to fill.
        let status = unsafe { libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr()) };
        // SAFETY: a zero status means `getrusage` initialized the struct.
        (status == 0).then(|| unsafe { usage.assume_init() }.ru_minflt.unsigned_abs())
    }
    #[cfg(not(unix))]
    {
        None
    }
}

const PURGE_MIN_LOG_T: usize = 22;

/// Purge after a large allocation generation dies.
///
/// `JOLT_KEEP_RETAINED_MEMORY=1` skips the purge. The allocator then keeps
/// freed regions resident and hands them to later stages, which trades a
/// higher peak footprint for fewer page faults on trace-sized allocations.
pub fn purge_retained_memory(log_t: usize) {
    static KEEP: OnceLock<bool> = OnceLock::new();
    let keep = *KEEP.get_or_init(|| {
        std::env::var_os("JOLT_KEEP_RETAINED_MEMORY").is_some_and(|value| value == "1")
    });
    if log_t >= PURGE_MIN_LOG_T && !keep {
        let _ = release_retained_memory();
    }
}

/// Return allocator-retained pages to the OS. Only macOS pressure relief
/// reports a byte count.
fn release_retained_memory() -> usize {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: NULL zone and zero goal are valid; no Rust pointer is passed.
        let relieved = unsafe { malloc_zone_pressure_relief(core::ptr::null_mut(), 0) };
        pump_large_cache();
        tracing::debug!(bytes_relieved = relieved, "released retained memory");
        relieved
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        // SAFETY: no preconditions; trims the main arena's retained memory.
        let released = unsafe { libc::malloc_trim(0) };
        tracing::debug!(released, "malloc_trim");
        0
    }
    #[cfg(not(any(target_os = "macos", all(target_os = "linux", target_env = "gnu"))))]
    {
        0
    }
}
