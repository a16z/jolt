//! The test binary's heap accounting, for tests that bound the bytes a
//! kernel step holds.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
#[cfg(feature = "parallel")]
use std::sync::OnceLock;
use std::sync::{Mutex, PoisonError};

#[cfg(feature = "parallel")]
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};

/// Live and peak heap delta for the single active [`peak_above_start`] scope
/// (its calling thread and, under `parallel`, its dedicated Rayon pool), with
/// a reallocation counted as its new buffer beside the old one.
struct CountingAllocator;

static MEASURING: AtomicBool = AtomicBool::new(false);
static DELTA: AtomicIsize = AtomicIsize::new(0);
static PEAK: AtomicIsize = AtomicIsize::new(0);
static SCOPE_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static TRACKED: Cell<bool> = const { Cell::new(false) };
}

impl CountingAllocator {
    fn is_tracked() -> bool {
        MEASURING.load(Ordering::Relaxed) && TRACKED.try_with(Cell::get).unwrap_or(false)
    }

    fn add(bytes: usize) {
        if !Self::is_tracked() {
            return;
        }
        let delta = DELTA.fetch_add(bytes as isize, Ordering::Relaxed) + bytes as isize;
        let _ = PEAK.fetch_max(delta, Ordering::Relaxed);
    }

    fn sub(bytes: usize) {
        if !Self::is_tracked() {
            return;
        }
        let _ = DELTA.fetch_sub(bytes as isize, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards its request unchanged to `System`, which
// upholds the `GlobalAlloc` contract; the counters only observe sizes.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        Self::add(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        Self::add(layout.size());
        // SAFETY: the caller upholds `GlobalAlloc::alloc_zeroed`'s contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: the caller upholds `GlobalAlloc::dealloc`'s contract.
        unsafe { System.dealloc(ptr, layout) };
        Self::sub(layout.size());
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        Self::add(new_size);
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract.
        let moved = unsafe { System.realloc(ptr, layout, new_size) };
        Self::sub(if moved.is_null() {
            new_size
        } else {
            layout.size()
        });
        moved
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct TrackGuard;

impl TrackGuard {
    fn enter() -> Self {
        DELTA.store(0, Ordering::Relaxed);
        PEAK.store(0, Ordering::Relaxed);
        TRACKED.with(|flag| flag.set(true));
        MEASURING.store(true, Ordering::Release);
        Self
    }
}

impl Drop for TrackGuard {
    fn drop(&mut self) {
        MEASURING.store(false, Ordering::Release);
        TRACKED.with(|flag| flag.set(false));
    }
}

#[cfg(feature = "parallel")]
fn measured_pool() -> Result<&'static ThreadPool, String> {
    static POOL: OnceLock<Result<ThreadPool, ThreadPoolBuildError>> = OnceLock::new();
    POOL.get_or_init(|| {
        ThreadPoolBuilder::new()
            .start_handler(|_| TRACKED.with(|flag| flag.set(true)))
            .build()
            .inspect(|pool| {
                let _ = pool.broadcast(|_| ());
            })
    })
    .as_ref()
    .map_err(ToString::to_string)
}

/// `run`'s result and the most bytes it held at once beyond those live
/// when it started. Accounting is scoped to the calling thread and (under
/// `parallel`) a dedicated tracked Rayon pool, serialized only across callers
/// of [`peak_above_start`], so sibling tests running concurrently under
/// `cargo test` cannot skew the peak.
pub(crate) fn peak_above_start<R: Send>(
    run: impl FnOnce() -> R + Send,
) -> Result<(R, usize), String> {
    let _scope = SCOPE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    #[cfg(feature = "parallel")]
    let pool = measured_pool()?;
    let guard = TrackGuard::enter();
    #[cfg(feature = "parallel")]
    let result = pool.install(run);
    #[cfg(not(feature = "parallel"))]
    let result = run();
    drop(guard);
    Ok((result, PEAK.load(Ordering::Acquire).max(0) as usize))
}
