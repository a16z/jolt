//! Return allocator-retained pages to the OS at memory lifetime boundaries.

use std::any::Any;
#[cfg(any(test, feature = "parallel", feature = "metal"))]
use std::io::Result as IoResult;
#[cfg(feature = "parallel")]
use std::sync::Condvar;
use std::sync::{Mutex, PoisonError};
use std::thread::JoinHandle;

static BACKGROUND_THREADS: Mutex<Vec<JoinHandle<()>>> = Mutex::new(Vec::new());

fn unwind_if_safe(panic: Option<Box<dyn Any + Send>>) {
    if let Some(payload) = panic {
        if !std::thread::panicking() {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(any(test, feature = "parallel", feature = "metal"))]
pub(crate) fn track_background_thread(worker: IoResult<JoinHandle<()>>) {
    let Ok(worker) = worker else { return };
    let first_panic = {
        let mut pending = BACKGROUND_THREADS
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut first_panic = None;
        let mut i = 0;
        while i < pending.len() {
            if pending[i].is_finished() {
                if let Err(p) = pending.swap_remove(i).join() {
                    first_panic = first_panic.or(Some(p));
                }
            } else {
                i += 1;
            }
        }
        pending.push(worker);
        first_panic
    };
    unwind_if_safe(first_panic);
}

#[cfg(feature = "parallel")]
static BACKGROUND_DROPS: (Mutex<usize>, Condvar) = (Mutex::new(0), Condvar::new());

#[cfg(feature = "parallel")]
struct PendingDrop;

#[cfg(feature = "parallel")]
impl Drop for PendingDrop {
    fn drop(&mut self) {
        let mut count = BACKGROUND_DROPS
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *count -= 1;
        if *count == 0 {
            BACKGROUND_DROPS.1.notify_all();
        }
    }
}

/// Queue destruction on Rayon; without parallel execution, drop on the caller.
pub fn drop_in_background_thread<T: Send + 'static>(data: T) {
    #[cfg(feature = "parallel")]
    {
        *BACKGROUND_DROPS
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner) += 1;
        let pending = (data, PendingDrop);
        rayon::spawn(move || drop(pending));
    }
    #[cfg(not(feature = "parallel"))]
    drop(data);
}

/// Blocks until every queued background drop and tracked background thread finishes.
pub fn wait_for_background_work() {
    let mut first_panic = None;
    loop {
        #[cfg(feature = "parallel")]
        {
            let guard = BACKGROUND_DROPS
                .0
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            drop(BACKGROUND_DROPS.1.wait_while(guard, |c| *c != 0));
        }
        let pending = std::mem::take(
            &mut *BACKGROUND_THREADS
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if pending.is_empty() {
            break;
        }
        for worker in pending {
            if let Err(p) = worker.join() {
                first_panic = first_panic.or(Some(p));
            }
        }
    }
    unwind_if_safe(first_panic);
}

#[cfg(target_os = "macos")]
extern "C" {
    fn malloc_zone_pressure_relief(zone: *mut core::ffi::c_void, goal: usize) -> usize;
}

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

const PURGE_MIN_LOG_T: usize = 22;

/// Purge after a large allocation generation dies.
pub fn purge_retained_memory(log_t: usize) {
    if !cfg!(feature = "metal") && log_t >= PURGE_MIN_LOG_T {
        let _ = release_retained_memory();
    }
}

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

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex, PoisonError};
    use std::thread::{self, Builder, JoinHandle};
    use std::time::Duration;

    use super::{track_background_thread, wait_for_background_work, BACKGROUND_THREADS};

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    struct SignalOnDrop(Arc<(Mutex<bool>, Condvar)>);

    impl Drop for SignalOnDrop {
        fn drop(&mut self) {
            let (lock, cv) = &*self.0;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cv.notify_all();
        }
    }

    #[test]
    fn background_thread_tracking_joins_live_workers_across_panics() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
        wait_for_background_work();

        let start = Arc::new((Mutex::new(false), Condvar::new()));
        let w1_unwound = Arc::new((Mutex::new(false), Condvar::new()));
        let w2_done = Arc::new(AtomicBool::new(false));
        let start_w1 = Arc::clone(&start);
        let unwound_w1 = Arc::clone(&w1_unwound);
        track_background_thread(Builder::new().spawn(move || {
            let (lock, cv) = &*start_w1;
            let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
            drop(cv.wait_while(guard, |go| !*go));
            let _signal = SignalOnDrop(unwound_w1);
            resume_unwind(Box::new("worker 1 panic"));
        }));
        let unwound_w2 = Arc::clone(&w1_unwound);
        let d2 = Arc::clone(&w2_done);
        track_background_thread(Builder::new().spawn(move || {
            let (lock, cv) = &*unwound_w2;
            let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
            drop(cv.wait_while(guard, |done| !*done));
            thread::sleep(Duration::from_millis(20));
            d2.store(true, Ordering::Release);
        }));
        {
            let (lock, cv) = &*start;
            *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
            cv.notify_all();
        }
        assert!(catch_unwind(AssertUnwindSafe(wait_for_background_work)).is_err());
        assert!(w2_done.load(Ordering::Acquire));

        track_background_thread(Builder::new().spawn(|| resume_unwind(Box::new("prior panic"))));
        while !BACKGROUND_THREADS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .all(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        let w3_done = Arc::new(AtomicBool::new(false));
        let d3 = Arc::clone(&w3_done);
        let w3 = Builder::new().spawn(move || {
            thread::sleep(Duration::from_millis(20));
            d3.store(true, Ordering::Release);
        });
        assert!(catch_unwind(AssertUnwindSafe(move || track_background_thread(w3))).is_err());
        wait_for_background_work();
        assert!(w3_done.load(Ordering::Acquire));
    }
}
