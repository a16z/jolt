//! Return allocator-retained pages to the OS at memory lifetime boundaries.

use std::any::Any;
#[cfg(any(test, feature = "parallel"))]
use std::io::Result as IoResult;
use std::sync::atomic::{AtomicBool, Ordering};
#[cfg(feature = "parallel")]
use std::sync::Condvar;
use std::sync::{Mutex, PoisonError};
use std::thread::JoinHandle;

struct BackgroundWork {
    threads: Mutex<Vec<JoinHandle<()>>>,
    drain: Mutex<()>,
    #[cfg(feature = "parallel")]
    drops: (Mutex<usize>, Condvar),
}

static BACKGROUND: BackgroundWork = BackgroundWork::new();

impl BackgroundWork {
    const fn new() -> Self {
        Self {
            threads: Mutex::new(Vec::new()),
            drain: Mutex::new(()),
            #[cfg(feature = "parallel")]
            drops: (Mutex::new(0), Condvar::new()),
        }
    }

    #[cfg(any(test, feature = "parallel"))]
    fn track(&self, worker: IoResult<JoinHandle<()>>) {
        let Ok(worker) = worker else { return };
        let first_panic = {
            let mut pending = self.threads.lock().unwrap_or_else(PoisonError::into_inner);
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

    fn wait(&self) {
        // Joining temporarily removes live workers from the registry. Other waiters
        // must not interpret the emptied registry as completion.
        let drain = self.drain.lock().unwrap_or_else(PoisonError::into_inner);
        let mut first_panic = None;
        loop {
            #[cfg(feature = "parallel")]
            {
                let guard = self.drops.0.lock().unwrap_or_else(PoisonError::into_inner);
                drop(self.drops.1.wait_while(guard, |c| *c != 0));
            }
            let pending =
                std::mem::take(&mut *self.threads.lock().unwrap_or_else(PoisonError::into_inner));
            if pending.is_empty() {
                break;
            }
            for worker in pending {
                if let Err(p) = worker.join() {
                    first_panic = first_panic.or(Some(p));
                }
            }
        }
        drop(drain);
        unwind_if_safe(first_panic);
    }
}

fn unwind_if_safe(panic: Option<Box<dyn Any + Send>>) {
    if let Some(payload) = panic {
        if !std::thread::panicking() {
            std::panic::resume_unwind(payload);
        }
    }
}

#[cfg(feature = "parallel")]
pub(crate) fn track_background_thread(worker: IoResult<JoinHandle<()>>) {
    BACKGROUND.track(worker);
}

#[cfg(feature = "parallel")]
struct PendingDrop;

#[cfg(feature = "parallel")]
impl Drop for PendingDrop {
    fn drop(&mut self) {
        let mut count = BACKGROUND
            .drops
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        *count -= 1;
        if *count == 0 {
            BACKGROUND.drops.1.notify_all();
        }
    }
}

/// Queue destruction on Rayon; without parallel execution, drop on the caller.
pub fn drop_in_background_thread<T: Send + 'static>(data: T) {
    #[cfg(feature = "parallel")]
    {
        *BACKGROUND
            .drops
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
/// Call outside Rayon workers and tracked jobs: a worker may be needed to
/// run a pending drop, and a tracked job cannot wait for itself.
pub fn wait_for_background_work() {
    BACKGROUND.wait();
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

static PURGE_DISABLED: AtomicBool = AtomicBool::new(false);

/// Makes [`purge_retained_memory`] a no-op for the rest of the process, for a
/// process whose global allocator retains freed pages by design: the purge
/// reaches only the system allocator.
pub fn disable_retained_memory_purge() {
    PURGE_DISABLED.store(true, Ordering::Relaxed);
}

/// Purge after a large allocation generation dies, unless
/// [`disable_retained_memory_purge`] was called.
pub fn purge_retained_memory(log_t: usize) {
    if log_t >= PURGE_MIN_LOG_T && !PURGE_DISABLED.load(Ordering::Relaxed) {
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
    use std::sync::mpsc::channel;
    use std::sync::{PoisonError, TryLockError};
    use std::thread::{self, Builder, JoinHandle};

    use super::BackgroundWork;

    #[test]
    fn waiter_holds_drain_while_joining_taken_workers() {
        let work = BackgroundWork::new();
        let (panic_now, before_panic) = channel();
        work.track(Builder::new().spawn(move || {
            assert!(before_panic.recv().is_ok());
            resume_unwind(Box::new("worker panic"));
        }));
        let (release, blocked) = channel();
        work.track(Builder::new().spawn(move || {
            assert!(blocked.recv().is_ok());
        }));

        thread::scope(|scope| {
            let first = scope.spawn(|| catch_unwind(AssertUnwindSafe(|| work.wait())));
            while !work
                .threads
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .is_empty()
            {
                thread::yield_now();
            }
            assert!(panic_now.send(()).is_ok());
            let drain_held = matches!(work.drain.try_lock(), Err(TryLockError::WouldBlock));
            assert!(release.send(()).is_ok());
            assert!(matches!(first.join(), Ok(Err(_))));
            assert!(drain_held, "the registry was emptied outside the drain");
        });
    }

    #[test]
    fn tracking_registers_new_worker_before_propagating_finished_panic() {
        let work = BackgroundWork::new();
        work.track(Builder::new().spawn(|| resume_unwind(Box::new("finished worker panic"))));
        while !work
            .threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .all(JoinHandle::is_finished)
        {
            thread::yield_now();
        }
        let (release, blocked) = channel();
        let next = Builder::new().spawn(move || {
            assert!(blocked.recv().is_ok());
        });
        let reaped = catch_unwind(AssertUnwindSafe(|| work.track(next)));
        let registered = work
            .threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        assert!(release.send(()).is_ok());
        work.wait();
        assert!(reaped.is_err());
        assert_eq!(registered, 1);
    }
}
