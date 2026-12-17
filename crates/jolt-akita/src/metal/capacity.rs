use std::any::Any;
use std::fmt::Display;
use std::mem::{size_of, size_of_val};
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use akita_error::AkitaError;
use bytemuck::NoUninit;
use jolt_field::Zero;
use jolt_metal::runtime::{
    Binding, BorrowedReadOnlyBuffer, Device, DeviceBuffer, LibrarySpec, PinnedReadOnlyBuffer,
    ShaderLibrary,
};
use jolt_metal::{ErrorClass, MetalError};

use crate::AkitaField;

pub(crate) fn metal_error(context: &str, error: impl Display) -> AkitaError {
    AkitaError::InvalidSetup(format!("{context}: {error}"))
}

pub(crate) fn compile_metal_library(spec: &LibrarySpec) -> Result<(Device, ShaderLibrary), String> {
    let device = Device::system_default().map_err(|e| e.to_string())?;
    let library = ShaderLibrary::compile(&device, spec).map_err(|e| e.to_string())?;
    Ok((device, library))
}

fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) fn recycle_bounded<T>(
    pool: &Mutex<Vec<T>>,
    item: T,
    max: usize,
    size: impl Fn(&T) -> usize,
) {
    if let Ok(mut guard) = pool.lock() {
        if guard.len() < max {
            guard.push(item);
        } else if let Some(smallest) = guard
            .iter_mut()
            .filter(|e| size(e) < size(&item))
            .min_by_key(|e| size(e))
        {
            *smallest = item;
        }
    }
}

pub(crate) fn optional_allocation<T>(
    allocate: impl FnOnce() -> Result<T, MetalError>,
) -> Result<Option<T>, MetalError> {
    match allocate() {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.class() == ErrorClass::Capacity => Ok(None),
        Err(error) => Err(error),
    }
}

struct CachedPinned<T> {
    ptr: usize,
    len: usize,
    backing_bytes: usize,
    buffer: PinnedReadOnlyBuffer<T>,
}

/// # Safety
///
/// `ptr` must be 16 KiB-aligned, backed by `backing_bytes` initialized immutable
/// bytes of one allocation (a multiple of 16 KiB) covering `len` elements, and
/// `cache` must drop strictly before that backing allocation is mutated or freed.
#[expect(
    unsafe_code,
    reason = "cached zero-copy wrap tied to caller's backing-allocation drop order"
)]
unsafe fn cached_pinned<'a, T: NoUninit + Send + Sync + 'static>(
    device: &Device,
    ptr: *const T,
    len: usize,
    backing_bytes: usize,
    cache: &'a OnceLock<Box<dyn Any + Send + Sync>>,
) -> Result<Option<&'a PinnedReadOnlyBuffer<T>>, MetalError> {
    let ptr_addr = ptr as usize;
    let lookup = || {
        cache
            .get()
            .and_then(|e| e.downcast_ref::<CachedPinned<T>>())
            .filter(|c| c.ptr == ptr_addr && c.len == len && c.backing_bytes == backing_bytes)
            .map(|c| &c.buffer)
    };
    if let Some(buf) = lookup() {
        return Ok(Some(buf));
    }
    let Some(buffer) = optional_allocation(|| {
        // SAFETY: caller upholds page alignment, byte extent, immutability, and drop order.
        unsafe { PinnedReadOnlyBuffer::from_page_aligned_raw(device, ptr, len, backing_bytes) }
    })?
    else {
        return Ok(None);
    };
    drop(cache.set(Box::new(CachedPinned {
        ptr: ptr_addr,
        len,
        backing_bytes,
        buffer,
    })));
    Ok(lookup())
}

/// # Safety
///
/// `storage.as_ptr()` must be 16 KiB-aligned, backed by `backing_bytes`
/// initialized immutable bytes of one allocation (a multiple of 16 KiB), and
/// `cache` must drop strictly before the backing allocation is mutated or freed.
#[expect(
    unsafe_code,
    reason = "cached zero-copy wrap tied to PageAlignedBuffer drop order"
)]
pub(crate) unsafe fn cached_pinned_u8<'a>(
    device: &Device,
    storage: &[u8],
    backing_bytes: usize,
    cache: &'a OnceLock<Box<dyn Any + Send + Sync>>,
) -> Result<Option<&'a PinnedReadOnlyBuffer<u8>>, MetalError> {
    // SAFETY: caller upholds page alignment, backing_bytes, immutability, and drop order.
    unsafe {
        cached_pinned(
            device,
            storage.as_ptr(),
            backing_bytes,
            backing_bytes,
            cache,
        )
    }
}

fn page_aligned_interior<T>(slice: &[T], page: usize) -> Option<(usize, usize)> {
    let elem = size_of::<T>();
    let head = (page - (slice.as_ptr() as usize % page)) % page;
    if !page.is_multiple_of(elem) || !head.is_multiple_of(elem) {
        return None;
    }
    let head_elems = head / elem;
    let per_page = page / elem;
    let aligned = (slice.len().saturating_sub(head_elems) / per_page) * per_page;
    (aligned > 0).then_some((head_elems, head_elems + aligned))
}

pub(crate) enum InteriorBacking<'a, T, P> {
    Pinned(P),
    ZeroCopy(BorrowedReadOnlyBuffer<'a, T>),
    Copied(DeviceBuffer<T>),
}

pub(crate) struct InteriorZeroCopy<'a, T, P> {
    pub(crate) backing: InteriorBacking<'a, T, P>,
    pub(crate) edge_buf: DeviceBuffer<T>,
    pub(crate) aligned_start: usize,
    pub(crate) aligned_end: usize,
}

impl<T, P: Deref<Target = PinnedReadOnlyBuffer<T>>> InteriorZeroCopy<'_, T, P> {
    pub(crate) fn binding(&self) -> Binding<'_> {
        match &self.backing {
            InteriorBacking::Pinned(buf) => Binding::read_only_pinned(buf),
            InteriorBacking::ZeroCopy(buf) => Binding::read_only_borrowed(buf),
            InteriorBacking::Copied(buf) => Binding::read_only_buffer(buf),
        }
    }

    pub(crate) fn is_zero_copy(&self) -> bool {
        matches!(
            self.backing,
            InteriorBacking::Pinned(_) | InteriorBacking::ZeroCopy(_)
        )
    }
}

#[expect(
    unsafe_code,
    reason = "wraps page-aligned interior slice using caller-provided pin strategy"
)]
fn wrap_interior_slice<'a, T: NoUninit + Copy, P>(
    device: &Device,
    slice: &'a [T],
    zero: T,
    try_pin: impl FnOnce(&'a [T]) -> Result<Option<Option<P>>, MetalError>,
) -> Result<Option<InteriorZeroCopy<'a, T, P>>, MetalError> {
    let page = BorrowedReadOnlyBuffer::<T>::page_size();
    if let Some((aligned_start, aligned_end)) = page_aligned_interior(slice, page) {
        let Some(aligned) = slice.get(aligned_start..aligned_end) else {
            return Ok(None);
        };
        let backing = match try_pin(aligned)? {
            Some(Some(pinned)) => InteriorBacking::Pinned(pinned),
            Some(None) => return Ok(None),
            None => {
                // SAFETY: `aligned` is a page-aligned subslice with positive
                // page-multiple byte length, borrowed for `'a`; the handle is
                // dropped, never leaked, before that borrow ends.
                let Some(borrowed) = optional_allocation(|| unsafe {
                    BorrowedReadOnlyBuffer::from_page_aligned_slice(
                        device,
                        aligned,
                        size_of_val(aligned),
                    )
                })?
                else {
                    return Ok(None);
                };
                InteriorBacking::ZeroCopy(borrowed)
            }
        };
        let (Some(head), Some(tail)) = (slice.get(..aligned_start), slice.get(aligned_end..))
        else {
            return Ok(None);
        };
        let edge = if head.is_empty() && tail.is_empty() {
            vec![zero]
        } else {
            [head, tail].concat()
        };
        let Some(edge_buf) = optional_allocation(|| DeviceBuffer::from_slice(device, &edge))?
        else {
            return Ok(None);
        };
        return Ok(Some(InteriorZeroCopy {
            backing,
            edge_buf,
            aligned_start,
            aligned_end,
        }));
    }
    let Some(buf) = optional_allocation(|| DeviceBuffer::from_slice(device, slice))? else {
        return Ok(None);
    };
    let Some(edge_buf) = optional_allocation(|| DeviceBuffer::from_slice(device, &[zero]))? else {
        return Ok(None);
    };
    Ok(Some(InteriorZeroCopy {
        backing: InteriorBacking::Copied(buf),
        edge_buf,
        aligned_start: 0,
        aligned_end: slice.len(),
    }))
}

pub(crate) type InteriorZeroCopyFields<'a> =
    InteriorZeroCopy<'a, AkitaField, &'a PinnedReadOnlyBuffer<AkitaField>>;

/// # Safety
///
/// When `device_cache` is `Some`, it must belong exclusively to the immutable
/// backing allocation of `coeffs` and drop strictly before it is mutated or freed.
#[expect(
    unsafe_code,
    reason = "upholds caller's device_cache lifetime contract when Some"
)]
pub(crate) unsafe fn wrap_field_slice<'a>(
    device: &Device,
    coeffs: &'a [AkitaField],
    device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
) -> Result<Option<InteriorZeroCopyFields<'a>>, MetalError> {
    wrap_interior_slice(device, coeffs, AkitaField::zero(), |aligned| {
        let Some(cache) = device_cache else {
            return Ok(None);
        };
        // SAFETY: caller guarantees `cache` belongs exclusively to `coeffs` and drops before it.
        Ok(Some(unsafe {
            cached_pinned(
                device,
                aligned.as_ptr(),
                aligned.len(),
                size_of_val(aligned),
                cache,
            )
        }?))
    })
}

struct CachedPooledU64 {
    backing_ptr: usize,
    aligned_ptr: usize,
    aligned_len: usize,
    buffer: Arc<PinnedReadOnlyBuffer<u64>>,
}

pub(crate) type PrewireDone = Arc<(Mutex<bool>, Condvar)>;

static POOLED_CYCLE_ROWS_PIN: Mutex<Option<CachedPooledU64>> = Mutex::new(None);
static PREWIRE_JOB: Mutex<Option<(usize, PrewireDone)>> = Mutex::new(None);
#[cfg(test)]
pub(crate) static POOLED_PIN_TEST_LOCK: Mutex<()> = Mutex::new(());

fn wait_and_clear_prewire(done: &PrewireDone) -> bool {
    let mut finished = lock_unpoison(&done.0);
    while !*finished {
        finished = done
            .1
            .wait(finished)
            .unwrap_or_else(PoisonError::into_inner);
    }
    let mut slot = lock_unpoison(&PREWIRE_JOB);
    let matched = slot.as_ref().is_some_and(|(_, d)| Arc::ptr_eq(d, done));
    if matched {
        *slot = None;
    }
    matched
}

pub(crate) fn signal_prewire_done(done: &PrewireDone) {
    *lock_unpoison(&done.0) = true;
    done.1.notify_all();
    let mut slot = lock_unpoison(&PREWIRE_JOB);
    if slot.as_ref().is_some_and(|(_, d)| Arc::ptr_eq(d, done)) {
        *slot = None;
    }
}

pub(crate) fn begin_prewire_job(backing_ptr: usize) -> PrewireDone {
    loop {
        let existing = {
            let mut slot = lock_unpoison(&PREWIRE_JOB);
            if let Some((_, d)) = slot.as_ref() {
                Arc::clone(d)
            } else {
                let done = Arc::new((Mutex::new(false), Condvar::new()));
                *slot = Some((backing_ptr, Arc::clone(&done)));
                return done;
            }
        };
        let _ = wait_and_clear_prewire(&existing);
    }
}

pub(crate) fn wait_prewire_job(backing_ptr: Option<usize>) {
    loop {
        let done = {
            let slot = lock_unpoison(&PREWIRE_JOB);
            match slot.as_ref() {
                Some((ptr, d)) if backing_ptr.is_none_or(|p| *ptr == p) => Arc::clone(d),
                _ => return,
            }
        };
        if wait_and_clear_prewire(&done) {
            return;
        }
    }
}

/// Releases any cached zero-copy Metal pin for `backing_ptr`. Must be called
/// strictly before mutating or freeing that backing allocation.
pub fn release_pooled_cycle_rows_pin(backing_ptr: usize) {
    wait_prewire_job(Some(backing_ptr));
    let mut slot = lock_unpoison(&POOLED_CYCLE_ROWS_PIN);
    if slot.as_ref().is_some_and(|e| e.backing_ptr == backing_ptr) {
        *slot = None;
    }
}

#[cfg(test)]
pub(crate) fn clear_pooled_cycle_rows_pin_for_test() {
    wait_prewire_job(None);
    *lock_unpoison(&POOLED_CYCLE_ROWS_PIN) = None;
}

/// Returns `None` unless `words` starts at `backing_ptr`.
///
/// # Safety
///
/// The owner of the allocation starting at `backing_ptr` must call
/// [`release_pooled_cycle_rows_pin`] strictly before mutating, freeing, or
/// reallocating it.
#[expect(
    unsafe_code,
    reason = "upholds caller's pooled backing lifetime contract"
)]
pub(crate) unsafe fn ensure_pooled_u64_pin(
    device: &Device,
    words: &[u64],
    backing_ptr: usize,
) -> Result<Option<Arc<PinnedReadOnlyBuffer<u64>>>, MetalError> {
    let ptr = words.as_ptr() as usize;
    if backing_ptr != ptr {
        return Ok(None);
    }
    let page = BorrowedReadOnlyBuffer::<u64>::page_size();
    let Some((start, end)) = page_aligned_interior(words, page) else {
        return Ok(None);
    };
    let Some(aligned) = words.get(start..end) else {
        return Ok(None);
    };
    let aligned_ptr = aligned.as_ptr() as usize;
    let mut guard = lock_unpoison(&POOLED_CYCLE_ROWS_PIN);
    if let Some(cached) = guard.as_ref().filter(|e| {
        e.backing_ptr == ptr && e.aligned_ptr == aligned_ptr && e.aligned_len >= aligned.len()
    }) {
        return Ok(Some(Arc::clone(&cached.buffer)));
    }
    // Drop stale pin before admitting the new one so working-set accounting never double-counts.
    *guard = None;
    // SAFETY: caller upholds page alignment, initialized extent, immutability, and release before free.
    let Some(pinned) = optional_allocation(|| unsafe {
        PinnedReadOnlyBuffer::from_page_aligned_raw(
            device,
            aligned.as_ptr(),
            aligned.len(),
            size_of_val(aligned),
        )
    })?
    else {
        return Ok(None);
    };
    let arc = Arc::new(pinned);
    *guard = Some(CachedPooledU64 {
        backing_ptr: ptr,
        aligned_ptr,
        aligned_len: aligned.len(),
        buffer: Arc::clone(&arc),
    });
    Ok(Some(arc))
}

pub(crate) type InteriorZeroCopyU64s<'a> =
    InteriorZeroCopy<'a, u64, Arc<PinnedReadOnlyBuffer<u64>>>;

/// Caches the no-copy pin past this borrow only when `pooled_backing_ptr` is
/// `Some(words.as_ptr() as usize)`.
///
/// # Safety
///
/// When `pooled_backing_ptr` is `Some(ptr)`, the owner of the allocation starting at `ptr`
/// must call [`release_pooled_cycle_rows_pin`] strictly before mutating, freeing, or
/// reallocating it.
#[expect(
    unsafe_code,
    reason = "upholds caller's pooled backing lifetime contract when Some"
)]
pub(crate) unsafe fn wrap_u64_slice<'a>(
    device: &Device,
    words: &'a [u64],
    pooled_backing_ptr: Option<usize>,
) -> Result<Option<InteriorZeroCopyU64s<'a>>, MetalError> {
    let ptr = words.as_ptr() as usize;
    wrap_interior_slice(device, words, 0u64, |_| {
        if pooled_backing_ptr != Some(ptr) {
            return Ok(None);
        }
        // SAFETY: caller upholds pooled backing lifetime contract.
        Ok(Some(unsafe { ensure_pooled_u64_pin(device, words, ptr) }?))
    })
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::panic,
    clippy::wildcard_enum_match_arm,
    clippy::indexing_slicing,
    reason = "unit tests"
)]
mod tests {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    use jolt_metal::{CapacityLimit, CommandBufferError};

    use super::*;

    #[test]
    fn allocation_refusals_are_distinct_from_gpu_faults() {
        assert!(
            optional_allocation::<()>(|| Err(MetalError::CapacityExceeded {
                limit: CapacityLimit::WorkingSet,
                requested: 65_536,
                available: 32_768,
            }))
            .unwrap()
            .is_none()
        );
        assert!(
            optional_allocation::<()>(|| Err(MetalError::AllocationFailed { bytes: 65_536 }))
                .unwrap()
                .is_none()
        );
        assert!(optional_allocation::<()>(|| Err(MetalError::CommandBuffer {
            code: CommandBufferError::OutOfMemory,
            description: String::new(),
            pipelines: Vec::new(),
        }))
        .is_err());
    }

    #[test]
    #[expect(
        unsafe_code,
        reason = "exercises unsafe wrap_u64_slice pooled pin lifecycle"
    )]
    fn pooled_u64_pin_lifecycle_and_refusal() {
        let _guard = lock_unpoison(&POOLED_PIN_TEST_LOCK);
        let Ok(device) = Device::system_default() else {
            return;
        };
        clear_pooled_cycle_rows_pin_for_test();
        let pp = BorrowedReadOnlyBuffer::<u64>::page_size() / size_of::<u64>();
        let backing = vec![0xA5A5_5A5A_u64; pp * 5];
        let ptr = backing.as_ptr() as usize;
        let pin = |s: &[u64]| -> Arc<PinnedReadOnlyBuffer<u64>> {
            // SAFETY: `backing` stays live and immutable until `release_pooled_cycle_rows_pin`.
            match unsafe { wrap_u64_slice(&device, s, Some(ptr)) }
                .unwrap()
                .unwrap()
                .backing
            {
                InteriorBacking::Pinned(arc) => arc,
                _ => panic!("expected pinned backing"),
            }
        };
        let a1 = pin(&backing[..pp * 3]);
        assert!(Arc::ptr_eq(&a1, &pin(&backing[..pp * 2])));
        let a4 = pin(&backing[..pp * 5]);
        assert!(!Arc::ptr_eq(&a1, &a4) && a4.len() > a1.len());
        drop((a1, a4));
        release_pooled_cycle_rows_pin(ptr);
        assert!(POOLED_CYCLE_ROWS_PIN.lock().unwrap().is_none());
        let refused = Device::with_test_allocation_limit(0, || {
            // SAFETY: `backing` stays live and immutable until `release_pooled_cycle_rows_pin`.
            unsafe { wrap_u64_slice(&device, &backing, Some(ptr)) }
        })
        .unwrap();
        assert!(refused.is_none() && POOLED_CYCLE_ROWS_PIN.lock().unwrap().is_none());
        release_pooled_cycle_rows_pin(ptr);
    }

    #[test]
    fn prewire_job_wait_release_and_serialization() {
        let _guard = lock_unpoison(&POOLED_PIN_TEST_LOCK);
        clear_pooled_cycle_rows_pin_for_test();
        let ptr = 0x1000_4000usize;
        let done = begin_prewire_job(ptr);
        let (f0, f1) = (
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        );
        let (c0, c1) = (Arc::clone(&f0), Arc::clone(&f1));
        let t0 = std::thread::spawn(move || {
            wait_prewire_job(Some(ptr));
            c0.store(true, Ordering::Release);
        });
        let t1 = std::thread::spawn(move || {
            release_pooled_cycle_rows_pin(ptr);
            c1.store(true, Ordering::Release);
        });
        std::thread::sleep(Duration::from_millis(15));
        assert!(!f0.load(Ordering::Acquire) && !f1.load(Ordering::Acquire));
        signal_prewire_done(&done);
        t0.join().unwrap();
        t1.join().unwrap();
        assert!(f0.load(Ordering::Acquire) && f1.load(Ordering::Acquire));

        let done1 = begin_prewire_job(0x2000_0000);
        let acq = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = std::sync::mpsc::channel::<PrewireDone>();
        let handles: Vec<_> = [0x3000_0000usize, 0x4000_0000usize]
            .map(|p| {
                let (acq, tx) = (Arc::clone(&acq), tx.clone());
                std::thread::spawn(move || {
                    let d = begin_prewire_job(p);
                    let _ = acq.fetch_add(1, Ordering::AcqRel);
                    tx.send(d).unwrap();
                })
            })
            .into();
        drop(tx);
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(acq.load(Ordering::Acquire), 0);
        signal_prewire_done(&done1);
        for expected in [1, 2] {
            let d = rx.recv_timeout(Duration::from_secs(2)).unwrap();
            if expected == 1 {
                std::thread::sleep(Duration::from_millis(15));
                assert_eq!(acq.load(Ordering::Acquire), 1);
            }
            signal_prewire_done(&d);
        }
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(acq.load(Ordering::Acquire), 2);
        assert!(PREWIRE_JOB.lock().unwrap().is_none());
    }
}
