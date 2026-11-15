//! Opt-in retained arena for a prover binary's largest host allocations.
//!
//! The system allocator maps every multi-megabyte block fresh and unmaps it on
//! free, so each trace-sized table pays a page fault per 16 KiB on first
//! write. A binary that installs [`RetainedLarge`] as its global allocator and
//! calls [`RetainedLarge::reserve`] at startup gets one region that keeps its
//! pages: already resident when the reservation touched them, otherwise
//! faulted in by their first use and reused after it. While
//! [`RetainedLarge::set_active`] is on, uninitialized
//! requests of at least [`MIN_BYTES`] are carved from it and returned to it.
//! Zeroed requests and everything smaller stay with the system allocator, as
//! does every request once the region is full.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// Smaller requests are not worth a slot and would fragment the region.
pub const MIN_BYTES: usize = 64 << 20;
const PAGE: usize = 16 << 10;
const SLOTS: usize = 1024;
const TOUCH_THREADS: usize = 8;

struct FreeList {
    /// Disjoint, non-adjacent `(start address, bytes)` ranges.
    blocks: [(usize, usize); SLOTS],
    count: usize,
}

struct Arena {
    lock: AtomicBool,
    base: AtomicUsize,
    len: AtomicUsize,
    active: AtomicBool,
    free: UnsafeCell<FreeList>,
}

// SAFETY: `free` is only touched while `lock` is held; the rest is atomic.
unsafe impl Sync for Arena {}

static ARENA: Arena = Arena {
    lock: AtomicBool::new(false),
    base: AtomicUsize::new(0),
    len: AtomicUsize::new(0),
    active: AtomicBool::new(false),
    free: UnsafeCell::new(FreeList {
        blocks: [(0, 0); SLOTS],
        count: 0,
    }),
};

impl Arena {
    fn with_free<R>(&self, f: impl FnOnce(&mut FreeList) -> R) -> R {
        while self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: the spin lock above gives this call exclusive access.
        let result = f(unsafe { &mut *self.free.get() });
        self.lock.store(false, Ordering::Release);
        result
    }

    fn contains(&self, address: usize) -> bool {
        let base = self.base.load(Ordering::Relaxed);
        base != 0 && address >= base && address - base < self.len.load(Ordering::Relaxed)
    }

    /// Best fit, so the largest ranges stay whole for the largest requests.
    fn take(&self, bytes: usize) -> Option<usize> {
        self.with_free(|free| {
            let (index, _) = free.blocks[..free.count]
                .iter()
                .enumerate()
                .filter(|(_, block)| block.1 >= bytes)
                .min_by_key(|(_, block)| block.1)?;
            let (start, len) = free.blocks[index];
            if len == bytes {
                free.count -= 1;
                free.blocks[index] = free.blocks[free.count];
            } else {
                free.blocks[index] = (start + bytes, len - bytes);
            }
            Some(start)
        })
    }

    fn give(&self, mut start: usize, mut bytes: usize) {
        self.with_free(|free| {
            let mut index = 0;
            while index < free.count {
                let (other, len) = free.blocks[index];
                if other + len == start || start + bytes == other {
                    start = start.min(other);
                    bytes += len;
                    free.count -= 1;
                    free.blocks[index] = free.blocks[free.count];
                } else {
                    index += 1;
                }
            }
            // A full table drops the range: the region shrinks, nothing breaks.
            if free.count < SLOTS {
                free.blocks[free.count] = (start, bytes);
                free.count += 1;
            }
        });
    }
}

fn pages(bytes: usize) -> usize {
    bytes.next_multiple_of(PAGE)
}

/// The global allocator described in the module documentation.
pub struct RetainedLarge;

impl RetainedLarge {
    /// Maps `bytes`, and with `touch` faults every page in. Returns whether
    /// the region is ready; a second call, or a failed mapping, changes
    /// nothing.
    pub fn reserve(bytes: usize, touch: bool) -> bool {
        let bytes = pages(bytes);
        if bytes == 0 || ARENA.base.load(Ordering::Relaxed) != 0 {
            return false;
        }
        // SAFETY: an anonymous private mapping with no address hint.
        let mapped = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                bytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANON,
                -1,
                0,
            )
        };
        if mapped == libc::MAP_FAILED {
            return false;
        }
        let base = mapped as usize;
        let chunk = pages(bytes.div_ceil(TOUCH_THREADS));
        thread::scope(|scope| {
            if !touch {
                return;
            }
            for offset in (0..bytes).step_by(chunk) {
                let _worker = scope.spawn(move || {
                    for page in (offset..bytes.min(offset + chunk)).step_by(PAGE) {
                        // SAFETY: `base + page` lies inside the fresh mapping,
                        // which nothing else references yet.
                        unsafe { ((base + page) as *mut u8).write_volatile(0) };
                    }
                });
            }
        });
        ARENA.with_free(|free| {
            free.blocks[0] = (base, bytes);
            free.count = 1;
        });
        ARENA.len.store(bytes, Ordering::Relaxed);
        ARENA.base.store(base, Ordering::Release);
        true
    }

    /// Turns placement in the region on or off. Blocks already placed there
    /// are returned to it either way.
    pub fn set_active(active: bool) {
        ARENA.active.store(active, Ordering::Relaxed);
    }
}

// SAFETY: every block comes either from `System` or from the mapped region,
// where `take` hands out disjoint page-aligned ranges of at least the
// requested size, and each is released to the allocator it came from.
unsafe impl GlobalAlloc for RetainedLarge {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() >= MIN_BYTES
            && layout.align() <= PAGE
            && ARENA.active.load(Ordering::Relaxed)
        {
            if let Some(start) = ARENA.take(pages(layout.size())) {
                return start as *mut u8;
            }
        }
        // SAFETY: the caller's layout contract passes through unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if ARENA.contains(ptr as usize) {
            ARENA.give(ptr as usize, pages(layout.size()));
        } else {
            // SAFETY: a block outside the region came from `System` with this layout.
            unsafe { System.dealloc(ptr, layout) };
        }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: the caller's layout contract passes through unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if !ARENA.contains(ptr as usize)
            && (new_size < MIN_BYTES || !ARENA.active.load(Ordering::Relaxed))
        {
            // SAFETY: the block came from `System`, and stays there.
            return unsafe { System.realloc(ptr, layout, new_size) };
        }
        // SAFETY: `new_size` is a valid size for `layout.align()` by the
        // caller's contract; the old block holds `layout.size()` bytes, the new
        // one `new_size`, and they do not overlap.
        unsafe {
            let new = self.alloc(Layout::from_size_align_unchecked(new_size, layout.align()));
            if !new.is_null() {
                core::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
                self.dealloc(ptr, layout);
            }
            new
        }
    }
}
