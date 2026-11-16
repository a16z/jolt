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
//! does every request once the region is full. A request no free range fits
//! first makes the region return as many resident free bytes as the request
//! will fault in elsewhere, so the two do not add up in the footprint. A
//! block shrunk to a size the region still takes keeps its address and gives
//! its tail back, without a copy.
//!
//! Keeping every freed block resident would add the freed blocks to the
//! process's peak. The region therefore keeps freed pages only while its
//! blocks in use plus its resident free pages stay within the most it has had
//! in use at once; a request that would cross that mark first returns
//! resident free pages to the system. Retention fills the valleys below the
//! region's own peak and never raises it.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// Smaller requests are not worth a slot and would fragment the region.
pub const MIN_BYTES: usize = 64 << 20;
const PAGE: usize = 16 << 10;
const SLOTS: usize = 1024;
const TOUCH_THREADS: usize = 8;

/// A free range and how many of its bytes may still be resident. Which
/// bytes is not tracked: a range is returned to the system whole.
#[derive(Clone, Copy)]
struct FreeBlock {
    start: usize,
    bytes: usize,
    resident: usize,
}

const NO_BLOCK: FreeBlock = FreeBlock {
    start: 0,
    bytes: 0,
    resident: 0,
};

struct FreeList {
    /// Disjoint, non-adjacent ranges.
    blocks: [FreeBlock; SLOTS],
    count: usize,
    /// Bytes handed out and not yet returned.
    in_use: usize,
    /// The most `in_use` has been.
    peak_in_use: usize,
    /// Sum of the free ranges' `resident`.
    resident_free: usize,
}

impl FreeList {
    fn remove(&mut self, index: usize) -> FreeBlock {
        let block = self.blocks[index];
        self.count -= 1;
        self.blocks[index] = self.blocks[self.count];
        block
    }

    /// Adds a free range, merged with the ranges it touches. A full table
    /// drops the range: the region shrinks, nothing breaks.
    fn insert(&mut self, mut block: FreeBlock) {
        let mut index = 0;
        while index < self.count {
            let other = self.blocks[index];
            if other.start + other.bytes == block.start || block.start + block.bytes == other.start
            {
                block.start = block.start.min(other.start);
                block.bytes += other.bytes;
                block.resident += other.resident;
                let _ = self.remove(index);
            } else {
                index += 1;
            }
        }
        if self.count < SLOTS {
            self.blocks[self.count] = block;
            self.count += 1;
        } else {
            self.resident_free -= block.resident;
        }
    }
}

/// Ranges one request returns to the system at most; more wait for the next.
const RELEASES: usize = 64;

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
        blocks: [NO_BLOCK; SLOTS],
        count: 0,
        in_use: 0,
        peak_in_use: 0,
        resident_free: 0,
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

    /// Best fit among the ranges with resident pages, then among the rest,
    /// so the largest ranges stay whole for the largest requests and pages
    /// already resident are used first.
    fn take(&self, bytes: usize) -> Option<usize> {
        let mut released = [NO_BLOCK; RELEASES];
        let taken = self.with_free(|free| {
            let Some((index, _)) = free.blocks[..free.count]
                .iter()
                .enumerate()
                .filter(|(_, block)| block.bytes >= bytes)
                .min_by_key(|(_, block)| (block.resident == 0, block.bytes))
            else {
                // No range fits, so the request goes to the system allocator
                // and adds `bytes` of fresh pages to the footprint. Resident
                // free pages here would sit beside them unused: give back as
                // many as the request brings in.
                let mut returned = 0;
                for slot in &mut released {
                    if returned >= bytes {
                        break;
                    }
                    let Some(index) = free.blocks[..free.count]
                        .iter()
                        .position(|block| block.resident != 0)
                    else {
                        break;
                    };
                    *slot = free.remove(index);
                    free.resident_free -= slot.resident;
                    returned += slot.resident;
                }
                return None;
            };
            let block = free.remove(index);
            // The request is assumed to take the range's cold bytes first:
            // the count of resident free bytes may then run high, never low.
            let rest = FreeBlock {
                start: block.start + bytes,
                bytes: block.bytes - bytes,
                resident: block.resident.min(block.bytes - bytes),
            };
            free.resident_free -= block.resident - rest.resident;
            if rest.bytes != 0 {
                free.blocks[free.count] = rest;
                free.count += 1;
            }
            free.in_use += bytes;
            free.peak_in_use = free.peak_in_use.max(free.in_use);
            // Resident free pages beyond the region's own peak go back.
            for slot in &mut released {
                if free.in_use + free.resident_free <= free.peak_in_use {
                    break;
                }
                let Some(index) = free.blocks[..free.count]
                    .iter()
                    .position(|block| block.resident != 0)
                else {
                    break;
                };
                *slot = free.remove(index);
                free.resident_free -= slot.resident;
            }
            Some((block.start, block.resident < bytes))
        });
        // Outside the lock: the ranges are in no list while the system
        // takes their pages back.
        for block in released.iter().filter(|block| block.bytes != 0) {
            release_pages(block.start, block.bytes);
            self.with_free(|free| {
                free.insert(FreeBlock {
                    resident: 0,
                    ..*block
                });
            });
        }
        let (start, reused) = taken?;
        if reused {
            reuse_pages(start, bytes);
        }
        Some(start)
    }

    /// Returns a used range: all of it counts as resident.
    fn give(&self, start: usize, bytes: usize) {
        self.with_free(|free| {
            free.in_use = free.in_use.saturating_sub(bytes);
            free.resident_free += bytes;
            free.insert(FreeBlock {
                start,
                bytes,
                resident: bytes,
            });
        });
    }
}

/// Tells the system the range's pages hold nothing: they leave the process's
/// footprint, and the range reads as unspecified until written again.
fn release_pages(start: usize, bytes: usize) {
    #[cfg(target_os = "macos")]
    let advice = libc::MADV_FREE_REUSABLE;
    #[cfg(not(target_os = "macos"))]
    let advice = libc::MADV_DONTNEED;
    // SAFETY: the range is a free, page-aligned part of the region's
    // mapping that no list or caller holds; a failure leaves it resident.
    let _ = unsafe { libc::madvise(start as *mut libc::c_void, bytes, advice) };
}

/// Marks a range whose pages may have been released as in use again, so the
/// system counts the pages its next writes bring back.
fn reuse_pages(start: usize, bytes: usize) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: the range was just taken from the region for one caller.
        let _ = unsafe { libc::madvise(start as *mut libc::c_void, bytes, libc::MADV_FREE_REUSE) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = (start, bytes);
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
            free.blocks[0] = FreeBlock {
                start: base,
                bytes,
                resident: if touch { bytes } else { 0 },
            };
            free.count = 1;
            // A touched reservation is the caller's own choice of footprint:
            // its pages all stay.
            free.resident_free = if touch { bytes } else { 0 };
            free.peak_in_use = free.resident_free;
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
        let in_region = ARENA.contains(ptr as usize);
        // A system block moves to the region only when it grows to a size the
        // region takes. One that shrinks stays where the system allocator
        // can shrink it in place.
        if !in_region
            && (new_size < MIN_BYTES
                || new_size <= layout.size()
                || !ARENA.active.load(Ordering::Relaxed))
        {
            // SAFETY: the block came from `System`, and stays there.
            return unsafe { System.realloc(ptr, layout, new_size) };
        }
        if in_region && (MIN_BYTES..=layout.size()).contains(&new_size) {
            // A region block that stays a region-sized block shrinks where it
            // is: its tail pages return to the region and nothing is copied.
            // `dealloc` later returns the head by the new size.
            let (old, new) = (pages(layout.size()), pages(new_size));
            if new < old {
                ARENA.give(ptr as usize + new, old - new);
            }
            return ptr;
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

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test layouts are valid")]
mod tests {
    use super::*;

    #[test]
    fn region_block_shrinks_in_place_and_returns_its_tail() {
        assert!(RetainedLarge::reserve(4 * MIN_BYTES, false));
        RetainedLarge::set_active(true);
        let whole = Layout::from_size_align(3 * MIN_BYTES, PAGE).unwrap();
        let head = Layout::from_size_align(MIN_BYTES, PAGE).unwrap();
        // SAFETY: each block is used within its layout and freed once, by
        // the layout it then has.
        unsafe {
            let block = RetainedLarge.alloc(whole);
            assert!(ARENA.contains(block as usize));
            block.write(7);
            let shrunk = RetainedLarge.realloc(block, whole, head.size());
            assert_eq!(shrunk, block);
            assert_eq!(shrunk.read(), 7);
            // The two units given back join the unit never used.
            let tail = RetainedLarge.alloc(whole);
            assert_eq!(tail as usize, block as usize + head.size());
            // No range is left for this one: it comes from the system.
            let outside = RetainedLarge.alloc(head);
            assert!(!ARENA.contains(outside as usize));
            RetainedLarge.dealloc(outside, head);
            RetainedLarge.dealloc(tail, whole);
            RetainedLarge.dealloc(shrunk, head);
        }
        RetainedLarge::set_active(false);
    }
}
