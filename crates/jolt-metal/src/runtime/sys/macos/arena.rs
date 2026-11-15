//! Opt-in process-wide buffer arena.
//!
//! A freshly created Metal buffer pays twice before it is useful: the host
//! faults its pages in on first write, and the driver prepares the whole
//! allocation on its first GPU use (about 18 ms per GiB on Apple silicon).
//! Buffers placed in a retained heap whose pages were already touched by the
//! host and used by the GPU pay neither cost.
//!
//! `JOLT_METAL_ARENA_GIB=<n>` reserves `n` GiB in heaps of
//! `JOLT_METAL_ARENA_HEAP_GIB` (default 8) when the first device is opened and
//! primes them there, before any proof starts. Allocations of at least
//! `MIN_ARENA_BYTES` are then placed in the arena when space is available and
//! fall back to standalone buffers otherwise. Unset, nothing changes.
//!
//! `JOLT_METAL_ARENA_PRIME=0` reserves the heaps without priming them. A
//! page then pays both costs the first time a proof uses it and is reused
//! after that, so nothing is touched before the proof and only the pages the
//! proof uses become resident. At 2^27 cycles a proof allocates about 130 GB
//! of device buffers and never holds more than 36 GB at once, so reuse alone
//! recovers nearly all of the primed arena's time.
//!
//! The driver forgets that preparation for any resource the GPU has not used
//! for about a second, and a heap is one resource. A background thread
//! therefore fills a few bytes of a permanent anchor buffer in every heap
//! several times a second, which keeps the whole arena prepared.
//!
//! Arena storage is reused, so an uninitialized buffer holds stale bytes
//! rather than zeros. `JOLT_METAL_ARENA_POISON=1` overwrites every arena
//! allocation with a non-zero pattern to expose a consumer that depends on
//! zero-initialized storage. `JOLT_METAL_ARENA_STATS=1` prints placement
//! counts at process exit.

use std::env;
use std::ffi::c_int;
use std::mem::MaybeUninit;
use std::ptr::NonNull;
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice, MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor, MTLStorageMode,
};

use super::buffer_options;

/// Smaller buffers stay standalone: their first-use cost is negligible and
/// they would fragment the heaps.
const MIN_ARENA_BYTES: usize = 256 << 10;
const GIB: usize = 1 << 30;
pub(super) const PAGE: usize = 16 << 10;
const PAGE_MASK: usize = !(PAGE - 1);
const FILL_THREADS: usize = 8;
/// Below this size one thread fills faster than a scoped pool starts.
const PARALLEL_FILL_BYTES: usize = 32 << 20;
const POISON: u8 = 0xA5;
/// Measured on an M5 Max: preparation survives 0.5 s without GPU use and is
/// lost after 1 to 2 s.
const KEEPALIVE_PERIOD: Duration = Duration::from_millis(200);
const ANCHOR_BYTES: usize = 16;

struct Heap(Retained<ProtocolObject<dyn MTLHeap>>);

// SAFETY: a retained Metal heap has no thread affinity, and the arena
// serializes every use of it through a Mutex.
unsafe impl Send for Heap {}

/// Keeps every heap prepared by using one small buffer in each.
struct Keepalive {
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    anchors: Vec<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

// SAFETY: retained Metal queues and buffers have no thread affinity, and the
// anchors are reachable only from the keep-alive thread after it starts.
unsafe impl Send for Keepalive {}

impl Keepalive {
    fn touch(&self) {
        autoreleasepool(|_| {
            let Some(commands) = self.queue.commandBuffer() else {
                return;
            };
            let Some(encoder) = commands.blitCommandEncoder() else {
                return;
            };
            for anchor in &self.anchors {
                encoder.fillBuffer_range_value(anchor, NSRange::new(0, ANCHOR_BYTES), 0);
            }
            encoder.endEncoding();
            commands.commit();
            commands.waitUntilCompleted();
        });
    }

    fn start(self) {
        let spawned = thread::Builder::new()
            .name("jolt-metal-arena".into())
            .spawn(move || loop {
                thread::sleep(KEEPALIVE_PERIOD);
                self.touch();
            });
        // Without the thread the arena still works; it only re-pays the
        // driver's preparation after an idle second.
        drop(spawned);
    }
}

pub(super) struct Arena {
    heaps: Mutex<Vec<Heap>>,
    registry_id: u64,
    poison: bool,
}

#[derive(Default)]
struct Stats {
    hits: AtomicU64,
    hit_bytes: AtomicU64,
    full: AtomicU64,
    full_bytes: AtomicU64,
    small: AtomicU64,
    small_bytes: AtomicU64,
    peak_used: AtomicU64,
    reserved: AtomicU64,
    prime_micros: AtomicU64,
}

static ARENA: OnceLock<Option<Arena>> = OnceLock::new();
static STATS: OnceLock<Stats> = OnceLock::new();

fn stats() -> &'static Stats {
    STATS.get_or_init(Stats::default)
}

fn env_usize(name: &str) -> Option<usize> {
    env::var(name).ok()?.trim().parse().ok()
}

fn env_flag(name: &str) -> bool {
    env_usize(name).is_some_and(|value| value != 0)
}

#[expect(
    clippy::print_stderr,
    reason = "opt-in exit diagnostic requested by JOLT_METAL_ARENA_STATS"
)]
extern "C" fn report() {
    let s = stats();
    let load = |value: &AtomicU64| value.load(Ordering::Relaxed);
    eprintln!(
        "jolt-metal arena: reserved_bytes={} prime_us={} hits={} hit_bytes={} \
         full_misses={} full_miss_bytes={} small={} small_bytes={} peak_used_bytes={}",
        load(&s.reserved),
        load(&s.prime_micros),
        load(&s.hits),
        load(&s.hit_bytes),
        load(&s.full),
        load(&s.full_bytes),
        load(&s.small),
        load(&s.small_bytes),
        load(&s.peak_used),
    );
}

extern "C" {
    fn atexit(callback: extern "C" fn()) -> c_int;
}

/// Writes `byte` over `len` bytes at `start`, in parallel for large ranges.
///
/// # Safety
/// `start` must point to `len` writable bytes that no other thread or GPU
/// command accesses for the duration of the call.
pub(super) unsafe fn fill(start: NonNull<u8>, len: usize, byte: u8) {
    if len < PARALLEL_FILL_BYTES {
        // SAFETY: the caller guarantees `len` exclusive writable bytes.
        unsafe { start.write_bytes(byte, len) };
        return;
    }
    let chunk = len.div_ceil(FILL_THREADS).next_multiple_of(PAGE);
    // SAFETY: the caller guarantees `len` exclusive writable bytes; viewing
    // them as `MaybeUninit` makes no claim about their current contents.
    let bytes = unsafe { slice::from_raw_parts_mut(start.cast::<MaybeUninit<u8>>().as_ptr(), len) };
    thread::scope(|scope| {
        for part in bytes.chunks_mut(chunk) {
            let _worker = scope.spawn(move || part.fill(MaybeUninit::new(byte)));
        }
    });
}

/// Copies `source` to `destination`, in parallel for large ranges.
///
/// # Safety
/// `destination` must point to `source.len()` writable bytes that do not
/// overlap `source` and that nothing else accesses during the call.
pub(super) unsafe fn copy(source: &[u8], destination: NonNull<u8>) {
    let len = source.len();
    if len < PARALLEL_FILL_BYTES {
        // SAFETY: the caller guarantees a disjoint writable destination.
        unsafe { destination.copy_from_nonoverlapping(NonNull::from(source).cast(), len) };
        return;
    }
    let chunk = len.div_ceil(FILL_THREADS).next_multiple_of(PAGE);
    // SAFETY: the caller guarantees `len` exclusive writable bytes disjoint
    // from `source`; `MaybeUninit` makes no claim about their contents.
    let target =
        unsafe { slice::from_raw_parts_mut(destination.cast::<MaybeUninit<u8>>().as_ptr(), len) };
    thread::scope(|scope| {
        for (to, from) in target.chunks_mut(chunk).zip(source.chunks(chunk)) {
            let _worker = scope.spawn(move || {
                // SAFETY: `to` and `from` are equal-length, disjoint chunks.
                unsafe {
                    to.as_mut_ptr()
                        .cast::<u8>()
                        .copy_from_nonoverlapping(from.as_ptr(), from.len());
                }
            });
        }
    });
}

impl Arena {
    /// The process arena for this device, created and primed on first use.
    /// `None` when the arena is disabled or belongs to another device.
    pub(super) fn for_device(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Option<&'static Self> {
        let arena = ARENA.get_or_init(|| Self::create(device, queue)).as_ref()?;
        (arena.registry_id == device.registryID()).then_some(arena)
    }

    fn create(
        device: &ProtocolObject<dyn MTLDevice>,
        queue: &ProtocolObject<dyn MTLCommandQueue>,
    ) -> Option<Self> {
        let total = env_usize("JOLT_METAL_ARENA_GIB").filter(|gib| *gib > 0)?;
        let per_heap = env_usize("JOLT_METAL_ARENA_HEAP_GIB")
            .filter(|gib| *gib > 0)
            .unwrap_or(8)
            .min(total);
        let started = Instant::now();
        let mut heaps = Vec::new();
        let mut anchors = Vec::new();
        let mut reserved = 0usize;
        while reserved < total {
            let gib = per_heap.min(total.saturating_sub(reserved));
            let descriptor = MTLHeapDescriptor::new();
            descriptor.setSize(gib.saturating_mul(GIB));
            descriptor.setStorageMode(MTLStorageMode::Shared);
            descriptor.setHazardTrackingMode(MTLHazardTrackingMode::Tracked);
            let Some(heap) = device.newHeapWithDescriptor(&descriptor) else {
                break;
            };
            if env_usize("JOLT_METAL_ARENA_PRIME") != Some(0) {
                Self::prime(&heap, queue);
            }
            anchors.extend(heap.newBufferWithLength_options(PAGE, buffer_options()));
            heaps.push(Heap(heap));
            reserved = reserved.saturating_add(gib);
        }
        if heaps.is_empty() {
            return None;
        }
        let s = stats();
        s.reserved
            .store(reserved.saturating_mul(GIB) as u64, Ordering::Relaxed);
        s.prime_micros.store(
            u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX),
            Ordering::Relaxed,
        );
        if env_flag("JOLT_METAL_ARENA_STATS") {
            // SAFETY: `report` is a plain function that stays valid for the
            // life of the process and only reads atomics.
            let _registered = unsafe { atexit(report) };
        }
        if let Some(queue) = device.newCommandQueue() {
            Keepalive { queue, anchors }.start();
        }
        Some(Self {
            heaps: Mutex::new(heaps),
            registry_id: device.registryID(),
            poison: env_flag("JOLT_METAL_ARENA_POISON"),
        })
    }

    /// Fills every page from the GPU and then touches it from the host, so
    /// later allocations in this heap find resident, device-prepared storage
    /// that is already mapped for host writes.
    fn prime(heap: &ProtocolObject<dyn MTLHeap>, queue: &ProtocolObject<dyn MTLCommandQueue>) {
        let mut held = Vec::new();
        loop {
            let available = heap.maxAvailableSizeWithAlignment(PAGE);
            let length = available.min(GIB) & PAGE_MASK;
            if length == 0 {
                break;
            }
            let Some(buffer) = heap.newBufferWithLength_options(length, buffer_options()) else {
                break;
            };
            held.push((buffer, length));
        }
        let Some(commands) = queue.commandBuffer() else {
            return;
        };
        let Some(encoder) = commands.blitCommandEncoder() else {
            return;
        };
        for (buffer, length) in &held {
            encoder.fillBuffer_range_value(buffer, NSRange::new(0, *length), 0);
        }
        encoder.endEncoding();
        commands.commit();
        commands.waitUntilCompleted();
        for (buffer, length) in &held {
            // SAFETY: the shared buffer spans `length` bytes and the only
            // command buffer that referenced it has completed.
            unsafe { fill(buffer.contents().cast(), *length, 0) };
        }
    }

    /// A buffer of `length` bytes from the arena, or `None` when the request
    /// is too small for the arena or no heap has room.
    pub(super) fn allocate(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        length: usize,
    ) -> Option<Retained<ProtocolObject<dyn MTLBuffer>>> {
        let s = stats();
        if length < MIN_ARENA_BYTES {
            let _count = s.small.fetch_add(1, Ordering::Relaxed);
            let _bytes = s.small_bytes.fetch_add(length as u64, Ordering::Relaxed);
            return None;
        }
        let needed = device.heapBufferSizeAndAlignWithLength_options(length, buffer_options());
        let buffer = {
            let heaps = self.heaps.lock().ok()?;
            // Best fit keeps the largest free ranges for the largest requests.
            let heap = heaps
                .iter()
                .map(|heap| (heap.0.maxAvailableSizeWithAlignment(needed.align), heap))
                .filter(|(available, _)| *available >= needed.size)
                .min_by_key(|(available, _)| *available)
                .map(|(_, heap)| heap);
            let buffer =
                heap.and_then(|heap| heap.0.newBufferWithLength_options(length, buffer_options()));
            if buffer.is_some() {
                let used: usize = heaps.iter().map(|heap| heap.0.usedSize()).sum();
                let _peak = s.peak_used.fetch_max(used as u64, Ordering::Relaxed);
            }
            buffer
        };
        let Some(buffer) = buffer else {
            let _count = s.full.fetch_add(1, Ordering::Relaxed);
            let _bytes = s.full_bytes.fetch_add(length as u64, Ordering::Relaxed);
            return None;
        };
        let _count = s.hits.fetch_add(1, Ordering::Relaxed);
        let _bytes = s.hit_bytes.fetch_add(length as u64, Ordering::Relaxed);
        if self.poison {
            // SAFETY: the new shared buffer spans `length` bytes and is not
            // yet visible to any other owner or command buffer.
            unsafe { fill(buffer.contents().cast(), length, POISON) };
        }
        Some(buffer)
    }
}
