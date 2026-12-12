use std::any::Any;
use std::mem::{size_of, size_of_val};
use std::ops::Range;
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Arc, Condvar, Mutex, OnceLock, PoisonError, Weak};
use std::thread::Builder;
use std::time::{Duration, Instant};

use akita_error::AkitaError;
use akita_pcs::{
    CyclicMatrixView, CyclicQuotientDevice, MultiSliceCyclicInput, SingleI8NttInput,
    CYCLIC_QUOTIENT_DEVICE,
};
use bytemuck::{NoUninit, Pod};
use jolt_metal::runtime::{
    Batch, Binding, BorrowedReadOnlyBuffer, Device, DeviceBuffer, Grid, LibrarySpec,
    PinnedReadOnlyBuffer, Pipeline, ShaderLibrary,
};
use jolt_metal::MetalError;

use crate::metal_capacity::optional_allocation;
use crate::metal_relation_prefix::{invalid_shape_for, metal_error_for, U64_FROM_HALVES_MSL};

const CONTEXT: &str = "Metal cyclic quotient";
const SHADER: &str = include_str!("metal_cyclic_quotient.metal");
const PREWIRE_SHADER: &str = include_str!("metal_cyclic_prewire.metal");
const KERNEL_A: &str = "jolt_cyclic_a_i32";
const KERNEL_B: &str = "jolt_cyclic_b_multi_slice_i8";
const KERNEL_SINGLE_I8: &str = "jolt_single_i8_ntt";
const KERNEL_PREWIRE: &str = "jolt_cyclic_prewire";
// Delay prewire so the root-fold batch can acquire the shared IOGPU commit lock first.
const PREWIRE_DELAY: Duration = Duration::from_millis(2);
const MAX_ROWS: usize = 4;
const MAX_SINGLE_I8_ROWS: usize = 8;
const MAX_PRIMES: usize = 8;
const MAX_SLICES: usize = 8;
pub(crate) const LOG_D_RANGE: Range<usize> = 6..10;
const MIN_A_WIDTH: usize = 2_048;
const MIN_B_WIDTH: usize = 4_096;
const MIN_SINGLE_I8_WIDTH: usize = 4_096;
const TARGET_SEGMENTS_A: usize = 64;
const TARGET_SEGMENTS_B: usize = 128;
const TARGET_SEGMENTS_SINGLE: usize = 128;
const MIN_COLS_PER_SEGMENT: usize = 64;
const MAX_POOLED_SCRATCH: usize = 2;

struct DispatchScratch {
    tables: DeviceBuffer<u32>,
    out: DeviceBuffer<u32>,
}

struct SharedState {
    device: Device,
    a_scratch: Mutex<Vec<DispatchScratch>>,
    b_scratch: Mutex<Vec<DispatchScratch>>,
    single_cyc_scratch: Mutex<Vec<DispatchScratch>>,
}

struct CachedMatrixBuffer {
    ptr: usize,
    backing_bytes: usize,
    buffer: Arc<PinnedReadOnlyBuffer<i32>>,
}

struct PrewireRegistry {
    entries: Vec<Weak<PinnedReadOnlyBuffer<i32>>>,
    in_flight: bool,
    cancel_delay: bool,
}

fn prewire_sync() -> &'static (Mutex<PrewireRegistry>, Condvar) {
    static SYNC: OnceLock<(Mutex<PrewireRegistry>, Condvar)> = OnceLock::new();
    SYNC.get_or_init(|| {
        (
            Mutex::new(PrewireRegistry {
                entries: Vec::new(),
                in_flight: false,
                cancel_delay: false,
            }),
            Condvar::new(),
        )
    })
}

struct ClearInFlight(bool);

impl Drop for ClearInFlight {
    fn drop(&mut self) {
        if self.0 {
            let (lock, cv) = prewire_sync();
            lock.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .in_flight = false;
            cv.notify_all();
        }
    }
}

fn cancel_and_wait_prewire(remove_ptr: Option<*const PinnedReadOnlyBuffer<i32>>) {
    let (lock, cv) = prewire_sync();
    let mut reg = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(target) = remove_ptr {
        reg.entries
            .retain(|w| w.strong_count() > 0 && Weak::as_ptr(w) != target);
    }
    reg.cancel_delay = true;
    cv.notify_all();
    while reg.in_flight {
        reg = cv.wait(reg).unwrap_or_else(PoisonError::into_inner);
    }
}

fn register_matrix_for_prewire(buffer: &Arc<PinnedReadOnlyBuffer<i32>>) {
    {
        let mut reg = prewire_sync()
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        reg.entries.retain(|w| w.strong_count() > 0);
        if !reg
            .entries
            .iter()
            .any(|w| Weak::as_ptr(w) == Arc::as_ptr(buffer))
        {
            reg.entries.push(Arc::downgrade(buffer));
        }
    }
    let _ = prewire_sender();
}

impl Drop for CachedMatrixBuffer {
    fn drop(&mut self) {
        cancel_and_wait_prewire(Some(Arc::as_ptr(&self.buffer)));
    }
}

pub(crate) fn prewire_library_spec() -> LibrarySpec {
    LibrarySpec::new()
        .source("metal_cyclic_prewire.metal", PREWIRE_SHADER)
        .kernel(KERNEL_PREWIRE)
}

fn prewire_library() -> Result<&'static ShaderLibrary, AkitaError> {
    static LIB: OnceLock<Result<ShaderLibrary, String>> = OnceLock::new();
    let state = shared_state()?;
    LIB.get_or_init(|| {
        ShaderLibrary::compile(&state.device, &prewire_library_spec()).map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| AkitaError::InvalidSetup(format!("Metal cyclic prewire shader: {e}")))
}

// Best-effort background prewire; setup failures are ignored here because the proof path
// (`run_centered_a` / `run_multi_slice_b` / `run_single_i8_ntt`) reports device/library errors.
fn prewire_sender() -> Option<&'static SyncSender<()>> {
    static SENDER: OnceLock<Option<SyncSender<()>>> = OnceLock::new();
    SENDER
        .get_or_init(|| {
            let pipeline = prewire_library().ok()?.pipeline(KERNEL_PREWIRE).ok()?;
            let device = Device::system_default().ok()?;
            let mut sink = DeviceBuffer::<i32>::zeroed(&device, 1).ok();
            let (tx, rx) = mpsc::sync_channel::<()>(1);
            Builder::new()
                .name("jolt-akita-cyc-prewire".to_owned())
                .spawn(move || {
                    for () in rx {
                        let _clear = ClearInFlight(true);
                        let (lock, cv) = prewire_sync();
                        let buffers: Vec<Arc<PinnedReadOnlyBuffer<i32>>> = {
                            let mut reg = lock.lock().unwrap_or_else(PoisonError::into_inner);
                            let deadline = Instant::now() + PREWIRE_DELAY;
                            while !reg.cancel_delay {
                                let rem = deadline.saturating_duration_since(Instant::now());
                                if rem.is_zero() {
                                    break;
                                }
                                let (g, timeout) = cv
                                    .wait_timeout(reg, rem)
                                    .unwrap_or_else(PoisonError::into_inner);
                                reg = g;
                                if timeout.timed_out() {
                                    break;
                                }
                            }
                            if reg.cancel_delay {
                                continue;
                            }
                            reg.entries.retain(|w| w.strong_count() > 0);
                            reg.entries.iter().filter_map(Weak::upgrade).collect()
                        };
                        if buffers.is_empty() {
                            continue;
                        }
                        if sink.is_none() {
                            sink = DeviceBuffer::<i32>::zeroed(&device, 1).ok();
                        }
                        if let Some(sink_buf) = sink.as_ref() {
                            match Batch::new(&device) {
                                Ok(mut batch) => {
                                    let ok = buffers.iter().all(|buf| {
                                        let bindings = [
                                            Binding::read_only_pinned(buf.as_ref()),
                                            Binding::buffer(sink_buf),
                                        ];
                                        #[expect(
                                            unsafe_code,
                                            reason = "1-thread prewire touch; buffer lengths >= 1"
                                        )]
                                        // SAFETY: `jolt_cyclic_prewire` touches index 0 of both buffers (len >= 1).
                                        unsafe {
                                            batch.dispatch_unchecked(
                                                pipeline,
                                                &bindings,
                                                Grid::linear(1, 1),
                                            )
                                        }
                                        .inspect_err(|e| {
                                            tracing::warn!(%e, "Metal cyclic prewire dispatch failed");
                                        })
                                        .is_ok()
                                    });
                                    if !ok || batch.commit_and_wait().is_err() {
                                        sink = None;
                                    }
                                }
                                Err(e) => {
                                    tracing::warn!(%e, "Metal cyclic prewire batch creation failed");
                                }
                            }
                        }
                        drop(buffers);
                    }
                })
                .ok()
                .map(|_| tx)
        })
        .as_ref()
}

pub(crate) struct CyclicPrewireGuard {
    active: bool,
}

impl Drop for CyclicPrewireGuard {
    fn drop(&mut self) {
        if self.active {
            cancel_and_wait_prewire(None);
        }
    }
}

/// Wires cached cyclic matrices during root folding because residency sets alone do not retain their IOGPU mappings.
pub(crate) fn begin_prewire_cached_matrices() -> CyclicPrewireGuard {
    let should_send = {
        let mut reg = prewire_sync()
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        reg.entries.retain(|w| w.strong_count() > 0);
        if reg.entries.is_empty() || reg.in_flight {
            false
        } else {
            reg.in_flight = true;
            reg.cancel_delay = false;
            true
        }
    };
    if !should_send {
        return CyclicPrewireGuard { active: false };
    }
    let mut rollback = ClearInFlight(true);
    let active = prewire_sender().is_some_and(|tx| tx.try_send(()).is_ok());
    if active {
        rollback.0 = false;
    }
    CyclicPrewireGuard { active }
}

fn shared_state() -> Result<&'static SharedState, AkitaError> {
    static STATE: OnceLock<Result<SharedState, String>> = OnceLock::new();
    STATE
        .get_or_init(|| {
            Ok(SharedState {
                device: Device::system_default().map_err(|e| e.to_string())?,
                a_scratch: Mutex::new(Vec::new()),
                b_scratch: Mutex::new(Vec::new()),
                single_cyc_scratch: Mutex::new(Vec::new()),
            })
        })
        .as_ref()
        .map_err(|e| AkitaError::InvalidSetup(format!("Metal cyclic quotient: {e}")))
}

pub(crate) fn library_spec(log_d: usize) -> LibrarySpec {
    let source = format!("#define JOLT_CYC_LOG_D {log_d}u\n{SHADER}");
    LibrarySpec::new()
        .source("akita_u64.metal", U64_FROM_HALVES_MSL)
        .source("metal_cyclic_quotient.metal", &source)
        .kernel(KERNEL_A)
        .kernel(KERNEL_B)
        .kernel(KERNEL_SINGLE_I8)
}

fn library(log_d: usize) -> Result<&'static ShaderLibrary, AkitaError> {
    static LIBRARIES: [OnceLock<Result<ShaderLibrary, String>>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    let slot = log_d
        .checked_sub(LOG_D_RANGE.start)
        .and_then(|i| LIBRARIES.get(i))
        .ok_or_else(|| {
            AkitaError::InvalidInput(format!("{CONTEXT} has no kernel for D=2^{log_d}"))
        })?;
    let state = shared_state()?;
    slot.get_or_init(|| {
        ShaderLibrary::compile(&state.device, &library_spec(log_d)).map_err(|e| e.to_string())
    })
    .as_ref()
    .map_err(|e| AkitaError::InvalidSetup(format!("{CONTEXT}: {e}")))
}

fn metal_error(error: MetalError) -> AkitaError {
    metal_error_for(CONTEXT, error)
}

fn log_d_for(ring_d: usize) -> Option<usize> {
    ring_d
        .is_power_of_two()
        .then(|| ring_d.trailing_zeros() as usize)
        .filter(|d| LOG_D_RANGE.contains(d))
}

fn build_prime_tables(
    ring_d: usize,
    num_primes: usize,
    primes: &[i32],
    fwd_twiddles: &[&[i32]],
) -> Option<(Vec<u32>, usize)> {
    let half_d = ring_d / 2;
    if num_primes == 0
        || num_primes > MAX_PRIMES
        || primes.len() != num_primes
        || fwd_twiddles.len() != num_primes
    {
        return None;
    }
    let table_stride = 3 + half_d;
    let mut tables = Vec::with_capacity(num_primes * table_stride);
    for (&prime_i32, &twiddles) in primes.iter().zip(fwd_twiddles) {
        if prime_i32 <= 2
            || prime_i32 >= (1 << 30)
            || twiddles.len() != half_d
            || (prime_i32 as u32).is_multiple_of(2)
        {
            return None;
        }
        let q = prime_i32 as u32;
        let q_inv = (0..5).fold(q, |inv, _| {
            inv.wrapping_mul(2u32.wrapping_sub(q.wrapping_mul(inv)))
        });
        let r = ((1u64 << 32) % u64::from(q)) as u32;
        let r_squared = ((u64::from(r) * u64::from(r)) % u64::from(q)) as u32;
        tables.extend_from_slice(&[q, q_inv.wrapping_neg(), r_squared]);
        tables.extend(
            twiddles
                .iter()
                .map(|&tw| i64::from(tw).rem_euclid(i64::from(q)) as u32),
        );
    }
    Some((tables, table_stride))
}

fn segment_plan(width: usize, target_segments: usize) -> Option<(u32, u32)> {
    let num_segments = (width / MIN_COLS_PER_SEGMENT).max(1).min(target_segments);
    let seg_cols = width.div_ceil(num_segments);
    Some((
        u32::try_from(seg_cols).ok()?,
        u32::try_from(width.div_ceil(seg_cols)).ok()?,
    ))
}

fn reduce_segments(
    raw: &[u32],
    num_segments: usize,
    total_rings: usize,
    primes: &[i32],
    ring_d: usize,
) -> Vec<i32> {
    let ring_stride = primes.len() * ring_d;
    let seg_stride = total_rings * ring_stride;
    let mut out = vec![0i32; seg_stride];
    let acc: &mut [u32] = bytemuck::cast_slice_mut(&mut out);
    for seg in raw.chunks_exact(seg_stride).take(num_segments) {
        for (ring_acc, ring_seg) in acc
            .chunks_exact_mut(ring_stride)
            .zip(seg.chunks_exact(ring_stride))
        {
            for ((prime_acc, prime_seg), &prime_i32) in ring_acc
                .chunks_exact_mut(ring_d)
                .zip(ring_seg.chunks_exact(ring_d))
                .zip(primes)
            {
                let q = prime_i32 as u32;
                for (a, &v) in prime_acc.iter_mut().zip(prime_seg) {
                    let sum = *a + v;
                    *a = if sum >= q { sum - q } else { sum };
                }
            }
        }
    }
    out
}

enum SliceHandle<'a, T> {
    Cached(&'a PinnedReadOnlyBuffer<T>),
    ZeroCopy(BorrowedReadOnlyBuffer<'a, T>),
    Copied(DeviceBuffer<T>),
}

impl<T> SliceHandle<'_, T> {
    fn binding(&self) -> Binding<'_> {
        match self {
            Self::Cached(buf) => Binding::read_only_pinned(buf),
            Self::ZeroCopy(buf) => Binding::read_only_borrowed(buf),
            Self::Copied(buf) => Binding::read_only_buffer(buf),
        }
    }
}

struct InteriorZeroCopy<'a, T> {
    backing: SliceHandle<'a, T>,
    edge_buf: DeviceBuffer<T>,
    aligned_start: usize,
    aligned_end: usize,
}

/// # Safety
/// If `backing_bytes` is `Some(bytes)`, `src` must have that many initialized,
/// immutable bytes starting at its pointer for the returned buffer's lifetime.
#[expect(
    unsafe_code,
    reason = "caller supplies the underlying zero-copy allocation extent"
)]
unsafe fn wrap_input_slice<'a, T: Pod>(
    device: &Device,
    src: &'a [T],
    backing_bytes: Option<usize>,
) -> Result<Option<SliceHandle<'a, T>>, MetalError> {
    if let Some(bytes) = backing_bytes {
        // SAFETY: caller guarantees the initialized, immutable extent; the wrapper checks page alignment.
        let borrowed = optional_allocation(|| unsafe {
            BorrowedReadOnlyBuffer::from_page_aligned_slice(device, src, bytes)
        })?;
        return Ok(borrowed.map(SliceHandle::ZeroCopy));
    }
    let Some(mut buf) =
        optional_allocation(|| DeviceBuffer::<T>::zeroed_unfaulted(device, src.len()))?
    else {
        return Ok(None);
    };
    buf.write()?.copy_from_slice(src);
    Ok(Some(SliceHandle::Copied(buf)))
}

/// # Safety
/// `matrix_limbs` must start on a 16 KiB boundary with `backing_bytes` initialized,
/// readable bytes. Keep the range allocated, readable, and immutable for the
/// returned handle's lifetime and until any installed cache value is destroyed,
/// even if moved out of `cache`. The cache belongs exclusively to this allocation.
#[expect(
    unsafe_code,
    reason = "cached zero-copy wrap requires the pin to drop before its backing allocation"
)]
unsafe fn get_or_pin_matrix<'a>(
    device: &Device,
    matrix_limbs: &'a [i32],
    backing_bytes: usize,
    cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    register_prewire: bool,
) -> Result<Option<SliceHandle<'a, i32>>, MetalError> {
    if let Some(cache) = cache {
        let ptr_addr = matrix_limbs.as_ptr() as usize;
        let lookup = || {
            cache
                .get()
                .and_then(|b| b.downcast_ref::<CachedMatrixBuffer>())
                .filter(|c| c.ptr == ptr_addr && c.backing_bytes == backing_bytes)
                .map(|c| SliceHandle::Cached(c.buffer.as_ref()))
        };
        if let Some(hit) = lookup() {
            return Ok(Some(hit));
        }
        // SAFETY: the caller guarantees alignment and the readable, immutable extent
        // until the cached value is destroyed.
        let Some(buffer) = optional_allocation(|| unsafe {
            PinnedReadOnlyBuffer::from_page_aligned_raw(
                device,
                matrix_limbs.as_ptr(),
                matrix_limbs.len(),
                backing_bytes,
            )
        })?
        else {
            return Ok(None);
        };
        let buffer = Arc::new(buffer);
        let entry: Box<dyn Any + Send + Sync> = Box::new(CachedMatrixBuffer {
            ptr: ptr_addr,
            backing_bytes,
            buffer: Arc::clone(&buffer),
        });
        if cache.set(entry).is_ok() && register_prewire {
            register_matrix_for_prewire(&buffer);
        }
        if let Some(hit) = lookup() {
            return Ok(Some(hit));
        }
    }
    // SAFETY: the caller guarantees alignment and the immutable extent for the returned handle.
    let transient = optional_allocation(|| unsafe {
        BorrowedReadOnlyBuffer::from_page_aligned_slice(device, matrix_limbs, backing_bytes)
    })?;
    Ok(transient.map(SliceHandle::ZeroCopy))
}

fn wrap_interior_zero_copy<'a, T: Pod>(
    device: &Device,
    src: &'a [T],
    boundary_align_bytes: usize,
    edge_pad_multiple: usize,
) -> Result<Option<InteriorZeroCopy<'a, T>>, MetalError> {
    let page = BorrowedReadOnlyBuffer::<T>::page_size();
    let head_bytes = (page - (src.as_ptr() as usize % page)) % page;
    let dummy = [T::zeroed(); 4];
    if page.is_multiple_of(boundary_align_bytes) && head_bytes.is_multiple_of(boundary_align_bytes)
    {
        let head_elems = head_bytes / size_of::<T>();
        let elems_per_page = page / size_of::<T>();
        let aligned_elems =
            (src.len().saturating_sub(head_elems) / elems_per_page) * elems_per_page;
        if aligned_elems > 0 {
            let aligned_end = head_elems + aligned_elems;
            if let (Some(head), Some(aligned_slice), Some(tail)) = (
                src.get(..head_elems),
                src.get(head_elems..aligned_end),
                src.get(aligned_end..),
            ) {
                #[expect(
                    unsafe_code,
                    reason = "zero-copy wrap strictly inside a page-aligned interior of live immutable input"
                )]
                // SAFETY: `aligned_slice` is page-aligned in pointer and byte length.
                let Some(borrowed) = optional_allocation(|| unsafe {
                    BorrowedReadOnlyBuffer::from_page_aligned_slice(
                        device,
                        aligned_slice,
                        aligned_elems * size_of::<T>(),
                    )
                })?
                else {
                    return Ok(None);
                };
                let edge_vec = if head.is_empty() && tail.is_empty() {
                    dummy.to_vec()
                } else {
                    let mut edge = Vec::with_capacity(head.len() + tail.len() + edge_pad_multiple);
                    edge.extend_from_slice(head);
                    edge.extend_from_slice(tail);
                    edge.resize(edge.len().next_multiple_of(edge_pad_multiple), T::zeroed());
                    edge
                };
                let Some(edge_buf) =
                    optional_allocation(|| DeviceBuffer::from_slice(device, &edge_vec))?
                else {
                    return Ok(None);
                };
                return Ok(Some(InteriorZeroCopy {
                    backing: SliceHandle::ZeroCopy(borrowed),
                    edge_buf,
                    aligned_start: head_elems,
                    aligned_end,
                }));
            }
        }
    }
    let Some((buf, edge_buf)) = optional_allocation(|| {
        Ok((
            DeviceBuffer::from_slice(device, src)?,
            DeviceBuffer::from_slice(device, &dummy)?,
        ))
    })?
    else {
        return Ok(None);
    };
    Ok(Some(InteriorZeroCopy {
        backing: SliceHandle::Copied(buf),
        edge_buf,
        aligned_start: 0,
        aligned_end: src.len(),
    }))
}

/// # Safety
/// Uphold the matrix backing and cache lifetime contract of [`CyclicQuotientDevice::single_i8_ntt`].
#[expect(
    unsafe_code,
    reason = "upholds SingleI8NttInput zero-copy and interior page-aligned borrow invariants"
)]
unsafe fn wrap_single_matrix_i32<'a>(
    device: &Device,
    matrix_limbs: &'a [i32],
    matrix_backing_bytes: Option<usize>,
    matrix_device_cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
) -> Result<Option<InteriorZeroCopy<'a, i32>>, MetalError> {
    let page = BorrowedReadOnlyBuffer::<i32>::page_size();
    let Some(limb_bytes) = matrix_limbs.len().checked_mul(size_of::<i32>()) else {
        return Ok(None);
    };
    if let Some(bytes) = matrix_backing_bytes {
        if bytes >= limb_bytes
            && bytes > 0
            && bytes.is_multiple_of(page)
            && (matrix_limbs.as_ptr() as usize).is_multiple_of(page)
        {
            // SAFETY: alignment and length are checked above; the caller guarantees
            // that the declared range outlives the handle and cached value.
            let Some(backing) = (unsafe {
                get_or_pin_matrix(device, matrix_limbs, bytes, matrix_device_cache, false)?
            }) else {
                return Ok(None);
            };
            let Some(edge_buf) =
                optional_allocation(|| DeviceBuffer::from_slice(device, &[0i32; 4]))?
            else {
                return Ok(None);
            };
            return Ok(Some(InteriorZeroCopy {
                backing,
                edge_buf,
                aligned_start: 0,
                aligned_end: matrix_limbs.len(),
            }));
        }
    }
    // Require 16-byte (`int4`) alignment for boundaries so `read_matrix_int4` never straddles.
    wrap_interior_zero_copy(device, matrix_limbs, 16, 4)
}

fn ensure_scratch(
    device: &Device,
    slot: &Mutex<Vec<DispatchScratch>>,
    tables_len: usize,
    out_len: usize,
) -> Result<Option<DispatchScratch>, MetalError> {
    if let Some(reusable) = slot.lock().ok().and_then(|mut pool| {
        let idx = pool
            .iter()
            .rposition(|s| s.tables.len() >= tables_len && s.out.len() >= out_len)?;
        Some(pool.swap_remove(idx))
    }) {
        return Ok(Some(reusable));
    }
    optional_allocation(|| {
        Ok(DispatchScratch {
            tables: DeviceBuffer::<u32>::zeroed_unfaulted(
                device,
                tables_len.max(1).next_power_of_two(),
            )?,
            out: DeviceBuffer::<u32>::zeroed_unfaulted(device, out_len.max(1).next_power_of_two())?,
        })
    })
}

fn recycle_scratch(slot: &Mutex<Vec<DispatchScratch>>, scratch: DispatchScratch) {
    let evicted = if let Ok(mut pool) = slot.lock() {
        if pool.len() < MAX_POOLED_SCRATCH {
            pool.push(scratch);
            None
        } else if let Some(entry) = pool
            .iter_mut()
            .min_by_key(|e| (e.out.len(), e.tables.len()))
            .filter(|s| (scratch.out.len(), scratch.tables.len()) > (s.out.len(), s.tables.len()))
        {
            Some(std::mem::replace(entry, scratch))
        } else {
            Some(scratch)
        }
    } else {
        Some(scratch)
    };
    drop(evicted);
}

struct DispatchSpec<'a> {
    log_d: usize,
    kernel: &'static str,
    tables_host: &'a [u32],
    out_len: usize,
    total_out_len: usize,
    num_segments: usize,
    total_rings: usize,
    primes: &'a [i32],
    ring_d: usize,
    oob_error: Option<&'static str>,
}

/// # Safety
/// Caller must ensure `bindings` and `grid` match `pipeline`'s ABI and validated buffer extents.
#[expect(unsafe_code, reason = "caller validates bindings and grid bounds")]
unsafe fn commit_single(
    device: &Device,
    pipeline: &Pipeline,
    bindings: &[Binding<'_>],
    grid: Grid,
) -> Result<(), MetalError> {
    let mut batch = Batch::new(device)?;
    // SAFETY: caller validated all buffer extents and grid geometry for `pipeline`.
    unsafe { batch.dispatch_unchecked(pipeline, bindings, grid)? };
    let _ = batch.commit_and_wait()?;
    Ok(())
}

fn execute_cyclic(
    state: &SharedState,
    scratch_slot: &Mutex<Vec<DispatchScratch>>,
    spec: &DispatchSpec<'_>,
    dispatch: impl FnOnce(
        &Device,
        &Pipeline,
        &DeviceBuffer<u32>,
        &DeviceBuffer<u32>,
    ) -> Result<(), MetalError>,
) -> Result<Option<Vec<i32>>, AkitaError> {
    let pipeline = library(spec.log_d)?
        .pipeline(spec.kernel)
        .map_err(metal_error)?;
    if pipeline.max_total_threads_per_threadgroup() < spec.ring_d {
        return Ok(None);
    }
    let Some(mut scratch) = ensure_scratch(
        &state.device,
        scratch_slot,
        spec.tables_host.len(),
        spec.total_out_len,
    )
    .map_err(metal_error)?
    else {
        return Ok(None);
    };
    scratch
        .tables
        .write()
        .map_err(metal_error)?
        .get_mut(..spec.tables_host.len())
        .ok_or_else(|| invalid_shape_for(CONTEXT))?
        .copy_from_slice(spec.tables_host);
    dispatch(&state.device, pipeline, &scratch.tables, &scratch.out).map_err(metal_error)?;
    let out = {
        let raw = scratch.out.read().map_err(metal_error)?;
        let oob = raw
            .get(spec.out_len..spec.total_out_len)
            .ok_or_else(|| invalid_shape_for(CONTEXT))?
            .iter()
            .any(|&f| f != 0);
        if oob {
            None
        } else {
            let prefix = raw
                .get(..spec.out_len)
                .ok_or_else(|| invalid_shape_for(CONTEXT))?;
            Some(reduce_segments(
                prefix,
                spec.num_segments,
                spec.total_rings,
                spec.primes,
                spec.ring_d,
            ))
        }
    };
    recycle_scratch(scratch_slot, scratch);
    match out {
        Some(limbs) => Ok(Some(limbs)),
        None => match spec.oob_error {
            Some(msg) => Err(AkitaError::InvalidInput(msg.into())),
            None => Ok(None),
        },
    }
}

fn views_cover_cyclic_dispatch<T>(
    matrix: &CyclicMatrixView<'_>,
    rhs: &[T],
    rhs_backing_bytes: Option<usize>,
) -> bool {
    matrix
        .num_rows
        .checked_mul(matrix.width)
        .and_then(|len| len.checked_mul(matrix.num_primes))
        .and_then(|len| len.checked_mul(matrix.ring_d))
        .is_some_and(|len| matrix.matrix_limbs.len() >= len)
        && matrix.matrix_backing_bytes >= size_of_val(matrix.matrix_limbs)
        && rhs_backing_bytes.is_none_or(|bytes| bytes >= size_of_val(rhs))
}

/// # Safety
/// The caller must uphold the matrix and RHS backing contracts of
/// [`CyclicQuotientDevice::centered_i32_cyclic`] or [`CyclicQuotientDevice::multi_slice_i8_cyclic`]
/// and validate the RHS length, grid, and parameters for `spec.kernel`.
#[expect(
    unsafe_code,
    reason = "wraps caller-owned buffers and dispatches the validated cyclic kernel"
)]
unsafe fn run_view_kernel<T: Pod, P: NoUninit>(
    matrix: &CyclicMatrixView<'_>,
    rhs: &[T],
    rhs_backing_bytes: Option<usize>,
    params: &P,
    grid: Grid,
    spec: &DispatchSpec<'_>,
    scratch_slot: impl FnOnce(&SharedState) -> &Mutex<Vec<DispatchScratch>>,
) -> Result<Option<Vec<i32>>, AkitaError> {
    if !views_cover_cyclic_dispatch(matrix, rhs, rhs_backing_bytes) {
        return Ok(None);
    }

    let state = shared_state()?;
    // SAFETY: the caller guarantees alignment and that the immutable backing range
    // outlives the handle and any cached value, even if that value is moved.
    let Some(matrix_handle) = (unsafe {
        get_or_pin_matrix(
            &state.device,
            matrix.matrix_limbs,
            matrix.matrix_backing_bytes,
            matrix.matrix_device_cache,
            true,
        )
    })
    .map_err(metal_error)?
    else {
        return Ok(None);
    };
    // SAFETY: caller guarantees the optional RHS mapping extent for the duration of this call.
    let Some(rhs_handle) = (unsafe { wrap_input_slice(&state.device, rhs, rhs_backing_bytes) })
        .map_err(metal_error)?
    else {
        return Ok(None);
    };
    execute_cyclic(
        state,
        scratch_slot(state),
        spec,
        |device, pipeline, tables, out| {
            let bindings = [
                Binding::read_only_buffer(tables),
                matrix_handle.binding(),
                rhs_handle.binding(),
                Binding::buffer(out),
                Binding::value(params),
            ];
            // SAFETY: the matrix extent is checked above and the caller validated the RHS,
            // grid, and parameters. Scratch allocation covers the tables and output.
            unsafe { commit_single(device, pipeline, &bindings, grid) }
        },
    )
}

/// Metal cyclic quotient accelerator registered only if every supported ring dimension compiles.
#[derive(Debug)]
pub struct MetalCyclicQuotient;

impl MetalCyclicQuotient {
    /// # Safety
    /// Uphold the matrix and RHS backing contracts of [`CyclicQuotientDevice::centered_i32_cyclic`].
    #[expect(
        unsafe_code,
        reason = "forwards caller-owned backing extents to the Metal kernel"
    )]
    unsafe fn run_centered_a(
        matrix: &CyclicMatrixView<'_>,
        z_flat: &[i32],
        z_backing_bytes: Option<usize>,
        max_allowed_abs: u64,
        min_width: usize,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        if matrix.width < min_width
            || matrix.num_rows == 0
            || matrix.num_rows > MAX_ROWS
            || z_flat.len() != matrix.width.checked_mul(matrix.ring_d)?
            || matrix.primes.iter().any(|&p| max_allowed_abs >= p as u64)
        {
            return None;
        }
        let log_d = log_d_for(matrix.ring_d)?;
        let (tables_host, _) = build_prime_tables(
            matrix.ring_d,
            matrix.num_primes,
            matrix.primes,
            matrix.fwd_twiddles,
        )?;
        let (seg_cols, num_segments) = segment_plan(matrix.width, TARGET_SEGMENTS_A)?;
        let out_len = (num_segments as usize)
            .checked_mul(matrix.num_rows)?
            .checked_mul(matrix.num_primes)?
            .checked_mul(matrix.ring_d)?;
        let total_groups = (num_segments as usize).checked_mul(matrix.num_primes)?;
        let params: [u32; 7] = [
            u32::try_from(matrix.num_primes).ok()?,
            u32::try_from(matrix.num_rows).ok()?,
            u32::try_from(matrix.width).ok()?,
            seg_cols,
            num_segments,
            u32::try_from(max_allowed_abs).ok()?,
            u32::try_from(out_len).ok()?,
        ];
        let spec = DispatchSpec {
            log_d,
            kernel: KERNEL_A,
            tables_host: &tables_host,
            out_len,
            total_out_len: out_len.checked_add(total_groups)?,
            num_segments: num_segments as usize,
            total_rings: matrix.num_rows,
            primes: matrix.primes,
            ring_d: matrix.ring_d,
            oob_error: None,
        };
        let grid = Grid::linear(total_groups.checked_mul(matrix.ring_d)?, matrix.ring_d);
        // SAFETY: the caller guarantees the backing ranges and cached-value lifetime;
        // RHS length, grid, and params are checked above.
        unsafe {
            run_view_kernel(matrix, z_flat, z_backing_bytes, &params, grid, &spec, |s| {
                &s.a_scratch
            })
        }
        .transpose()
    }

    /// # Safety
    /// Uphold the matrix and RHS backing contracts of [`CyclicQuotientDevice::multi_slice_i8_cyclic`].
    #[expect(
        unsafe_code,
        reason = "forwards caller-owned backing extents to the Metal kernel"
    )]
    unsafe fn run_multi_slice_b(
        matrix: &CyclicMatrixView<'_>,
        input: &MultiSliceCyclicInput<'_>,
        min_width: usize,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        let num_slices = input.slice_block_ranges.len();
        if matrix.width < min_width
            || matrix.num_rows == 0
            || matrix.num_rows > MAX_ROWS
            || !matches!(num_slices, 2 | 4 | 8)
            || input.digit_bound > 128
        {
            return None;
        }
        let log_d = log_d_for(matrix.ring_d)?;
        let stride_per_poly = input
            .max_blocks
            .checked_mul(input.per_block)
            .filter(|&s| s > 0)?;
        if !matrix.width.is_multiple_of(stride_per_poly) {
            return None;
        }
        let num_polys = matrix.width / stride_per_poly;
        if input.t_hat_flat.len()
            != num_polys
                .checked_mul(input.planes_per_claim)?
                .checked_mul(matrix.ring_d)?
        {
            return None;
        }
        let mut slice_plane_start = [0u32; MAX_SLICES];
        let mut slice_live_planes = [0u32; MAX_SLICES];
        let mut covered_blocks = 0usize;
        for (idx, &(start, end)) in input.slice_block_ranges.iter().enumerate() {
            if end < start || start != covered_blocks || end - start > input.max_blocks {
                return None;
            }
            covered_blocks = end;
            *slice_plane_start.get_mut(idx)? =
                u32::try_from(start.checked_mul(input.per_block)?).ok()?;
            *slice_live_planes.get_mut(idx)? =
                u32::try_from((end - start).checked_mul(input.per_block)?).ok()?;
        }
        if covered_blocks.checked_mul(input.per_block) != Some(input.planes_per_claim) {
            return None;
        }
        let (tables_host, _) = build_prime_tables(
            matrix.ring_d,
            matrix.num_primes,
            matrix.primes,
            matrix.fwd_twiddles,
        )?;
        let (seg_cols, num_segments) = segment_plan(matrix.width, TARGET_SEGMENTS_B)?;
        let total_rings = num_slices.checked_mul(matrix.num_rows)?;
        let out_len = (num_segments as usize)
            .checked_mul(total_rings)?
            .checked_mul(matrix.num_primes)?
            .checked_mul(matrix.ring_d)?;
        let total_groups = (num_segments as usize)
            .checked_mul(num_slices.div_ceil(4))?
            .checked_mul(matrix.num_primes)?;
        let header = [
            u32::try_from(matrix.num_primes).ok()?,
            u32::try_from(matrix.num_rows).ok()?,
            u32::try_from(matrix.width).ok()?,
            seg_cols,
            num_segments,
            u32::try_from(num_slices).ok()?,
            u32::try_from(stride_per_poly).ok()?,
            u32::try_from(input.planes_per_claim).ok()?,
            u32::try_from(input.digit_bound).ok()?,
            u32::try_from(out_len).ok()?,
        ];
        let mut params = [0u32; 10 + 2 * MAX_SLICES];
        for (dst, src) in params.iter_mut().zip(
            header
                .into_iter()
                .chain(slice_plane_start)
                .chain(slice_live_planes),
        ) {
            *dst = src;
        }
        let spec = DispatchSpec {
            log_d,
            kernel: KERNEL_B,
            tables_host: &tables_host,
            out_len,
            total_out_len: out_len.checked_add(total_groups)?,
            num_segments: num_segments as usize,
            total_rings,
            primes: matrix.primes,
            ring_d: matrix.ring_d,
            oob_error: Some("multi-slice B t_hat contains digits outside its log_basis range"),
        };
        let grid = Grid::linear(total_groups.checked_mul(matrix.ring_d)?, matrix.ring_d);
        // SAFETY: the caller guarantees the backing ranges and cached-value lifetime.
        // RHS length, slice bounds, and grid are checked above; `params` uses that geometry.
        unsafe {
            run_view_kernel(
                matrix,
                input.t_hat_flat,
                input.t_hat_backing_bytes,
                &params,
                grid,
                &spec,
                |s| &s.b_scratch,
            )
        }
        .transpose()
    }

    /// # Safety
    /// Uphold the matrix backing and cache lifetime contract of [`CyclicQuotientDevice::single_i8_ntt`].
    #[expect(
        unsafe_code,
        reason = "upholds CyclicQuotientDevice::single_i8_ntt contract"
    )]
    unsafe fn run_single_i8_ntt(
        input: &SingleI8NttInput<'_>,
        min_width: usize,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        if input.width < min_width
            || input.num_rows == 0
            || input.num_rows > MAX_SINGLE_I8_ROWS
            || input.digit_bound == 0
            || input.digit_bound > 128
            || input.digits_flat.len() != input.width.checked_mul(input.ring_d)?
            || input.matrix_limbs.len()
                != input
                    .num_rows
                    .checked_mul(input.width)?
                    .checked_mul(input.num_primes)?
                    .checked_mul(input.ring_d)?
        {
            return None;
        }
        let log_d = log_d_for(input.ring_d)?;
        let (tables_host, table_stride) = build_prime_tables(
            input.ring_d,
            input.num_primes,
            input.primes,
            input.fwd_twiddles,
        )?;
        let (seg_cols, num_segments) = segment_plan(input.width, TARGET_SEGMENTS_SINGLE)?;
        let out_len = (num_segments as usize)
            .checked_mul(input.num_rows)?
            .checked_mul(input.num_primes)?
            .checked_mul(input.ring_d)?;
        let total_groups = (num_segments as usize)
            .checked_mul(input.num_rows)?
            .checked_mul(input.num_primes)?;
        let total_out_len = out_len.checked_add(total_groups)?;
        let total_threads = total_groups.checked_mul(input.ring_d)?;
        let _ = u32::try_from(total_threads).ok()?;
        let header = [
            u32::try_from(input.num_primes).ok()?,
            u32::try_from(input.num_rows).ok()?,
            u32::try_from(input.width).ok()?,
            seg_cols,
            num_segments,
            u32::try_from(input.digit_bound).ok()?,
            u32::try_from(table_stride).ok()?,
            u32::try_from(out_len).ok()?,
        ];

        let _span = tracing::info_span!(
            "metal_single_i8_ntt",
            ring_d = input.ring_d,
            rows = input.num_rows,
            width = input.width,
        )
        .entered();
        (|| -> Result<Option<Vec<i32>>, AkitaError> {
            let state = shared_state()?;
            // SAFETY: the caller guarantees the matrix backing outlives the handle and cached value.
            let Some(matrix_input) = (unsafe {
                wrap_single_matrix_i32(
                    &state.device,
                    input.matrix_limbs,
                    input.matrix_backing_bytes,
                    input.matrix_device_cache,
                )
            })
            .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let Some(digits_input) =
                wrap_interior_zero_copy(&state.device, input.digits_flat, 1, 1)
                    .map_err(metal_error)?
            else {
                return Ok(None);
            };
            let (ms, me) = (
                matrix_input.aligned_start as u64,
                matrix_input.aligned_end as u64,
            );
            let (ds, de) = (
                digits_input.aligned_start as u64,
                digits_input.aligned_end as u64,
            );
            let params = [
                header[0],
                header[1],
                header[2],
                header[3],
                header[4],
                header[5],
                header[6],
                header[7],
                ms as u32,
                (ms >> 32) as u32,
                me as u32,
                (me >> 32) as u32,
                ds as u32,
                (ds >> 32) as u32,
                de as u32,
                (de >> 32) as u32,
            ];
            let grid = Grid::linear(total_threads, input.ring_d);
            let spec = DispatchSpec {
                log_d,
                kernel: KERNEL_SINGLE_I8,
                tables_host: &tables_host,
                out_len,
                total_out_len,
                num_segments: num_segments as usize,
                total_rings: input.num_rows,
                primes: input.primes,
                ring_d: input.ring_d,
                oob_error: Some("single-i8 NTT vector contains digits outside its log_basis range"),
            };
            execute_cyclic(
                state,
                &state.single_cyc_scratch,
                &spec,
                |device, pipeline, tables, out| {
                    let bindings = [
                        Binding::read_only_buffer(tables),
                        matrix_input.backing.binding(),
                        Binding::read_only_buffer(&matrix_input.edge_buf),
                        digits_input.backing.binding(),
                        Binding::read_only_buffer(&digits_input.edge_buf),
                        Binding::buffer(out),
                        Binding::value(&params),
                    ];
                    // SAFETY: bindings, aligned interior ranges, and grid match `jolt_single_i8_ntt`.
                    unsafe { commit_single(device, pipeline, &bindings, grid) }
                },
            )
        })()
        .transpose()
    }

    pub(crate) fn offer_to_relation_quotient() {
        let all_ok = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            let mut spawn_ok = true;
            for log_d in LOG_D_RANGE {
                match Builder::new().spawn_scoped(scope, move || {
                    library(log_d)
                        .inspect_err(|e| {
                            tracing::warn!(%e, log_d, "Metal cyclic quotient unavailable");
                        })
                        .is_ok()
                }) {
                    Ok(handle) => handles.push(handle),
                    Err(e) => {
                        tracing::warn!(%e, log_d, "Metal cyclic quotient compile spawn failed");
                        spawn_ok = false;
                    }
                }
            }
            let mut compile_ok = spawn_ok;
            let mut panic_payload = None;
            for handle in handles {
                match handle.join() {
                    Ok(ok) => compile_ok &= ok,
                    Err(payload) => panic_payload = panic_payload.or(Some(payload)),
                }
            }
            if let Some(payload) = panic_payload {
                std::panic::resume_unwind(payload);
            }
            compile_ok
        });
        if all_ok {
            let _offered = CYCLIC_QUOTIENT_DEVICE.set(Arc::new(Self));
        }
    }
}

impl CyclicQuotientDevice for MetalCyclicQuotient {
    #[expect(unsafe_code, reason = "implements the unsafe cyclic A device contract")]
    unsafe fn centered_i32_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        z_flat: &[i32],
        z_backing_bytes: Option<usize>,
        max_allowed_abs: u64,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        // SAFETY: the caller guarantees the matrix and RHS ranges and the cached-value lifetime.
        unsafe {
            Self::run_centered_a(
                matrix,
                z_flat,
                z_backing_bytes,
                max_allowed_abs,
                MIN_A_WIDTH,
            )
        }
    }

    #[expect(unsafe_code, reason = "implements the unsafe cyclic B device contract")]
    unsafe fn multi_slice_i8_cyclic(
        &self,
        matrix: &CyclicMatrixView<'_>,
        input: &MultiSliceCyclicInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        // SAFETY: the caller guarantees the matrix and RHS ranges and the cached-value lifetime.
        unsafe { Self::run_multi_slice_b(matrix, input, MIN_B_WIDTH) }
    }

    /// # Safety
    /// See `CyclicQuotientDevice::single_i8_ntt`.
    #[expect(
        unsafe_code,
        reason = "implements unsafe CyclicQuotientDevice::single_i8_ntt contract"
    )]
    unsafe fn single_i8_ntt(
        &self,
        input: &SingleI8NttInput<'_>,
    ) -> Option<Result<Vec<i32>, AkitaError>> {
        // SAFETY: the caller guarantees the matrix backing and cached-value lifetime.
        unsafe { Self::run_single_i8_ntt(input, MIN_SINGLE_I8_WIDTH) }
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    unsafe_code,
    reason = "test module validates Metal cyclic quotient against schoolbook arithmetic"
)]
mod tests {
    use std::array::from_fn;
    use std::slice::from_raw_parts;
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::*;
    use akita_algebra::ntt::prime::MontCoeff;
    use akita_algebra::ntt::tables::{q128_primes, Q128_NUM_PRIMES};
    use akita_algebra::{CrtNttParamSet, CyclotomicCrtNtt, CyclotomicRing};
    use akita_pcs::custom_source::PageAlignedBuffer;
    use jolt_field::{CanonicalEncoding, One, Prime128Offset6A23801F as F, Ring, Zero};

    fn f_i64(v: i64) -> F {
        if v >= 0 {
            F::from_u64(v as u64)
        } else {
            -F::from_u64(v.unsigned_abs())
        }
    }

    fn cyclic_product<const D: usize>(
        a: &CyclotomicRing<F, D>,
        b: &CyclotomicRing<F, D>,
    ) -> CyclotomicRing<F, D> {
        let (ac, bc) = (a.coefficients(), b.coefficients());
        let mut out = [F::zero(); D];
        for i in 0..D {
            for j in 0..D {
                out[(i + j) % D] += ac[i] * bc[j];
            }
        }
        CyclotomicRing::from_coefficients(out)
    }

    type MatrixBacking<'a> = (
        &'a [i32],
        Option<usize>,
        Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
    );

    struct CyclicFixture<const D: usize> {
        params: CrtNttParamSet<i32, Q128_NUM_PRIMES, D>,
        rings: Vec<CyclotomicRing<F, D>>,
        aligned: PageAlignedBuffer<i32>,
        primes: [i32; Q128_NUM_PRIMES],
        num_rows: usize,
        width: usize,
    }

    impl<const D: usize> CyclicFixture<D> {
        fn new(
            num_rows: usize,
            width: usize,
            mut make_ring: impl FnMut(usize) -> CyclotomicRing<F, D>,
        ) -> Self {
            let params = CrtNttParamSet::<i32, Q128_NUM_PRIMES, D>::new(q128_primes());
            let rings: Vec<_> = (0..num_rows * width).map(&mut make_ring).collect();
            let raw_limbs: Vec<i32> = rings
                .iter()
                .map(|r| CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::from_ring_cyclic(r, &params))
                .flat_map(|c| c.limbs.into_iter().flatten().map(MontCoeff::raw))
                .collect();
            Self {
                aligned: PageAlignedBuffer::from_slice(&raw_limbs).unwrap(),
                primes: from_fn(|k| params.primes[k].p),
                params,
                rings,
                num_rows,
                width,
            }
        }

        fn twiddles(&self) -> [&[i32]; Q128_NUM_PRIMES] {
            from_fn(|k| {
                let p = self.params.twiddles[k].fwd_cyclic_powers();
                // SAFETY: `MontCoeff` is `#[repr(transparent)]` over `i32`.
                unsafe { from_raw_parts(p.as_ptr().cast::<i32>(), p.len()) }
            })
        }

        fn view<'a>(
            &'a self,
            tw: &'a [&'a [i32]],
            cache: Option<&'a OnceLock<Box<dyn Any + Send + Sync>>>,
        ) -> CyclicMatrixView<'a> {
            CyclicMatrixView {
                ring_d: D,
                num_primes: Q128_NUM_PRIMES,
                num_rows: self.num_rows,
                width: self.width,
                primes: &self.primes,
                fwd_twiddles: tw,
                matrix_limbs: self.aligned.as_slice(),
                matrix_backing_bytes: self.aligned.backing_bytes(),
                matrix_device_cache: cache,
            }
        }

        fn single_i8_input<'a>(
            &'a self,
            tw: &'a [&'a [i32]],
            mat: MatrixBacking<'a>,
            digits_flat: &'a [i8],
            digit_bound: u64,
        ) -> SingleI8NttInput<'a> {
            SingleI8NttInput {
                ring_d: D,
                num_primes: Q128_NUM_PRIMES,
                num_rows: self.num_rows,
                width: self.width,
                primes: &self.primes,
                fwd_twiddles: tw,
                matrix_limbs: mat.0,
                matrix_backing_bytes: mat.1,
                matrix_device_cache: mat.2,
                digits_flat,
                digit_bound,
            }
        }

        fn decode(&self, limbs: &[i32], ring_idx: usize) -> CyclotomicRing<F, D> {
            let mut crt = CyclotomicCrtNtt::<i32, Q128_NUM_PRIMES, D>::zero();
            for (k, dst) in crt.limbs.iter_mut().enumerate() {
                let base = (ring_idx * Q128_NUM_PRIMES + k) * D;
                for (lane, slot) in dst.iter_mut().enumerate() {
                    *slot = MontCoeff::from_raw(limbs[base + lane]);
                }
            }
            crt.to_ring_cyclic::<F>(&self.params)
        }

        fn assert_dot_matches(&self, limbs: &[i32], rhs: &[CyclotomicRing<F, D>]) {
            for row in 0..self.num_rows {
                let exp = (0..self.width).fold(CyclotomicRing::<F, D>::zero(), |mut acc, col| {
                    acc += cyclic_product(&self.rings[row * self.width + col], &rhs[col]);
                    acc
                });
                assert_eq!(self.decode(limbs, row), exp, "D={D} row={row}");
            }
        }
    }

    fn check_centered_a<const D: usize>(num_rows: usize, width: usize) {
        let fx = CyclicFixture::<D>::new(num_rows, width, |idx| {
            CyclotomicRing::from_coefficients(from_fn(|l| {
                f_i64(((idx * 131 + l * 17 + 5) % 2001) as i64 - 1000)
            }))
        });
        let (tw, cache) = (fx.twiddles(), OnceLock::new());
        let view = fx.view(&tw, Some(&cache));
        let z: Vec<[i32; D]> = (0..width)
            .map(|c| {
                if c % 7 == 0 {
                    [0; D]
                } else {
                    from_fn(|l| {
                        let v = ((c * 409 + l * 29 + 11) % 65_535) as i32;
                        if (c + l) % 2 == 0 {
                            v
                        } else {
                            -v
                        }
                    })
                }
            })
            .collect();
        let z_rings: Vec<_> = z
            .iter()
            .map(|r| CyclotomicRing::from_coefficients(r.map(|v| f_i64(i64::from(v)))))
            .collect();
        let z_aligned = PageAlignedBuffer::from_slice(z.as_flattened()).unwrap();
        let (zs, zb) = if D == 64 {
            (z.as_flattened(), None)
        } else {
            (z_aligned.as_slice(), Some(z_aligned.backing_bytes()))
        };
        // SAFETY: the cache value stays in its cell, which drops before `fx.aligned`; `zb` describes `z_aligned` when set.
        let limbs = unsafe { MetalCyclicQuotient::run_centered_a(&view, zs, zb, 65_535, 1) }
            .unwrap()
            .unwrap();
        fx.assert_dot_matches(&limbs, &z_rings);
        let mut oob = z.as_flattened().to_vec();
        *oob.last_mut().unwrap() = -70_000;
        // SAFETY: the cache value stays in its cell, which drops before `fx.aligned`; the RHS is copied.
        let refused = unsafe { MetalCyclicQuotient::run_centered_a(&view, &oob, None, 65_535, 1) };
        assert!(refused.is_none());
    }

    fn check_multi_slice_b<const D: usize>(
        num_rows: usize,
        num_slices: usize,
        num_polys: usize,
        num_live: usize,
        per_block: usize,
    ) {
        let max_blocks = num_live.div_ceil(num_slices);
        let ranges: Vec<_> = (0..num_slices)
            .map(|s| {
                (
                    (s * max_blocks).min(num_live),
                    ((s + 1) * max_blocks).min(num_live),
                )
            })
            .collect();
        let (stride, width, planes) = (
            max_blocks * per_block,
            num_polys * max_blocks * per_block,
            num_live * per_block,
        );
        let fx = CyclicFixture::<D>::new(num_rows, width, |idx| {
            CyclotomicRing::from_coefficients(from_fn(|l| {
                f_i64(((idx * 97 + l * 23 + 3) % 1001) as i64 - 500)
            }))
        });
        let (tw, cache) = (fx.twiddles(), OnceLock::new());
        let view = fx.view(&tw, Some(&cache));
        let t_hat: Vec<[i8; D]> = (0..num_polys * planes)
            .map(|i| {
                if i % 9 == 0 {
                    [0; D]
                } else {
                    from_fn(|l| (((i * 19 + l * 7) % 128) as i8) - 64)
                }
            })
            .collect();
        let t_aligned = PageAlignedBuffer::from_slice(t_hat.as_flattened()).unwrap();
        let (ts, tb) = if num_slices == 2 {
            (t_hat.as_flattened(), None)
        } else {
            (t_aligned.as_slice(), Some(t_aligned.backing_bytes()))
        };
        let base_in = MultiSliceCyclicInput {
            t_hat_flat: ts,
            t_hat_backing_bytes: tb,
            planes_per_claim: planes,
            per_block,
            max_blocks,
            slice_block_ranges: &ranges,
            digit_bound: 64,
        };
        // SAFETY: the cache value stays in its cell, which drops before `fx.aligned`; `tb` describes `t_aligned` when set.
        let limbs = unsafe { MetalCyclicQuotient::run_multi_slice_b(&view, &base_in, 1) }
            .unwrap()
            .unwrap();
        for (s_idx, &(b0, b1)) in ranges.iter().enumerate() {
            for row in 0..num_rows {
                let mut exp = CyclotomicRing::<F, D>::zero();
                for p in 0..num_polys {
                    for off in 0..(b1 - b0) * per_block {
                        let dr = CyclotomicRing::from_coefficients(
                            t_hat[p * planes + b0 * per_block + off].map(|v| f_i64(i64::from(v))),
                        );
                        exp += cyclic_product(&fx.rings[row * width + p * stride + off], &dr);
                    }
                }
                assert_eq!(fx.decode(&limbs, s_idx * num_rows + row), exp);
            }
        }
        for bad in [-65i8, 64i8] {
            let mut oob = t_hat.as_flattened().to_vec();
            *oob.last_mut().unwrap() = bad;
            let oob_in = MultiSliceCyclicInput {
                t_hat_flat: &oob,
                t_hat_backing_bytes: None,
                ..base_in
            };
            // SAFETY: the cache value stays in its cell, which drops before `fx.aligned`; the RHS is copied.
            let res = unsafe { MetalCyclicQuotient::run_multi_slice_b(&view, &oob_in, 1) };
            assert!(matches!(res.unwrap(), Err(AkitaError::InvalidInput(_))));
        }
    }

    fn check_single_i8<const D: usize>(
        num_rows: usize,
        width: usize,
        digit_bound: u64,
        unaligned: bool,
    ) {
        let mut seed = 0x1234_5678_9abc_def0u64 ^ (D as u64) ^ ((num_rows as u64) << 16);
        let mut next = || {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            seed
        };
        let fx = CyclicFixture::<D>::new(num_rows, width, |_| {
            CyclotomicRing::from_coefficients(from_fn(|_| f_i64((next() as i64) >> 48)))
        });
        let (lo, span) = (-(digit_bound as i64), 2 * digit_bound);
        let digits: Vec<[i8; D]> = (0..width)
            .map(|c| {
                from_fn(|i| match (c + i) % 11 {
                    0 => 0,
                    1 => lo as i8,
                    2 => (digit_bound as i64 - 1) as i8,
                    _ => (lo + (next() % span) as i64) as i8,
                })
            })
            .collect();
        let tw = fx.twiddles();
        let (raw_mat, raw_dig) = (fx.aligned.as_slice(), digits.as_flattened());
        let (mat_pad, dig_pad);
        let (mat, dig_s) = if unaligned {
            let mut mp = vec![0i32; 16 + raw_mat.len() + 32];
            mp[16..16 + raw_mat.len()].copy_from_slice(raw_mat);
            mat_pad = PageAlignedBuffer::from_slice(&mp).unwrap();
            let mut dp = vec![0i8; 23 + raw_dig.len() + 37];
            dp[23..23 + raw_dig.len()].copy_from_slice(raw_dig);
            dig_pad = PageAlignedBuffer::from_slice(&dp).unwrap();
            (
                (&mat_pad.as_slice()[16..16 + raw_mat.len()], None, None),
                &dig_pad.as_slice()[23..23 + raw_dig.len()],
            )
        } else {
            dig_pad = PageAlignedBuffer::from_slice(raw_dig).unwrap();
            (
                (
                    raw_mat,
                    Some(fx.aligned.backing_bytes()),
                    Some(fx.aligned.device_cache()),
                ),
                dig_pad.as_slice(),
            )
        };
        let input = fx.single_i8_input(&tw, mat, dig_s, digit_bound);
        // SAFETY: when `matrix_backing_bytes` is `Some`, `fx.aligned` is page-aligned and
        // destroys the cached value before freeing its pages.
        let limbs = unsafe { MetalCyclicQuotient::run_single_i8_ntt(&input, 1) }
            .unwrap()
            .unwrap();
        if mat.2.is_some() {
            assert!(fx.aligned.device_cache().get().is_some());
            // SAFETY: when mapped, `fx.aligned` destroys the cached value before freeing the aligned pages.
            let cached_limbs = unsafe { MetalCyclicQuotient::run_single_i8_ntt(&input, 1) }
                .unwrap()
                .unwrap();
            assert_eq!(cached_limbs, limbs);
        }
        let d_rings: Vec<_> = digits
            .iter()
            .map(|r| CyclotomicRing::from_coefficients(r.map(|v| f_i64(i64::from(v)))))
            .collect();
        fx.assert_dot_matches(&limbs, &d_rings);
        if digit_bound < 128 {
            for bad in [digit_bound as i8, -(digit_bound as i8) - 1] {
                let mut bad_d = dig_s.to_vec();
                let mid = bad_d.len() / 2;
                bad_d[mid] = bad;
                let bad_input = SingleI8NttInput {
                    digits_flat: &bad_d,
                    ..input
                };
                // SAFETY: when `matrix_backing_bytes` is `Some`, `fx.aligned` destroys the
                // cached value before freeing the aligned pages.
                let res = unsafe { MetalCyclicQuotient::run_single_i8_ntt(&bad_input, 1) };
                assert!(matches!(res.unwrap(), Err(AkitaError::InvalidInput(_))));
            }
        }
    }

    #[test]
    fn metal_cyclic_a_b_and_single_i8_match_schoolbook_across_dims_and_extremes() {
        if Device::system_default().is_err() {
            return;
        }
        check_centered_a::<64>(2, 13);
        check_centered_a::<128>(2, 137);
        check_centered_a::<512>(2, 19);
        check_multi_slice_b::<64>(2, 8, 2, 23, 12);
        check_multi_slice_b::<128>(1, 2, 3, 7, 2);
        check_multi_slice_b::<512>(1, 4, 1, 10, 2);
        check_single_i8::<64>(2, 130, 8, false);
        check_single_i8::<128>(8, 70, 128, false);
        check_single_i8::<512>(1, 75, 4, true);
        // Shrinking pooled scratch reuse must not leak stale output or OOB flags.
        check_single_i8::<128>(4, 320, 8, false);
        check_single_i8::<128>(1, 48, 8, false);

        let q = (-F::one()).to_u128_checked().unwrap() + 1;
        let half = F::from_u128_reduced((q - 1) / 2);
        let extremes = [F::zero() - F::one(), half, F::zero() - half];
        let fx = CyclicFixture::<64>::new(2, 8, |i| {
            CyclotomicRing::from_coefficients([extremes[i % 3]; 64])
        });
        let tw = fx.twiddles();
        for d_val in [0i8, -128i8, 127i8] {
            let digits = vec![d_val; 8 * 64];
            let input = fx.single_i8_input(
                &tw,
                (
                    fx.aligned.as_slice(),
                    Some(fx.aligned.backing_bytes()),
                    Some(fx.aligned.device_cache()),
                ),
                &digits,
                128,
            );
            // SAFETY: when mapped, `fx.aligned` destroys the cached value before freeing the aligned pages.
            let limbs = unsafe { MetalCyclicQuotient::run_single_i8_ntt(&input, 1) }
                .unwrap()
                .unwrap();
            let rhs = vec![CyclotomicRing::from_coefficients([f_i64(i64::from(d_val)); 64]); 8];
            fx.assert_dot_matches(&limbs, &rhs);
        }
    }

    #[test]
    fn metal_cyclic_capacity_refusal_declines_to_cpu() {
        if Device::system_default().is_err() {
            return;
        }
        let fx = CyclicFixture::<64>::new(1, 8, |_| CyclotomicRing::zero());
        let tw = fx.twiddles();
        let view = fx.view(&tw, None);
        let z = PageAlignedBuffer::from_slice(&vec![0i32; 8 * 64]).unwrap();
        let t = PageAlignedBuffer::from_slice(&vec![0i8; 8 * 2 * 64]).unwrap();
        let ranges = [(0usize, 2usize), (2usize, 4usize)];
        let b_in = MultiSliceCyclicInput {
            t_hat_flat: t.as_slice(),
            t_hat_backing_bytes: Some(t.backing_bytes()),
            planes_per_claim: 8,
            per_block: 2,
            max_blocks: 2,
            slice_block_ranges: &ranges,
            digit_bound: 64,
        };
        let s_in = fx.single_i8_input(
            &tw,
            (
                fx.aligned.as_slice(),
                Some(fx.aligned.backing_bytes()),
                None,
            ),
            &t.as_slice()[..8 * 64],
            64,
        );
        Device::with_test_allocation_limit(0, || {
            // SAFETY: the allocations are page-aligned, live, and shared for these calls;
            // the matrix has no pin cache.
            let a = unsafe {
                MetalCyclicQuotient::run_centered_a(
                    &view,
                    z.as_slice(),
                    Some(z.backing_bytes()),
                    65_535,
                    1,
                )
            };
            assert!(a.is_none());
            // SAFETY: `t` supplies the immutable RHS backing range; the matrix has no cache.
            assert!(unsafe { MetalCyclicQuotient::run_multi_slice_b(&view, &b_in, 1) }.is_none());
            // SAFETY: `s_in` has `matrix_device_cache: None` and valid page-aligned backing.
            assert!(unsafe { MetalCyclicQuotient::run_single_i8_ntt(&s_in, 1) }.is_none());
        });
    }

    #[test]
    fn cyclic_dispatch_declines_short_matrix_view() {
        let fx = CyclicFixture::<64>::new(2, 8, |_| CyclotomicRing::zero());
        let tw = fx.twiddles();
        let mut view = fx.view(&tw, None);
        view.matrix_limbs = &view.matrix_limbs[..view.matrix_limbs.len() - 1];

        let z = [0i32; 8 * 64];
        // SAFETY: the prefix still starts at the live aligned allocation, and the RHS is copied.
        assert!(unsafe { MetalCyclicQuotient::run_centered_a(&view, &z, None, 1, 1) }.is_none());

        let digits = [0i8; 16 * 64];
        let b = MultiSliceCyclicInput {
            t_hat_flat: &digits,
            t_hat_backing_bytes: None,
            planes_per_claim: 8,
            per_block: 1,
            max_blocks: 4,
            slice_block_ranges: &[(0, 4), (4, 8)],
            digit_bound: 1,
        };
        // SAFETY: the same live matrix allocation is borrowed, and the digit RHS is copied.
        assert!(unsafe { MetalCyclicQuotient::run_multi_slice_b(&view, &b, 1) }.is_none());
    }

    #[test]
    fn cyclic_dispatch_declines_short_matrix_backing_extent() {
        let fx = CyclicFixture::<64>::new(1, 16, |_| CyclotomicRing::zero());
        let tw = fx.twiddles();
        let mut view = fx.view(&tw, None);
        let rhs = [0i32; 16 * 64];
        assert!(views_cover_cyclic_dispatch(&view, &rhs, None));
        view.matrix_backing_bytes = BorrowedReadOnlyBuffer::<i32>::page_size();
        assert!(!views_cover_cyclic_dispatch(&view, &rhs, None));
    }

    #[test]
    fn cyclic_dispatch_declines_short_rhs_backing_extent() {
        let fx = CyclicFixture::<64>::new(1, 128, |_| CyclotomicRing::zero());
        let tw = fx.twiddles();
        let view = fx.view(&tw, None);
        let rhs = PageAlignedBuffer::from_slice(&vec![0i32; 128 * 64]).unwrap();
        assert!(views_cover_cyclic_dispatch(
            &view,
            rhs.as_slice(),
            Some(rhs.backing_bytes()),
        ));
        let one_page = BorrowedReadOnlyBuffer::<i32>::page_size();
        assert!(!views_cover_cyclic_dispatch(
            &view,
            rhs.as_slice(),
            Some(one_page),
        ));
    }

    #[test]
    fn cyclic_prewire_registers_cancels_and_joins_on_guard_and_buffer_drop() {
        static PREWIRE_TEST_LOCK: Mutex<()> = Mutex::new(());
        let _test_guard = PREWIRE_TEST_LOCK
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let _reset = ClearInFlight(true);
        let state = shared_state().unwrap();
        let elems = BorrowedReadOnlyBuffer::<i32>::page_size() / size_of::<i32>();
        let buf = PageAlignedBuffer::from_slice(&vec![42i32; elems]).unwrap();

        // SAFETY: `buf` is page-aligned and destroys the cached value before freeing its pages.
        let h = unsafe {
            get_or_pin_matrix(
                &state.device,
                buf.as_slice(),
                buf.backing_bytes(),
                Some(buf.device_cache()),
                true,
            )
        }
        .unwrap()
        .unwrap();
        assert!(matches!(h, SliceHandle::Cached(_)));
        drop(h);
        // SAFETY: `buf` is page-aligned and destroys the cached value before freeing its pages.
        let s = unsafe {
            wrap_single_matrix_i32(
                &state.device,
                buf.as_slice(),
                Some(buf.backing_bytes()),
                Some(buf.device_cache()),
            )
        }
        .unwrap()
        .unwrap();
        assert!(matches!(s.backing, SliceHandle::Cached(_)));
        drop(s);

        let target_ptr = Arc::as_ptr(
            &buf.device_cache()
                .get()
                .unwrap()
                .downcast_ref::<CachedMatrixBuffer>()
                .unwrap()
                .buffer,
        );
        let (lock, cv) = prewire_sync();
        assert!(lock
            .lock()
            .unwrap()
            .entries
            .iter()
            .any(|w| Weak::as_ptr(w) == target_ptr));

        let g = begin_prewire_cached_matrices();
        assert!(g.active);
        drop(g);
        assert!(!lock.lock().unwrap().in_flight);

        let assert_waits = |do_drop: Box<dyn FnOnce() + Send>, check: &dyn Fn(&PrewireRegistry)| {
            {
                let mut reg = lock.lock().unwrap();
                reg.in_flight = true;
                reg.cancel_delay = false;
            }
            let done = Arc::new(AtomicBool::new(false));
            let done_bg = Arc::clone(&done);
            let t = std::thread::spawn(move || {
                do_drop();
                done_bg.store(true, Ordering::SeqCst);
            });
            std::thread::sleep(Duration::from_millis(10));
            assert!(!done.load(Ordering::SeqCst));
            {
                let mut reg = lock.lock().unwrap();
                check(&reg);
                reg.in_flight = false;
                cv.notify_all();
            }
            t.join().unwrap();
        };
        assert_waits(
            Box::new(|| drop(CyclicPrewireGuard { active: true })),
            &|r| assert!(r.cancel_delay),
        );
        assert_waits(Box::new(move || drop(buf)), &|r| {
            assert!(r.entries.iter().all(|w| Weak::as_ptr(w) != target_ptr));
        });
    }
}
