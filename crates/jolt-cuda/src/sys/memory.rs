//! Device memory from stream-ordered pools, page-locked host memory, and the
//! copies between them.
//!
//! A copy between device memory and borrowed host memory waits for its
//! stream before it returns, under the bind it was enqueued under. It waits
//! even when enqueueing the copy failed, since that error may report earlier
//! work rather than say the copy was not queued. So the borrow covers every
//! access the device makes, even when the host memory is page-locked and the
//! driver reads or writes it directly. If the wait itself fails, the call
//! returns the error without knowing whether the copy ran, and relies on the
//! driver not touching the host memory of work on a stream whose
//! synchronization failed, which NVIDIA does not document.
//!
//! The one asynchronous host copy is the staged upload, whose source is the
//! staging's own page-locked memory. That memory tracks the copies that may
//! still read it ([`Reads`]): writing or freeing it waits for them, and once
//! nothing can order one of them, the memory is never written or freed again.

use std::ffi::{c_uint, c_void};
use std::marker::PhantomData;
use std::mem::{align_of, size_of, MaybeUninit};
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut, RangeInclusive};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;
use std::thread;

use bytemuck::Pod;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};
use rayon::{ThreadPool, ThreadPoolBuilder};

use super::{CUdevice, CUdeviceptr, CUmemoryPool, Driver, RawContext, RawEvent, RawStream};
use crate::error::{CudaError, Violation};

const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: c_uint = 4;
const CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT: c_uint = 5;
const CU_MEMPOOL_ATTR_USED_MEM_CURRENT: c_uint = 7;
const CU_MEMHOSTALLOC_WRITECOMBINED: c_uint = 0x04;
const PARALLEL_FILL_BYTES: usize = 1 << 20;
/// The sizes a staging's fill pool can have. A process whose available
/// parallelism is below the range fills on the calling thread.
const FILL_THREADS: RangeInclusive<usize> = 4..=6;

/// A device's memory pool, borrowed from the driver. A device's default
/// pool lives as long as the process; a pool the process selects for a
/// device must outlive every context created while it was selected.
pub(crate) struct RawPool {
    handle: CUmemoryPool,
    driver: &'static Driver,
}

impl PartialEq for RawPool {
    fn eq(&self, other: &Self) -> bool {
        self.handle == other.handle
    }
}

impl Driver {
    /// The pool `device` allocates from: its default pool, unless the
    /// process selected another with `cuDeviceSetMemPool`.
    pub(crate) fn device_pool(&'static self, device: CUdevice) -> Result<RawPool, CudaError> {
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a live out-pointer.
        let status = unsafe { (self.table.cuDeviceGetMemPool)(&raw mut handle, device) };
        self.check(status, "cuDeviceGetMemPool")?;
        Ok(RawPool {
            handle,
            driver: self,
        })
    }

    pub(crate) fn default_device_pool(
        &'static self,
        device: CUdevice,
    ) -> Result<RawPool, CudaError> {
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a live out-pointer.
        let status = unsafe { (self.table.cuDeviceGetDefaultMemPool)(&raw mut handle, device) };
        self.check(status, "cuDeviceGetDefaultMemPool")?;
        Ok(RawPool {
            handle,
            driver: self,
        })
    }
}

impl RawContext {
    pub(crate) fn free_memory(&self) -> Result<u64, CudaError> {
        let _bound = self.bind()?;
        let (mut free, mut total) = (0, 0);
        // SAFETY: the context is current and both out-pointers are live.
        let status = unsafe { (self.driver.table.cuMemGetInfo_v2)(&raw mut free, &raw mut total) };
        self.driver.check(status, "cuMemGetInfo_v2")?;
        Ok(free as u64)
    }
}

impl RawPool {
    fn byte_attribute(&self, attribute: c_uint) -> Result<u64, CudaError> {
        let mut bytes = 0u64;
        // SAFETY: the pool attributes queried here all return cuuint64_t.
        let status = unsafe {
            (self.driver.table.cuMemPoolGetAttribute)(
                self.handle,
                attribute,
                (&raw mut bytes).cast(),
            )
        };
        self.driver.check(status, "cuMemPoolGetAttribute")?;
        Ok(bytes)
    }

    pub(crate) fn release_threshold(&self) -> Result<u64, CudaError> {
        self.byte_attribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)
    }

    pub(crate) fn reusable_memory(&self) -> Result<u64, CudaError> {
        let reserved = self.byte_attribute(CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT)?;
        let used = self.byte_attribute(CU_MEMPOOL_ATTR_USED_MEM_CURRENT)?;
        // Another stream can allocate between the two snapshots.
        Ok(reserved.saturating_sub(used))
    }

    pub(crate) fn set_release_threshold(&self, mut bytes: u64) -> Result<(), CudaError> {
        // SAFETY: the attribute's value is a `cuuint64_t`, which `bytes` is.
        let status = unsafe {
            (self.driver.table.cuMemPoolSetAttribute)(
                self.handle,
                CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&raw mut bytes).cast(),
            )
        };
        self.driver.check(
            status,
            "cuMemPoolSetAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)",
        )
    }
}

/// Device memory from a pool, freed only by [`RawStream::free`].
pub(crate) struct DeviceAllocation {
    pub(crate) address: CUdeviceptr,
    bytes: NonZeroUsize,
}

/// The address `offset` bytes into `memory`, once `len` bytes from there are
/// known to lie inside it, or `None` when `len` is 0. `memory` is `None` for
/// a buffer of no bytes.
fn range(
    memory: Option<&DeviceAllocation>,
    operation: &'static str,
    offset: usize,
    len: usize,
) -> Result<Option<CUdeviceptr>, CudaError> {
    let capacity = memory.map_or(0, |memory| memory.bytes.get());
    if offset.checked_add(len).is_none_or(|end| end > capacity) {
        return Err(CudaError::Contract {
            operation,
            violation: Violation::OutOfBounds {
                offset,
                len,
                capacity,
            },
        });
    }
    Ok(memory
        .filter(|_| len != 0)
        .map(|memory| memory.address.wrapping_add(offset as CUdeviceptr)))
}

impl RawStream {
    /// Allocates `bytes` from `pool`. Operations enqueued on this stream
    /// after this call may use the memory; others must first wait for an
    /// event recorded after it.
    pub(crate) fn allocate(
        &self,
        pool: &RawPool,
        bytes: NonZeroUsize,
    ) -> Result<DeviceAllocation, CudaError> {
        let _bound = self.context.bind()?;
        let mut address = 0;
        // SAFETY: `address` is a live out-pointer, the pool and stream are
        // live, and the stream's context is current.
        let status = unsafe {
            (self.driver().table.cuMemAllocFromPoolAsync)(
                &raw mut address,
                bytes.get(),
                pool.handle,
                self.handle,
            )
        };
        self.driver().check(status, "cuMemAllocFromPoolAsync")?;
        Ok(DeviceAllocation { address, bytes })
    }

    /// Returns `allocation` to its pool after every operation enqueued on
    /// this stream so far. Every other use of it must already be ordered
    /// before this point of the stream.
    pub(crate) fn free(&self, allocation: DeviceAllocation) -> Result<(), CudaError> {
        let _bound = self.context.bind()?;
        // SAFETY: the address came from `cuMemAllocFromPoolAsync` and, since
        // `allocation` is consumed, is freed once.
        let status =
            unsafe { (self.driver().table.cuMemFreeAsync)(allocation.address, self.handle) };
        self.driver().check(status, "cuMemFreeAsync")
    }

    /// Sets every byte of `allocation` to `value`, in stream order.
    pub(crate) fn fill(&self, allocation: &DeviceAllocation, value: u8) -> Result<(), CudaError> {
        let _bound = self.context.bind()?;
        // SAFETY: the address and size are the allocation's own.
        let status = unsafe {
            (self.driver().table.cuMemsetD8Async)(
                allocation.address,
                value,
                allocation.bytes.get(),
                self.handle,
            )
        };
        self.driver().check(status, "cuMemsetD8Async")
    }

    /// Copies `src` into `dst` from byte `offset`, and returns once the copy
    /// has completed.
    pub(crate) fn copy_in(
        &self,
        dst: Option<&DeviceAllocation>,
        offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let Some(address) = range(dst, "cuMemcpyHtoDAsync_v2", offset, src.len())? else {
            return Ok(());
        };
        let bound = self.bind()?;
        // SAFETY: `address` starts `src.len()` bytes of `dst`. `src` stays
        // borrowed until the stream has synchronized under this bind (see
        // the module's note on a failed wait).
        let status = unsafe {
            (self.driver().table.cuMemcpyHtoDAsync_v2)(
                address,
                src.as_ptr().cast(),
                src.len(),
                self.handle,
            )
        };
        bound.synchronize_after(self.driver().check(status, "cuMemcpyHtoDAsync_v2"))
    }

    /// Copies `dst.len()` bytes of `src` from byte `offset` into `dst`, and
    /// returns once the copy has completed.
    pub(crate) fn copy_out(
        &self,
        src: Option<&DeviceAllocation>,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let Some(address) = range(src, "cuMemcpyDtoHAsync_v2", offset, dst.len())? else {
            return Ok(());
        };
        let bound = self.bind()?;
        // SAFETY: `address` starts `dst.len()` bytes of `src`, and any bytes
        // are valid in `dst`. `dst` stays exclusively borrowed until the
        // stream has synchronized under this bind (see the module's note on
        // a failed wait).
        let status = unsafe {
            (self.driver().table.cuMemcpyDtoHAsync_v2)(
                dst.as_mut_ptr().cast(),
                address,
                dst.len(),
                self.handle,
            )
        };
        bound.synchronize_after(self.driver().check(status, "cuMemcpyDtoHAsync_v2"))
    }

    /// Copies all of `src` into the start of `dst`, in stream order.
    pub(crate) fn copy_device(
        &self,
        src: Option<&DeviceAllocation>,
        dst: Option<&DeviceAllocation>,
    ) -> Result<(), CudaError> {
        const OPERATION: &str = "cuMemcpyDtoDAsync_v2";
        let bytes = src.map_or(0, |src| src.bytes.get());
        let (Some(from), Some(to)) = (
            range(src, OPERATION, 0, bytes)?,
            range(dst, OPERATION, 0, bytes)?,
        ) else {
            return Ok(());
        };
        let _bound = self.context.bind()?;
        // SAFETY: `from` and `to` start `bytes` bytes of `src` and `dst`,
        // both device memory.
        let status =
            unsafe { (self.driver().table.cuMemcpyDtoDAsync_v2)(to, from, bytes, self.handle) };
        self.driver().check(status, OPERATION)
    }

    /// Copies `src` into `dst` from byte `offset` through the two halves of
    /// `staging`: while one half's copy runs, the host fills the other.
    /// Returns `Ok` once every copy has completed. A range outside `dst`, or
    /// an abandoned `staging`, enqueues nothing.
    pub(crate) fn copy_in_staged(
        &self,
        staging: &mut RawStaging,
        dst: Option<&DeviceAllocation>,
        offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let base = range(dst, "cuMemcpyHtoDAsync_v2", offset, src.len())?;
        if staging
            .halves
            .iter()
            .any(|half| matches!(half.reads, Reads::Unordered))
        {
            return Err(CudaError::StagingAbandoned);
        }
        let Some(base) = base else {
            return Ok(());
        };
        let [first, second] = &mut staging.halves;
        let mut start = 0usize;
        let mut sent = Ok(());
        for (index, chunk) in src.chunks(staging.stage.get()).enumerate() {
            let half = if index.is_multiple_of(2) {
                &mut *first
            } else {
                &mut *second
            };
            // SAFETY: `range` checked that `src.len()` bytes from `base` lie
            // in `dst`, and `chunk` is the `chunk.len()` bytes of `src` from
            // byte `start`.
            sent = unsafe {
                self.send(
                    half,
                    chunk,
                    base.wrapping_add(start as CUdeviceptr),
                    &staging.fillers,
                )
            };
            if sent.is_err() {
                break;
            }
            start = start.wrapping_add(chunk.len());
        }
        let first = first.complete();
        let second = second.complete();
        sent.and(first).and(second)
    }

    /// Writes `chunk` into `half` once the copies that last read it have
    /// completed, then enqueues its copy to `address`.
    ///
    /// # Safety
    ///
    /// `address` starts `chunk.len()` bytes of device memory.
    unsafe fn send(
        &self,
        half: &mut PinnedMemory,
        chunk: &[u8],
        address: CUdeviceptr,
        fillers: &Fillers,
    ) -> Result<(), CudaError> {
        half.write(chunk, fillers)?;
        // Created before the copy is enqueued, so that creating it cannot fail
        // after.
        let event = RawEvent::new(&self.context)?;
        let bound = self.bind()?;
        half.reads = Reads::Unordered;
        // SAFETY: `address` starts `chunk.len()` bytes of device memory (the
        // caller's obligation), and `half` holds them. `half` stays
        // allocated and unwritten while the copy may read it: `half.reads`
        // covers the copy from before it is enqueued, and writing or freeing
        // `half` waits for its reads, or refuses while they are unordered.
        let status = unsafe {
            (self.driver().table.cuMemcpyHtoDAsync_v2)(
                address,
                half.pointer.as_ptr().cast_const().cast(),
                chunk.len(),
                self.handle,
            )
        };
        let ordered = self
            .driver()
            .check(status, "cuMemcpyHtoDAsync_v2")
            .and_then(|()| bound.record(&event));
        match ordered {
            Ok(()) => {
                half.reads = Reads::Before(event);
                Ok(())
            }
            Err(error) => match bound.synchronize() {
                Ok(()) => {
                    half.reads = Reads::Done;
                    Err(error)
                }
                Err(wait) => {
                    tracing::error!(%error, %wait, "abandoning a staging half a copy may still read");
                    Err(CudaError::StagingAbandoned)
                }
            },
        }
    }
}

/// The asynchronous copies that may still read page-locked memory.
enum Reads {
    Done,
    /// Those enqueued before this event.
    Before(RawEvent),
    /// A copy that may have been enqueued and that no event or wait covers
    /// yet. Once neither can, the memory is never written or freed again.
    Unordered,
}

/// Page-locked host memory from `cuMemHostAlloc`, freed on drop once the
/// copies that may read it have completed, and leaked if they cannot be
/// waited for.
struct PinnedMemory {
    pointer: NonNull<u8>,
    bytes: NonZeroUsize,
    reads: Reads,
    context: Arc<RawContext>,
}

impl PinnedMemory {
    /// Uninitialized memory of `bytes` bytes, aligned to `align`.
    fn new(
        context: &Arc<RawContext>,
        bytes: NonZeroUsize,
        align: usize,
        flags: c_uint,
    ) -> Result<Self, CudaError> {
        let mut pointer: *mut c_void = ptr::null_mut();
        {
            let _bound = context.bind()?;
            // SAFETY: `pointer` is a live out-pointer and the context is current.
            let status = unsafe {
                (context.driver.table.cuMemHostAlloc)(&raw mut pointer, bytes.get(), flags)
            };
            context.driver.check(status, "cuMemHostAlloc")?;
        }
        let address = pointer as usize;
        let Some(pointer) = NonNull::new(pointer.cast::<u8>()) else {
            return Err(CudaError::UnusablePinnedMemory { address, align });
        };
        // Built before the alignment check, so that dropping it frees
        // misaligned memory.
        let memory = Self {
            pointer,
            bytes,
            reads: Reads::Done,
            context: Arc::clone(context),
        };
        if address.checked_rem(align) != Some(0) {
            return Err(CudaError::UnusablePinnedMemory { address, align });
        }
        Ok(memory)
    }

    /// Waits for the copies that may read the memory.
    fn complete(&mut self) -> Result<(), CudaError> {
        match &self.reads {
            Reads::Done => {}
            Reads::Before(event) => event.synchronize()?,
            Reads::Unordered => return Err(CudaError::StagingAbandoned),
        }
        self.reads = Reads::Done;
        Ok(())
    }

    /// Copies `src` into the start of the memory, once the copies that may
    /// read it have completed.
    fn write(&mut self, src: &[u8], fillers: &Fillers) -> Result<(), CudaError> {
        if src.len() > self.bytes.get() {
            return Err(CudaError::Contract {
                operation: "write to pinned memory",
                violation: Violation::OutOfBounds {
                    offset: 0,
                    len: src.len(),
                    capacity: self.bytes.get(),
                },
            });
        }
        self.complete()?;
        // SAFETY: the memory holds at least `src.len()` bytes, no copy reads
        // it (`complete`), and `&mut self` excludes every other access.
        let dst = unsafe {
            slice::from_raw_parts_mut(self.pointer.as_ptr().cast::<MaybeUninit<u8>>(), src.len())
        };
        fillers.copy(src, dst);
        Ok(())
    }
}

impl Drop for PinnedMemory {
    fn drop(&mut self) {
        if let Err(error) = self.complete() {
            tracing::error!(%error, "leaking pinned host memory a copy may still read");
            return;
        }
        let freed = self.context.bind().and_then(|_bound| {
            // SAFETY: the pointer came from `cuMemHostAlloc` and is freed
            // only here. No borrow of the memory is live, and no copy uses
            // it: `complete` waited for the staged copies that read it, and
            // every other copy finished before its call returned (see the
            // module's note on a failed wait). A kernel given the address
            // has completed, as its launcher's caller guarantees.
            let status =
                unsafe { (self.context.driver.table.cuMemFreeHost)(self.pointer.as_ptr().cast()) };
            self.context.driver.check(status, "cuMemFreeHost")
        });
        if let Err(error) = freed {
            tracing::error!(%error, "leaking pinned host memory");
        }
    }
}

/// Page-locked host memory holding `len` values of `T`, zeroed when created
/// and freed on drop.
///
/// It dereferences to `[T]`. Copies between it and a
/// [`DeviceBuffer`](crate::DeviceBuffer) through that slice run at the DMA
/// rate, without the copy through a driver buffer that pageable memory
/// takes. Each such copy has completed when its call returns `Ok`.
pub struct PinnedBuffer<T> {
    /// `None` when the values take no bytes.
    memory: Option<PinnedMemory>,
    len: usize,
    _element: PhantomData<T>,
}

impl<T: Pod> PinnedBuffer<T> {
    pub(crate) fn zeroed_in(context: &Arc<RawContext>, len: usize) -> Result<Self, CudaError> {
        let bytes = byte_len::<T>("PinnedBuffer::zeroed", len)?;
        let memory = NonZeroUsize::new(bytes)
            .map(|bytes| PinnedMemory::new(context, bytes, align_of::<T>(), 0))
            .transpose()?;
        if let Some(memory) = &memory {
            // SAFETY: the memory holds `memory.bytes` bytes, and nothing else
            // refers to it yet.
            unsafe { ptr::write_bytes(memory.pointer.as_ptr(), 0, memory.bytes.get()) };
        }
        Ok(Self {
            memory,
            len,
            _element: PhantomData,
        })
    }

    fn elements(&self) -> *mut T {
        self.memory
            .as_ref()
            .map_or(NonNull::dangling().as_ptr(), |memory| {
                memory.pointer.as_ptr().cast()
            })
    }
}

impl<T: Pod> Deref for PinnedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `elements` is aligned for `T` (checked when allocated, or
        // dangling for no bytes) and holds `len` values. They were zeroed
        // when created and are written only through these slices, by copies
        // that complete before their call returns (see the module's note on
        // a failed wait), or by a kernel given their address, whose
        // launcher's caller keeps the host away until it completes. Every
        // bit pattern is a valid `T`.
        unsafe { slice::from_raw_parts(self.elements(), self.len) }
    }
}

impl<T: Pod> DerefMut for PinnedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as for `deref`, and `&mut self` excludes every other
        // access.
        unsafe { slice::from_raw_parts_mut(self.elements(), self.len) }
    }
}

/// The two page-locked halves of a staged upload, each `stage` bytes.
pub(crate) struct RawStaging {
    halves: [PinnedMemory; 2],
    stage: NonZeroUsize,
    fillers: Fillers,
}

impl RawStaging {
    pub(crate) fn new(context: &Arc<RawContext>, stage: NonZeroUsize) -> Result<Self, CudaError> {
        // Only the device reads these halves, and `Fillers::copy`, their one
        // writer, fences what each thread stores, so they are write-combined
        // where that fence exists, on x86-64. `PinnedBuffer` stays ordinary
        // memory: the host reads it and writes it without a fence.
        let flags = if cfg!(target_arch = "x86_64") {
            CU_MEMHOSTALLOC_WRITECOMBINED
        } else {
            0
        };
        let half = || PinnedMemory::new(context, stage, 1, flags);
        Ok(Self {
            halves: [half()?, half()?],
            stage,
            fillers: Fillers::new(stage),
        })
    }
}

/// The threads that fill a staging's halves: a private pool, or the calling
/// thread alone.
struct Fillers(Option<ThreadPool>);

impl Fillers {
    fn new(stage: NonZeroUsize) -> Self {
        // Prover Rayon workers may all be waiting on this gang. Use a bounded
        // private pool and fall back to the calling thread on small hosts.
        let pool = (stage.get() >= PARALLEL_FILL_BYTES)
            .then(thread::available_parallelism)
            .and_then(Result::ok)
            .filter(|n| n.get() >= *FILL_THREADS.start())
            .and_then(|n| {
                ThreadPoolBuilder::new()
                    .num_threads(n.get().min(*FILL_THREADS.end()))
                    .build()
                    .ok()
            });
        Self(pool)
    }

    /// Copies `src` over `dst`, which has the same length. From
    /// [`PARALLEL_FILL_BYTES`] up, the pool copies it in as many stripes as
    /// it has threads. Below that, or without a pool, the calling thread
    /// copies it. On x86-64 every thread that stored bytes has fenced them
    /// when this returns.
    fn copy(&self, src: &[u8], dst: &mut [MaybeUninit<u8>]) {
        let fill = |(dst, src): (&mut [MaybeUninit<u8>], &[u8])| {
            let _ = dst.write_copy_of_slice(src);
            // A processor may hold stores to write-combined memory in its
            // write-combining buffers, which a device's read of the memory
            // does not see. A fence drains only the buffers of the processor
            // that executes it, so each thread fences after its own stores.
            #[cfg(target_arch = "x86_64")]
            {
                // SAFETY: `sfence` needs SSE, which every x86-64 processor has.
                unsafe { std::arch::x86_64::_mm_sfence() };
            }
        };
        match self.0.as_ref().filter(|_| src.len() >= PARALLEL_FILL_BYTES) {
            Some(pool) => {
                let stripe = src
                    .len()
                    .div_ceil(pool.current_num_threads())
                    .next_multiple_of(64);
                pool.install(|| {
                    dst.par_chunks_mut(stripe)
                        .zip_eq(src.par_chunks(stripe))
                        .for_each(fill);
                });
            }
            None => fill((dst, src)),
        }
    }
}

/// The bytes of `len` values of `T`.
pub(crate) fn byte_len<T>(operation: &'static str, len: usize) -> Result<usize, CudaError> {
    len.checked_mul(size_of::<T>()).ok_or(CudaError::Contract {
        operation,
        violation: Violation::TooLarge {
            len,
            element_bytes: size_of::<T>(),
        },
    })
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests build their own pools")]
mod tests {
    use super::*;

    /// Each pool size `Fillers::new` can build, below the threshold and at
    /// lengths from it up whose stripes divide the length exactly (at four
    /// threads), leave a short last stripe, or end off a multiple of 64 bytes.
    #[test]
    fn fillers_copy_every_byte_at_each_pool_size() {
        for threads in FILL_THREADS {
            let pool = ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let fillers = Fillers(Some(pool));
            for len in [
                PARALLEL_FILL_BYTES - 1,
                PARALLEL_FILL_BYTES,
                PARALLEL_FILL_BYTES + 3,
            ] {
                let src: Vec<u8> = (0..len as u64)
                    .map(|index| (index.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8)
                    .collect();
                let mut dst: Vec<_> = src.iter().map(|byte| MaybeUninit::new(!byte)).collect();
                fillers.copy(&src, &mut dst);
                // SAFETY: every byte was initialized when `dst` was built.
                let copied = unsafe { dst.assume_init_ref() };
                assert!(copied == src, "{threads} threads, {len} bytes");
            }
        }
    }
}
