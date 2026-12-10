//! Device memory from stream-ordered pools, page-locked host memory, and the
//! copies between them.
//!
//! A copy between device memory and borrowed host memory returns only once
//! it has completed, so the borrow covers every access the device makes,
//! even when the host memory is page-locked and the driver reads or writes it
//! directly. The one asynchronous host copy is the staged upload, whose
//! source is the staging's own page-locked memory: that memory keeps the
//! event after its last copy, and writing or freeing it waits for the event.

use std::ffi::{c_uint, c_void};
use std::marker::PhantomData;
use std::mem::{align_of, replace, size_of};
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut};
use std::ptr::{self, NonNull};
use std::slice;
use std::sync::Arc;

use bytemuck::Pod;

use super::{CUdevice, CUdeviceptr, CUmemoryPool, Driver, RawContext, RawEvent, RawStream};
use crate::error::{CudaError, Violation};

/// `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD`, whose value is a `cuuint64_t`.
const CU_MEMPOOL_ATTR_RELEASE_THRESHOLD: c_uint = 4;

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

impl RawPool {
    /// Bytes of freed memory the pool keeps rather than returning to the
    /// system at the next synchronization. The driver's default is 0.
    pub(crate) fn release_threshold(&self) -> Result<u64, CudaError> {
        let mut bytes = 0u64;
        // SAFETY: the attribute's value is a `cuuint64_t`, which `bytes` is.
        let status = unsafe {
            (self.driver.table.cuMemPoolGetAttribute)(
                self.handle,
                CU_MEMPOOL_ATTR_RELEASE_THRESHOLD,
                (&raw mut bytes).cast(),
            )
        };
        self.driver.check(
            status,
            "cuMemPoolGetAttribute(CU_MEMPOOL_ATTR_RELEASE_THRESHOLD)",
        )?;
        Ok(bytes)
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

/// Device memory from a pool, freed only by [`RawStream::free`]. An empty
/// allocation holds no device memory.
pub(crate) struct DeviceAllocation {
    address: CUdeviceptr,
    bytes: usize,
}

impl DeviceAllocation {
    const EMPTY: Self = Self {
        address: 0,
        bytes: 0,
    };

    /// Takes the allocation out, leaving an empty one.
    pub(crate) fn take(&mut self) -> Self {
        replace(self, Self::EMPTY)
    }

    /// The address `offset` bytes in, once `len` bytes from there are known
    /// to lie inside the allocation.
    fn range(
        &self,
        operation: &'static str,
        offset: usize,
        len: usize,
    ) -> Result<CUdeviceptr, CudaError> {
        match offset.checked_add(len) {
            Some(end) if end <= self.bytes => Ok(self.address.wrapping_add(offset as CUdeviceptr)),
            _ => Err(CudaError::Contract {
                operation,
                violation: Violation::OutOfBounds {
                    offset,
                    len,
                    capacity: self.bytes,
                },
            }),
        }
    }
}

impl RawStream {
    /// Allocates `bytes` from `pool`. Operations enqueued on this stream
    /// after this call may use the memory; others must first wait for an
    /// event recorded after it.
    pub(crate) fn allocate(
        &self,
        pool: &RawPool,
        bytes: usize,
    ) -> Result<DeviceAllocation, CudaError> {
        if bytes == 0 {
            return Ok(DeviceAllocation::EMPTY);
        }
        let _bound = self.context.bind()?;
        let mut address = 0;
        // SAFETY: `address` is a live out-pointer, the pool and stream are
        // live, and the stream's context is current.
        let status = unsafe {
            (self.driver().table.cuMemAllocFromPoolAsync)(
                &raw mut address,
                bytes,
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
        if allocation.bytes == 0 {
            return Ok(());
        }
        let _bound = self.context.bind()?;
        // SAFETY: the address came from `cuMemAllocFromPoolAsync` and, since
        // `allocation` is consumed, is freed once.
        let status =
            unsafe { (self.driver().table.cuMemFreeAsync)(allocation.address, self.handle) };
        self.driver().check(status, "cuMemFreeAsync")
    }

    /// Sets every byte of `allocation` to `value`, in stream order.
    pub(crate) fn fill(&self, allocation: &DeviceAllocation, value: u8) -> Result<(), CudaError> {
        if allocation.bytes == 0 {
            return Ok(());
        }
        let _bound = self.context.bind()?;
        // SAFETY: the address and size are the allocation's own.
        let status = unsafe {
            (self.driver().table.cuMemsetD8Async)(
                allocation.address,
                value,
                allocation.bytes,
                self.handle,
            )
        };
        self.driver().check(status, "cuMemsetD8Async")
    }

    /// Copies `src` into `dst` from byte `offset`, and returns once the copy
    /// has completed.
    pub(crate) fn copy_in(
        &self,
        dst: &DeviceAllocation,
        offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let address = dst.range("cuMemcpyHtoDAsync_v2", offset, src.len())?;
        if src.is_empty() {
            return Ok(());
        }
        let _bound = self.context.bind()?;
        // SAFETY: `address` starts `src.len()` bytes of `dst`. `src` stays
        // borrowed until `synchronize` returns, after the copy has completed
        // or the context has failed and will not run it.
        let status = unsafe {
            (self.driver().table.cuMemcpyHtoDAsync_v2)(
                address,
                src.as_ptr().cast(),
                src.len(),
                self.handle,
            )
        };
        self.driver().check(status, "cuMemcpyHtoDAsync_v2")?;
        self.synchronize()
    }

    /// Copies `dst.len()` bytes of `src` from byte `offset` into `dst`, and
    /// returns once the copy has completed.
    pub(crate) fn copy_out(
        &self,
        src: &DeviceAllocation,
        offset: usize,
        dst: &mut [u8],
    ) -> Result<(), CudaError> {
        let address = src.range("cuMemcpyDtoHAsync_v2", offset, dst.len())?;
        if dst.is_empty() {
            return Ok(());
        }
        let _bound = self.context.bind()?;
        // SAFETY: `address` starts `dst.len()` bytes of `src`, and any bytes
        // are valid in `dst`. `dst` stays exclusively borrowed until
        // `synchronize` returns, after the copy has completed or the context
        // has failed and will not run it.
        let status = unsafe {
            (self.driver().table.cuMemcpyDtoHAsync_v2)(
                dst.as_mut_ptr().cast(),
                address,
                dst.len(),
                self.handle,
            )
        };
        self.driver().check(status, "cuMemcpyDtoHAsync_v2")?;
        self.synchronize()
    }

    /// Copies all of `src` into the start of `dst`, in stream order.
    pub(crate) fn copy_device(
        &self,
        src: &DeviceAllocation,
        dst: &DeviceAllocation,
    ) -> Result<(), CudaError> {
        let target = dst.range("cuMemcpyDtoDAsync_v2", 0, src.bytes)?;
        if src.bytes == 0 {
            return Ok(());
        }
        let _bound = self.context.bind()?;
        // SAFETY: `target` starts `src.bytes` bytes of `dst`, and both are
        // device memory.
        let status = unsafe {
            (self.driver().table.cuMemcpyDtoDAsync_v2)(target, src.address, src.bytes, self.handle)
        };
        self.driver().check(status, "cuMemcpyDtoDAsync_v2")
    }

    /// Copies `src` into `dst` from byte `offset` through the two halves of
    /// `staging`: while one half's copy runs, the host fills the other.
    /// Returns once every copy has completed, so `src` is read only during
    /// the call. A range outside `dst` enqueues nothing.
    pub(crate) fn copy_in_staged(
        &self,
        staging: &mut RawStaging,
        dst: &DeviceAllocation,
        offset: usize,
        src: &[u8],
    ) -> Result<(), CudaError> {
        let _ = dst.range("cuMemcpyHtoDAsync_v2", offset, src.len())?;
        let [first, second] = &mut staging.halves;
        let mut target = offset;
        let mut sent = Ok(());
        for (index, chunk) in src.chunks(staging.stage.get()).enumerate() {
            let half = if index.is_multiple_of(2) {
                &mut *first
            } else {
                &mut *second
            };
            sent = self.send(half, chunk, dst, target);
            if sent.is_err() {
                break;
            }
            target = target.wrapping_add(chunk.len());
        }
        let first = first.complete();
        let second = second.complete();
        sent.and(first).and(second)
    }

    /// Writes `chunk` into `half` once the copy that last read it has
    /// completed, then enqueues its copy to byte `target` of `dst`.
    fn send(
        &self,
        half: &mut PinnedMemory,
        chunk: &[u8],
        dst: &DeviceAllocation,
        target: usize,
    ) -> Result<(), CudaError> {
        let address = dst.range("cuMemcpyHtoDAsync_v2", target, chunk.len())?;
        half.write(chunk)?;
        // Created before the copy, so that only recording it can fail after
        // the copy is enqueued.
        let event = RawEvent::new(&self.context)?;
        {
            let _bound = self.context.bind()?;
            // SAFETY: `address` starts `chunk.len()` bytes of `dst`, and
            // `half` holds them. `half` stays allocated and unwritten until
            // `event` completes: writing it and dropping it wait for its
            // `in_flight` event.
            let status = unsafe {
                (self.driver().table.cuMemcpyHtoDAsync_v2)(
                    address,
                    half.pointer.as_ptr().cast_const().cast(),
                    chunk.len(),
                    self.handle,
                )
            };
            self.driver().check(status, "cuMemcpyHtoDAsync_v2")?;
        }
        if let Err(error) = self.record_at(&event) {
            // Recording fails only in a failed context, which runs no
            // further work; wait for the stream all the same, since nothing
            // else orders a later write or free of `half` after the copy.
            if let Err(wait) = self.synchronize() {
                tracing::error!(error = %wait, "cannot wait for a staged copy");
            }
            return Err(error);
        }
        half.in_flight = Some(event);
        Ok(())
    }
}

/// Page-locked host memory from `cuMemHostAlloc`, freed on drop. `in_flight`
/// is the event after the last asynchronous copy that reads the memory; a
/// host write, and freeing, wait for it.
struct PinnedMemory {
    pointer: NonNull<u8>,
    bytes: usize,
    in_flight: Option<RawEvent>,
    context: Arc<RawContext>,
}

impl PinnedMemory {
    /// Uninitialized memory of `bytes` bytes, aligned to `align`.
    fn new(context: &Arc<RawContext>, bytes: usize, align: usize) -> Result<Self, CudaError> {
        let mut memory = Self {
            pointer: NonNull::dangling(),
            bytes: 0,
            in_flight: None,
            context: Arc::clone(context),
        };
        if bytes == 0 {
            return Ok(memory);
        }
        let mut pointer: *mut c_void = ptr::null_mut();
        {
            let _bound = context.bind()?;
            // SAFETY: `pointer` is a live out-pointer, and the context is
            // current. Flags 0 request ordinary page-locked memory.
            let status =
                unsafe { (context.driver.table.cuMemHostAlloc)(&raw mut pointer, bytes, 0) };
            context.driver.check(status, "cuMemHostAlloc")?;
        }
        let address = pointer as usize;
        let Some(pointer) = NonNull::new(pointer.cast::<u8>()) else {
            return Err(CudaError::UnusablePinnedMemory { address, align });
        };
        memory.pointer = pointer;
        memory.bytes = bytes;
        if address.checked_rem(align) != Some(0) {
            return Err(CudaError::UnusablePinnedMemory { address, align });
        }
        Ok(memory)
    }

    /// Waits for the copy in flight, if any.
    fn complete(&mut self) -> Result<(), CudaError> {
        if let Some(event) = &self.in_flight {
            event.synchronize()?;
        }
        self.in_flight = None;
        Ok(())
    }

    /// Copies `src` into the start of the memory, once the copy that last
    /// read it has completed.
    fn write(&mut self, src: &[u8]) -> Result<(), CudaError> {
        if src.len() > self.bytes {
            return Err(CudaError::Contract {
                operation: "write to pinned memory",
                violation: Violation::OutOfBounds {
                    offset: 0,
                    len: src.len(),
                    capacity: self.bytes,
                },
            });
        }
        self.complete()?;
        // SAFETY: the memory holds at least `src.len()` bytes, no copy reads
        // it (`complete`), and `&mut self` excludes every other access.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.pointer.as_ptr(), src.len()) };
        Ok(())
    }
}

impl Drop for PinnedMemory {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        if let Err(error) = self.complete() {
            tracing::error!(%error, "leaking pinned host memory a copy may still read");
            return;
        }
        let bound = self.context.bind();
        // SAFETY: the pointer came from `cuMemHostAlloc` and is freed only
        // here, when no copy reads the memory and no borrow of it is live.
        let status =
            unsafe { (self.context.driver.table.cuMemFreeHost)(self.pointer.as_ptr().cast()) };
        let freed = bound.and_then(|_bound| self.context.driver.check(status, "cuMemFreeHost"));
        if let Err(error) = freed {
            tracing::error!(%error, "cannot free pinned host memory");
        }
    }
}

/// Page-locked host memory holding `len` values of `T`, zeroed when created
/// and freed on drop.
///
/// It dereferences to `[T]`. Copies between it and a
/// [`DeviceBuffer`](crate::DeviceBuffer) through that slice run at the DMA
/// rate, without the copy through a driver buffer that pageable memory
/// takes. Each such copy completes before its call returns.
pub struct PinnedBuffer<T> {
    memory: PinnedMemory,
    len: usize,
    _element: PhantomData<T>,
}

impl<T: Pod> PinnedBuffer<T> {
    pub(crate) fn zeroed_in(context: &Arc<RawContext>, len: usize) -> Result<Self, CudaError> {
        let bytes = byte_len::<T>("PinnedBuffer::zeroed", len)?;
        let memory = PinnedMemory::new(context, bytes, align_of::<T>())?;
        // SAFETY: the memory holds `bytes` bytes, and nothing else refers to
        // it yet.
        unsafe { ptr::write_bytes(memory.pointer.as_ptr(), 0, memory.bytes) };
        Ok(Self {
            memory,
            len,
            _element: PhantomData,
        })
    }

    fn elements(&self) -> *mut T {
        if self.memory.bytes == 0 {
            NonNull::<T>::dangling().as_ptr()
        } else {
            self.memory.pointer.as_ptr().cast()
        }
    }
}

impl<T: Pod> Deref for PinnedBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        // SAFETY: `elements` is aligned for `T` (checked when allocated, or
        // dangling for no bytes) and holds `len` values. They were zeroed
        // when created and are written only through these slices or by
        // copies that complete before their call returns, and every bit
        // pattern is a valid `T`. A `PinnedBuffer` never has a copy in
        // flight.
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
}

impl RawStaging {
    pub(crate) fn new(context: &Arc<RawContext>, stage: NonZeroUsize) -> Result<Self, CudaError> {
        Ok(Self {
            halves: [
                PinnedMemory::new(context, stage.get(), 1)?,
                PinnedMemory::new(context, stage.get(), 1)?,
            ],
            stage,
        })
    }

    pub(crate) fn stage(&self) -> NonZeroUsize {
        self.stage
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
