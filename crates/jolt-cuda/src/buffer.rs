use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::time::Instant;

use bytemuck::{must_cast_slice, must_cast_slice_mut, CheckedBitPattern, NoUninit, Pod};

use crate::context::{Context, ContextInner, Direction};
use crate::error::{CudaError, Violation};
use crate::stream::{Lane, Stream};
use crate::sys::{byte_len, DeviceAllocation, PinnedBuffer};

/// The byte [`ContextOptions::debug_poison`](crate::ContextOptions) fills new
/// buffers with.
const POISON: u8 = 0xA5;

/// `len` values of `T` in device memory from the context's stream-ordered
/// pool, owned by one [`Lane`] of one context.
///
/// Every operation on a buffer is enqueued on the stream of the lane that
/// owns it, so each follows the allocation and every earlier operation in
/// stream order. An operation given another lane's stream, or another
/// context's, fails with a [`Violation`] and enqueues nothing.
/// [`hand_to`](Self::hand_to) moves the buffer to another lane, and dropping
/// it frees the memory on its owning lane after every earlier operation.
///
/// [`copy_in`](Self::copy_in) and [`copy_out`](Self::copy_out) return once
/// their copy has completed. If waiting for it fails, the call returns that
/// error and relies on the driver to leave the host memory alone
/// afterwards, which NVIDIA does not document.
///
/// Values cross to the device as their bytes, so uploads need
/// [`NoUninit`], and read back as bytes the device wrote, so downloads need
/// [`Pod`] or an explicit read of the raw bits via [`Self::copy_out_bits`].
/// A buffer starts uninitialized: reading it before writing it
/// yields whatever bytes the memory held.
pub struct DeviceBuffer<T> {
    /// `None` when the values take no bytes.
    allocation: Option<DeviceAllocation>,
    len: usize,
    owner: Lane,
    context: Rc<ContextInner>,
    _element: PhantomData<T>,
}

impl<T> DeviceBuffer<T> {
    /// Allocates room for `len` values, in order on `stream`. The buffer
    /// belongs to `stream`'s lane. A buffer of zero bytes allocates nothing
    /// and passes a null pointer to kernels.
    pub fn alloc(stream: Stream<'_>, len: usize) -> Result<Self, CudaError> {
        const OPERATION: &str = "DeviceBuffer::alloc";
        let bytes = byte_len::<T>(OPERATION, len)?;
        let raw = stream.raw();
        let buffer = Self {
            allocation: NonZeroUsize::new(bytes)
                .map(|bytes| raw.allocate(&stream.context.pool, bytes))
                .transpose()?,
            len,
            owner: stream.lane(),
            context: Rc::clone(stream.context),
            _element: PhantomData,
        };
        if stream.context.debug_poison {
            if let Some(allocation) = &buffer.allocation {
                raw.fill(allocation, POISON)?;
            }
        }
        Ok(buffer)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The lane that owns the buffer.
    pub fn lane(&self) -> Lane {
        self.owner
    }

    /// Moves the buffer to `lane`: every operation enqueued on its current
    /// lane so far completes before any operation enqueued on `lane` after
    /// this call. If the handoff fails, the buffer stays on its current
    /// lane.
    pub fn hand_to(&mut self, lane: Lane) -> Result<(), CudaError> {
        if lane == self.owner {
            return Ok(());
        }
        let fence = self.context.stream(self.owner).record()?;
        self.context.stream(lane).wait(&fence)?;
        self.owner = lane;
        Ok(())
    }

    /// Copies all of `src`, which has the same length, into this buffer, in
    /// order on `stream`. Both buffers must belong to `stream`'s lane.
    pub fn copy_from(&mut self, stream: Stream<'_>, src: &Self) -> Result<(), CudaError> {
        const OPERATION: &str = "DeviceBuffer::copy_from";
        self.check(OPERATION, stream)?;
        src.check(OPERATION, stream)?;
        if src.len != self.len {
            return Err(CudaError::Contract {
                operation: OPERATION,
                violation: Violation::LengthMismatch {
                    from: src.len,
                    to: self.len,
                },
            });
        }
        stream
            .raw()
            .copy_device(src.allocation.as_ref(), self.allocation.as_ref())
    }

    pub(crate) fn address(&self, stream: Stream<'_>) -> Result<u64, CudaError> {
        self.check("cuLaunchKernel", stream)?;
        Ok(self.allocation.as_ref().map_or(0, |memory| memory.address))
    }

    fn check(&self, operation: &'static str, stream: Stream<'_>) -> Result<(), CudaError> {
        let violation = if !Rc::ptr_eq(&self.context, stream.context) {
            Violation::OtherContext
        } else if self.owner != stream.lane() {
            Violation::WrongLane {
                owner: self.owner,
                lane: stream.lane(),
            }
        } else {
            return Ok(());
        };
        Err(CudaError::Contract {
            operation,
            violation,
        })
    }
}

impl<T: NoUninit> DeviceBuffer<T> {
    /// Copies `src` into the buffer from element `offset`, on `stream`, and
    /// returns once the copy has completed. `src` may be pageable memory or
    /// a [`PinnedBuffer`], which copies at the DMA rate.
    pub fn copy_in(
        &mut self,
        stream: Stream<'_>,
        offset: usize,
        src: &[T],
    ) -> Result<(), CudaError> {
        const OPERATION: &str = "DeviceBuffer::copy_in";
        self.check(OPERATION, stream)?;
        let started = Instant::now();
        let bytes: &[u8] = must_cast_slice(src);
        stream.raw().copy_in(
            self.allocation.as_ref(),
            byte_len::<T>(OPERATION, offset)?,
            bytes,
        )?;
        self.context
            .count_transfer(Direction::HostToDevice, bytes.len(), started);
        Ok(())
    }
}

impl<T: Pod> DeviceBuffer<T> {
    /// Copies `dst.len()` values from element `offset` of the buffer into
    /// `dst`, on `stream`, and returns once the copy has completed. `dst`
    /// may be pageable memory or a [`PinnedBuffer`].
    pub fn copy_out(
        &self,
        stream: Stream<'_>,
        offset: usize,
        dst: &mut [T],
    ) -> Result<(), CudaError> {
        self.download("DeviceBuffer::copy_out", stream, offset, dst)
    }
}

impl<T: CheckedBitPattern<Bits: Pod>> DeviceBuffer<T> {
    /// Copies raw bits without constructing a `T`. For fields, validate
    /// each result with [`CudaField::read`](crate::CudaField::read).
    pub fn copy_out_bits(
        &self,
        stream: Stream<'_>,
        offset: usize,
        dst: &mut [T::Bits],
    ) -> Result<(), CudaError> {
        self.download("DeviceBuffer::copy_out_bits", stream, offset, dst)
    }

    fn download(
        &self,
        operation: &'static str,
        stream: Stream<'_>,
        offset: usize,
        dst: &mut [T::Bits],
    ) -> Result<(), CudaError> {
        self.check(operation, stream)?;
        let started = Instant::now();
        let bytes: &mut [u8] = must_cast_slice_mut(dst);
        let len = bytes.len();
        stream.raw().copy_out(
            self.allocation.as_ref(),
            byte_len::<T>(operation, offset)?,
            bytes,
        )?;
        self.context
            .count_transfer(Direction::DeviceToHost, len, started);
        Ok(())
    }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        let Some(allocation) = self.allocation.take() else {
            return;
        };
        if let Err(error) = self.context.stream(self.owner).free(allocation) {
            tracing::error!(%error, "leaking device memory");
        }
    }
}

impl<T: Pod> PinnedBuffer<T> {
    /// Allocates `len` zeroed values in `context`.
    pub fn zeroed(context: &Context, len: usize) -> Result<Self, CudaError> {
        Self::zeroed_in(&context.inner().raw, len)
    }
}
