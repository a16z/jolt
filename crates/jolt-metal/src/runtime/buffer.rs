use crate::runtime::BufferHeap;
use std::marker::PhantomData;
use std::mem::{size_of, MaybeUninit};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use bytemuck::checked::{self, CheckedBitPattern};
use bytemuck::{NoUninit, Zeroable};

use crate::error::{CapacityLimit, MetalError};
use crate::runtime::device::Device;
use crate::runtime::sys::RawBuffer;

#[derive(Default)]
pub(crate) struct BufferAccess {
    completion_pending: AtomicBool,
}

impl BufferAccess {
    pub(crate) fn require_available(&self, operation: &'static str) -> Result<(), MetalError> {
        if self.completion_pending.load(Ordering::Acquire) {
            return Err(MetalError::BufferUnavailable { operation });
        }
        Ok(())
    }

    pub(crate) fn begin_submission(&self) -> Result<(), MetalError> {
        self.completion_pending
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .map(|_| ())
            .map_err(|_| MetalError::BufferUnavailable {
                operation: "GPU dispatch",
            })
    }

    pub(crate) fn confirm_completion(&self) {
        self.completion_pending.store(false, Ordering::Release);
    }
}

/// A Metal buffer holding `len` logical values of `T`. Shared storage permits
/// host views; explicit private storage requires a copy to shared storage.
/// Zero-sized element types are rejected at construction.
///
/// # Host and GPU access
///
/// A [`Batch`](crate::runtime::Batch) borrows the buffers it binds for its
/// whole lifetime, and the GPU runs the batch only inside
/// [`Batch::commit_and_wait`](crate::runtime::Batch::commit_and_wait), which
/// blocks until the GPU finishes. Host views need `&mut self`, so the borrow
/// checker rules out a host view while the call is active. If the runtime
/// cannot confirm completion, the buffer remains unavailable to host reads
/// and later dispatches.
/// Ownership may move between threads when `T: Send`; host views still require
/// an exclusive borrow and confirmed GPU completion.
pub struct DeviceBuffer<T> {
    pub(crate) sys: RawBuffer,
    pub(crate) access: BufferAccess,
    len: usize,
    pub(crate) byte_len: usize,
    pub(crate) device_id: u64,
    _element: PhantomData<T>,
    pub(crate) heap: Option<Arc<BufferHeap>>,
}

impl<T> DeviceBuffer<T> {
    /// Heap backing this allocation, if it was admitted by a heap.
    pub fn heap(&self) -> Option<&Arc<BufferHeap>> {
        self.heap.as_ref()
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Shortens the logical prefix without reallocating or changing its initialized
    /// state. A length above the current length leaves the buffer unchanged.
    pub fn truncate(&mut self, len: usize) -> Result<(), MetalError> {
        self.access.require_available("prefix truncation")?;
        let len = len.min(self.len);
        let byte_len = Self::checked_byte_len(len)?;
        self.len = len;
        self.byte_len = byte_len;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Actual backing allocation bytes, which may exceed the logical prefix.
    pub fn allocation_bytes(&self) -> usize {
        self.sys.allocation_bytes()
    }

    pub(crate) fn checked_byte_len(len: usize) -> Result<usize, MetalError> {
        if size_of::<T>() == 0 {
            return Err(MetalError::ZeroSizedElement);
        }
        let byte_len = len
            .checked_mul(size_of::<T>())
            .ok_or(MetalError::CapacityExceeded {
                limit: CapacityLimit::AddressSpace,
                requested: (len as u128).saturating_mul(size_of::<T>() as u128),
                available: usize::MAX as u128,
            })?;
        Ok(byte_len)
    }

    fn byte_len(device: &Device, len: usize) -> Result<usize, MetalError> {
        let bytes = Self::checked_byte_len(len)?;
        device.admit_allocation(bytes)?;
        Ok(bytes)
    }

    fn require_host_storage(&self) -> Result<(), MetalError> {
        if self.sys.is_private() {
            return Err(MetalError::InvalidReadback {
                reason: "private storage requires an explicit copy to shared storage".into(),
            });
        }
        Ok(())
    }

    pub(crate) fn from_sys(device: &Device, sys: RawBuffer, len: usize, byte_len: usize) -> Self {
        Self {
            sys,
            access: BufferAccess::default(),
            len,
            byte_len,
            device_id: device.registry_id,
            _element: PhantomData,
            heap: None,
        }
    }
}

impl<T: NoUninit> DeviceBuffer<T> {
    /// Reuses available storage for a new, wholly uninitialized logical
    /// prefix of the same element type. This allocates nothing and preserves the
    /// completion guard. The caller must overwrite every new logical element
    /// before publishing it, even if the old allocation held initialized data.
    pub fn recycle_uninit(self, len: usize) -> Result<DeviceBuffer<MaybeUninit<T>>, MetalError> {
        self.access.require_available("storage reuse")?;
        let byte_len = Self::checked_byte_len(len)?;
        if byte_len > self.allocation_bytes() {
            return Err(MetalError::InvalidReadback {
                reason: "reused logical prefix exceeds allocation capacity".into(),
            });
        }
        Ok(DeviceBuffer {
            sys: self.sys,
            access: self.access,
            len,
            byte_len,
            device_id: self.device_id,
            _element: PhantomData,
            heap: self.heap,
        })
    }

    /// Copies `data` into a new device buffer.
    pub fn from_slice(device: &Device, data: &[T]) -> Result<Self, MetalError> {
        let byte_len = Self::byte_len(device, data.len())?;
        let sys = device
            .sys
            .new_buffer_with_bytes(bytemuck::cast_slice(data))?;
        Ok(Self::from_sys(device, sys, data.len(), byte_len))
    }

    /// Runs `consume` with a read-only device view of `data`, which lasts
    /// for that call alone. Page-aligned whole pages are wrapped where they
    /// lie; any other slice is copied as [`Self::from_slice`] copies it.
    ///
    /// # Safety
    /// No dispatch may write through the view: a wrapped view is the
    /// caller's own memory behind a shared reference. If a batch that binds
    /// the view ends without confirmed completion, `data` must stay
    /// allocated for as long as the device may still run that batch.
    pub unsafe fn with_view<R>(
        device: &Device,
        data: &[T],
        consume: impl FnOnce(&Self) -> R,
    ) -> Result<R, MetalError> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.len() > device.limits().max_buffer_length {
            return Err(MetalError::CapacityExceeded {
                limit: CapacityLimit::MaxBufferLength,
                requested: bytes.len() as u128,
                available: device.limits().max_buffer_length as u128,
            });
        }
        // SAFETY: `data` is borrowed for this whole call and the wrapper is
        // dropped before it returns; the caller rules out device writes.
        let view = match unsafe { device.sys.new_buffer_aliasing(bytes)? } {
            Some(sys) => Self::from_sys(device, sys, data.len(), bytes.len()),
            None => Self::from_slice(device, data)?,
        };
        Ok(consume(&view))
    }

    /// A new device buffer of `len` all-zero values.
    pub fn zeroed(device: &Device, len: usize) -> Result<Self, MetalError>
    where
        T: Zeroable,
    {
        let byte_len = Self::byte_len(device, len)?;
        let sys = device.sys.new_zeroed_buffer(byte_len)?;
        Ok(Self::from_sys(device, sys, len, byte_len))
    }
}

impl<T> DeviceBuffer<MaybeUninit<T>> {
    /// Allocates storage without initializing its contents. It can be filled
    /// through an exclusive host slice or bound to a GPU writer. Call
    /// [`Self::assume_init`] only after every logical element has been written.
    /// Uninitialized storage has no safe readback method:
    ///
    /// ```compile_fail
    /// use std::mem::MaybeUninit;
    /// use jolt_metal::runtime::DeviceBuffer;
    /// fn read_uninitialized(buffer: &mut DeviceBuffer<MaybeUninit<u64>>) {
    ///     let _ = buffer.read();
    /// }
    /// ```
    pub fn uninit(device: &Device, len: usize) -> Result<Self, MetalError> {
        let byte_len = Self::byte_len(device, len)?;
        let sys = device.sys.new_uninit_buffer(byte_len)?;
        Ok(Self::from_sys(device, sys, len, byte_len))
    }

    /// Tries the bounded heap, then uses an ordinary checked allocation if
    /// there is insufficient free heap space. Both paths are uninitialized.
    pub fn uninit_in(
        device: &Device,
        len: usize,
        heap: Option<&Arc<BufferHeap>>,
    ) -> Result<Self, MetalError> {
        if let Some(heap) = heap {
            if let Some(buffer) = heap.allocate(device, len)? {
                return Ok(buffer);
            }
        }
        Self::uninit(device, len)
    }

    /// Allocates GPU-only storage. Host initialization/readback is unavailable;
    /// a GPU writer must initialize the logical prefix before publication.
    pub fn uninit_private(device: &Device, len: usize) -> Result<Self, MetalError> {
        let byte_len = Self::byte_len(device, len)?;
        let sys = device.sys.new_private_buffer(byte_len)?;
        Ok(Self::from_sys(device, sys, len, byte_len))
    }

    /// Exclusive storage for host initialization. It cannot overlap an encoded
    /// batch borrow, and uncertain GPU completion prevents access.
    pub fn write_uninit(&mut self) -> Result<&mut [MaybeUninit<T>], MetalError> {
        self.access.require_available("host initialization")?;
        self.require_host_storage()?;
        self.sys
            .host_uninit(self.len)
            .ok_or_else(|| MetalError::InvalidReadback {
                reason: "initialization storage has incompatible size or alignment".into(),
            })
    }

    /// Marks a completely initialized buffer ready for ordinary use.
    ///
    /// # Safety
    /// All bytes of every logical element, including padding, must be
    /// initialized, and each element must be a valid `T`. A GPU initializer
    /// must have successfully completed and write every element on all paths.
    pub unsafe fn assume_init(self) -> Result<DeviceBuffer<T>, MetalError> {
        self.access.require_available("initialization completion")?;
        Ok(DeviceBuffer {
            sys: self.sys,
            access: self.access,
            len: self.len,
            byte_len: self.byte_len,
            device_id: self.device_id,
            _element: PhantomData,
            heap: self.heap,
        })
    }
}

impl<T: CheckedBitPattern + NoUninit> DeviceBuffer<T> {
    /// Views the buffer's contents after checking that every element is a
    /// valid `T`. A kernel that wrote an invalid value (for a field element,
    /// a non-canonical one) yields [`MetalError::InvalidReadback`].
    pub fn read(&mut self) -> Result<&[T], MetalError> {
        self.access.require_available("host read")?;
        self.require_host_storage()?;
        let byte_len = self.byte_len;
        let bytes = self
            .sys
            .host_bytes(byte_len)
            .ok_or_else(|| MetalError::InvalidReadback {
                reason: format!("allocation is smaller than {byte_len} bytes"),
            })?;
        checked::try_cast_slice(bytes).map_err(|error| {
            let element = bytes
                .chunks_exact(size_of::<T>().max(1))
                .position(|chunk| checked::try_from_bytes::<T>(chunk).is_err());
            MetalError::InvalidReadback {
                reason: match element {
                    Some(index) => format!("element {index} is not a valid value ({error})"),
                    None => error.to_string(),
                },
            }
        })
    }
}
