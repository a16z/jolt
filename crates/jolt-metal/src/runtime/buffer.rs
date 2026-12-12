use std::ffi::c_void;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU32, Ordering};

use bytemuck::checked::{self, CheckedBitPattern};
use bytemuck::{NoUninit, Pod, Zeroable};

use crate::error::{CapacityLimit, MetalError};
use crate::runtime::device::Device;
use crate::runtime::sys::{host_page_size, RawBuffer, RawBufferResidency};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BufferUse {
    Exclusive,
    ReadOnly,
}

/// Pending GPU submissions: `EXCLUSIVE` for one writable batch, else reader count.
#[derive(Default)]
pub(crate) struct BufferAccess {
    pending: AtomicU32,
}

impl BufferAccess {
    const EXCLUSIVE: u32 = u32::MAX;

    pub(crate) fn require_available(&self, operation: &'static str) -> Result<(), MetalError> {
        if self.pending.load(Ordering::Acquire) != 0 {
            return Err(MetalError::BufferUnavailable { operation });
        }
        Ok(())
    }

    pub(crate) fn require_bindable(&self, usage: BufferUse) -> Result<(), MetalError> {
        let pending = self.pending.load(Ordering::Acquire);
        let free = match usage {
            BufferUse::Exclusive => pending == 0,
            BufferUse::ReadOnly => pending != Self::EXCLUSIVE,
        };
        if free {
            Ok(())
        } else {
            Err(MetalError::BufferUnavailable {
                operation: "GPU dispatch",
            })
        }
    }

    pub(crate) fn begin_submission(&self, usage: BufferUse) -> Result<(), MetalError> {
        self.pending
            .try_update(Ordering::AcqRel, Ordering::Acquire, |pending| match usage {
                BufferUse::Exclusive => (pending == 0).then_some(Self::EXCLUSIVE),
                BufferUse::ReadOnly => pending
                    .checked_add(1)
                    .filter(|&readers| readers != Self::EXCLUSIVE),
            })
            .map(|_| ())
            .map_err(|_| MetalError::BufferUnavailable {
                operation: "GPU dispatch",
            })
    }

    pub(crate) fn confirm_completion(&self, usage: BufferUse) {
        match usage {
            BufferUse::Exclusive => self.pending.store(0, Ordering::Release),
            BufferUse::ReadOnly => {
                let _ = self.pending.fetch_sub(1, Ordering::AcqRel);
            }
        }
    }
}

/// Shared-storage Metal buffer holding `len` values of `T`.
pub struct DeviceBuffer<T> {
    pub(crate) sys: RawBuffer,
    pub(crate) access: BufferAccess,
    len: usize,
    byte_len: usize,
    pub(crate) device_id: u64,
    _element: PhantomData<T>,
}

/// Residency set handle attached to a device queue; detaches on drop.
pub struct BufferResidency {
    _raw: RawBufferResidency,
}

impl<T> DeviceBuffer<T> {
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn attach_residency(&self, device: &Device) -> Result<Option<BufferResidency>, MetalError> {
        if self.device_id != device.registry_id {
            return Err(MetalError::Unavailable {
                reason: "the residency queue belongs to a different device".to_owned(),
            });
        }
        Ok(self
            .sys
            .attach_residency(&device.sys)?
            .map(|raw| BufferResidency { _raw: raw }))
    }

    fn byte_len(device: &Device, len: usize) -> Result<usize, MetalError> {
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
        device.admit_allocation(byte_len)?;
        Ok(byte_len)
    }

    fn from_sys(device: &Device, sys: RawBuffer, len: usize, byte_len: usize) -> Self {
        Self {
            sys,
            access: BufferAccess::default(),
            len,
            byte_len,
            device_id: device.registry_id,
            _element: PhantomData,
        }
    }
}

impl<T: NoUninit> DeviceBuffer<T> {
    pub fn from_slice(device: &Device, data: &[T]) -> Result<Self, MetalError> {
        let byte_len = Self::byte_len(device, data.len())?;
        let sys = device
            .sys
            .new_buffer_with_bytes(bytemuck::cast_slice(data))?;
        Ok(Self::from_sys(device, sys, data.len(), byte_len))
    }

    pub fn zeroed(device: &Device, len: usize) -> Result<Self, MetalError>
    where
        T: Zeroable,
    {
        let byte_len = Self::byte_len(device, len)?;
        let sys = device.sys.new_zeroed_buffer(byte_len)?;
        Ok(Self::from_sys(device, sys, len, byte_len))
    }

    /// Allocates a zeroed Metal buffer without eager host `write_bytes(0)` prefaulting.
    pub fn zeroed_unfaulted(device: &Device, len: usize) -> Result<Self, MetalError>
    where
        T: Zeroable,
    {
        let byte_len = Self::byte_len(device, len)?;
        let sys = device.sys.new_zeroed_buffer_unfaulted(byte_len)?;
        Ok(Self::from_sys(device, sys, len, byte_len))
    }
}

impl<T: Pod> DeviceBuffer<T> {
    pub fn write(&mut self) -> Result<&mut [T], MetalError> {
        self.access.require_available("host write")?;
        let byte_len = self.byte_len;
        let bytes =
            self.sys
                .host_bytes_mut(byte_len)
                .ok_or_else(|| MetalError::InvalidReadback {
                    reason: format!("allocation is smaller than {byte_len} bytes"),
                })?;
        bytemuck::try_cast_slice_mut(bytes).map_err(|e| MetalError::InvalidReadback {
            reason: e.to_string(),
        })
    }
}

impl<T: CheckedBitPattern> DeviceBuffer<T> {
    pub fn read(&mut self) -> Result<&[T], MetalError> {
        self.access.require_available("host read")?;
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

/// # Safety
/// `ptr` must be backed by `backing_bytes` initialized immutable bytes outliving the buffer.
unsafe fn map_page_aligned_no_copy<T: NoUninit>(
    device: &Device,
    ptr: *const T,
    len: usize,
    backing_bytes: usize,
) -> Result<RawBuffer, MetalError> {
    if size_of::<T>() == 0 {
        return Err(MetalError::ZeroSizedElement);
    }
    let used_bytes = len
        .checked_mul(size_of::<T>())
        .ok_or(MetalError::CapacityExceeded {
            limit: CapacityLimit::AddressSpace,
            requested: (len as u128).saturating_mul(size_of::<T>() as u128),
            available: usize::MAX as u128,
        })?;
    let page = host_page_size();
    if backing_bytes == 0
        || backing_bytes < used_bytes
        || !backing_bytes.is_multiple_of(page)
        || !(ptr as usize).is_multiple_of(page)
    {
        return Err(MetalError::AllocationFailed {
            bytes: backing_bytes,
        });
    }
    device.admit_allocation(backing_bytes)?;
    let raw_ptr =
        NonNull::new(ptr.cast_mut().cast::<c_void>()).ok_or(MetalError::AllocationFailed {
            bytes: backing_bytes,
        })?;
    // SAFETY: alignment, size, non-nullness, and capacity checked above; caller upholds lifetime.
    unsafe {
        device
            .sys
            .new_buffer_with_bytes_no_copy(raw_ptr, backing_bytes)
    }
}

fn abort_if_in_flight(access: &BufferAccess) {
    if access.require_available("buffer drop").is_err() {
        // Abort rather than freeing host pages while a GPU command may still DMA from them.
        std::process::abort();
    }
}

/// Read-only zero-copy Metal view over a borrowed page-aligned host slice.
pub struct BorrowedReadOnlyBuffer<'a, T> {
    pub(crate) sys: RawBuffer,
    pub(crate) access: BufferAccess,
    len: usize,
    pub(crate) device_id: u64,
    _borrow: PhantomData<&'a [T]>,
}

impl<'a, T: NoUninit> BorrowedReadOnlyBuffer<'a, T> {
    #[must_use]
    pub fn page_size() -> usize {
        host_page_size()
    }

    /// # Safety
    /// `data`'s backing allocation must have at least `backing_bytes` immutable readable bytes for `'a`.
    pub unsafe fn from_page_aligned_slice(
        device: &Device,
        data: &'a [T],
        backing_bytes: usize,
    ) -> Result<Self, MetalError> {
        // SAFETY: caller guarantees backing bytes live and immutable for `'a`.
        let sys =
            unsafe { map_page_aligned_no_copy(device, data.as_ptr(), data.len(), backing_bytes)? };
        Ok(Self {
            sys,
            access: BufferAccess::default(),
            len: data.len(),
            device_id: device.registry_id,
            _borrow: PhantomData,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for BorrowedReadOnlyBuffer<'_, T> {
    fn drop(&mut self) {
        abort_if_in_flight(&self.access);
    }
}

/// `'static` read-only zero-copy Metal view over a page-aligned host allocation.
pub struct PinnedReadOnlyBuffer<T> {
    pub(crate) sys: RawBuffer,
    pub(crate) access: BufferAccess,
    len: usize,
    pub(crate) device_id: u64,
    _element: PhantomData<T>,
}

impl<T: NoUninit> PinnedReadOnlyBuffer<T> {
    /// # Safety
    /// `ptr` must be page-aligned with `backing_bytes >= len * size_of::<T>()` immutable bytes outliving `self`.
    pub unsafe fn from_page_aligned_raw(
        device: &Device,
        ptr: *const T,
        len: usize,
        backing_bytes: usize,
    ) -> Result<Self, MetalError> {
        // SAFETY: caller guarantees `ptr` backing bytes outlive this buffer.
        let sys = unsafe { map_page_aligned_no_copy(device, ptr, len, backing_bytes)? };
        Ok(Self {
            sys,
            access: BufferAccess::default(),
            len,
            device_id: device.registry_id,
            _element: PhantomData,
        })
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl<T> Drop for PinnedReadOnlyBuffer<T> {
    fn drop(&mut self) {
        abort_if_in_flight(&self.access);
    }
}
