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

/// A shared-storage Metal buffer holding `len` values of `T`.
/// Zero-sized element types are rejected at construction.
///
/// # Host and GPU access
///
/// A [`Batch`](crate::runtime::Batch) borrows the buffers it binds for its
/// whole lifetime, and the GPU runs the batch only inside
/// [`Batch::commit_and_wait`](crate::runtime::Batch::commit_and_wait), which
/// blocks until the GPU finishes. Host views need `&mut self`, so the borrow
/// checker rules out a host view while the call is active. If the runtime
/// cannot confirm a batch's completion, every buffer the batch bound refuses
/// host views and exclusive bindings from then on; one it bound only
/// read-only stays bindable read-only.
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

    /// Adds the buffer to a residency set on `device`'s queue and requests
    /// residency. `Ok(None)` below macOS 15, which has no residency sets. The
    /// handle keeps the buffer's Metal allocation resident, and alive, until
    /// it drops.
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
    /// Copies `data` into a new device buffer.
    pub fn from_slice(device: &Device, data: &[T]) -> Result<Self, MetalError> {
        let byte_len = Self::byte_len(device, data.len())?;
        let sys = device
            .sys
            .new_buffer_with_bytes(bytemuck::cast_slice(data))?;
        Ok(Self::from_sys(device, sys, data.len(), byte_len))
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
    /// Views the buffer's contents for writing. Fails with
    /// [`MetalError::BufferUnavailable`] while a batch that bound the buffer
    /// has unconfirmed completion.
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
    /// Views the buffer's contents after checking that every element is a
    /// valid `T`. A kernel that wrote an invalid value (for a field element,
    /// a non-canonical one) yields [`MetalError::InvalidReadback`].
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
/// `ptr` must point to `len` initialized `T`s, and the `backing_bytes` bytes
/// from `ptr` must belong to one allocation, this crate's reading of Metal's
/// single-VM-region rule, and stay readable and unmodified until the returned
/// buffer and every command that bound it are gone.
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
    // SAFETY: alignment, size, non-nullness, and capacity checked above; the
    // caller supplies one contiguous allocation and upholds the lifetime. The
    // VM-region rule is not checked: XNU maps a large allocation as several
    // map entries, so `mach_vm_region` would refuse buffers Metal accepts.
    unsafe {
        device
            .sys
            .new_buffer_with_bytes_no_copy(raw_ptr, backing_bytes)
    }
}

fn abort_if_in_flight(access: &BufferAccess) {
    if access.require_available("buffer drop").is_err() {
        // Abort rather than let `'a` end, or the owner free the pages, while an
        // uncertain GPU command may still read them; the constructors'
        // contracts forbid leaking the buffer, which would skip this.
        std::process::abort();
    }
}

/// Read-only zero-copy Metal view over a borrowed page-aligned host slice.
/// Dropping it while a batch that bound it has unconfirmed completion aborts
/// the process.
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
    /// The `backing_bytes` bytes from `data`'s start must belong to `data`'s
    /// allocation (Metal requires a single VM region) and stay readable and
    /// unmodified for `'a`. The caller must not leak the buffer (`mem::forget`,
    /// a reference cycle) while the borrow of `data` can end: only its `Drop`,
    /// which aborts while completion is unconfirmed, keeps a GPU read inside
    /// `'a`.
    pub unsafe fn from_page_aligned_slice(
        device: &Device,
        data: &'a [T],
        backing_bytes: usize,
    ) -> Result<Self, MetalError> {
        // SAFETY: `data` holds `data.len()` initialized `T`s; the caller keeps
        // the backing bytes in one allocation and unmodified for `'a` and never
        // leaks the buffer, whose `Drop` aborts before `'a` ends while a
        // command that bound it is unconfirmed.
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
/// Dropping it while a batch that bound it has unconfirmed completion aborts
/// the process.
pub struct PinnedReadOnlyBuffer<T> {
    pub(crate) sys: RawBuffer,
    pub(crate) access: BufferAccess,
    len: usize,
    pub(crate) device_id: u64,
    _element: PhantomData<T>,
}

impl<T: NoUninit> PinnedReadOnlyBuffer<T> {
    /// # Safety
    /// `ptr` must point to `len` initialized `T`s, and the `backing_bytes`
    /// bytes from `ptr` must belong to one allocation (Metal requires a single
    /// VM region) and stay readable and unmodified until `self` drops, which
    /// is never if it is leaked.
    pub unsafe fn from_page_aligned_raw(
        device: &Device,
        ptr: *const T,
        len: usize,
        backing_bytes: usize,
    ) -> Result<Self, MetalError> {
        // SAFETY: the caller upholds the initialized prefix, the single
        // allocation, and the lifetime; `Drop` aborts before `self` is gone
        // while a command that bound it is unconfirmed.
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
