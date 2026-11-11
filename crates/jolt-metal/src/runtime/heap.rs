use std::sync::{Arc, Mutex};

use crate::runtime::sys::RawHeap;
use crate::runtime::{Device, DeviceBuffer};
use crate::MetalError;
use std::mem::MaybeUninit;

/// Bounded shared storage recycled only after the last buffer owner is dropped.
/// Live buffers retain the heap; no live allocation is marked aliasable.
pub struct BufferHeap {
    raw: Mutex<RawHeap>,
    device_id: u64,
}

impl BufferHeap {
    pub fn new(device: &Device, bytes: usize) -> Result<Self, MetalError> {
        device.check_additional_peak(bytes)?;
        Ok(Self {
            raw: Mutex::new(device.sys.new_shared_heap(bytes)?),
            device_id: device.registry_id,
        })
    }

    pub(crate) fn allocate<T>(
        self: &Arc<Self>,
        device: &Device,
        len: usize,
    ) -> Result<Option<DeviceBuffer<MaybeUninit<T>>>, MetalError> {
        if self.device_id != device.registry_id {
            return Err(MetalError::InvalidReadback {
                reason: "buffer heap belongs to another device".into(),
            });
        }
        let bytes = DeviceBuffer::<T>::checked_byte_len(len)?;
        if bytes > device.limits().max_buffer_length {
            return Ok(None);
        }
        let raw = self
            .raw
            .lock()
            .map_err(|_| MetalError::InvalidReadback {
                reason: "buffer heap lock poisoned".into(),
            })?
            .new_buffer(bytes)?;
        Ok(raw.map(|raw| {
            let mut buffer = DeviceBuffer::from_sys(device, raw, len, bytes);
            buffer.heap = Some(Arc::clone(self));
            buffer
        }))
    }
}
