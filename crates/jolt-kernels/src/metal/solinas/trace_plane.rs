use std::{
    ffi::c_void,
    mem::{size_of, size_of_val},
    ptr,
    sync::Arc,
};

use jolt_program::execution::{TraceData, TRACE_ROW_PAGE_BYTES};
use jolt_riscv::trace_row::layout::{words, WORDS};
use jolt_riscv::JoltTraceRow;
use metal::{Buffer, MTLResourceOptions};

use super::{allocate_buffer, MetalError, SolinasMetal};

fn os_page_size() -> Result<usize, MetalError> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
        .ok()
        .filter(|&b| b > 0 && b.is_power_of_two())
        .ok_or(MetalError::InvalidInstructionInputState(
            "invalid OS page size",
        ))
}

#[derive(Clone)]
enum TracePlaneBuffer {
    NoCopy(Arc<Buffer>),
    Owned(Buffer),
}

#[derive(Clone)]
pub(crate) struct TracePlane {
    buffer: TracePlaneBuffer,
    physical_rows: usize,
    device_registry_id: u64,
}

impl TracePlane {
    pub(crate) fn buffer(&self) -> &Buffer {
        match &self.buffer {
            TracePlaneBuffer::NoCopy(b) => b,
            TracePlaneBuffer::Owned(b) => b,
        }
    }
    pub(crate) const fn physical_rows(&self) -> usize {
        self.physical_rows
    }
    pub(crate) const fn logical_bytes(&self) -> u64 {
        (self.physical_rows * size_of::<JoltTraceRow>()) as u64
    }
    pub(crate) const fn device_registry_id(&self) -> u64 {
        self.device_registry_id
    }
    pub(crate) fn padding_words() -> [u64; WORDS] {
        words(&JoltTraceRow::default())
    }
    #[cfg(test)]
    const fn is_no_copy(&self) -> bool {
        matches!(self.buffer, TracePlaneBuffer::NoCopy(_))
    }
}

impl SolinasMetal {
    pub(crate) fn trace_plane(&self, trace: &Arc<TraceData>) -> Result<TracePlane, MetalError> {
        let rows = trace.proof_rows();
        if rows.is_empty() {
            return Err(MetalError::EmptyInput);
        }
        let logical_bytes = size_of_val(rows);
        let page_bytes = os_page_size()?;
        // Read-only for the proof lifetime; untracked avoids cross-queue serialization.
        let opts =
            MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;

        if let Some((ptr, mapped_bytes)) = trace.page_aligned_proof_mapping() {
            let expected = logical_bytes
                .checked_next_multiple_of(page_bytes)
                .ok_or(MetalError::InputTooLong(rows.len()))?;
            if (ptr as usize).is_multiple_of(page_bytes)
                && mapped_bytes.is_multiple_of(page_bytes)
                && mapped_bytes >= expected
                && mapped_bytes == logical_bytes.next_multiple_of(TRACE_ROW_PAGE_BYTES)
            {
                // SAFETY: the mapping lies within `trace`'s one row allocation,
                // whose aligned rows and tail page stay mapped and immutable
                // while the buffer holds `trace`.
                let (buffer, _) = unsafe {
                    self.shared_no_copy_buffer_with_options(
                        Arc::clone(trace),
                        ptr.cast_mut().cast::<c_void>(),
                        mapped_bytes as u64,
                        opts,
                    )?
                };
                return Ok(TracePlane {
                    buffer: TracePlaneBuffer::NoCopy(buffer),
                    physical_rows: rows.len(),
                    device_registry_id: self.device_registry_id(),
                });
            }
        }

        let buffer_bytes = logical_bytes
            .checked_next_multiple_of(page_bytes.max(TRACE_ROW_PAGE_BYTES))
            .ok_or(MetalError::InputTooLong(rows.len()))?;
        self.validate_buffer_length(buffer_bytes as u64)?;
        let buffer = allocate_buffer(&self.device, buffer_bytes as u64, opts)?;
        let dst = buffer.contents().cast::<u8>();
        if dst.is_null() {
            return Err(MetalError::InvalidInstructionInputState(
                "owned trace buffer has no host mapping",
            ));
        }
        // SAFETY: `buffer` is freshly allocated `StorageModeShared` of `buffer_bytes >= logical_bytes`.
        unsafe {
            ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), dst, logical_bytes);
            if buffer_bytes > logical_bytes {
                dst.add(logical_bytes)
                    .write_bytes(0, buffer_bytes - logical_bytes);
            }
        }
        Ok(TracePlane {
            buffer: TracePlaneBuffer::Owned(buffer),
            physical_rows: rows.len(),
            device_registry_id: self.device_registry_id(),
        })
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::{
        slice, thread,
        time::{Duration, Instant},
    };

    use jolt_program::execution::{TraceData, TraceRowBuffer, TRACE_ROW_PAGE_BYTES};
    use metal::foreign_types::ForeignType as _;

    use super::*;
    use crate::optimized::booleanity::testing::mixed_rows;

    #[test]
    fn trace_plane_maps_aligned_zero_copy_retains_owner_and_copies_unaligned() {
        let context = SolinasMetal::for_akita().unwrap();
        let source = mixed_rows(300);
        let mut buffer = TraceRowBuffer::with_capacity(source.len());
        for (slot, &row) in buffer.spare_capacity_mut().iter_mut().zip(&source) {
            let _ = slot.write(row);
        }
        // SAFETY: every row in `0..source.len()` was initialized above.
        unsafe { buffer.set_len(source.len()) };
        let alloc_start = buffer.as_ptr() as usize;
        let trace = Arc::new(TraceData::from_buffer(buffer));
        let weak = Arc::downgrade(&trace);

        let plane = context.trace_plane(&trace).unwrap();
        let reused = context.trace_plane(&trace).unwrap();
        assert!(plane.is_no_copy());
        assert_eq!(plane.buffer().contents() as usize, alloc_start);
        assert_eq!(plane.buffer().as_ptr(), reused.buffer().as_ptr());
        context
            .touch_pages_prefix(plane.buffer(), plane.logical_bytes())
            .unwrap();
        drop((reused, trace));
        assert!(weak.upgrade().is_some());
        drop(plane);
        // Metal may drop its last reference to the touch command after
        // `waitUntilCompleted` returns, freeing the buffer asynchronously.
        let deadline = Instant::now() + Duration::from_secs(2);
        while weak.strong_count() != 0 && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(weak.strong_count(), 0);

        let vec_trace = Arc::new(TraceData::new(source));
        let proof = vec_trace.proof_rows();
        let logical = size_of_val(proof);
        let copied = context.trace_plane(&vec_trace).unwrap();
        assert!(!copied.is_no_copy());
        let len = copied.buffer().length() as usize;
        assert_eq!(len, logical.next_multiple_of(TRACE_ROW_PAGE_BYTES));
        // SAFETY: `copied.buffer()` is live StorageModeShared of `len` bytes.
        let mapped = unsafe { slice::from_raw_parts(copied.buffer().contents().cast::<u8>(), len) };
        // SAFETY: `proof` is valid initialized `[JoltTraceRow]` of `logical` bytes.
        let expected = unsafe { slice::from_raw_parts(proof.as_ptr().cast::<u8>(), logical) };
        assert_eq!(&mapped[..logical], expected);
        assert!(mapped[logical..].iter().all(|&b| b == 0));
    }
}
