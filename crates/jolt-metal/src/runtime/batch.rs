use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::{size_of, MaybeUninit};
use std::sync::Arc;
use std::time::Duration;

use bytemuck::NoUninit;

use crate::error::MetalError;
use crate::runtime::buffer::{BufferAccess, DeviceBuffer};
use crate::runtime::device::Device;
use crate::runtime::library::Pipeline;
use crate::runtime::sys::{RawBatchOutcome, RawBuffer, RawCommandBatch};

/// Metal's limit for inline argument data (`setBytes`).
const MAX_INLINE_BYTES: usize = 4096;

/// One kernel argument. Bindings are positional: the `i`-th binding of a
/// dispatch goes to `[[buffer(i)]]`.
#[derive(Clone, Copy)]
pub struct Binding<'a> {
    pub(crate) kind: BindingKind<'a>,
}

#[derive(Clone, Copy)]
pub(crate) enum BindingKind<'a> {
    Buffer {
        buffer: &'a RawBuffer,
        access: &'a BufferAccess,
        element_size: usize,
        device_id: u64,
    },
    Bytes(&'a [u8]),
}

impl<'a> Binding<'a> {
    /// Binds a whole buffer to a `device T*` argument.
    pub fn buffer<T>(buffer: &'a DeviceBuffer<T>) -> Self {
        Self {
            kind: BindingKind::Buffer {
                buffer: &buffer.sys,
                access: &buffer.access,
                element_size: size_of::<T>(),
                device_id: buffer.device_id,
            },
        }
    }

    /// Binds a copy of `value` to a `constant T&` argument.
    pub fn value<T: NoUninit>(value: &'a T) -> Self {
        Self {
            kind: BindingKind::Bytes(bytemuck::bytes_of(value)),
        }
    }
}

/// A one-dimensional dispatch shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    threads: usize,
    threads_per_threadgroup: usize,
}

impl Grid {
    /// `threads` threads in threadgroups of `threads_per_threadgroup`; the
    /// last threadgroup may be partial.
    pub fn linear(threads: usize, threads_per_threadgroup: usize) -> Self {
        Self {
            threads,
            threads_per_threadgroup,
        }
    }
}

/// Explicit sampling structure for a diagnostic batch. Neither mode adds
/// command buffers or host waits; both can perturb execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimestampSampling {
    /// Sample immediately around dispatches in one serial compute encoder.
    DispatchBoundary,
    /// Put each dispatch in its own serial compute encoder and sample the
    /// encoder boundaries. The command buffer is still submitted only once.
    /// Independent encoders may overlap; their sampled intervals need not be
    /// disjoint or appear in chronological order.
    EncoderBoundary,
}

/// Raw GPU timestamps around one dispatch or its diagnostic encoder. The clock
/// unit is device-specific. Encoder intervals may overlap: summed durations do
/// not measure occupied GPU time or partition the command-buffer duration.
#[derive(Clone, Debug)]
pub struct DispatchTimestamps {
    pub pipeline: Arc<str>,
    pub start: u64,
    pub end: u64,
}

/// Command-buffer duration and optional diagnostic samples around each dispatch.
#[derive(Debug)]
pub struct BatchTimings {
    pub gpu_time: Duration,
    pub dispatch_timestamps: Option<Vec<DispatchTimestamps>>,
}

/// A sequence of dispatches submitted as one command buffer.
///
/// Dispatches observe prior writes to tracked resources. Diagnostic encoder
/// sampling may allow independent work in different encoders to overlap.
/// Nothing runs until [`Batch::commit_and_wait`]. Dropping a batch discards
/// it without running anything.
pub struct Batch<'a> {
    sys: RawCommandBatch,
    device_id: u64,
    /// Pipeline of every encoded dispatch, for failure attribution.
    dispatched: Vec<Arc<str>>,
    bound_buffers: Vec<&'a BufferAccess>,
    /// A backend encoding error can leave a partial dispatch in the command
    /// buffer. Such a batch may only be dropped, never submitted.
    encoding_failed: bool,
    /// Invariant in `'a`: every bound buffer stays borrowed until the batch
    /// is committed or dropped.
    _bindings: PhantomData<Cell<&'a ()>>,
}

impl<'a> Batch<'a> {
    pub fn new(device: &Device) -> Result<Self, MetalError> {
        Ok(Self {
            sys: device.sys.command_batch()?,
            device_id: device.registry_id,
            dispatched: Vec::new(),
            bound_buffers: Vec::new(),
            encoding_failed: false,
            _bindings: PhantomData,
        })
    }

    /// Requests the exact diagnostic structure, returning `None` if that
    /// sampling point or the timestamp counter set is unsupported. Encoder
    /// sampling creates one serial encoder per dispatch in one command buffer.
    /// Use counter-free runs for performance comparisons; raw intervals include
    /// sampling and encoder-boundary effects and are not production fractions.
    pub fn with_timestamps(
        device: &Device,
        max_dispatches: usize,
        mode: TimestampSampling,
    ) -> Result<Option<Self>, MetalError> {
        let Some(sys) = device.sys.timestamped_command_batch(max_dispatches, mode)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            sys,
            device_id: device.registry_id,
            dispatched: Vec::new(),
            bound_buffers: Vec::new(),
            encoding_failed: false,
            _bindings: PhantomData,
        }))
    }

    /// Copies the complete initialized logical prefix into equal-length pending
    /// storage. Both buffers remain borrowed through batch completion. Publication
    /// of the destination still requires a successful wait and `assume_init`.
    /// The logical byte count must be a multiple of four, as required by
    /// macOS Metal blits. A zero-length copy encodes nothing. GPU samples cover compute
    /// dispatches only; the command-buffer duration also includes these copies.
    pub fn copy_buffer<T: NoUninit>(
        &mut self,
        source: &'a DeviceBuffer<T>,
        destination: &'a DeviceBuffer<MaybeUninit<T>>,
    ) -> Result<(), MetalError> {
        if self.encoding_failed {
            return Err(MetalError::InvalidBatch {
                reason: "an earlier encoding operation failed",
            });
        }
        if source.device_id != self.device_id || destination.device_id != self.device_id {
            return Err(MetalError::InvalidBatch {
                reason: "copy buffer belongs to a different device",
            });
        }
        if source.len() != destination.len() || source.byte_len != destination.byte_len {
            return Err(MetalError::InvalidBatch {
                reason: "copy requires equal logical buffer lengths",
            });
        }
        if !source.byte_len.is_multiple_of(4) {
            return Err(MetalError::InvalidBatch {
                reason: "macOS buffer copies require a multiple of four bytes",
            });
        }
        if std::ptr::eq(&raw const source.access, &raw const destination.access) {
            return Err(MetalError::InvalidBatch {
                reason: "copy requires distinct allocations",
            });
        }
        source.access.require_available("buffer copy")?;
        destination.access.require_available("buffer copy")?;
        if source.is_empty() {
            return Ok(());
        }
        self.encoding_failed = true;
        self.sys
            .copy_buffer(&source.sys, &destination.sys, source.byte_len)?;
        self.encoding_failed = false;
        for access in [&source.access, &destination.access] {
            if !self
                .bound_buffers
                .iter()
                .any(|bound| std::ptr::eq(*bound, access))
            {
                self.bound_buffers.push(access);
            }
        }
        Ok(())
    }

    /// Encodes `pipeline` over `grid` with `bindings`.
    ///
    /// The bindings are checked against the kernel's reflected signature
    /// before anything is encoded: one binding per buffer argument, buffer
    /// element size equal to the argument's pointee size, and inline values
    /// of exactly the argument's size. A dispatch rejected by those checks
    /// leaves the batch unchanged. A grid of zero threads encodes nothing.
    ///
    /// # Safety
    ///
    /// For every dispatched thread, the kernel must confine device-memory
    /// accesses to the logical extents supplied in `bindings` and keep all device
    /// and threadgroup accesses within their respective allocations. Every
    /// bound buffer must be large enough for the kernel's complete access
    /// pattern, including access derived from inline values. Aliasing between
    /// bindings, concurrent accesses between threads, and synchronization
    /// within the kernel must obey the Metal Shading Language memory model.
    /// Reads must access initialized data; uninitialized buffers may be bound
    /// only where the kernel writes before reading. These requirements apply
    /// to reads as well as writes; pipeline
    /// reflection validates argument types, but cannot validate access bounds
    /// or the shader's memory behavior. Validation failures leave the batch
    /// unchanged. A backend error during encoding makes the batch unusable.
    pub unsafe fn dispatch_unchecked(
        &mut self,
        pipeline: &Pipeline,
        bindings: &[Binding<'a>],
        grid: Grid,
    ) -> Result<(), MetalError> {
        let invalid = |reason: String| MetalError::InvalidDispatch {
            pipeline: pipeline.name().to_owned(),
            reason,
        };
        if self.encoding_failed {
            return Err(invalid(
                "the batch is unusable after an earlier encoding failure".to_owned(),
            ));
        }
        if pipeline.device_id != self.device_id {
            return Err(invalid("pipeline belongs to a different device".to_owned()));
        }
        let slots = &pipeline.info.slots;
        if bindings.len() != slots.len() {
            return Err(invalid(format!(
                "kernel takes {} buffer arguments, got {} bindings",
                slots.len(),
                bindings.len()
            )));
        }
        for (slot, binding) in slots.iter().zip(bindings) {
            let size = match binding.kind {
                BindingKind::Buffer {
                    access,
                    element_size,
                    device_id,
                    ..
                } => {
                    access.require_available("GPU dispatch")?;
                    if device_id != self.device_id {
                        return Err(invalid(format!(
                            "buffer for `{}` belongs to a different device",
                            slot.name
                        )));
                    }
                    element_size
                }
                BindingKind::Bytes(bytes) => {
                    if bytes.len() > MAX_INLINE_BYTES {
                        return Err(invalid(format!(
                            "inline value for `{}` is {} bytes; the limit is {MAX_INLINE_BYTES}",
                            slot.name,
                            bytes.len()
                        )));
                    }
                    bytes.len()
                }
            };
            if size != slot.data_size {
                return Err(invalid(format!(
                    "`{}` (buffer {}) expects {}-byte data; the binding has {size}-byte elements",
                    slot.name, slot.index, slot.data_size
                )));
            }
        }
        if u32::try_from(grid.threads).is_err() {
            return Err(invalid(format!(
                "{} threads overflows the 32-bit thread position",
                grid.threads
            )));
        }
        let max_group = pipeline.max_total_threads_per_threadgroup();
        if grid.threads_per_threadgroup == 0 || grid.threads_per_threadgroup > max_group {
            return Err(invalid(format!(
                "threadgroup size {} is outside 1..={max_group}",
                grid.threads_per_threadgroup
            )));
        }
        if grid.threads == 0 {
            return Ok(());
        }
        self.encoding_failed = true;
        self.sys.dispatch(
            &pipeline.sys,
            bindings,
            grid.threads,
            grid.threads_per_threadgroup,
        )?;
        self.encoding_failed = false;
        for binding in bindings {
            if let BindingKind::Buffer { access, .. } = binding.kind {
                if !self
                    .bound_buffers
                    .iter()
                    .any(|bound| std::ptr::eq(*bound, access))
                {
                    self.bound_buffers.push(access);
                }
            }
        }
        self.dispatched.push(Arc::clone(&pipeline.name));
        Ok(())
    }

    /// Runs the batch and blocks until the GPU finishes it, returning the
    /// GPU's execution time for the batch: from when the GPU starts it to
    /// when it finishes, excluding host submission and wake-up.
    ///
    /// On a GPU failure the error names every pipeline in the batch; split
    /// the batch to attribute a fault to a single dispatch.
    pub fn commit_and_wait(self) -> Result<Duration, MetalError> {
        self.commit_and_wait_profiled()
            .map(|timings| timings.gpu_time)
    }

    /// Completes the same ordered batch and returns any requested timestamps.
    /// All buffer borrows are released once completion is confirmed, including
    /// when subsequent counter resolution reports an error.
    pub fn commit_and_wait_profiled(self) -> Result<BatchTimings, MetalError> {
        if self.encoding_failed {
            return Err(MetalError::InvalidBatch {
                reason: "an operation failed while it was being encoded",
            });
        }
        let Self {
            sys,
            dispatched,
            bound_buffers,
            ..
        } = self;
        let submission = Submission::begin(&bound_buffers)?;
        let result = match sys.commit_and_wait() {
            RawBatchOutcome::CompletionConfirmed(result) => {
                submission.confirm_completion();
                result
            }
            RawBatchOutcome::CompletionUncertain(error) => Err(error),
        };
        #[cfg(target_os = "macos")]
        if let Ok(timings) = &result {
            if let Some(audit) = &timings.audit {
                super::audit::emit(audit, &dispatched);
            }
        }
        result
            .map(|timings| BatchTimings {
                gpu_time: timings.gpu_time,
                dispatch_timestamps: timings.dispatch_timestamps.map(|samples| {
                    dispatched
                        .iter()
                        .cloned()
                        .zip(samples)
                        .map(|(pipeline, [start, end])| DispatchTimestamps {
                            pipeline,
                            start,
                            end,
                        })
                        .collect()
                }),
            })
            .map_err(|mut error| {
                if let MetalError::CommandBuffer { pipelines, .. } = &mut error {
                    for name in &dispatched {
                        if !pipelines.iter().any(|seen| **seen == **name) {
                            pipelines.push(name.to_string());
                        }
                    }
                }
                error
            })
    }
}

/// Bound buffers remain unavailable if this guard is dropped without an
/// explicit completion confirmation, including during unwinding.
struct Submission<'a> {
    buffers: &'a [&'a BufferAccess],
}

impl<'a> Submission<'a> {
    fn begin(buffers: &'a [&'a BufferAccess]) -> Result<Self, MetalError> {
        let mut acquired = Vec::with_capacity(buffers.len());
        for buffer in buffers {
            if let Err(error) = buffer.begin_submission() {
                for acquired_buffer in acquired {
                    BufferAccess::confirm_completion(acquired_buffer);
                }
                return Err(error);
            }
            acquired.push(*buffer);
        }
        Ok(Self { buffers })
    }

    fn confirm_completion(self) {
        for buffer in self.buffers {
            buffer.confirm_completion();
        }
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "tests may panic on assertion failures")]
mod tests {
    use super::*;

    #[test]
    fn uncertain_submission_keeps_buffers_unavailable() {
        let access = BufferAccess::default();
        let buffers = [&access];
        {
            // Simulate successful submission followed by a failure or unwind
            // before completion can be confirmed.
            let _submission = Submission::begin(&buffers).unwrap();
        }

        assert!(matches!(
            access.require_available("host read"),
            Err(MetalError::BufferUnavailable {
                operation: "host read"
            })
        ));
        assert!(matches!(
            access.require_available("GPU dispatch"),
            Err(MetalError::BufferUnavailable {
                operation: "GPU dispatch"
            })
        ));
        assert!(Submission::begin(&buffers).is_err());
    }

    #[test]
    fn confirmed_completion_releases_buffers() {
        let access = BufferAccess::default();
        let buffers = [&access];
        Submission::begin(&buffers).unwrap().confirm_completion();

        access.require_available("host read").unwrap();
        access.require_available("GPU dispatch").unwrap();
    }

    #[cfg(target_os = "macos")]
    mod gpu {
        use super::*;

        #[test]
        fn uncertain_submission_rejects_device_buffer_read() {
            let device = Device::system_default().unwrap();
            let mut buffer = DeviceBuffer::<u32>::zeroed(&device, 1).unwrap();
            {
                let buffers = [&buffer.access];
                let _submission = Submission::begin(&buffers).unwrap();
            }

            assert!(matches!(
                buffer.read(),
                Err(MetalError::BufferUnavailable {
                    operation: "host read"
                })
            ));
        }
    }

    #[test]
    fn rejected_submission_does_not_clear_an_existing_poison() {
        let ready = BufferAccess::default();
        let poisoned = BufferAccess::default();
        {
            let poisoned_buffers = [&poisoned];
            let _submission = Submission::begin(&poisoned_buffers).unwrap();
        }

        let buffers = [&ready, &poisoned];
        assert!(Submission::begin(&buffers).is_err());

        ready.require_available("host read").unwrap();
        assert!(poisoned.require_available("host read").is_err());
    }
}
