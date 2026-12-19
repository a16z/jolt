use std::cell::Cell;
use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::Arc;
use std::time::Duration;

use bytemuck::NoUninit;

use crate::error::MetalError;
use crate::runtime::buffer::{
    BorrowedReadOnlyBuffer, BufferAccess, BufferUse, DeviceBuffer, PinnedReadOnlyBuffer,
};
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
        usage: BufferUse,
        element_size: usize,
        device_id: u64,
    },
    Bytes(&'a [u8]),
}

impl<'a> Binding<'a> {
    /// Binds the whole buffer to a `device T*` argument. The batch holds it
    /// exclusively until its completion is confirmed.
    pub fn buffer<T>(buffer: &'a DeviceBuffer<T>) -> Self {
        Self::raw(
            &buffer.sys,
            &buffer.access,
            BufferUse::Exclusive,
            size_of::<T>(),
            buffer.device_id,
        )
    }

    /// Binds the whole buffer to a `device const T*` argument, which several
    /// batches may share. A dispatch rejects it unless pipeline reflection
    /// reports the argument read-only.
    pub fn read_only_buffer<T>(buffer: &'a DeviceBuffer<T>) -> Self {
        Self::raw(
            &buffer.sys,
            &buffer.access,
            BufferUse::ReadOnly,
            size_of::<T>(),
            buffer.device_id,
        )
    }

    /// Binds a zero-copy host view as [`Binding::read_only_buffer`] does.
    pub fn read_only_borrowed<T>(buffer: &'a BorrowedReadOnlyBuffer<'_, T>) -> Self {
        Self::raw(
            &buffer.sys,
            &buffer.access,
            BufferUse::ReadOnly,
            size_of::<T>(),
            buffer.device_id,
        )
    }

    /// Binds a pinned zero-copy host view as [`Binding::read_only_buffer`] does.
    pub fn read_only_pinned<T>(buffer: &'a PinnedReadOnlyBuffer<T>) -> Self {
        Self::raw(
            &buffer.sys,
            &buffer.access,
            BufferUse::ReadOnly,
            size_of::<T>(),
            buffer.device_id,
        )
    }

    fn raw(
        buffer: &'a RawBuffer,
        access: &'a BufferAccess,
        usage: BufferUse,
        element_size: usize,
        device_id: u64,
    ) -> Self {
        Self {
            kind: BindingKind::Buffer {
                buffer,
                access,
                usage,
                element_size,
                device_id,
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

/// A sequence of dispatches submitted as one command buffer.
///
/// Dispatches run in order, and each sees the writes of the ones before it.
/// Nothing runs until [`Batch::commit_and_wait`]. Dropping a batch discards
/// it without running anything.
pub struct Batch<'a> {
    sys: RawCommandBatch,
    device_id: u64,
    /// Pipeline of every encoded dispatch, for failure attribution.
    dispatched: Vec<Arc<str>>,
    bound_buffers: Vec<(&'a BufferAccess, BufferUse)>,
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

    /// Encodes `pipeline` over `grid` with `bindings`.
    ///
    /// Before anything is encoded, the dispatch is checked: the pipeline and
    /// every bound buffer belong to the batch's device, and the bindings match
    /// the kernel's reflected signature, with one binding per buffer argument,
    /// buffer element size equal to the argument's pointee size, inline values
    /// of exactly the argument's size, and read-only bindings only on
    /// arguments that reflection reports read-only. A dispatch rejected by
    /// those checks leaves the batch unchanged. A grid of zero threads encodes
    /// nothing.
    ///
    /// # Safety
    ///
    /// For every dispatched thread, the kernel must confine device-memory
    /// accesses to the allocations supplied in `bindings` and keep all device
    /// and threadgroup accesses within their respective allocations. Every
    /// bound buffer must be large enough for the kernel's complete access
    /// pattern, including access derived from inline values. Aliasing between
    /// bindings, concurrent accesses between threads, and synchronization
    /// within the kernel must obey the Metal Shading Language memory model.
    /// These requirements apply to reads as well as writes; pipeline
    /// reflection validates argument types, but cannot validate access bounds
    /// or the shader's memory behavior. Validation failures leave the batch
    /// unchanged. A backend error during encoding makes the batch unusable.
    ///
    /// The kernel must not write through an argument bound with
    /// [`Binding::read_only_buffer`], [`Binding::read_only_borrowed`] or
    /// [`Binding::read_only_pinned`], including by casting away `const`:
    /// reflection sees only the declaration, and such a binding may alias host
    /// memory that Rust reads as `&[T]` or that other batches read at the same
    /// time.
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
                    usage,
                    element_size,
                    device_id,
                    ..
                } => {
                    access.require_bindable(usage)?;
                    if usage == BufferUse::ReadOnly && !slot.read_only {
                        return Err(invalid(format!(
                            "`{}` is bound read-only, but the kernel can write it",
                            slot.name
                        )));
                    }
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
            if let BindingKind::Buffer { access, usage, .. } = binding.kind {
                match self
                    .bound_buffers
                    .iter_mut()
                    .find(|(bound, _)| std::ptr::eq(*bound, access))
                {
                    Some((_, bound_use)) if usage == BufferUse::Exclusive => *bound_use = usage,
                    Some(_) => {}
                    None => self.bound_buffers.push((access, usage)),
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
        if self.encoding_failed {
            return Err(MetalError::InvalidBatch {
                reason: "a dispatch failed while it was being encoded",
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
        result.map_err(|mut error| {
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

/// If this guard drops without a completion confirmation, including during
/// unwinding, every buffer it holds keeps its pending submission: exclusively
/// bound buffers refuse host views and all further bindings, and read-only
/// bound buffers refuse host views and exclusive bindings but stay bindable
/// read-only.
struct Submission<'a> {
    buffers: &'a [(&'a BufferAccess, BufferUse)],
}

impl<'a> Submission<'a> {
    fn begin(buffers: &'a [(&'a BufferAccess, BufferUse)]) -> Result<Self, MetalError> {
        for (index, (buffer, usage)) in buffers.iter().enumerate() {
            if let Err(error) = buffer.begin_submission(*usage) {
                for (acquired, usage) in buffers.iter().take(index) {
                    acquired.confirm_completion(*usage);
                }
                return Err(error);
            }
        }
        Ok(Self { buffers })
    }

    fn confirm_completion(self) {
        for (buffer, usage) in self.buffers {
            buffer.confirm_completion(*usage);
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
        let buffers = [(&access, BufferUse::Exclusive)];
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
        let buffers = [(&access, BufferUse::Exclusive)];
        Submission::begin(&buffers).unwrap().confirm_completion();

        access.require_available("host read").unwrap();
        access.require_available("GPU dispatch").unwrap();
    }

    #[cfg(target_os = "macos")]
    mod gpu {
        use std::alloc::Layout;
        use std::process::Command;

        use super::*;

        #[test]
        fn uncertain_submission_rejects_device_buffer_read() {
            let device = Device::system_default().unwrap();
            let mut buffer = DeviceBuffer::<u32>::zeroed(&device, 1).unwrap();
            {
                let buffers = [(&buffer.access, BufferUse::Exclusive)];
                let _submission = Submission::begin(&buffers).unwrap();
            }

            assert!(matches!(
                buffer.read(),
                Err(MetalError::BufferUnavailable {
                    operation: "host read"
                })
            ));
        }

        const ABORT_CHILD_ENV: &str = "JOLT_METAL_TEST_UNCERTAIN_ZERO_COPY_DROP";

        #[test]
        fn uncertain_submission_aborts_on_zero_copy_buffer_drop() {
            if let Ok(kind) = std::env::var(ABORT_CHILD_ENV) {
                let device = Device::system_default().unwrap();
                let page_size = BorrowedReadOnlyBuffer::<u8>::page_size();
                let layout = Layout::from_size_align(page_size, page_size).unwrap();
                // SAFETY: `page_size` is a non-zero power of two.
                let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
                assert!(!ptr.is_null());
                if kind == "borrowed" {
                    // SAFETY: `ptr` points to `page_size` initialized bytes for this scope.
                    let slice = unsafe { std::slice::from_raw_parts(ptr, page_size) };
                    // SAFETY: `slice` is page-aligned and backed by `page_size` bytes.
                    let buf = unsafe {
                        BorrowedReadOnlyBuffer::from_page_aligned_slice(&device, slice, page_size)
                            .unwrap()
                    };
                    {
                        let buffers = [(&buf.access, BufferUse::ReadOnly)];
                        let _submission = Submission::begin(&buffers).unwrap();
                    }
                    drop(buf);
                } else {
                    assert_eq!(kind, "pinned");
                    // SAFETY: `ptr` is page-aligned and backed by `page_size` bytes.
                    let buf = unsafe {
                        PinnedReadOnlyBuffer::from_page_aligned_raw(
                            &device, ptr, page_size, page_size,
                        )
                        .unwrap()
                    };
                    {
                        let buffers = [(&buf.access, BufferUse::ReadOnly)];
                        let _submission = Submission::begin(&buffers).unwrap();
                    }
                    drop(buf);
                }
                // SAFETY: matches `alloc_zeroed(layout)` above.
                unsafe {
                    std::alloc::dealloc(ptr, layout);
                }
                return;
            }

            let exe = std::env::current_exe().unwrap();
            for kind in ["borrowed", "pinned"] {
                let status = Command::new(&exe)
                    .arg("--exact")
                    .arg(
                        "runtime::batch::tests::gpu::uncertain_submission_aborts_on_zero_copy_buffer_drop",
                    )
                    .env(ABORT_CHILD_ENV, kind)
                    .status()
                    .unwrap();
                assert!(
                    !status.success() && status.code().is_none(),
                    "dropping poisoned {kind} zero-copy buffer must abort with a signal, got {status}"
                );
            }
        }
    }

    #[test]
    fn read_only_submissions_share_a_buffer_and_exclude_writers() {
        let access = BufferAccess::default();
        let read_only = [(&access, BufferUse::ReadOnly)];
        let exclusive = [(&access, BufferUse::Exclusive)];
        let first = Submission::begin(&read_only).unwrap();
        let second = Submission::begin(&read_only).unwrap();
        assert!(Submission::begin(&exclusive).is_err());
        assert!(access.require_available("host write").is_err());

        first.confirm_completion();
        assert!(Submission::begin(&exclusive).is_err());
        second.confirm_completion();
        let writer = Submission::begin(&exclusive).unwrap();
        assert!(Submission::begin(&read_only).is_err());
        writer.confirm_completion();
        access.require_available("host write").unwrap();
    }

    #[test]
    fn rejected_submission_does_not_clear_an_existing_poison() {
        let ready = BufferAccess::default();
        let poisoned = BufferAccess::default();
        {
            let poisoned_buffers = [(&poisoned, BufferUse::Exclusive)];
            let _submission = Submission::begin(&poisoned_buffers).unwrap();
        }

        let buffers = [
            (&ready, BufferUse::Exclusive),
            (&poisoned, BufferUse::Exclusive),
        ];
        assert!(Submission::begin(&buffers).is_err());

        ready.require_available("host read").unwrap();
        assert!(poisoned.require_available("host read").is_err());
    }
}
