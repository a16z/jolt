//! The only module that talks to Metal. Every Objective-C message send runs
//! inside [`objc`], which drains an autorelease pool and turns a raised
//! Objective-C exception into [`MetalError::ObjcException`] instead of letting
//! it unwind into Rust and abort the process.
//!
//! Callers validate arguments before calling in here; this layer only checks
//! what Metal itself reports (nil objects, `NSError`s, command-buffer status).

use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::ptr::{self, NonNull};
use std::slice;
use std::time::Duration;

use objc2::encode::{Encode, Encoding};
use objc2::msg_send;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::ProtocolType;
use objc2::{available, exception};
#[cfg(feature = "test-utils")]
use objc2_foundation::NSURL;
use objc2_foundation::{NSError, NSString};
#[cfg(feature = "test-utils")]
use objc2_metal::{MTLBinaryArchive, MTLBinaryArchiveDescriptor, MTLComputePipelineDescriptor};
use objc2_metal::{
    MTLBinding, MTLBindingAccess, MTLBindingType, MTLBuffer, MTLBufferBinding, MTLCommandBuffer,
    MTLCommandBufferErrorDomain, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePipelineState,
    MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLGPUFamily, MTLLanguageVersion,
    MTLLibrary, MTLPipelineOption, MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions,
    MTLSize,
};

use crate::error::{CommandBufferError, MetalError};
use crate::runtime::batch::{Binding, BindingKind};
use crate::runtime::device::{DeviceInfo, DeviceLimits};
use crate::runtime::library::{ArgumentSlot, PipelineInfo};
use crate::runtime::sys::RawBatchOutcome;

// `MTLCreateSystemDefaultDevice` returns nil unless CoreGraphics is linked
// (see the `objc2-metal` crate docs). Headless command-line processes do not
// otherwise link it.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

extern "C" {
    fn getpagesize() -> i32;
}

pub(crate) fn host_page_size() -> usize {
    // SAFETY: `getpagesize()` is a pure POSIX query on macOS.
    let size = unsafe { getpagesize() };
    usize::try_from(size).unwrap_or(16_384).max(4_096)
}

/// The Apple GPU families probed, lowest first. Family 7 (M1) is the floor.
const APPLE_FAMILIES: [(MTLGPUFamily, u32); 4] = [
    (MTLGPUFamily::Apple7, 7),
    (MTLGPUFamily::Apple8, 8),
    (MTLGPUFamily::Apple9, 9),
    (MTLGPUFamily::Apple10, 10),
];

/// Metal rejects zero-length buffers; empty `DeviceBuffer`s get this many bytes.
const MIN_ALLOCATION: usize = 16;

/// Runs `f` inside an autorelease pool and catches any Objective-C exception.
///
/// After an exception the state of the Metal objects involved is unspecified,
/// which is why the result is a [`Fault`](crate::ErrorClass::Fault).
fn objc<R>(operation: &'static str, f: impl FnOnce() -> R) -> Result<R, MetalError> {
    autoreleasepool(|_| exception::catch(AssertUnwindSafe(f))).map_err(|raised| {
        MetalError::ObjcException {
            operation,
            description: raised.map_or_else(|| "nil exception".to_owned(), |e| format!("{e:?}")),
        }
    })
}

fn describe(error: &NSError) -> String {
    error.localizedDescription().to_string()
}

pub(crate) struct RawDevice {
    raw: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
}

impl RawDevice {
    pub(crate) fn system_default() -> Result<(Self, DeviceInfo), MetalError> {
        objc("device discovery", || {
            let Some(raw) = MTLCreateSystemDefaultDevice() else {
                return Err(MetalError::Unavailable {
                    reason: "MTLCreateSystemDefaultDevice returned no device".to_owned(),
                });
            };
            let apple_family = APPLE_FAMILIES
                .iter()
                .filter(|(family, _)| raw.supportsFamily(*family))
                .map(|(_, number)| *number)
                .max()
                .ok_or_else(|| MetalError::Unavailable {
                    reason: format!("`{}` is below Apple GPU family 7", raw.name()),
                })?;
            let queue = raw.newCommandQueue().ok_or(MetalError::Unavailable {
                reason: "the device returned no command queue".to_owned(),
            })?;
            let info = DeviceInfo {
                name: raw.name().to_string(),
                registry_id: raw.registryID(),
                limits: DeviceLimits {
                    apple_family,
                    max_buffer_length: raw.maxBufferLength(),
                    recommended_max_working_set_size: raw.recommendedMaxWorkingSetSize(),
                    max_threads_per_threadgroup: raw.maxThreadsPerThreadgroup().width,
                },
            };
            Ok((Self { raw, queue }, info))
        })?
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize, MetalError> {
        objc("currentAllocatedSize", || self.raw.currentAllocatedSize())
    }

    pub(crate) fn new_zeroed_buffer(&self, bytes: usize) -> Result<RawBuffer, MetalError> {
        let buffer = self.new_zeroed_buffer_unfaulted(bytes)?;
        // SAFETY: `contents` points to `allocated` writable bytes of a
        // shared-storage buffer that no command buffer references yet.
        unsafe { buffer.contents.write_bytes(0, buffer.allocated) };
        Ok(buffer)
    }

    pub(crate) fn new_zeroed_buffer_unfaulted(
        &self,
        bytes: usize,
    ) -> Result<RawBuffer, MetalError> {
        let length = bytes.max(MIN_ALLOCATION);
        let raw = objc("newBufferWithLength", || {
            self.raw
                .newBufferWithLength_options(length, buffer_options())
        })?
        .ok_or(MetalError::AllocationFailed { bytes })?;
        RawBuffer::new(raw)
    }

    pub(crate) fn new_buffer_with_bytes(&self, data: &[u8]) -> Result<RawBuffer, MetalError> {
        if data.is_empty() {
            return self.new_zeroed_buffer(0);
        }
        let raw = objc("newBufferWithBytes", || {
            // SAFETY: `data` is a live, non-empty slice of `data.len()`
            // initialized bytes; Metal copies them before returning.
            unsafe {
                self.raw.newBufferWithBytes_length_options(
                    NonNull::from(data).cast(),
                    data.len(),
                    buffer_options(),
                )
            }
        })?
        .ok_or(MetalError::AllocationFailed { bytes: data.len() })?;
        RawBuffer::new(raw)
    }

    /// # Safety
    /// `ptr` must be page-aligned, and the `backing_bytes` bytes from it (a
    /// nonzero multiple of the page size) must lie within a single VM region,
    /// as Metal requires, and stay readable and unmodified until the returned
    /// buffer and all commands using it are gone.
    pub(crate) unsafe fn new_buffer_with_bytes_no_copy(
        &self,
        ptr: NonNull<c_void>,
        backing_bytes: usize,
    ) -> Result<RawBuffer, MetalError> {
        #[repr(transparent)]
        struct NullBlock(*const c_void);
        // SAFETY: ObjC block pointers have pointer ABI with encoding `@?`.
        unsafe impl Encode for NullBlock {
            const ENCODING: Encoding = Encoding::Block;
        }
        let raw: Option<Retained<ProtocolObject<dyn MTLBuffer>>> =
            objc("newBufferWithBytesNoCopy", || {
                // SAFETY: caller upholds page alignment, backing_bytes, the
                // single VM region, and lifetime.
                unsafe {
                    msg_send![
                        &*self.raw,
                        newBufferWithBytesNoCopy: ptr.as_ptr(),
                        length: backing_bytes,
                        options: buffer_options(),
                        deallocator: NullBlock(ptr::null()),
                    ]
                }
            })?;
        RawBuffer::new(raw.ok_or(MetalError::AllocationFailed {
            bytes: backing_bytes,
        })?)
    }

    pub(crate) fn compile(&self, source: &str) -> Result<RawLibrary, MetalError> {
        objc("newLibraryWithSource", || {
            let options = MTLCompileOptions::new();
            options.setLanguageVersion(MTLLanguageVersion::Version3_0);
            // `mathMode` needs macOS 15; the platform floor is macOS 13.
            #[expect(deprecated, reason = "mathMode is unavailable below macOS 15")]
            options.setFastMathEnabled(false);
            self.raw
                .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
                .map(RawLibrary)
                .map_err(|error| MetalError::ShaderCompile {
                    log: describe(&error),
                })
        })?
    }

    pub(crate) fn command_batch(&self) -> Result<RawCommandBatch, MetalError> {
        objc("command batch creation", || {
            let buffer = self.queue.commandBuffer().ok_or(MetalError::NilObject {
                object: "command buffer",
            })?;
            let encoder = buffer
                .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                .ok_or(MetalError::NilObject {
                    object: "compute command encoder",
                })?;
            Ok(RawCommandBatch {
                buffer,
                encoder,
                encoding: true,
            })
        })?
    }
}

fn buffer_options() -> MTLResourceOptions {
    MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeTracked
}

pub(crate) struct RawLibrary(Retained<ProtocolObject<dyn MTLLibrary>>);

impl RawLibrary {
    pub(crate) fn pipeline(
        &self,
        device: &RawDevice,
        kernel: &str,
    ) -> Result<(RawPipeline, PipelineInfo), MetalError> {
        let failed = |reason: String| MetalError::Pipeline {
            kernel: kernel.to_owned(),
            reason,
        };
        objc("pipeline creation", || {
            let function = self
                .0
                .newFunctionWithName(&NSString::from_str(kernel))
                .ok_or_else(|| failed("no such function in the library".to_owned()))?;
            let mut reflection = None;
            // SAFETY: creating a pipeline does not run `function`; the
            // reflection out-pointer is a live `Option` owned by this frame.
            let raw = unsafe {
                device
                    .raw
                    .newComputePipelineStateWithFunction_options_reflection_error(
                        &function,
                        MTLPipelineOption::BindingInfo | MTLPipelineOption::BufferTypeInfo,
                        Some(&mut reflection),
                    )
            }
            .map_err(|error| failed(describe(&error)))?;
            let reflection =
                reflection.ok_or_else(|| failed("Metal returned no reflection".to_owned()))?;
            let buffer_binding = <dyn MTLBufferBinding>::protocol()
                .ok_or_else(|| failed("MTLBufferBinding protocol is not registered".to_owned()))?;
            let mut slots = Vec::new();
            for binding in reflection.bindings() {
                if !binding.isArgument() {
                    continue;
                }
                if binding.r#type() != MTLBindingType::Buffer
                    || !binding.conformsToProtocol(buffer_binding)
                {
                    return Err(failed(format!(
                        "argument `{}` is not a buffer; the runtime binds buffers only",
                        binding.name()
                    )));
                }
                // SAFETY: the binding conforms to `MTLBufferBinding` (checked
                // above), so viewing it through that protocol is valid.
                let binding: Retained<ProtocolObject<dyn MTLBufferBinding>> =
                    unsafe { Retained::cast_unchecked(binding) };
                slots.push(ArgumentSlot {
                    name: binding.name().to_string(),
                    index: binding.index(),
                    data_size: binding.bufferDataSize(),
                    read_only: binding.access() == MTLBindingAccess::ReadOnly,
                });
            }
            let info = PipelineInfo {
                max_total_threads_per_threadgroup: raw.maxTotalThreadsPerThreadgroup(),
                thread_execution_width: raw.threadExecutionWidth(),
                slots,
            };
            Ok((RawPipeline(raw), info))
        })?
    }

    #[cfg(feature = "test-utils")]
    pub(crate) fn pipeline_binary_archive(
        &self,
        device: &RawDevice,
        kernel: &str,
    ) -> Result<Vec<u8>, MetalError> {
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};

        static COUNTER: AtomicU64 = AtomicU64::new(0);

        struct TempFile(PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let failed = |reason: String| MetalError::Pipeline {
            kernel: kernel.to_owned(),
            reason,
        };
        let sequence = COUNTER.fetch_add(1, Ordering::Relaxed);
        let temp_path = TempFile(std::env::temp_dir().join(format!(
            "jolt-metal-archive-{}-{sequence}.metallib",
            std::process::id()
        )));
        let path_str = temp_path
            .0
            .to_str()
            .ok_or_else(|| failed("temporary archive path is not valid UTF-8".to_owned()))?;

        objc("pipeline binary archive", || {
            let function = self
                .0
                .newFunctionWithName(&NSString::from_str(kernel))
                .ok_or_else(|| failed("no such function in the library".to_owned()))?;
            let archive_desc = MTLBinaryArchiveDescriptor::new();
            let archive = device
                .raw
                .newBinaryArchiveWithDescriptor_error(&archive_desc)
                .map_err(|error| failed(describe(&error)))?;
            let pipeline_desc = MTLComputePipelineDescriptor::new();
            pipeline_desc.setComputeFunction(Some(&function));
            archive
                .addComputePipelineFunctionsWithDescriptor_error(&pipeline_desc)
                .map_err(|error| failed(describe(&error)))?;
            let url = NSURL::fileURLWithPath_isDirectory(&NSString::from_str(path_str), false);
            archive
                .serializeToURL_error(&url)
                .map_err(|error| failed(describe(&error)))?;
            std::fs::read(&temp_path.0).map_err(|error| failed(error.to_string()))
        })?
    }
}

pub(crate) struct RawPipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);

pub(crate) struct RawBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Cached `contents()`; stable for the buffer's lifetime (shared storage).
    contents: NonNull<u8>,
    /// Allocation size in bytes (at least [`MIN_ALLOCATION`]).
    allocated: usize,
}

// SAFETY: an `MTLBuffer` may be retained, released and bound from any thread,
// and `contents` stays valid for the buffer's lifetime wherever it is used.
// Host access to the contents needs `&mut self`.
unsafe impl Send for RawBuffer {}
// SAFETY: a shared reference binds the buffer to a command encoder, or
// retains it and adds it to a residency set that `attach_residency` creates
// for that call alone; Metal allows both from several threads at once.
unsafe impl Sync for RawBuffer {}

impl RawBuffer {
    fn new(raw: Retained<ProtocolObject<dyn MTLBuffer>>) -> Result<Self, MetalError> {
        let (contents, allocated) = objc("buffer contents", || (raw.contents(), raw.length()))?;
        Ok(Self {
            raw,
            contents: contents.cast(),
            allocated,
        })
    }

    pub(crate) fn attach_residency(
        &self,
        device: &RawDevice,
    ) -> Result<Option<RawBufferResidency>, MetalError> {
        if !available!(macos = 15.0) {
            return Ok(None);
        }
        objc("buffer residency request", || {
            let descriptor = MTLResidencySetDescriptor::new();
            let set = device
                .raw
                .newResidencySetWithDescriptor_error(&descriptor)
                .map_err(|error| MetalError::Unavailable {
                    reason: format!("cannot create a residency set: {}", describe(&error)),
                })?;
            set.addAllocation(ProtocolObject::from_ref(&*self.raw));
            set.commit();
            let residency = RawBufferResidency {
                set,
                queue: device.queue.clone(),
                _buffer: self.raw.clone(),
            };
            residency.queue.addResidencySet(&residency.set);
            residency.set.requestResidency();
            Ok(Some(residency))
        })?
    }

    /// The first `len` bytes of the buffer, for the host.
    ///
    /// The caller establishes that no GPU work touches the buffer through the
    /// batch borrow and the buffer's completion state. `None` if `len`
    /// exceeds the allocation.
    pub(crate) fn host_bytes(&mut self, len: usize) -> Option<&[u8]> {
        if len > self.allocated {
            return None;
        }
        // SAFETY: `contents` points to `allocated >= len` bytes initialized
        // at creation (zeroed or copied) and since written only by completed
        // GPU work; the caller checked that no GPU access is in flight; the
        // slice borrows `self`, so the buffer outlives it.
        Some(unsafe { slice::from_raw_parts(self.contents.as_ptr(), len) })
    }

    pub(crate) fn host_bytes_mut(&mut self, len: usize) -> Option<&mut [u8]> {
        if len > self.allocated {
            return None;
        }
        // SAFETY: as in `host_bytes`; the exclusive borrow of `self` makes
        // this the only view of the allocation.
        Some(unsafe { slice::from_raw_parts_mut(self.contents.as_ptr(), len) })
    }
}

pub(crate) struct RawBufferResidency {
    set: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    _buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
}

// SAFETY: CPU-side configuration finishes before publication. The only
// subsequent messages are removal from the queue and ending the request from
// the handle's unique Drop; Metal preserves sets on committed commands.
unsafe impl Send for RawBufferResidency {}
// SAFETY: shared references cannot call methods on the set or buffer.
unsafe impl Sync for RawBufferResidency {}

impl Drop for RawBufferResidency {
    fn drop(&mut self) {
        let _ = objc("detach buffer residency", || {
            self.queue.removeResidencySet(&self.set);
        });
        let _ = objc("buffer residency release", || self.set.endResidency());
    }
}

pub(crate) struct RawCommandBatch {
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Whether `endEncoding` is still owed. Metal raises if an encoder is
    /// released while encoding, so [`Drop`] ends it for uncommitted batches.
    encoding: bool,
}

impl RawCommandBatch {
    /// Encodes one 1-D dispatch. The caller has validated every binding
    /// against the pipeline's reflection and the grid against its limits.
    pub(crate) fn dispatch(
        &mut self,
        pipeline: &RawPipeline,
        bindings: &[Binding<'_>],
        threads: usize,
        threads_per_threadgroup: usize,
    ) -> Result<(), MetalError> {
        objc("dispatch encoding", || {
            self.encoder.setComputePipelineState(&pipeline.0);
            for (index, binding) in bindings.iter().enumerate() {
                match binding.kind {
                    // SAFETY: the buffer outlives the batch (borrowed for its
                    // lifetime) and offset 0 is in bounds of every buffer.
                    BindingKind::Buffer { buffer, .. } => unsafe {
                        self.encoder
                            .setBuffer_offset_atIndex(Some(&buffer.raw), 0, index);
                    },
                    // SAFETY: `bytes` is a live slice of `bytes.len()`
                    // initialized bytes (at most 4 KiB, checked by the
                    // caller); Metal copies them during this call.
                    BindingKind::Bytes(bytes) => unsafe {
                        self.encoder.setBytes_length_atIndex(
                            NonNull::from(bytes).cast(),
                            bytes.len(),
                            index,
                        );
                    },
                }
            }
            self.encoder.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: threads,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: threads_per_threadgroup,
                    height: 1,
                    depth: 1,
                },
            );
        })
    }

    /// Submits the batch and blocks until the GPU finishes it.
    pub(crate) fn commit_and_wait(mut self) -> RawBatchOutcome {
        self.encoding = false;
        match objc("command buffer submission", || {
            self.encoder.endEncoding();
            self.buffer.commit();
            self.buffer.waitUntilCompleted();
            let status = self.buffer.status();
            if status == MTLCommandBufferStatus::Completed {
                return RawBatchOutcome::CompletionConfirmed(Ok(gpu_time(
                    self.buffer.GPUStartTime(),
                    self.buffer.GPUEndTime(),
                )));
            }
            let (code, description) = match self.buffer.error() {
                Some(error) => {
                    // SAFETY: reading an immutable framework-provided
                    // `NSString` constant.
                    let domain = unsafe { MTLCommandBufferErrorDomain };
                    let code = if *error.domain() == *domain {
                        CommandBufferError::from_code(error.code())
                    } else {
                        CommandBufferError::Unknown(error.code())
                    };
                    (code, format!("{}: {}", error.domain(), describe(&error)))
                }
                None => (
                    CommandBufferError::Unreported,
                    format!("command buffer ended with status {}", status.0),
                ),
            };
            let error = MetalError::CommandBuffer {
                code,
                description,
                pipelines: Vec::new(),
            };
            if status == MTLCommandBufferStatus::Error {
                RawBatchOutcome::CompletionConfirmed(Err(error))
            } else {
                RawBatchOutcome::CompletionUncertain(error)
            }
        }) {
            Ok(outcome) => outcome,
            Err(error) => RawBatchOutcome::CompletionUncertain(error),
        }
    }
}

/// The GPU execution time between two host-clock timestamps in seconds.
///
/// A completed command buffer has both timestamps and `end >= start`; a
/// value outside that contract reads as zero rather than failing a batch
/// whose results are valid.
fn gpu_time(start: f64, end: f64) -> Duration {
    Duration::try_from_secs_f64(end - start).unwrap_or(Duration::ZERO)
}

impl Drop for RawCommandBatch {
    fn drop(&mut self) {
        if self.encoding {
            // Nothing to report from a destructor: a failure here means the
            // batch was never submitted, which is what dropping it asks for.
            let _ = objc("endEncoding on drop", || self.encoder.endEncoding());
        }
    }
}
