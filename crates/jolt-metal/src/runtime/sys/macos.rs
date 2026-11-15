//! The only module that talks to Metal. Every Objective-C message send runs
//! inside [`objc`], which drains an autorelease pool and turns a raised
//! Objective-C exception into [`MetalError::ObjcException`] instead of letting
//! it unwind into Rust and abort the process.
//!
//! Callers validate arguments before calling in here; this layer only checks
//! what Metal itself reports (nil objects, `NSError`s, command-buffer status).

use std::mem::{align_of, size_of, MaybeUninit};
use std::panic::AssertUnwindSafe;
use std::ptr::NonNull;
use std::slice;
use std::time::Duration;

use objc2::exception;
use objc2::rc::{autoreleasepool, Retained};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::ProtocolType;
use objc2_foundation::{NSError, NSString};
use objc2_metal::{
    MTLBinding, MTLBindingType, MTLBlitCommandEncoder, MTLBuffer, MTLBufferBinding,
    MTLCommandBuffer, MTLCommandBufferErrorDomain, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLCompileOptions, MTLComputeCommandEncoder, MTLComputePassDescriptor,
    MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType,
    MTLGPUFamily, MTLHazardTrackingMode, MTLHeap, MTLHeapDescriptor, MTLLanguageVersion,
    MTLLibrary, MTLPipelineOption, MTLResourceOptions, MTLSize, MTLStorageMode,
};

use crate::error::{CommandBufferError, MetalError};
use crate::runtime::audit::{ticks, HostTimes};
use crate::runtime::batch::{Binding, BindingKind, TimestampSampling};
use crate::runtime::device::{DeviceInfo, DeviceLimits};
use crate::runtime::library::{ArgumentSlot, PipelineInfo};
use crate::runtime::sys::{RawBatchOutcome, RawBatchTimings};

mod arena;
mod timestamps;
use arena::Arena;
use timestamps::TimestampSamples;

// `MTLCreateSystemDefaultDevice` returns nil unless CoreGraphics is linked
// (see the `objc2-metal` crate docs). Headless command-line processes do not
// otherwise link it.
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {}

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
                    max_threadgroup_memory_length: raw.maxThreadgroupMemoryLength(),
                },
            };
            // Reserving and priming the opt-in arena here keeps that one-time
            // cost with device creation instead of the first proof.
            let _arena = Arena::for_device(&raw, &queue);
            Ok((Self { raw, queue }, info))
        })?
    }

    pub(crate) fn new_shared_heap(&self, bytes: usize) -> Result<RawHeap, MetalError> {
        objc("new shared heap", || {
            let descriptor = MTLHeapDescriptor::new();
            descriptor.setSize(bytes.max(MIN_ALLOCATION));
            descriptor.setStorageMode(MTLStorageMode::Shared);
            descriptor.setHazardTrackingMode(MTLHazardTrackingMode::Tracked);
            self.raw
                .newHeapWithDescriptor(&descriptor)
                .map(RawHeap)
                .ok_or(MetalError::AllocationFailed { bytes })
        })?
    }

    /// Whether shared allocations on this device are served by the process arena.
    pub(crate) fn has_arena(&self) -> bool {
        Arena::for_device(&self.raw, &self.queue).is_some()
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize, MetalError> {
        objc("currentAllocatedSize", || self.raw.currentAllocatedSize())
    }

    pub(crate) fn new_uninit_buffer(&self, bytes: usize) -> Result<RawBuffer, MetalError> {
        let length = bytes.max(MIN_ALLOCATION);
        let raw = objc("newBufferWithLength", || {
            Arena::for_device(&self.raw, &self.queue)
                .and_then(|arena| arena.allocate(&self.raw, length))
                .or_else(|| {
                    self.raw
                        .newBufferWithLength_options(length, buffer_options())
                })
        })?
        .ok_or(MetalError::AllocationFailed { bytes })?;
        RawBuffer::new(raw)
    }

    pub(crate) fn new_private_buffer(&self, bytes: usize) -> Result<RawBuffer, MetalError> {
        let length = bytes.max(MIN_ALLOCATION);
        // Arena storage is shared, but a wrapper without a host pointer keeps
        // the GPU-only contract and skips a fresh allocation's preparation.
        let placed = objc("arena buffer", || {
            Arena::for_device(&self.raw, &self.queue)
                .and_then(|arena| arena.allocate(&self.raw, length))
        })?;
        if let Some(raw) = placed {
            let allocated = objc("private buffer length", || raw.length())?;
            return Ok(RawBuffer {
                raw,
                contents: None,
                allocated,
            });
        }
        let raw = objc("new private buffer", || {
            self.raw.newBufferWithLength_options(
                length,
                MTLResourceOptions::StorageModePrivate
                    | MTLResourceOptions::HazardTrackingModeTracked,
            )
        })?
        .ok_or(MetalError::AllocationFailed { bytes })?;
        let allocated = objc("private buffer length", || raw.length())?;
        Ok(RawBuffer {
            raw,
            contents: None,
            allocated,
        })
    }

    pub(crate) fn new_zeroed_buffer(&self, bytes: usize) -> Result<RawBuffer, MetalError> {
        let buffer = self.new_uninit_buffer(bytes)?;
        let contents = buffer.contents.ok_or(MetalError::InvalidReadback {
            reason: "new shared buffer has no host storage".into(),
        })?;
        // SAFETY: `contents` points to `allocated` writable bytes of a
        // shared-storage buffer that no command buffer references yet.
        unsafe { arena::fill(contents, buffer.allocated, 0) };
        Ok(buffer)
    }

    pub(crate) fn new_buffer_with_bytes(&self, data: &[u8]) -> Result<RawBuffer, MetalError> {
        if data.is_empty() {
            return self.new_zeroed_buffer(0);
        }
        let placed = objc("arena buffer", || {
            Arena::for_device(&self.raw, &self.queue)
                .and_then(|arena| arena.allocate(&self.raw, data.len()))
        })?;
        if let Some(raw) = placed {
            let buffer = RawBuffer::new(raw)?;
            let contents = buffer.contents.ok_or(MetalError::InvalidReadback {
                reason: "arena buffer has no host storage".into(),
            })?;
            // SAFETY: the arena buffer spans at least `data.len()` writable
            // bytes, is disjoint from `data`, and is not yet shared.
            unsafe { arena::copy(data, contents) };
            return Ok(buffer);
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

    /// Wraps whole pages of host memory as a device buffer without a copy.
    /// `None` when `data` is not page-aligned whole pages or Metal declines
    /// the region. The wrapper has no host view.
    ///
    /// # Safety
    /// `data` must stay allocated while the buffer exists, and no dispatch
    /// may write through the buffer.
    pub(crate) unsafe fn new_buffer_aliasing(
        &self,
        data: &[u8],
    ) -> Result<Option<RawBuffer>, MetalError> {
        if data.is_empty()
            || !(data.as_ptr() as usize).is_multiple_of(arena::PAGE)
            || !data.len().is_multiple_of(arena::PAGE)
        {
            return Ok(None);
        }
        objc("newBufferWithBytesNoCopy", || {
            // SAFETY: `data` is a live region of whole pages that the caller
            // keeps allocated for the buffer's lifetime; with no deallocator
            // Metal never frees it.
            let raw = unsafe {
                self.raw
                    .newBufferWithBytesNoCopy_length_options_deallocator(
                        NonNull::from(data).cast(),
                        data.len(),
                        buffer_options(),
                        None,
                    )
            }?;
            let allocated = raw.length();
            Some(RawBuffer {
                raw,
                contents: None,
                allocated,
            })
        })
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

    pub(crate) fn timestamped_command_batch(
        &self,
        max_dispatches: usize,
        mode: TimestampSampling,
    ) -> Result<Option<RawCommandBatch>, MetalError> {
        let Some(counters) = TimestampSamples::new(&self.raw, max_dispatches, mode)? else {
            return Ok(None);
        };
        self.command_batch_with_counters(Some(counters)).map(Some)
    }

    pub(crate) fn command_batch(&self) -> Result<RawCommandBatch, MetalError> {
        self.command_batch_with_counters(None)
    }

    fn command_batch_with_counters(
        &self,
        timestamps: Option<TimestampSamples>,
    ) -> Result<RawCommandBatch, MetalError> {
        let audit = HostTimes::begin();
        objc("command batch creation", || {
            let buffer = self.queue.commandBuffer().ok_or(MetalError::NilObject {
                object: "command buffer",
            })?;
            // Stage diagnostics create the encoder alongside each dispatch's
            // attachment indices. Counter-free and dispatch-boundary batches
            // retain their original single serial encoder.
            let encoder = if timestamps
                .as_ref()
                .is_some_and(|samples| samples.mode == TimestampSampling::EncoderBoundary)
            {
                None
            } else {
                Some(
                    buffer
                        .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                        .ok_or(MetalError::NilObject {
                            object: "compute command encoder",
                        })?,
                )
            };
            Ok(RawCommandBatch {
                audit,
                buffer,
                encoder,
                timestamps,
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
                });
            }
            let info = PipelineInfo {
                max_total_threads_per_threadgroup: raw.maxTotalThreadsPerThreadgroup(),
                thread_execution_width: raw.threadExecutionWidth(),
                static_threadgroup_memory_length: raw.staticThreadgroupMemoryLength(),
                slots,
            };
            Ok((RawPipeline(raw), info))
        })?
    }
}

pub(crate) struct RawPipeline(Retained<ProtocolObject<dyn MTLComputePipelineState>>);

pub(crate) struct RawHeap(Retained<ProtocolObject<dyn MTLHeap>>);

// SAFETY: a retained Metal heap has no thread affinity. The public owner
// serializes allocation through a Mutex; individual buffer access remains
// governed by exclusive borrows and the existing completion guard.
unsafe impl Send for RawHeap {}

impl RawHeap {
    pub(crate) fn new_buffer(&self, bytes: usize) -> Result<Option<RawBuffer>, MetalError> {
        objc("new heap buffer", || {
            let length = bytes.max(MIN_ALLOCATION);
            let needed = self
                .0
                .device()
                .heapBufferSizeAndAlignWithLength_options(length, buffer_options());
            if needed.size > self.0.maxAvailableSizeWithAlignment(needed.align) {
                return None;
            }
            self.0.newBufferWithLength_options(length, buffer_options())
        })?
        .map(RawBuffer::new)
        .transpose()
    }
}

pub(crate) struct RawBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// Only shared storage has a host pointer. Never call contents on private storage.
    contents: Option<NonNull<u8>>,
    /// Allocation size in bytes (at least [`MIN_ALLOCATION`]).
    allocated: usize,
}

// SAFETY: this owns a retained Metal allocation with no thread affinity.
// Moving it preserves the shared-storage pointer, if present, and does
// not create another host owner. Host views require an exclusive borrow and
// DeviceBuffer checks GPU completion before exposing them. RawBuffer remains
// !Sync, so this does not permit simultaneous host access from several threads.
unsafe impl Send for RawBuffer {}

impl RawBuffer {
    fn new(raw: Retained<ProtocolObject<dyn MTLBuffer>>) -> Result<Self, MetalError> {
        let (contents, allocated) = objc("buffer contents", || (raw.contents(), raw.length()))?;
        Ok(Self {
            raw,
            contents: Some(contents.cast()),
            allocated,
        })
    }

    pub(crate) fn allocation_bytes(&self) -> usize {
        self.allocated
    }

    pub(crate) fn is_private(&self) -> bool {
        self.contents.is_none()
    }

    pub(crate) fn host_uninit<T>(&mut self, len: usize) -> Option<&mut [MaybeUninit<T>]> {
        let contents = self.contents?;
        let bytes = len.checked_mul(size_of::<T>())?;
        if bytes > self.allocated
            || bytes > isize::MAX as usize
            || !(contents.as_ptr() as usize).is_multiple_of(align_of::<T>())
        {
            return None;
        }
        // SAFETY: the checked allocation covers this aligned slice. Its
        // elements may be uninitialized; the exclusive borrow and the caller's
        // completion check prevent host/GPU overlap.
        Some(unsafe { slice::from_raw_parts_mut(contents.as_ptr().cast(), len) })
    }

    /// The first `len` bytes of the buffer, for the host.
    ///
    /// The caller establishes that no GPU work touches the buffer through the
    /// batch borrow and the buffer's completion state. `None` if `len`
    /// exceeds the allocation.
    pub(crate) fn host_bytes(&mut self, len: usize) -> Option<&[u8]> {
        let contents = self.contents?;
        if len > self.allocated {
            return None;
        }
        // SAFETY: `contents` points to `allocated >= len` bytes initialized
        // by a constructor or an initializer certified through assume_init,
        // and since written only by completed GPU work. The caller checked
        // that no GPU access is in flight. The slice borrows self, so the
        // buffer outlives it.
        Some(unsafe { slice::from_raw_parts(contents.as_ptr(), len) })
    }
}

pub(crate) struct RawCommandBatch {
    audit: Option<HostTimes>,
    buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    /// An active encoder, if any. Stage diagnostics close it after every
    /// dispatch; ordinary batches keep it through submission. Drop ends an
    /// active encoder if encoding failed or the batch was never submitted.
    encoder: Option<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>,
    timestamps: Option<TimestampSamples>,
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
        let indices = self
            .timestamps
            .as_mut()
            .map(TimestampSamples::reserve_pair)
            .transpose()?;
        let stage = self
            .timestamps
            .as_ref()
            .is_some_and(|samples| samples.mode == TimestampSampling::EncoderBoundary);
        if stage {
            let samples = self.timestamps.as_ref().ok_or(MetalError::InvalidBatch {
                reason: "missing stage timestamp buffer",
            })?;
            let [start, end] = indices.ok_or(MetalError::InvalidBatch {
                reason: "missing stage timestamp indices",
            })?;
            let encoder = objc("sampled compute encoder creation", || {
                let descriptor = MTLComputePassDescriptor::new();
                descriptor.setDispatchType(MTLDispatchType::Serial);
                // SAFETY: Metal compute passes have attachment slot zero. The
                // reserved start/end indices fit the retained sample buffer,
                // and AtStageBoundary support was checked at batch creation.
                let attachment = unsafe {
                    descriptor
                        .sampleBufferAttachments()
                        .objectAtIndexedSubscript(0)
                };
                attachment.setSampleBuffer(Some(&samples.buffer));
                // SAFETY: reserve_pair bounded both indices by sample capacity.
                unsafe {
                    attachment.setStartOfEncoderSampleIndex(start);
                    attachment.setEndOfEncoderSampleIndex(end);
                }
                self.buffer
                    .computeCommandEncoderWithDescriptor(&descriptor)
                    .ok_or(MetalError::NilObject {
                        object: "sampled compute command encoder",
                    })
            })??;
            self.encoder = Some(encoder);
        }
        if self.encoder.is_none() {
            self.encoder = Some(objc("compute encoder after copy", || {
                self.buffer
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                    .ok_or(MetalError::NilObject {
                        object: "compute command encoder",
                    })
            })??);
        }
        let encoder = self.encoder.as_ref().ok_or(MetalError::InvalidBatch {
            reason: "missing compute encoder",
        })?;
        objc("dispatch encoding", || {
            encoder.setComputePipelineState(&pipeline.0);
            for (index, binding) in bindings.iter().enumerate() {
                match binding.kind {
                    // SAFETY: the buffer outlives the batch (borrowed for its
                    // lifetime) and offset 0 is in bounds of every buffer.
                    BindingKind::Buffer { buffer, .. } => unsafe {
                        encoder.setBuffer_offset_atIndex(Some(&buffer.raw), 0, index);
                    },
                    // SAFETY: `bytes` is a live slice of `bytes.len()`
                    // initialized bytes (at most 4 KiB, checked by the
                    // caller); Metal copies them during this call.
                    BindingKind::Bytes(bytes) => unsafe {
                        encoder.setBytes_length_atIndex(
                            NonNull::from(bytes).cast(),
                            bytes.len(),
                            index,
                        );
                    },
                }
            }
            if let (Some(samples), Some([start, _])) = (
                self.timestamps
                    .as_ref()
                    .filter(|samples| samples.mode == TimestampSampling::DispatchBoundary),
                indices,
            ) {
                // SAFETY: the capacity check reserves both sample indices;
                // the batch retains the sample buffer through completion.
                unsafe {
                    encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                        &samples.buffer,
                        start,
                        true,
                    );
                }
            }
            encoder.dispatchThreads_threadsPerThreadgroup(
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
            if let (Some(samples), Some([_, end])) = (
                self.timestamps
                    .as_ref()
                    .filter(|samples| samples.mode == TimestampSampling::DispatchBoundary),
                indices,
            ) {
                // SAFETY: same checked reservation as the start sample.
                unsafe {
                    encoder.sampleCountersInBuffer_atSampleIndex_withBarrier(
                        &samples.buffer,
                        end,
                        true,
                    );
                }
            }
        })?;
        if stage {
            self.end_encoder()?;
        }
        Ok(())
    }

    pub(crate) fn copy_buffer(
        &mut self,
        source: &RawBuffer,
        destination: &RawBuffer,
        bytes: usize,
    ) -> Result<(), MetalError> {
        self.end_encoder()?;
        objc("buffer copy encoding", || {
            let encoder = self
                .buffer
                .blitCommandEncoder()
                .ok_or(MetalError::NilObject {
                    object: "blit command encoder",
                })?;
            // SAFETY: Batch checks matching logical byte extents, device and
            // distinct allocations, and retains both borrows through completion.
            // Both resources are tracked; prior encoders have ended.
            unsafe {
                encoder.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    &source.raw,
                    0,
                    &destination.raw,
                    0,
                    bytes,
                );
            }
            encoder.endEncoding();
            Ok(())
        })?
    }

    fn end_encoder(&mut self) -> Result<(), MetalError> {
        if let Some(encoder) = &self.encoder {
            objc("end compute encoder", || encoder.endEncoding())?;
            self.encoder = None;
        }
        Ok(())
    }

    /// Submits the batch and blocks until the GPU finishes it.
    ///
    pub(crate) fn commit_and_wait(mut self) -> RawBatchOutcome {
        if let Err(error) = self.end_encoder() {
            return RawBatchOutcome::CompletionUncertain(error);
        }
        match objc("command buffer submission", || {
            if let Some(t) = &mut self.audit {
                t.commit_start = ticks();
            }
            self.buffer.commit();
            if let Some(t) = &mut self.audit {
                t.commit_end = ticks();
                t.wait_start = ticks();
            }
            self.buffer.waitUntilCompleted();
            if let Some(t) = &mut self.audit {
                t.wait_end = ticks();
            }
            let status = self.buffer.status();
            if status == MTLCommandBufferStatus::Completed {
                if let Some(t) = &mut self.audit {
                    t.kernel_start_s = self.buffer.kernelStartTime();
                    t.kernel_end_s = self.buffer.kernelEndTime();
                    t.gpu_start_s = self.buffer.GPUStartTime();
                    t.gpu_end_s = self.buffer.GPUEndTime();
                }
                return RawBatchOutcome::CompletionConfirmed(Ok(RawBatchTimings {
                    audit: self.audit.take(),
                    gpu_time: gpu_time(self.buffer.GPUStartTime(), self.buffer.GPUEndTime()),
                    dispatch_timestamps: None,
                }));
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
            Ok(RawBatchOutcome::CompletionConfirmed(Ok(mut timings))) => {
                // Resolve separately: a counter error or Objective-C exception
                // here cannot revoke the already-confirmed GPU completion.
                if let Some(samples) = &self.timestamps {
                    match samples.resolve() {
                        Ok(samples) => timings.dispatch_timestamps = Some(samples),
                        Err(error) => return RawBatchOutcome::CompletionConfirmed(Err(error)),
                    }
                }
                RawBatchOutcome::CompletionConfirmed(Ok(timings))
            }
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
        // Nothing to report from a destructor: an unsubmitted batch simply
        // releases its encoders and command buffer without executing them.
        let _ = self.end_encoder();
    }
}
