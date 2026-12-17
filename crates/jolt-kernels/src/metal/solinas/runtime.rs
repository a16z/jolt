use crate::ProofSession;
use std::{
    any::Any,
    collections::{HashMap, VecDeque},
    ffi::{c_char, c_void, CStr},
    mem::size_of,
    num::NonZeroUsize,
    ops::Deref,
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
    thread::{Builder, JoinHandle},
    time::Duration,
};

use super::prewarm;
use super::{
    source::{library_units, LibraryUnit},
    Fp128, MetalError, AKITA_OFFSET_6A23801F,
};
#[cfg(feature = "allocative")]
use allocative::{Allocative, Key, Visitor};
use block::ConcreteBlock;
use libc::qos_class_t::QOS_CLASS_UTILITY;
use metal::{
    foreign_types::{ForeignType, ForeignTypeRef},
    objc::rc::autoreleasepool,
    objc::{
        runtime::{Object, Sel},
        Message, MessageArguments,
    },
    BlitCommandEncoder, Buffer, CommandBuffer, CommandBufferRef, CommandQueue, CommandQueueRef,
    CompileOptions, ComputeCommandEncoder, ComputeCommandEncoderRef, ComputePassDescriptorRef,
    ComputePipelineState, Device, DeviceRef, Function, FunctionConstantValues, FunctionRef,
    Library, MTLCommandBufferStatus, MTLDataType, MTLDispatchType, MTLFunctionType,
    MTLResourceOptions, MTLSize, NSRange,
};
#[cfg(test)]
use metal::{BinaryArchive, BinaryArchiveDescriptorRef};
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use rayon::ThreadPoolBuilder;

type PipelineCache = Arc<Mutex<HashMap<String, ComputePipelineState>>>;
type SpecializedPipelineCache =
    Arc<Mutex<HashMap<(&'static str, Vec<(u64, PipelineConstant)>), ComputePipelineState>>>;
type NoCopyBufferCacheHandle = Arc<Mutex<Vec<(usize, u64, Weak<Buffer>)>>>;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) enum PipelineConstant {
    Bool(bool),
    UInt(u32),
}

pub(crate) fn set_inline_bytes<T>(encoder: &ComputeCommandEncoderRef, index: u64, value: &T) {
    encoder.set_bytes(
        index,
        size_of::<T>() as u64,
        std::ptr::from_ref(value).cast::<c_void>(),
    );
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ColumnReductionParams {
    input_count: u32,
    output_count: u32,
    columns: u32,
    reserved: u32,
}

const _: [(); 16] = [(); size_of::<ColumnReductionParams>()];

pub(crate) trait ReductionBuffer {
    fn bind_reduction(&self, encoder: &ComputeCommandEncoderRef, index: u64);
}

impl ReductionBuffer for Buffer {
    fn bind_reduction(&self, encoder: &ComputeCommandEncoderRef, index: u64) {
        encoder.set_buffer(index, Some(self), 0);
    }
}

pub(crate) fn encode_column_reductions<B: ReductionBuffer>(
    encoder: &ComputeCommandEncoderRef,
    pipeline: &ComputePipelineState,
    partial_a: &B,
    partial_b: &B,
    mut input_count: usize,
    columns: usize,
    width: usize,
) -> Result<bool, MetalError> {
    let columns = u32::try_from(columns).map_err(|_| MetalError::InputTooLong(columns))?;
    let mut input_a = true;
    while input_count > 1 {
        let output_count = input_count.div_ceil(width);
        let params = ColumnReductionParams {
            input_count: u32::try_from(input_count)
                .map_err(|_| MetalError::InputTooLong(input_count))?,
            output_count: u32::try_from(output_count)
                .map_err(|_| MetalError::InputTooLong(output_count))?,
            columns,
            reserved: 0,
        };
        encoder.set_compute_pipeline_state(pipeline);
        let (input, output) = if input_a {
            (partial_a, partial_b)
        } else {
            (partial_b, partial_a)
        };
        input.bind_reduction(encoder, 0);
        output.bind_reduction(encoder, 1);
        set_inline_bytes(encoder, 2, &params);
        encoder.dispatch_thread_groups(
            MTLSize::new(output_count as u64, 1, 1),
            MTLSize::new(width as u64, 1, 1),
        );
        input_count = output_count;
        input_a = !input_a;
    }
    Ok(input_a)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PipelineLimits {
    pub thread_execution_width: usize,
    pub max_total_threads_per_threadgroup: usize,
    pub static_threadgroup_memory_length: u64,
}

const PREWARM_IDLE: u8 = 0;
const PREWARM_DEFERRED: u8 = 1;
const PREWARM_RUNNING: u8 = 2;
const PREWARM_DONE: u8 = 3;

#[derive(Clone)]
pub struct SolinasMetal {
    pub(super) device: Device,
    pub(super) queue: CommandQueue,
    /// Separate queue for zero fills and page touches so page faults do not block `queue`.
    pub(super) fill_queue: CommandQueue,
    /// Serializes `Library::get_function` across all units; concurrent Metal
    /// `newFunctionWithName:` calls can produce functions that fail pipeline
    /// validation on Apple Silicon. Released before pipeline compilation.
    libraries: Arc<Mutex<Vec<Library>>>,
    kernel_library: Arc<HashMap<String, usize>>,
    pub(super) offset: u32,
    pub(super) pipeline_cache: PipelineCache,
    specialized_pipeline_cache: SpecializedPipelineCache,
    prewarm_state: Arc<AtomicU8>,
    no_copy_buffer_cache: NoCopyBufferCacheHandle,
    touch_sink: Buffer,
    early_fold_queue: Arc<OnceLock<CommandQueue>>,
    row_fault_queue: Arc<OnceLock<CommandQueue>>,
    bytecode_pushforward_queue: Arc<OnceLock<CommandQueue>>,
    keep_alive_resources: Arc<OnceLock<(CommandQueue, Buffer, Buffer)>>,
    prefault: Arc<PrefaultResources>,
    pub(super) stage3_fold_scratch: Arc<Mutex<Option<(Buffer, Buffer)>>>,
    pub(super) pushforward_scratch: Arc<Mutex<Option<PushforwardScratch>>>,
    pub(super) lookup_plane_pool: Arc<SharedBufferPool<2>>,
    pub(super) gather_claim_bytes_pool: Arc<SharedBufferPool<1>>,
}

#[derive(Default)]
struct PrefaultResources {
    queue: OnceLock<CommandQueue>,
    sink: OnceLock<Buffer>,
}

pub(super) struct PushforwardScratch {
    pub(super) selectors: Buffer,
    pub(super) e_in: Buffer,
    pub(super) e_out: Buffer,
    pub(super) partials: Buffer,
    pub(super) output: Buffer,
}

const TOUCH_PAGES_PIPELINE: &str = "solinas_touch_pages";
const FAULT_PAGES_PIPELINE: &str = "solinas_fault_pages";
const PAGE_BYTES: u64 = 1 << 14;
const WORD_BYTES: u64 = 4;

/// Keeps the Apple GPU out of idle power states while it lives: a thread runs a
/// one-page touch kernel over its own buffers on a dedicated queue, then sleeps
/// 1 ms, until drop or the first failed allocation or dispatch.
pub(crate) struct DeviceKeepAlive {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

#[cfg(feature = "allocative")]
impl Allocative for DeviceKeepAlive {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        visitor.enter_self_sized::<Self>().exit();
    }
}

impl DeviceKeepAlive {
    pub(crate) fn start(context: &SolinasMetal) -> Option<Self> {
        let stop = Arc::new(AtomicBool::new(false));
        let (context, stopped) = (context.clone(), Arc::clone(&stop));
        // Best-effort power-state hint; real Metal errors surface on the proof's
        // command buffers via `validate_completed_command`.
        let thread = Builder::new()
            .name("metal-keep-alive".to_owned())
            .spawn(move || {
                let (queue, page, sink) =
                    if let Some(resources) = context.keep_alive_resources.get() {
                        resources
                    } else {
                        let shared = MTLResourceOptions::StorageModeShared;
                        let Ok(page) = allocate_buffer(&context.device, PAGE_BYTES, shared) else {
                            return;
                        };
                        let Ok(sink) = allocate_buffer(&context.device, 1 << 10, shared) else {
                            return;
                        };
                        let Ok(queue) = create_command_queue(&context.device) else {
                            return;
                        };
                        context
                            .keep_alive_resources
                            .get_or_init(|| (queue, page, sink))
                    };
                while !stopped.load(Ordering::Relaxed)
                    && autoreleasepool(|| {
                        context
                            .touch_pages_on(queue, page, sink, page.length())
                            .is_ok()
                    })
                {
                    std::thread::sleep(Duration::from_millis(1));
                }
            })
            .ok()?;
        Some(Self {
            stop,
            thread: Some(thread),
        })
    }
}

impl Drop for DeviceKeepAlive {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            if let Err(payload) = thread.join() {
                if !std::thread::panicking() {
                    std::panic::resume_unwind(payload);
                }
            }
        }
    }
}

impl SolinasMetal {
    #[cfg(test)]
    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    fn shared_command_queue<'a>(
        &self,
        slot: &'a OnceLock<CommandQueue>,
    ) -> Result<&'a CommandQueue, MetalError> {
        if let Some(queue) = slot.get() {
            return Ok(queue);
        }
        let queue = create_command_queue(&self.device)?;
        Ok(slot.get_or_init(|| queue))
    }

    pub(super) fn early_fold_queue(&self) -> Result<&CommandQueue, MetalError> {
        self.shared_command_queue(&self.early_fold_queue)
    }

    pub(super) fn row_fault_queue(&self) -> Result<&CommandQueue, MetalError> {
        self.shared_command_queue(&self.row_fault_queue)
    }

    pub(super) fn bytecode_pushforward_queue(&self) -> Result<&CommandQueue, MetalError> {
        self.shared_command_queue(&self.bytecode_pushforward_queue)
    }

    fn prefault_queue(&self) -> Result<&CommandQueue, MetalError> {
        self.shared_command_queue(&self.prefault.queue)
    }

    pub(crate) fn wait_for_pending_commands(&self) -> Result<(), MetalError> {
        autoreleasepool(|| {
            for queue in [&self.queue, &self.fill_queue]
                .into_iter()
                .chain(self.early_fold_queue.get())
                .chain(self.row_fault_queue.get())
                .chain(self.bytecode_pushforward_queue.get())
                .chain(self.prefault.queue.get())
            {
                let barrier = create_command_buffer(queue)?;
                barrier.commit();
                barrier.wait_until_completed();
                validate_completed_command(&barrier)?;
            }
            Ok(())
        })
    }

    pub fn for_akita() -> Result<Self, MetalError> {
        Self::new(AKITA_OFFSET_6A23801F)
    }

    pub(crate) fn device_registry_id(&self) -> u64 {
        self.device.registry_id()
    }

    pub fn new(offset: u32) -> Result<Self, MetalError> {
        Self::new_with_units(offset, library_units(offset))
    }

    fn new_with_units(offset: u32, units: Vec<LibraryUnit>) -> Result<Self, MetalError> {
        if offset == 0 {
            return Err(MetalError::InvalidOffset);
        }
        let device = Device::system_default().ok_or(MetalError::DeviceUnavailable)?;
        let compile_unit = |unit: &LibraryUnit| -> Result<Library, MetalError> {
            autoreleasepool(|| {
                device
                    .new_library_with_source(&unit.source, &CompileOptions::new())
                    .map_err(|msg| {
                        MetalError::LibraryCompilation(format!("unit `{}`: {msg}", unit.name))
                    })
            })
        };
        // Compile on dedicated scoped OS threads (never global Rayon) to avoid
        // Rayon deadlock and guarantee joins on every exit path.
        let libraries: Vec<Library> = {
            let _span =
                tracing::info_span!("MetalSolinas::library_compile", units = units.len(), offset)
                    .entered();
            let workers = std::thread::available_parallelism()
                .map_or(1, NonZeroUsize::get)
                .min(units.len().max(1));
            let next_index = AtomicUsize::new(0);
            let mut results = Vec::with_capacity(units.len());
            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        scope.spawn(|| {
                            let mut local = Vec::new();
                            while let Some(unit) = {
                                let i = next_index.fetch_add(1, Ordering::Relaxed);
                                units.get(i).map(|u| (i, u))
                            } {
                                local.push((unit.0, compile_unit(unit.1)));
                            }
                            local
                        })
                    })
                    .collect();
                for handle in handles {
                    match handle.join() {
                        Ok(local) => results.extend(local),
                        Err(payload) => std::panic::resume_unwind(payload),
                    }
                }
            });
            results.sort_by_key(|(i, _)| *i);
            results
                .into_iter()
                .map(|(_, r)| r)
                .collect::<Result<_, _>>()?
        };
        let mut kernel_library = HashMap::new();
        autoreleasepool(|| -> Result<(), MetalError> {
            for (index, library) in libraries.iter().enumerate() {
                for name in library.function_names() {
                    if let Some(prev) = kernel_library.insert(name.clone(), index) {
                        return Err(MetalError::LibraryCompilation(format!(
                            "duplicate Metal function `{name}` in units `{}` and `{}`",
                            units[prev].name, units[index].name
                        )));
                    }
                }
            }
            Ok(())
        })?;
        let queue = create_command_queue(&device)?;
        let fill_queue = create_command_queue(&device)?;
        let touch_sink = allocate_buffer(&device, 1 << 10, MTLResourceOptions::StorageModeShared)?;

        Ok(Self {
            device,
            queue,
            fill_queue,
            libraries: Arc::new(Mutex::new(libraries)),
            kernel_library: Arc::new(kernel_library),
            offset,
            pipeline_cache: Arc::default(),
            specialized_pipeline_cache: Arc::default(),
            prewarm_state: Arc::new(AtomicU8::new(PREWARM_IDLE)),
            no_copy_buffer_cache: Arc::default(),
            touch_sink,
            early_fold_queue: Arc::default(),
            row_fault_queue: Arc::default(),
            bytecode_pushforward_queue: Arc::default(),
            keep_alive_resources: Arc::default(),
            prefault: Arc::default(),
            stage3_fold_scratch: Arc::default(),
            pushforward_scratch: Arc::default(),
            lookup_plane_pool: Arc::default(),
            gather_claim_bytes_pool: Arc::default(),
        })
    }

    /// Wraps `pointer..pointer + bytes` without copying, holding `owner` as
    /// `allocate_no_copy_buffer` does. Weak cache entries deduplicate
    /// overlapping live callers without extending the buffer's lifetime.
    ///
    /// # Safety
    /// `pointer` and `bytes` must describe a page-aligned range within one
    /// allocation that `owner` keeps mapped until it drops; host access must
    /// respect the device's access to that mapping.
    pub(super) unsafe fn shared_no_copy_buffer_with_options<T: Any + Send + Sync>(
        &self,
        owner: Arc<T>,
        pointer: *mut c_void,
        bytes: u64,
        options: MTLResourceOptions,
    ) -> Result<(Arc<Buffer>, bool), MetalError> {
        self.validate_buffer_length(bytes)?;
        let address = pointer as usize;
        let mut cache = self
            .no_copy_buffer_cache
            .lock()
            .map_err(|_| MetalError::NoCopyBufferCachePoisoned)?;
        cache.retain(|(_, _, weak)| weak.strong_count() != 0);
        if let Some(buffer) = cache
            .iter()
            .find(|(p, b, _)| *p == address && *b == bytes)
            .and_then(|(_, _, weak)| weak.upgrade())
        {
            return Ok((buffer, true));
        }
        // SAFETY: the caller supplies a page-aligned range within one
        // allocation that `owner` keeps mapped, and the buffer holds `owner`
        // until Metal frees it.
        let buffer = Arc::new(unsafe {
            allocate_no_copy_buffer(&self.device, pointer, bytes, options, Some(owner))?
        });
        cache.push((address, bytes, Arc::downgrade(&buffer)));
        Ok((buffer, false))
    }

    pub(crate) fn validate_additional_working_set(
        &self,
        additional: u64,
    ) -> Result<(), MetalError> {
        super::validate_working_set(
            self.device.current_allocated_size(),
            additional,
            self.device.recommended_max_working_set_size(),
        )
    }

    pub(crate) fn is_prewarming(&self) -> bool {
        matches!(
            self.prewarm_state.load(Ordering::Acquire),
            PREWARM_DEFERRED | PREWARM_RUNNING
        )
    }

    pub(crate) fn defer_background_prewarm(&self) {
        let _ = self.prewarm_state.compare_exchange(
            PREWARM_IDLE,
            PREWARM_DEFERRED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    fn run_background_prewarm(&self) {
        let pipelines = self.prewarm_pipelines();
        if let Err(error) = self.prewarm_registers_read_write_pipelines() {
            tracing::warn!(%error, "Metal registers read-write pipeline prewarm failed");
        }
        tracing::debug!(pipelines, "prewarmed Metal pipelines in background");
        self.prewarm_state.store(PREWARM_DONE, Ordering::Release);
    }

    pub(crate) fn prewarm_pipelines_in_background(self: &Arc<Self>) {
        loop {
            let state = self.prewarm_state.load(Ordering::Acquire);
            if !matches!(state, PREWARM_IDLE | PREWARM_DEFERRED) {
                return;
            }
            if self
                .prewarm_state
                .compare_exchange(state, PREWARM_RUNNING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        let context = Arc::clone(self);
        let spawned = Builder::new()
            .name("metal-pipeline-prewarm".to_owned())
            .spawn(move || {
                // SAFETY: lowers only this background thread's own scheduling class.
                let _ = unsafe { libc::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
                let pool = ThreadPoolBuilder::new()
                    .num_threads(4)
                    .thread_name(|i| format!("metal-prewarm-{i}"))
                    .start_handler(|_| {
                        // SAFETY: lowers only this pool thread's own scheduling class.
                        let _ =
                            unsafe { libc::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0) };
                    })
                    .build();
                match pool {
                    Ok(pool) => pool.install(|| context.run_background_prewarm()),
                    Err(_) => context.run_background_prewarm(),
                }
            });
        if let Ok(worker) = spawned {
            crate::mem::track_background_thread(Ok(worker));
        } else {
            self.run_background_prewarm();
        }
    }

    pub(crate) fn touch_pages(&self, buffer: &Buffer) -> Result<(), MetalError> {
        self.touch_pages_prefix(buffer, buffer.length())
    }

    pub(crate) fn touch_pages_prefix(
        &self,
        buffer: &Buffer,
        logical_bytes: u64,
    ) -> Result<(), MetalError> {
        self.touch_pages_on(&self.fill_queue, buffer, &self.touch_sink, logical_bytes)
    }

    fn touch_pages_on(
        &self,
        queue: &CommandQueue,
        buffer: &Buffer,
        sink: &Buffer,
        logical_bytes: u64,
    ) -> Result<(), MetalError> {
        let Some(pages) = Self::page_count(buffer, 0, logical_bytes)? else {
            return Ok(());
        };
        let pipeline = self.compile_named_pipeline(TOUCH_PAGES_PIPELINE)?;
        let cb = create_command_buffer(queue)?;
        let encoder = &create_compute_encoder(&cb)?;
        Self::encode_page_pass(encoder, &pipeline, buffer, 0, Some(sink), pages);
        encoder.end_encoding();
        let cb = commit_command_buffer(queue, cb);
        cb.wait_until_completed();
        validate_completed_command(&cb)
    }

    pub(crate) fn touch_pages_prefix_private(
        &self,
        buffer: &Buffer,
        logical_bytes: u64,
    ) -> Result<(), MetalError> {
        if Self::page_count(buffer, 0, logical_bytes)?.is_none() {
            return Ok(());
        }
        let sink = allocate_buffer(
            &self.device,
            1 << 10,
            MTLResourceOptions::StorageModePrivate,
        )?;
        autoreleasepool(|| {
            self.submit_page_passes(
                self.row_fault_queue()?,
                Some(&sink),
                &[(buffer, 0, logical_bytes)],
            )?
            .wait_and_validate()
        })
    }

    pub(super) fn begin_touch_pages_pair_on_fill_queue(
        &self,
        buf_a: &Buffer,
        bytes_a: u64,
        buf_b: &Buffer,
        bytes_b: u64,
    ) -> Result<PendingFill, MetalError> {
        self.submit_page_passes(
            &self.fill_queue,
            Some(&self.touch_sink),
            &[(buf_a, 0, bytes_a), (buf_b, 0, bytes_b)],
        )
    }

    pub(super) fn begin_touch_pages_pair_on_prefault_queue(
        &self,
        buf_a: &Buffer,
        bytes_a: u64,
        buf_b: &Buffer,
        bytes_b: u64,
    ) -> Result<PendingFill, MetalError> {
        let sink = if let Some(sink) = self.prefault.sink.get() {
            sink
        } else {
            let sink = allocate_buffer(
                &self.device,
                1 << 10,
                MTLResourceOptions::StorageModePrivate,
            )?;
            self.prefault.sink.get_or_init(|| sink)
        };
        self.submit_page_passes(
            self.prefault_queue()?,
            Some(sink),
            &[(buf_a, 0, bytes_a), (buf_b, 0, bytes_b)],
        )
    }

    pub(super) fn begin_fault_pages_pair_on_fill_queue(
        &self,
        buf_a: &Buffer,
        bytes_a: u64,
        buf_b: &Buffer,
        bytes_b: u64,
    ) -> Result<PendingFill, MetalError> {
        self.submit_page_passes(
            &self.fill_queue,
            None,
            &[(buf_a, 0, bytes_a), (buf_b, 0, bytes_b)],
        )
    }

    pub(super) fn begin_fault_pages_pair_on_prefault_queue(
        &self,
        buf_a: &Buffer,
        bytes_a: u64,
        buf_b: &Buffer,
        bytes_b: u64,
    ) -> Result<PendingFill, MetalError> {
        self.submit_page_passes(
            self.prefault_queue()?,
            None,
            &[(buf_a, 0, bytes_a), (buf_b, 0, bytes_b)],
        )
    }

    pub(crate) fn fault_pages_ranges(
        &self,
        buffer: &Buffer,
        ranges: &[(u64, u64)],
    ) -> Result<(), MetalError> {
        let entries: Vec<_> = ranges
            .iter()
            .map(|&(off, bytes)| (buffer, off, bytes))
            .collect();
        self.submit_page_passes(self.row_fault_queue()?, None, &entries)?
            .wait_and_validate()
    }

    fn page_count(buffer: &Buffer, offset: u64, bytes: u64) -> Result<Option<u32>, MetalError> {
        let len = buffer.length();
        if offset >= len || bytes < WORD_BYTES || !offset.is_multiple_of(WORD_BYTES) {
            return Ok(None);
        }
        let limit = bytes.min(len - offset);
        if limit < WORD_BYTES {
            return Ok(None);
        }
        let pages = ((limit - WORD_BYTES) / PAGE_BYTES) + 1;
        Ok(Some(
            u32::try_from(pages).map_err(|_| MetalError::InputTooLong(pages as usize))?,
        ))
    }

    fn submit_page_passes(
        &self,
        queue: &CommandQueue,
        sink: Option<&Buffer>,
        entries: &[(&Buffer, u64, u64)],
    ) -> Result<PendingFill, MetalError> {
        let mut work = Vec::with_capacity(entries.len());
        for &(buffer, offset, bytes) in entries {
            if let Some(pages) = Self::page_count(buffer, offset, bytes)? {
                work.push((buffer, offset, pages));
            }
        }
        if work.is_empty() {
            return Ok(PendingFill::none());
        }
        let pipeline = self.compile_named_pipeline(if sink.is_some() {
            TOUCH_PAGES_PIPELINE
        } else {
            FAULT_PAGES_PIPELINE
        })?;
        let command_buffer = autoreleasepool(|| {
            let cb = create_command_buffer(queue)?;
            let encoder = &create_compute_encoder(&cb)?;
            for (buffer, offset, pages) in work {
                Self::encode_page_pass(encoder, &pipeline, buffer, offset, sink, pages);
            }
            encoder.end_encoding();
            Ok::<_, MetalError>(commit_command_buffer(queue, cb))
        })?;
        Ok(PendingFill::new(command_buffer))
    }

    fn encode_page_pass(
        encoder: &ComputeCommandEncoderRef,
        pipeline: &ComputePipelineState,
        buffer: &Buffer,
        offset: u64,
        sink: Option<&Buffer>,
        pages: u32,
    ) {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct Params {
            pages: u32,
            page_words: u32,
        }
        let params = Params {
            pages,
            page_words: (PAGE_BYTES / WORD_BYTES) as u32,
        };
        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(buffer), offset);
        let params_slot = if let Some(sink) = sink {
            encoder.set_buffer(1, Some(sink), 0);
            2
        } else {
            1
        };
        set_inline_bytes(encoder, params_slot, &params);
        encoder.dispatch_thread_groups(
            MTLSize::new(u64::from(pages).div_ceil(256).max(1), 1, 1),
            MTLSize::new(256, 1, 1),
        );
    }

    pub(crate) fn touch_pages_batch_private(&self, buffers: &[Buffer]) -> Result<(), MetalError> {
        let refs: Vec<&Buffer> = buffers.iter().collect();
        let Some(cb) = self.fill_and_touch_private_async(&[], &refs)? else {
            return Ok(());
        };
        cb.wait_until_completed();
        validate_completed_command(&cb)
    }

    pub(crate) fn fill_and_touch_private_async(
        &self,
        zero_buffers: &[&Buffer],
        touch_buffers: &[&Buffer],
    ) -> Result<Option<CommandBuffer>, MetalError> {
        let mut work = Vec::with_capacity(touch_buffers.len());
        for &buffer in touch_buffers {
            if let Some(pages) = Self::page_count(buffer, 0, buffer.length())? {
                work.push((buffer, pages));
            }
        }
        if zero_buffers.is_empty() && work.is_empty() {
            return Ok(None);
        }
        let pipeline = (!work.is_empty())
            .then(|| self.compile_named_pipeline(TOUCH_PAGES_PIPELINE))
            .transpose()?;
        let sink = (!work.is_empty())
            .then(|| {
                allocate_buffer(
                    &self.device,
                    1 << 10,
                    MTLResourceOptions::StorageModePrivate,
                )
            })
            .transpose()?;
        let cb = autoreleasepool(|| {
            let queue = create_command_queue(&self.device)?;
            let cb = create_command_buffer(&queue)?;
            if !zero_buffers.is_empty() {
                let blit = &create_blit_encoder(&cb)?;
                for &output in zero_buffers {
                    blit.fill_buffer(output, NSRange::new(0, output.length()), 0);
                }
                blit.end_encoding();
            }
            if let (Some(pipeline), Some(sink)) = (pipeline.as_ref(), sink.as_ref()) {
                let compute = &create_compute_encoder(&cb)?;
                for (buffer, pages) in work {
                    Self::encode_page_pass(compute, pipeline, buffer, 0, Some(sink), pages);
                }
                compute.end_encoding();
            }
            Ok::<_, MetalError>(commit_command_buffer(&queue, cb))
        })?;
        Ok(Some(cb))
    }

    pub(crate) fn prewarm_touch_pages(&self) -> Result<(), MetalError> {
        if self.is_prewarming() {
            return Ok(());
        }
        let _ = self.compile_named_pipeline(TOUCH_PAGES_PIPELINE)?;
        self.compile_named_pipeline(FAULT_PAGES_PIPELINE)
            .map(|_| ())
    }

    fn get_library_function(
        &self,
        name: &str,
        constants: Option<FunctionConstantValues>,
    ) -> Result<Function, String> {
        let Some(&library_index) = self.kernel_library.get(name) else {
            return Err("not present in any compiled Solinas library unit".to_owned());
        };
        let libraries = self
            .libraries
            .lock()
            .map_err(|_| "Metal library lock poisoned".to_owned())?;
        libraries[library_index].get_function(name, constants)
    }

    fn lookup_function(
        &self,
        name: &'static str,
        constants: Option<FunctionConstantValues>,
    ) -> Result<Function, MetalError> {
        self.get_library_function(name, constants)
            .map_err(|message| MetalError::FunctionLookup { name, message })
    }

    pub(super) fn compile_named_pipeline(
        &self,
        name: &'static str,
    ) -> Result<ComputePipelineState, MetalError> {
        if let Some(pipeline) = self
            .pipeline_cache
            .lock()
            .map_err(|_| MetalError::PipelineCachePoisoned)?
            .get(name)
            .cloned()
        {
            return Ok(pipeline);
        }
        let function = self.lookup_function(name, None)?;
        let pipeline = create_compute_pipeline(&self.device, &function)
            .map_err(|message| MetalError::PipelineCompilation { name, message })?;
        Ok(self
            .pipeline_cache
            .lock()
            .map_err(|_| MetalError::PipelineCachePoisoned)?
            .entry(name.to_owned())
            .or_insert(pipeline)
            .clone())
    }

    fn prewarm_unspecialized_pipeline(&self, name: &str) -> bool {
        autoreleasepool(|| {
            if self
                .pipeline_cache
                .lock()
                .is_ok_and(|c| c.contains_key(name))
            {
                return true;
            }
            let Ok(function) = self.get_library_function(name, None) else {
                return false;
            };
            if function.function_type() != MTLFunctionType::Kernel
                || takes_function_constants(&function)
            {
                return false;
            }
            let Ok(pipeline) = create_compute_pipeline(&self.device, &function) else {
                return false;
            };
            self.pipeline_cache.lock().is_ok_and(|mut c| {
                let _ = c.entry(name.to_owned()).or_insert(pipeline);
                true
            })
        })
    }

    pub(super) fn compile_specialized_pipeline(
        &self,
        name: &'static str,
        constants: &[(u64, PipelineConstant)],
    ) -> Result<ComputePipelineState, MetalError> {
        let key = (name, constants.to_vec());
        if let Some(pipeline) = self
            .specialized_pipeline_cache
            .lock()
            .map_err(|_| MetalError::PipelineCachePoisoned)?
            .get(&key)
            .cloned()
        {
            return Ok(pipeline);
        }
        let function =
            self.lookup_function(name, Some(make_function_constant_values(constants)))?;
        let pipeline = create_compute_pipeline(&self.device, &function)
            .map_err(|message| MetalError::PipelineCompilation { name, message })?;
        Ok(self
            .specialized_pipeline_cache
            .lock()
            .map_err(|_| MetalError::PipelineCachePoisoned)?
            .entry(key)
            .or_insert(pipeline)
            .clone())
    }

    pub fn prewarm_pipelines(&self) -> usize {
        let names: Vec<&str> = self.kernel_library.keys().map(String::as_str).collect();
        let specs = prewarm::manifest();
        // Best-effort prewarm: compilation errors surface on first dispatch.
        let specialized = |(name, constants): &(&'static str, Vec<(u64, PipelineConstant)>)| {
            self.compile_specialized_pipeline(name, constants).is_ok()
        };
        #[cfg(feature = "parallel")]
        let (a, b) = rayon::join(
            || {
                names
                    .par_iter()
                    .filter(|n| self.prewarm_unspecialized_pipeline(n))
                    .count()
            },
            || specs.par_iter().filter(|e| specialized(e)).count(),
        );
        #[cfg(not(feature = "parallel"))]
        let (a, b) = (
            names
                .iter()
                .filter(|n| self.prewarm_unspecialized_pipeline(n))
                .count(),
            specs.iter().filter(|e| specialized(e)).count(),
        );
        a + b
    }

    pub(super) fn validate_inputs_serial(
        &self,
        side: &'static str,
        values: &[Fp128],
    ) -> Result<(), MetalError> {
        if let Some((index, _)) = values
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_canonical(self.offset))
        {
            return Err(MetalError::NonCanonicalInput {
                side,
                index,
                offset: self.offset,
            });
        }
        Ok(())
    }

    pub(super) fn validate_inputs(
        &self,
        side: &'static str,
        values: &[Fp128],
    ) -> Result<(), MetalError> {
        if values.len() < (1 << 17) {
            return self.validate_inputs_serial(side, values);
        }
        #[cfg(feature = "parallel")]
        let invalid = values
            .par_iter()
            .enumerate()
            .find_first(|(_, v)| !v.is_canonical(self.offset));
        #[cfg(not(feature = "parallel"))]
        let invalid = values
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_canonical(self.offset));
        if let Some((index, _)) = invalid {
            return Err(MetalError::NonCanonicalInput {
                side,
                index,
                offset: self.offset,
            });
        }
        Ok(())
    }

    pub(super) fn limits(pipeline: &ComputePipelineState) -> PipelineLimits {
        PipelineLimits {
            thread_execution_width: pipeline.thread_execution_width() as usize,
            max_total_threads_per_threadgroup: pipeline.max_total_threads_per_threadgroup()
                as usize,
            static_threadgroup_memory_length: pipeline.static_threadgroup_memory_length(),
        }
    }

    pub(super) fn resolve_threadgroup_width(
        requested: Option<usize>,
        limits: PipelineLimits,
    ) -> Result<usize, MetalError> {
        let ew = limits.thread_execution_width;
        let max = limits.max_total_threads_per_threadgroup;
        let width = requested.unwrap_or((ew * 8).min(max));
        if width == 0 || width > max || !width.is_multiple_of(ew) {
            return Err(MetalError::InvalidThreadgroupWidth {
                requested: width,
                execution_width: ew,
                maximum: max,
            });
        }
        Ok(width)
    }

    pub(super) fn validate_buffer_length(&self, requested: u64) -> Result<(), MetalError> {
        let maximum = self.device.max_buffer_length();
        if requested > maximum {
            return Err(MetalError::BufferTooLong { requested, maximum });
        }
        Ok(())
    }
}

pub(crate) fn validate_working_set(
    current: u64,
    additional: u64,
    maximum: u64,
) -> Result<(), MetalError> {
    if current
        .checked_add(additional)
        .is_none_or(|total| total > maximum)
    {
        return Err(MetalError::WorkingSetTooLarge {
            current,
            additional,
            maximum,
        });
    }
    Ok(())
}

fn make_function_constant_values(constants: &[(u64, PipelineConstant)]) -> FunctionConstantValues {
    let values = FunctionConstantValues::new();
    for &(index, constant) in constants {
        match constant {
            PipelineConstant::Bool(v) => values.set_constant_value_at_index(
                std::ptr::from_ref(&v).cast::<c_void>(),
                MTLDataType::Bool,
                index,
            ),
            PipelineConstant::UInt(v) => values.set_constant_value_at_index(
                std::ptr::from_ref(&v).cast::<c_void>(),
                MTLDataType::UInt,
                index,
            ),
        }
    }
    values
}

/// Metal aborts if an unspecialized pipeline is built from a function that
/// takes function constants; treat nil/unreadable dictionaries as needing specialization.
fn takes_function_constants(function: &FunctionRef) -> bool {
    let constants = function.function_constants_dictionary();
    if constants.is_null() {
        return true;
    }
    // SAFETY: `functionConstantsDictionary` returns an NSDictionary owned by the live function.
    unsafe { (*constants).send_message::<(), usize>(Sel::register("count"), ()) }
        .map_or(true, |count| count != 0)
}

/// # Safety
/// The selector and arguments must call an MTLDevice constructor that returns
/// either nil or a retained MTLBuffer. Borrowed byte ranges must satisfy that
/// constructor's extent, alignment, and lifetime requirements.
unsafe fn send_buffer_allocation<A: MessageArguments>(
    device: &DeviceRef,
    selector: Sel,
    args: A,
    requested: u64,
) -> Result<Buffer, MetalError> {
    // SAFETY: the caller guarantees the selector's ABI and argument contract.
    let raw: *mut Object = unsafe { device.send_message(selector, args) }
        .map_err(|error| MetalError::BufferAllocationMessage(error.to_string()))?;
    // SAFETY: the constructor returns only a retained MTLBuffer or nil.
    unsafe { own_allocated_buffer(raw, requested) }
}

/// # Safety
/// A non-null pointer transfers one retained reference to an MTLBuffer.
unsafe fn own_allocated_buffer(raw: *mut Object, requested: u64) -> Result<Buffer, MetalError> {
    let raw = NonNull::new(raw).ok_or(MetalError::BufferAllocationRefused { requested })?;
    // SAFETY: the null case was rejected; the caller transfers the owned reference.
    Ok(unsafe { Buffer::from_ptr(raw.as_ptr().cast()) })
}

pub(in crate::metal) fn allocate_buffer(
    device: &DeviceRef,
    bytes: u64,
    options: MTLResourceOptions,
) -> Result<Buffer, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("newBufferWithLength:options:"));
    // SAFETY: the constructor takes a byte length and resource options and owns the result.
    unsafe { send_buffer_allocation(device, selector, (bytes, options.bits()), bytes) }
}

pub(super) fn buffer_from_slice<T>(device: &DeviceRef, values: &[T]) -> Result<Buffer, MetalError> {
    debug_assert!(!values.is_empty());
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("newBufferWithBytes:length:options:"));
    let bytes = size_of_val(values) as u64;
    let options = MTLResourceOptions::StorageModeShared.bits();
    // SAFETY: the constructor copies the slice's bytes synchronously and owns the result.
    unsafe {
        send_buffer_allocation(
            device,
            selector,
            (values.as_ptr().cast::<c_void>(), bytes, options),
            bytes,
        )
    }
}

/// Wraps `pointer..pointer + bytes` without copying. Metal releases `owner`
/// only when it frees the buffer; command buffers from `create_command_buffer`
/// keep the buffer, and so `owner`, alive while they exist, at least until
/// they complete.
///
/// # Safety
/// The page-aligned range must belong to one allocation, standing in for
/// Metal's single-VM-region rule, and remain mapped and obey Metal's aliasing
/// rules for as long as any buffer reference, including an in-flight command,
/// uses it. An `owner` that keeps the range mapped until it drops discharges
/// the lifetime part.
pub(super) unsafe fn allocate_no_copy_buffer(
    device: &DeviceRef,
    pointer: *mut c_void,
    bytes: u64,
    options: MTLResourceOptions,
    owner: Option<Arc<dyn Any + Send + Sync>>,
) -> Result<Buffer, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR
        .get_or_init(|| Sel::register("newBufferWithBytesNoCopy:length:options:deallocator:"));
    let deallocator = owner.map(|owner| {
        ConcreteBlock::new(move |_: *mut c_void, _: u64| {
            let _ = &owner;
        })
        .copy()
    });
    // SAFETY: the caller owns the mapped range. Metal copies `deallocator`
    // and releases it, dropping `owner`, after it frees the buffer, possibly
    // on another thread, which `owner: Send + Sync` allows.
    unsafe {
        send_buffer_allocation(
            device,
            selector,
            (pointer, bytes, options.bits(), deallocator.as_deref()),
            bytes,
        )
    }
}

/// # Safety
/// The selector must take the supplied arguments and return an Objective-C
/// object pointer or nil. Ownership follows the selector's convention.
unsafe fn send_metal_object<A: MessageArguments>(
    receiver: &impl Message,
    selector: Sel,
    args: A,
) -> Result<NonNull<Object>, MetalError> {
    // SAFETY: the caller guarantees the message ABI and argument contract.
    let raw: *mut Object = unsafe { receiver.send_message(selector, args) }.map_err(|error| {
        MetalError::MetalObjectMessage {
            selector: selector.name().to_owned(),
            message: error.to_string(),
        }
    })?;
    NonNull::new(raw).ok_or_else(|| MetalError::NilMetalObject {
        selector: selector.name().to_owned(),
    })
}

/// The returned handle is the object's only reference outside Metal: the
/// autoreleased one drains here, because on a thread without a pool it would
/// keep a command buffer, the no-copy buffers it binds and their owners alive
/// until the thread exits.
///
/// # Safety
/// The message must satisfy `send_metal_object` and return a valid +0 object
/// of type `T` or nil.
unsafe fn retain_command_object<T: ForeignType, A: MessageArguments>(
    receiver: &impl Message,
    selector: Sel,
    args: A,
) -> Result<T, MetalError>
where
    T::Ref: ToOwned<Owned = T>,
{
    autoreleasepool(|| {
        // SAFETY: the caller guarantees the message ABI and the result's type.
        let raw = unsafe { send_metal_object(receiver, selector, args)? };
        // SAFETY: the checked pointer is live; retain it before the pool drains.
        Ok(unsafe { T::Ref::from_ptr(raw.as_ptr().cast()) }.to_owned())
    })
}

pub(super) fn create_command_queue(device: &DeviceRef) -> Result<CommandQueue, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("newCommandQueue"));
    // SAFETY: newCommandQueue takes no arguments and transfers a retained queue or nil.
    let raw = unsafe { send_metal_object(device, selector, ())? };
    // SAFETY: the non-null result transfers ownership to CommandQueue.
    Ok(unsafe { CommandQueue::from_ptr(raw.as_ptr().cast()) })
}

pub(super) fn create_command_buffer(queue: &CommandQueueRef) -> Result<CommandBuffer, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("commandBuffer"));
    // SAFETY: commandBuffer takes no arguments and returns an autoreleased command buffer or nil.
    unsafe { retain_command_object(queue, selector, ()) }
}

pub(super) fn create_compute_encoder(
    command: &CommandBufferRef,
) -> Result<ComputeCommandEncoder, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("computeCommandEncoder"));
    // SAFETY: the selector takes no arguments and returns an autoreleased compute encoder or nil.
    unsafe { retain_command_object(command, selector, ()) }
}

pub(super) fn create_compute_encoder_with_dispatch_type(
    command: &CommandBufferRef,
    dispatch: MTLDispatchType,
) -> Result<ComputeCommandEncoder, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector =
        *SELECTOR.get_or_init(|| Sel::register("computeCommandEncoderWithDispatchType:"));
    // SAFETY: the selector takes an NSUInteger dispatch type and returns an autoreleased compute encoder or nil.
    unsafe { retain_command_object(command, selector, (dispatch as u64,)) }
}

pub(super) fn create_compute_encoder_with_descriptor(
    command: &CommandBufferRef,
    descriptor: &ComputePassDescriptorRef,
) -> Result<ComputeCommandEncoder, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("computeCommandEncoderWithDescriptor:"));
    // SAFETY: the selector takes a live descriptor and returns an autoreleased compute encoder or nil.
    unsafe { retain_command_object(command, selector, (descriptor.as_ptr().cast::<Object>(),)) }
}

pub(super) fn create_blit_encoder(
    command: &CommandBufferRef,
) -> Result<BlitCommandEncoder, MetalError> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("blitCommandEncoder"));
    // SAFETY: the selector takes no arguments and returns an autoreleased blit encoder or nil.
    unsafe { retain_command_object(command, selector, ()) }
}

/// # Safety
/// The selector must take the supplied Objective-C object and an NSError
/// out-parameter and transfer a retained object of type `T` or nil.
unsafe fn create_device_object<T: ForeignType>(
    device: &DeviceRef,
    selector: Sel,
    argument: *mut Object,
) -> Result<T, String> {
    let mut error = std::ptr::null_mut::<Object>();
    // SAFETY: the caller guarantees the selector and object type; the NSError slot lives through the call.
    let result = unsafe { send_metal_object(device, selector, (argument, &raw mut error)) };
    let raw = result.map_err(|failure| {
        NonNull::new(error)
            .and_then(|error| {
                // SAFETY: the selector wrote a live NSError in the current autorelease pool.
                unsafe { describe_creation_error(error) }
            })
            .unwrap_or_else(|| failure.to_string())
    })?;
    // SAFETY: the validated constructor transfers the non-null retained object to T.
    Ok(unsafe { T::from_ptr(raw.as_ptr().cast()) })
}

/// # Safety
/// `error` must be a live NSError in the current autorelease pool.
unsafe fn describe_creation_error(error: NonNull<Object>) -> Option<String> {
    // SAFETY: localizedDescription returns an NSString or nil without taking arguments.
    let description: *mut Object = unsafe {
        error
            .as_ref()
            .send_message(Sel::register("localizedDescription"), ())
    }
    .ok()?;
    let description = NonNull::new(description)?;
    // SAFETY: the live NSString returns a borrowed UTF-8 C string or null.
    let message: *const c_char = unsafe {
        description
            .as_ref()
            .send_message(Sel::register("UTF8String"), ())
    }
    .ok()?;
    if message.is_null() {
        return None;
    }
    // SAFETY: the string remains live through the copy and its bytes are NUL terminated.
    Some(
        unsafe { CStr::from_ptr(message) }
            .to_string_lossy()
            .into_owned(),
    )
}

fn create_compute_pipeline(
    device: &DeviceRef,
    function: &FunctionRef,
) -> Result<ComputePipelineState, String> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector =
        *SELECTOR.get_or_init(|| Sel::register("newComputePipelineStateWithFunction:error:"));
    // SAFETY: the selector takes a live MTLFunction and returns a retained compute pipeline or nil.
    unsafe { create_device_object(device, selector, function.as_ptr().cast()) }
}

#[cfg(test)]
fn create_binary_archive(
    device: &DeviceRef,
    descriptor: &BinaryArchiveDescriptorRef,
) -> Result<BinaryArchive, String> {
    static SELECTOR: OnceLock<Sel> = OnceLock::new();
    let selector = *SELECTOR.get_or_init(|| Sel::register("newBinaryArchiveWithDescriptor:error:"));
    // SAFETY: the selector takes a live archive descriptor and returns a retained binary archive or nil.
    unsafe { create_device_object(device, selector, descriptor.as_ptr().cast()) }
}

pub(super) fn validate_completed_command(
    command_buffer: &CommandBufferRef,
) -> Result<(), MetalError> {
    #[cfg(test)]
    if fault_injection::take_injected_failure(command_buffer) {
        return Err(MetalError::CommandFailed(MTLCommandBufferStatus::Error));
    }
    let status = command_buffer.status();
    if status != MTLCommandBufferStatus::Completed {
        return Err(MetalError::CommandFailed(status));
    }
    Ok(())
}

#[inline]
pub(super) fn commit_command_buffer(
    queue: &CommandQueue,
    command_buffer: CommandBuffer,
) -> CommandBuffer {
    #[cfg(test)]
    {
        fault_injection::commit_or_inject(queue, command_buffer)
    }
    #[cfg(not(test))]
    {
        let _ = queue;
        command_buffer.commit();
        command_buffer
    }
}

/// In-flight command buffer drained on drop so backing storage is never released
/// while the GPU is still active. It must drop before the backing storage does.
#[derive(Default)]
pub(super) struct PendingFill(Option<CommandBuffer>);

impl PendingFill {
    pub(super) fn new(command_buffer: CommandBuffer) -> Self {
        Self(Some(command_buffer))
    }

    pub(super) const fn none() -> Self {
        Self(None)
    }

    pub(super) const fn is_some(&self) -> bool {
        self.0.is_some()
    }

    pub(super) fn wait(mut self) -> Option<CommandBuffer> {
        let cb = self.0.take()?;
        cb.wait_until_completed();
        Some(cb)
    }

    pub(super) fn wait_and_validate(&mut self) -> Result<(), MetalError> {
        if let Some(fill) = self.0.take() {
            fill.wait_until_completed();
            validate_completed_command(&fill)?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn command_buffer_clone(&self) -> Option<CommandBuffer> {
        self.0.clone()
    }
}

impl Drop for PendingFill {
    fn drop(&mut self) {
        if let Some(fill) = self.0.take() {
            fill.wait_until_completed();
            #[cfg(test)]
            fault_injection::record_drained_on_drop(&fill);
        }
    }
}

pub(super) struct InFlightCommands<T>(VecDeque<(CommandBuffer, T)>);

impl<T> InFlightCommands<T> {
    pub(super) fn new() -> Self {
        Self(VecDeque::new())
    }
    pub(super) fn len(&self) -> usize {
        self.0.len()
    }
    pub(super) fn push(&mut self, command_buffer: CommandBuffer, payload: T) {
        self.0.push_back((command_buffer, payload));
    }
    pub(super) fn pop(&mut self) -> Option<(CommandBuffer, T)> {
        self.0.pop_front()
    }
}

impl<T> Drop for InFlightCommands<T> {
    fn drop(&mut self) {
        while let Some((cb, _)) = self.0.pop_front() {
            cb.wait_until_completed();
            #[cfg(test)]
            fault_injection::record_drained_on_drop(&cb);
        }
    }
}

#[cfg(test)]
pub(crate) mod fault_injection {
    #![expect(
        clippy::expect_used,
        reason = "fault injection requires its Metal fixture objects"
    )]

    use std::collections::HashMap;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, LazyLock, Mutex};

    use metal::foreign_types::{ForeignType, ForeignTypeRef};
    use metal::{CommandBuffer, CommandBufferRef, CommandQueue};

    use super::{create_command_buffer, SolinasMetal};

    struct QueueFaultState {
        fail_at: AtomicUsize,
        committed: AtomicUsize,
        injected: AtomicUsize,
        drained_on_drop: AtomicUsize,
    }

    static RULES: LazyLock<Mutex<HashMap<usize, Arc<QueueFaultState>>>> =
        LazyLock::new(Mutex::default);
    static FAILED: LazyLock<Mutex<HashMap<usize, Arc<QueueFaultState>>>> =
        LazyLock::new(Mutex::default);
    static CMDS: LazyLock<Mutex<HashMap<usize, Arc<QueueFaultState>>>> =
        LazyLock::new(Mutex::default);

    pub(crate) struct FailNextCommitGuard {
        _queues: [CommandQueue; 5],
        keys: [usize; 5],
        state: Arc<QueueFaultState>,
    }

    impl FailNextCommitGuard {
        fn register(context: &SolinasMetal, fail_at: usize) -> Self {
            let queues = [
                context.queue.clone(),
                context.fill_queue.clone(),
                context
                    .early_fold_queue()
                    .expect("early fold queue")
                    .clone(),
                context.row_fault_queue().expect("row fault queue").clone(),
                context.prefault_queue().expect("prefault queue").clone(),
            ];
            let keys = queues.each_ref().map(|q| q.as_ptr() as usize);
            let state = Arc::new(QueueFaultState {
                fail_at: AtomicUsize::new(fail_at),
                committed: AtomicUsize::new(0),
                injected: AtomicUsize::new(0),
                drained_on_drop: AtomicUsize::new(0),
            });
            let mut rules = RULES.lock().unwrap_or_else(|p| p.into_inner());
            for key in keys {
                assert!(
                    rules.insert(key, Arc::clone(&state)).is_none(),
                    "nested FailNextCommitGuard on same SolinasMetal"
                );
            }
            Self {
                _queues: queues,
                keys,
                state,
            }
        }

        pub(crate) fn fail_at(context: &SolinasMetal, nth: usize) -> Self {
            assert!(nth >= 1, "countdown is 1-based");
            Self::register(context, nth)
        }
        pub(crate) fn fail_all(context: &SolinasMetal) -> Self {
            Self::register(context, usize::MAX)
        }
        pub(crate) fn observe(context: &SolinasMetal) -> Self {
            Self::register(context, 0)
        }
        pub(crate) fn committed_count(&self) -> usize {
            self.state.committed.load(Ordering::Acquire)
        }
        pub(crate) fn injected_count(&self) -> usize {
            self.state.injected.load(Ordering::Acquire)
        }
        pub(crate) fn drained_on_drop(&self) -> usize {
            self.state.drained_on_drop.load(Ordering::Acquire)
        }
    }

    impl Drop for FailNextCommitGuard {
        fn drop(&mut self) {
            if let Ok(mut rules) = RULES.lock() {
                for key in self.keys {
                    let _ = rules.remove(&key);
                }
            }
            for map in [&*FAILED, &*CMDS] {
                if let Ok(mut m) = map.lock() {
                    m.retain(|_, s| !Arc::ptr_eq(s, &self.state));
                }
            }
        }
    }

    pub(crate) fn record_drained_on_drop(cb: &CommandBufferRef) {
        if let Some(state) = CMDS
            .lock()
            .ok()
            .and_then(|mut m| m.remove(&(cb.as_ptr() as usize)))
        {
            let _ = state.drained_on_drop.fetch_add(1, Ordering::AcqRel);
        }
    }

    pub(crate) fn commit_or_inject(queue: &CommandQueue, cb: CommandBuffer) -> CommandBuffer {
        let Some(state) = RULES
            .lock()
            .ok()
            .and_then(|r| r.get(&(queue.as_ptr() as usize)).cloned())
        else {
            cb.commit();
            return cb;
        };
        let _ = state.committed.fetch_add(1, Ordering::AcqRel);
        let should_fail = state
            .fail_at
            .try_update(Ordering::AcqRel, Ordering::Acquire, |c| {
                if c == usize::MAX {
                    Some(c)
                } else {
                    c.checked_sub(1)
                }
            })
            .is_ok_and(|prev| prev == 1 || prev == usize::MAX);
        if should_fail {
            let _ = state.injected.fetch_add(1, Ordering::AcqRel);
            let empty = create_command_buffer(queue).expect("substitute fault command");
            let ptr = empty.as_ptr() as usize;
            if let Ok(mut f) = FAILED.lock() {
                let _ = f.insert(ptr, Arc::clone(&state));
            }
            if let Ok(mut c) = CMDS.lock() {
                let _ = c.insert(ptr, state);
            }
            empty.commit();
            return empty;
        }
        if let Ok(mut c) = CMDS.lock() {
            let _ = c.insert(cb.as_ptr() as usize, state);
        }
        cb.commit();
        cb
    }

    pub(crate) fn take_injected_failure(cb: &CommandBufferRef) -> bool {
        let ptr = cb.as_ptr() as usize;
        if let Ok(mut c) = CMDS.lock() {
            let _ = c.remove(&ptr);
        }
        FAILED.lock().is_ok_and(|mut m| m.remove(&ptr).is_some())
    }
}

#[derive(Clone)]
pub(crate) struct SpareBuffer {
    buffer: Buffer,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl SpareBuffer {
    pub(crate) fn new(buffer: Buffer, owner: Option<Arc<dyn Any + Send + Sync>>) -> Self {
        Self { buffer, owner }
    }
    pub(crate) fn unowned(buffer: Buffer) -> Self {
        Self {
            buffer,
            owner: None,
        }
    }
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.buffer
    }
    pub(crate) fn length(&self) -> u64 {
        self.buffer.length()
    }
    pub(crate) fn into_parts(self) -> (Buffer, Option<Arc<dyn Any + Send + Sync>>) {
        (self.buffer, self.owner)
    }
}

impl Deref for SpareBuffer {
    type Target = Buffer;
    fn deref(&self) -> &Self::Target {
        &self.buffer
    }
}

pub(crate) struct SpareFieldBuffers(Vec<SpareBuffer>);

impl SpareFieldBuffers {
    pub(crate) fn new(buffers: Vec<SpareBuffer>) -> Self {
        Self(buffers)
    }

    pub(crate) fn park(session: &mut ProofSession, buffer: SpareBuffer) {
        let mut spares = session.take::<Self>().unwrap_or_else(|| Self(Vec::new()));
        spares.0.push(buffer);
        session.park(spares);
    }

    pub(crate) fn take_fitting(&mut self, bytes: u64) -> Option<SpareBuffer> {
        let i = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, b)| b.length() >= bytes)
            .min_by_key(|(_, b)| b.length())
            .map(|(i, _)| i)?;
        Some(self.0.swap_remove(i))
    }
}

#[cfg(feature = "allocative")]
impl Allocative for SpareFieldBuffers {
    fn visit<'a, 'b: 'a>(&self, visitor: &'a mut Visitor<'b>) {
        let mut visitor = visitor.enter_self_sized::<Self>();
        visitor.visit_simple(
            Key::new("device_storage"),
            self.0.iter().map(|b| b.length() as usize).sum(),
        );
        visitor.exit();
    }
}

pub(super) struct SharedBufferPool<const N: usize>(Mutex<[Option<Buffer>; N]>);

impl<const N: usize> Default for SharedBufferPool<N> {
    fn default() -> Self {
        Self(Mutex::new(std::array::from_fn(|_| None)))
    }
}

pub(super) struct SharedBufferLease<const N: usize> {
    buffers: Option<[Buffer; N]>,
    pool: Arc<SharedBufferPool<N>>,
}

impl<const N: usize> Drop for SharedBufferLease<N> {
    fn drop(&mut self) {
        let (Some(buffers), Ok(mut slots)) = (self.buffers.take(), self.pool.0.lock()) else {
            return;
        };
        for (slot, buffer) in slots.iter_mut().zip(buffers) {
            if slot.as_ref().is_none_or(|e| buffer.length() >= e.length()) {
                *slot = Some(buffer);
            }
        }
    }
}

pub(super) struct SharedBufferCheckout<const N: usize> {
    pub(super) buffers: [Buffer; N],
    pub(super) lease: Arc<SharedBufferLease<N>>,
}

impl<const N: usize> SharedBufferPool<N> {
    pub(super) fn checkout(
        self: &Arc<Self>,
        device: &Device,
        lengths: [u64; N],
    ) -> Result<SharedBufferCheckout<N>, MetalError> {
        let mut taken: [Option<Buffer>; N] = match self.0.lock() {
            Ok(mut slots) => std::array::from_fn(|i| {
                if slots[i].as_ref().is_some_and(|e| e.length() >= lengths[i]) {
                    slots[i].take()
                } else {
                    slots[i] = None;
                    None
                }
            }),
            Err(_) => std::array::from_fn(|_| None),
        };
        for (slot, bytes) in taken.iter_mut().zip(lengths) {
            if slot.is_none() {
                *slot = Some(allocate_buffer(
                    device,
                    bytes,
                    MTLResourceOptions::StorageModeShared,
                )?);
            }
        }
        let buffers = taken.map(|slot| match slot {
            Some(buffer) => buffer,
            None => unreachable!("checkout filled every slot"),
        });
        let lease = Arc::new(SharedBufferLease {
            buffers: Some(buffers.clone()),
            pool: Arc::clone(self),
        });
        Ok(SharedBufferCheckout { buffers, lease })
    }

    #[cfg(test)]
    pub(super) fn cached_lengths(&self) -> [Option<u64>; N] {
        self.0.lock().map_or([None; N], |s| {
            std::array::from_fn(|i| s[i].as_ref().map(|b| b.length()))
        })
    }
}

#[cfg(test)]
#[expect(clippy::expect_used, clippy::unwrap_used, reason = "test module")]
mod tests {
    use std::collections::BTreeSet;
    use std::error::Error;
    use std::ffi::{c_void, CString};
    use std::mem::size_of;
    use std::os::unix::ffi::OsStrExt;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use jolt_akita::{inspect_pipeline_binary_archive, PipelineArchiveInspection};
    use metal::foreign_types::ForeignType as _;
    use metal::objc::rc::autoreleasepool;
    use metal::objc::runtime::{Class, Object, Sel, BOOL, NO};
    use metal::objc::Message;
    use metal::{
        BinaryArchiveDescriptor, CompileOptions, ComputePipelineDescriptor, Device, DeviceRef,
        FunctionRef, MTLFunctionType, MTLResourceOptions, MTLSize, NSURL, URL,
    };

    use super::{
        allocate_buffer, buffer_from_slice, create_binary_archive, create_command_buffer,
        create_command_queue, create_compute_encoder, create_compute_pipeline,
        fault_injection::FailNextCommitGuard, make_function_constant_values, own_allocated_buffer,
        prewarm, send_metal_object, takes_function_constants, validate_completed_command,
        PipelineConstant, SharedBufferPool, SolinasMetal,
    };
    use crate::metal::solinas::source::LibraryUnit;
    use crate::metal::solinas::{Fp128, MetalError, AKITA_OFFSET_6A23801F};

    #[repr(C, align(16384))]
    struct PageAlignedBlock([u8; 16384]);

    #[test]
    fn nil_buffer_is_an_allocation_refusal() {
        // SAFETY: a nil return carries no retained reference.
        let result = unsafe { own_allocated_buffer(std::ptr::null_mut(), 4096) };
        assert!(matches!(
            &result,
            Err(MetalError::BufferAllocationRefused { requested: 4096 })
        ));
        assert!(result.is_err_and(|error| error.is_capacity_error()));
    }

    #[test]
    fn nil_command_object_is_not_a_capacity_refusal() {
        let root = Class::get("NSObject").expect("Objective-C root class");
        // SAFETY: NSObject is the root class; its superclass message takes no arguments and returns nil.
        let result = unsafe { send_metal_object(root, Sel::register("superclass"), ()) };
        assert!(matches!(
            result,
            Err(MetalError::NilMetalObject { ref selector }) if selector == "superclass"
        ));
        assert!(result.is_err_and(|error| !error.is_capacity_error()));
    }

    #[test]
    fn field_add_matches_cpu_at_word_and_modulus_boundaries() -> Result<(), MetalError> {
        const KERNEL: &str = "kernel void test_field_add(device const SolinasFp128 *p [[buffer(0)]], device SolinasFp128 *o [[buffer(1)]], uint g [[thread_position_in_grid]]) { o[g] = solinas_add(p[2*g], p[2*g+1]); }";
        let device = Device::system_default().expect("Metal device required");
        let queue = create_command_queue(&device)?;
        for offset in [275u32, AKITA_OFFSET_6A23801F] {
            let p = u128::MAX - u128::from(offset) + 1;
            let cases = [
                (0, 0),
                (p - 2, 1),
                (p - 1, 1),
                (p - 1, p - 1),
                (p - 1, u128::from(offset) + 1),
                ((1 << 32) - 1, 1),
                ((1 << 64) - 1, 1),
                ((1 << 96) - 1, 1),
                (((1 << 64) - 1) << 32, 1 << 32),
                (u128::from(u32::MAX) << 64, 1 << 64),
            ];
            let source = format!(
                "#define SOLINAS_OFFSET {offset}u\n{}\n{KERNEL}",
                include_str!("fp128.metal")
            );
            let lib = device
                .new_library_with_source(&source, &CompileOptions::new())
                .unwrap();
            let pipe = create_compute_pipeline(
                &device,
                &lib.get_function("test_field_add", None).unwrap(),
            )
            .unwrap();
            let pairs: Vec<_> = cases
                .iter()
                .flat_map(|&(a, b)| [Fp128::from_u128(a), Fp128::from_u128(b)])
                .collect();
            let input = buffer_from_slice(&device, &pairs)?;
            let output =
                buffer_from_slice(&device, &vec![Fp128::from_u128(u128::MAX); cases.len()])?;
            let cmd = create_command_buffer(&queue)?;
            let enc = &create_compute_encoder(&cmd)?;
            enc.set_compute_pipeline_state(&pipe);
            enc.set_buffer(0, Some(&input), 0);
            enc.set_buffer(1, Some(&output), 0);
            let grid = MTLSize::new(cases.len() as u64, 1, 1);
            enc.dispatch_threads(grid, grid);
            enc.end_encoding();
            cmd.commit();
            cmd.wait_until_completed();
            validate_completed_command(&cmd).unwrap();
            // SAFETY: completed grid wrote one Fp128 per slot.
            let sums = unsafe {
                std::slice::from_raw_parts(output.contents().cast::<Fp128>(), cases.len())
            };
            for ((a, b), sum) in cases.into_iter().zip(sums) {
                let d = p - b;
                assert_eq!(sum.to_u128(), if a >= d { a - d } else { a + b });
            }
        }
        Ok(())
    }

    #[test]
    fn no_copy_cache_uses_weak_entries_and_releases_owner_on_drop() -> Result<(), Box<dyn Error>> {
        let context = SolinasMetal::for_akita()?;
        let owner = Arc::new(Box::new(PageAlignedBlock([0u8; 16384])));
        let ptr = owner.0.as_ptr().cast_mut().cast::<c_void>();
        let len = size_of::<PageAlignedBlock>() as u64;
        // SAFETY: `owner` holds this page-aligned range and the test does not mutate it.
        let wrap = || unsafe {
            context.shared_no_copy_buffer_with_options(
                Arc::clone(&owner),
                ptr,
                len,
                MTLResourceOptions::StorageModeShared,
            )
        };
        let (first, reused1) = wrap()?;
        let (second, reused2) = wrap()?;
        assert!(!reused1 && reused2 && Arc::ptr_eq(&first, &second));
        assert_eq!(Arc::strong_count(&owner), 2);
        drop((first, second));
        assert_eq!(Arc::strong_count(&owner), 1);
        let (third, reused3) = wrap()?;
        assert!(!reused3);
        drop(third);
        assert_eq!(Arc::strong_count(&owner), 1);
        Ok(())
    }

    fn inspect_compiled_function(
        device: &DeviceRef,
        label: &str,
        function: &FunctionRef,
        archive_path: &Path,
    ) -> Result<PipelineArchiveInspection, String> {
        let c_path = CString::new(archive_path.as_os_str().as_bytes())
            .map_err(|_| format!("invalid path for {label}"))?;
        let ns_str_cls = Class::get("NSString").ok_or("NSString unavailable")?;
        let ns_url_cls = Class::get("NSURL").ok_or("NSURL unavailable")?;
        // SAFETY: `stringWithUTF8String:` and `fileURLWithPath:isDirectory:` return
        // autoreleased Foundation objects; each pointer is checked non-null before use
        // and retaining the `NSURL` transfers +1 ownership to `metal::URL` so its
        // `Drop` release balances cleanly.
        let url = unsafe {
            let s: *mut Object = (*ns_str_cls)
                .send_message(Sel::register("stringWithUTF8String:"), (c_path.as_ptr(),))
                .map_err(|e| e.to_string())?;
            if s.is_null() {
                return Err(format!(
                    "NSString rejected path: {}",
                    archive_path.display()
                ));
            }
            let u: *mut Object = (*ns_url_cls)
                .send_message(
                    Sel::register("fileURLWithPath:isDirectory:"),
                    (s, NO as BOOL),
                )
                .map_err(|e| e.to_string())?;
            if u.is_null() {
                return Err(format!("NSURL rejected path: {}", archive_path.display()));
            }
            let r: *mut Object = (*u)
                .send_message(Sel::register("retain"), ())
                .map_err(|e| e.to_string())?;
            if r.is_null() {
                return Err(format!("NSURL retain returned null for {label}"));
            }
            URL::from_ptr(r.cast::<NSURL>())
        };
        let archive = create_binary_archive(device, &BinaryArchiveDescriptor::new())
            .map_err(|m| format!("{label}: {m}"))?;
        let desc = ComputePipelineDescriptor::new();
        desc.set_compute_function(Some(function));
        if !archive
            .add_compute_pipeline_functions_with_descriptor(&desc)
            .map_err(|m| format!("{label}: {m}"))?
            || !archive
                .serialize_to_url(&url)
                .map_err(|m| format!("{label}: {m}"))?
        {
            return Err(format!("binary archive failed for {label}"));
        }
        let bytes = std::fs::read(archive_path).map_err(|e| e.to_string())?;
        inspect_pipeline_binary_archive(&bytes).map_err(|e| format!("{label}: {e}"))
    }

    #[test]
    fn no_production_metal_kernel_outlines_helpers() -> Result<(), Box<dyn Error>> {
        struct TempFile(PathBuf);
        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }

        let context = SolinasMetal::for_akita()?;
        let (mut all, mut unspec, mut param) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
        autoreleasepool(|| -> Result<(), Box<dyn Error>> {
            let names: Vec<String> = context
                .libraries
                .lock()
                .map_err(|e| e.to_string())?
                .iter()
                .flat_map(|lib| lib.function_names())
                .collect();
            for name in names {
                let f = context.get_library_function(&name, None)?;
                if f.function_type() != MTLFunctionType::Kernel {
                    continue;
                }
                assert!(all.insert(name.clone()));
                if takes_function_constants(&f) {
                    assert!(param.insert(name));
                } else {
                    assert!(unspec.insert(name));
                }
            }
            Ok(())
        })?;

        type PipelineSpec = (String, Vec<(u64, PipelineConstant)>);
        let mut specs: BTreeSet<PipelineSpec> = prewarm::manifest()
            .into_iter()
            .map(|(n, mut c)| {
                c.sort_by_key(|&(i, _)| i);
                (n.to_owned(), c)
            })
            .collect();
        for name in [
            "solinas_product_sequence_message",
            "solinas_product_sequence_fused_transition",
        ] {
            let _ = specs.insert((name.to_owned(), vec![(24, PipelineConstant::UInt(3))]));
            let _ = specs.insert((
                name.to_owned(),
                vec![
                    (24, PipelineConstant::UInt(3)),
                    (40, PipelineConstant::Bool(true)),
                ],
            ));
        }

        let spec_names: BTreeSet<_> = specs.iter().map(|(n, _)| n.clone()).collect();
        assert!(
            param.is_subset(&spec_names),
            "parameterized kernels missing coverage: {:?}",
            param.difference(&spec_names).collect::<Vec<_>>()
        );
        assert!(
            spec_names.is_subset(&all),
            "unknown specialized kernels: {:?}",
            spec_names.difference(&all).collect::<Vec<_>>()
        );

        let expected: BTreeSet<_> = unspec
            .into_iter()
            .map(|n| (n, Vec::new()))
            .chain(specs)
            .collect();
        let list: Vec<_> = expected.iter().cloned().collect();
        let pid = std::process::id();
        let inspect = |(idx, (name, constants)): (usize, &PipelineSpec)| {
            autoreleasepool(|| {
                let label = prewarm::format_line(name, constants);
                let vals =
                    (!constants.is_empty()).then(|| make_function_constant_values(constants));
                let func = context.get_library_function(name, vals)?;
                let tmp = TempFile(
                    std::env::temp_dir().join(format!("jolt-solinas-inline-{pid}-{idx}.metallib")),
                );
                let report = inspect_compiled_function(&context.device, &label, &func, &tmp.0)?;
                if report.gpu_objects == 0 {
                    return Err(format!("zero GPU objects for {label}"));
                }
                Ok((
                    (name.clone(), constants.clone()),
                    report.outlined_text_functions,
                ))
            })
        };

        #[cfg(feature = "parallel")]
        let results: Vec<Result<_, String>> = {
            use rayon::prelude::*;
            list.par_iter().enumerate().map(inspect).collect()
        };
        #[cfg(not(feature = "parallel"))]
        let results: Vec<Result<_, String>> = list.iter().enumerate().map(inspect).collect();

        let mut inspected = BTreeSet::new();
        let mut outlined = Vec::new();
        for outcome in results {
            let (desc, helpers) = outcome?;
            if !helpers.is_empty() {
                outlined.push((prewarm::format_line(&desc.0, &desc.1), helpers));
            }
            assert!(inspected.insert(desc));
        }
        assert_eq!(inspected, expected);
        assert!(outlined.is_empty(), "outlined helpers: {outlined:?}");
        Ok(())
    }

    #[test]
    fn page_passes_honor_ranges_and_propagate_command_errors() -> Result<(), Box<dyn Error>> {
        const POISON: u32 = 0xDEAD_BEEF;
        let context = SolinasMetal::for_akita()?;
        let col_bytes = 32 * 1024u64;
        let buf = allocate_buffer(
            context.device(),
            5 * col_bytes,
            MTLResourceOptions::StorageModeShared,
        )?;
        let words = (5 * col_bytes as usize) / size_of::<u32>();
        // SAFETY: buffer is exclusively owned with no GPU commands in flight.
        unsafe { std::slice::from_raw_parts_mut(buf.contents().cast::<u32>(), words).fill(POISON) };

        context.fault_pages_ranges(&buf, &[(0, 2 * col_bytes), (3 * col_bytes, 2 * col_bytes)])?;
        // SAFETY: `fault_pages_ranges` waited for completion.
        let got = unsafe { std::slice::from_raw_parts(buf.contents().cast::<u32>(), words) };
        let col_words = (col_bytes as usize) / size_of::<u32>();
        for (i, &w) in got.iter().enumerate() {
            let col = i / col_words;
            let expected = if col != 2 && (i % col_words).is_multiple_of(4096) {
                0
            } else {
                POISON
            };
            assert_eq!(w, expected);
        }

        context.touch_pages_prefix_private(&buf, 3)?;
        context.touch_pages_prefix_private(&buf, 40 * 1024)?;
        context
            .begin_fault_pages_pair_on_prefault_queue(&buf, col_bytes, &buf, col_bytes)?
            .wait_and_validate()?;
        context
            .begin_touch_pages_pair_on_prefault_queue(&buf, col_bytes, &buf, col_bytes)?
            .wait_and_validate()?;

        let fail = FailNextCommitGuard::fail_at(&context, 1);
        assert!(matches!(
            context.fault_pages_ranges(&buf, &[(0, col_bytes)]),
            Err(MetalError::CommandFailed(_))
        ));
        assert_eq!(fail.injected_count(), 1);
        Ok(())
    }

    #[test]
    fn split_library_units_reject_duplicates_and_invalid_msl() {
        let dup_src = "#include <metal_stdlib>\nusing namespace metal;\nkernel void dup_k(device uint* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = i; }\n";
        let u = |name, s: &str| LibraryUnit {
            name,
            source: s.to_owned(),
        };
        assert!(matches!(
            SolinasMetal::new_with_units(AKITA_OFFSET_6A23801F, vec![u("a", dup_src), u("b", dup_src)]),
            Err(MetalError::LibraryCompilation(ref m)) if m.contains("duplicate Metal function `dup_k`")
        ));
        assert!(matches!(
            SolinasMetal::new_with_units(AKITA_OFFSET_6A23801F, vec![u("ok", dup_src), u("bad", "kernel void bad({")]),
            Err(MetalError::LibraryCompilation(ref m)) if m.contains("unit `bad`")
        ));
    }

    #[test]
    fn background_pipeline_prewarm_populates_cache() -> Result<(), Box<dyn Error>> {
        let context = Arc::new(SolinasMetal::for_akita()?);
        context.defer_background_prewarm();
        assert!(context.is_prewarming());
        context.prewarm_pipelines_in_background();
        crate::mem::wait_for_background_work();
        assert!(!context.is_prewarming());
        assert!(!context.pipeline_cache.lock().unwrap().is_empty());
        Ok(())
    }

    #[test]
    fn shared_buffer_pool_reuses_grows_and_preserves_watermark() -> Result<(), Box<dyn Error>> {
        let context = SolinasMetal::for_akita()?;
        let pool = Arc::new(SharedBufferPool::<2>::default());
        let first = pool.checkout(&context.device, [4096, 1024])?;
        let ptrs = [
            first.buffers[0].as_ptr() as usize,
            first.buffers[1].as_ptr() as usize,
        ];
        assert_eq!(pool.cached_lengths(), [None, None]);
        drop(first);
        let small = pool.checkout(&context.device, [2048, 512])?;
        assert_eq!(
            [
                small.buffers[0].as_ptr() as usize,
                small.buffers[1].as_ptr() as usize
            ],
            ptrs
        );
        drop(small);
        assert_eq!(pool.cached_lengths(), [Some(4096), Some(1024)]);
        let grown = pool.checkout(&context.device, [8192, 512])?;
        assert_eq!(grown.buffers[0].length(), 8192);
        assert_eq!(grown.buffers[1].as_ptr() as usize, ptrs[1]);
        drop(grown);
        assert_eq!(pool.cached_lengths(), [Some(8192), Some(1024)]);
        Ok(())
    }

    #[test]
    fn validate_inputs_serial_and_parallel_agree_across_threshold() {
        let context = SolinasMetal::for_akita().expect("Metal context should compile");
        let non_canonical = Fp128::from_limbs([u32::MAX; 4]);
        assert!(!non_canonical.is_canonical(context.offset));

        for len in [0usize, 1, 128, 256, (1 << 17) - 1, 1 << 17, (1 << 17) + 7] {
            let mut values = vec![Fp128::ONE; len];
            context
                .validate_inputs("test", &values)
                .expect("valid values should pass validate_inputs");
            context
                .validate_inputs_serial("test", &values)
                .expect("valid values should pass validate_inputs_serial");
            if len > 0 {
                for bad_idx in [0usize, len / 2, len - 1] {
                    values[bad_idx] = non_canonical;
                    for result in [
                        context.validate_inputs("test", &values),
                        context.validate_inputs_serial("test", &values),
                    ] {
                        assert!(
                            matches!(
                                result,
                                Err(MetalError::NonCanonicalInput {
                                    side: "test",
                                    index,
                                    ..
                                }) if index == bad_idx
                            ),
                            "expected NonCanonicalInput at {bad_idx}, got {result:?}"
                        );
                    }
                    values[bad_idx] = Fp128::ONE;
                }
            }
        }
    }
}
