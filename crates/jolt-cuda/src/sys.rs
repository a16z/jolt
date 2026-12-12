//! The CUDA driver API, loaded from `libcuda.so.1` at run time.
//!
//! [`driver`] loads the library and resolves every entry point in the table
//! together, once per process, so a missing library or entry point is an
//! [`ErrorClass::Unavailable`](crate::ErrorClass::Unavailable) error rather
//! than a failure inside a later call. It then calls `cuInit` on each call
//! until `cuInit` succeeds once, so a caller may try the GPU again after a
//! [`ErrorClass::Transient`](crate::ErrorClass::Transient) initialization
//! failure. The loaded driver is the crate's only process-global state.
//!
//! Each entry's type transcribes its prototype in `cuda.h`. `CUresult`,
//! `CUdevice_attribute` and `CUmemPool_attribute` are C enums with no
//! negative enumerator, which GCC and Clang give the type `unsigned int`;
//! `CUdevice` is `int`; `CUdeviceptr` is `unsigned long long`; `CUcontext`,
//! `CUstream`, `CUevent` and `CUmemoryPool` point to opaque structs.
//!
//! The handle types here own what they wrap and keep what it needs alive:
//! streams, events and pinned memory hold their context. Their safe methods
//! are the crate's only route to the driver, and each states the condition
//! that makes it sound. Device memory is opaque to the host, so a device
//! address never becomes a host reference; host memory the device reads or
//! writes is either borrowed for a call that returns only after the copy
//! completes, or pinned memory that tracks the copies that may still read
//! it ([`memory`], which also says what a failed wait relies on).

#![expect(unsafe_code, reason = "the CUDA driver API is a C interface")]

mod memory;
mod stream;

use std::error::Error;
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};
use std::marker::PhantomData;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use libloading::{Error as LibraryError, Library};

use crate::error::{CudaError, DriverStatus};

pub use memory::PinnedBuffer;
pub(crate) use memory::{byte_len, DeviceAllocation, RawPool, RawStaging};
pub(crate) use stream::{RawEvent, RawStream};

pub(crate) type CUresult = c_uint;
pub(crate) type CUdevice = c_int;
type CUcontext = *mut c_void;
type CUstream = *mut c_void;
type CUevent = *mut c_void;
type CUmemoryPool = *mut c_void;
type CUdeviceptr = c_ulonglong;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_OUT_OF_MEMORY: CUresult = 2;
pub(crate) const CUDA_ERROR_STUB_LIBRARY: CUresult = 34;
pub(crate) const CUDA_ERROR_DEVICE_UNAVAILABLE: CUresult = 46;
pub(crate) const CUDA_ERROR_NO_DEVICE: CUresult = 100;
pub(crate) const CUDA_ERROR_INVALID_DEVICE: CUresult = 101;
pub(crate) const CUDA_ERROR_DEVICE_NOT_LICENSED: CUresult = 102;
pub(crate) const CUDA_ERROR_SYSTEM_NOT_READY: CUresult = 802;
pub(crate) const CUDA_ERROR_SYSTEM_DRIVER_MISMATCH: CUresult = 803;
pub(crate) const CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE: CUresult = 804;
const CUDA_ERROR_UNKNOWN: CUresult = 999;

const CU_COMPUTEMODE_PROHIBITED: c_int = 2;

const LIBRARY: &str = "libcuda.so.1";

/// Capacity of the buffer `cuDeviceGetName` writes, NUL included.
const NAME_CAPACITY: usize = 256;

macro_rules! driver_table {
    ($($symbol:ident: fn($($arg:ty),* $(,)?);)*) => {
        #[expect(non_snake_case, reason = "fields are the driver's exported symbol names")]
        struct Table {
            $($symbol: unsafe extern "C" fn($($arg),*) -> CUresult,)*
        }

        impl Table {
            /// # Safety
            ///
            /// `library` must be the CUDA driver.
            unsafe fn resolve(library: &Library) -> Result<Self, LibraryError> {
                Ok(Self {
                    $(
                        // SAFETY: `library` is the CUDA driver, and the field's
                        // type is the symbol's prototype in `cuda.h`.
                        $symbol: unsafe {
                            *library.get(concat!(stringify!($symbol), "\0"))?
                        },
                    )*
                })
            }
        }
    };
}

driver_table! {
    cuInit: fn(c_uint);
    cuDriverGetVersion: fn(*mut c_int);
    cuDeviceGetCount: fn(*mut c_int);
    cuDeviceGet: fn(*mut CUdevice, c_int);
    cuDeviceGetName: fn(*mut c_char, c_int, CUdevice);
    cuDeviceTotalMem_v2: fn(*mut usize, CUdevice);
    cuDeviceGetAttribute: fn(*mut c_int, c_uint, CUdevice);
    // CUDA 13's `cuda.h` maps `cuCtxCreate` to `cuCtxCreate_v4` and declares
    // this prototype only under `__CUDA_API_VERSION_INTERNAL`; the driver
    // still exports it.
    cuCtxCreate_v2: fn(*mut CUcontext, c_uint, CUdevice);
    cuCtxPushCurrent_v2: fn(CUcontext);
    cuCtxPopCurrent_v2: fn(*mut CUcontext);
    cuCtxDestroy_v2: fn(CUcontext);
    cuCtxGetStreamPriorityRange: fn(*mut c_int, *mut c_int);
    cuGetErrorName: fn(CUresult, *mut *const c_char);
    cuGetErrorString: fn(CUresult, *mut *const c_char);
    cuStreamCreateWithPriority: fn(*mut CUstream, c_uint, c_int);
    cuStreamDestroy_v2: fn(CUstream);
    cuStreamSynchronize: fn(CUstream);
    cuStreamWaitEvent: fn(CUstream, CUevent, c_uint);
    cuEventCreate: fn(*mut CUevent, c_uint);
    cuEventRecord: fn(CUevent, CUstream);
    cuEventSynchronize: fn(CUevent);
    cuEventDestroy_v2: fn(CUevent);
    cuDeviceGetMemPool: fn(*mut CUmemoryPool, CUdevice);
    cuDeviceGetDefaultMemPool: fn(*mut CUmemoryPool, CUdevice);
    cuMemPoolGetAttribute: fn(CUmemoryPool, c_uint, *mut c_void);
    cuMemPoolSetAttribute: fn(CUmemoryPool, c_uint, *mut c_void);
    cuMemAllocFromPoolAsync: fn(*mut CUdeviceptr, usize, CUmemoryPool, CUstream);
    cuMemFreeAsync: fn(CUdeviceptr, CUstream);
    cuMemsetD8Async: fn(CUdeviceptr, u8, usize, CUstream);
    cuMemcpyHtoDAsync_v2: fn(CUdeviceptr, *const c_void, usize, CUstream);
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, CUdeviceptr, usize, CUstream);
    cuMemcpyDtoDAsync_v2: fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    cuMemHostAlloc: fn(*mut *mut c_void, usize, c_uint);
    cuMemFreeHost: fn(*mut c_void);
}

/// The `CUdevice_attribute`s this crate reads, with their `cuda.h` values.
#[derive(Clone, Copy)]
pub(crate) enum DeviceAttribute {
    SmCount = 16,
    ComputeMode = 20,
    PciBusId = 33,
    PciDeviceId = 34,
    PciDomainId = 50,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    MemoryPoolsSupported = 115,
}

impl DeviceAttribute {
    fn operation(self) -> &'static str {
        match self {
            Self::SmCount => "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)",
            Self::ComputeMode => "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_MODE)",
            Self::PciBusId => "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_PCI_BUS_ID)",
            Self::PciDeviceId => "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID)",
            Self::PciDomainId => "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID)",
            Self::ComputeCapabilityMajor => {
                "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)"
            }
            Self::ComputeCapabilityMinor => {
                "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)"
            }
            Self::MemoryPoolsSupported => {
                "cuDeviceGetAttribute(CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED)"
            }
        }
    }
}

/// The loaded driver.
///
/// The one `Driver` lives in [`DRIVER`], which is never dropped. The driver
/// library therefore stays loaded for the rest of the process, and so do the
/// entry points and the strings `cuGetErrorName` and `cuGetErrorString`
/// return, including those describing a failed `cuInit`.
pub(crate) struct Driver {
    table: Table,
    initialized: AtomicBool,
    _library: Library,
}

/// The loaded driver, or why it could not be loaded: not Linux, or
/// `libcuda.so.1` or one of its entry points is missing.
static DRIVER: OnceLock<Result<Driver, String>> = OnceLock::new();

/// The process's CUDA driver, loaded on first use and initialized by the
/// first call on which `cuInit` succeeds. A failure to load is kept, so every
/// later call reports it again; a failed `cuInit` is not, so the next call
/// asks the driver again.
pub(crate) fn driver() -> Result<&'static Driver, CudaError> {
    let driver = DRIVER
        .get_or_init(Driver::load)
        .as_ref()
        .map_err(|reason| CudaError::NoDriver {
            reason: reason.clone(),
        })?;
    if !driver.initialized.load(Ordering::Acquire) {
        // SAFETY: `cuInit` takes its flags by value, and 0 is the only valid
        // value.
        let status = unsafe { (driver.table.cuInit)(0) };
        if status != CUDA_SUCCESS {
            return Err(CudaError::Init {
                status: driver.status(status),
            });
        }
        driver.initialized.store(true, Ordering::Release);
    }
    Ok(driver)
}

impl Driver {
    fn load() -> Result<Self, String> {
        if !cfg!(target_os = "linux") {
            return Err("the CUDA driver is loaded only on Linux".to_owned());
        }
        // SAFETY: loading runs the library's initializers. `libcuda.so.1` is
        // the NVIDIA driver's user-mode library, which every CUDA program
        // loads this way; its initializers require nothing of the caller.
        let library = unsafe { Library::new(LIBRARY) }
            .map_err(|error| format!("cannot load {LIBRARY}: {}", describe(&error)))?;
        // SAFETY: `library` is the CUDA driver.
        let table = unsafe { Table::resolve(&library) }.map_err(|error| {
            format!("{LIBRARY} lacks a driver entry point: {}", describe(&error))
        })?;
        Ok(Self {
            table,
            initialized: AtomicBool::new(false),
            _library: library,
        })
    }

    fn status(&self, code: CUresult) -> DriverStatus {
        let lookup = |entry: unsafe extern "C" fn(CUresult, *mut *const c_char) -> CUresult| {
            let mut text = ptr::null();
            // SAFETY: `text` is a live out-pointer. Any code is valid input;
            // the driver reports one it does not know with an error status.
            let status = unsafe { entry(code, &raw mut text) };
            if status != CUDA_SUCCESS || text.is_null() {
                return None;
            }
            // SAFETY: on success `text` points to a NUL-terminated string in
            // the driver library's static data, and the library is never
            // unloaded (`Driver`).
            unsafe { CStr::from_ptr(text) }.to_str().ok()
        };
        DriverStatus {
            code,
            name: lookup(self.table.cuGetErrorName),
            description: lookup(self.table.cuGetErrorString),
        }
    }

    fn check(&self, status: CUresult, operation: &'static str) -> Result<(), CudaError> {
        if status == CUDA_SUCCESS {
            Ok(())
        } else {
            Err(CudaError::Driver {
                operation,
                status: self.status(status),
            })
        }
    }

    /// `1000 × major + 10 × minor`.
    pub(crate) fn driver_version(&self) -> Result<c_int, CudaError> {
        let mut version = 0;
        // SAFETY: `version` is a live out-pointer.
        let status = unsafe { (self.table.cuDriverGetVersion)(&raw mut version) };
        self.check(status, "cuDriverGetVersion")?;
        Ok(version)
    }

    pub(crate) fn device_count(&self) -> Result<c_int, CudaError> {
        let mut count = 0;
        // SAFETY: `count` is a live out-pointer.
        let status = unsafe { (self.table.cuDeviceGetCount)(&raw mut count) };
        self.check(status, "cuDeviceGetCount")?;
        Ok(count)
    }

    pub(crate) fn device(&self, ordinal: c_int) -> Result<CUdevice, CudaError> {
        let mut device = 0;
        // SAFETY: `device` is a live out-pointer; an ordinal out of range is
        // an error status.
        let status = unsafe { (self.table.cuDeviceGet)(&raw mut device, ordinal) };
        self.check(status, "cuDeviceGet")?;
        Ok(device)
    }

    pub(crate) fn device_name(&self, device: CUdevice) -> Result<String, CudaError> {
        let mut name = [0u8; NAME_CAPACITY];
        // SAFETY: the driver writes at most `NAME_CAPACITY` bytes, the
        // length of `name`.
        let status = unsafe {
            (self.table.cuDeviceGetName)(name.as_mut_ptr().cast(), NAME_CAPACITY as c_int, device)
        };
        self.check(status, "cuDeviceGetName")?;
        let name = name.split(|&byte| byte == 0).next().unwrap_or_default();
        Ok(String::from_utf8_lossy(name).into_owned())
    }

    /// Bytes of device memory.
    pub(crate) fn device_total_memory(&self, device: CUdevice) -> Result<usize, CudaError> {
        let mut bytes = 0;
        // SAFETY: `bytes` is a live out-pointer.
        let status = unsafe { (self.table.cuDeviceTotalMem_v2)(&raw mut bytes, device) };
        self.check(status, "cuDeviceTotalMem_v2")?;
        Ok(bytes)
    }

    pub(crate) fn device_attribute(
        &self,
        device: CUdevice,
        attribute: DeviceAttribute,
    ) -> Result<c_int, CudaError> {
        let mut value = 0;
        // SAFETY: `value` is a live out-pointer, and `attribute` is a
        // `CUdevice_attribute` value.
        let status = unsafe {
            (self.table.cuDeviceGetAttribute)(&raw mut value, attribute as c_uint, device)
        };
        self.check(status, attribute.operation())?;
        Ok(value)
    }

    /// Creates a context on `device`, the device with ordinal `ordinal`,
    /// leaving the calling thread's context stack as it was.
    pub(crate) fn create_context(
        &'static self,
        device: CUdevice,
        ordinal: u32,
    ) -> Result<RawContext, CudaError> {
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a live out-pointer; flags 0 is
        // `CU_CTX_SCHED_AUTO`.
        let status = unsafe { (self.table.cuCtxCreate_v2)(&raw mut handle, 0, device) };
        if status != CUDA_SUCCESS {
            let status = self.status(status);
            // The driver reports a compute-prohibited device only as
            // `CUDA_ERROR_UNKNOWN`; any other `UNKNOWN` stays a fault.
            let prohibited = status.code == CUDA_ERROR_UNKNOWN
                && self
                    .device_attribute(device, DeviceAttribute::ComputeMode)
                    .is_ok_and(|mode| mode == CU_COMPUTEMODE_PROHIBITED);
            return Err(if prohibited {
                CudaError::ComputeModeProhibited { ordinal, status }
            } else {
                CudaError::Driver {
                    operation: "cuCtxCreate_v2",
                    status,
                }
            });
        }
        // If the pop below fails, dropping `context` destroys it, and
        // `cuCtxDestroy_v2` also pops a context current to the calling thread.
        let context = RawContext {
            handle,
            driver: self,
        };
        let mut popped = ptr::null_mut();
        // SAFETY: `popped` is a live out-pointer. `cuCtxCreate_v2` pushed the
        // new context onto this thread's stack, so the stack is not empty.
        let status = unsafe { (self.table.cuCtxPopCurrent_v2)(&raw mut popped) };
        self.check(status, "cuCtxPopCurrent_v2")?;
        Ok(context)
    }
}

/// `libloading` puts the `dlerror` text, which names the missing file or
/// symbol, in the error's source rather than its message.
fn describe(error: &LibraryError) -> String {
    match error.source() {
        Some(source) => format!("{error}: {source}"),
        None => error.to_string(),
    }
}

/// A context created by [`Driver::create_context`], destroyed on drop.
///
/// Streams, events and pinned memory of the context hold it in an `Arc`, so
/// it outlives them, and the last of them may drop on any thread.
pub(crate) struct RawContext {
    handle: CUcontext,
    driver: &'static Driver,
}

// SAFETY: the driver API is thread-safe, and a context may be current on
// several threads at once and destroyed from any thread. Every call that
// needs the context current binds it on the calling thread first
// (`RawContext::bind`), so no call depends on the thread that created it.
unsafe impl Send for RawContext {}
// SAFETY: as for `Send`; `&RawContext` gives access only to driver calls.
unsafe impl Sync for RawContext {}

impl RawContext {
    /// Makes the context current on the calling thread until the guard
    /// drops, which restores the thread's previous current context.
    pub(crate) fn bind(&self) -> Result<Bound<'_>, CudaError> {
        // SAFETY: `handle` is a live context (`RawContext` destroys it only
        // on drop).
        let status = unsafe { (self.driver.table.cuCtxPushCurrent_v2)(self.handle) };
        self.driver.check(status, "cuCtxPushCurrent_v2")?;
        Ok(Bound {
            context: self,
            _thread: PhantomData,
        })
    }

    /// The least and greatest stream priorities of the context's device.
    /// The greatest is numerically the lowest.
    pub(crate) fn stream_priorities(&self) -> Result<(c_int, c_int), CudaError> {
        let _bound = self.bind()?;
        let (mut least, mut greatest) = (0, 0);
        // SAFETY: both are live out-pointers, and the context is current.
        let status = unsafe {
            (self.driver.table.cuCtxGetStreamPriorityRange)(&raw mut least, &raw mut greatest)
        };
        self.driver.check(status, "cuCtxGetStreamPriorityRange")?;
        Ok((least, greatest))
    }
}

impl Drop for RawContext {
    fn drop(&mut self) {
        // SAFETY: `handle` came from `cuCtxCreate_v2` and is destroyed only
        // here, after every stream, event and pinned buffer holding it.
        let status = unsafe { (self.driver.table.cuCtxDestroy_v2)(self.handle) };
        if let Err(error) = self.driver.check(status, "cuCtxDestroy_v2") {
            tracing::error!(%error, "cannot destroy a CUDA context");
        }
    }
}

/// A context made current on this thread by [`RawContext::bind`]. Dropping
/// it pops the context, so binds nest, and it stays on the thread that bound
/// it.
pub(crate) struct Bound<'a> {
    context: &'a RawContext,
    _thread: PhantomData<*const ()>,
}

impl Drop for Bound<'_> {
    fn drop(&mut self) {
        let mut popped = ptr::null_mut();
        // SAFETY: `popped` is a live out-pointer, and `bind` pushed a context
        // that this guard pops.
        let status = unsafe { (self.context.driver.table.cuCtxPopCurrent_v2)(&raw mut popped) };
        if let Err(error) = self.context.driver.check(status, "cuCtxPopCurrent_v2") {
            tracing::error!(%error, "cannot restore the thread's CUDA context");
        } else if popped != self.context.handle {
            tracing::error!(
                "a CUDA context bound later was still current when an earlier bind ended"
            );
        }
    }
}
