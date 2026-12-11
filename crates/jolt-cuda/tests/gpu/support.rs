use std::ffi::{c_int, c_uint, c_void};
use std::ptr;

use jolt_cuda::Device;
use libloading::{Library, Symbol};

/// Device 0. Without a usable device this panics with the error
/// `cuda_probe` prints, so a GPU test fails rather than passes.
#[expect(clippy::panic, reason = "a GPU test without a device must fail")]
pub fn device() -> Device {
    Device::open(0).unwrap_or_else(|error| panic!("gpu:: tests need CUDA device 0: {error}"))
}

pub type RawContext = *mut c_void;

/// Driver calls a test makes itself, to set up and observe the calling
/// thread's context stack independently of `jolt-cuda`. Call [`device`]
/// first: it initializes the driver in this process.
pub struct RawDriver {
    library: Library,
}

impl RawDriver {
    pub fn load() -> Self {
        // SAFETY: loading the CUDA driver runs only its own initializers.
        let library = unsafe { Library::new("libcuda.so.1") }.unwrap();
        Self { library }
    }

    /// Creates a context on device 0, which the driver makes current.
    pub fn push_new_context(&self) -> RawContext {
        let mut device: c_int = 0;
        let mut context = ptr::null_mut();
        // SAFETY: each symbol has the prototype `cuda.h` gives it, and the
        // out-pointers are live.
        unsafe {
            let get: Symbol<unsafe extern "C" fn(*mut c_int, c_int) -> c_uint> =
                self.library.get(b"cuDeviceGet\0").unwrap();
            assert_eq!(get(&raw mut device, 0), 0);
            let create: Symbol<unsafe extern "C" fn(*mut RawContext, c_uint, c_int) -> c_uint> =
                self.library.get(b"cuCtxCreate_v2\0").unwrap();
            assert_eq!(create(&raw mut context, 0, device), 0);
        }
        context
    }

    pub fn current(&self) -> RawContext {
        let mut context = ptr::null_mut();
        // SAFETY: the symbol has its `cuda.h` prototype, and the out-pointer
        // is live.
        unsafe {
            let get: Symbol<unsafe extern "C" fn(*mut RawContext) -> c_uint> =
                self.library.get(b"cuCtxGetCurrent\0").unwrap();
            assert_eq!(get(&raw mut context), 0);
        }
        context
    }

    pub fn destroy(&self, context: RawContext) {
        // SAFETY: the symbol has its `cuda.h` prototype, and `context` came
        // from `push_new_context` and is destroyed once.
        unsafe {
            let destroy: Symbol<unsafe extern "C" fn(RawContext) -> c_uint> =
                self.library.get(b"cuCtxDestroy_v2\0").unwrap();
            assert_eq!(destroy(context), 0);
        }
    }
}
