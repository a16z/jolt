use std::ffi::{c_int, c_uint, c_void};
use std::mem::size_of;
use std::ptr;

use jolt_cuda::Device;
use libloading::Library;

/// Device 0. Without a usable device this panics with the error
/// `cuda_probe` prints, so a GPU test fails rather than passes.
#[expect(clippy::panic, reason = "a GPU test without a device must fail")]
pub fn device() -> Device {
    Device::open(0).unwrap_or_else(|error| panic!("gpu:: tests need CUDA device 0: {error}"))
}

pub type RawContext = *mut c_void;
pub type RawPool = *mut c_void;

/// `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD` and `CU_MEMPOOL_ATTR_USED_MEM_CURRENT`,
/// whose values are `cuuint64_t`s.
const RELEASE_THRESHOLD: c_uint = 4;
const USED_MEM_CURRENT: c_uint = 7;

/// `CUmemPoolProps` (88 bytes): `CU_MEM_ALLOCATION_TYPE_PINNED`,
/// `CU_MEM_HANDLE_TYPE_NONE`, a `CU_MEM_LOCATION_TYPE_DEVICE` location, and
/// zeros, the defaults, for the rest.
#[repr(C)]
struct PoolProps {
    allocation_type: c_uint,
    handle_types: c_uint,
    location_type: c_uint,
    location_id: c_int,
    win32_security_attributes: *mut c_void,
    max_size: usize,
    usage: u16,
    reserved: [u8; 54],
}

const _: () = assert!(size_of::<PoolProps>() == 88);

/// Driver calls a test makes itself, to set up and observe the calling
/// thread's context stack and device 0's memory pools independently of
/// `jolt-cuda`. Call [`device`] first: it initializes the driver in this
/// process.
pub struct RawDriver {
    library: Library,
}

impl RawDriver {
    pub fn load() -> Self {
        // SAFETY: loading the CUDA driver runs only its own initializers.
        let library = unsafe { Library::new("libcuda.so.1") }.unwrap();
        Self { library }
    }

    /// The entry point `name`.
    ///
    /// # Safety
    ///
    /// `F` must be the entry point's prototype in `cuda.h`, and the caller
    /// must not call the returned pointer after `self` drops.
    unsafe fn entry<F: Copy>(&self, name: &[u8]) -> F {
        // SAFETY: the caller gives the prototype and calls the pointer only
        // while `self`, which owns the library, is alive.
        *unsafe { self.library.get::<F>(name) }.unwrap()
    }

    fn device_zero(&self) -> c_int {
        let mut device: c_int = 0;
        // SAFETY: the prototype is `cuda.h`'s, and the out-pointer is live.
        unsafe {
            let get: unsafe extern "C" fn(*mut c_int, c_int) -> c_uint =
                self.entry(b"cuDeviceGet\0");
            assert_eq!(get(&raw mut device, 0), 0);
        }
        device
    }

    /// Creates a context on device 0, which the driver makes current.
    pub fn push_new_context(&self) -> RawContext {
        let device = self.device_zero();
        let mut context = ptr::null_mut();
        // SAFETY: the prototype is `cuda.h`'s, and the out-pointer is live.
        unsafe {
            let create: unsafe extern "C" fn(*mut RawContext, c_uint, c_int) -> c_uint =
                self.entry(b"cuCtxCreate_v2\0");
            assert_eq!(create(&raw mut context, 0, device), 0);
        }
        context
    }

    pub fn current(&self) -> RawContext {
        let mut context = ptr::null_mut();
        // SAFETY: the prototype is `cuda.h`'s, and the out-pointer is live.
        unsafe {
            let get: unsafe extern "C" fn(*mut RawContext) -> c_uint =
                self.entry(b"cuCtxGetCurrent\0");
            assert_eq!(get(&raw mut context), 0);
        }
        context
    }

    pub fn destroy(&self, context: RawContext) {
        // SAFETY: the prototype is `cuda.h`'s, and `context` came from
        // `push_new_context` and is destroyed once.
        unsafe {
            let destroy: unsafe extern "C" fn(RawContext) -> c_uint =
                self.entry(b"cuCtxDestroy_v2\0");
            assert_eq!(destroy(context), 0);
        }
    }

    /// Device 0's default memory pool.
    pub fn default_pool(&self) -> RawPool {
        self.pool(b"cuDeviceGetDefaultMemPool\0")
    }

    /// The memory pool device 0 allocates from.
    pub fn current_pool(&self) -> RawPool {
        self.pool(b"cuDeviceGetMemPool\0")
    }

    fn pool(&self, entry: &[u8]) -> RawPool {
        let device = self.device_zero();
        let mut pool = ptr::null_mut();
        // SAFETY: both getters have this prototype in `cuda.h`, and the
        // out-pointer is live.
        unsafe {
            let get: unsafe extern "C" fn(*mut RawPool, c_int) -> c_uint = self.entry(entry);
            assert_eq!(get(&raw mut pool, device), 0);
        }
        pool
    }

    /// Makes device 0 allocate from `pool`.
    pub fn select_pool(&self, pool: RawPool) {
        let device = self.device_zero();
        // SAFETY: the prototype is `cuda.h`'s, and `pool` is a live pool of
        // device 0.
        unsafe {
            let set: unsafe extern "C" fn(c_int, RawPool) -> c_uint =
                self.entry(b"cuDeviceSetMemPool\0");
            assert_eq!(set(device, pool), 0);
        }
    }

    /// A new pool of device 0 with the driver's default attributes.
    pub fn create_pool(&self) -> RawPool {
        let props = PoolProps {
            allocation_type: 1,
            handle_types: 0,
            location_type: 1,
            location_id: self.device_zero(),
            win32_security_attributes: ptr::null_mut(),
            max_size: 0,
            usage: 0,
            reserved: [0; 54],
        };
        let mut pool = ptr::null_mut();
        // SAFETY: the prototype is `cuda.h`'s, `props` has
        // `CUmemPoolProps`' layout, and the out-pointer is live.
        unsafe {
            let create: unsafe extern "C" fn(*mut RawPool, *const PoolProps) -> c_uint =
                self.entry(b"cuMemPoolCreate\0");
            assert_eq!(create(&raw mut pool, &raw const props), 0);
        }
        pool
    }

    pub fn destroy_pool(&self, pool: RawPool) {
        // SAFETY: the prototype is `cuda.h`'s, and `pool` came from
        // `create_pool` and is destroyed once.
        unsafe {
            let destroy: unsafe extern "C" fn(RawPool) -> c_uint =
                self.entry(b"cuMemPoolDestroy\0");
            assert_eq!(destroy(pool), 0);
        }
    }

    pub fn release_threshold(&self, pool: RawPool) -> u64 {
        self.pool_attribute(pool, RELEASE_THRESHOLD)
    }

    /// Bytes of the pool's memory that allocations hold.
    pub fn used_memory(&self, pool: RawPool) -> u64 {
        self.pool_attribute(pool, USED_MEM_CURRENT)
    }

    fn pool_attribute(&self, pool: RawPool, attribute: c_uint) -> u64 {
        let mut value = 0u64;
        // SAFETY: the prototype is `cuda.h`'s, `pool` is live, and both
        // attributes' values are `cuuint64_t`s.
        unsafe {
            let get: unsafe extern "C" fn(RawPool, c_uint, *mut c_void) -> c_uint =
                self.entry(b"cuMemPoolGetAttribute\0");
            assert_eq!(get(pool, attribute, (&raw mut value).cast()), 0);
        }
        value
    }

    pub fn set_release_threshold(&self, pool: RawPool, mut bytes: u64) {
        // SAFETY: the prototype is `cuda.h`'s, `pool` is live, and the
        // attribute's value is a `cuuint64_t`.
        unsafe {
            let set: unsafe extern "C" fn(RawPool, c_uint, *mut c_void) -> c_uint =
                self.entry(b"cuMemPoolSetAttribute\0");
            assert_eq!(set(pool, RELEASE_THRESHOLD, (&raw mut bytes).cast()), 0);
        }
    }
}
