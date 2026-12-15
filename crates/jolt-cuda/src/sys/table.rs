driver_types! {
    pub(crate) CUresult = c_uint;
    pub(crate) CUdevice = c_int;
    CUdeviceptr = c_ulonglong;
    #[expect(non_camel_case_types, reason = "the name in cuda.h")]
    CUdevice_attribute = c_uint;
    #[expect(non_camel_case_types, reason = "the name in cuda.h")]
    CUmemPool_attribute = c_uint;
    CUcontext = *mut c_void;
    CUstream = *mut c_void;
    CUevent = *mut c_void;
    CUmemoryPool = *mut c_void;
    CUmodule = *mut c_void;
    CUfunction = *mut c_void;
}

driver_table! {
    cuInit: fn(c_uint);
    cuDriverGetVersion: fn(*mut c_int);
    cuDeviceGetCount: fn(*mut c_int);
    cuDeviceGet: fn(*mut CUdevice, c_int);
    cuDeviceGetName: fn(*mut c_char, c_int, CUdevice);
    cuDeviceTotalMem_v2: fn(*mut usize, CUdevice);
    cuDeviceGetAttribute: fn(*mut c_int, CUdevice_attribute, CUdevice);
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
    cuMemGetInfo_v2: fn(*mut usize, *mut usize);
    cuMemPoolGetAttribute: fn(CUmemoryPool, CUmemPool_attribute, *mut c_void);
    cuMemPoolSetAttribute: fn(CUmemoryPool, CUmemPool_attribute, *mut c_void);
    cuMemAllocFromPoolAsync: fn(*mut CUdeviceptr, usize, CUmemoryPool, CUstream);
    cuMemFreeAsync: fn(CUdeviceptr, CUstream);
    cuMemsetD8Async: fn(CUdeviceptr, u8, usize, CUstream);
    cuMemcpyHtoDAsync_v2: fn(CUdeviceptr, *const c_void, usize, CUstream);
    cuMemcpyDtoHAsync_v2: fn(*mut c_void, CUdeviceptr, usize, CUstream);
    cuMemcpyDtoDAsync_v2: fn(CUdeviceptr, CUdeviceptr, usize, CUstream);
    cuMemHostAlloc: fn(*mut *mut c_void, usize, c_uint);
    cuMemFreeHost: fn(*mut c_void);
    cuModuleLoadData: fn(*mut CUmodule, *const c_void);
    cuModuleGetFunction: fn(*mut CUfunction, CUmodule, *const c_char);
    cuModuleUnload: fn(CUmodule);
    cuLaunchKernel: fn(
        CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        CUstream, *mut *mut c_void, *mut *mut c_void,
    );
}
