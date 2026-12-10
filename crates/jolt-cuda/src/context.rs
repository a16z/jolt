use crate::device::Device;
use crate::error::CudaError;
use crate::sys::{RawContext, CUDA_ERROR_UNKNOWN};

/// A CUDA context on one device, owned by the thread that created it.
///
/// Each [`Context::new`] creates a new non-primary context, so threads that
/// open the same device each get their own. A `Context` is neither `Send` nor
/// `Sync`, so it stays on the thread that created it and is destroyed there.
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<jolt_cuda::Context>();
/// ```
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<jolt_cuda::Context>();
/// ```
pub struct Context {
    _raw: RawContext,
}

impl Context {
    /// Creates a context on `device` for the calling thread. The thread's
    /// current context is the same afterwards as before.
    pub fn new(device: &Device) -> Result<Self, CudaError> {
        match device.driver.create_context(device.handle) {
            Ok(raw) => Ok(Self { _raw: raw }),
            // The driver reports a compute-prohibited device only as
            // `CUDA_ERROR_UNKNOWN`; any other `UNKNOWN` stays a fault.
            Err(CudaError::Driver { status, .. })
                if status.code == CUDA_ERROR_UNKNOWN && device.compute_mode_prohibited() =>
            {
                Err(CudaError::ComputeModeProhibited {
                    ordinal: device.descriptor().ordinal,
                })
            }
            Err(error) => Err(error),
        }
    }
}
