use crate::device::Device;
use crate::error::CudaError;
use crate::sys::RawContext;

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
        let raw = device
            .driver
            .create_context(device.handle, device.descriptor().ordinal)?;
        Ok(Self { _raw: raw })
    }
}
