use std::ffi::{c_void, CString};
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use super::{CUfunction, CUmodule, RawContext, CUDA_SUCCESS};
use crate::launch::{Grid, KernelSet};
use crate::{Context, CudaError, Stream, Violation};

/// A CUDA module kept alive by every resolved kernel. Dropping the last of
/// them unloads it. The driver first waits for the module's queued and
/// running kernels, which NVIDIA does not document.
pub struct Module {
    handle: CUmodule,
    context: Arc<RawContext>,
}

impl Module {
    /// Loads a fatbin and resolves the entire set declared by
    /// [`kernels!`](crate::kernels). A missing kernel fails setup here, and
    /// an empty image, which `jolt-cuda-build` writes when it compiles no
    /// device code, is [`CudaError::NoDeviceCode`].
    ///
    /// # Safety
    ///
    /// Unless it is empty, `image` must be a complete, trusted nvcc fatbin.
    /// The driver reads its size from the image itself. Every kernel present
    /// must match its generated declaration and documented contract.
    pub unsafe fn load<K: KernelSet>(
        context: &Context,
        image: &'static [u8],
    ) -> Result<K, CudaError> {
        if image.is_empty() {
            return Err(CudaError::NoDeviceCode);
        }
        let raw = &context.inner().raw;
        let _bound = raw.bind()?;
        let mut handle = ptr::null_mut();
        // SAFETY: the image is not empty, so the caller guarantees it is a
        // complete fatbin. The context is current and handle is a live
        // out-pointer.
        let status =
            unsafe { (raw.driver.table.cuModuleLoadData)(&raw mut handle, image.as_ptr().cast()) };
        if status != CUDA_SUCCESS {
            return Err(CudaError::ModuleLoad {
                status: raw.driver.status(status),
            });
        }
        K::resolve(&Rc::new(Self {
            handle,
            context: Arc::clone(raw),
        }))
    }

    #[doc(hidden)]
    pub fn function(self: &Rc<Self>, name: &str) -> Result<Function, CudaError> {
        let symbol = CString::new(name).map_err(|_| CudaError::Contract {
            operation: "cuModuleGetFunction",
            violation: Violation::InvalidName,
        })?;
        let _bound = self.context.bind()?;
        let mut handle = ptr::null_mut();
        let driver = self.context.driver;
        // SAFETY: the module is live in the current context, symbol is
        // NUL-terminated and handle is a live out-pointer.
        let status = unsafe {
            (driver.table.cuModuleGetFunction)(&raw mut handle, self.handle, symbol.as_ptr())
        };
        if status != CUDA_SUCCESS {
            return Err(CudaError::KernelLookup {
                name: name.to_owned(),
                status: driver.status(status),
            });
        }
        Ok(Function {
            handle,
            module: Rc::clone(self),
        })
    }
}

impl Drop for Module {
    fn drop(&mut self) {
        let unloaded = self.context.bind().and_then(|_bound| {
            let driver = self.context.driver;
            // SAFETY: this is the last reference to the module, in its
            // context. Its kernels may still be queued or running, and the
            // unload relies on the driver waiting for them
            // (`gpu::launch::unloading_waits_for_queued_kernels`).
            let status = unsafe { (driver.table.cuModuleUnload)(self.handle) };
            driver.check(status, "cuModuleUnload")
        });
        if let Err(error) = unloaded {
            tracing::error!(%error, "leaking a CUDA module");
        }
    }
}

#[doc(hidden)]
pub struct Function {
    handle: CUfunction,
    module: Rc<Module>,
}

impl Function {
    /// # Safety
    ///
    /// The argument pointers must match the kernel ABI and remain valid
    /// until return. The launch must satisfy the kernel's safety contract.
    pub unsafe fn launch(
        &self,
        stream: Stream<'_>,
        grid: Grid,
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        let raw = stream.raw();
        if !Arc::ptr_eq(&self.module.context, &raw.context) {
            return Err(CudaError::Contract {
                operation: "cuLaunchKernel",
                violation: Violation::OtherContext,
            });
        }
        let _bound = raw.context.bind()?;
        let params = if args.is_empty() {
            ptr::null_mut()
        } else {
            args.as_mut_ptr()
        };
        // SAFETY: the function and stream belong to the bound context.
        // CUDA copies the argument values during this call. The caller
        // establishes the signature, bounds and device access lifetimes.
        let status = unsafe {
            (raw.driver().table.cuLaunchKernel)(
                self.handle,
                grid.blocks,
                1,
                1,
                grid.threads,
                1,
                1,
                0,
                raw.handle,
                params,
                ptr::null_mut(),
            )
        };
        raw.driver().check(status, "cuLaunchKernel")
    }
}
