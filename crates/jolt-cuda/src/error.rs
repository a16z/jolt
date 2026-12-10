use std::fmt::{Display, Formatter, Result as FmtResult};

use thiserror::Error;

use crate::sys::{
    CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE, CUDA_ERROR_DEVICE_NOT_LICENSED,
    CUDA_ERROR_DEVICE_UNAVAILABLE, CUDA_ERROR_INVALID_DEVICE, CUDA_ERROR_NO_DEVICE,
    CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_STUB_LIBRARY, CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
    CUDA_ERROR_SYSTEM_NOT_READY,
};

/// What a caller may do after a [`CudaError`].
///
/// The runtime classifies; it never falls back or retries on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorClass {
    /// No usable driver or device. Use a CPU backend.
    Unavailable,
    /// The driver refused a request for a reason outside the work itself,
    /// such as device memory another process took, and the context stays
    /// usable. Fail the proof; it may be proved again on the GPU or the CPU.
    Transient,
    /// The device or the work failed: an illegal or misaligned address, a
    /// launch failure or timeout, an uncorrectable ECC error, or any status
    /// this crate does not single out. Fail the proof, and never retry it on
    /// the device silently; it may be proved again on the CPU.
    Fault,
}

/// A `CUresult` other than `CUDA_SUCCESS`, with the driver's name and
/// description of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DriverStatus {
    pub code: u32,
    /// From `cuGetErrorName`, e.g. `CUDA_ERROR_OUT_OF_MEMORY`; `None` when the
    /// driver does not know the code.
    pub name: Option<&'static str>,
    /// From `cuGetErrorString`.
    pub description: Option<&'static str>,
}

impl DriverStatus {
    pub fn class(&self) -> ErrorClass {
        match self.code {
            CUDA_ERROR_STUB_LIBRARY
            | CUDA_ERROR_DEVICE_UNAVAILABLE
            | CUDA_ERROR_NO_DEVICE
            | CUDA_ERROR_INVALID_DEVICE
            | CUDA_ERROR_DEVICE_NOT_LICENSED
            | CUDA_ERROR_SYSTEM_NOT_READY
            | CUDA_ERROR_SYSTEM_DRIVER_MISMATCH
            | CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE => ErrorClass::Unavailable,
            CUDA_ERROR_OUT_OF_MEMORY => ErrorClass::Transient,
            _ => ErrorClass::Fault,
        }
    }
}

impl Display for DriverStatus {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        match (self.name, self.description) {
            (Some(name), Some(description)) => write!(f, "{name} ({}): {description}", self.code),
            (Some(name), None) => write!(f, "{name} ({})", self.code),
            (None, _) => write!(f, "CUresult {}", self.code),
        }
    }
}

/// A failure of the CUDA runtime. Every variant has an [`ErrorClass`].
#[derive(Debug, Error)]
pub enum CudaError {
    /// Not Linux, or `libcuda.so.1` or one of the driver entry points this
    /// crate uses is missing.
    #[error("CUDA driver unavailable: {reason}")]
    NoDriver { reason: String },

    /// `cuInit` failed. It can report an error left by earlier asynchronous
    /// work in the process, so the status decides the class. The next call
    /// that needs the driver calls `cuInit` again.
    #[error("cuInit failed: {status}")]
    Init { status: DriverStatus },

    #[error("no CUDA device has ordinal {ordinal}; the driver reports {count}")]
    NoDevice { ordinal: u32, count: u32 },

    /// `cuCtxCreate_v2` failed with `status` on a device whose compute mode
    /// is `CU_COMPUTEMODE_PROHIBITED`, so no context can be created on it.
    #[error(
        "cuCtxCreate_v2 failed: {status}; CUDA device {ordinal} is in compute-prohibited mode"
    )]
    ComputeModeProhibited { ordinal: u32, status: DriverStatus },

    /// A driver call failed. `operation` is the call's exported symbol,
    /// followed by the attribute for `cuDeviceGetAttribute`.
    #[error("{operation} failed: {status}")]
    Driver {
        operation: &'static str,
        status: DriverStatus,
    },
}

impl CudaError {
    pub fn class(&self) -> ErrorClass {
        match self {
            Self::NoDriver { .. } | Self::NoDevice { .. } | Self::ComputeModeProhibited { .. } => {
                ErrorClass::Unavailable
            }
            Self::Init { status } | Self::Driver { status, .. } => status.class(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Codes and names from `cuda.h` (CUDA 12.8), with the class the error
    /// model in `specs/2585-cuda-scaffolding.md` gives each, whether `cuInit`
    /// or a later call returns it.
    #[test]
    fn driver_statuses_have_the_specified_class() {
        let header = [
            ("CUDA_ERROR_STUB_LIBRARY", 34, ErrorClass::Unavailable),
            ("CUDA_ERROR_DEVICE_UNAVAILABLE", 46, ErrorClass::Unavailable),
            ("CUDA_ERROR_NO_DEVICE", 100, ErrorClass::Unavailable),
            ("CUDA_ERROR_INVALID_DEVICE", 101, ErrorClass::Unavailable),
            (
                "CUDA_ERROR_DEVICE_NOT_LICENSED",
                102,
                ErrorClass::Unavailable,
            ),
            ("CUDA_ERROR_SYSTEM_NOT_READY", 802, ErrorClass::Unavailable),
            (
                "CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
                803,
                ErrorClass::Unavailable,
            ),
            (
                "CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE",
                804,
                ErrorClass::Unavailable,
            ),
            ("CUDA_ERROR_OUT_OF_MEMORY", 2, ErrorClass::Transient),
            ("CUDA_ERROR_INVALID_VALUE", 1, ErrorClass::Fault),
            ("CUDA_ERROR_NOT_INITIALIZED", 3, ErrorClass::Fault),
            ("CUDA_ERROR_ECC_UNCORRECTABLE", 214, ErrorClass::Fault),
            ("CUDA_ERROR_INVALID_CONTEXT", 201, ErrorClass::Fault),
            ("CUDA_ERROR_ILLEGAL_ADDRESS", 700, ErrorClass::Fault),
            ("CUDA_ERROR_LAUNCH_TIMEOUT", 702, ErrorClass::Fault),
            ("CUDA_ERROR_MISALIGNED_ADDRESS", 716, ErrorClass::Fault),
            ("CUDA_ERROR_LAUNCH_FAILED", 719, ErrorClass::Fault),
            ("CUDA_ERROR_UNKNOWN", 999, ErrorClass::Fault),
        ];
        for (name, code, class) in header {
            let status = DriverStatus {
                code,
                name: None,
                description: None,
            };
            let init = CudaError::Init { status };
            let call = CudaError::Driver {
                operation: "cuCtxCreate_v2",
                status,
            };
            assert_eq!(init.class(), class, "cuInit: {name} ({code})");
            assert_eq!(call.class(), class, "call: {name} ({code})");
        }
    }
}
