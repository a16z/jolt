use std::fmt::{Display, Formatter, Result as FmtResult};
use std::io::Error as IoError;

use thiserror::Error;

use crate::device::ComputeCapability;
use crate::gang::WorkerId;
use crate::stream::Lane;
use crate::sys::{
    CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE, CUDA_ERROR_DEVICE_NOT_LICENSED,
    CUDA_ERROR_DEVICE_UNAVAILABLE, CUDA_ERROR_INVALID_DEVICE, CUDA_ERROR_NO_DEVICE,
    CUDA_ERROR_OUT_OF_MEMORY, CUDA_ERROR_STUB_LIBRARY, CUDA_ERROR_SYSTEM_DRIVER_MISMATCH,
    CUDA_ERROR_SYSTEM_NOT_READY,
};

/// What a caller may do after a [`CudaError`].
///
/// Ordered from least to most severe for [`DeviceGang`](crate::DeviceGang)
/// failure selection. The runtime never falls back or retries on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ErrorClass {
    /// No usable driver or device, a module built without device code, or a
    /// gang worker thread the system would not start. Use a CPU backend.
    Unavailable,
    /// The module or a required symbol could not be loaded, whatever status
    /// the driver gave. Report the setup failure and use a CPU backend.
    Setup,
    /// The driver refused a request for a reason outside the work itself,
    /// such as device memory another process took, and the context stays
    /// usable. Fail the proof; it may be proved again on the GPU or the CPU.
    Transient,
    /// The device or the work failed: an illegal or misaligned address, a
    /// launch failure or timeout, an uncorrectable ECC error, a call that
    /// broke the runtime's contract, page-locked memory the driver returned
    /// unusable, a staging a failed wait abandoned, a field element the
    /// device returned in noncanonical form, a gang worker that panicked or
    /// stopped, a call on a retired gang, or any status this crate does not
    /// single out. Fail the proof, and never retry it on the device
    /// silently; it may be proved again on the CPU.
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
    /// followed by the attribute for `cuDeviceGetAttribute` and the pool
    /// attributes. A gang retired by a sticky status reports that status
    /// from every later call with the operation `earlier CUDA wave`.
    #[error("{operation} failed: {status}")]
    Driver {
        operation: &'static str,
        status: DriverStatus,
    },

    /// The module image is empty: `jolt-cuda-build` wrote it without running
    /// nvcc, because its crate's device-code feature was off.
    #[error("the CUDA module image is empty: its crate was built without device code")]
    NoDeviceCode,

    /// `cuModuleLoadData` failed. Unlike [`Init`](Self::Init), this and
    /// [`KernelLookup`](Self::KernelLookup) are `Setup` whatever the status:
    /// invariant 12 of `specs/2585-cuda-scaffolding.md` has a backend load
    /// its modules while it is constructed, before any proof work, where the
    /// caller's recourse for every status is a CPU backend.
    #[error("loading CUDA module failed: {status}")]
    ModuleLoad { status: DriverStatus },

    /// `cuModuleGetFunction` failed for the symbol `name`.
    #[error("resolving CUDA kernel {name} failed: {status}")]
    KernelLookup { name: String, status: DriverStatus },

    /// The device cannot allocate from stream-ordered memory pools
    /// (`CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED` is 0), which every
    /// [`DeviceBuffer`](crate::DeviceBuffer) needs.
    #[error("CUDA device {ordinal} does not support stream-ordered memory pools")]
    NoMemoryPools { ordinal: u32 },

    #[error(
        "CUDA device {ordinal} has compute capability {capability}, need {} or later",
        ComputeCapability::FLOOR
    )]
    UnsupportedDevice {
        ordinal: u32,
        capability: ComputeCapability,
    },

    /// A call broke the runtime's contract, and enqueued nothing.
    #[error("{operation}: {violation}")]
    Contract {
        operation: &'static str,
        violation: Violation,
    },

    #[error("device returned a noncanonical {field} element")]
    InvalidReadback { field: &'static str },

    /// `cuMemHostAlloc` succeeded but returned a null pointer or one not
    /// aligned for the element type.
    #[error("cuMemHostAlloc returned address {address:#x}, which is null or not aligned to {align} bytes")]
    UnusablePinnedMemory { address: usize, align: usize },

    /// A staged copy may have been enqueued, but neither an event after it
    /// nor waiting for its lane could order it, so the device may still read
    /// the half of the [`Staging`](crate::Staging) it copies from. That half
    /// is never written or freed again, and every later upload through the
    /// staging fails without enqueueing anything: with this error once the
    /// upload's contract checks pass.
    #[error("a staged copy could not be waited for, so its staging is abandoned")]
    StagingAbandoned,

    #[error("could not start a CUDA gang worker: {source}")]
    WorkerSpawn { source: IoError },

    #[error("CUDA gang worker panicked or stopped without replying")]
    WorkerStopped,

    #[error("CUDA gang already retired after a failure")]
    GangRetired,

    /// All failures from one startup, installation or request wave. The
    /// most severe class wins, breaking ties by lowest worker index. Keep
    /// the others because any one of them can be a driver failure that
    /// every later CUDA call in the process repeats (the "Sticky errors" of
    /// `specs/2585-cuda-scaffolding.md`).
    #[error("{primary}")]
    Wave {
        #[source]
        primary: Box<WorkerFailure>,
        others: Vec<WorkerFailure>,
    },
}

#[derive(Debug, Error)]
#[error("CUDA gang worker {} (device {}): {source}", worker.index, worker.ordinal)]
pub struct WorkerFailure {
    pub worker: WorkerId,
    #[source]
    pub source: CudaError,
}

/// How a call broke the runtime's contract. Each is a bug in the caller,
/// classed [`ErrorClass::Fault`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum Violation {
    /// A kernel's symbol, its name with any family suffix, is not a C string.
    #[error("kernel name contains a NUL byte")]
    InvalidName,
    /// A buffer was used on a lane other than the one that owns it.
    #[error("the buffer belongs to the {owner:?} lane, not the {lane:?} lane")]
    WrongLane { owner: Lane, lane: Lane },
    /// A buffer, staging or module was used with a stream of another context.
    #[error("the argument or module belongs to another context")]
    OtherContext,
    /// Bytes `[offset, offset + len)` do not lie inside a buffer of
    /// `capacity` bytes.
    #[error("bytes {offset}..{offset} + {len} lie outside a {capacity}-byte buffer")]
    OutOfBounds {
        offset: usize,
        len: usize,
        capacity: usize,
    },
    /// A copy between buffers of different lengths, in elements.
    #[error("the source holds {from} elements and the destination {to}")]
    LengthMismatch { from: usize, to: usize },
    /// `len` elements of `element_bytes` bytes overflow `usize`.
    #[error("{len} elements of {element_bytes} bytes overflow usize")]
    TooLarge { len: usize, element_bytes: usize },
    /// A grid dimension or kernel argument of `len` exceeds the `u32` that a
    /// launch passes.
    #[error("a launch dimension of {len} does not fit in 32 bits")]
    LaunchDimension { len: usize },
    #[error("a gang needs 1, 2, 4 or 8 workers, got {workers}")]
    GangSize { workers: usize },
    #[error("a wave needs one request per worker, got {requests} for {workers} workers")]
    WaveSize { requests: usize, workers: usize },
    #[error("the service is not installed on this gang")]
    UnknownService,
    #[error("the requested allocation is absent from this worker")]
    MissingAllocation,
}

impl CudaError {
    /// True for each status that CUDA 12.8's cuda.h documents as requiring
    /// the process to be terminated and relaunched. A wave can report one
    /// behind a different primary failure.
    pub fn is_sticky(&self) -> bool {
        self.sticky_status().is_some()
    }

    pub(crate) fn sticky_status(&self) -> Option<DriverStatus> {
        match self {
            Self::Wave { primary, others } => primary.source.sticky_status().or_else(|| {
                others
                    .iter()
                    .find_map(|failure| failure.source.sticky_status())
            }),
            Self::Init { status }
            | Self::Driver { status, .. }
            | Self::ComputeModeProhibited { status, .. }
            | Self::ModuleLoad { status }
            | Self::KernelLookup { status, .. }
                if matches!(status.code, 226 | 700 | 702 | 714..=719 | 721 | 810 | 911) =>
            {
                Some(*status)
            }
            _ => None,
        }
    }

    pub fn class(&self) -> ErrorClass {
        match self {
            Self::Wave { primary, .. } => primary.source.class(),
            Self::WorkerStopped | Self::GangRetired => ErrorClass::Fault,
            Self::WorkerSpawn { .. }
            | Self::NoDriver { .. }
            | Self::NoDevice { .. }
            | Self::ComputeModeProhibited { .. }
            | Self::UnsupportedDevice { .. }
            | Self::NoMemoryPools { .. }
            | Self::NoDeviceCode => ErrorClass::Unavailable,
            Self::ModuleLoad { .. } | Self::KernelLookup { .. } => ErrorClass::Setup,
            Self::Init { status } | Self::Driver { status, .. } => status.class(),
            Self::InvalidReadback { .. }
            | Self::Contract { .. }
            | Self::UnusablePinnedMemory { .. }
            | Self::StagingAbandoned => ErrorClass::Fault,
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

    /// The order `DeviceGang` ranks a wave's failures by, as the README's
    /// "Worker gangs" section gives it.
    #[test]
    fn classes_rank_from_least_to_most_severe() {
        let classes = [
            ErrorClass::Unavailable,
            ErrorClass::Setup,
            ErrorClass::Transient,
            ErrorClass::Fault,
        ];
        assert!(classes.is_sorted_by(|lesser, greater| lesser < greater));
    }

    /// The statuses whose cuda.h (CUDA 12.8) description says the process
    /// must be terminated and relaunched are sticky in every variant that
    /// carries a status, and no other status up to `CUDA_ERROR_UNKNOWN` is.
    #[test]
    fn restart_statuses_are_sticky() {
        let restart = [226, 700, 702, 714, 715, 716, 717, 718, 719, 721, 810, 911];
        for code in 0..=999 {
            let status = DriverStatus {
                code,
                name: None,
                description: None,
            };
            let errors = [
                CudaError::Init { status },
                CudaError::ComputeModeProhibited { ordinal: 0, status },
                CudaError::Driver {
                    operation: "cuLaunchKernel",
                    status,
                },
                CudaError::ModuleLoad { status },
                CudaError::KernelLookup {
                    name: "absent".to_owned(),
                    status,
                },
            ];
            for error in errors {
                assert_eq!(error.is_sticky(), restart.contains(&code), "{error}");
            }
        }
    }

    /// The classes that variants fix themselves, whatever status they
    /// carry, as the README's Errors table gives them.
    #[test]
    fn runtime_errors_have_the_specified_class() {
        // `CUDA_ERROR_NO_BINARY_FOR_GPU` and `CUDA_ERROR_NOT_FOUND`.
        let [no_binary, not_found] = [209, 500].map(|code| DriverStatus {
            code,
            name: None,
            description: None,
        });
        let errors = [
            (
                CudaError::NoMemoryPools { ordinal: 0 },
                ErrorClass::Unavailable,
            ),
            (CudaError::NoDeviceCode, ErrorClass::Unavailable),
            (
                CudaError::UnsupportedDevice {
                    ordinal: 0,
                    capability: ComputeCapability { major: 7, minor: 0 },
                },
                ErrorClass::Unavailable,
            ),
            (
                CudaError::ModuleLoad { status: no_binary },
                ErrorClass::Setup,
            ),
            (
                CudaError::KernelLookup {
                    name: "absent".to_owned(),
                    status: not_found,
                },
                ErrorClass::Setup,
            ),
            (
                CudaError::Contract {
                    operation: "DeviceBuffer::copy_in",
                    violation: Violation::WrongLane {
                        owner: Lane::Compute,
                        lane: Lane::Transfer,
                    },
                },
                ErrorClass::Fault,
            ),
            (
                CudaError::UnusablePinnedMemory {
                    address: 0,
                    align: 8,
                },
                ErrorClass::Fault,
            ),
            (CudaError::StagingAbandoned, ErrorClass::Fault),
            (
                CudaError::WorkerSpawn {
                    source: IoError::other("thread limit reached"),
                },
                ErrorClass::Unavailable,
            ),
            (CudaError::GangRetired, ErrorClass::Fault),
        ];
        for (error, class) in errors {
            assert_eq!(error.class(), class, "{error}");
        }
    }
}
