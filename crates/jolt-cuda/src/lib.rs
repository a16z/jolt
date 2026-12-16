//! Prover-only CUDA runtime for Jolt.
//!
//! The CUDA driver API is loaded from `libcuda.so.1` at run time, so the
//! default build needs no CUDA toolkit, and a machine without the driver
//! gets an [`ErrorClass::Unavailable`] error rather than a link or load
//! failure. On macOS and Windows nothing is loaded and every device query
//! returns that error; targets without dynamic loading, such as `wasm32`,
//! are not supported. The crate never enters a verifier dependency graph
//! (`scripts/check-gpu-isolation.sh`).
//!
//! [`Device`] enumerates devices and reads their [`DeviceDescriptor`]s; a
//! [`Context`] is a CUDA context owned by the thread that created it, with
//! one stream per [`Lane`]. A [`DeviceBuffer`] is device memory from the
//! context's stream-ordered pool, used only on the lane that owns it until
//! [`DeviceBuffer::hand_to`] moves it; host copies go through pageable
//! memory, a page-locked [`PinnedBuffer`], or a two-buffer [`Staging`], and
//! the context tallies them. A [`Fence`] is a recorded point on a lane that
//! any thread may wait on. [`kernels!`] declares a family of kernels with
//! typed launchers, and [`Module::load`] resolves it from a fatbin that
//! `jolt-cuda-build` compiled. [`DeviceGang`] runs a thread per worker, each
//! with its own context and installed [`GangService`]s. A [`CudaField`] has
//! matching device arithmetic under `include/jolt/field`, and
//! [`CudaField::read`] rejects a noncanonical value read back. Every failure
//! is a [`CudaError`] whose [`ErrorClass`] says what the caller may do.
//! Design: `specs/2585-cuda-scaffolding.md`.

#![deny(
    unsafe_code,
    clippy::arithmetic_side_effects,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::panic_in_result_fn,
    clippy::unreachable,
    clippy::unwrap_used
)]

mod field;
pub mod launch;

mod buffer;
mod context;
mod device;
mod error;
mod gang;
mod stream;
mod sys;

pub use field::{Bn254FrLimbs, CudaField};
pub use launch::{AbiType, DevicePtr, DevicePtrMut, Grid};

pub use buffer::{DeviceBuffer, Staging};
pub use context::{Context, ContextOptions, TransferTally, Transfers};
pub use device::{ComputeCapability, Device, DeviceDescriptor, DriverVersion, PciAddress};
pub use error::{CudaError, DriverStatus, ErrorClass, Violation, WorkerFailure};
pub use gang::{DeviceGang, GangService, ServiceFactory, ServiceHandle, WorkerId, WorkerResource};
pub use stream::{Fence, Lane, Stream};
pub use sys::{Module, PinnedBuffer};
