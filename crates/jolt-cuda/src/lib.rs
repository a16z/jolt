//! Prover-only CUDA runtime for Jolt.
//!
//! The CUDA driver API is loaded from `libcuda.so.1` at run time, so building
//! needs no CUDA toolkit, and a machine without the driver gets an
//! [`ErrorClass::Unavailable`] error rather than a link or load failure. On
//! macOS and Windows nothing is loaded and every device query returns that
//! error; targets without dynamic loading, such as `wasm32`, are not
//! supported. The crate never enters a verifier dependency graph
//! (`scripts/check-gpu-isolation.sh`).
//!
//! [`Device`] enumerates devices and reads their [`DeviceDescriptor`]s; a
//! [`Context`] is a CUDA context owned by the thread that created it. Every
//! failure is a [`CudaError`] whose [`ErrorClass`] says what the caller may
//! do. Design: `specs/2585-cuda-scaffolding.md`.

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

mod context;
mod device;
mod error;
mod sys;

pub use context::Context;
pub use device::{ComputeCapability, Device, DeviceDescriptor, DriverVersion, PciAddress};
pub use error::{CudaError, DriverStatus, ErrorClass};
