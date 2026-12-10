//! Shared by the `gpu` modules of this crate's integration tests, each of
//! which declares it as `mod support;`.

use jolt_cuda::Device;

/// Device 0. Without a usable device this panics with the error
/// `cuda_probe` prints, so a GPU test fails rather than passes.
#[expect(clippy::panic, reason = "a GPU test without a device must fail")]
pub fn device() -> Device {
    Device::open(0).unwrap_or_else(|error| panic!("gpu:: tests need CUDA device 0: {error}"))
}
