//! Reports every CUDA device the driver exposes, and opens a context on each.
//!
//! Exit status: 0 when there is at least one device and each opens a context;
//! 2 when the driver or a device is unavailable (no `libcuda.so.1`, no
//! device, a target other than Linux); 1 on any other error.
//! `scripts/cuda-report.sh` and the CUDA workflow read both the output and
//! the status.

#![expect(clippy::print_stdout, reason = "the probe's output is its report")]

use std::process::ExitCode;

use jolt_cuda::{Context, CudaError, Device, ErrorClass};

const UNAVAILABLE: u8 = 2;

fn main() -> ExitCode {
    match probe() {
        Ok(0) => {
            println!("error: the driver reports no CUDA device");
            ExitCode::from(UNAVAILABLE)
        }
        Ok(_) => ExitCode::SUCCESS,
        Err(error) => {
            println!("error: {error}");
            match error.class() {
                ErrorClass::Unavailable => ExitCode::from(UNAVAILABLE),
                ErrorClass::Transient | ErrorClass::Fault => ExitCode::FAILURE,
            }
        }
    }
}

/// Prints each device's descriptor and returns the number of devices.
fn probe() -> Result<u32, CudaError> {
    let count = Device::count()?;
    println!("devices: {count}");
    for ordinal in 0..count {
        let device = Device::open(ordinal)?;
        let descriptor = device.descriptor();
        println!("device {ordinal}: {}", descriptor.name);
        println!("  compute_capability: {}", descriptor.compute_capability);
        println!("  sm_count: {}", descriptor.sm_count);
        println!("  total_memory: {}", descriptor.total_memory);
        println!("  pci: {}", descriptor.pci);
        println!(
            "  memory_pools_supported: {}",
            descriptor.memory_pools_supported
        );
        println!("  driver_version: {}", descriptor.driver_version);
        let _context = Context::new(&device)?;
        println!("  context: ok");
    }
    Ok(count)
}
