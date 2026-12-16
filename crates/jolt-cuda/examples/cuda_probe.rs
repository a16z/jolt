//! Reports every CUDA device the driver exposes, and opens a context on each.
//! With `--bandwidth`, also measures pinned host-to-device and
//! device-to-host copy bandwidth on each device.
//!
//! Exit status: 0 when there is at least one device and each opens a context;
//! 2 when the driver or a device is unavailable (no `libcuda.so.1`, no
//! device, a target other than Linux); 1 on any other error.
//! `scripts/cuda-report.sh` records the output, and it and the CUDA workflow
//! check the status.

#![expect(clippy::print_stdout, reason = "the probe's output is its report")]

use std::env;
use std::process::ExitCode;

use jolt_cuda::{
    Context, ContextOptions, CudaError, Device, DeviceBuffer, ErrorClass, Lane, PinnedBuffer,
    Transfers,
};

const UNAVAILABLE: u8 = 2;
/// Bytes of each bandwidth copy.
const BANDWIDTH_BYTES: usize = 1 << 28;
/// Timed copies each way, after one untimed copy each way.
const BANDWIDTH_COPIES: u32 = 8;

fn main() -> ExitCode {
    let bandwidth = match env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => false,
        [flag] if flag == "--bandwidth" => true,
        _ => {
            println!("usage: cuda_probe [--bandwidth]");
            return ExitCode::FAILURE;
        }
    };
    match probe(bandwidth) {
        Ok(0) => {
            println!("error: the driver reports no CUDA device");
            ExitCode::from(UNAVAILABLE)
        }
        Ok(_) => ExitCode::SUCCESS,
        Err(error) => {
            println!("error: {error}");
            match error.class() {
                ErrorClass::Unavailable => ExitCode::from(UNAVAILABLE),
                ErrorClass::Setup | ErrorClass::Transient | ErrorClass::Fault => ExitCode::FAILURE,
            }
        }
    }
}

fn probe(bandwidth: bool) -> Result<u32, CudaError> {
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
        let context = Context::new(&device, &ContextOptions::default())?;
        println!("  context: ok");
        if bandwidth {
            measure_bandwidth(&context)?;
        }
    }
    Ok(count)
}

/// Copies between page-locked host memory and the device on the transfer
/// lane, and reports the rate each way from the context's transfer tally.
fn measure_bandwidth(context: &Context) -> Result<(), CudaError> {
    let transfer = context.stream(Lane::Transfer);
    let mut host = PinnedBuffer::<u8>::zeroed(context, BANDWIDTH_BYTES)?;
    let mut device = DeviceBuffer::<u8>::alloc(transfer, BANDWIDTH_BYTES)?;
    device.copy_in(transfer, 0, &host)?;
    device.copy_out(transfer, 0, &mut host)?;
    let before = context.transfers();
    for _ in 0..BANDWIDTH_COPIES {
        device.copy_in(transfer, 0, &host)?;
    }
    for _ in 0..BANDWIDTH_COPIES {
        device.copy_out(transfer, 0, &mut host)?;
    }
    let after = context.transfers();
    println!(
        "  pinned_h2d: {}",
        rate(&before.host_to_device, &after.host_to_device)
    );
    println!(
        "  pinned_d2h: {}",
        rate(&before.device_to_host, &after.device_to_host)
    );
    Ok(())
}

fn rate(before: &Transfers, after: &Transfers) -> String {
    let bytes = after.bytes.saturating_sub(before.bytes);
    let seconds = after.wall.saturating_sub(before.wall).as_secs_f64();
    format!(
        "{:.1} GB/s ({} copies of {} MiB)",
        bytes as f64 / seconds / 1e9,
        after.count.saturating_sub(before.count),
        BANDWIDTH_BYTES >> 20
    )
}
