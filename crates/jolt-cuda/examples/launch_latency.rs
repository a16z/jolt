#![expect(clippy::print_stdout, reason = "prints the latency measurement")]

#[path = "../tests/abi/mod.rs"]
pub mod abi;

use std::time::Instant;

use jolt_cuda::{Context, ContextOptions, CudaError, Device, Grid, Lane, Module};

use abi::TestKernels;

fn main() -> Result<(), CudaError> {
    const SAMPLES: u32 = 1000;
    let context = Context::new(&Device::open(0)?, &ContextOptions::default())?;
    let stream = context.stream(Lane::Compute);
    // SAFETY: nvcc built this fatbin against the generated test declarations.
    let kernels: TestKernels = unsafe {
        Module::load(
            &context,
            include_bytes!(concat!(env!("OUT_DIR"), "/runtime.fatbin")),
        )?
    };
    let sample = || {
        // SAFETY: empty has no parameters or memory accesses.
        unsafe { kernels.empty.launch(stream, Grid::new(1, 1))? };
        stream.synchronize()
    };
    sample()?;
    let start = Instant::now();
    for _ in 0..SAMPLES {
        sample()?;
    }
    let us = start.elapsed().as_secs_f64() * 1e6 / f64::from(SAMPLES);
    println!("empty kernel launch + sync: {us:.2} us (mean of {SAMPLES})");
    Ok(())
}
