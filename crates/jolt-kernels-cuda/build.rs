use jolt_cuda_build::Build;
use std::io::Result;

fn main() -> Result<()> {
    Build::new("jolt-kernels-cuda")
        .enabled(cfg!(feature = "cuda"))
        .compile()
}
