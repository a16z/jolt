#[path = "../tests/abi/mod.rs"]
pub mod abi;

use std::fs;
use std::io::Result;
use std::path::Path;

fn main() -> Result<()> {
    fs::write(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/kernels/generated.cuh"),
        abi::header(),
    )
}
