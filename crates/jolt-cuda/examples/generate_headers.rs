#[path = "../tests/abi/mod.rs"]
pub mod abi;

use std::fs;
use std::io::Result;
use std::path::Path;

fn main() -> Result<()> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for (path, contents) in abi::headers() {
        fs::write(root.join(path), contents)?;
    }
    Ok(())
}
