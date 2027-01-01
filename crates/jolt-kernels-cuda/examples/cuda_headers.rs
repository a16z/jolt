use std::io::Result;
#[path = "../tests/headers.rs"]
mod headers;

fn main() -> Result<()> {
    std::env::set_current_dir(env!("CARGO_MANIFEST_DIR"))?;
    for (path, contents) in headers::headers() {
        std::fs::write(path, contents)?;
    }
    Ok(())
}
