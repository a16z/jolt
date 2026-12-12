use std::env;
use std::fs;
use std::io::{Error, Result};
use std::path::PathBuf;

use jolt_cuda_build::Build;

// Keep the Rust type tokens in the table. Opaque handles and enums have
// distinct CUDA names even where their Rust representations coincide.
fn cpp_type(ty: &str) -> String {
    let ty = ty.trim();
    if let Some(inner) = ty.strip_prefix("*mut") {
        format!("{}*", cpp_type(inner))
    } else if let Some(inner) = ty.strip_prefix("*const") {
        format!("{} const*", cpp_type(inner))
    } else {
        ty.to_owned()
    }
}

macro_rules! driver_table {
    ($($symbol:ident: fn($($arg:ty),* $(,)?);)*) => {
        fn declarations() -> String {
            let mut source = String::from(
                "#define __CUDA_API_VERSION_INTERNAL\n#include <cuda.h>\n#include <type_traits>\n\
                 using c_uint = unsigned int; using c_int = int; using c_char = char;\n\
                 using c_void = void; using usize = size_t; using u8 = unsigned char;\n"
            );
            $(
                let args = [$(cpp_type(stringify!($arg))),*].join(", ");
                source.push_str(&format!(
                    "static_assert(std::is_same<decltype(&{0}), CUresult (CUDAAPI *)({args})>::value, \"{0}\");\n",
                    stringify!($symbol)
                ));
            )*
            source
        }
    };
}

include!("src/sys/table.rs");

fn main() -> Result<()> {
    let include = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("include");
    println!("cargo:include={}", include.display());
    println!("cargo:rerun-if-changed=src/sys/table.rs");
    let driver =
        PathBuf::from(env::var_os("OUT_DIR").ok_or_else(|| Error::other("missing OUT_DIR"))?)
            .join("driver.cpp");
    let source = declarations();
    if fs::read_to_string(&driver).as_ref().ok() != Some(&source) {
        fs::write(&driver, source)?;
    }
    Build::new("tests")
        .sources_in("tests/kernels")
        .include(include)
        .enabled(cfg!(feature = "gpu-tests"))
        .check_cpp(driver)
        .compile()
}
