use std::env;
use std::fs;
use std::io::{Error, Result};
use std::path::PathBuf;

use jolt_cuda_build::Build;

const PRELUDE: &str = "#define __CUDA_API_VERSION_INTERNAL
#include <cuda.h>
#include <type_traits>
using c_uint = unsigned int; using c_int = int; using c_char = char;
using c_void = void; using usize = size_t; using u8 = unsigned char;
using c_ulonglong = unsigned long long;
template <class T, bool = std::is_enum<T>::value> struct repr_of { using type = T; };
template <class T> struct repr_of<T, true> { using type = typename std::underlying_type<T>::type; };
";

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

// A Rust alias must be the C type cuda.h gives the name, or the underlying
// type of that enum. An opaque handle only has to be a pointer.
macro_rules! driver_types {
    ($($(#[$attr:meta])* $vis:vis $name:ident = $ty:ty;)*) => {
        fn types() -> String {
            let mut source = String::new();
            $(
                let (name, ty) = (stringify!($name), stringify!($ty));
                let same = if ty.starts_with('*') {
                    format!("std::is_pointer<{name}>::value")
                } else {
                    format!("std::is_same<repr_of<{name}>::type, {ty}>::value")
                };
                source.push_str(&format!("static_assert({same}, \"{name}\");\n"));
            )*
            source
        }
    };
}

macro_rules! driver_table {
    ($($symbol:ident: fn($($arg:ty),* $(,)?);)*) => {
        fn declarations() -> String {
            let mut source = String::new();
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
    let source = [PRELUDE, &types(), &declarations()].concat();
    // The helper recompiles a source newer than its last compile, so an
    // unchanged file keeps its timestamp.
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
