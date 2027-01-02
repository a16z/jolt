use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;

fn main() -> Result<(), Box<dyn Error>> {
    let out_dir = PathBuf::from(env::var_os("OUT_DIR").ok_or("OUT_DIR not set")?);
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && env::var_os("CARGO_FEATURE_PROFILING").is_some()
        && env::var_os("CARGO_FEATURE_METAL").is_some()
    {
        // Fixed CFBundleIdentifier gives Metal a dedicated shader cache directory.
        let plist_path = out_dir.join("jolt-prover-info.plist");
        fs::write(
            &plist_path,
            concat!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n",
                "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n",
                "<plist version=\"1.0\">\n<dict>\n",
                "  <key>CFBundleIdentifier</key>\n  <string>com.a16z.jolt-prover</string>\n",
                "  <key>CFBundleVersion</key>\n  <string>1</string>\n",
                "</dict>\n</plist>\n",
            ),
        )?;
        for arg in [
            "-Wl,-sectcreate",
            "-Wl,__TEXT",
            "-Wl,__info_plist",
            &format!("-Wl,{}", plist_path.display()),
        ] {
            println!("cargo:rustc-link-arg-bin=jolt-prover={arg}");
        }
    }

    println!("cargo:rerun-if-env-changed=DEP_MIMALLOC_INCLUDE_DIR");
    let Some(include_dir) = env::var_os("DEP_MIMALLOC_INCLUDE_DIR") else {
        return Ok(());
    };
    let header_path = PathBuf::from(include_dir).join("mimalloc.h");
    println!("cargo:rerun-if-changed={}", header_path.display());
    let header = fs::read_to_string(&header_path)?;
    let declarations = header.split_whitespace().collect::<Vec<_>>().join(" ");
    for prototype in [
        "mi_decl_export long mi_option_get(mi_option_t option);",
        "mi_decl_export void mi_option_set_default(mi_option_t option, long value);",
    ] {
        if !declarations.contains(prototype) {
            return Err(format!("`{prototype}` not declared in {}", header_path.display()).into());
        }
    }
    let purge_delay = parse_option_discriminant(&header, "mi_option_purge_delay")
        .ok_or("mi_option_purge_delay not found in mimalloc.h")?;
    fs::write(
        out_dir.join("mimalloc_options.rs"),
        format!("const MI_OPTION_PURGE_DELAY: std::ffi::c_int = {purge_delay};\n"),
    )?;
    Ok(())
}

fn parse_option_discriminant(header: &str, target: &str) -> Option<i32> {
    let start = header.find("typedef enum mi_option_e")?;
    let body_start = header[start..].find('{')? + start + 1;
    let body_end = header[body_start..].find("} mi_option_t")? + body_start;
    let body = strip_c_comments(&header[body_start..body_end]);

    let mut next_value: i32 = 0;
    for raw_entry in body.split(',') {
        let entry = raw_entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (name, value) = match entry.split_once('=') {
            Some((lhs, rhs)) => {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if let Ok(explicit) = rhs.parse::<i32>() {
                    (lhs, explicit)
                } else {
                    // Legacy alias referencing an earlier enumerator (after `_mi_option_last`).
                    continue;
                }
            }
            None => (entry, next_value),
        };
        if name == target {
            return Some(value);
        }
        next_value = value.checked_add(1)?;
    }
    None
}

fn strip_c_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = String::with_capacity(source.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}
