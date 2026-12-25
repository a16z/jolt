use std::fs;
use std::path::Path;

fn main() {
    let embedded_bytecode_path = Path::new("src/embedded_bytecode.rs");
    if !embedded_bytecode_path.exists() {
        fs::write(embedded_bytecode_path,
            "use jolt_riscv::JoltInstructionRow;\npub static EMBEDDED_BYTECODE: &[JoltInstructionRow] = &[];\n").unwrap();
    }
    println!("cargo:rerun-if-changed=src/embedded_bytecode.rs");

    let embedded_bytes_path = Path::new("src/embedded_bytes.rs");

    if !embedded_bytes_path.exists() {
        let fallback_content = r#"pub static EMBEDDED_BYTES: &[u8] = &[];
pub static SETUP_DIGEST: Option<[u8; 64]> = None;"#;
        fs::write(embedded_bytes_path, fallback_content).unwrap();
        println!("cargo:warning=Created fallback embedded_bytes.rs with empty bytes");
    } else {
        println!("cargo:rerun-if-changed=src/embedded_bytes.rs");
    }

    let provable_macro_path = Path::new("src/provable_macro.rs");

    if !provable_macro_path.exists() {
        let fallback_content = r#"const RECORD_LIMITS: bounded::RecordLimits = bounded::RecordLimits {
    bytes: 16 * 1024 * 1024,
    allocation: 16 * 1024 * 1024,
};
macro_rules! provable_with_config {
    ($item: item) => {
        #[cfg_attr(feature = "guest", jolt::provable(
            input_error = 0,
            max_input_size = 4096,
            max_output_size = 4096,
            heap_size = 33554432,
            stack_size = 4096,
            max_trace_length = 16777216
        ))]
        $item
    };
}"#;
        fs::write(provable_macro_path, fallback_content).unwrap();
        println!("cargo:warning=Created fallback provable_macro.rs with default macro");
    } else {
        println!("cargo:rerun-if-changed=src/provable_macro.rs");
    }
}
