use crate::analyze::ProgramSummary;
use crate::{default_target_dir, GuestElf, Program};
use common::constants::{
    DEFAULT_HEAP_SIZE, DEFAULT_MAX_INPUT_SIZE, DEFAULT_MAX_OUTPUT_SIZE,
    DEFAULT_MAX_TRUSTED_ADVICE_SIZE, DEFAULT_MAX_UNTRUSTED_ADVICE_SIZE, DEFAULT_STACK_SIZE,
    RAM_START_ADDRESS,
};
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_platform::FIELD_INLINE_MODULUS_ENV;
use jolt_program::execution::{ExecutionBackend, TraceError, TraceInputs, TraceOutput};
use jolt_program::{JoltProgram, ProgramError};
#[cfg(feature = "field-inline")]
use jolt_riscv::RV64IMAC_JOLT_FIELD_INLINE;
use jolt_riscv::{JoltInstructionProfile, JoltInstructionRow, RV64IMAC_JOLT_ALL_INLINES};
use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use tracer::emulator::memory::Memory;
#[cfg(feature = "field-inline")]
use tracer::instruction::field_inline::FIELD_INLINE_MODULUS;
use tracer::instruction::Cycle;
use tracer::AdviceTape;
use tracer::LazyTraceIterator;
use tracing::info;

/// The guest-crate feature that forwards `jolt-sdk/field-inline`.
#[cfg(feature = "field-inline")]
const FIELD_INLINE_GUEST_FEATURE: &str = "field-inline";

impl Program {
    pub fn new(guest: &str) -> Self {
        Self {
            guest: guest.to_string(),
            workspace_dir: None,
            cargo_config: Vec::new(),
            func: None,
            profile: None,
            instruction_profile: RV64IMAC_JOLT_ALL_INLINES,
            guest_features: Vec::new(),
            heap_size: DEFAULT_HEAP_SIZE,
            stack_size: DEFAULT_STACK_SIZE,
            max_input_size: DEFAULT_MAX_INPUT_SIZE,
            max_untrusted_advice_size: DEFAULT_MAX_UNTRUSTED_ADVICE_SIZE,
            max_trusted_advice_size: DEFAULT_MAX_TRUSTED_ADVICE_SIZE,
            max_output_size: DEFAULT_MAX_OUTPUT_SIZE,
            std: false,
            backtrace: Some("off".to_string()), // Default to off for minimal size
            elf: None,
            elf_compute_advice: None,
        }
    }

    pub fn set_std(&mut self, std: bool) {
        self.std = std;
    }

    /// Build the guest from `dir`, a directory inside the Cargo workspace that
    /// owns the guest package. If unset, the build runs in the caller's working
    /// directory, which must then be inside that workspace. Either way, a
    /// relative `JOLT_PATH` or target directory names a path under the
    /// caller's working directory.
    pub fn set_workspace_dir(&mut self, dir: PathBuf) {
        self.workspace_dir = Some(dir);
    }

    /// Pass `--config <key_value>` to the Cargo command that builds the guest.
    /// Cargo ranks its command line above the caller's environment and
    /// configuration files.
    pub fn add_cargo_config(&mut self, key_value: &str) {
        self.cargo_config.push(key_value.to_string());
    }

    pub fn set_func(&mut self, func: &str) {
        self.func = Some(func.to_string());
    }

    /// Set the cargo profile used to compile the guest.
    ///
    /// If unset, guest builds default to `--release`.
    /// If set, guest builds use `--profile <name>`.
    pub fn set_profile(&mut self, profile: &str) {
        self.profile = Some(profile.to_string());
    }

    pub fn set_instruction_profile(&mut self, profile: JoltInstructionProfile) {
        self.instruction_profile = profile;
    }

    pub fn instruction_profile(&self) -> JoltInstructionProfile {
        self.instruction_profile
    }

    pub fn add_guest_feature(&mut self, feature: &str) {
        if self.guest_features.iter().all(|known| known != feature) {
            self.guest_features.push(feature.to_string());
        }
    }

    #[cfg(feature = "field-inline")]
    pub fn enable_field_inline(&mut self) {
        self.set_instruction_profile(RV64IMAC_JOLT_FIELD_INLINE);
        self.add_guest_feature(FIELD_INLINE_GUEST_FEATURE);
    }

    /// Set backtrace mode for the guest build.
    ///
    /// This adds `--backtrace <mode>` to the cargo-jolt CLI.
    /// Valid modes: "off", "dwarf", "frame-pointers".
    pub fn set_backtrace(&mut self, mode: &str) {
        self.backtrace = Some(mode.to_string());
    }

    pub fn set_memory_config(&mut self, memory_config: MemoryConfig) {
        self.set_heap_size(memory_config.heap_size);
        self.set_stack_size(memory_config.stack_size);
        self.set_max_input_size(memory_config.max_input_size);
        self.set_max_trusted_advice_size(memory_config.max_trusted_advice_size);
        self.set_max_untrusted_advice_size(memory_config.max_untrusted_advice_size);
        self.set_max_output_size(memory_config.max_output_size);
    }

    pub fn set_heap_size(&mut self, len: u64) {
        self.heap_size = len;
    }

    pub fn set_stack_size(&mut self, len: u64) {
        self.stack_size = len;
    }

    pub fn set_max_input_size(&mut self, size: u64) {
        self.max_input_size = size;
    }

    pub fn set_max_trusted_advice_size(&mut self, size: u64) {
        self.max_trusted_advice_size = size;
    }

    pub fn set_max_untrusted_advice_size(&mut self, size: u64) {
        self.max_untrusted_advice_size = size;
    }

    pub fn set_max_output_size(&mut self, size: u64) {
        self.max_output_size = size;
    }

    /// Builds the guest into its own subdirectory of `target_dir`.
    ///
    /// `target_dir` must serve one workspace root only; see
    /// [`default_target_dir`].
    pub fn build(&mut self, target_dir: &str) {
        let default_features = self.guest_features.clone();
        let default_features = default_features
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        self.build_with_features(target_dir, &default_features);
    }

    #[tracing::instrument(skip_all, name = "Program::build_with_features")]
    #[expect(
        clippy::expect_used,
        reason = "the infallible host build API reports CLI and I/O failures by panicking"
    )]
    pub fn build_with_features(&mut self, target_dir: &str, extra_features: &[&str]) {
        if self.elf.is_none() {
            // With `workspace_dir` the child runs in another directory, where a
            // path relative to this process's directory names another file. A
            // bare command name is found on PATH and stays as it is.
            let from_here = |path: String| {
                if self.workspace_dir.is_none() {
                    return path;
                }
                std::path::absolute(&path)
                    .ok()
                    .and_then(|path| path.into_os_string().into_string().ok())
                    .expect("resolve a UTF-8 path against the working directory")
            };
            let mut jolt_cmd = std::env::var("JOLT_PATH").unwrap_or_else(|_| "jolt".to_string());
            if jolt_cmd.contains(std::path::is_separator) {
                jolt_cmd = from_here(jolt_cmd);
            }
            let target_dir = from_here(target_dir.to_string());
            let mut args = vec!["build".to_string()];

            args.push("-p".to_string());
            args.push(self.guest.clone());

            if self.std {
                args.push("--mode".to_string());
                args.push("std".to_string());
            }

            if let Some(mode) = &self.backtrace {
                args.push("--backtrace".to_string());
                args.push(mode.clone());
            }

            args.push("--stack-size".to_string());
            args.push(self.stack_size.to_string());
            args.push("--heap-size".to_string());
            args.push(self.heap_size.to_string());

            let mut features = self.guest_features.clone();
            for feature in extra_features {
                if features.iter().all(|known| known.as_str() != *feature) {
                    features.push((*feature).to_string());
                }
            }

            // Field-inline guests are compiled for the field the tracer
            // executes, which the SDK reads from the environment.
            #[cfg(feature = "field-inline")]
            let field_inline_modulus = features
                .iter()
                .any(|feature| feature == FIELD_INLINE_GUEST_FEATURE)
                .then_some(FIELD_INLINE_MODULUS.name());
            #[cfg(not(feature = "field-inline"))]
            let field_inline_modulus: Option<&str> = None;

            // Variants that compile to different ELFs get their own target dir:
            // the compute_advice build, and each field-inline proof field.
            let mut guest_target_dir = format!(
                "{}/{}-{}",
                target_dir,
                self.guest,
                self.func.as_deref().unwrap_or("")
            );
            if features.iter().any(|feature| feature == "compute_advice") {
                guest_target_dir.push_str("-compute-advice");
            }
            if let Some(modulus) = field_inline_modulus {
                guest_target_dir.push('-');
                guest_target_dir.push_str(modulus);
            }

            // Add separator for cargo passthrough args
            args.push("--".to_string());

            if let Some(profile) = &self.profile {
                args.push("--profile".to_string());
                args.push(profile.clone());
            } else {
                // --release goes after -- as a cargo argument
                args.push("--release".to_string());
            }

            // Pass --target-dir to cargo (not cargo-jolt)
            args.push("--target-dir".to_string());
            args.push(guest_target_dir.clone());

            // Always pass --features guest to enable the guest feature on the example package
            // (this is separate from the jolt-sdk features specified in the example's Cargo.toml)
            args.push("--features".to_string());
            let mut cargo_features = vec!["guest".to_string()];
            cargo_features.extend(features);
            args.push(cargo_features.join(","));

            for key_value in &self.cargo_config {
                args.push("--config".to_string());
                args.push(key_value.clone());
            }

            let cmd_line = compose_command_line(
                &jolt_cmd,
                &[],
                &args.iter().map(|s| s.as_str()).collect::<Vec<_>>(),
            );
            info!("\n{cmd_line}");

            let mut cmd = Command::new(&jolt_cmd);
            let _ = cmd.args(&args);
            if let Some(dir) = &self.workspace_dir {
                let _ = cmd.current_dir(dir);
            }

            // Under cargo-llvm-cov the riscv guest must not inherit host
            // coverage instrumentation: the injected RUSTC_WRAPPER (older
            // versions: RUSTFLAGS) fails the cross-compile — no
            // profiler_builtins for the guest target. Scrub only when the
            // coverage wrapper is actually active so deliberate guest
            // RUSTFLAGS and RUSTC_WRAPPER=sccache setups keep working.
            if std::env::var_os("CARGO_LLVM_COV").is_some() {
                let _ = cmd
                    .env_remove("RUSTFLAGS")
                    .env_remove("CARGO_ENCODED_RUSTFLAGS")
                    .env_remove("LLVM_PROFILE_FILE")
                    .env_remove("RUSTC_WRAPPER")
                    .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER")
                    .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER_RUSTFLAGS")
                    .env_remove("__CARGO_LLVM_COV_RUSTC_WRAPPER_CRATE_NAMES");
            }

            // Pass JOLT_FUNC_NAME if a specific function is set (for guest packages with multiple provable functions)
            if let Some(func) = &self.func {
                let _ = cmd.env("JOLT_FUNC_NAME", func);
            }

            // Other builds must not inherit a field selection from the caller.
            let _ = match field_inline_modulus {
                Some(modulus) => cmd.env(FIELD_INLINE_MODULUS_ENV, modulus),
                None => cmd.env_remove(FIELD_INLINE_MODULUS_ENV),
            };

            // WARNING: every `jolt build`, even one with nothing to recompile,
            // deletes and re-links the ELF. Builds of the same guest from other
            // processes share this directory, so the ELF is read under this
            // lock and never again by path.
            fs::create_dir_all(&guest_target_dir).expect("create the guest target directory");
            let build_lock = File::create(Path::new(&guest_target_dir).join(".jolt-build.lock"))
                .expect("open the guest build lock");
            build_lock.lock().expect("acquire the guest build lock");

            let output = cmd
                .output()
                .expect("failed to run jolt - make sure it's installed (cargo install --path .)");

            if !output.status.success() {
                let stderr = String::from_utf8_lossy(&output.stderr);
                if stderr.contains("does not contain this feature: compute_advice") {
                    info!("guest does not support compute_advice feature");
                    return;
                }
                let _ = io::stderr().write_all(&output.stderr);
                let output_msg = format!("::build command: \n{cmd_line}\n");
                let _ = io::stderr().write_all(output_msg.as_bytes());
                assert!(output.status.success(), "failed to compile guest with jolt");
            }

            let target_triple = if self.std {
                "riscv64imac-zero-linux-musl"
            } else {
                "riscv64imac-unknown-none-elf"
            };

            // ELF is built to guest_target_dir with standard cargo layout.
            let out_profile = profile_output_dir(self.profile.as_deref());
            let elf_path = PathBuf::from(&guest_target_dir)
                .join(target_triple)
                .join(out_profile)
                .join(&self.guest);

            let elf = GuestElf::read(elf_path).expect("read the built guest ELF");
            drop(build_lock);

            if cargo_features
                .iter()
                .any(|feature| feature == "compute_advice")
            {
                info!(
                    "Built compute_advice guest binary: {}",
                    elf.path().display()
                );
                self.elf_compute_advice = Some(elf);
            } else {
                info!("Built guest binary with jolt: {}", elf.path().display());
                self.elf = Some(elf);
            }
        }
    }

    pub fn get_elf_contents(&self) -> Option<Vec<u8>> {
        self.elf.as_ref().map(|elf| elf.bytes().to_vec())
    }

    pub fn get_elf_compute_advice_contents(&self) -> Option<Vec<u8>> {
        self.elf_compute_advice
            .as_ref()
            .map(|elf| elf.bytes().to_vec())
    }

    pub fn jolt_program(&mut self) -> Result<JoltProgram, ProgramError> {
        let elf = self.built_elf();
        let mut inline_provider = tracer::TracerInlineExpansionProvider::new();
        jolt_program::build_jolt_program_with_inline_provider(
            elf.bytes(),
            &mut inline_provider,
            self.instruction_profile,
        )
    }

    #[expect(
        clippy::expect_used,
        reason = "the infallible host decode API reports malformed programs by panicking"
    )]
    pub fn decode(&mut self) -> (Vec<JoltInstructionRow>, Vec<(u64, u8)>, u64, u64) {
        let program = self.jolt_program().expect("failed to build Jolt program");
        (
            program.expanded_bytecode,
            program.memory_init,
            program.program_end - RAM_START_ADDRESS,
            program.entry_address,
        )
    }

    /// `advice_tape` is the runtime advice tape a guest built without its
    /// `compute_advice` feature reads; `None` for a guest that reads none.
    pub fn trace_with_backend<B: ExecutionBackend>(
        &mut self,
        backend: &mut B,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
        advice_tape: Option<Vec<u8>>,
    ) -> Result<TraceOutput<B::Trace>, TraceError> {
        let program = self.jolt_program()?;
        let memory_config =
            self.memory_config_with_program_size(program.program_end - RAM_START_ADDRESS);
        program.trace_with(
            backend,
            TraceInputs::new(
                inputs.to_vec(),
                untrusted_advice.to_vec(),
                trusted_advice.to_vec(),
                memory_config,
            )
            .with_advice_tape(advice_tape),
        )
    }

    #[tracing::instrument(skip_all, name = "Program::trace")]
    #[expect(
        clippy::expect_used,
        reason = "the infallible host trace API reports build and decode failures by panicking"
    )]
    pub fn trace(
        &mut self,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
    ) -> (LazyTraceIterator, Vec<Cycle>, Memory, JoltDevice) {
        let elf = self.built_elf();
        let image = jolt_program::image::decode_elf(elf.bytes(), self.instruction_profile)
            .expect("program ELF decoding failed");
        let memory_config =
            self.memory_config_with_program_size(image.program_end - RAM_START_ADDRESS);

        let (lazy_trace, trace, memory, jolt_device, _advice_tape) = tracer::trace(
            elf.bytes(),
            Some(elf.path()),
            inputs,
            untrusted_advice,
            trusted_advice,
            &memory_config,
            None,
        );
        (lazy_trace, trace, memory, jolt_device)
    }

    /// Execute the program without materializing trace rows, returning the
    /// number of rows `trace` would have produced.
    #[tracing::instrument(skip_all, name = "Program::execute")]
    pub fn execute(
        &mut self,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
    ) -> usize {
        self.execute_with_output(inputs, untrusted_advice, trusted_advice, None)
            .0
    }

    /// Execute without storing trace rows, retaining the row count and device
    /// output so callers can check guest acceptance and panic status.
    /// `advice_tape` is as in [`Self::trace_with_backend`].
    #[tracing::instrument(skip_all, name = "Program::execute_with_output")]
    #[expect(
        clippy::expect_used,
        reason = "the infallible host execute API reports build and decode failures by panicking"
    )]
    pub fn execute_with_output(
        &mut self,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
        advice_tape: Option<Vec<u8>>,
    ) -> (usize, JoltDevice) {
        let elf = self.built_elf();
        let image = jolt_program::image::decode_elf(elf.bytes(), self.instruction_profile)
            .expect("program ELF decoding failed");
        let memory_config =
            self.memory_config_with_program_size(image.program_end - RAM_START_ADDRESS);

        let (trace_rows, device, _) = tracer::execute(
            elf.bytes(),
            Some(elf.path()),
            inputs,
            untrusted_advice,
            trusted_advice,
            &memory_config,
            advice_tape.map(AdviceTape::from_bytes),
        );
        (trace_rows, device)
    }

    #[tracing::instrument(skip_all, name = "Program::trace_to_file")]
    #[expect(
        clippy::expect_used,
        reason = "the infallible host trace API reports build and decode failures by panicking"
    )]
    pub fn trace_to_file(
        &mut self,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
        trace_file: &PathBuf,
    ) -> (Memory, JoltDevice) {
        let elf = self.built_elf();
        let image = jolt_program::image::decode_elf(elf.bytes(), self.instruction_profile)
            .expect("program ELF decoding failed");
        let memory_config =
            self.memory_config_with_program_size(image.program_end - RAM_START_ADDRESS);

        tracer::trace_to_file(
            elf.bytes(),
            Some(elf.path()),
            inputs,
            untrusted_advice,
            trusted_advice,
            &memory_config,
            trace_file,
        )
    }

    #[expect(
        clippy::expect_used,
        reason = "the infallible analysis API reports trace failures by panicking"
    )]
    pub fn trace_analyze(
        mut self,
        inputs: &[u8],
        untrusted_advice: &[u8],
        trusted_advice: &[u8],
    ) -> ProgramSummary {
        let (bytecode, init_memory_state, _, _) = self.decode();
        let mut backend = tracer::TracerBackend::new();
        let trace_output = self
            .trace_with_backend(&mut backend, inputs, untrusted_advice, trusted_advice, None)
            .expect("failed to trace program with default tracer backend");

        ProgramSummary {
            trace: trace_output.trace,
            bytecode,
            memory_init: init_memory_state,
            io_device: trace_output.device,
        }
    }

    fn memory_config_with_program_size(&self, program_size: u64) -> MemoryConfig {
        MemoryConfig {
            heap_size: self.heap_size,
            stack_size: self.stack_size,
            max_input_size: self.max_input_size,
            max_untrusted_advice_size: self.max_untrusted_advice_size,
            max_trusted_advice_size: self.max_trusted_advice_size,
            max_output_size: self.max_output_size,
            program_size: Some(program_size),
        }
    }

    #[expect(
        clippy::expect_used,
        reason = "a successful default-feature build always records its ELF"
    )]
    fn built_elf(&mut self) -> GuestElf {
        if self.elf.is_none() {
            self.build(&default_target_dir().to_string_lossy());
        }
        self.elf
            .clone()
            .expect("guest build did not produce an ELF")
    }
}

/// Directory name cargo writes artifacts to for `--profile <name>`.
///
/// The built-in `dev` and `test` profiles emit to `debug`, and `bench` emits to
/// `release`; custom profiles use their own name.
pub fn profile_output_dir(profile: Option<&str>) -> &str {
    match profile {
        None | Some("release" | "bench") => "release",
        Some("dev" | "test") => "debug",
        Some(custom) => custom,
    }
}

fn compose_command_line(program: &str, envs: &[(&str, String)], args: &[&str]) -> String {
    fn has_ctrl(s: &str) -> bool {
        s.chars()
            .any(|c| c.is_control() && !matches!(c, '\t' | '\n' | '\r'))
    }

    // ANSI-C ($'...') quoting for when control chars are present.
    fn quote_ansi_c(s: &str) -> String {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(s.len() + 3);
        out.push_str("$'");
        for c in s.chars() {
            match c {
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\\' => out.push_str("\\\\"),
                '\'' => out.push_str("\\'"),
                c if c.is_control() => {
                    let _ = write!(out, "\\x{:02x}", c as u32);
                }
                _ => out.push(c),
            }
        }
        out.push('\'');
        out
    }

    // Safe POSIX-style single-quote quoting (no expansions).
    fn sh_quote(s: &str) -> String {
        const SAFE: &str =
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_@%+=:,./-";
        if !s.is_empty() && s.chars().all(|c| SAFE.contains(c)) {
            s.to_string()
        } else {
            let mut out = String::with_capacity(s.len() + 2);
            out.push('\'');
            for ch in s.chars() {
                if ch == '\'' {
                    out.push_str("'\\''");
                } else {
                    out.push(ch);
                }
            }
            out.push('\'');
            out
        }
    }

    let mut parts = Vec::new();

    if !envs.is_empty() {
        parts.push("env".to_string());
        for &(k, ref v) in envs {
            let v = v.as_str();
            let q = if has_ctrl(v) {
                quote_ansi_c(v)
            } else {
                sh_quote(v)
            };
            parts.push(format!("{k}={q}"));
        }
    }

    parts.push(sh_quote(program));
    parts.extend(args.iter().map(|&a| {
        if has_ctrl(a) {
            quote_ansi_c(a)
        } else {
            sh_quote(a)
        }
    }));

    parts.join(" ")
}

#[cfg(test)]
mod tests {
    use super::profile_output_dir;

    #[test]
    fn builtin_profiles_map_to_cargo_output_dirs() {
        assert_eq!(profile_output_dir(None), "release");
        assert_eq!(profile_output_dir(Some("release")), "release");
        assert_eq!(profile_output_dir(Some("dev")), "debug");
        assert_eq!(profile_output_dir(Some("test")), "debug");
        assert_eq!(profile_output_dir(Some("bench")), "release");
        assert_eq!(profile_output_dir(Some("guest")), "guest");
    }
}
