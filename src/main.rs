mod build_wasm;

use std::{
    fs::{self, File},
    hash::{DefaultHasher, Hash, Hasher},
    io::Write,
    path::{Path, PathBuf},
    process::{exit, Command},
};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use jolt_sdk::host::profile_output_dir;
use log::{debug, info};
use object::build::{elf::Builder, Id};
use object::elf::{SHF_EXECINSTR, STB_LOCAL, STT_NOTYPE};
use rand::prelude::SliceRandom;
use sysinfo::System;

use build_wasm::build_wasm;
use zeroos_build::cmds::{
    build::{BacktraceMode, TARGET_NO_STD, TARGET_STD},
    BuildArgs, StdMode,
};
use zeroos_build::spec::TargetRenderOptions;

static LINKER_TEMPLATE: &str = include_str!("linker.ld.template");

#[derive(Parser)]
#[command(version = version(), about, long_about = None)]
struct Cli {
    #[command(subcommand)]
    command: JoltCommand,
}

#[derive(Subcommand)]
enum JoltCommand {
    /// Creates a new Jolt project with the specified name
    New {
        /// Project name
        name: String,
        /// Whether to generate WASM compatible files
        #[arg(short, long)]
        wasm: bool,
        /// Generate project with zero-knowledge (PrivateInput + BlindFold) support
        #[arg(long)]
        zk: bool,
    },

    /// Build a guest program for Jolt zkVM
    Build(JoltBuildArgs),

    /// Run an ELF binary on the Jolt emulator
    Run(RunArgs),

    /// Generate target specs or linker scripts
    #[command(subcommand)]
    Generate(GenerateCmd),

    /// Handles preprocessing and generates WASM compatible files
    BuildWasm,
}

#[derive(clap::Subcommand, Debug)]
enum GenerateCmd {
    /// Generate a custom target specification JSON file
    Target(JoltGenerateTargetArgs),

    /// Generate a linker script with custom memory layout
    Linker(JoltGenerateLinkerArgs),
}

#[derive(clap::Args, Debug)]
struct JoltBuildArgs {
    #[command(flatten)]
    base: BuildArgs,
}

#[derive(clap::Args, Debug)]
struct RunArgs {
    /// Path to the ELF binary to run
    #[arg(value_name = "BINARY")]
    binary: PathBuf,

    /// Path to jolt-emu binary (defaults to searching PATH, then common locations)
    #[arg(long, env = "JOLT_EMU_PATH")]
    jolt_emu: Option<PathBuf>,

    /// Additional arguments to pass to jolt-emu
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub emu_args: Vec<String>,
}

#[derive(clap::Args, Debug)]
struct JoltGenerateTargetArgs {
    #[command(flatten)]
    base: zeroos_build::cmds::GenerateTargetArgs,

    #[arg(long, short = 'o')]
    output: Option<PathBuf>,
}

#[derive(clap::Args, Debug)]
struct JoltGenerateLinkerArgs {
    #[command(flatten)]
    base: zeroos_build::cmds::GenerateLinkerArgs,

    #[arg(long, short = 'o', default_value = "linker.ld")]
    output: PathBuf,
}

fn version() -> &'static str {
    concat!(
        env!("CARGO_PKG_VERSION"),
        " (",
        env!("GIT_SHORT_HASH"),
        " ",
        env!("GIT_DATE"),
        ")"
    )
}

fn main() {
    env_logger::Builder::from_default_env()
        .format_timestamp(None)
        .format_module_path(false)
        .init();

    debug!("jolt starting");

    let cli = Cli::parse();
    let result = match cli.command {
        JoltCommand::New { name, wasm, zk } => {
            create_project(name, wasm, zk);
            Ok(())
        }
        JoltCommand::Build(args) => build_command(args),
        JoltCommand::Run(args) => run_command(args),
        JoltCommand::Generate(gen_cmd) => match gen_cmd {
            GenerateCmd::Target(args) => generate_target_command(args),
            GenerateCmd::Linker(args) => generate_linker_command(args),
        },
        JoltCommand::BuildWasm => {
            build_wasm();
            Ok(())
        }
    };

    if let Err(e) = result {
        eprintln!("Error: {e:#}");
        exit(1);
    }
}

fn guest_opt_flag() -> String {
    let level = std::env::var("JOLT_GUEST_OPT").unwrap_or_else(|_| "3".to_string());
    match level.as_str() {
        "0" | "1" | "2" | "3" | "s" | "z" => {}
        _ => panic!("Invalid JOLT_GUEST_OPT value: {level}. Allowed values are 0, 1, 2, 3, s, z"),
    }
    format!("-Copt-level={level}")
}

fn build_command(args: JoltBuildArgs) -> Result<()> {
    debug!("build_command: {args:?}");

    let workspace_root = zeroos_build::cmds::find_workspace_root()?;
    debug!("workspace_root: {}", workspace_root.display());

    let linker_tpl = LINKER_TEMPLATE.to_string();

    let fully = args.base.mode == StdMode::Std || args.base.fully;

    let toolchain_paths = if args.base.mode == StdMode::Std || fully {
        let tc_cfg = zeroos_build::toolchain::ToolchainConfig::default();
        let install_cfg = zeroos_build::toolchain::InstallConfig::default();
        let paths = zeroos_build::toolchain::get_or_install_or_build_toolchain(
            args.base.musl_lib_path.clone(),
            args.base.gcc_lib_path.clone(),
            &tc_cfg,
            &install_cfg,
            fully,
        )
        .map(|p| (p.musl_lib, p.gcc_lib))
        .map_err(|e| anyhow::anyhow!("Toolchain setup failed: {e}"))?;
        Some(paths)
    } else {
        None
    };

    let opt_flag = guest_opt_flag();

    // rustc does not track -T contents. Keep these rendering inputs in sync with
    // zeroos-build's LinkerConfig construction and private backtrace resolution.
    let mut linker_inputs = DefaultHasher::new();
    [
        LINKER_TEMPLATE,
        &args.base.memory_origin,
        &args.base.memory_size,
        &args.base.stack_size,
        &args.base.heap_size,
        &format!("{:?}", args.base.mode),
        &format!("{:?}", args.base.backtrace),
    ]
    .hash(&mut linker_inputs);
    let linker_cfg = format!(
        "--cfg=jolt_linker_inputs=\"{:016x}\"",
        linker_inputs.finish()
    );

    let backtrace_via_env = std::env::var("JOLT_BACKTRACE")
        .map(|v| !v.is_empty() && v != "0")
        .unwrap_or(false);

    let force_frame_pointers = matches!(
        args.base.backtrace,
        BacktraceMode::Dwarf | BacktraceMode::FramePointers
    );

    let preserve_debuginfo = backtrace_via_env
        || force_frame_pointers
        || match args.base.backtrace {
            BacktraceMode::Auto => cargo_profile(&args.base.cargo_args) == "dev",
            _ => false,
        };

    let mut jolt_rustflags: Vec<&str> = vec![
        "-Cpasses=lower-atomic",
        "-Cpanic=abort",
        &opt_flag,
        // Disable MachineOutliner: generates broken call patterns on RISC-V (infinite loops).
        "-Cllvm-args=-enable-machine-outliner=never",
        // Inline constant-size copies and fills up to 32 stores. LLVM's RISC-V
        // defaults call libc instead, whose routines move data in sub-word
        // accesses that each cost a multi-row sequence in the trace.
        "-Cllvm-args=-max-store-memcpy=32",
        "-Cllvm-args=-max-store-memset=32",
        "--cfg=getrandom_backend=\"custom\"",
        &linker_cfg,
    ];

    if args.base.mode == StdMode::Std {
        // Rust 1.95 gates generated target specs behind this flag; zeroos-build sets RUSTC_BOOTSTRAP.
        jolt_rustflags.push("-Zunstable-options");
        // Medium keeps LLVM constant pools out of .text; the decoder accepts `$d`-marked data there.
        jolt_rustflags.push("-Ccode-model=medium");
    }

    if args
        .base
        .target
        .as_deref()
        .is_none_or(|target| target.starts_with("riscv64"))
    {
        jolt_rustflags.extend([
            "-Clink-arg=--wrap=memcpy",
            "-Clink-arg=--wrap=memmove",
            "-Clink-arg=--wrap=memset",
        ]);
    }

    // Also set medany for C code (cc crate reads CFLAGS_{target}).
    let cflags_target = match args.base.mode {
        StdMode::Std => "riscv64imac_zero_linux_musl",
        StdMode::NoStd => "riscv64imac_unknown_none_elf",
    };
    let cflags_key = format!("CFLAGS_{cflags_target}");
    let mut cflags = std::env::var(&cflags_key).unwrap_or_default();
    if !cflags.contains("-mcmodel=medany") {
        if !cflags.is_empty() {
            cflags.push(' ');
        }
        cflags.push_str("-mcmodel=medany");
        std::env::set_var(&cflags_key, &cflags);
    }

    // Builder paths (CARGO_HOME, checkout location, sysroot) otherwise end up in panic
    // locations and debuginfo, making the ELF and its proof digest machine-dependent.
    // Cargo accepts -Ztrim-paths because zeroos-build sets RUSTC_BOOTSTRAP for this build.
    std::env::set_var("CARGO_UNSTABLE_TRIM_PATHS", "true");
    std::env::set_var("CARGO_PROFILE_DEV_TRIM_PATHS", "all");
    std::env::set_var("CARGO_PROFILE_RELEASE_TRIM_PATHS", "all");

    if !preserve_debuginfo {
        // The ELF loader needs $x/$d mapping symbols to classify executable bytes.
        jolt_rustflags.push("-Cstrip=debuginfo");
    }

    // Frame pointers change generated code — only enable for explicit --backtrace modes,
    // never for JOLT_BACKTRACE (which only needs symbol metadata).
    if force_frame_pointers {
        jolt_rustflags.push("-Cforce-frame-pointers=yes");
    }

    // zeroos-build writes the linker script under `cargo metadata`'s target directory,
    // which ignores a passthrough `--target-dir`. Without this, concurrent builds of one
    // guest into separate target dirs rewrite a shared script while another build links.
    let cargo_args = &args.base.cargo_args;
    let target_dir = cargo_args.iter().enumerate().find_map(|(i, arg)| {
        if arg == "--target-dir" {
            cargo_args.get(i + 1).map(String::as_str)
        } else {
            arg.strip_prefix("--target-dir=")
        }
    });
    if let Some(target_dir) = target_dir {
        std::env::set_var("CARGO_TARGET_DIR", target_dir);
    }

    // zeroos-build rewrites the shared linker script before cargo takes its own
    // lock, so a concurrent build with another layout could link against this
    // script and cache the ELF under its own key. Serialize script write and link.
    // Not `.jolt-build.lock`: the SDK parent holds that file in this directory.
    let lock_dir = zeroos_build::project::get_target_directory(&workspace_root)?;
    fs::create_dir_all(&lock_dir).context("create the guest target directory")?;
    let linker_lock =
        File::create(lock_dir.join(".jolt-linker.lock")).context("open the guest linker lock")?;
    linker_lock
        .lock()
        .context("acquire the guest linker lock")?;

    zeroos_build::cmds::build_binary_with_rustflags(
        &workspace_root,
        &args.base,
        toolchain_paths,
        Some(linker_tpl),
        Some(&jolt_rustflags),
    )?;

    if !preserve_debuginfo {
        let target = args.base.target.as_deref().unwrap_or(match args.base.mode {
            StdMode::Std => TARGET_STD,
            StdMode::NoStd => TARGET_NO_STD,
        });
        for elf in guest_elf_paths(&lock_dir, target, &args.base.package, cargo_args) {
            let data = fs::read(&elf).with_context(|| {
                format!(
                    "read {} (pass `--bin <name>` if the binary is not named after the package)",
                    elf.display()
                )
            })?;
            let out = keep_mapping_symbols(&data)
                .with_context(|| format!("rewrite the symbol table of {}", elf.display()))?;
            // Cargo hard-links the ELF to its copy in `deps/`: replace it, never write through.
            let mut tmp = elf.clone().into_os_string();
            tmp.push(".jolt-tmp");
            let tmp = PathBuf::from(tmp);
            fs::write(&tmp, out).with_context(|| format!("write {}", tmp.display()))?;
            let permissions = fs::metadata(&elf)
                .with_context(|| format!("read the permissions of {}", elf.display()))?
                .permissions();
            fs::set_permissions(&tmp, permissions)
                .with_context(|| format!("set the permissions of {}", tmp.display()))?;
            fs::rename(&tmp, &elf).with_context(|| format!("replace {}", elf.display()))?;
        }
    }

    Ok(())
}

/// The cargo profile named by `cargo_args`.
fn cargo_profile(cargo_args: &[String]) -> &str {
    let mut args = cargo_args.iter();
    let mut profile = "dev";
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--release" | "-r" => profile = "release",
            "--profile" => profile = args.next().map_or(profile, String::as_str),
            _ => profile = arg.strip_prefix("--profile=").unwrap_or(profile),
        }
    }
    profile
}

/// The ELFs cargo writes for the guest: `<target dir>/<target>/<profile dir>/<binary>`.
fn guest_elf_paths(
    target_dir: &Path,
    target: &str,
    package: &str,
    cargo_args: &[String],
) -> Vec<PathBuf> {
    // Cargo names a custom target's directory after its spec file.
    let target = match target.strip_suffix(".json") {
        Some(spec) => Path::new(spec)
            .file_name()
            .map_or(Path::new(spec), Path::new),
        None => Path::new(target),
    };
    let out_dir = target_dir
        .join(target)
        .join(profile_output_dir(Some(cargo_profile(cargo_args))));
    let mut args = cargo_args.iter();
    let mut bins = Vec::new();
    while let Some(arg) = args.next() {
        if arg == "--bin" {
            bins.extend(args.next().map(String::as_str));
        } else if let Some(bin) = arg.strip_prefix("--bin=") {
            bins.push(bin);
        }
    }
    if bins.is_empty() {
        bins.push(package);
    }
    bins.into_iter().map(|bin| out_dir.join(bin)).collect()
}

/// Leaves only the ELF's RISC-V mapping symbols, local untyped `$x*`, `$d` and `$d.*`
/// symbols of executable sections, sorted: the loader reads no others, and the rest of
/// the table depends on the build host through crate hashes in mangled names and the
/// order of local symbols.
fn keep_mapping_symbols(data: &[u8]) -> Result<Vec<u8>> {
    let mut builder = Builder::read(data).context("parse the ELF")?;
    let mut kept = Vec::new();
    for symbol in &mut builder.symbols {
        let executable = symbol.section.is_some_and(|section| {
            builder
                .sections
                .get(section)
                .sh_flags
                .contains(SHF_EXECINSTR)
        });
        let name = &*symbol.name;
        if executable
            && symbol.st_bind() == STB_LOCAL
            && symbol.st_type() == STT_NOTYPE
            && (name.starts_with(b"$x") || name == b"$d" || name.starts_with(b"$d."))
        {
            kept.push((symbol.st_value, symbol.name.clone(), symbol.section));
        }
        symbol.delete = true;
    }
    kept.sort_by(|(a, a_name, a_section), (b, b_name, b_section)| {
        (a, &**a_name, a_section.map(|id| id.index())).cmp(&(
            b,
            &**b_name,
            b_section.map(|id| id.index()),
        ))
    });
    for (st_value, name, section) in kept {
        let symbol = builder.symbols.add();
        symbol.st_value = st_value;
        symbol.name = name;
        symbol.section = section;
    }
    let mut out = Vec::new();
    builder.write(&mut out).context("write the ELF")?;
    Ok(out)
}

fn find_jolt_emu() -> Option<PathBuf> {
    if let Ok(output) = Command::new("which").arg("jolt-emu").output() {
        if output.status.success() {
            let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if !path.is_empty() {
                return Some(PathBuf::from(path));
            }
        }
    }

    let common_paths = [
        "target/release/jolt-emu",
        "target/debug/jolt-emu",
        "../jolt/target/release/jolt-emu",
        "../jolt/target/debug/jolt-emu",
    ];

    for path in &common_paths {
        let p = PathBuf::from(path);
        if p.exists() {
            return Some(p.canonicalize().unwrap_or(p));
        }
    }

    None
}

fn run_command(args: RunArgs) -> Result<()> {
    if !args.binary.exists() {
        anyhow::bail!("Binary not found: {}", args.binary.display());
    }

    let jolt_emu = args.jolt_emu.or_else(find_jolt_emu).ok_or_else(|| {
        anyhow::anyhow!(
            "jolt-emu not found. Please specify --jolt-emu or set JOLT_EMU_PATH environment variable"
        )
    })?;

    debug!("Running binary: {}", args.binary.display());
    debug!("Using jolt-emu: {}", jolt_emu.display());

    println!("Running on Jolt emulator...\n");

    let mut cmd = Command::new(&jolt_emu);
    cmd.arg(&args.binary);
    cmd.args(&args.emu_args);

    let args_vec: Vec<String> = cmd
        .get_args()
        .map(|s| s.to_string_lossy().to_string())
        .collect();
    let cmd_str = format!("{} {}", jolt_emu.display(), args_vec.join(" "));
    debug!("Command: {cmd_str}");

    let status = cmd
        .status()
        .with_context(|| format!("Failed to execute jolt-emu at {}", jolt_emu.display()))?;

    if !status.success() {
        exit(status.code().unwrap_or(1));
    }

    Ok(())
}

fn generate_target_command(cli_args: JoltGenerateTargetArgs) -> Result<()> {
    use zeroos_build::cmds::generate_target_spec;
    use zeroos_build::spec::{load_target_profile, parse_target_triple};

    let target_triple = if let Some(profile_name) = &cli_args.base.profile {
        load_target_profile(profile_name)
            .ok_or_else(|| anyhow::anyhow!("Unknown profile: {profile_name}"))?
            .config
            .target_triple()
    } else if let Some(target) = &cli_args.base.target {
        parse_target_triple(target)
            .ok_or_else(|| anyhow::anyhow!("Cannot parse target triple: {target}"))?
            .target_triple()
    } else {
        return Err(anyhow::anyhow!("Either --profile or --target is required"));
    };

    let json_content = generate_target_spec(&cli_args.base, TargetRenderOptions::default())
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    let output_path = cli_args
        .output
        .unwrap_or_else(|| PathBuf::from(format!("{target_triple}.json")));

    if let Some(parent) = output_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create output directory: {}", parent.display()))?;
    }

    fs::write(&output_path, &json_content)
        .with_context(|| format!("Failed to write target spec to {}", output_path.display()))?;

    info!("Generated target spec: {}", output_path.display());
    info!("Target triple: {target_triple}");

    Ok(())
}

fn generate_linker_command(cli_args: JoltGenerateLinkerArgs) -> Result<()> {
    use zeroos_build::cmds::generate_linker_script;

    let result = generate_linker_script(&cli_args.base)?;

    if let Some(parent) = cli_args.output.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("Failed to create output directory: {}", parent.display()))?;
    }

    fs::write(&cli_args.output, &result.script_content).with_context(|| {
        format!(
            "Failed to write linker script to {}",
            cli_args.output.display()
        )
    })?;

    info!("Generated linker script: {}", cli_args.output.display());

    Ok(())
}

fn create_project(name: String, _wasm: bool, zk: bool) {
    create_folder_structure(&name).expect("could not create directory");
    create_host_files(&name, zk).expect("file creation failed");
    create_guest_files(&name, zk).expect("file creation failed");
    display_welcome();
}

fn create_folder_structure(name: &str) -> eyre::Result<()> {
    fs::create_dir(name)?;
    fs::create_dir(format!("{name}/src"))?;
    fs::create_dir(format!("{name}/guest"))?;
    fs::create_dir(format!("{name}/guest/src"))?;

    Ok(())
}

fn create_host_files(name: &str, zk: bool) -> eyre::Result<()> {
    let mut toolchain_file = File::create(format!("{name}/rust-toolchain.toml"))?;
    toolchain_file.write_all(RUST_TOOLCHAIN.as_bytes())?;

    let mut gitignore_file = File::create(format!("{name}/.gitignore"))?;
    gitignore_file.write_all(GITIGNORE.as_bytes())?;

    let template = if zk {
        HOST_CARGO_TEMPLATE_ZK
    } else {
        HOST_CARGO_TEMPLATE
    };
    let cargo_file_contents = template.replace("{NAME}", name);
    let mut cargo_file = File::create(format!("{name}/Cargo.toml"))?;
    cargo_file.write_all(cargo_file_contents.as_bytes())?;

    let main = if zk { HOST_MAIN_ZK } else { HOST_MAIN };
    let mut main_file = File::create(format!("{name}/src/main.rs"))?;
    main_file.write_all(main.as_bytes())?;

    Ok(())
}

fn create_guest_files(name: &str, zk: bool) -> eyre::Result<()> {
    let cargo = if zk { GUEST_CARGO_ZK } else { GUEST_CARGO };
    let mut cargo_file = File::create(format!("{name}/guest/Cargo.toml"))?;
    cargo_file.write_all(cargo.as_bytes())?;

    let lib = if zk { GUEST_LIB_ZK } else { GUEST_LIB };
    let mut lib_file = File::create(format!("{name}/guest/src/lib.rs"))?;
    lib_file.write_all(lib.as_bytes())?;

    let mut main_file = File::create(format!("{name}/guest/src/main.rs"))?;
    main_file.write_all(GUEST_MAIN.as_bytes())?;

    Ok(())
}

fn display_welcome() {
    if !std::io::IsTerminal::is_terminal(&std::io::stdout()) {
        return;
    }
    display_greeting();
    println!("{}", "-".repeat(80));
    display_sysinfo();
}

fn display_greeting() {
    let jolt_logo_ascii = include_str!("ascii/jolt_ascii.ans");
    println!("\n\n\n\n");
    println!("{jolt_logo_ascii}");
    println!("\n\n\n\n");

    let prompts = [
        "The most Snarky zkVM. Watch out for the lasso.",
        "Buckle your seat belt.",
        "zkVMs are compressors.",
        "Never dupe your network's compute.",
        "You look great today.",
        "Satiate your cores.",
        "The multilinear one.",
        "Transforming network architectures since 2025.",
        "We heard you like sumcheck.",
        "Reed and Solomon were quite the chaps.",
        "Techno optimistic Jolt.",
        "zk is a misnomer.",
        "Twice as fast as Apollo 11.",
        "Mason's favorite zkVM.",
        "Sumcheck Is All You Need",
        "Lasso-ing RISC-V instructions since 2024.",
        "Read. Write. Jolt.",
        "Jolt is not financial advice. Jolt is a zkVM.",
    ];
    let prompt = prompts.choose(&mut rand::thread_rng()).unwrap();
    println!("\x1B[1mWelcome to Jolt.\x1B[0m");
    println!("\x1B[3m{prompt}\x1B[0m");
}

fn display_sysinfo() {
    println!(
        "OS:             {}",
        System::name().unwrap_or("UNKNOWN".to_string())
    );
    println!(
        "version:        {}",
        System::os_version().unwrap_or("UNKNOWN".to_string())
    );
    println!(
        "Host:           {}",
        System::host_name().unwrap_or("UNKNOWN".to_string())
    );
    if let Ok(mut sys) = System::new() {
        sys.refresh_memory();
        sys.refresh_cpu_all();
        println!("CPUs:           {}", sys.cpus().len());
        println!(
            "RAM:            {:.2} GB",
            sys.total_memory() as f64 / 1_000_000_000.0
        );
    } else {
        println!("CPUs:           UNKNOWN");
        println!("RAM:            UNKNOWN");
    }
}

const RUST_TOOLCHAIN: &str = include_str!("../rust-toolchain.toml");

const HOST_CARGO_TEMPLATE: &str = r#"[package]
name = "{NAME}"
version = "0.1.0"
edition = "2021"

[workspace]
members = ["guest"]

[features]
field-inline = ["jolt-sdk/field-inline", "guest/field-inline"]

[profile.release]
debug = 1
codegen-units = 1
lto = "fat"

[dependencies]
jolt-sdk = { git = "https://github.com/a16z/jolt", features = ["host"] }
guest = { path = "./guest" }
tracing = "0.1"
tracing-subscriber = "0.3"

[patch.crates-io]
ark-ff = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-ec = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
jolt-optimizations = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-serialize = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-bn254 = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
allocative = { git = "https://github.com/facebookexperimental/allocative", rev = "85b773d85d526d068ce94724ff7a7b81203fc95e" }
"#;

const HOST_MAIN: &str = r#"use tracing::info;

pub fn main() {
    tracing_subscriber::fmt::init();

    let target_dir = std::env::temp_dir().join("jolt-guest-targets");
    let mut program = guest::compile_fib(&target_dir.to_string_lossy());

    let shared_preprocessing = guest::preprocess_shared_fib(&mut program).unwrap();

    let prover_preprocessing = guest::preprocess_prover_fib(shared_preprocessing);
    let verifier_preprocessing =
        guest::verifier_preprocessing_from_prover_fib(&prover_preprocessing);

    let prove_fib = guest::build_prover_fib(program, prover_preprocessing);
    let verify_fib = guest::build_verifier_fib(verifier_preprocessing);

    let (output, proof, io_device) = prove_fib(50);
    verify_fib(50, output, io_device.panic, proof).expect("proof verification failed");

    info!("output: {output}");
}
"#;

const HOST_CARGO_TEMPLATE_ZK: &str = r#"[package]
name = "{NAME}"
version = "0.1.0"
edition = "2021"

[workspace]
members = ["guest"]

[features]
field-inline = ["jolt-sdk/field-inline", "guest/field-inline"]

[profile.release]
debug = 1
codegen-units = 1
lto = "fat"

[dependencies]
jolt-sdk = { git = "https://github.com/a16z/jolt", features = ["host", "zk"] }
guest = { path = "./guest" }
tracing = "0.1"
tracing-subscriber = "0.3"

[patch.crates-io]
ark-ff = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-ec = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
jolt-optimizations = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-serialize = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
ark-bn254 = { git = "https://github.com/a16z/arkworks-algebra", branch = "dev/twist-shout" }
allocative = { git = "https://github.com/facebookexperimental/allocative", rev = "85b773d85d526d068ce94724ff7a7b81203fc95e" }
"#;

const HOST_MAIN_ZK: &str = r#"use jolt_sdk::PrivateInput;
use tracing::info;

pub fn main() {
    tracing_subscriber::fmt::init();

    let target_dir = std::env::temp_dir().join("jolt-guest-targets");
    let mut program = guest::compile_fib(&target_dir.to_string_lossy());

    let shared_preprocessing = guest::preprocess_shared_fib(&mut program).unwrap();

    let prover_preprocessing = guest::preprocess_prover_fib(shared_preprocessing);
    let verifier_preprocessing =
        guest::verifier_preprocessing_from_prover_fib(&prover_preprocessing);

    let prove_fib = guest::build_prover_fib(program, prover_preprocessing);
    let verify_fib = guest::build_verifier_fib(verifier_preprocessing);

    // n is private — verifier doesn't receive it
    let (output, proof, io_device) = prove_fib(PrivateInput::new(50));
    verify_fib(output, io_device.panic, proof).expect("proof verification failed");

    info!("output: {output}");
}
"#;

const GITIGNORE: &str = "target";

const GUEST_CARGO: &str = r#"[package]
name = "guest"
version = "0.1.0"
edition = "2021"

[features]
guest = []
field-inline = ["jolt/field-inline"]

[dependencies]
jolt = { package = "jolt-sdk", git = "https://github.com/a16z/jolt" }
"#;

const GUEST_CARGO_ZK: &str = r#"[package]
name = "guest"
version = "0.1.0"
edition = "2021"

[features]
guest = []
field-inline = ["jolt/field-inline"]

[dependencies]
jolt = { package = "jolt-sdk", git = "https://github.com/a16z/jolt" }
"#;

const GUEST_LIB: &str = r#"#![cfg_attr(feature = "guest", no_std)]

#[jolt::provable(heap_size = 32768, max_trace_length = 65536)]
fn fib(n: u32) -> u128 {
    let mut a: u128 = 0;
    let mut b: u128 = 1;
    let mut sum: u128;
    for _ in 1..n {
        sum = a + b;
        a = b;
        b = sum;
    }

    b
}
"#;

const GUEST_LIB_ZK: &str = r#"#![cfg_attr(feature = "guest", no_std)]
use jolt::PrivateInput;

#[jolt::provable(heap_size = 32768, max_trace_length = 65536)]
fn fib(n: PrivateInput<u32>) -> u128 {
    let mut a: u128 = 0;
    let mut b: u128 = 1;
    let mut sum: u128;
    for _ in 1..*n {
        sum = a + b;
        a = b;
        b = sum;
    }

    b
}
"#;

const GUEST_MAIN: &str = r#"#![cfg_attr(feature = "guest", no_std)]
#![no_main]

#[allow(unused_imports)]
use guest::*;
"#;

#[cfg(test)]
mod tests {
    use object::build::elf::SectionData;
    use object::elf::{SymbolBind, SymbolType, STB_GLOBAL, STT_FILE, STT_FUNC};
    use object::elf::{EM_RISCV, ET_EXEC, SHF_ALLOC, SHT_PROGBITS, SHT_STRTAB, SHT_SYMTAB};
    use object::Endianness;

    use super::*;

    const TEXT: &[u8] = &[0x13; 32];

    /// A RISC-V executable with `.text` and `.rodata` and these `(name, value, bind, type,
    /// in .text)` symbols, in this order.
    fn elf(symbols: &[(&str, u64, SymbolBind, SymbolType, bool)]) -> Vec<u8> {
        let mut builder = Builder::new(Endianness::Little, true);
        builder.header.e_type = ET_EXEC;
        builder.header.e_machine = EM_RISCV;
        for (name, sh_type, data) in [
            (".shstrtab", SHT_STRTAB, SectionData::SectionString),
            (".symtab", SHT_SYMTAB, SectionData::Symbol),
            (".strtab", SHT_STRTAB, SectionData::String),
        ] {
            let section = builder.sections.add();
            section.name = name.as_bytes().into();
            section.sh_type = sh_type;
            section.data = data;
        }
        let mut code_sections = Vec::new();
        for (name, flags) in [(".text", SHF_ALLOC | SHF_EXECINSTR), (".rodata", SHF_ALLOC)] {
            let section = builder.sections.add();
            section.name = name.as_bytes().into();
            section.sh_type = SHT_PROGBITS;
            section.sh_flags = flags;
            section.sh_addr = 0x8000_0000;
            section.sh_addralign = 4;
            section.data = SectionData::Data(TEXT.into());
            code_sections.push(section.id());
        }
        for &(name, st_value, bind, kind, in_text) in symbols {
            let symbol = builder.symbols.add();
            symbol.name = name.as_bytes().into();
            symbol.st_value = st_value;
            symbol.set_st_info(bind, kind);
            symbol.section = Some(code_sections[usize::from(!in_text)]);
        }
        let mut out = Vec::new();
        builder.write(&mut out).unwrap();
        out
    }

    /// `(name, value, section name)` of each symbol, which must all be local and untyped.
    fn symbol_names(elf: &[u8]) -> Vec<(String, u64, String)> {
        let builder = Builder::read(elf).unwrap();
        builder
            .symbols
            .into_iter()
            .map(|symbol| {
                assert!(symbol.st_bind() == STB_LOCAL && symbol.st_type() == STT_NOTYPE);
                let section = &builder.sections.get(symbol.section.unwrap()).name;
                (
                    String::from_utf8_lossy(&symbol.name).into_owned(),
                    symbol.st_value,
                    String::from_utf8_lossy(section).into_owned(),
                )
            })
            .collect()
    }

    #[test]
    fn only_mapping_symbols_remain_and_the_rest_of_the_table_does_not_matter() {
        let one = elf(&[
            ("$x", 0x8000_0010, STB_LOCAL, STT_NOTYPE, true),
            ("guest.a1b2c3-cgu.0", 0, STB_LOCAL, STT_FILE, true),
            ("$d.1", 0x8000_0008, STB_LOCAL, STT_NOTYPE, true),
            (
                "_ZN5guest4main17h0123456789abcdefE",
                0x8000_0000,
                STB_GLOBAL,
                STT_FUNC,
                true,
            ),
            ("$xrv64i2p1_m2p0", 0x8000_0000, STB_LOCAL, STT_NOTYPE, true),
            ("$d", 0x8000_0004, STB_LOCAL, STT_NOTYPE, true),
            ("$d", 0x8000_0000, STB_LOCAL, STT_NOTYPE, false),
            ("$data", 0x8000_000c, STB_LOCAL, STT_NOTYPE, true),
            ("$x", 0x8000_0014, STB_GLOBAL, STT_NOTYPE, true),
            ("$x", 0x8000_0018, STB_LOCAL, STT_FUNC, true),
        ]);
        let other = elf(&[
            ("$d", 0x8000_0004, STB_LOCAL, STT_NOTYPE, true),
            ("$xrv64i2p1_m2p0", 0x8000_0000, STB_LOCAL, STT_NOTYPE, true),
            ("guest.d4e5f6-cgu.0", 0, STB_LOCAL, STT_FILE, true),
            ("$x", 0x8000_0010, STB_LOCAL, STT_NOTYPE, true),
            ("$d.1", 0x8000_0008, STB_LOCAL, STT_NOTYPE, true),
            (
                "_ZN5guest4main17hfedcba9876543210E",
                0x8000_0000,
                STB_GLOBAL,
                STT_FUNC,
                true,
            ),
        ]);

        let kept = keep_mapping_symbols(&one).unwrap();
        assert_eq!(
            symbol_names(&kept),
            [
                (
                    "$xrv64i2p1_m2p0".to_owned(),
                    0x8000_0000,
                    ".text".to_owned()
                ),
                ("$d".to_owned(), 0x8000_0004, ".text".to_owned()),
                ("$d.1".to_owned(), 0x8000_0008, ".text".to_owned()),
                ("$x".to_owned(), 0x8000_0010, ".text".to_owned()),
            ]
        );
        assert_eq!(kept, keep_mapping_symbols(&other).unwrap());
        assert_eq!(kept, keep_mapping_symbols(&kept).unwrap());
    }

    #[test]
    fn guest_elf_paths_follow_cargo_output_layout() {
        let cases: &[(&str, &[&str], &[&str])] = &[
            ("t", &[], &["t/debug/pkg"]),
            ("t", &["--release"], &["t/release/pkg"]),
            ("t", &["-r"], &["t/release/pkg"]),
            ("t", &["--profile=release"], &["t/release/pkg"]),
            ("t", &["--profile", "dev"], &["t/debug/pkg"]),
            ("t", &["--profile", "test"], &["t/debug/pkg"]),
            ("t", &["--profile", "bench"], &["t/release/pkg"]),
            ("t", &["--profile", "ci"], &["t/ci/pkg"]),
            (
                "specs/t.json",
                &["-r", "--bin", "a", "--bin=b"],
                &["t/release/a", "t/release/b"],
            ),
        ];
        for &(target, cargo_args, expected) in cases {
            let cargo_args: Vec<String> = cargo_args.iter().map(|&arg| arg.to_owned()).collect();
            let expected: Vec<PathBuf> = expected
                .iter()
                .map(|path| Path::new("out").join(path))
                .collect();
            assert_eq!(
                guest_elf_paths(Path::new("out"), target, "pkg", &cargo_args),
                expected,
                "{target} {cargo_args:?}"
            );
        }
    }
}
