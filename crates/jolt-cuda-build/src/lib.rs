//! Compile CUDA kernel families from a Cargo build script.
//!
//! Each source file `<stem>.cu` produces a separate
//! `OUT_DIR/<stem>.fatbin`. Gate compilation with the
//! consumer's device-code feature to keep ordinary builds toolkit-free.
//!
//! ```no_run
//! use jolt_cuda_build::Build;
//!
//! # let device_code = true;
//! Build::new("tests")
//!     .sources_in("tests/kernels")
//!     .include("include")
//!     .enabled(device_code)
//!     .compile()?;
//! # Ok::<(), std::io::Error>(())
//! ```

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsStr;
use std::fs;
use std::io::{self, Error, Result, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const DEFAULT_ARCHS: &str = "75;80;86;89;90;120";

/// Builds the immediate `.cu` children of one directory.
pub struct Build {
    name: String,
    dir: PathBuf,
    includes: Vec<PathBuf>,
    check: Option<PathBuf>,
    enabled: bool,
}

impl Build {
    /// Name this build for diagnostics and tracking its outputs in OUT_DIR.
    /// By default compile sources in `cuda/`.
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            dir: PathBuf::from("cuda"),
            includes: Vec::new(),
            check: None,
            enabled: true,
        }
    }

    pub fn sources_in(mut self, dir: impl Into<PathBuf>) -> Self {
        self.dir = dir.into();
        self
    }

    /// Add a header directory. Cargo's DEP_JOLT_CUDA_INCLUDE is included automatically.
    pub fn include(mut self, dir: impl Into<PathBuf>) -> Self {
        self.includes.push(dir.into());
        self
    }

    /// When disabled, create zero-byte fatbins without invoking nvcc.
    /// `jolt_cuda::Module::load` reports one as `Unavailable`.
    pub fn enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Also type-check a C++ translation unit against the toolkit headers.
    pub fn check_cpp(mut self, source: impl Into<PathBuf>) -> Self {
        self.check = Some(source.into());
        self
    }

    /// Select nvcc via NVCC, CUDA_PATH/bin/nvcc, or PATH, in that order.
    /// JOLT_CUDA_ARCHS selects native targets separated by semicolons.
    /// Always include compute_75 PTX for forward compatibility.
    pub fn compile(mut self) -> Result<()> {
        let out =
            PathBuf::from(env::var_os("OUT_DIR").ok_or_else(|| Error::other("missing OUT_DIR"))?);
        let mut stdout = io::stdout().lock();
        writeln!(stdout, "cargo:rerun-if-changed={}", self.dir.display())?;
        if self.enabled {
            for key in ["NVCC", "CUDA_PATH", "JOLT_CUDA_ARCHS"] {
                writeln!(stdout, "cargo:rerun-if-env-changed={key}")?;
            }
        }
        self.includes
            .extend(env::var_os("DEP_JOLT_CUDA_INCLUDE").map(PathBuf::from));
        let flags = self
            .enabled
            .then(|| {
                let arches = env::var_os("JOLT_CUDA_ARCHS").unwrap_or_else(|| DEFAULT_ARCHS.into());
                fatbin_flags(&arches.to_string_lossy())
            })
            .transpose()?;
        let mut files = fs::read_dir(&self.dir)?
            .map(|entry| entry.map(|e| PathBuf::from(e.file_name())))
            .collect::<Result<Vec<_>>>()?;
        files.sort();
        // Cargo preserves OUT_DIR. A removed source must break an include_bytes!
        // of its old fatbin, even on an incremental build.
        for entry in fs::read_dir(&out)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "fatbin")
                && !self
                    .dir
                    .join(entry.file_name())
                    .with_extension("cu")
                    .try_exists()?
                && fs::read_to_string(path.with_added_extension("cmd"))
                    .is_ok_and(|stamp| stamp.starts_with(&self.owner()))
            {
                fs::remove_file(path)?;
            }
        }
        for file in files
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "cu"))
        {
            let fatbin = out.join(file).with_extension("fatbin");
            if let Some(flags) = &flags {
                self.run(&self.dir.join(file), &fatbin, flags)?;
            } else {
                fs::write(fatbin.with_added_extension("cmd"), self.owner())?;
                fs::write(fatbin, [])?;
            }
        }
        if let Some(check) = self.check.as_ref().filter(|_| self.enabled) {
            self.run(check, &out.join("driver.o"), &["-c", "-arch=sm_75"])?;
        }
        Ok(())
    }

    fn owner(&self) -> String {
        format!("jolt-cuda-build {}\n", self.name)
    }

    fn run(&self, source: &Path, output: &Path, flags: &[impl AsRef<OsStr>]) -> Result<()> {
        let nvcc = env::var_os("NVCC")
            .map(PathBuf::from)
            .or_else(|| env::var_os("CUDA_PATH").map(|dir| PathBuf::from(dir).join("bin/nvcc")))
            .unwrap_or_else(|| PathBuf::from("nvcc"));
        let depfile = output.with_added_extension("d");
        let stamp = output.with_added_extension("cmd");
        let mut command = Command::new(&nvcc);
        let _ = command
            .args(["-std=c++17", "-MD", "-MT", "jolt", "-MF"])
            .arg(&depfile)
            .args(flags);
        for include in &self.includes {
            let _ = command.arg("-I").arg(include);
        }
        let _ = command.arg(source).arg("-o").arg(output);

        // Cargo reruns the whole script when any header changes. Reuse a family
        // only if its own prerequisites and compiler invocation are unchanged.
        let invocation = format!("{}{command:?}", self.owner());
        let cached = || {
            if output.metadata().ok()?.len() == 0 || fs::read_to_string(&stamp).ok()? != invocation
            {
                return None;
            }
            let start = stamp.metadata().ok()?.modified().ok()?;
            let deps = dependencies(&fs::read_to_string(&depfile).ok()?).ok()?;
            for path in &deps {
                if path.metadata().ok()?.modified().ok()? > start {
                    return None;
                }
            }
            Some(deps)
        };
        let deps = if let Some(deps) = cached() {
            deps
        } else {
            fs::write(&stamp, self.owner())?;
            let pending = stamp.with_added_extension("pending");
            fs::write(&pending, invocation)?;
            let status = command.status().map_err(|err| {
                Error::other(format!(
                    "{}: could not execute {} ({err}). Set NVCC or CUDA_PATH",
                    self.name,
                    nvcc.display()
                ))
            })?;
            if !status.success() {
                return Err(Error::other(format!(
                    "{}: nvcc failed for {} with {status}",
                    self.name,
                    source.display()
                )));
            }
            let deps = dependencies(&fs::read_to_string(depfile)?)?;
            fs::rename(pending, stamp)?;
            deps
        };
        // A prerequisite this build generated into OUT_DIR is newer than the
        // script's start, so watching it would make Cargo run the script
        // again on the next build.
        let generated = output.parent();
        let mut stdout = io::stdout().lock();
        for path in deps
            .iter()
            .filter(|path| generated.is_none_or(|out| !path.starts_with(out)))
        {
            writeln!(stdout, "cargo:rerun-if-changed={}", path.display())?;
        }
        Ok(())
    }
}

fn fatbin_flags(arches: &str) -> Result<Vec<String>> {
    let mut flags = vec![
        "--fatbin".to_owned(),
        "-gencode=arch=compute_75,code=compute_75".to_owned(),
    ];
    for arch in arches.split(';') {
        let sm = arch
            .trim()
            .parse::<u16>()
            .ok()
            .filter(|&v| v >= 75)
            .ok_or_else(|| {
                Error::other(format!(
                    "invalid JOLT_CUDA_ARCHS target {arch:?}, expected a number >= 75"
                ))
            })?;
        flags.push(format!("-gencode=arch=compute_{sm},code=sm_{sm}"));
    }
    Ok(flags)
}

fn dependencies(depfile: &str) -> Result<Vec<PathBuf>> {
    let (_, rule) = depfile
        .split_once(':')
        .ok_or_else(|| Error::other("missing target in nvcc depfile"))?;
    let mut files = Vec::new();
    let mut word = String::new();
    let mut chars = rule.chars();
    while let Some(c) = chars.next() {
        match c {
            '\\' => match chars.next() {
                Some('\n') => (),
                Some(ch) => word.push(ch),
                None => return Err(Error::other("truncated nvcc depfile")),
            },
            c if c.is_whitespace() => {
                if !word.is_empty() {
                    files.push(PathBuf::from(std::mem::take(&mut word)));
                }
            }
            _ => word.push(c),
        }
    }
    if !word.is_empty() {
        files.push(PathBuf::from(word));
    }
    if files.is_empty() {
        return Err(Error::other("empty nvcc depfile"));
    }
    Ok(files)
}

#[cfg(test)]
#[expect(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn nvcc_continuations_and_escaped_paths() {
        let rule = "jolt : test.cu \\\n    /opt/CUDA\\ Toolkit/include/cuda.h \\\n    local.cuh\n";
        assert_eq!(
            dependencies(rule).unwrap(),
            ["test.cu", "/opt/CUDA Toolkit/include/cuda.h", "local.cuh"].map(PathBuf::from)
        );
    }
}
