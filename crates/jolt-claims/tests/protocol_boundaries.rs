//! Repo-hygiene boundary checks for the protocol split (dependency-free; reads
//! the source tree at test time).
//!
//! The architectural rule: `protocols/jolt` and `protocols/field_inline` are
//! separate protocol families. They share algebra through the id-free framework
//! modules and compose in the sibling `protocols/composed`: neither protocol
//! family may import the other or its composition. Both families compile
//! unconditionally. The common Jolt flag carriers
//! and their geometry mirror the feature-gated ISA flags in `jolt-riscv`; this does
//! not introduce field-register protocol ids into the Jolt protocol.

#![expect(clippy::expect_used, reason = "test-only source-tree walking")]

use std::fs;
use std::path::{Path, PathBuf};

fn rust_sources(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("source directory is readable") {
            let path = entry.expect("directory entry is readable").path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|extension| extension == "rs") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// The file's source text with line comments, block comments, and string
/// literals blanked, so the boundary greps below match code only (doc comments
/// may legitimately mention the sibling family by name).
fn code_text(path: &Path) -> String {
    let source = fs::read_to_string(path).expect("source file is readable");
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    let mut state = State::Code;
    #[derive(PartialEq)]
    enum State {
        Code,
        LineComment,
        BlockComment(usize),
        Str,
    }
    while let Some(c) = chars.next() {
        match state {
            State::Code => match c {
                '/' if chars.peek() == Some(&'/') => {
                    state = State::LineComment;
                }
                '/' if chars.peek() == Some(&'*') => {
                    let _ = chars.next();
                    state = State::BlockComment(1);
                }
                '"' => {
                    out.push(' ');
                    state = State::Str;
                }
                _ => out.push(c),
            },
            State::LineComment => {
                if c == '\n' {
                    out.push('\n');
                    state = State::Code;
                }
            }
            State::BlockComment(depth) => match c {
                '*' if chars.peek() == Some(&'/') => {
                    let _ = chars.next();
                    state = if depth == 1 {
                        State::Code
                    } else {
                        State::BlockComment(depth - 1)
                    };
                }
                '/' if chars.peek() == Some(&'*') => {
                    let _ = chars.next();
                    state = State::BlockComment(depth + 1);
                }
                '\n' => out.push('\n'),
                _ => {}
            },
            State::Str => match c {
                '\\' => {
                    let _ = chars.next();
                }
                '"' => state = State::Code,
                _ => {}
            },
        }
    }
    out
}

/// `code` with every inline `#[cfg(test)] mod name { ... }` removed. Expects
/// `code_text` output, so braces inside comments and strings are already gone.
fn without_test_modules(code: &str) -> String {
    const MARKER: &str = "#[cfg(test)]";
    let mut out = String::with_capacity(code.len());
    let mut rest = code;
    while let Some(at) = rest.find(MARKER) {
        out.push_str(&rest[..at]);
        let mut tail = rest[at + MARKER.len()..].trim_start();
        // Skip any further attributes on the same item.
        while tail.starts_with("#[") {
            let Some(close) = tail.find(']') else { break };
            tail = tail[close + 1..].trim_start();
        }
        let item = tail.strip_prefix("pub ").unwrap_or(tail);
        let module = item.strip_prefix("mod ").and_then(|module| {
            let open = module.find(['{', ';'])?;
            (module.as_bytes()[open] == b'{').then(|| &module[open..])
        });
        let Some(body) = module else {
            out.push_str(MARKER);
            rest = &rest[at + MARKER.len()..];
            continue;
        };
        let mut depth = 0_usize;
        let mut end = body.len();
        for (index, c) in body.char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = index + 1;
                        break;
                    }
                }
                _ => {}
            }
        }
        rest = &body[end..];
    }
    out.push_str(rest);
    out
}

fn src_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

/// Neither protocol module imports (or otherwise names, outside comments and
/// strings) the other: the only sanctioned sharing is the id-free
/// `twist` algebra, and composition belongs to the sibling `composed` module.
#[test]
fn protocol_modules_are_import_disjoint() {
    let mut violations = Vec::new();
    for file in rust_sources(&src_dir().join("protocols").join("jolt")) {
        let code = code_text(&file);
        if code.contains("field_inline") || code.contains("FieldInline") {
            violations.push(format!(
                "{} references the field_inline protocol module",
                file.display()
            ));
        }
    }
    for file in rust_sources(&src_dir().join("protocols").join("field_inline")) {
        let code = code_text(&file);
        if code.contains("protocols::jolt") || code.contains("protocols :: jolt") {
            violations.push(format!(
                "{} imports the jolt protocol module",
                file.display()
            ));
        }
    }
    for family in ["jolt", "field_inline"] {
        for file in rust_sources(&src_dir().join("protocols").join(family)) {
            let code = code_text(&file);
            let names_composed_module = code.match_indices("::").any(|(separator, _)| {
                code.get(..separator).is_some_and(|prefix| {
                    prefix
                        .trim_end()
                        .rsplit(|c: char| !c.is_alphanumeric() && c != '_')
                        .next()
                        == Some("composed")
                })
            });
            if names_composed_module {
                violations.push(format!(
                    "{} references the composed protocol module",
                    file.display()
                ));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "protocol modules must stay import-disjoint (share algebra via \
         twist, compose in protocols::composed):\n{}",
        violations.join("\n")
    );
}

/// The verifier consumes symbolic relations; their definitions and dependencies
/// must stay below the verifier crate.
#[test]
fn symbolic_relations_stay_in_claims() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let manifest =
        fs::read_to_string(manifest_dir.join("Cargo.toml")).expect("claims manifest is readable");
    assert!(
        !manifest.lines().any(|line| line
            .split('#')
            .next()
            .is_some_and(|code| code.contains("jolt-verifier"))),
        "jolt-claims must not depend on jolt-verifier"
    );

    let mut violations = Vec::new();
    for file in rust_sources(&manifest_dir.join("../jolt-verifier/src")) {
        // Test fixtures may implement the trait; the boundary covers production code.
        let code = without_test_modules(&code_text(&file));
        let mut tokens = code.split_whitespace().peekable();
        while let Some(token) = tokens.next() {
            if token.ends_with("SymbolicSumcheck") && tokens.peek() == Some(&"for") {
                violations.push(file.display().to_string());
                break;
            }
        }
    }
    assert!(
        violations.is_empty(),
        "SymbolicSumcheck implementations belong in jolt-claims:\n{}",
        violations.join("\n")
    );
}

#[test]
fn twist_reference_no_protocol_module() {
    let mut violations = Vec::new();
    for file in rust_sources(&src_dir().join("twist")) {
        let code = code_text(&file);
        for needle in ["protocols::", "FieldInline", "field_inline", "Jolt"] {
            if code.contains(needle) {
                violations.push(format!("{} references `{needle}`", file.display()));
            }
        }
    }
    assert!(
        violations.is_empty(),
        "twist must stay protocol-id-free:\n{}",
        violations.join("\n")
    );
}

/// The shared balanced-digit algebra is id-free like `twist`: both Akita
/// protocol families ride it, so it must not reference either protocol
/// module.
#[test]
fn lattice_algebra_references_no_protocol_module() {
    let mut violations = Vec::new();
    let lattice = src_dir().join("lattice.rs");
    let code = code_text(&lattice);
    for needle in ["protocols::", "FieldInline", "field_inline", "Jolt"] {
        if code.contains(needle) {
            violations.push(format!("{} references `{needle}`", lattice.display()));
        }
    }
    assert!(
        violations.is_empty(),
        "the shared lattice algebra must stay protocol-id-free:\n{}",
        violations.join("\n")
    );
}

/// Field-register relations and shared algebra remain unconditional. The three
/// ordinary Jolt flag carriers mirror `jolt-riscv::CircuitFlags`, whose field
/// instruction variants exist only with the `field-inline` ISA feature. The
/// sibling composed module selects the active protocol geometry.
#[test]
fn field_inline_feature_gates_are_confined_to_flag_carriers_and_composition() {
    let source_dir = src_dir();
    let flag_carriers = [
        "protocols/jolt/geometry/spartan.rs",
        "protocols/jolt/relations/spartan/outer_remainder.rs",
        "protocols/jolt/relations/bytecode/read_raf_address_phase.rs",
    ]
    .map(|path| source_dir.join(path));
    // The feature name is a string literal, which `code_text` would blank.
    let mut violations = Vec::new();
    for file in rust_sources(&source_dir) {
        let source = fs::read_to_string(&file).expect("source file is readable");
        if source.contains("feature = \"field-inline\"")
            && !flag_carriers.contains(&file)
            && !file.starts_with(source_dir.join("protocols/composed"))
        {
            violations.push(file.display().to_string());
        }
    }
    assert!(
        violations.is_empty(),
        "field-inline feature gates belong only in common ISA flag carriers and composition:\n{}",
        violations.join("\n")
    );
}
