# CLAUDE.md

## Project Overview

Jolt is a zkVM (zero-knowledge virtual machine) for RISC-V (RV64IMAC) that efficiently proves and verifies program execution. It uses sumcheck-based protocols, multilinear polynomial commitments (Dory), and the Twist/Shout lookup argument.

## Agent Workflow

- Carry an authorized request through implementation and verification. Resolve routine choices from repository conventions; ask only when missing information would materially change correctness or scope. Continue independent work while an answer is pending.
- User instructions take precedence over skill guidance. Reuse authorization and answers already supplied. If a skill blocks requested work, cite its exact file and instruction and explain the conflict.
- Read relevant code before asking about repository facts. Use `rg` for searches; batch independent reads when supported, and wait for required results before dependent work. Run Cargo commands sequentially, including across agents.
- Treat follow-up messages as updates to the active task unless the user cancels or replaces it.
- Lead with the result. Keep explanations concise and concrete; report checks actually run, their results, and any remaining blocker. Preserve required output formats in automated workflows.

## Pull Request Review and Merging

A pull request into `main` merges with an approving review from a person with write access, or with the AI merge gate's approval of its current head. [`.github/ai-merge-gate.md`](.github/ai-merge-gate.md) is the full policy. The gate approves a head only when all of these hold:

- a maintainer (listed in the gate's maintainer variable and currently holding write access) wrote the pull request;
- the pull request is ready for review and has no standing change request from a maintainer or writer;
- the highest per-path risk returned by the classifier is `risk-1`, `risk-2` or `risk-3`;
- the Pika App bot or a maintainer posted a PR comment attesting a clean review of that head.

The gate never approves `risk-4`; there the policy asks for an undismissed approval from a maintainer other than the author, on any commit of the pull request.

Every review checks the diff for comment bloat and test bloat. A pull request adds no comment that the [Comments](#comments) rules would delete and no test that the [Tests](#tests) rules exclude; each instance is a review finding, fixed before merge.

A reviewer who finds no issues in the exact current head, posting as the Pika App bot or a maintainer, attests it with a PR comment containing this standalone line. Fill in the PR number, the full 40-character head SHA, and the skill, model and reasoning effort actually used; the model and effort must be a pair the gate guide accepts.

```text
This pull request #<number> has been reviewed at commit <full 40-char head SHA> using skill <skill name> and model <model name> with <effort> reasoning effort, and no issues were found.
```

A push voids the line. After opening a pull request and after every push, review the current head and post a new line only once that review is clean; never copy or edit an earlier line.

## Essential Commands

The root `justfile` wraps the format, lint, test and CLI-install commands below and CI's other lint checks (`rust.yml`'s taplo, style invariants and machete, `spell-check.yml`'s typos) as recipes; `just` lists them.

### Opt-in prover benchmarks

When the Pika App dispatcher and forced-command target are configured and the
`JOLT_E2E_ENABLED` repository variable is `true` (setup in
`scripts/bench/README.md`), a maintainer or administrator can add the `benchmark` label to a PR into main.
Each admitted run builds base and candidate locally with
release/znver4, then runs the PR suite in `scripts/bench/suites.json`. Labels
applied by write-only contributors are not admitted. On a same-repository PR the
label persists across pushes: while it
remains, any later push to the branch, by anyone who can push to it, runs its code
(including `build.rs`) on the benchmark machine's persistent account without new
approval. On a fork PR the label admits only the head it was applied to: after a
push, a maintainer reviews the new head, then removes and re-applies the label.
A fork PR also needs a Pika App dispatcher that admits fork heads (contract in
`scripts/bench/README.md`). Only `runner` on `jolt-bench` executes PR code; no Pika agent runs there.
The App rechecks admission before dispatch and publishes an **End-to-end benchmark**
check. Results are in the **End-to-end benchmark ingest** run's `jolt-e2e-*`
artifact and the dashboard's **Pull requests** view at
`https://a16z.github.io/jolt/dev/prover-history/`. Main commits and nightly runs
need no label: their builds run on GitHub-hosted runners and only verified
artifacts run on the benchmark machine. Main/nightly jobs attempt calibration
before history unless a main-push tip is already superseded. PR ingest
authenticates exact-base external references with 48-hour expiry. Before
ordinary enablement, run main-only `tier=calibration` bootstrap and the README
`publication.py verify-calibration` acceptance steps. Bootstrap alone is allowed
while ordinary tiers are disabled.

### Prover benchmark history

The history publisher collects the Pika App's successful **End-to-end benchmark ingest**
runs, not the planning workflow. Its canonical artifact is
`jolt-e2e-INGEST_RUN_ID-ATTEMPT`; `ingest.json` binds it to the original plan and
measured revisions. PR code runs only as `runner` on `jolt-bench`, never on the
daemon host. Publication appends only
under `dev/prover-history/` on the existing `gh-pages` source and leaves `dev/bench/`
unchanged. See `book/src/usage/profiling/benchmark_history.md` and the producer's
`scripts/bench/README.md` for setup and admission.

### Linting and Formatting

```bash
# Must pass in both standard and ZK modes
cargo clippy --all --features host -q --all-targets -- -D warnings
cargo clippy --all --features host,zk -q --all-targets -- -D warnings
cargo fmt -q
```

### Testing

```bash
# Always cargo nextest, never cargo test
cargo nextest run --cargo-quiet

# Run specific test in specific package
cargo nextest run -p [package_name] [test_name] --cargo-quiet

# Guest x mode acceptance matrix (crates/jolt-prover/tests/e2e_matrix.rs): one
# table per instruction profile, proven in clear, ZK, and Akita modes in CI.
# Ordinary profile: seventeen guest cases. Akita builds of both profiles also prove
# fibonacci_ring_512, which asserts a ring-dimension-512 trace commitment.
cargo nextest run -p jolt-prover --features prover-fixtures -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,zk -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features akita,prover-fixtures -E 'binary(e2e_matrix)' --cargo-quiet

# Field-inline profile: field_ops, field_limbs, muldiv, exact_domain, panic_halt, and ram_padding.
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline,zk -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline,akita -E 'binary(e2e_matrix)' --cargo-quiet

# Full prover suites and the verifier fixtures (mirror CI)
cargo nextest run -p jolt-verifier standard_muldiv --features prover-fixtures --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,zk --cargo-quiet
cargo nextest run -p jolt-prover --features akita,prover-fixtures --cargo-quiet

# Dory over BLS12-381. CI runs a subset of jolt-prover's tests on this curve and
# none of the jolt-verifier or jolt-sdk suites, so run them here. jolt-sdk's
# suite reads fixtures generated for one curve at a time and, unless `CI` is
# set, skips without them.
cargo nextest run -p jolt-prover --lib --features bls12-381,profiling --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,bls12-381 --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,bls12-381,zk --cargo-quiet
cargo nextest run -p jolt-verifier --features bls12-381,prover-fixtures,fs-audit --cargo-quiet
cargo nextest run -p jolt-verifier --features bls12-381,prover-fixtures,fs-audit,zk --cargo-quiet
jolt-sdk/tests/gen-fixtures.sh --features jolt-sdk/bls12-381
cargo nextest run -p jolt-sdk --features host,bls12-381 --cargo-quiet
```

### Building

```bash
# Prefer clippy over build for validation. Only build when preparing to execute a binary.
cargo build -p jolt-prover -q

# After pulling changes, reinstall the jolt CLI or guest builds may fail.
cargo install --path . --locked
```

### Profiling

```bash
# Modular prover (primary): emits benchmark-runs/{timestamp}_modular_{name}_{scale}/ containing trace.json
# (Perfetto UI / trace_processor SQL), summary.json (machine-queryable), and memory.html,
# with benchmark-runs/latest_modular_{name}_{scale} symlinked to the newest successful run.
cargo run --release -p jolt-prover --features profiling -- profile --name fibonacci --format chrome
# --name options (default scale): fibonacci (16), sha2-chain (22), sha3-chain (22), btreemap (20)
# --scale <log2 trace length> overrides; --format none = no-subscriber Instant baseline
# --backend reference (default, naive test oracle) | optimized (performance tier);
# optimized artifacts get an _optimized suffix on the run dir and latest_ symlink

# Canonical summary queries (no Perfetto UI needed) — see book/src/usage/profiling/zkvm_profiling.md
jq '.stages | map({label, s: (.wall_time_ns/1e9)})' benchmark-runs/latest_modular_fibonacci_16/summary.json
jq '.spans | to_entries | sort_by(-.value.total_ns) | .[:10]' benchmark-runs/latest_modular_fibonacci_16/summary.json

# Multi-scale sweep (one profile subprocess per run; results in benchmark-runs/modular_timings.csv,
# rendered by scripts/benchmark_summary.py, plot_benchmarks.py, plot_memory_usage.py)
cargo run --release -p jolt-prover --features profiling -- benchmark --min-scale 18 --max-scale 21 --resume

# Per-batch heap snapshots (*.folded in the run directory, exact bytes; totals in summary.json's .heap; rendered by memory.html)
cargo run --release -p jolt-prover --features profiling,allocative -- profile --name fibonacci --format chrome

# jolt-eval telemetry objectives over the same summary (grammar: telemetry:<workload>:<metric>)
cargo run -p jolt-eval --bin measure-objectives -- --objective telemetry:fibonacci:prover_time_s

```

The span taxonomy (versioned, normative) lives in `crates/jolt-profiling/src/taxonomy.rs` — renaming a span is a schema change (summary keys and `telemetry:*` objectives break; the profiling smoke test enforces label presence, but it is not yet CI-wired — run it explicitly after taxonomy changes, see the NOTE in `.github/workflows/rust.yml`).

## Architecture

### Crate Structure

The proof system is split into focused crates under `crates/`. Top-level crates include `tracer`, `jolt-sdk`, `jolt-inlines`, and `common`.

Arkworks dependencies use a fork: `a16z/arkworks-algebra` branch `dev/twist-shout`, pinned in the root `Cargo.toml`.

**jolt-prover** — Prover orchestration for the staged Jolt protocol; Dory over BN254 is the default PCS and the Dory path takes its curve as a type parameter, `bls12-381` moves the profile harness and the test suites to BLS12-381, `akita` selects the native lattice batching path, and `zk` enables BlindFold.

**jolt-verifier / jolt-claims** — Verifier staging and the symbolic protocol relations shared with the prover.

**jolt-kernels / jolt-witness** — Reference and optimized prover kernels plus trace-backed witness construction.

**jolt-host / jolt-program** — Guest builds, tracing entry points, bytecode expansion, and shared program preprocessing.

**jolt-algebra / jolt-poly / jolt-sumcheck / jolt-openings** — Field, polynomial, sumcheck, and PCS abstractions.

**tracer** — RISC-V emulator producing execution traces (`Cycle` per instruction)

**jolt-sdk** — `#[jolt::provable]` macro generating prove/verify/analyze/preprocess functions

**jolt-inlines** — Optimized cryptographic primitives (sha2, blake3, bigint, secp256k1, etc.) replacing guest-side computation with efficient constraint-native implementations

**common** — Shared constants (`XLEN`, `REGISTER_COUNT`, thresholds) and `JoltDevice`/`MemoryLayout` types

The SDK's `host` feature enables native build/prove APIs. On `jolt-prover`, `akita` selects the native lattice batching protocol and is mutually exclusive with `zk`; `bls12-381` is mutually exclusive with `akita` and `field-inline`.

### Key Type Parameters

The staged prover and verifier are generic over the PCS, vector commitment,
and transcript. Dory uses its curve's scalar field (BN254's `Fr`, or
`Bls12381Fr` with `bls12-381`); the `akita` build uses `AkitaField`.

```
PCS: CommitmentScheme
VC: VectorCommitment<Field = PCS::Field>
T: Transcript<Challenge = PCS::Field>
```

### Prover Pipeline

1. **Preprocess**: `jolt-program` expands bytecode and builds the program/RAM view; the selected PCS builds prover and verifier preprocessing.
2. **Trace and witness**: `jolt-host`/`tracer` execute the guest; `jolt-witness` exposes trace-backed committed and virtual polynomials.
3. **Commit**: stage 0 commits the trace objects. Dory streams individual polynomials; Akita commits the one-hot columns as one native group and auxiliary objects separately.
4. **Reduce**: `jolt-prover/src/stages/` proves stages 1–7 from the symbolic relations in `jolt-claims`.
5. **Open**: stage 8 reduces the remaining claims and dispatches the joint PCS opening.
6. **BlindFold**: ZK builds prove the committed sumcheck transcript with `jolt-zk`.

### Protocol Ownership

- `jolt-claims` owns relation IDs, opening geometry, protocol dimensions, and every symbolic input/output expression.
- `jolt-verifier` owns proof/preprocessing wire types, transcript validation, and the stage verifier.
- `jolt-prover` owns proving orchestration and backend-specific stage 0/stage 8 integration; it consumes the shared claims rather than restating verifier formulas.
- `jolt-witness` owns trace-backed witness construction. `jolt-kernels` owns reference and optimized evaluation kernels.
- `jolt-poly`, `jolt-sumcheck`, `jolt-openings`, `jolt-dory`, and `jolt-akita` own the reusable polynomial, sumcheck, and PCS layers.
- `jolt-claims` owns the RV64 and field-inline constraint tables and variable layout under `protocols::composed::r1cs`; `jolt-r1cs` owns the generic builder and matrix layer. `jolt-zk` owns the generic zero-knowledge proof over recorded sumchecks.

Committed trace polynomials are identified by `JoltCommittedPolynomial`; virtual
polynomials by `JoltVirtualPolynomial`. Do not recreate their ordering or opening
points outside `jolt-claims`.

### ZK Feature Gate

The `zk` feature selects committed sumcheck recorders and the BlindFold tail at
compile time. Clear proofs carry `JoltProofClaims::Clear`; ZK proofs carry
`JoltProofClaims::Zk`. `JoltProof::protocol` still self-describes the mode, and
the verifier rejects a build/proof mismatch.

`jolt-prover/src/recorder.rs` is the mode seam. Stage recipes are shared: clear
recorders expose round polynomials, while ZK recorders retain committed witnesses.
After stage 8, `jolt-prover/src/blindfold.rs` replays the assembled shell through
the verifier's own stages and lowers those outputs with
`jolt-verifier/src/stages/zk/`. It checks that the replay transcript exactly equals
the forward prover transcript before constructing the BlindFold witness.

**Critical invariant:** a relation's input and output expressions have one owner
in `jolt-claims`. Prover evaluation, verifier checking, and BlindFold lowering must
all consume those expressions. Never add a parallel claim formula for one mode.
Changes to stage order, public-value derivation, or transcript absorption require
clear, ZK, and verifier-fixture tests.

## Development Guidelines

### Performance

- Profile before optimizing
- Benchmark changes to `poly/` code — small regressions multiply across thousands of sumcheck rounds
- Use `#[inline]` judiciously in hot paths
- Pre-allocate vectors unsafely when size is known; avoid clones in hot paths
- Hot trace paths get one pass and one owner of trace-sized storage. Produce or share derived rows during the existing pass instead of walking or materializing the trace again.
- A PR that adds a prover or verifier optimization states in its body, per optimization, whether it applies to the other implementations of the same work, such as the eager and streaming kernels of `jolt-kernels`' optimized tier, the Dory and Akita paths, the per-architecture field arithmetic in `jolt-algebra` (assembly, NEON, AVX-512, AVX2), the Metal runtime and field arithmetic in `jolt-metal`, and the `tracer` and `jolt-tracer-x86` execution backends. Where it applies, port it in the same PR, link an open issue that tracks the port, or state why it is not ported. A missing answer is a review finding.

### Prover Hot Paths

- Sumcheck inner loop dominates: polynomial bind, sumcheck_evals, eq_poly evals
- Keep compact witness values in their native scalar types until field arithmetic is required.
- Preserve the shared lazy-RA kernels; do not materialize one dense field vector per RA polynomial.

### Code Style Invariants

- Use `non_snake_case` for math variables: `log_T`, `ram_K`, `log_K`, etc.
- **Machine-checked, repo-wide:** one `cfg_attr` per predicate per item; fold adjacent `#[cfg_attr(P, A)]` `#[cfg_attr(P, B)]` into `#[cfg_attr(P, A, B)]`.
- **Machine-checked, repo-wide:** `#[allocative(visit = ...)]` never decorates a container of primitives (`Vec<u32>`, `Vec<Vec<usize>>`, `Vec<Option<u8>>`, ...) or of field elements (`Vec<F>`, `Vec<Vec<F>>`, `[Vec<F>; N]`). Native impls report element types and unused capacity, and `JoltField: MaybeAllocative` makes them reachable for every scalar table. In-crate element types built from primitives and `F` derive `Allocative`; `jolt_kernels::backend::visit_heap_free_elements` is only for element types that own no heap but carry no `Allocative` impl — the witness rows, selectors, opening ids, and prefix evaluations whose jolt-claims, jolt-lookup-tables, and jolt-witness types would gain the derive for nothing.
- **Machine-checked on added lines:** import types, traits, enums, constants, and PascalCase macros; reference them by short name. Keep enum variants qualified by the imported enum type (`Kind::ADD`, not bare `ADD`). Import singleton paths directly (`use x::Kind`, never `use x::Kind::{self}`). Lowercase namespace free functions and macros (`std::mem::take`, `tracing::info!`) may stay qualified. Fully qualified paths remain valid for ambiguity, attribute arguments (`allocative(visit = crate::backend::visit_heap_free_elements)`), and macro bodies. Once a path is imported, never spell it qualified in the same file.
- Alias an instruction-kind enum as `Kind` at emitter call sites and write `Kind::INSTRUCTION`; never qualify emitted instructions with `SourceInstructionKind`, `JoltInstructionKind`, or a module path.
- Give each protocol formula, geometry or sizing law, schedule, and state transition one owner. Consumers call the canonical implementation instead of mirroring or open-coding it. Tests use independent ground truth or the production computation; never a second implementation of the same rule as their oracle.
- Encode correlated state and absence with typed requests, structs, enums, and `Option`; never value sentinels, decomposed arguments, or parallel options that can disagree.
- Serialized or ordinal enums are append-only; keep feature-gated and test-only variants last so feature selection cannot shift real discriminants.
- Enforce public-boundary invariants at the point of fault in release builds with typed errors. Use `debug_assert` only for properties already pinned by types or release checks; keep recoverable capability gaps separate from invariant violations.
- Derive trait impls instead of hand-rolling; exhaust derive escapes (`#[allocative(bound = "F: JoltField")]`, `visit = ...`, `skip`) first. Hand-write only what a derive cannot express, keep it local to the one type that needs it, and size buffers by `capacity()`, not `len()`.
- A free function is pure or shared across ≥2 callers. Otherwise make it a method on the type whose state it uses; inline it when no type owns the behavior.
- No public API, abstraction, mode, or state container without an in-repo production caller or documented external contract; add it with its first use. Lazy-init globals and error slots are valid, but speculative lifecycle guards and unreachable transitions are not.
- State enforcement honestly in docs: never describe a property as constraint-enforced when it holds only for the honest encoder or under a `debug_assert`; name the mechanism and location that pins each invariant. If reviewers independently misread a deliberate gap, the missing argument belongs in a comment.
- Make names track current semantics: rename vocabulary when an encoding changes (`UnsignedIncMsb` → `BalancedIncCarry`); keep no compatibility names.
- Add `cfg`/`cfg_attr` gates only where the build requires them.

### Tests

- Add tests for distinct failure signals beyond existing tests, golden fixtures, verifier fixtures, or CI; no test required for every low-impact edit. Prefer one focused test per stated behavior.
- Permanent tests assert against independent ground truth: spec vectors, frozen wire digests, verifier fixtures, `jolt-kernels`' reference tier, or algebraic properties. Never a second implementation of the rule under test.
- No old-vs-new equivalence tests and no `#[cfg(test)]` copy of superseded code kept as the oracle; transition validation belongs in the PR, not the suite.
- Before PR handoff, audit every added test and helper; remove development-only probes, ignored tests without a documented run condition, temporary benchmarks, diagnostic counters or histograms, and one-off parity or fuzz scaffolding. A worthwhile manual diagnostic becomes a tool or benchmark with a documented command.
- Match verification to changed behavior and complete applicable checks above and in the invoked workflow. Locally select affected Rust tests with `cargo nextest run -p <crate> --cargo-quiet -E 'test(<name>)'` and required features; Python: `uv run python -m unittest scripts.tests.<module> -v`. Full suites run in CI; broaden passed checks only for further changes, failures, or unresolved concerns.
- Cleanup pass on a diff: `.claude/skills/test-policy/SKILL.md`.

### Lint Policy

- Workspace enforces `allow_attributes = "deny"` — use `#[expect(...)]` instead of `#[allow(...)]`
- The jolt-verifier runtime closure (20 crates, listed in `specs/verifier-closure-lints.md`) carries stricter crate-root lints: panic-source denies (`indexing_slicing` in control-plane crates, `panic_in_result_fn`, `wildcard_enum_match_arm`, ...), `forbid(unsafe_code)` where a crate has no unsafe, and numeric-discipline denies in jolt-verifier itself — which additionally denies `unreachable`, the only abort macro that neither `panic` nor `panic_in_result_fn` denies. New code in those crates must fix the lint or add `#[expect(clippy::..., reason = "...")]` at the narrowest scope with a real justification
- `.unwrap()` and `.expect()` are fine in tests. In non-test code, avoid them unless the alternative significantly hurts readability (e.g., infallible fixed-size array conversions). When used, annotate the function with `#[expect(clippy::unwrap_used)]` or `#[expect(clippy::expect_used)]`
- Use `#[expect(clippy::...)]` on test modules to blanket-suppress test-inappropriate lints rather than per-function annotations

### Comments

- Keep comment density low; a comment must carry information the code cannot (except required legal headers and tool directives).
- Keep invariants/contracts the types cannot express, naming enforcement; why-not notes and non-obvious warnings preventing bugs; non-local coupling pointers.
- Keep soundness/security reasoning, `SAFETY:` on `unsafe`, and behavior forced by an external dependency, platform, or protocol.
- Keep public API contracts and algorithm explanations (paper/spec links where applicable); issue/RFC links and `TODO(#issue)` only when they explain a constraint.
- Delete narration of code or assertions, section banners, commented-out code, stale descriptions, and history/migration notes. Refactor confusing code in implementation work; cleanup passes only flag it.
- Judge lint suppressions under Lint Policy above; a justification must be verified, not merely stated. Cleanup procedure and keep criteria: `.claude/skills/comment-policy/SKILL.md`.
