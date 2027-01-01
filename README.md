# Jolt

![imgs/jolt_alpha.png](imgs/jolt_alpha.png)

Just One Lookup Table.

Jolt is a zkVM (zero-knowledge virtual machine) for RISC-V, built to be the simplest, fastest, and most extensible general-purpose of its kind. This repository currently contains an implementation of Jolt for the RISC-V 64-bit Base Integer Instruction Set + M Standard Extension for Integer Multiplication and Division + A Standard Extension for Atomic Operations + C Standard Extension for Compressed Instructions (RV64IMAC). _Contributors are welcome!_

> [!WARNING]
> **Elliptic-curve and pairing cryptography in Jolt's proof system are deprecated.** Jolt is migrating to prove exclusively with the post-quantum [Akita](./book/src/how/akita.md) lattice PCS and [Whiteout](https://github.com/a16z/jolt/pull/2657) zero knowledge, tracked in [a16z/jolt#2675](https://github.com/a16z/jolt/issues/2675). The December 30, 2026 [USG Follow-Up Joint Statement on Post-Quantum Cryptography](https://www.nist.gov/news-events/news/2026/12/usg-follow-joint-statement-post-quantum-cryptography) (ODNI, ONCD, NSA, CISA, and NIST) advises that pairing-based cryptography be mitigated immediately and that prime-field elliptic curves other than P-384 and P-521 be migrated on an accelerated timeline. NIST's accompanying schedule, [Accelerating Cryptographic Algorithm Transition Timelines](https://csrc.nist.gov/News/2026/accelerating-cryptographic-algorithm-transition), deprecates elliptic curves smaller than 384 bits now and disallows them after December 31, 2027, except for verifying signatures and recomputing keys for information that is already protected. Dory, HyperKZG, `jolt-crypto`, and BlindFold are scheduled for removal; the guest-side secp256k1, P-256, and Grumpkin inline crates remain supported for legacy signature verification ([#2675](https://github.com/a16z/jolt/issues/2675) §3). Dory remains the default and the only backend for `jolt-sdk` (`#[jolt::provable]`) and for zero-knowledge proofs until Whiteout ([#2656](https://github.com/a16z/jolt/pull/2656), [#2657](https://github.com/a16z/jolt/pull/2657), [#2659](https://github.com/a16z/jolt/pull/2659)) and the SDK port ([#2675](https://github.com/a16z/jolt/issues/2675), Phase 2) land; Akita already proves and verifies clear (non-ZK) executions through `jolt-prover` with its `akita` feature.

## Resources

### Docs

[The Jolt Book](https://jolt.a16zcrypto.com/)

- 🚧 currently undergoing updates 🚧

### Papers

[Jolt: SNARKs for Virtual Machines via Lookups](https://eprint.iacr.org/2023/1217) \
Arasu Arun, Srinath Setty, Justin Thaler

[Twist and Shout: Faster memory checking arguments via one-hot addressing and increments](https://eprint.iacr.org/2025/105) \
Srinath Setty, Justin Thaler

[Unlocking the lookup singularity with Lasso
](https://eprint.iacr.org/2023/1216) \
Srinath Setty, Justin Thaler, Riad Wahby

### Blog posts

Initial launch:

- [Releasing Jolt](https://a16zcrypto.com/posts/article/a-new-era-in-snark-design-releasing-jolt/)
- [FAQ on Jolt's initial implementation](https://a16zcrypto.com/posts/article/faqs-on-jolts-initial-implementation/)

Updates:

- Nov 12, 2024 [blog](https://a16zcrypto.com/posts/article/jolt-an-update/) [video](https://a16zcrypto.com/posts/videos/an-update-on-jolts-development-roadmap/)
- Aug 18, 2025 (Twist and Shout upgrade) [blog](https://a16zcrypto.com/posts/article/jolt-6x-speedup/)
- Oct 15, 2025 (64-bit Proving for Jolt) [blog](https://a16zcrypto.com/posts/article/64-bit-proving-jolt/)

### Background

- [Proofs, Arguments, and Zero-Knowledge](https://people.cs.georgetown.edu/jthaler/ProofsArgsAndZK.pdf)

## Quickstart

> [!NOTE]
> Jolt is in alpha and is not suitable for production use at this time.

For developers looking to build using Jolt, check out the [Quickstart guide](https://jolt.a16zcrypto.com/usage/quickstart.html).

For developers looking to contribute to Jolt, follow the instructions below.

## Installation

You will need the Rust toolchain pinned in [rust-toolchain.toml](./rust-toolchain.toml).

If you have `rustup` installed, you do not need to do anything as it will
automatically install the correct toolchain and any additional targets on the
first `cargo` invocation.

Clone this repo:

```git clone git@github.com:a16z/jolt.git```

To check if `rustup` has picked the right version of Rust run `rustup show`
inside the cloned repository.

```cd jolt; rustup show```.

Install the Jolt CLI:

```cargo install --path .```

## Build

This repository uses workspaces, and each workspace can be built individually, e.g.

```cargo build -p jolt-prover```

For faster incremental builds, use the `build-fast` profile:

```cargo build --profile build-fast -p jolt-prover```

## Test

Unit and end-to-end tests for the prover can be run using the following command:

```cargo nextest run -p jolt-prover --features prover-fixtures```

With [just](https://github.com/casey/just) installed, `just` lists recipes for this and for the format and lint checks CI runs.

Examples in the [`examples`](./examples/) directory can be run using e.g.

```cargo run --release -p sha2-chain```

## Performance profiling

### Execution profiling

Jolt is instrumented using [tokio-rs/tracing](https://github.com/tokio-rs/tracing) for execution profiling.

To generate a trace, run e.g.

```cargo run --release -p jolt-prover --features profiling -- profile --name fibonacci --format chrome```

Where `--name` can be `fibonacci`, `sha2-chain`, `sha3-chain`, or `btreemap`.
The corresponding guest programs can be found in the [`examples`](./examples/) directory.

The command writes a timestamped directory under `benchmark-runs/` containing
`trace.json`, `summary.json`, and `memory.html`. The trace can be viewed in
[Perfetto](https://ui.perfetto.dev/).

CPU and memory counters are included in the Chrome trace. For a multi-scale sweep:

```bash
cargo run --release -p jolt-prover --features profiling -- benchmark --min-scale 18 --max-scale 21 --resume
```

### Memory profiling

Jolt uses [allocative](https://github.com/facebookexperimental/allocative) for memory profiling.
The prover records per-batch heap snapshots for its live sumcheck state.

To generate allocative output, run:

```cargo run --release -p jolt-prover --features profiling,allocative -- profile --name fibonacci --format chrome```

Heap totals are included in `summary.json` and rendered in `memory.html`.

### Debugging

Tracer, Jolt's emulator, doesn't currently support attaching a debugger.

However, it supports backtraces for panics that happen in guest programs.
By default, debug information is stripped from release guest ELFs and backtraces won't have much information.
Debug/dev builds preserve debug information automatically.

#### Backtrace flags

There are two ways to enable backtrace support, depending on your workflow:

- **`JOLT_BACKTRACE=1`** — ad-hoc debugging; set it in your shell and the guest
  auto-rebuilds with debug information preserved. The call stack is always captured; this
  just enables symbol resolution (function names, file:line). Use
  `JOLT_BACKTRACE=full` for register snapshots + cycle counts per frame.

  ```bash
  JOLT_BACKTRACE=1 cargo run --release -p example
  JOLT_BACKTRACE=full cargo run --release -p example
  ```

- **`backtrace = "dwarf"` in `#[jolt::provable]`** — preserves debug information and sets
  `-Cforce-frame-pointers=yes` for the build. Use this for guests where you
  always want full debug support (test programs, dedicated debug builds), or when
  you need frame pointers for ZeroOS-level unwinding / external tooling. Not
  needed for normal debugging — `JOLT_BACKTRACE=1` is sufficient for most cases.

  ```rust
  #[jolt::provable(backtrace = "dwarf")]
  fn my_function(input: u64) -> u64 { ... }
  ```

  Valid values: `"off"`, `"dwarf"`, `"frame-pointers"`.

Use `jolt build --backtrace dwarf` or `--backtrace frame-pointers` to preserve debug information and add frame pointers.

#### Printing and tracing

To further assist in debugging, Jolt supports `print!` and `println!` macros in guest programs. For `no_std` guests, import the macros via `use jolt::println;`. When std is enabled, the standard `println!` works automatically.

When debugging issues with guest programs, it's recommended to use the corresponding `trace_analyze` for your `#[jolt::provable]` functions. This skips instantiating the prover and allows for faster iteration.

## AI Coding Skill

Jolt ships an [agent skill](https://vercel.com/docs/agent-resources/skills) that teaches AI coding agents (Claude Code, Cursor, Codex, etc.) how to wrap Rust functions in Jolt zero-knowledge proofs.

```bash
npx skills add a16z/jolt
```

Fallback (Claude Code / Codex):
```bash
curl -sfL jolt.rs/skill | bash
```

## CI Benchmarking

We have enabled [benchmarking during CI](https://a16z.github.io/jolt/dev/bench/) to track performance changes over time in terms of prover runtime and peak memory usage.

## Acknowledgements

_This repository started as a fork of <https://github.com/arkworks-rs/spartan>. Original Spartan [code](https://github.com/microsoft/Spartan) by Srinath Setty._

## Licensing

Jolt is dual licensed under the following two licenses at your discretion: the MIT License (see [LICENSE-MIT](https://github.com/a16z/jolt/blob/main/LICENSE-MIT)), and the Apache License (see [LICENSE-APACHE](https://github.com/a16z/jolt/blob/main/LICENSE-APACHE)).

Jolt is Copyright (c) a16z 2023. However, certain portions of the Jolt codebase are modifications or ports of third party code, as indicated in the applicable code headers for such code or in the copyright attribution notices we have included in the directories for such code.

## Disclaimer

_This code is being provided as is. No guarantee, representation or warranty is being made, express or implied, as to the safety or correctness of the code. It has not been audited and as such there can be no assurance it will work as intended, and users may experience delays, failures, errors, omissions or loss of transmitted information. Nothing in this repo should be construed as investment advice or legal advice for any particular facts or circumstances and is not meant to replace competent counsel. It is strongly advised for you to contact a reputable attorney in your jurisdiction for any questions or concerns with respect thereto. a16z is not liable for any use of the foregoing, and users should proceed with caution and use at their own risk. See a16z.com/disclosures for more info._
