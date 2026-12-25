# Testing gates

## CUDA

Pushes to `main` and PRs into `main` share a path filter for the CUDA
crates, the workspace crates they and their tests depend on directly,
`jolt-algebra` and `jolt-utils` beneath those, the prover and profiler,
the workspace manifest, lockfile, toolchain and Cargo configuration,
shared test vectors, the `scripts/cuda-*.sh` scripts and the workflow
itself. It also covers `jolt-lookup-tables`, whose lookup operands and
outputs the device decoder restates. Markdown-only changes are excluded.
Matching changes build the default architecture list, check the ABI
fixture, run the host tests without a GPU and check the toolkit-free
macOS build.
The toolkit job lints the [CUDA overlay](cuda.md), profiler and proof
matrix in clear, ZK and Akita builds, each with and without field-inline.
The Rust workflow checks toolkit-free documentation and dependency
isolation.

Matching pushes to `main` also run `scripts/cuda-report.sh` on the hosted
Tesla T4 (`jolt-gpu-t4`). The job summary records the commit, bandwidth,
launch latency, `gpu::` tests, the
[end-to-end proofs](cuda.md#test-and-benchmark) and results from Compute
Sanitizer's memcheck, racecheck, initcheck and synccheck.

To run the GPU job on any PR into `main`, regardless of the files changed,
a maintainer or administrator applies the `gpu` label. A separate job
running code from `main` checks the latest label application and the
applier's current repository role. A refused request leaves the GPU job
skipped, with the reason in a notice on the `Check GPU label` job.
The GPU job runs the PR head, including its build scripts, without secrets.

- On a branch in `a16z/jolt`, the label covers later pushes while it remains
  in place. Remove it to stop requesting runs.
- On a fork, review the exact head before applying the label. After a push,
  review the new head, then remove and re-apply `gpu`. GitHub applies the
  label to whichever head is current at that instant, so compare the commit
  you reviewed with the `ref` in the GPU job's checkout step. The report's
  own commit line comes from the PR's script.

The label lane needs the repository's Actions event policy to allow
`pull_request_target` for `.github/workflows/cuda.yml`: GitHub's
[default public-repository policy blocks that event](https://github.blog/changelog/2026-11-02-pull_request_target-blocked-by-default-december-2/).
A policy that names the workflow is an allowlist for it, so it also lists
`push` and `pull_request`.

The T4 covers compute capability 7.5. Changes to an sm_80+ path still need
the output of `scripts/cuda-report.sh` from a device that exercises it.

## Guest × mode acceptance matrix

`crates/jolt-prover/tests/e2e_matrix.rs` holds one guest table per instruction
profile. The ordinary profile has seventeen cases: muldiv, fibonacci,
memory-ops, ram-padding, stdlib, memory-copy, sha2, sha3 through both its
unaligned and aligned entry points, advice-consumer, rounded-advice, btreemap,
exact-domain, panic-halt, exit-zero, exit-one and protected-rewrite. Rounded-advice, another memory-ops entry
point, configures 12 bytes of untrusted advice and supplies 16, the rounded
capacity the verifier admits. Enabling `field-inline` selects six: `field_ops`,
`field_limbs`, `muldiv`, `exact_domain`, `panic_halt`, and `ram_padding`,
covering active field operations, the SDK's checked limb conversions, an
ordinary guest proved under the field-inline protocol with no field activity,
and the three cases both profiles share.

`exact_domain` runs a memory-ops guest entry whose execution fills 2^12 rows
exactly and bakes that domain in as the maximum, so the proof has no padding
row and the halt sits at row T−1. `panic_halt` proves a guest panic, which
ends at `ebreak`, with `panic = true`. `ram_padding`, another memory-ops entry,
loads the first I/O-gap word, the first heap-padding word and the last word of
the [admitted RAM domain](../how/architecture/ram.md#address-remapping), expects
zero, stores and reloads each (including a byte store), and leaves the values
in place at the halt. `exit_zero` and `exit_one` call `jolt::runtime::exit(0)`
and `exit(1)`: every exit code ends at `ebreak`, so both also prove with
`panic = true`. `protected_rewrite` stores the value already held by an input
word, a stack-canary word and a code word back to each; write protection
rejects only a store that changes a protected word, so the run proves.

The shared runner checks each guest's output against a natively computed
value, its panic status, the halt that ends its run (`jolt.success`, or
`ebreak` for a panic), its trace bound, and field activity, then proves it with
the optimized backend. The proof must verify under the guest's panic status
and fail under the opposite one. The flipped claim changes the statement and
so diverges the transcript before stage 1: this checks statement binding, not
the end rule. The lane-3 signal is the base-build engine twin
`lane_three_binds_the_claimed_panic_bit` in `engine_twins.rs`, which flips the
claim only in the product uni-skip input. The compiled protocol selects Dory
clear by default, Dory ZK with `zk`, or Akita with `akita`. The mode is part
of every test name (`matrix::clear::sha2`, `matrix::zk::field_ops`,
`matrix::akita::muldiv`). CI runs each profile table in all three
modes, so a guest added to either table gains all three arms at once.
With `bls12-381`, the Dory arms of the ordinary profile prove over BLS12-381.
CI's `Test jolt-prover (bls12-381)` job proves four clear guests, a committed
program, `zk_e2e.rs` and one ZK guest that way. It also runs the jolt-prover
unit tests built with the feature; of those, only the Dory preprocessing and
profile harness tests follow the curve. No CI job runs the other guests, the
`jolt-verifier` suites or the `jolt-sdk` suite over BLS12-381, so run them by
hand when a change reaches that curve.
Specialized checks (tampering, committed programs, forced one-hot sizes)
stay in `zk_e2e.rs` and `akita_e2e.rs`; field-inline parity and tampering
checks stay in `field_inline_e2e.rs` and `akita_field_inline_e2e.rs`; limb
conversion policy and dishonest-advice checks stay in `field_inline_limbs.rs`.

In clear mode, the ordinary profile also proves `exact_domain` with default
cycle-first read/write rounds on the optimized and reference backends.

Akita builds of both profiles also prove `fibonacci_ring_512`, a fibonacci
trace padded to 2^18 rows. Akita's default one-hot catalog commits a trace
group of 2^18 rows at inner ring dimension 512 for every Jolt trace-group
width, and a trace group under 2^17 rows at 256 or less. The table cases are
smaller and commit at 256, so this case is the matrix's route through the
dimension-512 trace commitment and its kernels. The test resolves the schedule
row its proof selected in the verifier's catalog and asserts that the trace
group was committed at dimension 512.

```bash
cargo nextest run -p jolt-prover --features prover-fixtures -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,zk -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features akita,prover-fixtures -E 'binary(e2e_matrix)' --cargo-quiet

# Field-inline profile
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline,zk -E 'binary(e2e_matrix)' --cargo-quiet
cargo nextest run -p jolt-prover --features prover-fixtures,field-inline,akita -E 'binary(e2e_matrix)' --cargo-quiet
```

Add a guest by appending a row to its profile table: the example crate name,
its entry function when the crate has several, the `stack_size` from its
`#[jolt::provable]` attribute when it exceeds the 4 KiB default, `std: true`
when the guest crate enables `jolt`'s `guest-std` feature, postcard-encoded
inputs that keep the trace within (at most equal to) the row's padded bound
(2^16 by default), and the postcard-encoded output computed natively in the
test. Rows with `max_padded_trace_length: None` bake in the execution's own
padded domain instead, which the execution must fill exactly. A guest that
panics sets `panics: true`. Field cases that execute field instructions must
also set `field_inline_active: true`.

## Tamper rejection phases

The tamper harness asserts *where* a rejection fires: each manifest target in
`jolt-verifier`'s tamper manifest documents the verifier phase that is its
last line of defense, and `assert_verifier_fixture_tamper_rejects` fails if
the observed rejection maps to a later phase than documented.

## Fiat-Shamir soundness

The `fs-obligations` and `fs-attacks-smoke` jobs protect the Fiat-Shamir
soundness of `jolt-verifier`. The attack tests run independently for BN254
Dory clear, BN254 Dory ZK, Akita clear, and Akita with field-inline.

The `akita-zk` job also runs a live Whiteout binding check in `fs_attacks`.
It verifies an offloaded proof, checks that a public input change alters the
challenge after the pad commitment and requires the verifier to reject the
changed statement. This fixture uses the production transcript throughout.
The separate `akita_zk_e2e` target exercises direct completion, committed
programs, both advice kinds, wrong modes and tampering. Packaged schedules
cover the ordinary instruction profile. The field-inline check uses on-demand
setup to test the public pad layout and cache, without an end-to-end proof.

An attack test is valid only when all four steps hold:

1. The original fixture verifies and records typed challenge calls.
2. A coordinated mutation makes an individual protocol claim false.
3. Verification with the recorded challenges replayed succeeds. This proves the
   mutation preserves the verifier's algebraic checks when Fiat-Shamir binding
   is removed.
4. Verification with the production transcript changes a relevant challenge and
   rejects.

Production acceptance is a soundness finding. Frozen-challenge rejection is a
coverage failure: another check prevented the test from isolating the claimed
Fiat-Shamir defense. A changed transcript schedule or prover/verifier agreement
is not a security oracle.

Run the complete local matrix with:

```bash
scripts/ci/fs-soundness.sh
```

`fs_obligations` assigns stable identities to transcript absorption expressions,
challenge-shaped calls, scope annotations, generated sumcheck batching draws,
and serialized verifier inputs in the production dependency closure. The
absorption inventory identifies each absorb by its function, its ordinal among
like calls in that function, and its normalized call expression; transcript messages carry
no labels. Changing a bound expression, or adding, removing or reordering
absorbs within a function, therefore requires review. A reviewed protocol
change may regenerate the inventories with:

```bash
JOLT_FS_BLESS=1 cargo nextest run -p jolt-verifier \
  --test fs_obligations --features fs-audit --cargo-quiet
```

Review the resulting diff as a list of new or removed security obligations.
Never regenerate it merely to make CI pass.

## Akita committed-program batching

Committed-program Akita preprocessing must provision one native grouped
opening for one whole-bytecode object, the program image, optional advice,
and the main trace. Committed-program statements have at most 5 groups and
68 polynomials (including up to 64 trace columns). The schedule
registry plans only the setup's final arity, with at most four rows for the
reachable advice-presence combinations. Its 128-row bound applies to one
provisioning request, not to the process cache.

Run the focused committed-program gate with:

```bash
cargo nextest run -p jolt-prover muldiv_e2e_akita_committed_program \
  --features akita,prover-fixtures --cargo-quiet
```

Run the schedule and catalog gates with:

```bash
cargo nextest run -p jolt-akita --cargo-quiet
```

The generic backend still tests larger group-capacity limits independently.
Bytecode-table chunking is absent in both backends; response chunk profiles and
address-bit chunking remain active. A whole-bytecode arity above 34 or an
unsupported schedule must fail preprocessing before dense allocation.

### Field-inline conversion boundaries

`python3 jolt-sdk/tests/field_limb_compile.py` compiles the actual SDK and then
code-generates separate macro call sites. It checks zero-width and out-of-range
register rejection after monomorphization, alongside valid boundary calls.

The `field_inline_limbs` prover test binary exercises both matching and foreign
modulus guest ELFs in the Dory and Akita field-inline lanes. The Dory
`field_inline_e2e` suite also attempts to prove a trace that advises the modulus
as the limb representation of zero; the proof path must reject it.
