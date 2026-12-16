# CUDA prover kernels

The CUDA backend starts from the optimized prover, including any streaming
selection, and replaces the stage 3 registers claim reduction. It runs the
two trace scans on the GPU. The CPU kernel still owns the rounds, output
claims and derived-table checks. Dory uses BN254 Fr and Akita uses Fp128.
The commitment and opening paths run on the host.

## Build and run

Use Linux, a CUDA driver supporting stream-ordered memory pools, and a GPU
of compute capability 7.5 or newer. The default build targets
`75;80;86;89;90;120` and needs nvcc 12.8 or later with those targets.
To build for one architecture, set `JOLT_CUDA_ARCHS=120` or replace 120
with your GPU's architecture. Select nvcc with `NVCC` or `CUDA_PATH`.
The resulting binary needs only the driver at run time.

```bash
cargo run --release -p jolt-prover --features profiling,cuda -- \
    profile --backend cuda --name fibonacci --gpus 0 --cuda-strict
```

Device code is opt-in. With the feature off, the overlay builds without
nvcc and reports `NoDeviceCode` at setup. With it on, the CPU backends
remain selectable. See [profiling](../usage/profiling/zkvm_profiling.md)
for admission and transfer telemetry. Device timing can depend on the
witness, including in zero-knowledge mode.

## Test and benchmark

```bash
cargo nextest run -p jolt-kernels-cuda --features cuda -E 'test(/(^|::)gpu::/)'
scripts/cuda-e2e.sh
scripts/cuda-e2e.sh --two-devices
scripts/cuda-report.sh
scripts/cuda-campaign.sh HEAD
```

The end-to-end script builds the checkout's Jolt CLI and needs the guest
toolchain. It proves two entries of the memory-ops guest with the optimized
CPU backend and Strict CUDA: one whose run fills its 4,096-row domain, and
one whose run ends past the midpoint of its domain, so two workers both get
rows and padding rows follow. It compares proof bytes in Dory clear and
Akita, verifies Dory ZK proofs, and checks which kernel served every batch
member.
The default run uses one GPU with one worker and then two workers, then
runs the profiler's GPU tests: one admitted run and one capacity decline.
Use `--two-devices` for one worker on each of GPUs 0 and 1. Neither mode
runs the Strict CUDA proofs in field-inline builds; CI only lints those.

The report runs the script's default mode, the GPU tests and Compute Sanitizer.
The campaign runs the two-card matrix on the candidate before timing,
and saves its output in `strict-e2e.log`. It needs two idle RTX
5090s and the guest toolchain. Use CUDA 13.1 for this comparison. With
CUDA 12.8, the pinned head of PR #1618 failed its stage 4 claim check
on the RTX 5090. The script checks out both commits in temporary worktrees.
Each builds its own Jolt CLI and guest because #1618 predates the
`jolt.success` instruction. Both run the same serialized inputs for 1,111
and 4,446 SHA-256 iterations.
The script forces the baseline's two Jacobian operations inline to avoid
the sm_120 ptxas miscompilation. It runs three interleaved repetitions at
2^22 and 2^24 cycles and writes the traces, summaries and `report.md` under
`benchmark-runs/cuda-campaign-*/`. Each member time sums prepare, prove
round, finish rounds and output claims, subtracting any nested trace upload before taking
the median. Compare the candidate's one-GPU registers time with both the
CPU and the one-GPU baseline on that host.

## Adding a kernel family

1. Put a field template under `crates/jolt-kernels-cuda/cuda/`. Reuse the
   field and reduction primitives from `jolt-cuda/include/jolt/`.
2. Declare the typed launches in Rust, include their generated header in
   the translation unit and regenerate with
   `cargo run -p jolt-kernels-cuda --example cuda_headers`. Keep the
   checked row accessors and their physical offsets in `jolt-riscv`.
3. Use a scanner through `jolt_kernels::__device` for trace passes whose
   rounds stay on the host. A family keeping all rounds on the device
   implements its own kernel. Plan the peak live bytes per worker before
   any allocation and route admission and fallback through `DeviceSlot`.
4. Install the slot over its previous factory. Give the device execution
   object a distinct type so the profile identifies the implementation.
5. Compare scanner tables with the CPU scanner and rounds and claims with
   the reference tier. Include duplicate ordinals, partial shards, both
   fields and the ZK build. Update the expected kernel types in
   `e2e_matrix.rs`'s `gpu` module. Record which other backends the change affects.
6. Credit the authors of source code and ideas in commit trailers, following
   the attribution section of [spec 2585](https://github.com/a16z/jolt/blob/main/specs/2585-cuda-scaffolding.md#attribution).
