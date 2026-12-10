# jolt-cuda

Prover-only CUDA runtime for Jolt. It loads the CUDA driver API at run time,
enumerates devices and reads their descriptors, and creates contexts owned by
one thread. Design and invariants:
[`specs/2585-cuda-scaffolding.md`](../../specs/2585-cuda-scaffolding.md).

The crate never enters a verifier dependency graph;
`scripts/check-gpu-isolation.sh` enforces this in CI. Building it needs no
CUDA toolkit: the driver's entry points are resolved from `libcuda.so.1` when
first used, all together, so a missing library or entry point is an
`Unavailable` error rather than a link failure or a panic. On macOS and
Windows nothing is loaded and every device query returns `Unavailable`;
targets without dynamic loading, such as `wasm32`, are not supported.

## Requirements

- Linux with the NVIDIA driver installed, which provides `libcuda.so.1`.
- No CUDA toolkit, to build or to run.

`cargo run -p jolt-cuda --example cuda_probe` prints each device's descriptor:
name, compute capability, SM count, memory, PCI address, memory-pool support
and driver version. It exits 0 when every device opens a context, 2 when the
driver or a device is unavailable, and 1 on any other error.

## Errors

Every failure is a `CudaError`. Driver failures carry the operation (the
driver's exported symbol, followed by the attribute for
`cuDeviceGetAttribute`) and the `CUresult` with the driver's name for it.
`CudaError::class()` says what the caller may do:

| Class | Meaning | Caller may |
|---|---|---|
| `Unavailable` | no driver, no device, or a device that cannot be used now | use a CPU backend |
| `Transient` | a refusal that leaves the context usable, such as `CUDA_ERROR_OUT_OF_MEMORY` | fail the proof; prove again on the GPU or the CPU |
| `Fault` | an illegal address, a launch failure or timeout, an uncorrectable ECC error, or any other status | fail the proof; prove again on the CPU |

The runtime classifies; it never falls back or retries on its own.

## GPU tests

Tests that need a device live in modules named `gpu`, compiled only with the
`gpu-tests` feature. `-E 'test(/(^|::)gpu::/)'` selects them, and its negation
selects the host-only tests. Without a usable device a GPU test fails; it
never passes by returning early.

```bash
cargo nextest run -p jolt-cuda --features gpu-tests -E 'test(/(^|::)gpu::/)'
```

## Local report

CI has no GPU runner yet, so a PR that changes this crate's device paths
carries a report from a machine with an NVIDIA GPU of compute capability 7.5
or later:

```bash
scripts/cuda-report.sh
```

It records the machine, the driver and toolchain versions and `cuda_probe`'s
output, then runs the GPU tests. The output is Markdown; paste it into the PR
description.
