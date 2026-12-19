# jolt-cuda

Prover-only CUDA runtime for Jolt. It loads the CUDA driver API at run time,
enumerates devices and reads their descriptors, creates contexts owned by one
thread, moves data between the host and device memory on ordered streams,
loads and launches typed kernel families, and runs typed services on gangs of
worker threads. Its headers give device code BN254 and Akita field arithmetic
that matches the host fields.
Design and invariants:
[`specs/2585-cuda-scaffolding.md`](../../specs/2585-cuda-scaffolding.md).

The crate never enters a verifier dependency graph;
`scripts/check-gpu-isolation.sh` enforces this in CI. The default build needs no
CUDA toolkit. The driver's entry points are resolved from `libcuda.so.1` when
first used, all together, so a missing library or entry point is an
`Unavailable` error rather than a link failure or a panic. On macOS and
Windows nothing is loaded and every device query returns `Unavailable`;
targets without dynamic loading, such as `wasm32`, are not supported.

## Requirements

- Linux with the NVIDIA driver installed, which provides `libcuda.so.1`.
- A driver of CUDA 11.2 or later, the first to export the stream-ordered
  memory-pool entry points. An older driver fails to load, with
  `Unavailable`.
- A device that supports stream-ordered memory pools
  (`CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`); `Context::new` refuses any
  other with `Unavailable`.
- Only `gpu-tests` needs the toolkit. Its test kernels require compute
  capability 7.5 or later. CUDA code makes no constant-time guarantee.
  Execution time may depend on the witness even in a zero-knowledge proof.

`cargo run -p jolt-cuda --example cuda_probe` prints each device's descriptor:
name, compute capability, SM count, memory, PCI address, memory-pool support
and driver version. It exits 0 when every device opens a context, 2 when the
driver or a device is unavailable, and 1 on any other error. With
`--bandwidth` it also copies 256 MiB between page-locked host memory and each
device, eight times each way, and prints the host-to-device and
device-to-host rates.

## Worker gangs

`DeviceGang::<Context>::new(&[0, 0], &options)` opens two worker threads,
each with its own context on device 0. A gang accepts 1, 2, 4 or 8 device
ordinals. Their positions determine worker order, including when they repeat.

`install` calls a `ServiceFactory` on every worker. The returned handle
selects those `GangService` instances in subsequent calls to `wave`. A wave
dispatches one owned request per worker and waits for all replies, returning
them in worker order. Only one wave can run at a time. A wrong request count
or another gang's handle fails before dispatch and leaves the gang usable.
Dropping the gang joins its worker threads.

A worker error or panic during startup, installation or a wave retires the
gang: the failing call drains every reply, drops the successful ones and then
joins the worker threads before it returns, and every later `install` or
`wave` fails with `GangRetired`, or with the sticky driver status if a
worker reported one. `CudaError::Wave` reports the failure of the
most severe class, breaking ties by the lowest worker index, and has that
failure's class. `Fault` is the most severe class, then `Transient`, then
`Setup`, then `Unavailable`. The error retains every other worker failure for
inspection.

## Streams and memory

A `Context` creates one stream per `Lane`: `Compute`, at the device's greatest
stream priority, and `Transfer`, at its least. Work on one lane runs in the
order it was enqueued; nothing orders work on different lanes except a buffer
handoff.

A `DeviceBuffer<T>` is allocated from the device's stream-ordered memory pool
on one lane, which owns it:

- Every copy takes a `Stream` and accepts a buffer only on its owning lane's
  stream of its own context. Any other use fails as a `Fault` and enqueues
  nothing, so every use of a buffer follows its allocation and every earlier
  use in stream order.
- `hand_to(lane)` records a fence on the owning lane, makes the new lane wait
  for it, and only then moves ownership. If either step fails, the buffer
  stays where it was.
- Dropping a buffer frees it on its owning lane, after every use. A free that
  fails leaks the memory and logs the error; it never panics.

Copies between a buffer and a host slice (`copy_in`, `copy_out`) return once
they have completed, so a borrowed slice is never touched afterwards. If
waiting for the copy fails, the call returns the error; that the driver then
leaves the slice alone is undocumented behaviour the crate relies on. The
slice may be pageable memory or a `PinnedBuffer`, page-locked host memory that
the device copies at its DMA rate. `copy_in_staged` copies a pageable slice
through the two page-locked halves of a `Staging`: while one half's copy runs,
the host fills the other, waiting first for the copy that last read it. If a
staged copy can be neither followed by an event nor waited for, the `Staging`
is abandoned: that upload fails with `StagingAbandoned`, every later upload
through it fails without enqueueing anything, and dropping it leaks every
half whose copies it cannot wait for, the one the copy read among them.
Uploads need `T: NoUninit` and direct downloads need `T: Pod` (`bytemuck`).
`copy_out_bits` downloads the raw bits of a `CheckedBitPattern` type.
`copy_from` copies between two buffers on the device.

Each context tallies its completed host copies (`Context::transfers`): count,
bytes and wall time per direction.

`ContextOptions` holds two settings:

- `pool_release_threshold`: the context allocates from the pool its device
  has when it is created. If the process left that pool as the driver
  configures it (the device's default pool, with a release threshold of 0,
  which returns freed memory to the system at every synchronization),
  `Context::new` sets the threshold to this value, or to three quarters of
  device memory when it is `None`. A pool the process selected, or whose
  threshold it set, is left alone; a selected pool must outlive the context.
- `debug_poison`: fill every new buffer with `0xA5` bytes, for kernel
  development. The CI mechanism for uninitialized reads is
  `compute-sanitizer`'s initcheck.

## Fields

`CudaField` maps BN254 `Fr` and Akita's `Prime128Offset6A23801F` to
`jolt::Bn254Fr` and `jolt::Fp128`. Use `AbiType::to_device` to upload a
scalar. An Akita slice uploads directly. BN254 uploads use `Bn254FrLimbs`,
the four little-endian Montgomery limbs, because arkworks does not guarantee
the layout of its Rust storage. Pass each `copy_out_bits` result through
`CudaField::read`. Noncanonical residues fail with `ErrorClass::Fault`.

The headers in `include/jolt/field/` implement arithmetic and delayed
reduction. Both `Accumulator<F>` and `SmallScalarAccumulator<F>` accept
up to `CAPACITY` products, including terms brought in by merging partial
sums. Reduce before exceeding that bound. The reductions in `jolt/warp.cuh`
require whole warps. Every lane receives the sum.

## Errors

Every failure is a `CudaError`. Driver failures carry the operation (the
driver's exported symbol, followed by the attribute for
`cuDeviceGetAttribute` and the pool attributes) and the `CUresult` with the
driver's name for it. A call on a gang that a sticky status retired carries
that status with the operation `earlier CUDA wave`.
`CudaError::class()` says what the caller may do:

| Class | Meaning | Caller may |
|---|---|---|
| `Unavailable` | no driver, no device, a device without memory pools, a device the prover integration refuses for a compute capability below `ComputeCapability::FLOOR`, a device that cannot be used now, a module built without device code, or a gang worker thread the system would not start | use a CPU backend |
| `Setup` | module load or symbol lookup failure, whatever the driver's status | report the failure and use a CPU backend |
| `Transient` | a refusal that leaves the context usable, such as `CUDA_ERROR_OUT_OF_MEMORY` | fail the proof; prove again on the GPU or the CPU |
| `Fault` | an illegal address, a launch failure or timeout, an uncorrectable ECC error, a call that broke the runtime's contract (a `Violation`), unusable page-locked memory from the driver, an abandoned `Staging`, a noncanonical field element read back from the device, a gang worker that panicked or stopped, a call on a retired gang, or any other status | fail the proof; prove again on the CPU |

The runtime leaves fallback decisions to the caller. When
`CudaError::is_sticky()` is true, CUDA requires a fresh process. A gang
preserves this status even if a different worker reported the primary
error. See the [prover integration](../../book/src/dev/cuda.md) for the
capability floor, admission policy and campaign instructions.

## Building and launching kernels

`jolt-cuda-build` compiles one fatbin per `.cu` file, running up to Cargo's
job count of nvcc processes at once. This crate enables it only with
`gpu-tests`; otherwise it writes empty fatbins and never runs nvcc.
Only the device tests and the latency example embed the test images. Build
scripts of dependent crates get this crate's header directory, `include/`,
as `DEP_JOLT_CUDA_INCLUDE`.

The compiler is `NVCC`, then `$CUDA_PATH/bin/nvcc`, then `nvcc` on PATH.
`JOLT_CUDA_ARCHS` defaults to `75;80;86;89;90;120`, requiring CUDA 12.8 or
later. Older toolkits can use a shorter list such as `75;80`. Each fatbin
also contains compute_75 PTX. Cargo watches source directories, compiler
settings and the files nvcc lists in depfiles.

Declare a family with `kernels!` and its C-layout arguments with `device_abi!`.
See [the test declarations](tests/abi/mod.rs). Include the generated header
in each translation unit so nvcc checks the definitions against Rust.
Regenerate the test headers and the field constants without a toolkit:

```bash
cargo run -p jolt-cuda --example generate_headers
```

`Module::load` takes a trusted image and resolves the entire declared family.
It refuses an empty fatbin as `Unavailable` without calling the driver.
A launcher checks the module context and each buffer's owning stream before
enqueueing work. Its caller must establish the kernel's bounds and any
host-memory lifetimes. Dropping a kernel set unloads its module; that the
driver first waits for the module's queued and running kernels is
undocumented behaviour the crate relies on, and a GPU test checks it. Measure
empty-kernel launch plus synchronization with
`cargo run -p jolt-cuda --features gpu-tests --example launch_latency`.

## GPU tests

Tests that need a device live in modules named `gpu`, compiled only with the
`gpu-tests` feature. `-E 'test(/(^|::)gpu::/)'` selects them, and its negation
selects the host-only tests. Without a usable device a GPU test fails; it
never passes by returning early.

```bash
cargo nextest run -p jolt-cuda --features gpu-tests -E 'test(/(^|::)gpu::/)'
```

Run them with nextest, which gives each test a process of its own: the pool
tests change device 0's memory pools for the whole process.

## GPU report

CI runs the report on a hosted Tesla T4 for CUDA-related pushes to `main`
and PRs admitted by the [`gpu` label](../../book/src/dev/testing-gates.md#cuda).
To reproduce it locally on a GPU of compute capability 7.5 or later, run

```bash
scripts/cuda-report.sh
```

It records the machine, the driver and toolchain versions and the output of
`cuda_probe --bandwidth` and `launch_latency`. It runs the GPU tests directly
and under Compute Sanitizer's memcheck, racecheck, initcheck and synccheck.
It also runs the
[end-to-end proofs](../../book/src/dev/cuda.md#test-and-benchmark), which
need the guest toolchain.
Only primitive headers in this crate's `include/` may branch on
`__CUDA_ARCH__`. For changes to an sm_80+ path, paste the Markdown report
from a device that exercises it into the PR description.
