# Spec: CUDA Backend Scaffolding

| Field       | Value                                           |
|-------------|-------------------------------------------------|
| Author(s)   | Michael Zhu                                     |
| Created     | 2026-12-10                                      |
| Status      | proposed                                        |
| PR          | [#2585](https://github.com/a16z/jolt/pull/2585) |

## Summary

Two CUDA provers exist outside main, and neither can merge as it stands.

- **PR #1618** (Dory, BN254) puts 83.8k lines in one PR, 169 commits behind main. Its device runtime is a 208-handle context object with untyped launches. Its PCS acceleration is a second PCS type that re-types preprocessing and proofs.
- **An internal Akita (Fp128) prototype** has faster kernels, a cleaner runtime crate and a multi-GPU worker model. Its PCS path, however, depends on an unreleased Akita compute interface, and the prototype configures itself through environment variables and process globals.

Both plug into the seam main already has, overwriting `JoltBackend` slots, and both rebuilt the same infrastructure in incompatible ways: driver binding, device memory, transfers, kernel builds and launches, multi-GPU fan-out, fallback, and the test harness.

This spec defines that infrastructure once, taking the stronger design from each source. It lands as seven self-contained PRs before any CUDA kernel, followed by two integration PRs. The first integration PR carries one pilot sumcheck, the registers claim reduction, so the integration layer has a production caller.

After that, kernel families are ported one PR at a time. The Dory kernels come from PR #1618, restructured with the prototype's performance techniques. Each port is a field-generic `.cu` template, a Rust prototype declaration, a scanner or `DeviceKernel` impl, one installer line, and tests against the reference tier.

## Intent

### Goal

Land three crates:
- a CUDA runtime crate (`jolt-cuda`);
- a build helper (`jolt-cuda-build`);
- a kernel crate (`jolt-kernels-cuda`), whose `CudaBackend` overlays device kernels on `JoltBackend::optimized()` slot by slot.

CUDA kernels for Dory and Akita then merge as small independent PRs. Builds without the `cuda` feature keep their code paths, kernels and toolchain requirements.

| Abstraction | Home | Role |
|---|---|---|
| `Driver`, `Device`, `DeviceDescriptor` | `jolt-cuda` | CUDA driver API loaded at run time; enumeration and device facts |
| `Context`, `Stream`, `Lane`, `Fence` | `jolt-cuda` | thread-bound context; stream roles with priorities; CUDA events |
| `DeviceBuffer<T>`, `PinnedBuffer<T>` | `jolt-cuda` | typed stream-ordered device memory; page-locked staging |
| `CudaField` | `jolt-cuda` | maps a `jolt-field` type to its device type, kernel-name suffix and checked readback |
| `device_abi!`, `kernels!`, `Module` | `jolt-cuda` | ABI structs and kernel prototypes declared once in Rust; typed launchers; fatbin loading |
| `CudaError`, `ErrorClass` | `jolt-cuda` | typed failure with what the caller may do |
| `DeviceGang`, `GangService` | `jolt-cuda` | one persistent worker thread per device worker; typed request/reply |
| `jolt_cuda_build::Build` | `jolt-cuda-build` | nvcc to fatbin, architecture list, depfile-based rebuild tracking |
| `CudaConfig`, `CudaBackend` | `jolt-kernels-cuda` | device set, fallback policy, memory reserve; module loading; slot installation |
| `DeviceSlot`, `AdmitKernel`, `Decline`, `Policy` | `jolt-kernels` (`__device`) | a device kernel in front of the CPU kernel it replaces: typed decline, CPU fallback or Strict error, recorded on the prepare span; the Metal slots that decline a whole member with a typed reason use it too |
| `DeviceKernel`, `Planned` | `jolt-kernels-cuda` | plan, then admit or decline against free device memory before device work |
| `ResidentTrace` | `jolt-kernels-cuda` | trace rows uploaded once per proof, sharded per worker, held in `ProofSession` |
| Scanner seams (e.g. `ClaimReductionScanner<F, N>`) | `jolt-kernels` (ungated), exported through `jolt_kernels::__device` | an optimized kernel's T-sized passes behind a trait, served by a device scanner from `jolt-kernels-cuda` and, except for the device-only seams of invariants 4 and 14(a), by a CPU scanner in every build |

### Invariants

Each invariant names the mechanism that enforces it.

1. **Proof invariance.** Device count, gang layout and every `CudaConfig` field are proof-invariant.
   - *Clear builds (Dory clear and Akita):* a CUDA-backed proof is byte-identical to the `JoltBackend::optimized()` proof.
   - *ZK builds:* two CPU proofs of one trace already differ, because Dory commitment blinding, the committed sumcheck recorders and BlindFold each draw from `OsRng`. Randomness stays host-owned (`specs/clean-slate-prover.md`, "Seam contract" item 4), and there is no seed to replay. In a `zk` build, every device slot's round polynomials and output claims at fixed challenges equal the CPU kernel's, and the CUDA-backed proof verifies.
   - *Enforced by:* the Strict-policy e2e tests at gang sizes 1 and 2, asserting byte equality in clear builds and verification in ZK builds; and the kernel tests at fixed challenges, which also run with `zk`. The duplicate-ordinal gang `[0, 0]` covers the multi-worker case on one GPU.
2. **Verifier isolation.** `jolt-cuda`, `jolt-cuda-build`, `jolt-kernels-cuda` and `libloading` never enter the normal or build dependency graph of `jolt-verifier`, `jolt-algebra` or `jolt-field`, under any feature combination or target.
   - *Enforced by:* `scripts/check-gpu-isolation.sh`, a generalization of `scripts/check-metal-isolation.sh`, in `rust.yml`.
3. **Toolkit isolation.**
   - Every workspace crate, including `jolt-kernels-cuda`, builds, lints and documents without the CUDA toolkit.
   - Only two features run nvcc: `jolt-kernels-cuda`'s `cuda`, which compiles and embeds device code, and `jolt-cuda`'s `gpu-tests`, which compiles the test kernels its GPU tests load. A1 declares `gpu-tests` empty, to gate `jolt-cuda`'s device tests; A3 attaches nvcc and the test kernels to it, since A3's GPU tests need a loadable fatbin before `jolt-kernels-cuda` exists.
   - At run time only the driver (`libcuda.so.1`) is needed.
   - *Enforced by:* the ordinary workspace clippy job, and a `rust.yml` doc step added in A1 and extended in B1: `RUSTDOCFLAGS='-D warnings' cargo doc --no-deps` and `cargo test --doc` on `jolt-cuda`, `jolt-cuda-build` and `jolt-kernels-cuda`. Both run without a toolkit. The GPU-less CUDA lane, which has one, builds both features.
4. **Additive feature.**
   - Enabling `cuda` changes no CPU code path: a `cuda` build running `--backend optimized` runs the same kernels as a build without it, and in clear builds produces the same bytes.
   - `cfg(feature = "cuda")` appears only in `jolt-kernels-cuda`'s build script, module loading and `gpu` test modules, and in `jolt-prover`'s backend selection and its CUDA e2e arms (B2).
   - `cfg(feature = "gpu-tests")` appears only in `jolt-cuda`'s build script and `gpu` test modules.
   - `jolt-kernels` has no CUDA feature, dependency or cfg. Its scanner seams are ungated. A CPU scanner serves a seam in every build when the optimized CPU kernel runs its own passes through it. A device-only seam leaves the optimized CPU kernel's fused passes untouched, so its host code runs only behind a device scanner: the instruction claim reduction's five-column `ClaimReductionScanner`, the increment claim reduction's two-column `CycleScanner`, Spartan outer's `OuterScanner`, Spartan product's `ProductScanner`, RAM read/write checking's `RamReadWriteScanner`, the RAM output check's `RamOutputScanner`, RAM RAF evaluation's `RamRafScanner`, register read/write checking's `RegisterScanner`, the `ValueScanner` that RAM value checking and register value evaluation share, instruction read-RAF's `ReadRafScanner`, the `OneHotScanner` that Booleanity's address phase and the stage 7 Hamming-weight reduction share, Booleanity's cycle-phase `BooleanityCycleScanner`, bytecode read-RAF's address-phase `BytecodeAddressScanner` and cycle-phase `BytecodeCycleScanner`, the `RaScanner` that instruction and RAM read-address virtualization share, and the `PrecommittedScanner` that the stage 6b advice and committed-program cycle phases share (invariant 14(a)). Their GPU kernel tests against the reference tier and the Strict e2e arms are their only checks, except that a `jolt-kernels` test also drives the two-column cycle rounds with a dense test scanner.
   - *Enforced by:* review, and a CI grep that rejects the cfg elsewhere.
5. **Explicit selection, no ambient state.**
   - The device set, fallback policy, memory reserve and tuning live in a `CudaConfig` value owned by the `CudaBackend` the caller constructs.
   - Library code reads no environment variable at proof time. The build-time `NVCC`, `CUDA_PATH` and `JOLT_CUDA_ARCHS` are the only ones read.
   - The only process-global state is the lazily loaded driver table.
   - *Enforced by:* a CI grep for `env::var` / `std::env` in the three crates outside tests and build scripts.
6. **Decline before work, fail after admission.**
   - A device slot either declines during `prepare`, before any device allocation, upload or launch, or is admitted.
   - A decline names its reason, and the slot's CPU fallback then runs.
   - After admission, any device failure is a typed error that fails the proof: no silent retry, and no partial result handed to the CPU.
   - Under `Policy::Strict` a decline is itself an error.
   - *Enforced by:* `jolt_kernels::__device::Policy::decline`, the single place that records a decline and turns it into a Strict error, and its two callers, which otherwise run the fallback: `DeviceSlot` for an independent member, and `CudaConfig::admit_trace` for the uni-skip front that `CudaBackend::paired` builds for a front and its remainder and for `CudaInitial`, which admits a RAM-initial-opening batch that holds advice. On CUDA both decide in `CudaConfig::plan_trace`, from the plan and the free memory, before device work: `Planned`, CUDA's `AdmitKernel`, calls it before the device kernel's `prepare`, and `admit_trace` before the front or `CudaInitial` starts. A paired remainder never admits on its own; it takes the `uniskip::Admission` its front parked.
   - *Metal:* the Metal slots behind `DeviceSlot` do not hold the first bullet. Before its checks, an admit may start head starts that later slots consume (instruction input starts the instruction read-RAF and register-row head starts). Before it declines, an admit may map the trace, prepare device storage or join a head start that did device work (instruction input, registers read-write). In any slot, `Decline::DeviceLimit` can follow device work, since Metal reports a refused buffer or dispatch size only when asked. A decline keeps the head starts and discards the admit's own device work. The slots install with `Policy::Fallback`.
7. **Provenance.** Every present batch member's prepare records the type of the kernel it built; these records are a proof's served-by set. A device-backed implementation must be a different kernel type from its CPU fallback, so that the set shows which members a device served: a scanner-generic kernel names its scanner in its type, which distinguishes a CPU kernel running a device scanner from its fallback, whether that fallback runs a CPU scanner, carries a placeholder scanner type or names no scanner (see Provenance (S1)). Profiles and tests can read the set. Silent fallback is a bug (`specs/clean-slate-prover.md`, "Seam contract" item 5). The slots outside the batches join the set when they gain a device implementation (see Provenance (S1)).
   - *Enforced by:* S1 below, which records the type; Strict-mode e2e tests that assert the expected served-by set; and, for the different-type rule, the porting checklist (step 5) and B1's forced-decline test, in which the pilot's entry names the CPU scanner.
   - *Metal:* only the four members behind `DeviceSlot` (instruction input, registers read-write, instruction RA virtualization, Hamming-weight claim reduction) record a decline. The other Metal slots fall back to the CPU without recording one: below a size cutoff, for a shape they do not support, or when the device refuses a buffer. Some records also do not show which members the GPU served:
     - The members that prepare on a background thread record `DeferredKernel<R>`, whatever kernel they build there. The product remainder and the instruction claim reduction build a device kernel above a size cutoff, and the RAM value check builds one for a large trace with enough RAM writes; each falls back to its CPU kernel, for example when the device refuses a buffer. The Spartan shift and the registers claim reduction run CPU kernels on folds that the GPU or the CPU computed. The RAM output check, RAF evaluation and RA claim reduction always build CPU kernels.
     - The bytecode read-RAF and booleanity address phases record the CPU kernel that runs their rounds, though device work fills their tables.
     - The `metal` e2e test asserts the four `DeviceSlot` records only. A profile's `Metal*` spans show most device paths, but not all: the RAM value check's device path opens no span, and the span of the bytecode read-RAF pushforwards also covers their CPU fallback.
8. **No panics in device-facing code.** `jolt-cuda` and `jolt-kernels-cuda` non-test code does not `unwrap`, `expect`, `panic!`, `unreachable!` or index without a checked bound. This matches `jolt-metal` invariant 5.
   - *Unsafe confinement:* `unsafe` is confined to `jolt_cuda::sys` (FFI), `jolt_cuda::launch` (the generated launcher body), and each kernel's single typed launcher, whose `SAFETY:` comment names the kernel's documented bounds contract.
   - *Enforced by:* crate-root lints on both crates (`clippy::unwrap_used`, `expect_used`, `panic`, `indexing_slicing`).
9. **One owner per layout and constant.**
   - Field constants (modulus, Montgomery `R²`, `INV`, Solinas `C`) are emitted from `jolt-field` into the device headers.
   - The trace row's layout and the class-dependent decoding of its value slots are owned by `jolt-riscv` (see "The trace row").
   - Device ABI structs and kernel prototypes are declared once in Rust and emitted into a header. Every `.cu` file includes that header, so a definition whose parameters disagree with the Rust declaration fails to compile: two `extern "C"` declarations of one name with different parameter lists are ill-formed.
   - No test greps source text.
   - *Enforced by:* generated headers checked into the repository, a host-only freshness test that fails with the regeneration command, and a compile-fail fixture in the CUDA lane.
10. **Explicit transfer representation and checked readback.** Each `CudaField` names its device representation: a `#[repr(C)]` type, or a `#[repr(transparent)]` type over a scalar or limb array whose layout it documents. A device field value becomes a host field element only through `CudaField::read`, which verifies canonical form.
    - Solinas fields transfer as themselves, through the `NoUninit` and `CheckedBitPattern` impls `jolt-algebra` already has for `Fp64` and `Fp128` and `jolt-metal` uses.
    - BN254 `Fr` is `#[repr(transparent)]` over arkworks' `Fp`, but `Fp` and its inner `BigInt` use Rust's default layout in the pinned fork, so no bytemuck impl on `Fr` can meet bytemuck's contract. It transfers as `Bn254FrLimbs([u64; 4])`, its Montgomery limbs from `inner_limbs()`. Readback checks that the limbs are below the modulus and rebuilds `Fr` through a constructor from Montgomery limbs that A4 adds to `jolt-algebra`.
    - Converting a host `Fr` slice costs a host pass, so kernels build bulk field data on the device where they can.
11. **One arithmetic per field.** Device field arithmetic is defined once, in `jolt-cuda/include/jolt/field/`. A kernel whose math is field-generic is written once as a template over the field type and instantiated for each field it supports, with the symbol suffixed by `CudaField::SUFFIX`, as `jolt-metal` does. A field-specific fast path is allowed where a measurement justifies it.
12. **Setup-time failure and the capability floor.**
    - Module loading, symbol resolution and device checks happen in `CudaBackend::new`.
    - A device below compute capability 7.5 is refused there with `ErrorClass::Unavailable`.
    - A missing kernel or an unsupported device never surfaces mid-proof.
13. **One architecture path per kernel.**
    - Kernel code compiles to the same algorithm on every supported architecture, so the T4 that CI runs on exercises the code every GPU runs.
    - Only `jolt-cuda`'s primitive headers (warp reductions, async copies) may branch on `__CUDA_ARCH__`. Each branch's sm_80+ side is covered by a conformance test, and a PR touching it carries a report from an sm_80+ machine.
    - *Enforced by:* a CI grep for `__CUDA_ARCH__` outside `jolt-cuda/include/`.
14. **One owner for round logic.** A device port of a CPU kernel takes exactly one of two forms:
    - (a) By default, when the T-sized passes leave √T-sized tables, the device serves those passes through the CPU kernel's scanner seam. The CPU kernel keeps its rounds, claims and derived-table pins.
      - The instruction claim reduction departs from this form. Its CPU kernel binds one eager γ-combined table and has no scanner seam. Its device port instead runs the prefix–suffix kernel that the CPU registers reduction runs with `N = 3`: `OptimizedInstructionClaimReduction::with_scanner` builds `ClaimReductionKernel<F, S, 5>` in `optimized::claim_reduction`, and only `jolt-kernels-cuda` implements `ClaimReductionScanner<F, 5>`. CPU proofs and the slot's declines run the eager kernel, which the port left unchanged: no CPU 5-column scanner has been measured against it.
      - No host test builds the `N = 5` kernel. On the T4 lane, the GPU test `instruction_rounds_and_claims_match_reference_for_all_tags` checks its rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - Spartan outer's port takes this form through a device-only seam on the ordinary RV64 profile. Its optimized CPU kernel keeps its fused passes and calls no scanner. `OptimizedOuterUniskip::with_scanner` and `OptimizedOuterRemainder::with_scanner` route the extended-node evaluation, the Az and Bz build, their folds and round endpoints, and the final openings through `OuterScanner`, which only `jolt-kernels-cuda` implements. `OuterRemainderKernel` keeps the Gruen rounds, the dense tail, the claims and the derived-table pins.
      - No host test builds `ScannedOuter`. On the T4 lane, the GPU tests `outer_front_rounds_and_openings_match_reference` and `outer_tables_deferred_to_width_64_match_reference`, which defers the dense tables to prefix width 64, check its uni-skip polynomial, rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - Spartan product's port takes the same form through a device-only seam on the ordinary RV64 profile. Its optimized CPU kernel keeps its own passes and calls no scanner. `OptimizedProductUniskip::with_scanner` and `OptimizedProductRemainder::with_scanner` route the extension-node evaluation, the left and right factor build, their folds and round endpoints, and the ten shared stage 2 openings through `ProductScanner`, which only `jolt-kernels-cuda` implements. `ProductRemainderKernel` keeps the Gruen rounds, the dense tail, the claims and the derived-table pins.
      - No host test builds `ScannedProduct`. On the T4 lane, the GPU tests `product_uniskip_rounds_and_openings_match_reference` and `product_tables_deferred_to_width_64_match_reference`, which defers the dense tables to prefix width 64, check its uni-skip polynomial, rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - RAM read/write checking's cycle-first port also departs from this form. Its passes leave no √T-sized tables, so the device scanner holds the sparse cycle matrix and then the dense address tables through the last bind, while the round logic stays on the host behind a device-only seam. Its optimized CPU kernel, `RamReadWriteKernel`, keeps its own passes and calls no scanner. `DeviceRamReadWrite` in `optimized::ram_read_write::device` keeps the Gruen cycle rounds, the address round polynomials, the output claims and the derived-table pins, and only `jolt-kernels-cuda` implements its `RamReadWriteScanner`.
      - No host test builds `DeviceRamReadWrite`. On the T4 lane, the GPU test `sparse_ram_binds_and_gather_match_reference` checks its rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - The RAM output check's port takes this form through a device-only seam. Its optimized CPU kernel binds the dense final image and calls no scanner. `OptimizedBackend::ram_output_with_scanner` takes the device slot's callback, which projects the final image, less the public words, onto three rows of low-address sums and returns a `RamOutputScanner`, whose `fold` evaluates the whole final image at the low-address challenges. Only `jolt-kernels-cuda` supplies a live scanner; the optimized CPU kernel names the seam only through the uninhabited `Infallible`. `OutputCheckKernel` keeps the Gruen rounds, the output claim and the derived-table pins.
      - No host test builds `OutputCheckKernel` around a scanner. On the T4 lane, the GPU test `output_rounds_and_opening_match_reference_without_trace_upload` checks its rounds and output claim against the reference tier, and the Strict e2e arms check its proofs.
      - RAM RAF evaluation's port takes this form through a device-only seam. Its T-sized pass leaves a table with one entry per RAM word. The eager and streaming optimized CPU kernels build that table inline and call no scanner. `RamRafScanner::prepare` instead routes the fold, which adds each cycle's `eq(τ_low)` weight to its remapped word, through `RamRafScanner`, which only `jolt-kernels-cuda` implements. `RafEvaluationKernel` keeps the address rounds, the output claim and the derived-table pin.
      - No host test runs `RamRafScanner::prepare`. On the T4 lane, the GPU test `ram_raf_matches_reference_with_collisions_across_shards` checks its rounds and output claim against the reference tier, and the Strict e2e arms check its proofs.
      - RAM value checking's and register value evaluation's ports take this form through one device-only seam. The eager and streaming optimized CPU kernels of both relations build their increment, selector and split less-than tables themselves and call no scanner. `ValueScanner::prepare_ram` and `ValueScanner::prepare_registers` instead run the first trace pass and the less-than table build through `ValueScanner::start`, whose `lt_offset` is γ for RAM and zero for registers, and the `ScannedValue` they return routes each bind through `ValueScanner::bind`. Only `jolt-kernels-cuda` implements `ValueScanner`. Its register scan reads the destination bytes that register read/write checking left on the device, or decodes `rd` from the resident rows when that stage ran on the host. A bind returns round samples while more than 32 pairs per worker remain, then the bound increment, selector and `LT(·, r_cycle) + lt_offset` columns in cycle order. `ScannedValue` builds the round polynomials from the samples and hands the columns to `RamValCheckKernel` or `ValEvaluationKernel`, which keeps the dense tail, the output claims and the derived-table pins.
      - No host test builds `ScannedValue`. On the T4 lane, the GPU tests `ram_value_binds_odd_prefixes_across_shards`, `register_window_binds_and_operand_openings_match_reference` and `register_value_reads_rows_without_a_device_handoff`, and `ram_value_tables_deferred_to_width_64_match_reference` and `register_value_tables_deferred_to_width_64_match_reference`, which defer the dense tables to prefix width 64, check its rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - Register read/write checking's cycle-first port takes this form through a device-only seam. The eager and streaming optimized CPU kernels keep their own cycle sources and call no scanner: the eager kernel binds the sparse entries it collects in one trace pass, and the streaming kernel reads the resident rows in passes until a level fits its dense cap. `OptimizedRegistersReadWrite::with_scanner` instead routes the cycle binds and round sums through `RegisterScanner`. Only `jolt-kernels-cuda` supplies a live scanner; the CPU kernels name the seam only through `ReadWriteKernel`'s scanner parameter, which defaults to the uninhabited `Infallible`. The CUDA scanner returns q(0), its leading coefficient and, when `ReadWriteKernel` requests it because the round's Gruen linear factor vanishes at one, q(1) while more than one pair per worker remains, then hands over every remaining row: the bound increment and, for each register, its bound entry or its absence. `ReadWriteKernel` builds the round polynomials from those values, rebuilds its sparse state from the rows through `CycleState::from_groups`, and keeps the remaining cycle rounds, the address rounds, the output claims and the derived-table pin. `with_scanner` also parks the scanner's `RegisterDestinations`. The device register value evaluation reads those bytes on the device; when stage 5 runs on the host, the eager `OptimizedRegistersValEvaluation` downloads them in place of `SharedRdIndices`, and `StreamingRegistersValEvaluation` leaves them on the device until session release (see Residency).
      - No host test builds `ReadWriteKernel` around a scanner. On the T4 lane, the GPU test `register_window_binds_and_operand_openings_match_reference` checks its rounds and output claims against the reference tier, then checks the stage 5 register value evaluation that consumes its destinations against the reference tier: with one worker the device value scan reads them in place, and with four workers the value slot falls back and the eager host kernel downloads them. The Strict e2e arms check its proofs.
      - Instruction read-RAF's port takes this form through a device-only seam. The eager and streaming optimized CPU selections both build `OptimizedInstructionReadRafKernel`, which runs its own address-phase scans and cycle passes and calls no scanner. `ReadRafScanner::prepare` instead builds that kernel without trace rows and routes those passes through `ReadRafScanner`, which only `jolt-kernels-cuda` implements: `start` and `phase` return each address phase's RAF lanes and the present tables' suffix sums, `cycle` folds the combined value and virtual RA columns, and `flags` evaluates the table and RAF flag openings. The CUDA scanner's `cycle` returns round samples while more than 128 pairs per worker remain, then the bound columns in cycle order. `ScannedReadRaf` adds the padding rows' no-op contributions, installs each phase's sums, builds the cycle round polynomials from the samples and hands the columns to the optimized kernel, which keeps the address rounds, the remaining cycle rounds and the RA output claims.
      - No host test builds `ScannedReadRaf`. On the T4 lane, the GPU tests `read_raf_matches_reference_across_partial_and_empty_shards` and `read_raf_tables_deferred_to_width_64_match_reference`, which defers the dense cycle tables to prefix width 64, check its rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - Booleanity's address and cycle phases take this form through two device-only seams. The eager and streaming optimized CPU kernels of both phases build their equality masses and folded selector tables themselves and call no scanner. `OptimizedBooleanityAddress::with_scanner` instead takes the address phase's per-column equality masses from `OneHotScanner::masses`, and `OptimizedBooleanityCycle::with_scanner` routes the cycle binds and round sums through `BooleanityCycleScanner`. Only `jolt-kernels-cuda` implements `OneHotScanner` or supplies a live `BooleanityCycleScanner`; the CPU cycle kernels name that seam only through the uninhabited `Infallible`. The CUDA address scanner adds the workers' histograms, which omit digit zero of the instruction and bytecode columns; `OptimizedBooleanityAddressKernel` recovers those masses and keeps the address rounds and the output claim. The CUDA cycle scanner returns q(0), the quadratic coefficient and, when the Gruen linear factor vanishes at one, q(1) while more than 32 pairs per worker remain, then the bound columns in committed column order. `OptimizedBooleanityCycleKernel` builds the round polynomials from those samples and keeps the dense rounds, the output claims and the derived-table pins.
      - No host test runs `OptimizedBooleanityAddress::with_scanner` or `OptimizedBooleanityCycle::with_scanner`. On the T4 lane, the GPU tests `booleanity_phases_match_reference_with_cold_rows_and_shard_padding` and `booleanity_tables_deferred_to_fused_width_32_match_reference`, which defers the dense selectors to a fused bind at width 32, check both phases' rounds against the reference tier and the cycle phase's derived tables, and the Strict e2e arms check their proofs.
      - The stage 7 Hamming-weight claim reduction's port takes this form through the address phase's device-only `OneHotScanner` seam. Its optimized CPU kernel, which the eager and streaming selections share, builds its pushforward tables from the witness's random-access rows or the shared instruction rows, calls no scanner and puts `()` in `HammingWeightKernel`'s type parameter that records a device scanner for provenance. `OptimizedHammingWeightClaimReduction::with_scanner` instead checks the relation's point shapes, releases the session's instruction-row carry as its last consumer, and takes the per-column equality masses at the stage 7 cycle point from `OneHotScanner::masses`. For both relations, the CUDA scanner first checks the witness's committed RA order and each RA column's width against the relation's layout. It then adds the workers' histograms, as in the address phase. `checked_masses` recovers digit zero of the instruction and bytecode columns from total mass one under Dory and zeroes it under Akita, whose openings omit it. `HammingWeightKernel` keeps the address rounds and the output claims.
      - No host test runs `OptimizedHammingWeightClaimReduction::with_scanner`. On the T4 lane, the GPU test `hamming_matches_reference_with_cold_padded_rows` checks its rounds and output claims against the reference tier and its rejection of a witness with more RAM columns than the layout, and the Strict e2e arms check its proofs.
      - Bytecode read-RAF's cycle phase takes this form through a device-only seam, and its address phase departs from it as RAM read/write checking does. The eager and streaming optimized CPU selections build `AddressKernel` and `CycleKernel`, which build their pushforward and RA tables themselves and call no scanner. `BytecodeAddressScanner::prepare` instead derives the stage terms from the `AddressGeometry` that `AddressKernel` also uses and passes them to `BytecodeAddressScanner::start`. The CUDA address scanner adds each cycle's equality weight, times its fused increment in the Akita fused stages, at the row's bytecode index and the padding rows' weight at index zero, then holds the dense address tables on the device through the last bind: `sample` returns q(0) and q(2) for each round, and `finish` returns the bound inner product and each bound stage value. The address round logic stays on the host behind this device-only seam: `DeviceBytecodeAddress`, not `AddressKernel`, builds the round polynomials and recovers the committed stage-value openings by subtracting each RAF addend. `BytecodeCycleScanner::prepare` builds the `BytecodeCycleInput` that `CycleKernel` also builds and routes the cycle binds and round sums through `BytecodeCycleScanner::step`. The CUDA cycle scanner returns q(0) and q(2) through q(degree) while more than 32 pairs per worker remain, then the bound RA columns, the combined coefficient column and, under Akita, the fused coefficient and increment columns. `DeviceBytecodeCycle` builds the round polynomials from those samples and hands the columns to `CycleKernel`, which keeps the remaining cycle rounds and the output claims. Only `jolt-kernels-cuda` implements either seam.
      - No host test builds `DeviceBytecodeAddress` or `DeviceBytecodeCycle`. On the T4 lane, the GPU test `bytecode_phases_match_reference_with_padding_and_committed_values` checks both phases' rounds and output claims against the reference tier, and the Strict e2e arms check their proofs.
      - Instruction read-address virtualization's port takes this form through a device-only seam. The eager and streaming optimized CPU selections build `OptimizedInstructionRaVirtualizationKernel` over selectors that they serve from the cycles' lookup indices themselves, and call no scanner; they name the seam only through the kernel's scanner parameter, which defaults to the uninhabited `Infallible`. `OptimizedInstructionRaVirtualizationKernel::with_scanner` instead passes the committed chunks' equality tables, the number of leading virtual columns with nonzero batching weight, each with its weight folded into its first table while later columns keep unscaled tables for their openings, and the split eq to `RaScanner::start`, and routes each bind and round sum through `RaScanner::step`. Only `jolt-kernels-cuda` supplies a live `RaScanner`. The CUDA scanner reads the lookup indices retained by stage 5, or builds them from the resident rows, and returns the quartic inner product over those leading columns at 0 through 3 and infinity while more than 32 pairs per worker remain, then every bound selector in committed order. The kernel builds the round polynomials from those samples and keeps the dense rounds, the output claims and the derived-table pin.
      - No host test builds `OptimizedInstructionRaVirtualizationKernel::with_scanner`. On the T4 lane, the GPU test `instruction_ra_matches_reference_including_disabled_groups` checks its rounds and output claims against the reference tier, and the Strict e2e arms check its proofs.
      - RAM read-address virtualization's port takes this form through the same device-only `RaScanner` seam. The eager and streaming optimized CPU selections build `RamRaVirtualizationKernel` over selectors that they fold lazily from the cycles' RAM addresses themselves, and call no scanner; they name the seam only through the kernel's scanner parameter, which defaults to the uninhabited `Infallible`. `RamRaVirtualizationKernel::with_scanner` instead checks the relation's address width against `RamValFinal`, releases the session's shared address column, passes the committed chunks' equality tables, one active group and the split eq to `RaScanner::start`, and routes each bind and round sum through `RaScanner::step`. The CUDA scanner reads the packed RAM addresses that RAM read/write or the stage 5 RAM RA reduction left on the device, or that `ResidentTrace::ensure_hot` builds from the resident rows, skips cycles without an access, and returns the inner product over its N committed selectors, one to eight, at 0 through N − 1 and infinity while more than 32 pairs per worker remain, then the bound selectors in committed order. The kernel builds the round polynomials from those samples and keeps the dense rounds, the output claims and the derived-table pin.
      - No host test builds `RamRaVirtualizationKernel::with_scanner`. On the T4 lane, the GPU test `ram_ra_virtualization_matches_reference_across_product_degrees` checks its rounds and output claims against the reference tier at 1, 2, 4 and 8 committed chunks, and the Strict e2e arms check its proofs.
      - The increment claim reduction departs from this form as the instruction claim reduction does. Its optimized CPU kernel, `IncKernel`, which the eager and streaming selections share, reads the RAM and register increments from the trace rows until its first bind, weights them with paired split equality tables and has no scanner seam. Its device port instead runs the two-pass cycle rounds that the RAM RA claim reduction runs over one column through its CPU scanner: `OptimizedIncClaimReduction::with_scanner` checks the cycle points and the increment table sizes, then builds `CycleReduction<F, S, 4, 2>` in `optimized::cycle_reduction`, and outside tests only `jolt-kernels-cuda` implements `CycleScanner<F, 4, 2>`. The CUDA scanner projects each row's signed RAM and `rd` differences against the four cycle points' high equality tables, then folds both increment columns at the prefix challenges. `CycleReduction` keeps the round polynomials, the output claims and the four derived-table pins. CPU proofs and the slot's declines run `IncKernel`, which the port left unchanged: no CPU two-column scanner has been measured against it.
      - The `jolt-kernels` test `shared_cycle_rounds_match_reference` builds `OptimizedIncClaimReduction::with_scanner` over a dense test scanner and checks its rounds, output claims and derived-table pins against the reference tier. On the T4 lane, the GPU test `increment_rounds_match_reference_with_signed_deltas_and_shard_padding` checks the CUDA scanner's rounds and output claims against the reference tier, and the Dory Strict e2e arms check its proofs.
      - The stage 6b cycle phases of the trusted-advice, untrusted-advice, bytecode and program-image claim reductions take this form through one device-only seam. Their CPU kernel, `CycleReductionKernel`, which the reference and optimized tiers share, binds the value and equality columns it holds in opening order and calls no scanner. `PrecommittedScanner::cycle`, in `precommitted_reduction::device` beside that kernel, instead builds it through the optimized tier's `PrecommittedCycle::build` and wraps it in `DeviceReduction`, which routes the active rounds' samples and binds through `PrecommittedScanner::start` and `PrecommittedScanner::bind` while more than `PrecommittedScanner::HOST_PAIRS` pairs remain. Only `jolt-kernels-cuda` implements `PrecommittedScanner`, with 128 host pairs. The CUDA scanner uploads the columns to the first worker and returns their unscaled evaluations at 0 and 2 for each active round it serves, and with the last of them the columns bound so far. `DeviceReduction` runs the inactive rounds on the host, builds the round polynomials from the samples and hands the columns to `CycleReductionKernel`, which keeps the remaining rounds, the output claims and the carry it parks for stage 7. A stage 7 address phase has at most 128 pairs, so its optimized host kernel reclaims that carry and runs every address round.
      - No host test builds `DeviceReduction`. On the T4 lane, the GPU test `precommitted_inactive_rounds_and_cross_backend_carry_match_reference` checks the untrusted-advice cycle phase's rounds and output claims against the reference tier and finishes its carry on the reference address kernel, and the Dory Strict e2e arms check the advice members' proofs. Only the matrix's Akita field-inline build, which `scripts/cuda-e2e.sh` does not run, commits a program, so neither the GPU tests nor the scripted Strict runs cover the bytecode or program-image members.
    - (b) It owns its whole round loop on the device. Its tests are against the reference tier.

    Choose between the two forms using the cost of the remaining rounds, launches and transfers. A port never restates host round logic in `jolt-kernels-cuda`.
    - *Enforced by:* review, and the porting checklist.

### Non-Goals

- **The kernels themselves**, apart from the pilot. That excludes:
  - per-relation sumcheck kernels;
  - device witness extraction;
  - BN254 curve arithmetic, MSM and pairings;
  - NTT and Akita ring operations.

  Each kernel family is a later PR. The one exception is the pilot registers claim reduction in B1, which gives the integration layer a production caller.
- **Akita PCS on the device.** The device Akita commit and opening wait for upstream Akita to publish a compute-backend interface (see Open Questions). `jolt-cuda` field support and the stage 1–7 slot path work under `akita` without it.
- **Device Dory opening.** The reduce-round MSMs and pairings inside `dory::prove` need routines passed as values rather than types; that is a `dory-pcs` change (see Open Questions). The commit slot and the joint-opening slot's polynomial handles are in scope for kernel PRs.
- **Exposure through `jolt-sdk`** (`#[jolt::provable]`) and the `jolt` CLI. The profiler and tests are the only callers until a kernel set covers a full proof.
- **Performance machinery before measurement.** That covers:
  - slab sub-allocation, retained blocks and deferred frees;
  - NUMA thread pinning;
  - overlapped round scheduling (`SplitRound`) and staged preparation;
  - per-device plan tables and autotuning.

  Each lands with its first consumer and a measurement (see "Seams that land with a consumer").
- **GPUs below compute capability 7.5.**
- **Constant-time execution.** Device kernels make no timing side-channel guarantee. ZK mode keeps its proof-level zero-knowledge property, but the device's execution timing may depend on the witness. This is stated in the `jolt-cuda` README.
- **Windows, macOS and multi-node.** On those targets `jolt-cuda` compiles and reports `Unavailable`.
- **A shared runtime trait over Metal and CUDA.** The two runtimes meet at the `JoltBackend` slot level. A common trait waits until both serve production slots.

## Evaluation

### Acceptance Criteria

These hold once the A, S and B PRs have merged. Each PR's own criteria are listed under Execution.

- [ ] `rust.yml`'s matrix passes without a CUDA toolkit, and lints the host code of `jolt-cuda`, `jolt-cuda-build` and `jolt-kernels-cuda`.
- [ ] The GPU-less CUDA lane, running in a toolkit container, passes. It runs:
  - clippy of `jolt-kernels-cuda --features cuda` and `jolt-prover --features cuda` in Dory clear, Dory `zk`, `field-inline` and `akita` modes;
  - nvcc builds for every architecture in the default list;
  - the compile-fail ABI fixture;
  - the header freshness tests;
  - the host-only tests;
  - `cuda_probe` exiting 2.
- [ ] The GPU lane passes on GitHub's hosted T4 GPU runner. It runs every `gpu::` test, the `compute-sanitizer` pass, and the Strict-mode e2e tests at gangs `[0]` and `[0, 0]`.
- [ ] `scripts/check-gpu-isolation.sh` passes, and its self-test fails if `jolt-cuda` is renamed.
- [ ] `cargo run -p jolt-cuda --example cuda_probe` prints the device descriptor on a GPU machine (exit 0) and exits 2 elsewhere.
- [ ] `profile --backend cuda --name fibonacci` writes a `summary.json` with:
  - the device descriptor;
  - the served-by set (`kernels`), in which the registers claim reduction is served by the optimized kernel with the CUDA scanner, and every other entry equals the `--backend optimized` run's;
  - transfer totals.
- [ ] With and without the `cuda` feature, `profile --backend optimized` builds the same kernel types (an identical served-by set). In clear builds it also produces identical proof bytes; in `zk` builds the kernel outputs at fixed challenges are equal and the proof verifies (invariant 1).
- [ ] Grep gates: no `cfg(feature = "cuda")` outside the places invariant 4 lists, no `__CUDA_ARCH__` outside `jolt-cuda/include/`, and no `env::var` in device-facing non-test code.

### Testing Strategy

**Oracles.** Only those the test policy admits:

- `jolt-field` for field conformance, bit-exact over random and edge vectors (0, 1, p−1, and the reduction boundaries). It reuses `jolt-metal`'s conformance vectors where the fields coincide.
- The reference tier (`ReferenceBackend`, `NaiveSumcheckProver`) for kernels, comparing round polynomials and output claims.
- The CPU scanner, for a device scanner whose seam has one. It is the production computation the device replaces, not a second implementation of the rule. A device-only seam (invariant 14(a)) has none, so its tests compare round polynomials and output claims with the reference tier.
- `JoltBackend::optimized()` proof bytes, for clear-build e2e; the verifier, for ZK e2e.
- Algebraic properties for the runtime, such as round-trip copies, pool-threshold respect, and gang reply order.

No host oracle is kept in production code under `expect(dead_code)`, and no test asserts on source text.

**GPU tests.** Every test that needs a device lives in a module named `gpu`, either at the top level of an integration test or nested in a unit-test module. The filter `-E 'test(/(^|::)gpu::/)'` selects both, and its negation excludes both.

- GPU test modules compile only under a feature: `jolt-cuda`'s `gpu-tests` or `jolt-kernels-cuda`'s `cuda`. The ordinary workspace jobs, including `rust.yml`'s per-crate test shards, enable neither, so they need no exclusion.
- The GPU-less CUDA lane enables both features and runs the negated filter; the GPU lane runs the filter.
- A GPU test fails when no device is present; it never returns early as a pass.
- `jolt_cuda::testing::device()` is the single accessor, and it panics with the probe's message when no device is present.
- GPU tests size their inputs for the T4 runner: 16 GB of device memory, 28 GB of host memory and 4 vCPUs.

**Multi-GPU without multiple GPUs.** `DeviceGang` admits duplicate ordinals: `[0, 0]` gives two workers with distinct contexts on one card, so every sharding path runs on the single-GPU runner. Gangs over two physical GPUs run in benchmark campaigns (see Performance).

**Host-only tests** run in the GPU-less lane and in the ordinary workspace nextest run:

- error-class mapping;
- `CudaConfig` validation;
- shard planning;
- admission arithmetic, including duplicate ordinals whose combined demand exceeds one device;
- header freshness;
- gang ordering and determinism, against a host `WorkerResource` implementation;
- the served-by set.

**Modes.** E2E arms run Dory clear, Dory ZK (`--features prover-fixtures,zk`) and Akita (`--features akita,prover-fixtures`). The pilot is instantiated for `Fr` and `Fp128`. Field-inline-only slots stay CPU until kernels for them land. Each arm's expected served-by set covers all of this.

**Local report.** `scripts/cuda-report.sh` runs the same tests and sanitizer checks as the hosted GPU lane. PRs that change an sm_80+ branch in `jolt-cuda/include/` paste its output from an sm_80+ machine.

### Performance

Evaluate Dory clear on `sha2-chain` at 2^22 and 2^24 padded cycles. Run three interleaved repetitions on the same host and report medians. Use one RTX 5090 for acceptance and report two-GPU results separately.

- **CPU backends.** Check `profile --backend optimized --name sha2-chain` before and after S1 and B1 for regressions beyond run-to-run noise. B1 shares the optimized round arithmetic between the CPU and CUDA scanners.
- **Pilot and kernel families.** At each size, CUDA must beat the candidate's optimized CPU backend in all three paired repetitions. Sum the family's member times within each run, excluding any nested trace upload. Report the difference between the CUDA and PR #1618 medians in milliseconds and as a share of the candidate's CUDA prover time. This comparison guides optimization without blocking individual ports.
- **Completed stages.** Once all families in a stage are ported, its median must beat optimized CPU and match or beat PR #1618 at both sizes. Use the stage's `wall_time_ns` in `summary.json`, subtracting the trace upload only if the stage encloses it. Summing member medians would miss work outside the members and could double-count overlapping work.
- **Full prover.** Once all stages are ported and before any change to CUDA defaults, the median `root.wall_time_ns` must beat optimized CPU and match or beat PR #1618 at both sizes. Include the trace upload and all dispatch and synchronization costs. Report this time throughout the rollout so the absolute impact of each port is visible.
- **Transfers.** At 2^24 padded cycles, compare the median `transfers.trace_upload_gbps` to the same GPU's pinned H2D rate from `cuda_probe --bandwidth`. The shared runtime target remains 80%. Investigate any shortfall independently of B1 and B2 acceptance.
- **Launch overhead.** `examples/launch_latency.rs` (A3, `required-features = ["gpu-tests"]`) reports empty-kernel launch-plus-sync latency. Kernel PRs use it to choose between a scanner port and a full device round loop.
- **jolt-eval.** Keep existing objectives unchanged. Add `telemetry:<workload>:cuda_prover_time_s` with the first kernel family that covers a full stage.

**Benchmark campaigns.** CI's T4 checks correctness only: it has 4 vCPUs and runs only the sm_75 code. Performance is measured in infrequent, comprehensive campaigns on rented RTX 5090s (compute capability 12.0, 32 GB, rented on demand from vast.ai), not per PR. A campaign runs on one host with two 5090s and:
- runs `scripts/cuda-campaign.sh` (added in B1), which builds a candidate revision and PR #1618's pinned head in the same session, then runs `profile --format chrome` for the optimized CPU backend and for the CUDA backend on one and two GPUs, at 2^22 and 2^24 cycles, three interleaved repetitions each. It writes a Markdown table of per-relation member-span medians from each run's `summary.json`, and records the host's CPU, GPUs and driver.
  - The candidate is main, or the PR revision under test for an acceptance campaign. Record the exact measured commit. Rerun after changes to the implementation, build inputs or measurement procedure. Documentation-only changes can cite the measured revision.
  - The trace upload is its own span on both sides (`ResidentTrace`'s upload; PR #1618's witness residency) and is reported separately. Kernel comparisons exclude it, so both kernels start with the trace resident: B1 charges the first upload to the pilot's stage-3 prepare, while PR #1618 can reuse an upload made for an earlier GPU slot.
  - PR #1618's head crashes on sm_120 in its MSM kernels: ptxas in nvcc 12.9–13.4 miscompiles the divergent calls to its `__noinline__` `jac_add` and `jac_double`. The script builds #1618 with those two marked `__forceinline__`.
- runs `scripts/cuda-report.sh`, the only run of the sm_120 code under `compute-sanitizer`;
- once B2 has landed, runs its e2e tests at gang `[0, 1]`, the only test over two physical GPUs;
- records B1's results in its PR body and subsequent campaign results on the CUDA tracking issue.

Campaigns run for B1's acceptance, after each protocol stage's kernel families are ported, and before any change to `--backend cuda` defaults. Track missed CPU speedups and completed-stage targets in issues and resolve them before starting the next stage's ports. Prioritize individual gaps to PR #1618 by their absolute cost and how many families share the work.

## Design

### Architecture

```
jolt-prover --cuda--> jolt-kernels-cuda --> jolt-kernels (__device seams), jolt-witness, jolt-claims, jolt-verifier
                            |   \--[build]--> jolt-cuda-build
                            v
                        jolt-cuda --> jolt-field (CudaField impls), libloading, thiserror, tracing
```

`jolt-cuda` knows no protocol. `jolt-kernels-cuda` owns every Jolt-specific device concern:

- relation kernels and device scanners;
- `ResidentTrace` and the trace-row ABI it uploads;
- the installer.

`jolt-kernels` gains no CUDA code. It exports the seams and helpers that device kernels need through `#[doc(hidden)] pub mod __device`, following `jolt_witness::__private`. Each item is added with its first `jolt-kernels-cuda` caller, and is not a stable API. `jolt-witness` gains no CUDA code.

**Toolkit matrix.**

| Build | nvcc | `libcuda` at run time | Result |
|---|---|---|---|
| Workspace default (no `cuda`) | no | no | All three crates compile and are linted; `CudaBackend::new` returns `Unavailable` ("built without device code") |
| `jolt-prover --features cuda` | yes | yes | fatbin embedded; `--backend cuda` available |
| `jolt-cuda --features gpu-tests` | yes | yes, to run them | test fatbin built; `jolt-cuda`'s GPU tests compile |
| `cuda` build on a machine without a usable device | — | missing, or capability below 7.5 | `CudaBackend::new` returns `Unavailable`; CPU backends unaffected |

#### Runtime (`jolt-cuda`)

**Driver.** `sys` holds one table of driver entry points, resolved together from `libcuda.so.1` with `libloading`, so a missing library or symbol is a typed `Unavailable` error. This is the internal prototype's approach, chosen over `cudarc` (see Alternatives).

- The table starts at about 40 entry points: init, driver version, device and attributes, context, stream with priority, event, `cuMemAllocFromPoolAsync`/`cuMemFreeAsync`, pool attributes, `cuMemHostAlloc`, the copies, module load and get-function, `cuLaunchKernel`, and peer access.
- Each entry names the exported symbol, versioned where the driver versions it (`cuMemcpyHtoDAsync_v2`).
- `jolt-cuda`'s build script emits a `static_assert` against `cuda.h` for each entry's prototype and each driver type alias. nvcc compiles that translation unit in a `gpu-tests` build, which the GPU-less CUDA lane runs, so a signature or type that disagrees with the driver's header fails to compile, as kernel prototypes do.
- Each wrapper maps `CUresult` to `CudaError` at the call.

**Context.** A `Context` is bound to the thread that created it (`!Send`, `!Sync`). Device work happens on gang worker threads, never on rayon threads that might move between devices.

**Streams and lanes.** Each context creates its streams up front, one per `Lane` (`Compute` at high priority, `Transfer` at low priority). A `Fence` is a recorded event; it is `Send + Sync` so the orchestrator can wait on it.

**Memory.**
- `DeviceBuffer<T: DeviceCopy>` allocates from the context's stream-ordered pool on its owning lane's stream. Pool support (`CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED`) is checked at setup.
- CUDA requires every access to a stream-ordered allocation to come after the allocation and before the free in device execution order, and conflicting accesses from two streams must be ordered as well. `jolt-cuda` meets both by serializing each buffer's uses on one lane at a time:
  - A `DeviceBuffer` has an owning lane, at first the lane it was allocated on. The copy and launch APIs accept a buffer only on its owning lane's stream; otherwise they return `Fault` (a launcher contract violation) and enqueue nothing. Every use therefore follows the allocation and every earlier use, in stream order.
  - `hand_to(lane)` moves ownership. It records a `Fence` on the current owner's stream and makes the new lane's stream wait on it (`cuStreamWaitEvent`), so every earlier access on the old lane precedes every later one on the new lane. It changes the owner only after both calls succeed; if either fails, the buffer stays with its old lane, whose stream already orders its work. A batch handoff moves several buffers behind one fence.
  - `Drop` enqueues `cuMemFreeAsync` on the owning lane's stream, after every use in stream order.
  - One buffer is never used on two lanes at once. A kernel family that needs concurrent reads adds read sharing, with per-lane read fences, together with that family.

  Callers cannot bypass these rules, and they hold on error paths: a failed handoff leaves the buffer with a lane whose stream orders its work, and `Drop` frees there. After a sticky error (see Errors) the frees fail with the context; `Drop` logs the failure and does not panic.
- `CudaBackend::new` sets the pool's release threshold only when the caller has left the driver default. This is PR #1618's policy, with its test.
- `PinnedBuffer<T>` is page-locked host memory for staging. Its copies complete before they return, so the host may refill it at once. For a shard above 2^18 rows, the trace upload packs rows into two pinned halves, filling one while the other copies; smaller shards pack once and copy once (see Residency).
- `CudaConfig::debug_poison` fills new allocations with `0xA5` for kernel development. Sanitizer initcheck is the CI mechanism.

**Launch.** A kernel is declared once in a dependency-free `abi` module, in the set of kernels that one fatbin provides:

```rust
jolt_cuda::kernels! {
    pub struct FoldKernels<F: CudaField> {
        /// Bounds: reads `values[0..len)`, writes `out[0..len / 2)`.
        fn fold_halves(values: DevicePtr<F>, out: DevicePtrMut<F>, challenge: F, len: u32);
    }
}
```

The macro emits three things:
- the set, a struct with one field per kernel, which `Module::load::<FoldKernels<F>>` returns;
- a typed launcher per kernel, `FoldHalves::<F>::launch(&self, stream, grid, args…)`, which is `unsafe`, with the kernel's bounds contract closing its `# Safety` section;
- the C prototype for each instantiated field: `extern "C" __global__ void fold_halves__bn254_fr(jolt::Bn254Fr const*, jolt::Bn254Fr*, jolt::Bn254Fr, uint32_t);`.

Kernel modules wrap the launcher in a safe function that establishes the bounds, so there is one `unsafe` site per kernel. `Module::load` resolves every symbol of the set for the instantiated field when it loads, which is where invariant 12 is enforced.

**ABI structs.** `device_abi!` declares `#[repr(C)]` structs that cross to the device. It emits `const` offset and size assertions on the Rust side and a C struct with `static_assert(offsetof(...))` on the device side. It serves structs whose fields the declaring crate can see.

**The trace row.** `JoltTraceRow` is a 64-byte `#[repr(C)]` row in `jolt-riscv`, but its fields are private and its four value slots are aliased: what a slot means depends on the row's class. A load keeps its RAM address in slot 1, so its logical `rs2` value is 0; a store keeps its address in slot 3, so its logical `rd` write value is 0. `jolt-kernels-cuda` therefore cannot pin the row with `offset_of!`, and reading a slot as a register value would change the sumcheck. `jolt-riscv` owns both the layout and the decoding:
- B1 adds a `#[doc(hidden)]` const description of the row to `jolt-riscv`: its size, each field's offset (computed there with `offset_of!`), where the load and store class flags live, and a table mapping each `(logical value, row class)` pair to a slot or to zero, over the classes load, store and other. A single slot per value would not do: the RAM values switch slots by class (`ram_address` is slot 1 on a load, slot 3 on a store and zero otherwise; the RAM read and write values switch too).
- The row's own accessors are written over that description, so host and device decode from one owner.
- `jolt-kernels-cuda`'s header generator emits `jolt/trace_row.cuh` from it: the field offsets, compile-time checks on the split and alignment, and one device accessor per logical value.

**Field layer.**
- `include/jolt/field/bn254_fr.cuh` holds four-limb Montgomery arithmetic; `fp128.cuh` holds the Solinas `2^128 − C` arithmetic; `accum.cuh` holds accumulators with a stated `CAPACITY`, including the small-scalar `u64 × F` multiply-accumulate the pilot uses.
- Constants come from `jolt-field` through the generated `jolt/field/constants.cuh`.
- `include/jolt/warp.cuh` holds the warp and block reductions. It is the one place that uses `__reduce_*_sync` on sm_80+ and falls back to a shuffle butterfly on sm_75 (invariant 13).
- `CudaField` is implemented for `jolt_field::Fr` and the Akita `Fp128`. A field type gets device support by implementing `CudaField`, adding a header, and passing conformance; nothing else changes.

**Errors.** `CudaError` carries the failed operation, the `CUresult` code where there is one, and an `ErrorClass` taken from `jolt-metal`'s model:

| Class | Typical cause | Caller may |
|---|---|---|
| `Unavailable` | no driver, no device, compute capability below 7.5, built without device code | use a CPU backend |
| `Setup` | module load, missing symbol | use a CPU backend; report a bug |
| `Capacity` | admission refused, pool exhausted before work | decline (inside `Planned`) or re-plan |
| `Transient` | a failure after admission that leaves the context usable, such as `CUDA_ERROR_OUT_OF_MEMORY` after another process took the memory | fail the proof; the caller may re-prove on the GPU or the CPU |
| `Fault` | `CUDA_ERROR_LAUNCH_TIMEOUT`, illegal or misaligned address, lost device, uncorrectable ECC, a launcher contract violation, non-canonical readback | fail the proof; the caller may re-prove on the CPU |

**Sticky errors.** NVIDIA documents that after a launch timeout, an illegal or misaligned address, and several other failures, the process must be terminated and relaunched to use CUDA again; after most of them every later CUDA call in the process returns the same error. `CudaError::is_sticky()` reports those codes. Retiring and rebuilding the gang cannot recover from them: a `CudaBackend` that has seen a sticky error refuses every later proof with it, and another GPU attempt needs a fresh process. A CPU re-prove in the same process is unaffected.

**Gang.** `DeviceGang` runs one persistent host thread per worker, and each thread owns its `Context`. Callers install `GangService` implementations through a `ServiceFactory`. Requests and replies are owned `Send` values, and replies are gathered in worker order.

- After admission, the first error retires the gang. The gang drains every outstanding reply first. The reported error is deterministic: the most severe class wins, then the lowest worker index.
- Gang sizes are 1, 2, 4 or 8.
- The gang is generic over a `WorkerResource`, so its ordering and failure logic is tested on the host.

This replaces PR #1618's global context pool, thread-local current device and `transmute`-based worker pool. Only the foreground wave ships in A5; the background lane lands with its first consumer.

#### Build (`jolt-cuda-build`)

A build-dependency of `jolt-cuda`'s test kernels and of `jolt-kernels-cuda`.

- **Sources.** `Build::new("family").sources_in("cuda/").compile()` runs one nvcc invocation per family (a `.cu` file), not one concatenated translation unit. Families compile concurrently, at most Cargo's `NUM_JOBS` at a time, largest source first. Shared code arrives through `#include` from `DEP_JOLT_CUDA_INCLUDE`, which `jolt-cuda` exports with `links = "jolt-cuda"`.
- **Architectures.** `JOLT_CUDA_ARCHS` (default `75;80;86;89;90;120`) produces a fatbin holding SASS for each listed architecture plus `compute_75` PTX, so newer GPUs JIT-compile and listed ones load native code. The default list needs nvcc 12.8 or later (for `sm_120`); older toolkits set a shorter list.
- **Rebuild tracking.** nvcc `-MD -MF` depfiles drive `cargo:rerun-if-changed`, so editing a header rebuilds exactly its dependents; there are no hand-listed headers. A depfile cannot name a file added since the last build, so the helper also emits `rerun-if-changed` for each source directory, which Cargo rescans, and, when device code is enabled, `rerun-if-env-changed` for `JOLT_CUDA_ARCHS`, `NVCC` and `CUDA_PATH`.
- **Without the feature.** If the consumer's device-code feature (`cuda`, or `gpu-tests` for `jolt-cuda`'s test kernels) is off, the helper writes an empty fatbin and nvcc never runs. If it is on and nvcc is missing, the build fails with a message naming `NVCC` and `CUDA_PATH`.

#### Integration (`jolt-kernels-cuda`)

**Construction.** `CudaBackend::new(CudaConfig) -> Result<CudaBackend, CudaError>`:
1. opens the gang over `config.devices`;
2. checks each device's compute capability is at least 7.5 and that it supports memory pools;
3. loads every family's module on every worker;
4. records the device descriptors.

`CudaBackend::install` is implemented per concrete field, for `JoltBackend<Fr, PCS>` (Dory) and `JoltBackend<Fp128, PCS>` (Akita). It never checks a `TypeId` at run time. It overwrites the slots that have device support, each with a wrapper that runs the device path and keeps the slot's previous implementation as the fallback: a `DeviceSlot` around a batch member's `Box<dyn PrepareKernel>`, or one of the other slots' wrappers described below. Callers write `cuda.install(JoltBackend::optimized())`. This composes with `with_streaming`: a CUDA slot falls back to whatever was installed before it.

**DeviceKernel.**

```rust
pub(crate) trait DeviceKernel<F: CudaField + JoltField, R: ConcreteSumcheck<F>> {
    /// Pure: geometry, capability and per-worker device bytes. No device calls.
    fn plan(&self, cx: &PlanContext<'_>, inputs: &ProverInputs<'_, F, R>) -> Result<Plan, Decline>;
    fn prepare(&self, plan: Plan, session: &mut ProofSession, witness: &dyn JoltWitnessPlane<F>,
               inputs: ProverInputs<'_, F, R>)
        -> Result<Box<dyn SumcheckKernel<F, Relation = R>>, KernelError<F>>;
}
```

A scanner port's `prepare` builds the optimized CPU kernel, through its `__device` constructor, around a device scanner. A full device port's `prepare` returns its own `SumcheckKernel`.

**DeviceSlot<K, F, R>.** It lives in `jolt-kernels` and is exported through `__device`, so CUDA and Metal share it. `K` is an `AdmitKernel`, whose `admit` returns the member's kernel or a `Decline`. On a decline, `DeviceSlot`'s `PrepareKernel::prepare` calls `Policy::decline`, which records it on the prepare span and, under `Policy::Strict`, returns `KernelError::Unsupported`; otherwise the slot calls the fallback. `Policy::decline` is the only place that records a decline or applies Strict.

**Planned<K>.** CUDA's `AdmitKernel`, around a `DeviceKernel`. Its `admit` implements the first bullet of invariant 6 through `CudaConfig::plan_trace`, which the paired uni-skip front and `CudaInitial` also run, through `CudaConfig::admit_trace`:

1. Call `plan`.
2. Sum the plan's bytes over the workers that share each physical device, and admit only if each device's sum fits within its `free − config.reserve_bytes`. `free` is the driver's free memory plus the bytes the device's stream-ordered pool has reserved but not handed out, which the driver does not report as free; it is credited once per physical device. With gang `[0, 0]` and 8 GiB usable on the card, two workers asking 5 GiB each are declined with `Capacity` rather than admitted to fail mid-proof.
3. If admitted, call `prepare`. Otherwise return the `Decline`.

A `Decline` is a typed enum: `BelowMinimumSize`, `Capacity { needed, free }`, `DeviceLimit`, `UnsupportedShape(&'static str)`. It is not a string. `DeviceLimit` is for a device that reports a refused buffer or dispatch size only when asked, as Metal does; `Planned` never returns it.

`DeviceSlot` wraps a `PrepareKernel`, so a slot outside the sumcheck batches gets its own wrapper, admitted through the same `admit_trace`. A uni-skip front and its remainder exchange private state across a transcript challenge, so `CudaBackend::paired` admits the peak of both once in the front's `prepare`, and the remainder replays that decision. `CudaInitial` wraps the RAM-initial-opening evaluator: it admits a batch that holds advice and reports the evaluator that served the batch through `RamInitialOpeningEvaluation::evaluate_with_implementation`. A batch with only the program image needs no device work, so `CudaInitial` runs the previous evaluator without admission under every policy, `Policy::Strict` included, and reports that evaluator's type. Commit and joint-opening slots get the same admission when their first device kernel lands.

**Hybrid kernels and scanner seams.** This is the internal prototype's main structural speedup, and the pattern the pilot establishes.

- Many optimized kernels spend most of their time in one or two T-sized passes. The pilot computes a weighted suffix sum and a mid-sumcheck fold. The rounds run over √T-sized tables, where device launch costs can outweigh the arithmetic savings.
- Such a kernel moves those passes behind a scanner trait in `jolt-kernels`' optimized tier, for example `trait ClaimReductionScanner<F, N>` in `optimized::claim_reduction`, which the registers (`N = 3`) and instruction (`N = 5`) claim reductions share. The kernel is generic over the scanner. CPU and CUDA share the optimized rounds, claims and derived-table pins (invariant 14). Sixteen seams have no CPU scanner (invariant 14(a)): CPU instruction proofs keep the eager combined-table kernel, so only the device scanner instantiates `N = 5`; CPU increment proofs keep `IncKernel`, so outside tests only the device scanner implements `CycleScanner<F, 4, 2>`, the two-column form of the RAM RA claim reduction's seam; and the optimized CPU kernels of Spartan outer, Spartan product, RAM read/write checking, the RAM output check, RAM RAF evaluation, RAM value checking, register read/write checking, register value evaluation, instruction read-RAF, both phases of Booleanity and bytecode read-RAF, instruction and RAM read-address virtualization, the stage 6b advice and committed-program reductions and the stage 7 Hamming-weight reduction keep their own passes, so only the device supplies live `OuterScanner`, `ProductScanner`, `RamReadWriteScanner`, `RamOutputScanner`, `RamRafScanner`, `RegisterScanner`, `ValueScanner`, `ReadRafScanner`, `OneHotScanner`, `BooleanityCycleScanner`, `BytecodeAddressScanner`, `BytecodeCycleScanner`, `RaScanner` and `PrecommittedScanner` scanners.
- The trait and a constructor taking a scanner are exported through `jolt_kernels::__device`.
- `jolt-kernels-cuda` implements the scanner over `ResidentTrace`. A scanner that shards the trace computes partials over each worker's cycle shard, and the host adds them in worker order. Field sums are exact, so where the seam has a CPU scanner the device tables equal its tables, and on a device-only seam the round polynomials and output claims equal the optimized CPU kernel's. In clear builds the proof bytes are equal too; in `zk` builds invariant 1's fixed-challenge check and verification apply.
- Kernels whose tables stay T-sized for many rounds choose between invariant 14's two forms by the cost of the remaining rounds. Booleanity, bytecode read-RAF, instruction read-RAF, instruction and RAM read-address virtualization and RAM read-write checking keep the scanner seam through device-only scanners (invariant 14(a)): the scanner binds its device tables and returns per-round samples, while the host keeps the round polynomials and claims. `DeviceRamReadWrite` also keeps RAM read-write checking's derived-table pins on the host, and the device also runs instruction read-RAF's address-phase scans and flag reductions.

**Residency.** `ResidentTrace` is `ProofSession` state, created by the first admitted device slot. A slot that plans `TraceUse::AddressOnly`, such as the RAM output check or `CudaInitial`, creates it without uploading rows.

- Each worker reads the physical prefix of its power-of-two cycle shard once from `RandomAccessRows`. During pinned staging it splits each `JoltTraceRow` into four value slots (32 bytes) and a 32-byte metadata block. It interns the complete block in a per-shard dictionary. The bytecode PC accelerates lookup, but rows with the same PC can differ in their capture bits.
- The device holds 32 bytes of values and a four-byte dictionary index per live cycle, plus 32 bytes per dictionary entry. Bounded lookup caches can leave repeated entries for sparse PCs. Before the first scan, capacity planning allows for all blocks to be distinct. The upload span includes packing and transfer. `cuda_trace_bytes` counts the three buffers actually sent.
- It records the padded length. Kernels synthesize padding rows on the device; the host never materializes them.
- The upload is its own span, nested in the prepare span of the first admitted slot that needs rows, so benchmarks can report it separately.
- Because a `ProofSession` is bound to exactly one witness by `KernelContext`, residency needs no identity key. PR #1618 keyed it by the witness's address.
- Kernel-specific derived columns are per-worker state of the session's `ResidentTrace`, owned by the families that build them. Those that a later slot reads outlive the slot that builds them:
  - RAM read/write builds a packed RAM address per physical row; when RAM read/write ran on the host, the stage 5 RAM RA reduction's first scan builds it instead. The map stays until `ResidentTrace::ensure_hot` adopts it as the one-hot RAM column or the session releases: the reduction takes RAM read/write's map and keeps it again after its fold, and when the reduction runs on the host, `ensure_hot` takes RAM read/write's map directly.
  - Register read/write's destination byte per physical row stays until stage 5 register value evaluation reads it on the device or the eager `OptimizedRegistersValEvaluation` downloads it. `StreamingRegistersValEvaluation` reads the rows instead and never takes it.
  - `ResidentTrace::ensure_lookup` and `ResidentTrace::ensure_hot` build, on first use, the lookup indices and flags and the one-hot PC and RAM columns that instruction read-RAF, bytecode read-RAF, Booleanity, both read-address virtualizations and the stage 7 Hamming-weight reduction read. No consumer frees them.

  A column that nothing takes, because its consumer declined, ran on the host without taking it or does not run, stays until the session drops its `ResidentTrace`, whose release frees every worker's state for the proof. Until then later slots admit against that much less free memory.

**Error vocabulary.** B1 adds `KernelError::Device { source: Box<dyn Error + Send + Sync> }` in `jolt-kernels` for a failure during `prepare`. An in-round device failure is a `SumcheckKernelError::ComputeBackend { backend, message }`, which #2583 added. It carries the driver error's message instead of collapsing into `MissingEvaluationSource` as it does in PR #1618, but not the `CudaError`, so neither its class nor whether it is sticky can be read from it. The failure retires the gang, and the slot's next `prepare` returns `GangRetired`, or the sticky status, in a `KernelError::Device`. Neither error carries the failure's own class.

`KernelError::Device` and `SumcheckKernelError::ComputeBackend` are backend-agnostic and ungated. The Metal kernels use both: a `MetalError` that a slot's `prepare` handles itself is a `KernelError::Device`, and one raised in a helper it shares with the rounds stays a `ComputeBackend`.

**Provenance (S1).** Each batch member's `<Relation>::prepare` span records `kernel`, the type of the `SumcheckKernel` it built, from `SumcheckKernel::implementation()` (default `std::any::type_name::<Self>()`). `jolt-profiling` collects the `kernel` field of every span whose tracing target starts with `jolt_` into `summary.json` as `kernels: [{span, kernel}]`, one entry per distinct pair, in trace order. It skips other spans, because Akita's `stage3_setup_*` spans use the same field name. The record tells two implementations apart only when they are different kernel types, so a device-backed implementation must be a different type from its CPU fallback (invariant 7):
- A scanner-generic kernel names its scanner type, so a scanner port shows the CUDA scanner when its `DeviceSlot` is admitted. A declined slot shows the kernel its fallback builds, which names a CPU scanner only if it runs its passes through one, as the pilot's does. A device-only seam (invariant 14(a)) has no CPU scanner: its fallback is an optimized CPU kernel that names no scanner, such as `IncKernel` or `OptimizedInstructionReadRafKernel`, or one instantiated with a placeholder scanner type, `()` as in `RafEvaluationKernel<F, ()>` or the uninhabited `Infallible` as in `OutputCheckKernel<F, Infallible>`.
- A kernel that owns its device round loop is its own type.
- `RamAddressKernel` schedules RAM output and RAF address rounds when cycle rounds remain after the first phase. It forwards the wrapped kernel’s implementation name so provenance distinguishes CPU and device execution under either schedule.
- A record is written only when a member runs. An optional member whose instance is absent, such as an advice phase in a proof without advice, records nothing.
- The factory is not recorded, so two factories that build the same kernel type share an entry. Most eager and streaming pairs do: the eager and streaming RAM RA virtualization factories both build a `RamRaVirtualizationKernel`. So do some reference and optimized pairs: both tiers' advice claim-reduction factories build a `CycleReductionKernel`. The summary's `run.backend` and `run.streaming_families` tell such runs apart. The span label identifies the slot, since the registry has one `PrepareKernel` slot per relation.
- The uni-skip fronts record on their `prepare` spans and the RAM-initial-opening evaluator on `RamInitialOpeningEvaluation::evaluate`. The commit, joint-opening and round-scheduler slots gain a record in the PR that gives them their first device implementation.
- B1 adds a device slot's fields: on the same span `Planned` records `gang_size`, then `plan_bytes` once it has a plan, and `DeviceSlot` records the `Decline` when the member is declined. The summary's record gains `gang_size`, `plan_bytes` and `declined`, and `kernels` holds one entry per distinct record instead of per pair.

**Configuration.**

```rust
pub struct CudaConfig {
    pub devices: Vec<u32>,       // ordinals; duplicates allowed (tests)
    pub policy: Policy,          // Fallback (default) | Strict
    pub reserve_bytes: u64,      // per physical device, kept free at admission
    pub pool_release_threshold: Option<u64>,
    pub debug_poison: bool,
}
```

`jolt-prover`'s profiler builds it from `--gpus 0,1`, `--cuda-strict` and `--cuda-reserve`. Kernel tuning constants (window sizes, block sizes, minimum cycles per worker) are `const` items owned by their kernel module. A per-device plan table is a later, separate decision (`specs/jolt-metal-field.md`, "Direction: per-machine plans").

#### Pilot: registers claim reduction

Stage 3's registers claim reduction is the pilot. It is the smallest sumcheck that exercises every scaffolding layer:

- residency and the row decoding, because it reads the logical `rd` write, `rs1` and `rs2` values through the generated device accessors;
- the field layer and small-scalar accumulators;
- gang sharding, with worker-order partial sums;
- admission and decline;
- provenance;
- the `__device` export path;
- proof invariance across gang sizes.

The same relation exists in Dory and Akita builds, so it is the first kernel instantiated for both `Fr` and `Fp128`. Its prefix–suffix scan is shared with the Spartan shift and the instruction claim reduction, which port next.

- **Shape:** scanner port. The device runs the `eq(τ_hi)`-weighted `Q` build, `Q(x_lo) = Σ_{x_hi} eq(τ_hi)[x_hi]·(rd + γ·rs1 + γ²·rs2)(x_hi‖x_lo)`, at prepare, and the phase-2 fold of the three value columns by `eq(r_prefix)`. The √T-sized P·Q rounds and the dense tail stay on the host in `optimized::claim_reduction`, behind `ClaimReductionScanner<F, 3>`.
- **From PR #1618:** native-`u64` dot products per column, with γ applied after reduction; the fold that never builds a full field-valued copy of a column.
- **From the prototype:** the scanner seam itself; per-worker partials summed on the host in worker order rather than assembled on GPU 0; decline when cycles per worker fall below the kernel's minimum.
- **Why keep the scanner.** [B1's campaign at `cc7c148e7`](https://github.com/a16z/jolt/pull/2597) records the optimized CPU, scanner and PR #1618 measurements. The scanner beat CPU at both sizes. At 2^24 the gap to PR #1618 was concentrated in preparation and the first suffix round, which contain the two scans. The remaining rounds and claim extraction took about the same time. The gap was less than 0.02% of total prover time at either size. B1 keeps the shared host rounds under invariant 14(a).

#### PCS boundary

The execution backend is a value carried by `JoltBackend`. It is never a PCS type parameter and never a process global.

- **Dory commit.** The commit slot (`CommitWitness`) already hosts commitment compute. PR #1618's tier split (device row MSMs, then host tier-2 finish) is a good shape; its CPU half becomes a `jolt-dory` prover helper (`row_commitment_bases`, `finish_from_rows`) landing with the first device commit kernel. The `DoryScheme` proof, setup and hint types are unchanged. Unlike PR #1618's `CudaDoryScheme`, nothing is re-typed or re-decoded.
- **Dory opening.** The joint-opening slot already returns `MultilinearPoly` handles that "may be lazy or device-backed" (`specs/clean-slate-prover.md`, seam contract item 2). Device-backed `fold_rows` handles are in scope for kernel PRs. The reduce-round MSMs and pairings inside `dory::prove` are reached through static routine types (`JoltG1Routines`); accelerating them needs `dory-pcs` to accept routines as values.
- **Akita.** The commit and opening hooks need an upstream Akita compute-backend interface. Until it exists, `CudaBackend::install` for `Fp128` installs stage 1–7 slots only.

#### Observability

- A device slot call is recorded on the span of the slot it serves, which for a batch member is its `<Relation>::prepare` span: the kernel type (S1) and, from B1, the decline (if any), plan bytes and gang size.
- `CudaBackend` keeps a per-proof `TransferTally` (bytes and count per direction, plus wall time) in `ProofSession`; there are no global atomics. The profiler writes it to `summary.json`.
- Kernel timing uses CUDA events on the compute lane where a span would otherwise time an asynchronous call. This lands with the first kernel family that overlaps work.
- No `diagnostics` feature: diagnostics use tracing levels.

### Alternatives Considered

The two sources against this spec, dimension by dimension:

| Dimension | PR #1618 (Dory) | Internal prototype (Akita) | This spec |
|---|---|---|---|
| Crate layout | Everything in `jolt-kernels/src/cuda` plus `jolt-witness/src/backend/cuda` | `jolt-cuda` runtime crate, but it includes `jolt-kernels` headers and knows Jolt rows; kernels spread across `jolt-kernels`, `jolt-akita`, `jolt-cuda` | Protocol-free `jolt-cuda`; Jolt device code in `jolt-kernels-cuda`; seams in `jolt-kernels` exported through `__device` |
| Driver binding | `cudarc` 0.19 (driver + NVRTC, dynamic loading) | Raw driver API through `libloading`, typed errors | Raw driver API (prototype) |
| Device code build | One concatenated translation unit to a single-architecture cubin; a second NVRTC pipeline in `jolt-witness` | Per-file PTX at `compute_80`, JIT at load; hand-listed headers; two copies of `build.rs` | Shared build helper; per-family fatbin, SASS list plus PTX; depfile rebuilds |
| Kernel launch | 208 eagerly loaded handles in one context; about 1.5k untyped `.arg()` pushes | `&mut [*mut c_void]` argument arrays | `kernels!` typed launchers; prototypes checked by the C compiler |
| Layout sync | `#define`s guarded by source-grep tests | `offset_of!` pin for the trace row; modulus restated in `.cuh` | Generated headers plus a freshness test |
| Kernel shape | Rounds on the device, reduced tables assembled on GPU 0 | Device T-sized passes behind scanner seams; host √T rounds | Scanner ports by default; full device ports where tables stay large |
| Multi-GPU | Global pool, thread-local current device, `transmute` worker pool | `DeviceGang`: typed services, ordered replies, retire on failure, duplicate ordinals | `DeviceGang` (prototype), foreground lane only at first |
| Fallback | Missing device fails the proof; small sizes fall back to the reference tier | Decline before work, retire after admission | Decline before work, typed reason, recorded; Strict policy for tests |
| Configuration | `JOLT_CUDA_GPUS` env var, `--gpus` | About 25 env knobs, a defaults table copied into four crates, process-global selections | `CudaConfig` value; no proof-time env reads |
| PCS integration | `CudaDoryScheme`, a second PCS type (about 30 delegating methods) | Forked Akita compute traits; non-additive `cuda` feature | Backend value through existing slots; upstream hooks for opening |
| Field generality | BN254 only; generic `F` checked by `TypeId` at run time | `Fp128` only | `CudaField` impls; kernels templated over field |
| Architecture floor | sm_75 in CI | compute capability 8.0 required | 7.5; one code path per kernel |
| Verification | Reference-tier per-kernel tests; clear-mode proof byte-equality; GPU CI disabled | Proof byte-equality against the fork path; rented GPU CI for three crates; no clippy with `cuda` | Reference tier; byte equality in Dory clear and Akita; in ZK, fixed-challenge kernel equality and a verifying proof; Strict provenance; workspace clippy covers host code; hosted T4 lane |

1. **Rebase PR #1618 and merge it in slices.** Rejected as the scaffolding baseline:
   - its runtime layer would have to be rewritten anyway (global pool, god-object context, untyped launches, lossy errors);
   - `CudaDoryScheme` conflicts with main's verifier/prover PCS trait split;
   - its BN254-only `TypeId` dispatch cannot serve Akita.

   Its slot overlay, `ProofSession` residency, reference-tier tests, byte-equality e2e, pool policy and GPU-less CI lane are kept. Its Dory kernels are ported family by family onto this scaffolding.
2. **Upstream the internal prototype's runtime as is.** Rejected:
   - its runtime crate carries Jolt row knowledge and Akita kernels;
   - configuration is ambient (env-var defaults, process globals with last-writer-wins semantics);
   - its PCS path requires a forked Akita;
   - its `cuda` feature changes CPU behaviour.

   Its driver binding, gang, lanes, fences, decline/retire rule, canonical readback, scanner seams, split trace residency and duplicate-ordinal testing are kept.
3. **`cudarc` instead of our own driver bindings** (PR #1618 uses 0.19 with the driver, NVRTC and dynamic loading). `cudarc` offers bindgen-generated signatures for CUDA 11.4 through 13.3, handles whose drop errors are recorded on the context rather than panicking, pinned host memory, and NVRTC, cuBLAS and NCCL should a kernel need them. Rejected, whether we use its safe API or only its raw `sys` module:
   - its loader panics: a missing `libcuda` panics inside the first driver call, `CudaContext::new` included, and a missing symbol panics at its first call. `is_culib_present()` checks only the library.
   - its safe API makes choices our runtime reverses:
     - slices record read and write events and insert cross-stream waits implicitly, and turning that off is one `unsafe`, context-wide switch. Peer reads are not tracked either, so PR #1618 orders them by hand.
     - allocations use the device's default pool, so pool policy needs raw `sys` calls anyway, as PR #1618 makes.
     - contexts are `Arc`-shared and rebound on each call, where the gang wants worker-owned contexts.
     - launches push untyped arguments.
   - a build without the toolkit must pin one `cuda-*` version feature; PR #1618's `cuda-version-from-build-system` runs `nvcc --version` at build time.
   - five breaking releases between April 2025 and January 2026 (0.15 to 0.19), each touching all device host code, though only patch releases since.

   Our table is about 40 entry points, resolved together at `Device::open` into typed errors. Its one real cost, hand-written FFI signatures, is closed by compiling its C prototypes against `cuda.h` (A3). PR #1618's host code is rewritten onto typed launchers and the gang during each port, so the choice adds little porting work. Revisit if a kernel needs cuBLAS, NCCL or NVRTC.
4. **NVRTC at run time instead of nvcc at build time.** NVRTC removes the build-time toolkit, but moves compile errors into proving runs, adds startup latency and requires the NVRTC library at run time. Build-time fatbins with a PTX fallback catch errors in CI and load immediately.
5. **CUDA host code inside `jolt-kernels` behind a feature** (both sources). Scanner ports would then reach optimized-kernel internals without an export. Rejected:
   - it puts a build script, an optional runtime dependency and CUDA cfgs into the crate every CPU build compiles;
   - with the feature off, the CUDA code goes unlinted by the ordinary workspace jobs.

   The cost of the sibling crate is the `jolt_kernels::__device` export surface, kept small by adding each item with its first caller.
6. **Full device round loops for every relation** (PR #1618). Rejected as the default: after a kernel's T-sized passes, its rounds run over √T-sized tables, where launch and synchronization cost more than the arithmetic. It also restates round logic in device code. Kept for kernels whose tables stay large.
7. **A compute capability 8.0 floor** (the prototype). Rejected:
   - GitHub's only hosted GPU runner is a T4 (7.5);
   - the prototype uses sm_80-only instructions in just two headers: warp `__reduce_*_sync`, which `jolt/warp.cuh` covers with a fallback, and `cp.async` in an Akita commitment kernel, which is out of scope here;
   - PR #1618 already targets sm_75.
8. **A separate packed host trace** (PR #1618). Materializing another trace for upload would require another pass and another trace-sized allocation. Instead, the worker packs the existing rows directly into bounded pinned buffers as it uploads each shard. Device code decodes both halves through `jolt-riscv`'s layout description.
9. **A CUDA feature that selects the backend at compile time.** Rejected by `specs/clean-slate-prover.md` ("Cargo features never select among compiled-in backends; they may gate linkage"). `cuda` gates linkage; `--backend cuda` selects.

## Documentation

- `crates/jolt-cuda/README.md`, in the shape of `crates/jolt-metal/README.md`:
  - requirements (driver; compute capability 7.5 or later; memory-pool support);
  - the error-class table;
  - the GPU-test, architecture-branch and report rules;
  - the constant-time non-guarantee.
- `book/src/dev/cuda.md`: building with `--features cuda`, `JOLT_CUDA_ARCHS`, running `gpu::` tests, `scripts/cuda-report.sh`, running a benchmark campaign with `scripts/cuda-campaign.sh`, the porting checklist, and attribution.
- `book/src/usage/profiling/zkvm_profiling.md`: `--backend cuda`, `--gpus`, `--cuda-strict`, and the `kernels` and `transfers` sections of `summary.json`.
- `book/src/dev/testing-gates.md`: the CUDA lanes and the `gpu` label.

## Execution

Each PR builds, lints and tests on its own and leaves main shippable. A-series PRs have their tests, the probe example and the report script as in-repo callers, as `jolt-metal` landed. Integration abstractions (`CudaBackend`, `DeviceSlot`, `ResidentTrace`, `__device`) land with the pilot that uses them, per the rule against callerless abstractions.

| PR | Title | Depends on | Size (non-test lines, approximate) | Co-authors, by source |
|---|---|---|---|---|
| S1 | Kernel provenance in prepare spans and `summary.json` | — | 100 | — |
| A1 | `jolt-cuda`: driver, devices, errors, probe, report script, isolation check, GPU-less lane | — | 1,050 | #1618 (GPU-less lane); prototype (driver table) |
| A2 | `jolt-cuda`: streams, fences, pooled buffers, pinned staging | A1 | 1,200 | #1618 (pool policy, staging); prototype (lanes, fences) |
| A3 | `jolt-cuda-build`, `kernels!`/`device_abi!`, `Module`, header generation, sanitizer report | A2 | 1,300 | — |
| A4 | Device field arithmetic and warp primitives: `CudaField`, BN254 `Fr` and `Fp128` headers, conformance | A3 | 1,100 | #1618 (BN254 `Fr`); prototype (`Fp128`, warp reductions) |
| A5 | `DeviceGang` | A2 | 900 | prototype (gang) |
| A6 | Hosted T4 GPU lane | A3 | 150 | #1618 (lane design) |
| B1 | `jolt-kernels-cuda`: `CudaBackend`, `DeviceSlot`, `ResidentTrace`, `__device` seams, error variants, profiler `--backend cuda`, campaign script, pilot scanner | S1, A4, A5 | 2,600 | #1618 (overlay, residency, pilot sums); prototype (scanner seam, raw-row residency, decline and retire) |
| B2 | E2E arms in Strict policy: byte equality in Dory clear and Akita, verification in Dory ZK, gangs `[0]` and `[0,0]` | B1, A6 | 600 | #1618 (byte-equality harness); prototype (duplicate ordinals) |

S1 and A1 can proceed in parallel. After A2, the A3 → A4 chain and A5 proceed in parallel. A6 lands once a16z IT has provisioned the runner; nothing before B2 waits for it.

**S1 — Kernel provenance.**
- *Contents:* `SumcheckKernel::implementation()` (default `type_name`); the stage drivers record it as `kernel` on each member's `<Relation>::prepare` span; `jolt-profiling` collects `kernels` into `summary.json`; the field is additive, so the taxonomy version is unchanged.
- *Accept when:*
  - a `jolt-profiling` test builds `kernels` from a trace, one entry per distinct pair in trace order, and skips a dependency's span that carries a `kernel` field;
  - a `jolt-prover` test profiles a generated stage driver and finds each present member's kernel type in `kernels`, and no entry from an absent optional member;
  - `profiling_smoke` asserts that the registers claim reduction's entry names the reference kernel;
  - no proof-byte change.

**A1 — Driver and devices.**
- *Contents:* `sys` driver table; `Device::count`/`open`; `DeviceDescriptor` (name, compute capability, SM count, memory, PCI bus, memory-pool support, driver version); thread-bound `Context`; `CudaError`/`ErrorClass`; `examples/cuda_probe.rs` (exit 0 or 2, `--bandwidth` added in A2); the `gpu-tests` feature, empty until A3, gating `jolt-cuda`'s device tests; `scripts/cuda-report.sh` (probe, `gpu::` tests and versions, as Markdown); `scripts/check-gpu-isolation.sh` and the toolkit-free doc step (invariant 3) in `rust.yml`; `.github/workflows/cuda.yml` GPU-less job (toolkit container, clippy, host tests under `not test(/(^|::)gpu::/)`, probe exits 2).
- *Accept when:*
  - it builds without a toolkit on Linux and macOS;
  - a `gpu::` test opens device 0 and reads its descriptor;
  - the crate-root no-panic lints are on;
  - the isolation self-test passes.

**A2 — Memory and transfers.**
- *Contents:* `Lane`, `Stream`, `Fence`; `DeviceBuffer<T>` on stream-ordered pools, with lane ownership and `hand_to`; pool-threshold policy; `PinnedBuffer<T>` and two-buffer staged copies; per-context `TransferTally`; `debug_poison`.
- *Accept when:*
  - `gpu::` tests cover round trips of every copy path, staging at sizes that are not a multiple of the stage, fence ordering across lanes, and threshold respect (PR #1618's test);
  - `gpu::` tests cover each cross-lane case: a first write on the compute lane right after allocation on the transfer lane and a handoff; an overwrite on the transfer lane, after a handoff back, while the compute lane's earlier read is still queued, leaving that read's result unchanged; and a drop right after a handoff, with the freed bytes reused by a new allocation and the earlier copy's result intact. From A3 on, memcheck reports no access after free;
  - a use on a non-owning lane returns `Fault` and enqueues nothing;
  - `cuda_probe --bandwidth` reports pinned H2D and D2H bandwidth.

**A3 — Build, ABI, launch.**
- *Contents:* the `jolt-cuda-build` helper (arch list, fatbin, depfile, include export, empty-fatbin path without the feature); `kernels!` and `device_abi!`; `Module::load` with eager symbol resolution; header generation plus freshness test; the driver-table prototypes compiled against `cuda.h`; nvcc and the test-only kernels under `jolt-cuda/tests/kernels/`, attached to the `gpu-tests` feature and compiled into a test fatbin that production code never loads; `examples/launch_latency.rs` over the test fatbin's empty kernel; the four `compute-sanitizer` tools (memcheck, racecheck, initcheck, synccheck) in `scripts/cuda-report.sh`.
- *Accept when:*
  - the compile-fail fixture (a definition whose parameters disagree with its declaration) fails in the CUDA lane, and so does a driver-table entry whose signature disagrees with `cuda.h`;
  - editing an included header rebuilds its dependents, adding a `.cu` file builds it, and changing only `JOLT_CUDA_ARCHS` rebuilds the fatbin;
  - a missing symbol surfaces as `Setup` from `Module::load`;
  - a `gpu::` test shows that `Fence::wait` returns only after the work its lane enqueued before the fence, through a test kernel that writes mapped page-locked memory, which the host reads without synchronizing the lane (A2 enqueues no such work);
  - `launch_latency` reports launch-plus-sync latency on a GPU.

**A4 — Device field arithmetic and warp primitives.**
- *Contents:* `include/jolt/field/{bn254_fr,fp128,accum}.cuh`; generated `constants.cuh`; `include/jolt/warp.cuh`; `CudaField` for `Fr` and `Fp128`; `Bn254FrLimbs` and a checked `Fr` constructor from Montgomery limbs in `jolt-algebra` (invariant 10); conformance, accumulator-capacity and warp-reduction tests, including `u64 × F` multiply-accumulate.
- *Accept when:*
  - every operation is bit-exact with `jolt-field` on random and edge vectors on the T4;
  - the sm_80+ branch of `warp.cuh` passes the same tests in a local report;
  - a capacity test at exactly `CAPACITY` worst-case terms passes;
  - non-canonical readback returns `Fault`, including BN254 limbs equal to or above the modulus.

**A5 — Gang.**
- *Contents:* `DeviceGang<R: WorkerResource>` with the CUDA resource; `GangService`/`ServiceFactory`; waves; ordered replies; deterministic error selection; retire on failure; duplicate ordinals.
- *Accept when:*
  - host tests prove reply order and error determinism under injected failures and a panicking service;
  - `gpu::` tests run a two-worker gang on `[0, 0]`.

**A6 — Hosted GPU lane.**
- *Contents:* a `cuda.yml` GPU job on GitHub's hosted T4 GPU larger runner (NVIDIA GPU-optimized image). Pushes to main use the same path filter as the GPU-less lane. PRs admitted with the `gpu` label run regardless of the files changed. The job runs `scripts/cuda-report.sh` with no secrets, on the admitted SHA. Admission follows the `benchmark` label's rules and reuses their check in `scripts/bench/ci.py`, generalized over the label name, rather than restating it:
  - an admission step that runs no PR code checks, through the API, that the latest `gpu` label event came from an actor with the `maintain` or `admin` role; the label's presence alone admits nothing;
  - on a same-repository PR the admission covers later pushes, since pushing to the branch already takes write access;
  - on a fork PR it covers only the head SHA its own `labeled` event names. After a push to the fork, nothing runs on the GPU until a maintainer reviews the new head and removes and re-applies the label.
- *Accept when:*
  - the job runs the A-series `gpu::` tests and the sanitizer pass clean on main;
  - the admission check refuses a label applied by an account without `maintain` or `admin`, and a fork head pushed after the label.

**B1 — Integration with the pilot.**
- *Contents:*
  - the `jolt-kernels-cuda` crate, with features `cuda` (nvcc, embedding), `zk`, `field-inline` and `akita`, forwarding to `jolt-kernels`;
  - `CudaConfig`, `CudaBackend::{new, install}` for `Fr` and `Fp128`, `DeviceKernel`, `DeviceSlot`, `Decline`;
  - `ResidentTrace`, with `jolt-riscv`'s trace-row description and the generated `jolt/trace_row.cuh`;
  - `KernelError::Device`;
  - `RegistersScanner` in `jolt-kernels`' `optimized::registers_claim_reduction`, with the existing code as `CpuRegistersScanner`, exported with the kernel's scanner constructor through `jolt_kernels::__device`;
  - the CUDA registers scanner, templated over `CudaField`;
  - the `jolt-prover` `cuda` feature with `--backend cuda`, `--gpus`, `--cuda-strict`, and the `summary.json` sections;
  - `scripts/cuda-campaign.sh` (see Benchmark campaigns).
- *Accept when:*
  - the CUDA scanner's `Q` and fold tables equal the CPU scanner's at 2^10–2^20 cycles on `Fr`, and on `Fp128` in an `akita` build, at gangs `[0]` and `[0, 0]`, on traces whose loads and stores have nonzero addresses, such as the `memory_ops` guest's;
  - the kernel's round polynomials and output claims equal the reference tier's, in clear and `zk` builds;
  - host admission tests decline gang `[0, 0]` when the two workers' combined demand exceeds the card;
  - a forced `Capacity` decline is recorded and falls back under `Fallback`, where the pilot's `kernels` entry names the CPU scanner, and errors under `Strict`;
  - the registers claim reduction meets the [pilot CPU speedup requirement](#performance) at both sizes. The PR body records the measured commit, paired CPU and CUDA times, comparison with PR #1618, trace bandwidth and full prover times.
  - `profile --backend optimized` shows no regression beyond noise.

**B2 — E2E.**
- *Contents:* `CudaBackend` arms in `crates/jolt-prover/tests/e2e_matrix.rs` (behind `cuda`), in Strict policy at gangs `[0]` and `[0, 0]`, plus `[0, 1]` when two devices exist. They assert proof bytes equal to `optimized()` in Dory clear and Akita builds, a verifying proof in Dory ZK builds (invariant 1), and the served-by set in all three. The A6 job runs them; benchmark campaigns run `[0, 1]`.
- *Accept when:* the GPU lane passes them; the GPU-less lane compiles them.

**Shared overhead investigation (parallel with B2).** Start from B1's campaign traces while B2 adds the Strict proof matrix and CI coverage. Only B2 depends on A6. Neither track waits for the other.

Measure pinned staging and trace transfer separately from allocation, dispatch, synchronization and readback in the two scanner calls. Compare resident-trace timings with full proofs on the same host. Report the time attributable to each cost and which other families pay it. Land measured runtime fixes separately, preserving the scanner interface, proof invariance, fallback behavior and provenance (invariants 1, 6 and 7). Keep GPU timing runs isolated from B2 tests. [CUDA shared overhead in B1](2585-cuda-shared-overhead.md) reports the measurements and the first fix: parallel trace staging, with the staging buffers kept across proofs.

#### Kernel porting (Phase C, after B2)

**Source strategy.**
- Port the Dory kernels from PR #1618 onto this scaffolding, family by family.
- For each family, read the prototype's kernel for the same relation and adopt its techniques wherever they apply over BN254:
  - the scanner shape;
  - split trace residency;
  - per-worker partials gathered in worker order;
  - fused passes, and fewer synchronizations per round;
  - per-stage release of derived columns.
- Prototype code that uses sm_80-only instructions goes through `jolt/warp.cuh` or a new primitive there (invariant 13).
- Write the device code as field templates, so each port also instantiates for `Fp128`. The PR body states which instantiations it tests, per CLAUDE.md's rule on other implementations.

**Order.** Stage order, starting with the families that share the pilot's prefix–suffix scan (Spartan shift, instruction claim reduction). Then the families that need full device ports. The PCS families follow, once their upstream hooks exist.

**Benchmark targets.** Check each family's CPU speedup and the completed stage's aggregate time at the next [benchmark campaign](#performance). A kernel PR needs no campaign. A PR claiming a speedup gives a same-GPU table and names the technique responsible.

**Checklist per port.**
1. Add the family `.cu` under `crates/jolt-kernels-cuda/cuda/`, as a template over the field type.
2. Declare its kernels in the family's `abi` module and regenerate headers.
3. Implement either a scanner (form a, invariant 14; the seam and constructor go through `jolt_kernels::__device`) or a `DeviceKernel` with a pure `plan` and `prepare` (form b).
4. Add one installer line.
5. Add tests against the CPU scanner or the reference tier at small sizes, plus the existing Strict e2e, whose expected served-by set gains the port's kernel type. That type differs from its CPU fallback's (invariant 7).
6. If the PR claims a speedup, add its same-GPU table.
7. Add the co-author trailers for each source the port draws on (see Attribution).

#### Attribution

Both sources may be ported and published: PR #1618's author has licensed us to port its code as we see fit, and the prototype's code is cleared for publication. Every scaffolding or kernel commit that takes code or ideas from a source carries that source's trailers.

- **PR #1618:** the address on all of PR #1618's commits.

  ```text
  Co-authored-by: Ben Hamlin <hamlinb@galois.com>
  ```

- **The prototype:** a trailer for each author of the prototype files the commit draws on, as `git log` on those files shows, with the address that author uses on main. Nearly all of the prototype's CUDA code is Alberto Centelles's, and some is Justin Thaler's:

  ```text
  Co-authored-by: Alberto Centelles <centelles.alberto@gmail.com>
  Co-authored-by: Justin Thaler <39494992+GUJustin@users.noreply.github.com>
  ```

The repository squash-merges with the PR's commit messages as the squash body (`squash_merge_commit_message: COMMIT_MESSAGES`), so a trailer in any of the PR's commits reaches main. Whoever merges confirms the trailers are in the squash message before merging. The co-author column in the table above marks the scaffolding PRs that need them. When in doubt, credit.

#### Prototype migration (after A4 and A5)

Once both A4 and A5 have merged, `jolt-cuda` provides the driver, memory, build, launch, field and gang layers the prototype's runtime provides. A5 alone is not enough: it can merge right after A2, before A3's fatbin loading and typed launch and A4's `Fp128` arithmetic. The prototype then moves its Akita kernels onto `jolt-cuda` and retires its own runtime crate, so the two runtimes cannot drift apart, and upstreaming its Akita PCS kernels later becomes a port rather than a merge.

- Runtime pieces the prototype needs that main lacks, such as the gang's background lane, deferred frees and the slab allocator, stay in the prototype until a main kernel needs them, then land with that kernel (see the next section).
- Its sm_80+ code (`cp.async`, and TMA on sm_90) comes upstream only through `jolt-cuda` primitives with a 7.5 path (invariant 13).
- Its dependence on a forked Akita compute interface is unchanged; the upstream interface remains an open question.

#### Seams that land with a consumer

These come from the internal prototype, are CPU-testable and keep proofs byte-identical. They have no caller until a device kernel family needs them, so each lands with that family and a measurement:

- `ProveRounds::split_round` with `SplitRound` (begin and finish halves) and an `OverlappedRounds` scheduler. Together these let a device `RoundScheduler` launch every member's round before one synchronization. This is the "member group" extension `specs/clean-slate-prover.md` defers.
- `PrepareKernel::prepare_staged` and `StagedKernel`, which batch prepare-time device work across a stage's members.
- The Dory tier-split helpers in `jolt-dory`, landing with the first device commit kernel.
- The gang background lane, deferred frees, the slab allocator and NUMA confinement.

### Decisions

- **GPU CI runs on GitHub's hosted T4 GPU larger runner** (`jolt-gpu-t4`) on CUDA-related pushes to main and on PRs with a maintainer-applied `gpu` label.
- **Performance is measured in benchmark campaigns on rented RTX 5090s**, at the milestones in "Benchmark campaigns", not per PR.
- **`jolt-cuda` owns its driver bindings** rather than depending on `cudarc` (Alternatives, item 3).
- **The minimum compute capability is 7.5**, checked in `CudaBackend::new`, with one code path per kernel.
- **Device code lives in a separate `jolt-kernels-cuda` crate.** `jolt-kernels` exports seams through `__device`.
- **The pilot is a sumcheck, not the PCS:** the registers claim reduction, as a scanner port.
- **Port strategy and attribution** are as in "Kernel porting" and "Attribution". The prototype's code may be published, and its authors are credited as PR #1618's author is.
- **The prototype moves onto `jolt-cuda` after A4 and A5**, as in "Prototype migration".

### Open Questions

1. **Upstream hooks.**
   - `dory-pcs` routines as values, for the device Dory opening.
   - A public Akita compute-backend interface, for the device Akita commit and opening.

   Both are owned outside this repository and gate their kernel families, not this scaffolding.

## References

- PR #1618, "feat(cuda): add CUDA backend", head `9413a5516`, merge base `8cb3b153e`.
- The internal prototype: `a16z/jolt-private` (a private repository), branch `dev` at `a3c1af9e8`.
- `cudarc` 0.19.8: `src/driver/sys/mod.rs` (dynamic loader) and `src/driver/safe/core.rs` (contexts, event tracking, allocation).
- `specs/clean-slate-prover.md`, "The backend seam" (slot registry, partial backends, seam contract, member-group extension).
- `specs/jolt-metal-field.md` and `crates/jolt-metal/README.md` (runtime crate shape, error classes, isolation check, local report).
- `crates/jolt-kernels/src/backend.rs` (`JoltBackend`, `PrepareKernel`, `ProofSession`); `crates/jolt-kernels/src/optimized/mod.rs` (`with_optimized_compute`); `crates/jolt-kernels/src/optimized/registers_claim_reduction.rs` (the pilot's CPU kernel); `crates/jolt-sumcheck/src/prover.rs` (`RoundScheduler`); `crates/jolt-witness/src/lib.rs` (`__private`, the export-pattern precedent).
- GitHub Docs, "Larger runners reference": specifications for GPU larger runners.
- CUDA Driver API: stream-ordered memory allocator, `cuLaunchKernel`, module management. nvcc `-gencode` and fatbinary. `compute-sanitizer` (memcheck, racecheck, initcheck, synccheck).
