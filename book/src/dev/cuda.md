# CUDA prover kernels

The CUDA backend starts from the optimized prover, including any streaming
selection. It accelerates stage 1 Spartan outer and stage 2 Spartan product on
the ordinary RV64 profile. Both profiles accelerate instruction claim
reduction, RAM read/write, RAM output check and RAM RAF evaluation in
stage 2, Spartan shift, registers claim reduction and instruction input
in stage 3, the initial RAM advice evaluation, register read/write and RAM
value checking in stage 4, and RAM RA claim reduction, register value
evaluation and instruction read RAF in stage 5. Stages 6a and 6b
accelerate the address and cycle phases of bytecode read RAF and
Booleanity, and stage 6b also accelerates instruction and RAM
read-address virtualization, the Dory increment reduction and the cycle
phases of the advice and committed-program claim reductions. Stage 7
accelerates the Hamming weight reduction. Dory uses BN254 Fr and Akita
uses Fp128. PCS commitments and openings run on the host.

The instruction and registers claim reductions each run two scans over the
same resident trace, and the optimized host kernel owns their rounds, output
claims and derived-table checks. For instruction, that host kernel is the
prefix–suffix kernel that registers also uses, while CPU instruction proofs
run an eager combined-table kernel.

Large shards defer dense tables to bound device memory. Each family's
planner names a byte budget: `PRODUCT_BYTES` in `spartan.rs`, the selector
budgets in `one_hot.rs`, and the instruction input, read-RAF and value
limits beside their planners. `rounds::dense_rows` turns a budget into the
largest power-of-two row count that fits with a half-size bind target.
Until a shard's bound table fits, the Spartan, instruction input, value and
read-RAF scanners recompute each bound entry from its window of source rows,
weighted by the equality polynomial of the bound prefix challenges
(`rounds::BindPrefix`). The first round that fits stores the table. Shards
whose table fits from the start store it in the first round that can: round
zero for Spartan, the first bind for the others. On Fp128, a Spartan outer
worker with at least 1024 cycles whose half-size table fits instead records
each cycle's Bz values and Az guard bits in round zero and stores the table
at the first bind.

Each Spartan family admits its uni-skip front and remainder together. The
scanner evaluates the extension nodes from the resident rows. The remainder
rounds store the two factor columns once they fit the dense budget, then
fold them while reducing the round endpoints. At 128 pairs per worker it
returns the remaining tables in cycle order. The optimized host kernel
runs the remaining folds, owns the round polynomials and checks derived
values. The field-inline profile keeps both families on the CPU.

When the GPU serves instruction claim reduction and Spartan product, the
instruction prefix fold also computes the five product flags. The product
scanner uses the folded rows to recover all ten shared openings at the
batch challenge point. If the instruction slot declines, the product
scanner runs that fold itself and publishes the openings for the host
instruction kernel.

RAM output check reuses the final image from RAM read/write when available
and needs no trace upload. Worker zero sums high-address rows with identical
IO masks, keeping the two possible partial rows separate. The host runs the
low-address rounds on these sums. A second scan folds the entire final image
at the low challenges for the remaining rounds and the final opening.

RAM read/write checking supports cycle-first binding on domains with at
most 2³⁰ cycles and 2³⁰ words. Workers compact mapped accesses from their
resident rows and fold the sparse matrix locally. The first worker gathers
one bound row per shard and completes the cycle and dense address rounds.
The host reconstructs the round polynomials and checks the derived claims.

RAM RAF evaluation folds the resident rows into one table per worker.
Each mapped access contributes its cycle weight to its word. The host
adds the shards in worker order and reuses the optimized address rounds.

Instruction input reads resident rows in round zero and stores ten bound
columns on the device at the first bind that fits the dense budget. Each
later scan binds the columns and computes the next round's samples in one
pass. At 128 pairs per worker the streaming kernel gathers the columns and
finishes with the optimized dense rounds on the host.

Stage 4 batches the initial RAM advice evaluations. Workers split the
trusted and untrusted advice by address and return partial sums in shard
order. The host evaluates the sparse program image and assembles the
opening values in request order. This slot needs no trace upload.

RAM value checking and register value evaluation share a scanner that reads
resident rows for the first round and for each bind until the bound columns
fit the dense budget. Each worker builds and binds split less-than weights
on device and samples the bound increment and address selector over its
physical prefix. The optimized host kernel resumes at 32 pairs per worker.

Register read/write supports cycle-first binding. A mask pass validates
register indices, records each row's destination byte, collects the live
register set and computes the first round from row pairs. The next five
rounds, window widths 2 through 32, rebuild operand masks for tiles of 32
cycles in shared memory from the resident rows. Later rounds sum each
window of bound cycles into per-register buckets in shared memory. Once a
window reaches its materialization width, at most 512 cycles, each worker
folds the touched registers of every window into one row. Workers pack
these columns in warp multiples and bind in place, doubling the distance
between surviving rows. At one pair per worker they return two rows to the
optimized CPU kernel for the last cycle and address rounds. That kernel
requests q(1) only when the round's equality factor vanishes at one.
Register value evaluation consumes the destination bytes on device, or
reads the integer operands directly if the host handled stage 4. The eager
stage 5 host kernel requests a download only when it needs the bytes. The
streaming stage 5 host kernel reads the rows instead, so the bytes stay on
the device until the proof ends.

Stage 5 reduces the RAM read-address claims from RAF evaluation, read/write
and value checking. RAM read/write retains a packed address per physical
row on each worker. The reduction computes all three prefix tables from
these addresses, then folds them against the prefix challenges. When RAM
read/write ran on the host, the reduction builds the same map from the
resident rows in the prefix scan.
The optimized host kernel runs both sets of rounds and checks the openings.

Instruction read RAF derives the 128-bit lookup indices and packed table
and RAF flags from the resident rows. Each worker keeps its own physical
prefix and reports which tables are present. The device reduces suffix
contributions in the address rounds. In the cycle rounds it rebuilds the
columns from the lookup indices until they fit the dense budget, then folds
them. It also reduces the table and RAF flag openings. The host assembles
the round polynomials and computes the RA openings from the folded columns.

Bytecode read RAF accumulates cycle equality weights at the bytecode PCs.
Each worker processes its shard and binds the dense address tables on the
device. The optimized host kernel supplies the stage values and recovers
the openings from the reduced tables. In stage 6b the device evaluates
the lazy bytecode selectors alongside the cycle coefficients. At 32 pairs
per worker it returns the bound columns to the optimized host rounds.

Booleanity uses the instruction lookup indices, bytecode PCs and packed RAM
addresses retained by stage 5. A worker builds missing columns from the
resident rows. Instruction and bytecode padding select address zero. RAM
padding contributes no address. The host combines the per-worker histograms
and runs the optimized address rounds. In the stage 6b cycle phase the
workers expand branch weights lazily, at least until the dense selectors
fit the family's budget, and fuse binding with evaluation.
At 32 pairs per worker the host gathers the bound columns and finishes
the dense rounds. Even columns with zero batching weight are opened.

Instruction read-address virtualization groups four committed selectors
per virtual column. Workers reuse the lookup indices retained by stage 5,
or build them from the resident rows, and evaluate the quartic product
while binding the selectors. The host combines the samples in worker
order and finishes at 32 pairs per worker.

RAM read-address virtualization uses the same cycle binds with the
packed address map. Workers ignore absent addresses and return the
remaining selector columns in cycle order.

Dory stage 6b reduces RAM and register increment claims in two passes over
resident rows. Workers project the signed differences against four cycle
points, then fold the two increment columns at the prefix challenges.
The host runs the same split cycle rounds as the RAM read-address reduction.

For scheduled advice and committed-program reductions in stage 6b, the
optimized kernels arrange the value and equality columns in opening order.
The first CUDA worker reduces the samples at zero and two and binds the
columns while more than 128 pairs remain. The host handles inactive
rounds, finishes the remaining rounds and passes the bound columns to
stage 7. These slots need no trace upload. A stage 7 address phase has
at most eight variables, or 128 pairs, so the host runs it.

The stage 7 Hamming weight reduction reuses the Booleanity histogram
kernel with the new cycle challenge. The host adds the workers’
contributions before binding the small address tables. Dory recovers the
digit-zero bucket for instruction and bytecode from the total mass. Akita
omits it. Both keep the digit-zero bucket for mapped RAM accesses and skip
cycles without a memory access.

Sixteen scanner seams are device-only. The optimized CPU kernels of the
instruction reduction, the increment reduction, Spartan outer, Spartan
product, RAM read/write checking, RAM output check, RAM RAF evaluation,
RAM value checking, register read/write checking, register value
evaluation, instruction read RAF, both phases of Booleanity and bytecode
read RAF, instruction and RAM read-address virtualization, the stage 6b
advice and committed-program reductions and the stage 7 Hamming weight
reduction keep their own passes, so no CPU scanner implements the
five-column `ClaimReductionScanner`, the two-column `CycleScanner`,
`OuterScanner`, `ProductScanner`, `RamReadWriteScanner`,
`RamOutputScanner`, `RamRafScanner`, `RegisterScanner`,
`ReadRafScanner`, `BooleanityCycleScanner`, `BytecodeAddressScanner`,
`BytecodeCycleScanner`, `PrecommittedScanner`, the `OneHotScanner` that
the Booleanity address phase and the Hamming weight reduction share, the
`RaScanner` that both read-address virtualizations share, or the
`ValueScanner` that RAM value checking and register value evaluation
share. A declined slot runs that optimized CPU kernel, and the profile
records a type that names no scanner, such as `IncKernel`, or carries a
placeholder scanner type, `()` or the uninhabited `Infallible`. Only the
GPU tests
`instruction_rounds_and_claims_match_reference_for_all_tags`,
`outer_front_rounds_and_openings_match_reference`,
`outer_tables_deferred_to_width_64_match_reference`,
`product_uniskip_rounds_and_openings_match_reference`,
`product_tables_deferred_to_width_64_match_reference`,
`sparse_ram_binds_and_gather_match_reference`,
`output_rounds_and_opening_match_reference_without_trace_upload`,
`ram_raf_matches_reference_with_collisions_across_shards`,
`ram_value_binds_odd_prefixes_across_shards`,
`ram_value_tables_deferred_to_width_64_match_reference`,
`register_window_binds_and_operand_openings_match_reference`,
`register_value_reads_rows_without_a_device_handoff`,
`register_value_tables_deferred_to_width_64_match_reference`,
`read_raf_matches_reference_across_partial_and_empty_shards`,
`read_raf_tables_deferred_to_width_64_match_reference`,
`booleanity_phases_match_reference_with_cold_rows_and_shard_padding`,
`booleanity_tables_deferred_to_fused_width_32_match_reference`,
`hamming_matches_reference_with_cold_padded_rows`,
`bytecode_phases_match_reference_with_padding_and_committed_values`,
`instruction_ra_matches_reference_including_disabled_groups`,
`ram_ra_virtualization_matches_reference_across_product_degrees`,
`increment_rounds_match_reference_with_signed_deltas_and_shard_padding`
and `precommitted_inactive_rounds_and_cross_backend_carry_match_reference`,
which compare them with the reference tier, and the Strict end-to-end
proofs check them. The one exception is the two-column `CycleScanner`: the
CPU test `shared_cycle_rounds_match_reference` also drives its host rounds
with a dense test scanner. The precommitted GPU test covers untrusted
advice. The Strict proofs schedule the advice members only in Dory builds
and commit a program only in the Akita field-inline build, which the
end-to-end script does not run, so neither the GPU tests nor the
end-to-end script cover the bytecode or program-image members.

The first admitted slot that needs trace rows uploads them once per
proof. Each worker splits every row of its shard into 32 bytes of value
slots and a 32-byte metadata block, which it interns in a per-shard
dictionary. The device holds the slots, a 4-byte dictionary ID per live
row and the dictionary. For a shard of more than 2^18 rows, the worker
fills one of two pinned halves, each 8 MiB of slots and 1 MiB of IDs,
while the GPU copies the other, and keeps both halves across proofs. A
worker without kept halves packs a smaller shard into pinned buffers of
the shard's size, freed after the upload. The device rows still belong
to a single proof. The upload also counts each worker's rows that access
RAM, so RAM read/write sizes its sparse tables from those counts rather
than the shard length. Admission compares each plan with the device's
free memory plus the unused bytes its stream-ordered pool retains,
counted once per physical device.

Derived columns that a later stage reads stay on the device too: the
packed RAM addresses, built by RAM read/write or else by the stage 5 RAM
RA reduction, until the one-hot columns adopt them, the register
destination bytes until stage 5 takes them, and the one-hot columns and
lookup indices until the proof ends. A column whose consumer declines,
or runs on the host without taking it, also stays until the proof ends,
and later slots admit against the memory it holds.

## Build and run

The profiler and `e2e_matrix` cannot combine `cuda` with `bls12-381`.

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
rows and padding rows follow. The second carries trusted and untrusted
advice, so stage 4's advice evaluation runs on the device, and in Dory
builds so do the stage 6b advice reductions. It compares proof bytes in
Dory clear and Akita, verifies Dory ZK proofs, and checks which kernel
served every batch member. Its field-inline build proves the `field_ops`
guest the same way in Dory clear.
The default run uses one GPU with one worker and then two workers, then
runs the profiler's GPU tests: one admitted run and one capacity decline.
Use `--two-devices` for one worker on each of GPUs 0 and 1.

The report runs the script's default mode, the GPU tests and Compute Sanitizer.
It repeats the kernel GPU tests in ZK, Akita and field-inline builds.
The campaign runs the two-card matrix on the candidate before timing,
and saves its output in `strict-e2e.log`. It needs two idle RTX
5090s and the guest toolchain. Use CUDA 13.1 for this comparison. With
CUDA 12.8, the pinned head of PR #1618 failed its stage 4 claim check
on the RTX 5090. The script checks out both commits in temporary worktrees.
Each builds its own Jolt CLI and guest because #1618 predates the
`jolt.success` instruction. Both run the same serialized inputs for 1,111
and 4,446 SHA-256 iterations.
The script forces the baseline's two Jacobian operations inline to avoid
the sm_120 ptxas miscompilation. It also adds the same output-claim timing
spans to #1618 so both revisions charge opening work to the member that
performs it. It runs three interleaved repetitions at
2^22 and 2^24 cycles and writes the traces, summaries and `report.md` under
`benchmark-runs/cuda-campaign-*/`. Member times sum preparation, first-round
polynomial construction, proof rounds, finalization and output claims.
Stage times use the stage's wall time. Both exclude any nested trace upload.
Full prover time includes the upload. The one-GPU comparison counts paired
wins against optimized CPU and reports the difference from #1618 as a share
of candidate prover time. For Spartan outer and product, the script adds the
front and remainder times in each run before comparing the family. The
shared stage 2 fold counts toward instruction claim reduction.

### Separating driver calls from GPU work

Capture a single strict proof with Nsight Systems
(tested with 2025.4.1). Use the release binary and guest inputs from the
same revision. Set `campaign` to the directory printed by the campaign
script and use a fresh output prefix for each capture.

```bash
cargo build --locked --release -p jolt-prover --features profiling,cuda
nsys profile --trace=cuda --cuda-trace-all-apis=true --sample=none \
    --cpuctxsw=none --export=sqlite -o registers \
    "${CARGO_TARGET_DIR:-target}/release/jolt-prover" profile \
    --backend cuda --gpus 0 --cuda-strict --format chrome \
    --name sha2-chain --scale 24 --guest-elf "$campaign/candidate/guest.elf" \
    --input-file "$campaign/candidate/input-4446.bin"
python3 scripts/cuda-overhead.py registers.sqlite \
    benchmark-runs/latest_modular_sha2_chain_24_cuda/summary.json
```

The report checks the capture interval, stream usage and transfer
bytes. Active H2D bandwidth counts only time the GPU spent copying trace
chunks. The upload span also includes allocation, host staging and waits.
Host and GPU intervals overlap. In particular, a readback call can spend
most of its time waiting for the preceding kernel. The driver table covers
the whole process, including pinned buffers freed at worker shutdown.
Use uninstrumented campaign runs for acceptance timings.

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
   any allocation. Use `DeviceSlot` for independent members and `paired`
   for a uni-skip front and its remainder.
4. Install the slot over its previous factory. Give the device execution
   object a distinct type so the profile identifies the implementation.
5. Compare scanner tables with the CPU scanner where the seam has one, and
   rounds and claims with the reference tier. Include duplicate ordinals,
   partial shards, both fields and the ZK build. Update the expected kernel
   types in `e2e_matrix.rs`'s `gpu` module. Record which other backends the
   change affects.
6. Credit the authors of source code and ideas in commit trailers, following
   the attribution section of [spec 2585](https://github.com/a16z/jolt/blob/main/specs/2585-cuda-scaffolding.md#attribution).
