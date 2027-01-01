# Benchmark Jolt with Whiteout

Compare clear Akita and Whiteout proofs for the same guest. Run these commands
from the Jolt workspace root on Linux or macOS. Install the repository's Rust
toolchain, Git, Bash, Python 3 and `shasum`. On Linux, install GNU `time` at
`/usr/bin/time`. Allow tens of gigabytes for release builds.

## Check one small proof in each mode

```sh
export WB_OUT="$PWD/target/whiteout-bench"
scripts/whiteout-bench/build.sh jolt
scripts/whiteout-bench/run_jolt.sh quick
python3 scripts/whiteout-bench/sum_jolt.py "$WB_OUT/quick"
```

Expect two rows for `fib1500` with one prover thread. Each run warms up,
times one proof and verifies it. The clear row uses Akita. The `k2` row uses
Whiteout at cut level 2. A failed proof or verification stops the script.
Inspect the corresponding log under `$WB_OUT/quick`.

The build saves the local CLI, both test binaries, the schedule generator,
the Jolt revision and checksums in `$WB_OUT/bin`. Use a fresh `WB_OUT` for
each revision or set of build flags. Repeated runs overwrite matching logs.
Set `CARGO_TARGET_DIR` to reuse a host build directory.

## Compare the workloads

Use an idle machine. The full Fibonacci smoke test includes traces of
2^24 cycles. The [mDOC examples](../../examples/mdoc-verify/README.md)
need separate schedules for ECDSA and both ML-DSA-44 guests.
Run `prep_mdoc.sh` after each rebuild to collect the shapes, generate the
bundles and verify each workload in clear mode and at both Whiteout cuts.

```sh
scripts/whiteout-bench/run_jolt.sh smoke
scripts/whiteout-bench/prep_mdoc.sh
scripts/whiteout-bench/run_jolt.sh t1
scripts/whiteout-bench/run_jolt.sh t16
scripts/whiteout-bench/run_mdoc.sh mdoc
scripts/whiteout-bench/run_mdoc.sh mldsa
for suite in jolt mdoc mldsa; do
  python3 scripts/whiteout-bench/sum_jolt.py "$WB_OUT/results/$suite" "$WB_OUT/$suite.json"
done
```

The scripts rotate the order of variants. Fibonacci covers 2^20, 2^22
and 2^24 cycles with one and 16 prover threads. It adds `k3off`, which
offloads the setup scan at cut 3. Each mDOC workload runs five rounds at
each thread count, with three proving and eleven verification samples per
round. The benchmark verifies the last timed proof.

Each log contains one `BENCH_JSON` line. The summary reports the median
of each run's median proving and one-thread verification times, the range
of proving times, median proof size, size range and maximum process memory.
Check `n` for the number of completed runs. The JSON log also separates
witness creation and preprocessing from proving.

## Check the Whiteout matrix report

The [packaged report](../../crates/jolt-akita/schedules/zk-matrix-report.json)
covers cuts 2 and 3 for K16 at 2^20, 2^22 and 2^24 cycles and K256 at 2^24.
Use the [public shape collection instructions](../../crates/jolt-akita/schedules/README.md#reproducing-the-bundles)
to set `JOLT_ZK_SCHEDULE_CASES` to the full collection. The mDOC bundles
only cover individual guests.

From the current Jolt root, regenerate the direct report and compare it with
the packaged file. A successful comparison prints nothing.

```sh
JOLT_ZK_OFFLOAD_TAIL=0 cargo run --locked --release -p jolt-akita --features zk \
  --example zk_matrix_report -- --json > "$WB_OUT/direct.json"
cmp crates/jolt-akita/schedules/zk-matrix-report.json "$WB_OUT/direct.json"
```

With the public shapes, the example checks the full manifest entry,
including pad order. Without them, it searches for matching pad counts and
checks geometry only. Set `JOLT_ZK_OFFLOAD_TAIL=1` and choose another output
file to inspect offloaded completion.

The two groups report active and padded lengths. Matrix sizes overlap
because the matrices share a setup stream. Each application count covers
one successful prover attempt. The report lists extra work per retry
separately and excludes adjoints and clear PCS work after the completion root.

## Reproduce the historical measurements

The paper *Whiteout: Low-Overhead Statistical Zero Knowledge* used an Apple
M4 Max for Jolt, mDOC, salt and Aerie. It used one pinned core of an AMD
EPYC 9554P for the LaZer comparison. Current timings can differ.

Use clean, separate checkouts at the recorded revisions. Set the variables
below to absolute paths. Jolt at the recorded revision pins Akita
`5658dae25` and patches its Jolt dependencies to local workspace crates.

| Variable | Source |
|---|---|
| `PAPER_JOLT_DIR` | [Jolt a065660bb](https://github.com/a16z/jolt/tree/a065660bbb3780b71292a04c9d8520a0dbac2303) |
| `AKITA_DIR` | [Akita 5658dae25](https://github.com/LayerZero-Labs/akita/tree/5658dae258a29b1d407a54559b15ae7ae068dc04) |
| `AERIE_DIR` | [Aerie ec0b80c](https://github.com/a16z/aerie/tree/ec0b80c) |
| `TOOLKIT_DIR` | LaZer toolkit containing commit `51baa16` |

### Historical Jolt and salt runs

The paper's salt comparison includes a **non-hiding control**. Use only the
public test fixtures. The wrapper runs the archived scripts inside the
recorded Jolt checkout and keeps binaries, guest builds, schedules and logs
under `$WB_OUT/paper`. The current build has no salt selector.

```sh
scripts/whiteout-bench/paper.sh salt
```

This also prepares the archived clear and Whiteout binaries and bundles.
To repeat the historical Fibonacci and mDOC timings, use the archived
drivers with those binaries. Check the logs for failed runs before reporting
medians.

```sh
(
  export WB_OUT="$WB_OUT/paper"
  export TMPDIR="$WB_OUT/tmp" CARGO_TARGET_DIR="$WB_OUT/target"
  export JOLT_PATH="$WB_OUT/bin/jolt"
  cd "$PAPER_JOLT_DIR" || exit 1
  scripts/whiteout-bench/run_jolt.sh t1
  scripts/whiteout-bench/run_jolt.sh t16
  scripts/whiteout-bench/run_mdoc_salt.sh mdoc
  scripts/whiteout-bench/run_mdoc_salt.sh mldsa
  for suite in jolt mdoc mldsa; do
    python3 scripts/whiteout-bench/sum_jolt.py "$WB_OUT/results/$suite"
  done
)
```

### Aerie

```sh
scripts/whiteout-bench/build.sh aerie
scripts/whiteout-bench/run_aerie.sh
python3 scripts/whiteout-bench/sum_aerie.py "$WB_OUT/results/aerie"
```

The sweep aggregates 1,024 to 65,536 Falcon-512 signatures on 16 threads.
It runs five Whiteout rounds and three clear rounds. The logs distinguish
Whiteout's `sigma_attempts` from Aerie's masked projection `attempts`.

### LaZer comparison on Linux

Install `taskset` and GNU `time`. Set `WB_CORE` to an available CPU number
(default 3). Use the same core for both measurements.

```sh
scripts/whiteout-bench/run_pcs.sh
scripts/whiteout-bench/paper.sh prepare-toolkit
```

The first command builds Akita's standalone benchmark with
`-C target-cpu=native` under `$WB_OUT/pcs-target`. It measures direct and
offloaded setup scans. The second extracts the recorded toolkit into
`$WB_OUT/paper/toolkit` and applies the archived phase timers there.

In that copy, add `-DTIMING -DTIMING_DEPTH=8` to `LABRADOR_CFLAGS` in the
Makefile. Build the toolkit as its README describes and activate its Python
environment. From the current Jolt root, run

```sh
scripts/whiteout-bench/paper.sh toolkit
```

Compare the three runs per mode in `$WB_OUT/results/pcs` with the three
`=== OH result` rows per case in `$WB_OUT/paper/results/toolkit`. Use the
median time. The separate `mem-*` logs measure one repetition.
