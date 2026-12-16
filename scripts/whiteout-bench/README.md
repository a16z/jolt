# Whiteout benchmarks

These scripts reproduce the measurements in the paper *Whiteout: Low-Overhead
Statistical Zero Knowledge* for Jolt with the Akita polynomial commitment
scheme. Run them from a checkout of this branch (`whiteout/e2e` of
[a16z/jolt](https://github.com/a16z/jolt/tree/whiteout/e2e)).

| Script | Paper result | Machine we used |
|---|---|---|
| `run_jolt.sh t1`, `run_jolt.sh t16` | Jolt on Fibonacci guests, clear and Whiteout at cut levels 2 and 3, trace lengths 2^20 to 2^24 | Apple M4 Max |
| `run_mdoc_salt.sh mdoc` | mDOC credential presentation | Apple M4 Max |
| `run_mdoc_salt.sh salt` | Statistical (leftover hash lemma) salt against MLWE salt and no salt | Apple M4 Max |
| `run_aerie.sh` | Falcon-512 aggregation in Aerie | Apple M4 Max |
| `run_pcs.sh` | Whiteout rows of the LaZer comparison | One pinned core of an AMD EPYC 9554P |
| `lazer/run.sh` | LaZer rows of the LaZer comparison | One pinned core of an AMD EPYC 9554P |

The transport matrix sizes and completion geometry come from
`crates/jolt-akita/schedules/zk-matrix-report.json`. The section "Whiteout
matrix report" of `crates/jolt-akita/schedules/README.md` gives the command
that regenerates it.

## Code versions

| Repository | Branch | Commit of the paper's measurements |
|---|---|---|
| [a16z/jolt](https://github.com/a16z/jolt/tree/whiteout/e2e) | `whiteout/e2e` | `9e841d68b33` (Fibonacci); `f234ac87de2` (mDOC and salt) |
| [LayerZero-Labs/akita](https://github.com/LayerZero-Labs/akita/tree/whiteout/e2e) | `whiteout/e2e` | `4005333a4` |
| [LayerZero-Labs/akita](https://github.com/LayerZero-Labs/akita/tree/whiteout/salt-modes) | `whiteout/salt-modes` | `ffa781556` (salt comparison only) |
| [a16z/aerie](https://github.com/a16z/aerie/tree/quang/whiteout-zk-tuning) | `quang/whiteout-zk-tuning` | `e5850ad` (with Whiteout); `8d1f42c` (without) |
| LaZer toolkit | | `51baa16` |

Jolt pins Akita at `4005333a4`. Jolt's workspace patches the a16z/jolt crates
that Akita uses (jolt-algebra, jolt-field and others) to the copies in this
repository. A Jolt build therefore uses Jolt's own arithmetic, whatever jolt
revision Akita pins.

Aerie's `quang/whiteout-zk-tuning` adds two commits to `8d1f42c`, the head
of `quang/akita-zk-q64`. The first scales the bounds used by the rejection
step of Aerie's masked projections to the batch size. The second opens
Falcon-512 and Falcon-1024 aggregates at cut level 2 with residual ring
dimension 256, which gave the smallest Falcon-512 aggregates in our sweep.
Because both commits change only the zero-knowledge aggregate, the runs
without Whiteout used `8d1f42c`.

Later commits on these branches add this directory, the matrix report, and a
workaround for a compiler bug (see the next section). They do not change what
the provers and verifiers compute.

### AVX-512 builds

LLVM 23, which Rust 1.99 and 1.100 use, miscompiles the reduction in
jolt-algebra's 64-bit prime field when AVX-512 is enabled (`-C
target-cpu=native` on a Zen 4 or recent Intel processor, `x86-64-v4`, or
`znver4`). Products in the quadratic extension of that field then come out
wrong. Commit `7e3fba0e348` on this branch changes the reduction so that
LLVM no longer produces the miscompiled pattern; the function returns the
same value as before for every input. Akita's `whiteout/e2e` pins jolt
`b30f2fe` (branch `fix/fp64-canonicalize-avx512`), which makes the same
change on top of the jolt revision that Akita used before. Use these commits,
or a build without AVX-512, for any x86 build. Because Aerie's branches
still pin the earlier Akita and jolt revisions, build Aerie without AVX-512
(Cargo's default) on x86. The M4 Max runs are not affected.

## Requirements

- The Rust toolchain named in `rust-toolchain.toml` (rustup installs it on
  first use), Python 3, and git.
- Tens of gigabytes of disk for release builds.
- Linux with `taskset` and GNU `time` for `run_pcs.sh` and `lazer/run.sh`.

The scripts write everything under `WB_OUT`, which defaults to
`target/whiteout-bench`: binaries in `bin/`, schedule bundles in `prep/`, and
logs in `results/`. Set `CARGO_TARGET_DIR` to reuse an existing build
directory.

## Jolt, mDOC and salt

1. Build the binaries. The `salt` part clones Akita's `whiteout/salt-modes`
   branch into `$WB_OUT/akita-salt` unless `AKITA_SALT_DIR` names a checkout.

   ```sh
   scripts/whiteout-bench/build.sh jolt salt
   ```

2. Check that every configuration proves and verifies:

   ```sh
   scripts/whiteout-bench/run_jolt.sh smoke
   scripts/whiteout-bench/prep_mdoc_salt.sh
   ```

   `prep_mdoc_salt.sh` also builds the schedule bundles for the mDOC guest and
   for each salt mode. Rerun it after every rebuild.

3. Run the timed blocks on an otherwise idle machine. We ran each block while
   other heavy jobs on the machine were paused.

   ```sh
   scripts/whiteout-bench/run_jolt.sh t1
   scripts/whiteout-bench/run_jolt.sh t16
   scripts/whiteout-bench/run_mdoc_salt.sh mdoc
   scripts/whiteout-bench/run_mdoc_salt.sh salt
   ```

4. Summarize:

   ```sh
   python3 scripts/whiteout-bench/sum_jolt.py target/whiteout-bench/results/jolt
   python3 scripts/whiteout-bench/sum_jolt.py target/whiteout-bench/results/mdoc
   python3 scripts/whiteout-bench/sum_salt.py target/whiteout-bench/results/salt
   ```

Each run prints one `BENCH_JSON` line with the median proving and verification
times over its iterations, the proof size, and the peak memory. The summaries
report medians across runs. Whiteout's proof sizes vary by about 100 bytes
between runs.

## Aerie

```sh
git clone -b quang/whiteout-zk-tuning https://github.com/a16z/aerie.git
export AERIE_DIR=$PWD/aerie
scripts/whiteout-bench/build.sh aerie
scripts/whiteout-bench/run_aerie.sh
python3 scripts/whiteout-bench/sum_aerie.py target/whiteout-bench/results/aerie
```

The sweep runs Falcon-512 aggregation of 1,024 to 65,536 signatures with 16
threads: five rounds with Whiteout and three without. In the logs,
`sigma_attempts` counts the attempts of Whiteout's Σ-protocol, and
`attempts` in `AggregateZkMetrics` counts the attempts of Aerie's own
masked projection.

## LaZer comparison

Both scripts pin one core (`WB_CORE`, default 3) and use one thread.

`run_pcs.sh` builds Akita's `standalone_bench` with `-C target-cpu=native`,
runs three processes per mode (setup scan direct and offloaded), and measures
peak memory with one more process per mode:

```sh
git clone -b whiteout/e2e https://github.com/LayerZero-Labs/akita.git
AKITA_DIR=$PWD/akita scripts/whiteout-bench/run_pcs.sh
```

For LaZer, build the toolkit at commit `51baa16` as its README describes,
with two local changes that let us split its prover time into phases:

- add `-DTIMING -DTIMING_DEPTH=8` to `LABRADOR_CFLAGS` in the `Makefile`;
- run `python3 scripts/whiteout-bench/lazer/phase_patch.py <lazer-root>`,
  which adds cumulative phase timers to the LNP-Lite prover in
  `src/labrados/lnp.c`.

Then, with LaZer's Python environment active:

```sh
LAZER_DIR=<lazer-root> scripts/whiteout-bench/lazer/run.sh
```

`lazer/oh_run.py` runs one case of LaZer's expansion benchmark. Each
repetition prints the timing tree and a line `=== OH result` with the values
that `benchmark_expansion` returns. We report medians over three repetitions.
