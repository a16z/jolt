# Jolt Akita schedule artifacts

These canonical `.aks` catalogs are public runtime data. The four base catalogs
support Jolt's default single-chunk execution and its adapter fixtures. The two
W8R2 fixture catalogs contain only the small guest, roundtrip, grouped
cutover, and field-inline boundary shapes exercised by this repository. They do
not promise production coverage for downstream multi-chunk deployments.

Applications own their supported shapes, generation policy, and deployment
catalogs. Generate those catalogs with the pinned Akita planner and validate them
against the corresponding `jolt_akita::configs` policy. Supply the complete bundle
explicitly through `AkitaScheduleArtifacts::from_directory(path, dense_profile)`,
retain it in `Arc`,
and pass it to preprocessing. No source change or custom verifier is required
when an application supplies additional admitted rows for a supported family.

`shared_from_default_directory` is a host/dev convenience: it reads
`JOLT_AKITA_SCHEDULE_DIR` or falls back to this directory. It requires the dense-bounded
and dense-full files and discovers one-hot catalogs named
`jolt-fp128-onehot-k<K>-w<chunks>r<levels>.aks`. Unsuffixed one-hot filenames denote
`w1r0`. All geometries for a given K share the same catalog family identity;
the policy binds the exact geometry. The bundle stores entries keyed by K and geometry; a missing selected
catalog, duplicate key, or missing exact row fails loading or setup. The application's
producer and consumer setups must use compatible frozen producer profiles.

Committed programs use one whole-bytecode group and one image group. Their
physical arities are `max(14, logical_arity)` with a ceiling of 34. Bytecode
logical arity is `9 + log2(padded_bytecode_rows)` for the ordinary profile and
`10 + log2(padded_bytecode_rows)` for field-inline. Either may exceed the trace
group arity. Producer and grouped schedule admission run before whole-table
allocation. Existing dense catalogs are reused; this changes the requested
group shapes, not the offline response-chunk budget.

During preprocessing, Jolt adapts rows whose shapes depend on advice, field
increments, or direct committed-program sizes. Those rows are merged with the
relevant base catalog.
Preprocessing validates and serializes the exact catalog in `AkitaVerifierSetup`.
An independent upstream verifier reconstructs its verification tables from that
public setup, without reading source catalogs, running the planner, or needing
the application's proving backend. Before the opening, Akita absorbs one
instance descriptor into Jolt's transcript. It covers the setup seed and
algebra, the selected schedule row and its full schedule (so a one-hot
opening binds its chunk count and leading chunked fold count, including
`w1r0`), the grinding plan, and the opening layout. Verification only admits
selections from its installed trusted setup; a proof cannot install a catalog.

Schedule catalogs are part of the verifier's trusted preprocessing. Before use,
catalogs pass through Akita's validated constructor, including when reconstructed
from serialized verifier preprocessing. Admission checks the expected configuration
and chunk geometry and applies Akita's schedule audit. The proof carries a
schedule-row digest, which the verifier resolves within its own validated catalog.
Unknown rows and rows incompatible with the opening or verifier setup are rejected.

`AkitaChunkProfile { chunks, levels }` selects runtime geometry, validated by
Akita at admission. The packaged multi-chunk fixtures use `w8r2`: the root and first recursive fold are chunked. Applications may supply
catalogs with other admitted chunk counts and leading chunked fold counts.
Folds after the selected prefix are single-chunk.
Recursive witness bodies inherit ownership and align to successor blocks.
The two packaged dense fixtures use an eight-chunk producer budget so the
cross-profile commitment-reuse tests exercise compatible producer profiles.
Changing that policy requires regenerating compatible producer and consumer
catalogs and their prepared setups.

The default K=16 catalogs cover native arities 16–35 and widths 51–64, that is,
traces through `2^31` cycles. K=256 single-chunk native rows are explicit
adapter and benchmark fixtures. One-hot trace rows use direct schedules below
logical `2^21` cycles. Every single-chunk trace row from that cutoff uses setup
offloading; multi-chunk rows there follow the planner's objective.
`one_hot_catalogs_switch_to_setup_offloading_at_the_trace_cutover` checks both
rules for every emitted trace key. Multi-chunk fixture inventories are declared
in `src/schedules/mod.rs`; deployment inventories belong to their applications.

Regenerate this repository's catalogs:

```sh
cargo run --release -p jolt-akita --bin gen_jolt_schedules -- crates/jolt-akita/schedules
```

Selectors include `k16`, `k256`, `k16-single`, `k256-single`, `w8r2`, `dense-bounded`, and `dense-full`. Append `--check` to replan and compare
canonical bytes without replacing the files. The catalogs are generated with
the Akita revision pinned in the workspace `Cargo.toml`. Every catalog binds
Akita's planner policy digest, which includes the SIS security policy and its
estimator tables, so catalogs planned under an earlier policy are rejected at
load time.

`external_catalog` generates a two-chunk shape absent from the packaged
fixtures, proves it with that external catalog, and verifies the transported
public setup in a fresh process after the source catalogs have been deleted. Other tests cover malformed setup, profile
mismatch, canonical shape checks, and the selected boundary geometries. Production
coverage matrices and application catalog freshness belong downstream.

The child verifier uses only the exported public inputs and deliberately points
its catalog environment at a nonexistent directory.

The dense profile is supplied by the caller and travels with the catalog in verifier
preprocessing. The verifier does not impose the packaged fixtures' geometry.

## Akita ZK mode

Load `AkitaZkScheduleArtifacts` with an `AkitaZkConfig` and a `CompletionMode`.
The prover and verifier must select the same mode. The default directory is
`JOLT_AKITA_SCHEDULE_DIR` when set, otherwise this directory. The shared
loader caches by canonical directory, configuration and mode. Use a new
directory for a replacement bundle while the process is running.

* `CompletionMode::Direct` scans the public matrix. Its Aux catalog, setup
  prefixes and manifest live in the bundle root.
* `CompletionMode::Offload` sends the two matrix evaluations to the completion
  root's Stage 3 setup-prefix sumcheck. It reads those three files from
  `offload/`.

Both modes share four opening catalogs and the Z19 and Z20 response catalogs.
Keep the clear catalogs separate. The `AKZKMD03` manifest binds the seven
catalogs, setup prefixes, public matrix seed and tail parameters for each
opening row and pad layout. The proof transcript binds the manifest digest.

The bundle uses seven response digits and residual ring dimension 256. The
default cut is 3. Fibonacci shapes below `2^14` cycles have just one row,
at cut 2. For a single row both sides use that row. From `2^14` through
`2^26` cycles both cuts 2 and 3 are available and the requested cut must
match. Precommitted dense groups always use their cut-2 producer rows.
Synthetic K256 openings below Jolt's `2^12` trace floor reach down to
`2^8` cycles and have no tail entries.

Jolt requires the one-hot opening root to offload setup to level 1 starting
at `2^22` cycles. Akita can choose this earlier, as it does for K256 at
`2^21`. This choice is independent of the completion mode.

The residual ranks and pad layout determine the response box. The norm
bound counts live witness digits. The Gaussian dimension and SIS matrix
widths include padded coordinates. Setup chooses Z19 for symmetric caps
through 262,143 and Z20 through 524,287, and rejects larger caps. Each tail
digest binds the width. The manifest's Z slot hashes both catalog digests
in ascending width order. Layouts with the same Z profile and Aux arity
share an Aux row sized for the largest stream in that group. If only one
width occurs, the generator supplies one producer row at the smallest
observed response arity for the other width.

### Reproducing the bundles

[whiteout-cases.json](whiteout-cases.json) contains the 66 public inputs
from the VM preview collector. The four synthetic K256 cases have no pads.
The other 62 records include base and auxiliary counts and ordered operand
indices. Preserve the compact JSON bytes, including the absence of a final
newline.

From the workspace root, check the input SHA-256 before generating either
mode. Use separate output directories to check the six shared catalogs twice.

```sh
set -eu
packaged=crates/jolt-akita/schedules
cases="$packaged/whiteout-cases.json"
sha=482671ec7f4dca92b9358b9087ac4e346c415667b907ce0df050e08185106b27
printf '%s  %s\n' "$sha" "$cases" | shasum -a 256 -c -
bundle=$(mktemp -d)
for mode in direct offload; do
  cargo run --locked --profile ci -p jolt-akita --features zk --bin gen_zk_schedules \
    -- "$mode" "$cases" "$bundle/$mode"
  for name in dense-bounded dense-full onehot-k16 onehot-k256 completion-z19 completion-z20; do
    file="jolt-fp128-zk-$name.aks"
    cmp "$packaged/$file" "$bundle/$mode/$file"
  done
  tail_dir=
  if [ "$mode" = offload ]; then tail_dir=offload/; fi
  for suffix in completion-aux2.aks setup-prefixes.akp mode.akzm; do
    file="${tail_dir}jolt-fp128-zk-$suffix"
    cmp "$packaged/$file" "$bundle/$mode/$file"
  done
done
```

The original bundles came from Jolt `a065660bbb3780b71292a04c9d8520a0dbac2303`
with Akita `5658dae258a29b1d407a54559b15ae7ae068dc04`. To recollect the
inputs in a checkout with the VM collector, run the following and compare
the resulting file with `whiteout-cases.json` using `cmp`.

```sh
export JOLT_ZK_SCHEDULE_CASES="$PWD/akita-zk-shapes.json"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo build --locked --profile ci -p jolt --bin jolt
PATH="$CARGO_TARGET_DIR/ci:$PATH" \
  JOLT_ZK_SCHEDULE_MAX_LOG_T=26 JOLT_ZK_SCHEDULE_CUTS=2,3 \
  cargo nextest run --locked --cargo-profile ci -p jolt-prover --features akita,zk,prover-fixtures \
    --test akita_zk_e2e --run-ignored ignored-only -E 'test(collect_zk_schedule_cases)'
```

For a standalone deployment, copy the clear catalogs into the bundle root
before setting `JOLT_AKITA_SCHEDULE_DIR` to that directory.
