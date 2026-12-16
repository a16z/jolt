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

`AkitaZkScheduleArtifacts` loads the seven `jolt-fp128-zk-*.aks` catalogs and
`jolt-fp128-zk-mode.akzm` from `JOLT_AKITA_SCHEDULE_DIR` or this directory.
Keep `jolt-fp128-zk-setup-prefixes.akp` with those files. The verifier reads
the setup-prefix commitments for the selected opening row from this file.
The `AKZKMD03` manifest binds the catalogs, the setup-prefix file, the public
matrix seed, and the tail parameters for each admitted opening row and pad layout.

The direct tail scans the public matrix by default. Set
`JOLT_ZK_OFFLOAD_TAIL=1` before starting both processes to send the two matrix
evaluations to the completion root's Stage 3 setup-prefix sumcheck. This selects
the Aux catalog, prefix commitments and manifest under `offload/`. The transcript
binds the manifest, so a proof needs the mode used to produce it.

Both modes share the opening and Z catalogs. Setup uses the residual ranks
from the opening row and the pad layout to compute the response box. The norm
bound counts only live witness digits. The Gaussian dimension and SIS matrix
widths include the padded coordinates. Setup selects Z19 up to a symmetric
cap of 262,143 and Z20 up to 524,287. It rejects larger boxes. Each tail
digest binds the width. The manifest's Z slot binds the digest of the two catalog digests in ascending width order. Layouts
with the same Z profile and Aux arity share one Aux row sized for the largest
stream in that group. This choice is independent of the one-hot opening root's
trace threshold.

A workload that uses just one width still needs both Z catalogs. The generator
writes one producer row for the unused width at the smallest observed response
arity. Only actual layouts get an Aux row and an entry in the manifest.

The prover caches prepared tails by pad layout. Set
`JOLT_AKITA_ZK_RELEASE_TAIL=1` to evict a tail after proving when no other proof
uses it.

The bundle uses seven response digits and a residual ring dimension of 256.
The opening catalogs hold one row per opening
shape and cut level. The Fibonacci trace grid has rows at cut 2 below `2^14`
cycles and at cuts 2 and 3 from `2^14` through `2^26`. The manifest records
cut 3 as the bundle's default.

The caller chooses the cut level through the `AkitaZkConfig` it loads the
bundle with; the end-to-end tests read it from `JOLT_ZK_CUT`. Loading fails if
no opening row has that cut level. The prover and verifier resolve each opening
row by the same rule: a shape with a single row uses that row, so traces below
`2^14` cycles open at cut 2 whatever the configuration says; a shape with rows
at several cut levels uses the row at the configuration's cut level.
Precommitted dense groups always use their cut-2 producer rows.

The packaged K16 and K256 rows cover Fibonacci traces through `2^26` without a schedule override. The one-hot rows
offload the root setup to level 1 from `2^22` cycles. The K256 catalog also
includes synthetic opening rows down to `2^8` cycles. Jolt's Akita verifier
requires at least `2^12` padded cycles, so those rows have no Jolt tail entry.

On `macpro`, build the workspace CLI under the shared Cargo lock. Then collect the
Fibonacci and SHA-2 pad layouts and regenerate the bundle with the pinned Akita
revision. The shape collector uses the workspace CLI to link each guest.

```sh
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
/usr/bin/lockf -t 1800 /tmp/macpro-wo-cargo.lock env CARGO_BUILD_JOBS=12 PAGER=cat NEXTEST_NO_PAGER=1 \
  cargo build --locked --profile ci -p jolt --bin jolt
/usr/bin/lockf -t 1800 /tmp/macpro-wo-cargo.lock env CARGO_BUILD_JOBS=12 PAGER=cat NEXTEST_NO_PAGER=1 \
  PATH="$CARGO_TARGET_DIR/ci:$PATH" JOLT_ZK_SCHEDULE_CASES="$CARGO_TARGET_DIR/akita-zk-shapes.json" \
  JOLT_ZK_SCHEDULE_MAX_LOG_T=26 JOLT_ZK_SCHEDULE_CUTS=2,3 \
  cargo nextest run --locked --cargo-profile ci -p jolt-prover --features akita,zk,prover-fixtures \
    --test akita_zk_e2e --run-ignored ignored-only -E 'test(collect_zk_schedule_cases)'
/usr/bin/lockf -t 1800 /tmp/macpro-wo-cargo.lock env CARGO_BUILD_JOBS=12 PAGER=cat NEXTEST_NO_PAGER=1 \
  cargo build --locked --profile ci -p jolt-akita --features zk --bin gen_zk_schedules
"$CARGO_TARGET_DIR/ci/gen_zk_schedules" "$CARGO_TARGET_DIR/akita-zk-shapes.json" crates/jolt-akita/schedules
JOLT_ZK_OFFLOAD_TAIL=1 "$CARGO_TARGET_DIR/ci/gen_zk_schedules" "$CARGO_TARGET_DIR/akita-zk-shapes.json" crates/jolt-akita/schedules
```

`JOLT_ZK_SCHEDULE_CUTS` lists the cut levels the collector plans from `2^14`
cycles (default `2,3`). Each shape record names its cut level, and the
generator plans every record it is given. Run the offline generator outside the Cargo lock. To generate a separate
bundle, copy the Clear `.aks` files into the output directory first and point
`JOLT_AKITA_SCHEDULE_DIR` at the completed bundle.

## Whiteout matrix report

From the repository root, use the public shapes from the collector above to
regenerate the direct report. It covers both cuts for K16 at trace lengths
`2^20`, `2^22` and `2^24`, and K256 at `2^24`.

```sh
JOLT_ZK_SCHEDULE_CASES="${CARGO_TARGET_DIR:-target}/akita-zk-shapes.json" \
JOLT_ZK_OFFLOAD_TAIL=0 cargo run --locked --release -p jolt-akita --features zk \
  --example zk_matrix_report -- --json > crates/jolt-akita/schedules/zk-matrix-report.json
```

With the shapes, the example checks the full tail entry, including the ordered
pad layout, against the packaged manifest. Without `JOLT_ZK_SCHEDULE_CASES`,
it searches for pad counts that reproduce the tail digest. That search checks
geometry only and can take longer. Both paths check the component totals for
Groups 0 and 1 against Akita's witness layout. Set `JOLT_ZK_OFFLOAD_TAIL=1`
and redirect to a different file to inspect the offloaded manifest.

In the JSON, `k` is the one-hot chunk size and `cut_level` is the masked
cut. The root has separate Z and Aux matrices. Each group's `source_digits`
describe the commitment and `fold_digits` describe the root fold.
Matrix sizes describe overlapping views of one setup stream. The pad
reservation includes the full extra row, of which L uses only the blinding
columns. The first-message slices reuse one matrix. Each compression level
uses the widest chain's prefix across all three chains. Application counts
cover forward prover maps for one successful attempt, with extra applications
per retry shown separately. They exclude adjoints and clear PCS work after
the completion root.
