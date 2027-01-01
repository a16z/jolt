# Spec: Akita Verifier Keys for Every Admissible Shape

| Field     | Value      |
|-----------|------------|
| Author(s) | Quang Dao  |
| Created   | 2026-10-30 |
| Status    | proposed   |
| PR        | #2223      |

## Summary

One Akita verifier key covers every trace shape that a program and its
schedule artifacts admit. The key depends on the program, catalog bundle,
chunk profile, one-hot policy and advice configuration. It is independent of
the trace length and RAM domain of the execution used for preprocessing.
The prover builds a catalog for the admitted shapes and stores their prefix
commitments in `setup_prefixes`. Key load prepares the backend once. Stage 8
selects the proof's shape without deriving verifier material.

The measurements below compare the original #2223 implementation with its
historical baseline (`main` at `17a945908`). They predate the verifier split
and #2586, which already stores prefix commitments for a single shape.
They do not measure the port.

## Problem

### Trace shape inputs

Before checking the proof, the Jolt verifier bounds two declared dimensions
in `validate_inputs` (`crates/jolt-verifier/src/verifier.rs`).

- **Padded trace length `T`**: a power of two in
  `[MIN_PADDED_TRACE_LENGTH, max_padded_trace_length]`. The minimum is `2^12`
  under `akita` (`crates/jolt-verifier/src/config.rs`). The maximum is
  `JoltProgramPreprocessing::max_padded_trace_length`, which the SDK takes from
  `#[jolt::provable(max_trace_length = N)]` (default
  `DEFAULT_MAX_TRACE_LENGTH = 2^24`, `common/src/constants.rs`). Tests use
  `2^16`; the profile harness uses `--scale`. The maximum is part of the
  digest-bound program preprocessing.
- **RAM domain `K`**: a power of two in
  `[compute_min_ram_k, compute_max_ram_k]`
  (`crates/jolt-program/src/preprocess/ram.rs`). The prover derives `K` from
  the highest address the execution touches
  (`ProverConfig::derive_from_dimensions`), so it varies with the input.

Executions of the same program can differ in both `T` and `K`.
Each `(T, K)` pair, together
with the one-hot policy for `log T`, fixes the Akita one-hot trace shape
(`one_hot_trace_setup_shape`, `crates/jolt-prover/src/akita/setup.rs`):

- `num_vars = log_k_chunk + log T`;
- `num_polys`, the instruction, bytecode and RAM `ra` polynomial count. The
  RAM count is `ceil(log K / log_k_chunk)`. The default uses four bits per
  chunk. The forced 256-way policy uses eight bits per chunk.
- the layout digest over `ra_layout`, `log T` and `log_k_chunk`;
- the grouped schedule rows for the `FusedInc` (and `FieldInc`) groups, whose
  sizes are functions of `T`.

### Exact-shape setups

The exact-shape implementation builds one setup for the configured shape and enforces an exact match in
three places:

1. `WitnessCommitRequest::new` (`crates/jolt-kernels/src/akita/commitment.rs`)
   requires the plan's `num_vars`, polynomial count and layout digest to equal
   the setup's.
2. `validate_commit_shape` (`crates/jolt-akita/src/scheme.rs`) rejects any
   other dimension.
3. The verifier's native-batching statement check
   (`crates/jolt-akita-verifier/src/native_batching.rs`) checks the trace
   commitment against the exact dimensions and layout digest of the setup.

So a verifier key built from one execution rejects a valid proof of the same
program whose trace pads to a different `T` or whose memory use lands in a
different `K` bucket. Relaxing one check moves the failure to the next.

### Verify-time derivation

In the historical baseline, `AkitaVerifierSetup` serializes only the schedule catalog and shape metadata;
the derived backend verifier is `#[serde(skip)]`. A deserialized setup builds
it on the first `verify`: it decodes the catalog, derives the public matrix
prefix from the seed, and commits to every setup prefix its catalog rows need.
In-process benchmarks hide this because `AkitaScheme::setup` primes the cache.

Measured on `main` (M4 Air, production setup path):

| log T | Prefix slots | Prefix commitments (parallel / 1 thread) | Matrix prefix (parallel / 1 thread) |
|------:|-------------:|-----------------------------------------:|------------------------------------:|
| ≤ 21  | 0            | 0                                        | 3–6 ms / 36 ms                      |
| 22    | 2            | 163 ms / 521 ms                          | 7 ms / 36 ms                        |
| 24    | 5            | 667 ms / 2.3 s                           | 9 ms / 43 ms                        |
| 25    | 11           | 965 ms / 3.4 s                           | 6 ms / 35 ms                        |
| 27    | 19           | 1.84 s / 6.7 s                           | 16 ms / 71 ms                       |

Catalog decode adds about 50 ms. A warm verification at `2^25` takes about
10–11.5 ms parallel and 19 ms single-threaded, so the first verification costs
80× (parallel) to 180× (single-threaded) a warm one. A prepared state for one
shape cannot serve another, so every new shape pays again.

## Intent

### Goal

Build one Akita verifier key for all shapes the program and catalogs admit
under a fixed chunk profile, advice configuration and one-hot policy.
Preprocessing builds the catalog and prefix commitments. Loading the key
prepares the shared backend before verification.

Abstractions introduced or changed:

- `AkitaSetupShape` in `jolt-akita-verifier` records one shape's arity, group
  width, batch capacity and layout digest.
- `AkitaVerifierSetup` adds `admitted_shapes` to its wire format. An empty
  list means that only the primary shape is admitted. Otherwise the sorted
  list includes the primary shape, which is the largest. The existing
  `setup_prefixes` registry covers the merged catalog.
- `AkitaVerifierSetup::prepare` prepares the backend at key load.
  `admitted_shape_count` reports the number of shapes. `for_shape` returns
  a view that shares the catalog and prepared backend.
- `merge_verifier_setups` (`jolt-akita`, crate-private, preprocessing): one
  setup admitting every input's shapes, with the setup-prefix commitments they
  need.
- `AkitaProverSetup::adopt_verifier_setup`: binds a prover setup to a merged
  verifier setup after checking that the merged setup admits the prover's shape
  and holds every row of the prover's catalog.
  `AkitaProverSetup::merge_and_adopt_verifier_setups` merges and adopts in one
  step, computing missing setup-prefix commitments from the prover's expanded
  matrix.
- `VerifierCommitmentScheme::prepare_verifier_setup` and
  `VerifierCommitmentScheme::check_verifier_setup_prepared` (`jolt-openings`, both
  defaulting to `Ok`), and `GroupSetupMetadata::for_shape` (defaulting to the
  setup itself).
- `jolt_prover::akita::preprocessing::preprocess_full_for_verifier`: builds a
  prover preprocessing for one shape under an existing verifier
  preprocessing. The crate-private `admissible_setup` enumerates and
  merges the admissible shapes when building a new verifier key.

### Invariants

1. **Verification derives nothing.** No seed expansion, prefix commitment or
   catalog decode runs inside `jolt_verifier::verify`. For an ordinary setup,
   `validate_inputs` can attach a matching live resource. If the setup has
   no prepared backend and lookup cannot supply one, the verifier returns
   `VerifierError::PcsSetupPreparationFailed` before checking the proof.
2. **Key load is the only preparation point.** `JoltVerifierPreprocessing::new`,
   and therefore its `Deserialize` (which routes through `new`), calls
   `prepare_verifier_setup`. An application can also supply an authenticated
   complete key through `AkitaVerifierResources::prepare_with_trusted_setup`.
   A recursion record with detached payloads remains unusable until the
   guest calls `attach_prepared_payloads` with trusted bodies. Decoding inline
   key bytes does not establish trust.
3. **The key is canonical.** For a fixed program preprocessing, schedule
   artifacts, chunk profile, advice flags and one-hot override, the serialized
   verifier preprocessing is byte-identical whatever `(T, K)` the prover
   configured.
4. **Admission is complete.** Every `(T, K)` that `validate_inputs` accepts and
   the trusted catalog can prove is admitted. A shape the catalog has no row
   for cannot be proven, so the prover fails on it at preprocessing.
5. **Selection is sound.** A proof is checked only against the row of its own
   shape; see [Soundness of the merged catalog](#soundness-of-the-merged-catalog).
6. **Prover and verifier use the same catalog.** Both sides select the same
   shape and row. The embedded Akita instance descriptor binds the schedule
   selection and opening layout. Standalone openings additionally bind the
   catalog digest in `standalone_session`.

`jolt-eval` has no invariant covering PCS setup derivation or verifier-key
canonicality. This spec adds none; invariants 1–5 are covered by the tests
below.

### Non-Goals

- **SDK host helpers.** The generated host helpers target Dory. Hosts using
  Akita call `jolt_prover::akita` directly. This change leaves that boundary
  intact.
- **Key reuse for committed programs.** `preprocess_full_for_verifier` covers
  full programs. Committed-program preprocessing still enumerates and merges on
  every call.
- **Storing the derived matrix prefix.** Key load derives it from the seed
  (16–71 ms at `2^27`); storing it would add up to 64 MiB to the key.
- **Wire compatibility.** The extra shape list changes the bincode encoding.
  Rebuild saved verifier preprocessing and recursion images. A standalone
  proof under a different catalog digest cannot be reused. Embedded proofs
  continue to use upstream's instance descriptor.
- **Dory.** Dory's setup already covers every `T` up to the maximum; its
  behaviour is unchanged, and the new trait methods keep their defaults there.

## Evaluation

### Acceptance Criteria

- [ ] A proof whose trace length and RAM domain both differ from the shape the
  verifier preprocessing was built at verifies under that preprocessing, after
  a bincode round trip.
- [ ] Verifier preprocessings built at two different `(T, K)` for the same
  program are byte-identical.
- [ ] `preprocess_full_for_verifier` produces a prover preprocessing whose
  proofs verify under the reused verifier preprocessing.
- [ ] A merged setup returns `None` from `for_shape` for a shape it does not
  admit (different `num_vars`, polynomial count or layout digest).
- [ ] A proof whose schedule selection names another admitted shape's row is
  rejected (by the opening-layout check, not incidentally).
- [ ] A proof verified under another admitted shape's view is rejected.
- [ ] A prover setup whose shape the merged setup does not admit fails
  `adopt_verifier_setup`.
- [ ] With no matching live resource, `check_verifier_setup_prepared` fails on
  a deserialized bare setup and succeeds after `prepare`.
- [ ] The forced-K=256 end-to-end test still passes, with the override applied
  to every enumerated shape.
- [ ] All existing Akita end-to-end, `e2e_matrix`, `jolt-akita` and
  `jolt-verifier` tests pass; the default (Dory) build compiles.

### Testing Strategy

New tests:

- `jolt-prover/tests/akita_e2e.rs`,
  `transported_key_verifies_two_full_program_shapes`: proves `muldiv` at its
  derived config and at `(2T, 16K)`, which changes the RAM `ra` polynomial
  count. It builds the second prover through `preprocess_full_for_verifier`,
  compares the bincode key against one built independently at `(2T, 16K)`, and
  verifies both proofs under the transported key.
- `jolt-akita` `verifier_resources::tests`,
  `merged_setup_verifies_each_admitted_shape_and_only_its_own_row`: merges
  one-hot setups at 14 and 15 variables and checks the rest of the criteria
  above: `for_shape` rejections, adoption refusal for a 16-variable prover,
  verification through each view, cross-view rejection, and rejection of a
  selection swapped to the other shape's row digest. The foreign row resolves
  in the catalog but fails `validate_opening_layout` for this proof.
- `jolt-akita` `scheme::tests`,
  `serde_transported_setup_prepares_its_backend_key_at_load`: extended with
  the `check_verifier_setup_prepared` assertions.

Existing suites that must pass:

```bash
cargo nextest run -p jolt-prover --features prover-fixtures,akita --cargo-quiet -E 'binary(akita_e2e) | binary(e2e_matrix)'
cargo nextest run -p jolt-prover --features prover-fixtures,akita,field-inline --cargo-quiet -E 'binary(e2e_matrix)'
cargo nextest run -p jolt-akita-verifier -p jolt-akita --cargo-quiet
cargo nextest run -p jolt-verifier --features akita --cargo-quiet
cargo nextest run -p jolt-verifier --cargo-quiet
cargo check -p jolt-verifier -p jolt-prover --all-targets
cargo clippy -p jolt-akita-verifier -p jolt-akita -p jolt-openings -p jolt-verifier --all-targets -- -D warnings
cargo clippy -p jolt-prover --features prover-fixtures,akita --all-targets -- -D warnings
```

ZK mode is unaffected: BlindFold does not run under `akita`.

### Performance

Measured with the profile harness (`btreemap`, M4 Air, release). "`main`" is
the exact-shape key. "Untrimmed" is this design with full base catalogs in
every shape setup. The comparison shows the effect of trimming each catalog.

| | `main`, 2^22 | untrimmed, 2^22 | this spec, 2^22 | `main`, 2^25 | untrimmed, 2^25 | this spec, 2^25 |
|---|---:|---:|---:|---:|---:|---:|
| Admitted shapes (`T` × RAM `ra` count) | 1 | 33 | 33 | 1 | 42 | 42 |
| Verifier preprocessing (bincode) | ≈ 6.85 MB | 7.26 MB | 0.96 MB | ≈ 6.85 MB | 7.41 MB | 1.24 MB |
| Stored prefix commitments (slots) | — | 1055 B (2) | 548 B (1) | — | 5618 B (11) | 2069 B (4) |
| Preprocessing: own-shape setup | 245 ms | 245 ms | 230 ms | 816 ms | 816 ms | 450–600 ms |
| Preprocessing: enumerate and merge | — | 5.2 s | 75 ms | — | 6.6 s | 0.6–0.75 s |
| Key load (deserialize + prepare) | ≈ 50 ms, catalog only | 69 ms | 23–34 ms | ≈ 50 ms | 74 ms | 28–44 ms |
| First verification after load | ≈ 230 ms | 9.1 ms | same work | ≈ 1.03 s | 10.2 ms | same work |
| Warm verification (parallel / 1 thread) | 8.7 / 12.3 ms | 8.7 / 12.3 ms | same work | 9.9 / 17.9 ms | 9.9 / 17.9 ms | same work |
| Verification of an unprepared setup | derives state | rejected, < 0.01 ms | rejected | derives state | rejected, < 0.01 ms | rejected |

The `main` and untrimmed figures were taken on an idle machine. The
"this spec" figures were taken with other builds running, alternating with
the untrimmed binary. Under that load the untrimmed binary's enumerate-and-merge
took 5.4–8.8 s at `2^22` and 11.8 s at `2^25`, so the ratios hold. Verification
time under load varied by up to 2× between runs of either binary. Trimming does
not change the verifier's work: both binaries run every Akita verifier phase
the same number of times. The quiet-machine verification figures therefore
carry over.

At `2^25`, 3 of the 4 stored prefix slots belong to smaller shapes; the merge
commits to them from the prover's expanded matrix in about 0.6 s. Expanding
them from the public seed instead took about 1.1 s.

The `main` first-verification figures add the measured prefix-commitment,
matrix-prefix and catalog-decode costs above to a warm verification. The
profile proves at the maximum trace length, so these runs exercise the largest
shape. Smaller shapes under the merged key are covered by the end-to-end test.

Expectations:

- Verification after key load matches warm verification within noise.
- Key load stays under about 50 ms up to `2^25`.
- The verifier key stays under about 1.3 MB up to `2^25`, about a fifth of a
  single-shape key on `main`.
- Preprocessing grows by well under a second up to `2^25`. It is paid once per
  verifier preprocessing. A prover that reuses a verifier preprocessing
  through `preprocess_full_for_verifier` pays only its own shape's setup and
  the catalog-coverage check.

No `jolt-eval` objective measures preprocessing or key-load cost; this spec
adds none.

## Design

### Architecture

```text
preprocessing (once per program)
  admissible_setup
    for T in [2^12, T_max], K in [min_ram_k, max_ram_k], powers of two:
      shape = one_hot_trace_setup_shape(T, K)     dedup on (T, num_vars, num_polys, digest)
      candidate_verifier_setup(shape)             skip only unsupported shapes
    prover_setup.merge_and_adopt_verifier_setups  union catalog, admitted_shapes,
                                                  prefix commitments for the union,
                                                  bind the prover to the result
  JoltVerifierPreprocessing::new                  prepare (key load)

key load (once per verifier process)
  deserialize -> new -> prepare_verifier_setup    derive matrix prefix, decode catalog,
                                                  build backend verifier from stored prefixes

prove (per execution)
  preprocess_full_for_verifier(key, config)       prover setup for this shape only,
                                                  adopt key.pcs_setup

verify (per proof)
  validate_inputs: check_verifier_setup_prepared  reuse live state or fail if cold
  stage 8: pcs_setup.for_shape(proof's shape)     view sharing the prepared backend
           validate_one_hot_trace_metadata, verify_batch
```

**Enumeration.** Before building or reusing a key, preprocessing calls the
verifier's `validate_domain_sizes` to check the configured trace length and
RAM domain against the program. The configured shape must succeed. Its
setup supplies the initial prefix commitments.

`admissible_setup` walks the program's trace lengths and the RAM bounds
returned by that check. The RAM column count changes once per four doublings
of `K` by default, or eight with the forced 256-way policy. The loop applies
the configured override to every trace length and otherwise uses each
length's default policy. It deduplicates layouts before planning.

`candidate_verifier_setup` returns `Ok(None)` only for an unsupported family
arity, an absent catalog row or a missing recursive guide. Any other error
aborts preprocessing with the candidate's `(T, K)`. The prover merges all
admitted setups in one call.

**Per-shape catalogs.** A shape's setup holds only the base-catalog rows for
its own final group (its scalar guide row and any grouped rows the base
catalog already has) plus the grouped rows provisioned for it
(`GroupedSchedulePlanner::catalog_for_shape`). Rows for other final groups would
not change which row any proof can select, but they would add setup-prefix
slots, whose commitments the key stores, and about 6.7 MB of rows to every
shape setup that the merge decodes again. `AkitaScheduleArtifacts` decodes
each shipped catalog on demand and caches it in the artifact bundle, so
building 33–42 shape setups decodes the 6.7 MB base catalog once.

**Merging.** `merge_verifier_setups` requires every input to share its dense
catalog, one-hot `K` and chunk profile. It decodes each one-hot catalog,
deduplicates rows by row digest and rebuilds a `ValidatedScheduleCatalog`.
`try_new` sorts rows by digest and rejects duplicate lookup keys, so the merged
bytes are canonical and a conflict fails loudly instead of picking a row. The
merged setup's own fields come from the largest shape, and `admitted_shapes`
lists every shape. Prefix commitments are provisioned once for the merged
setup, from the merged rows: commitments the inputs already store are reused.
Because each shape setup holds only its own rows, the own-shape setup stores
only its own slots, and smaller shapes' rows can need slots it lacks (at
`2^25`, 3 of the 4). `AkitaProverSetup::merge_and_adopt_verifier_setups`
computes the missing commitments from the prover's expanded matrix when
they fit. It derives larger prefixes from the public seed. The registry rejects
conflicting commitments for a required slot. A row-specific prepared key
cannot serve as an input to the merge.

**Prover binding.** `adopt_verifier_setup` selects the prover's own shape
from the merged key. It checks the batch limit, one-hot `K`, chunk profile,
dense catalog and coverage of every original one-hot row. The prover keeps
its original backend matrix. The shared verifier capacity takes the maximum
arity and batch size across all shapes, even if the caller prepares a view
of a smaller shape. Two batch limits for the same arity, group width and
layout digest would make selection ambiguous, so the merge rejects them.

**Verification.** `validate_inputs` calls `check_verifier_setup_prepared`
first. Stage 8 computes the one-hot trace plan from the proof's declared
dimensions, as before, and asks the setup for the matching view. A shape the
setup does not admit fails with "the PCS setup does not admit this proof's
trace shape". The verifier borrows the current shape or builds a temporary
view sharing the prepared backend and row payloads. Applications should
save the full key. A temporary verification view omits the shape list and
prefix registry.

#### Soundness of the merged catalog

Merging gives a verifier access to rows for shapes other than the proof's.
The proof cannot use them:

1. The verifier fixes the shape from the proof's declared `(T, K)` and one-hot
   configuration, which `validate_inputs` already bounds, and
   `validate_one_hot_trace_metadata` and the native-batching statement check
   require the trace commitment to have exactly that shape and digest.
2. The proof's `schedule_selection` names a row by digest.
   `shape_guard::deserialize_checked_grouped_backend_payload` resolves it in
   the catalog and then calls `validate_opening_layout` against the exact
   `(num_vars, poly_count)` of every group in the statement. A row provisioned
   for another shape describes different groups and is rejected.
3. Akita binds the selected row and layout in its instance descriptor
   before drawing the opening challenges. For standalone proofs,
   `standalone_session` also binds the full catalog digest and Jolt layout
   digests. Embedded trace batches run in Jolt's sponge and use the selected
   row without absorbing a separate catalog digest.
4. Every row comes from the same trusted schedule family and profile.
   `ValidatedScheduleCatalog::try_new` rejects conflicting lookup keys.

### Alternatives Considered

**A. Keep the original lazy derivation.** The first verification pays prefix
commitments and matrix derivation: 80–180× a warm verification at `2^25`, and
again for every new shape. Rejected by invariant 1.

**B. Pad every execution to `T_max`.** One shape, so one key. But the prover's
setup matrix and commitment work scale with `T`: at `2^27` the prover setup
holds about 33.5M field elements (512 MiB), and a short execution would pay
the full cost. `K` would also need padding to `max_ram_k`. Rejected for prover
cost.

**C. One full setup per shape (a setup ladder).** Ship one exact-shape
verifier setup per admissible shape. With `main`'s full catalogs the key grows
to roughly `n × 6.7 MB` (`n` ≈ 13–40 shapes); even with per-shape catalogs each
setup repeats the dense catalog and its prefix commitments, and key load
prepares `n` backends. The merged setup stores each row and commitment once
and prepares one backend.

**D. Derive the shape's setup at verify time from a trusted catalog.** The
verifier would hold the union catalog and build the selected shape's setup on
demand. That puts catalog decoding and prefix commitments back on the
verification path. Rejected by invariant 1; this spec does that work at
preprocessing and key load instead.

**E. Store per-shape deltas and rebuild per-shape catalogs at key load.**
Avoids the union but needs one 6.7 MB decode (about 50 ms) and one prepared
state per shape at key load, plus a delta format. The union is simpler and
cheaper.

**F. Bind a per-shape catalog digest for standalone proofs.** This would
require canonical subcatalogs or a commitment to them. The union already
supports exact row validation, and standalone proof compatibility across
catalog changes is outside the scope of this proposal.

**G. Trim the catalog to one shape's rows (a16z/jolt#2186).** #2186 cut an
exact-shape catalog from 519 rows (6.7 MB) to the 2 rows the shape uses
(31 KB). On its own that keeps keys exact-shape. This spec adopts the same
trimming per shape (see Per-shape catalogs) and merges the trimmed catalogs,
so the key holds the admitted shapes' rows and nothing else.

**H. Fix the cost in Akita.** Most of the cost before trimming was Akita's
catalog codec and the lack of incremental catalog operations: every decode
re-encodes the catalog to check canonical form (about 32 of 59 ms), every
extend or merge re-validates every row, and setup requirements are sized from
every row of a catalog. Akita APIs for extend, union and subset that check only
new rows, a cheaper canonical-form check, and setup requirements from a chosen
set of rows would let Jolt drop its by-hand trimming. They are proposed
upstream separately; this spec does not depend on them.

## Implementation

- `crates/jolt-openings/src/schemes.rs` defines the two preparation hooks
  on `VerifierCommitmentScheme` and shape selection on `GroupSetupMetadata`.
- `crates/jolt-akita-verifier/src/` defines the shape and setup in
  `adapters.rs`, caches catalogs in `schedule_artifacts.rs`, and implements
  the verifier hooks in `scheme.rs`. `verifier_resources.rs` checks required
  prefix slots and prepares shared backends. `prepared.rs` handles trusted
  row-specific payloads. `native_batching.rs` checks the selected shape.
- `crates/jolt-akita/src/` plans and merges catalogs in `schedule_registry.rs`
  and `verifier_setup.rs`. `adapters.rs` binds the prover to the merged key.
  `verifier_resources.rs` generates missing prefix commitments and
  `scheme.rs` delegates the verifier hooks to `AkitaVerifierScheme`.
- `crates/jolt-verifier/src/` prepares keys in `preprocessing.rs`, checks
  readiness in `verifier.rs` and selects a shape in `stages/stage8/akita.rs`.
- `crates/jolt-prover/src/akita/preprocessing.rs` implements `admissible_setup`
  and `preprocess_full_for_verifier`. The profile harness uses the same
  enumeration after applying its matrix budget.
- `examples/akita-recursion/` installs embedded material before converting
  `VerifierPreprocessingWire` to a live key. `examples/recursion/` attaches
  the detached bodies after it reads the prepared record.

`preprocess_full`, `preprocess_full_with_advice`, `preprocess_committed` and
`preprocess_committed_with_advice` enumerate shapes to build a fresh key.
For repeated full-program proofs, `preprocess_full_for_verifier` skips
enumeration and binds the configured prover to the existing key.

## References

- a16z/jolt#2186: per-shape catalog trimming, adopted per shape here; its
  exact-shape key motivated this spec.
- a16z/jolt#2136, a16z/jolt#2165: shared verifier resources
  (`verifier_resources.rs`).
- [Akita Native Trace Batching](akita-native-trace-batching.md): grouped
  one-hot trace commitments and their layout digest.
- Akita `akita-schedules` `ValidatedScheduleCatalog::try_new`: canonical row
  order and duplicate-key rejection.
