# Spec: Whiteout group openings with Akita

| Field | Value |
| --- | --- |
| Created | 2026-12-21 |
| Status | proposed |
| Implementation author | Quang Dao |

## Summary

A caller can ask Akita to open several committed polynomials at different
points without sending their evaluations in the clear. Each group has one
point. The prover masks private messages with committed one-time pads. The
verifier checks that the openings and the caller's equations hold for the
same pads. Reviewers can exercise this interface without a Jolt execution.

## Intent

### Goal

Implement `MaskedGroupOpening` for `AkitaZkOpening` with proving in
`jolt-akita` and independent verification in `jolt-akita-verifier`.

### Invariants

- The caller supplies trusted setup and the public opening shape. The verifier
  derives the schedule and checks the commitments against that shape. Proof
  bytes cannot select a schedule, completion mode or pad layout.
- The prover commits to the pads before drawing challenges for the masked
  messages. A private value `m` occupies one slot `i` and goes out as
  `m + p[i]`. The verifier uses the affine expression `masked - p[i]`.
  The prover keeps pads, commitment randomness and opening witnesses private.
- The masked folds through the selected cut (the prefix) leave a commitment
  and pending equations. Acceptance requires the remaining proof (the tail)
  to verify those equations against that commitment and the original pad
  commitment. The prefix, finished pad session and relation must agree on
  the entire layout, including operand order.

### Non-Goals

This spec covers the standalone opening. The [VM spec](whiteout-vm.md)
describes how Jolt uses it to prove an execution. Clear catalogs stay unchanged.

## Evaluation

### Acceptance Criteria

- [ ] Round-trip a standalone opening with on-demand setup. Reject changes
  to a commitment, point, masked evaluation, auxiliary value, projection,
  sumcheck round or completion opening.
- [ ] Regenerate both packaged bundles from recorded public shapes. Compare
  every catalog, manifest and setup-prefix digest. Reject a mismatched seed,
  policy, catalog, prefix file or tail entry.
- [ ] Exercise both sides of each selection boundary below. Verify a
  single-row shape under both admitted cuts. For a multi-row shape, reject
  a proof for the other cut. Reject a different completion mode before and
  after warming the caches.
- [ ] Reject unprepared shapes and tails, inconsistent group metadata,
  missing or unused pads, truncated frames, decoding over budget and trailing
  data inside the frame or after the proof.
- [ ] Check the verifier's normal dependency graph with `zk`, with and
  without default features. Exclude Akita prover crates and the
  `jolt-zk/masking-prover` feature.

### Testing Strategy

Run `akita_zk_masked_opening` in `jolt-akita` with `zk`. Separately run
the file-backed setup and width tests in `jolt-akita-verifier` with `zk`.
On-demand tests cannot check packaged manifests. Retain clear opening
fixtures and the workspace `host` and `host,zk` checks.

### Performance

Keep at most eight ready shapes per verifier setup. Test that concurrent
misses for one shape prepare it once and that the ninth shape evicts the
least recently used entry. When a shorter opening reuses a longer expanded
matrix, check that it retains its own verification descriptor.

## Design

### Architecture

`AkitaZkSetup` prepares prover data. `AkitaZkVerifierSetup` prepares the
opening shape and then its tail for a given `PadLayout`. After eviction,
prepare both again. Scope prepared shapes to the setup, key tails by the
full layout within a shape, and include the canonical directory, configuration
and explicit completion mode in shared bundle lookups.

#### Completion mode

Import `jolt_akita_verifier::zk::CompletionMode` or its re-export from
`jolt_akita::zk`. Pass `CompletionMode::Direct` or `CompletionMode::Offload`
as the new final argument to the artifact loaders and
`AkitaZkSetup::new_on_demand`. Both `from_zk_schedule_artifacts`
constructors inherit the mode from the bundle.

#### Schedule selection

Pin all Akita dependencies to one immutable merged revision. Use the
production planner API for root offload. Generate the catalogs with
`gen_zk_schedules` and record the input digest and reproduction command
alongside the public cases. Keep generated files separate from generator code.

| Public input | Packaged selection rule |
| --- | --- |
| Group sequence | Each precommitted group contains one bounded or full-field dense polynomial produced at cut 2. The final group is dense or one-hot (K16 or K256). |
| Opening cut | Require the requested cut somewhere in the bundle. Use a shape's sole row if unique, otherwise require the requested cut. Cut 3 includes levels 0 through 3. |
| Fibonacci trace grid | Use cut 2 below 2^14 cycles. Provide cuts 2 and 3 from 2^14 through 2^26 cycles. The manifest default is 3. |
| One-hot opening root | Offload setup to level 1 starting at 2^22 cycles, independently of completion mode. |
| Response | Use seven digits and residual ring dimension 256. Derive the symmetric bound from the residual geometry and pads. Select Z19 through 262,143, then Z20 through 524,287. Reject larger bounds. |

Direct completion scans the public matrix. Offloaded completion checks two
matrix evaluations through the completion root's setup-prefix sumcheck.
Both modes share four opening catalogs and both response catalogs. Each
mode has its own auxiliary catalog, setup prefixes and manifest. For each
width and pair of response and auxiliary arities, size one auxiliary row
for the longest required matrix stream. If only one width occurs, generate
a producer row for the other width at the smallest observed response arity.
Only actual layouts get tail entries.

Check the `AKZKMD03` manifest against the public seed, schedule policies,
prefix bytes and catalog digests, combining Z19 then Z20 in the response
slot. Look up the tail by opening-row digest and ordered pad-layout digest.
Recompute the entry, including response width, arities, matrix mode and
required stream length. Reject any mismatch before installing the tail.

#### Opening and acceptance

1. The caller binds the group commitments and derives the layout with a
   counting replay. The prover commits to the pads and sends masked claims.
2. Check group count, commitment flavor, one-hot width, arity, point length,
   evaluation count and backend payloads. Reverse each point into Akita
   order and flatten the affine evaluations in group order.
3. Replay the masked prefix with `verify_masked`. Generic callers now need
   `P: Send` for the pad payload. Only the local prover may reuse its Stage 2
   weights during lowering, and it checks the resulting cut commitment.
4. Consume masked prefix auxiliaries before caller auxiliaries. Finish the
   pad session and append both sets of equations to one residual relation.
5. Draw a 32-byte bridge from the outer transcript. Initialize
   `jolt-akita-zk/tail/v3` with the bridge, manifest presence and digest
   when present, effective configuration, final group and ordered layout.
   On-demand setup can omit the manifest.
6. Read one byte frame. Decode one structured proof with bincode's 64 MiB
   decoding limit and require exact frame consumption. Verify the response
   and its clear completion opening. Check end of input on the tail
   transcript. The caller checks end of input on the outer transcript.

### Alternatives Considered

A process-wide completion switch would let two setup requests for the same
directory and cut select different manifests under one cache key. Pass the
mode explicitly through generation, loading and verification instead.

## Documentation

Add the setup choices and verification sequence to the Akita chapter.
Document both generation commands and the public inputs in the schedule
README.

## References

- [Masked group opening contract](../crates/jolt-zk/src/masking/opening.rs)
- [Akita native trace batching](akita-native-trace-batching.md)
- [Schedule policy](../crates/jolt-akita/schedules/README.md)
