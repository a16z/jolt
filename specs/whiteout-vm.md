# Spec: Whiteout proofs of Jolt execution

| Field | Value |
| --- | --- |
| Created | 2026-12-21 |
| Status | proposed |
| Implementation author | Quang Dao |

## Summary

With `akita,zk`, Jolt proves a program's execution while masking private
sumcheck messages and polynomial evaluations. The verifier replays stages
1 through 7 and checks the resulting equations in the same Whiteout proof
as the Akita group opening. The public statement still identifies the
program, public inputs and outputs, panic flag, padded trace and RAM sizes,
and presence of each kind of advice.

## Intent

### Goal

Prove and verify Jolt executions with `AkitaZkJoltProof` and
`verify_akita_zk` using the existing stage relations in `jolt-claims`.

### Invariants

- The verifier checks the build configuration, program profile, public I/O,
  dimensions and commitment metadata before replay. Whiteout requires
  cycle-major trace polynomials. The witness adapter forwards Akita's
  instance tag when deriving the preprocessing digest.
- Both sides derive the same pad layout from public information. Neither
  witness values nor proof-supplied message counts determine the layout.
  Commit to the pads before the first stage challenge.
- Each private message consumes its assigned pad exactly once. A reference
  to an earlier opening reuses the opening. Reject missing or duplicate
  opening IDs, inconsistent aliases, unused slots and unread messages.
- A successful replay establishes which equations to check. The verifier
  accepts only after verifying the tail against all those equations and
  reaching the end of the proof.

### Non-Goals

Keep clear Dory, clear Akita and Dory with BlindFold unchanged. This mode
does not conceal execution dimensions or guarantee constant-time proving.
It introduces no benchmark-only salt options.

## Evaluation

### Acceptance Criteria

- [ ] Prepare an independent verifier and round-trip a serialized execution
  proof. Check that preparation and replay agree on every pad index and
  the number of prefix auxiliaries. Reject an unprepared verifier.
- [ ] Exercise full and committed programs, no advice, untrusted advice,
  trusted advice and both together. Check stage 4 ordering and stage 6b
  equality at coincident points. Reject a changed trusted commitment.
- [ ] Reject a changed public output, size, mode, run salt, pad commitment,
  masked value, nonce or tail. Reject missing and extra tape entries and
  trailing argument bytes. Test a non-unit omitted weight separately.
- [ ] Verify that only fold overflow and exhausted response attempts start
  a fresh run. Stop after three runs in total. Propagate nonce-search
  failures and other errors immediately.
- [ ] Recollect public shapes with `collect_zk_schedule_cases`. Regenerate
  both completion modes and compare all digests with the group-opening
  bundles. Explain any changed shape and regenerate its artifacts.

### Testing Strategy

Run `akita_zk_e2e` in `jolt-prover` with `akita,zk,prover-fixtures`.
Run verifier Fiat-Shamir fixtures with `akita,zk,fs-audit,prover-fixtures`.
Require CI to report executed Whiteout cases in both suites. The generic
`jolt-eval` transcript symmetry check exercises sponge operations alone.

The standard end-to-end suite excludes `field-inline`. Require a separate
combined-profile fixture or document and test an explicit limitation.
Preserve the `host` and `host,zk` checks, clear Akita and BlindFold matrices,
and existing BLS12-381 exclusions.

### Performance

Measure public setup separately from proving and verification. Compare cold
and warm verification on the same guest and dimensions. A cache hit can
skip counting but must still replay the proof. Test cache misses when the
program, advice presence or dimensions change.

## Design

### Architecture

#### Statement and proof

The verifier takes preprocessing, prepared Whiteout setup, the proof,
public I/O and an optional trusted advice commitment. Both setups inherit
the completion mode from their respective bundles. The prover supplies
the untrusted advice commitment. Committed programs supply bytecode and
program-image commitments through preprocessing.

`AkitaZkJoltProof` carries an `AkitaZkStatement`, stage proof-of-work
nonces, a tape of masked field messages and round nonces, and the argument
bytes (`narg`). The bytes carry the run salt, pad commitment, masked Akita opening and
tail. The verifier initializes `JOLT_SESSION` with the checked
`JoltStatement`. Its first two little-endian 64-bit words select Whiteout
(2) and Akita (1). Clear and BlindFold retain first words 0 and 1.
The ordinary verifier rejects Whiteout proofs.

#### Counting and replay

`prepare_verifier` prepares the group shape, counts pad use and prepares
the tail. Counting runs the stage and opening logic with synthetic messages
and challenges. It records the ordered operand pads, auxiliary range and
prefix share of that range. The verifier derives or retrieves this schedule
for the checked statement before reading the proof messages.

Stage callers replace `ProofMode::recorder` with `with_recorder` and pass
`keep_aliases` to `curate_openings`. Both sides derive input claims from
earlier openings and public values. The verifier checks each stage's proof
of work before drawing its challenges. For each round, absorb the scheduled
number of masked coefficients, check any required round proof of work,
then draw the round challenge.

| Stage | Transcript order and checks |
| --- | --- |
| 0 | Absorb the one-hot trace, fused increment, untrusted advice, trusted advice, field increment, bytecode and program image, skipping absent commitments. Then absorb the pad commitment. |
| 1 | Draw the outer point, process the outer uni-skip round and its output, then replay the remainder. |
| 2 | Derive the low coordinates from stage 1, draw the high coordinates, then process the product uni-skip and batch. |
| 3 | Use the low coordinates and the product remainder point from stage 2. |
| 4 | Read the advice openings in RAM initialization order, then the program-image contribution if present, before stage 4 proof of work. Exclude those staged values from the batch's remaining outputs. |
| 5 | Derive the input points from stages 2 and 4. |
| 6a and 6b | Carry the stage 6a challenges into 6b. Reuse declared aliases. When bytecode read and booleanity points coincide, constrain their opening values to be equal. |
| 7 | Reduce the Hamming weight and applicable program claims using the stage 6b results and the program-image point from stage 4. |
| 8 | Check stage 8 proof of work only for packed selectors. Otherwise require the nonce to be absent. Derive the grouped claims and verify the masked opening. |

For a degree-`d` uni-skip round, read all `d + 1` coefficients and check
the sum on its specified domain. For a compressed batch round, read `d`
coefficients and recover the linear term from the running claim. Require
its round-sum weight to equal one. Scale each member's input by its batching
coefficient and by two for each padding round. Only the batching coefficient
scales its output.

#### Final opening and retries

Open groups in order of untrusted advice, trusted advice, field increment,
bytecode, program image, fused increment and finally the one-hot trace.
Skip absent groups. For packed objects, apply the selector weight to
the entire affine opening, including its pad term. Use the stage 7
Hamming weight point for the trace.
Consume the Akita prefix auxiliaries first and Jolt auxiliaries second.
Append the prefix equations, stage checks and alias equalities to one
residual relation over the committed pads and cut witness.

The prover compares a 32-byte challenge drawn from copies of the forward
and replay transcripts after the stages and again after the prefix and
auxiliaries. It checks end of input at each replay boundary. On a
retryable error, discard the attempt and restart from stage 0 with fresh
randomness. Never append messages from a failed run to the next proof.

### Alternatives Considered

A separate set of VM formulas for masked proofs would require reviewers
to compare every relation across modes. Shared symbolic expressions let
the verifier count slots and construct equations from the same checks.

## Documentation

Update the Akita chapter, testing guide and profiling instructions to
describe the combined features, public information, preparation and
verification API. Document the supported instruction profiles separately.

## References

- [Whiteout group openings with Akita](whiteout-group-opening.md)
- [Masking layer and BlindFold design note](whiteout-masking.md)
- [Akita chapter](../book/src/how/akita.md)
