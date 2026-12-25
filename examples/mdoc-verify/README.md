# Prove an age claim from a mobile document

The example proves that the issuer signed `age_over_18 = true` and that the
device signed the session transcript. Whiteout hides the credential,
including the item's salt, digest and digest ID. The relying party sees the
issuer key, time, transcript, namespace, attribute identifier and value.
Use the clear proof only as a performance baseline.

The guest follows Longfellow's mDOC circuit and adapts Sagar Dhawan's
`longfellow-jolt` guest. It supports the fixture layout below. It uses byte
patterns to locate fields in the Mobile Security Object (MSO) and cannot
validate arbitrary ISO 18013-5 documents.

## Run all three guests

Follow the [benchmark prerequisites](../../scripts/whiteout-bench/README.md).
From the workspace root, run

```sh
export WB_OUT="$PWD/target/whiteout-bench"
scripts/whiteout-bench/build.sh jolt
scripts/whiteout-bench/prep_mdoc.sh
```

The second command collects each guest's opening shapes, copies the clear
catalogs and generates a separate Whiteout bundle at
`$WB_OUT/prep/bundle-<workload>`. The packaged bundle lacks these advice
rows. Expect three success messages and nine logs under `$WB_OUT/prep/smoke`.
Each guest must return `1` before the benchmark proves and verifies its
presentation in clear mode and at Whiteout cuts 3 and 2.

| Workload | Guest | Signature checks |
|---|---|---|
| `mdoc` | `verify_mdoc` | ECDSA P-256 and SHA-256 |
| `mdoc_mldsa` | `verify_mdoc_mldsa` | ML-DSA-44 with SHA-256, SHAKE, NTT256 and DOT8 inlines |
| `mdoc_mldsa_plain` | `verify_mdoc_mldsa_plain` | ML-DSA-44 with RustCrypto SHA-256 and the plain Rust verifier |

To repeat one comparison, select the workload and its matching bundle.
The Whiteout process reads the clear log to report verification time differences.

```sh
export JOLT_PATH="$WB_OUT/bin/jolt"
export JOLT_BENCH_WORKLOAD=mdoc_mldsa
export JOLT_AKITA_SCHEDULE_DIR="$WB_OUT/prep/bundle-$JOLT_BENCH_WORKLOAD"
export JOLT_BENCH_THREADS=1 JOLT_BENCH_PROVE_ITERS=1 JOLT_BENCH_VERIFY_ITERS=1
"$WB_OUT/bin/clear" --exact benchmark::clear_vs_akita_zk --ignored --nocapture > "$WB_OUT/clear.log"
JOLT_ZK_CUT=2 JOLT_BENCH_CLEAR_LOG="$WB_OUT/clear.log" \
  "$WB_OUT/bin/zk" --exact benchmark::clear_vs_akita_zk --ignored --nocapture
```

Compare `cycles` in the `BENCH_JSON` lines to see the cost before padding.
The same lines include proof bytes, peak memory and timings.
For repeated measurements, use the [timed sweeps](../../scripts/whiteout-bench/README.md#compare-the-workloads).

## What the relying party checks

Verify the proof against your public inputs, require a successful guest halt
and accept only output `1`. The guest checks both signatures, the inclusive
validity window and each disclosed attribute. Each hidden tagged
`IssuerSignedItem` must carry the public identifier and exact encoded value.
Its SHA-256 digest must match the entry under its own `digestID` in the
disclosed namespace of the signed MSO.

The [fixture](../../crates/jolt-prover/tests/akita_zk/mdoc.rs) takes the
MSO, item and transcript from Longfellow's first `mdoc_examples.h` example.
It substitutes fixed test keys and signs the MSO and device authentication
data. Use your own trusted issuer key, current time and session transcript
when constructing public inputs.

**ML-DSA-44 callers must replace the 1,312-byte encoded issuer key with
its 20,544-byte expansion.** Derive it from your own trusted public key.
Never accept a prover-supplied expansion. The guest uses these bytes directly
and expands the hidden device key itself. For example, in the relying party's
Rust code, start the public input as follows.

```rust
fn issuer_prefix(trusted_key: &[u8]) -> Option<Vec<u8>> {
    let mut prefix = vec![0; mldsa_verifier::expanded_key_len(44)?];
    mldsa_verifier::expand_public_key(44, trusted_key, &mut prefix).then_some(prefix)
}
```

Reject `None`. Append the time, transcript and disclosures below. This change
affects the example's inputs only. Jolt's proof format stays the same.

## Supported byte layout

Encode each argument with postcard as a byte vector. The ML-DSA entry points
use `Bytes` for faster decoding with the same wire encoding. The credential
is untrusted advice. All lengths and counts in the outer layout are
little-endian. Numbers in brackets give byte counts.

| Argument | Fields in order |
|---|---|
| Credential | `[4: mso_len][mso][issuer signature][device signature][2: n]` followed by `n` items |
| Item | `[4: len][tagged IssuerSignedItem]` |
| Public input | `[issuer key][20: now][4: len][session transcript][2: n]` followed by `n` disclosures |
| Disclosure | `[2: len][namespace][2: len][identifier][2: len][CBOR value]` |

Use a 256 to 65,535 byte MSO within the guest's advice limit. Encode times
as UTC text such as `2024-06-01T00:00:00Z`. The guest compares these bytes
lexicographically. The fixture places `valueDigests` before `deviceKeyInfo`
and `validityInfo` after the device key. The session signature covers
`DeviceAuthentication` for `org.iso.18013.5.1.mDL` with empty device namespaces.

* ECDSA uses a 64-byte issuer key `x || y` and 64-byte signatures `r || s`.
  Each component is a big-endian 32-byte integer. An invalid signature or
  off-curve key spoils the proof. The P-256 inline also rejects a SHA-256
  digest that reduces to zero modulo the group order.
* Both ML-DSA guests use the expanded issuer key, 2,420-byte signatures,
  empty contexts and protected header `{1: -48}`. The device key map is
  `{1: 7, 3: -48, -1: public key}`. The guest returns `11` for an invalid
  issuer signature and `12` for an invalid device signature.

See the [guest code](guest/src/lib.rs) for the other result codes,
including `0` for malformed input, `8` for a mismatched attribute and
`9` for a missing or mismatched digest.
