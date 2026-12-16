# mDOC presentation check

This guest proves that a holder presents a valid ISO 18013-5 mobile document
(mDOC), such as a mobile driving licence, without revealing the credential.
It follows the statement of Longfellow's mdoc circuit and ports Sagar Dhawan's
`longfellow-jolt` guest to the current SDK and the P-256 and SHA-256 inlines.

## Statement

`verify_mdoc(credential, public_input)` returns `1` when all of these hold:

1. The issuer's ECDSA P-256 signature verifies on the COSE_Sign1
   `Sig_structure` that carries the Mobile Security Object (MSO).
2. The MSO's `deviceKeyInfo` holds a P-256 device key.
3. The device key's ECDSA signature verifies on the COSE_Sign1
   `Sig_structure` that carries `DeviceAuthentication` for the session
   transcript.
4. The public time `now` lies in the MSO's `validFrom`..`validUntil` window.
5. For each disclosed attribute, a hidden `IssuerSignedItem` carries the public
   identifier and value, and it hashes to the digest that the MSO's
   `valueDigests` store under the item's `digestID` in the public name space.

A bad signature or an off-curve key spoils the proof. A structural failure
returns a nonzero code other than `1` (see the constants in
`guest/src/lib.rs`).

The MSO parser matches byte patterns rather than decoding CBOR in full, as in
the original guest, so it accepts the layout of the test credential and close
variants of it. It decodes `valueDigests` and each `IssuerSignedItem` as CBOR.

## Inputs

The credential is untrusted advice, so a zero-knowledge proof hides it. The
issuer key, the session transcript, the time, and each disclosed attribute's
name space, identifier, and value are public. An item's `digestID`, salt, and
digest stay hidden, so two presentations of one credential share no public
value beyond the attributes they disclose. All lengths are little-endian.

| Input | Layout |
|---|---|
| Credential (advice) | `[4: mso_len][mso][32: issuer r][32: issuer s][32: device r][32: device s][2: n][n × ([4: len][tagged IssuerSignedItem])]` |
| Public input | `[32: issuer x][32: issuer y][20: now][4: len][session transcript][2: n][n × ([2: len][name space][2: len][identifier][2: len][CBOR value])]` |

Both arguments are `Vec<u8>` encoded with postcard, as for any Jolt guest.

## Test fixture

`crates/jolt-prover/tests/akita_zk/mdoc.rs` builds a valid presentation of
`age_over_18 = true`. The MSO, the item, and the session transcript come from
the first example in Longfellow's `mdoc_examples.h`. Longfellow does not
publish the signing keys, so the fixture writes a fixed test device key into
the MSO, then signs the MSO and the transcript with fixed test keys. The
trace has 1,024,731 cycles, which Jolt pads to 2^20.

## Benchmark clear and zero-knowledge proofs

The `clear_vs_akita_zk` benchmark measures proof size, proving time,
verification time, and peak memory.

Clear (Akita) proof:

```sh
JOLT_BENCH_WORKLOAD=mdoc cargo test --release -p jolt-prover \
  --features akita,prover-fixtures --test akita_zk_e2e \
  benchmark::clear_vs_akita_zk -- --exact --ignored --nocapture
```

The packaged zero-knowledge schedule bundle does not contain the mDOC opening
shape, which includes a committed advice group. Generate a separate bundle
once, then point `JOLT_AKITA_SCHEDULE_DIR` at it:

1. Copy the clear catalogs into a new directory:

   ```sh
   mkdir -p target/mdoc-schedules
   cp crates/jolt-akita/schedules/jolt-fp128-{dense,onehot}-*.aks target/mdoc-schedules/
   ```

2. Record the mDOC opening shapes:

   ```sh
   JOLT_ZK_SCHEDULE_CASES="$PWD/target/mdoc-zk-shapes.json" cargo test --release \
     -p jolt-prover --features akita,zk,prover-fixtures --test akita_zk_e2e \
     schedule_cases::collect_mdoc_zk_schedule_cases -- --exact --ignored --nocapture
   ```

3. Plan the schedule rows with rejection parameter 32:

   ```sh
   cargo run --release -p jolt-akita --features zk --bin gen_zk_schedules -- \
     target/mdoc-zk-shapes.json 32 target/mdoc-schedules
   ```

4. Run the zero-knowledge benchmark against the bundle:

   ```sh
   JOLT_AKITA_SCHEDULE_DIR="$PWD/target/mdoc-schedules" JOLT_BENCH_WORKLOAD=mdoc \
     cargo test --release -p jolt-prover --features akita,zk,prover-fixtures \
     --test akita_zk_e2e benchmark::clear_vs_akita_zk -- --exact --ignored --nocapture
   ```

Set `JOLT_BENCH_THREADS` to fix the prover's thread count. Set
`JOLT_ZK_BENCH_K256` to use the K = 256 one-hot layout; the collector records
shapes for both layouts.
