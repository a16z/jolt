# NIST ACVP ML-DSA vectors

Subsets of NIST's ACVP-Server `gen-val/json-files` at commit
`c719d09ba78c58c8a2083f0967c23fafb2e088bc`, in the original format with each
test's `sk`, `rnd` and `deferred` fields removed:

| Fixture | Source file | SHA-256 of source |
|---|---|---|
| `acvp-ml-dsa-sigver.json` | `ML-DSA-sigVer-FIPS204/internalProjection.json` | `4854f7925098fab1a5d934ad9d18c7173588257fded326749977630d5fe9173a` |
| `acvp-ml-dsa-siggen-prehash.json` | `ML-DSA-sigGen-FIPS204/internalProjection.json` | `ba88872cab864233a00a440bd8702fc6592ab28c46f556d608c82e36a6b0d3b6` |

The sigVer subset keeps, for every parameter set and every interface (external
pure, external pre-hash, internal, internal with external mu), the smallest
test of each `reason` (valid, modified message, modified `z`, modified hint,
modified commitment), plus the smallest pre-hash test of each `hashAlg`: 66 of
180 tests. sigVer has only three valid pre-hash tests per parameter set, so a
wrong digest or OID for most hash functions would still reject every invalid
vector; the sigGen subset adds one valid pre-hash signature per `hashAlg`,
rotating over the parameter sets: 12 of 360 tests.

`tests/acvp.rs` also runs both full files:

```bash
base=https://raw.githubusercontent.com/usnistgov/ACVP-Server/c719d09ba78c58c8a2083f0967c23fafb2e088bc/gen-val/json-files
curl -sSfL -o /tmp/ml-dsa-sigver.json $base/ML-DSA-sigVer-FIPS204/internalProjection.json
curl -sSfL -o /tmp/ml-dsa-siggen.json $base/ML-DSA-sigGen-FIPS204/internalProjection.json
ACVP_MLDSA_SIGVER=/tmp/ml-dsa-sigver.json ACVP_MLDSA_SIGGEN=/tmp/ml-dsa-siggen.json \
  cargo nextest run -p mldsa-verify --run-ignored only -E 'test(full_acvp)'
```
