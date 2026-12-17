# Test Fixtures

These tests rely on fixtures that may break if the prover or verifier implementation changes.  
If you encounter failing tests due to fixture mismatches, you can regenerate the fixtures:

Run the update script from this directory:
```bash
./gen-fixtures.sh
```

The fixtures are proofs for one proof system, and the script passes its
arguments to cargo. Generate them with the features the test will run with;
for Dory over BLS12-381:
```bash
./gen-fixtures.sh --features jolt-sdk/bls12-381
cargo nextest run -p jolt-sdk --features host,bls12-381
```
