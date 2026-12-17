#[cfg(test)]
// These fixtures contain Dory proofs; Akita uses a different proof envelope.
#[cfg(all(feature = "host", not(feature = "akita")))]
mod tests {
    use jolt_field::CanonicalEncoding;
    use jolt_sdk::{
        deserialize_verifier_object, JoltDevice, JoltVerifierPreprocessing, RV64IMACProof,
        VerifierField, VerifierPCS, VerifierTranscript, VerifierVC,
    };

    /// The published order of the scalar field the SDK's aliases must name, as
    /// little-endian limbs: BN254's (EIP-197) or BLS12-381's.
    #[cfg(not(feature = "bls12-381"))]
    const SCALAR_FIELD_ORDER: [u64; 4] = [
        0x43e1_f593_f000_0001,
        0x2833_e848_79b9_7091,
        0xb850_45b6_8181_585d,
        0x3064_4e72_e131_a029,
    ];
    #[cfg(feature = "bls12-381")]
    const SCALAR_FIELD_ORDER: [u64; 4] = [
        0xffff_ffff_0000_0001,
        0x53bd_a402_fffe_5bfe,
        0x3339_d808_09a1_d805,
        0x73ed_a753_299d_7d48,
    ];

    // Checked when this file is built: CI's BLS12-381 lint steps build it,
    // and no CI job runs it on that curve.
    const _: () = {
        let [a0, a1, a2, a3] = <VerifierField as CanonicalEncoding>::CHALLENGE_SET_LIMBS;
        let [b0, b1, b2, b3] = SCALAR_FIELD_ORDER;
        assert!(a0 == b0 && a1 == b1 && a2 == b2 && a3 == b3);
    };

    #[test]
    fn verify_proof() {
        let fixtures = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/");
        let preprocessing_path = format!("{fixtures}/jolt_verifier_preprocessing.dat");
        let proof_path = format!("{fixtures}/fib_proof.bin");
        let io_path = format!("{fixtures}/fib_io_device.bin");
        let fixtures_present = std::path::Path::new(&preprocessing_path).exists()
            && std::path::Path::new(&proof_path).exists()
            && std::path::Path::new(&io_path).exists();
        if !fixtures_present {
            // Locally the fixtures are optional, but under CI their absence means
            // gen-fixtures.sh failed to produce them and this test would otherwise
            // pass without verifying anything. Fail loudly in that case.
            assert!(
                std::env::var_os("CI").is_none(),
                "verifier fixtures missing under CI; jolt-sdk/tests/gen-fixtures.sh must produce \
                 {preprocessing_path}, {proof_path}, and {io_path} before this test runs",
            );
            eprintln!("skipping verifier fixture test; run jolt-sdk/tests/gen-fixtures.sh first");
            return;
        }

        let preprocessing_bytes = std::fs::read(preprocessing_path).unwrap();
        let preprocessing: JoltVerifierPreprocessing =
            deserialize_verifier_object(&preprocessing_bytes).unwrap();
        let proof_bytes = std::fs::read(proof_path).unwrap();
        let proof: RV64IMACProof = deserialize_verifier_object(&proof_bytes).unwrap();
        let io_bytes = std::fs::read(io_path).unwrap();
        let device: JoltDevice = deserialize_verifier_object(&io_bytes).unwrap();
        let start = std::time::Instant::now();
        println!("Verifying proof...");
        let result = jolt_sdk::jolt_verifier::verify::<
            VerifierField,
            VerifierPCS,
            VerifierVC,
            VerifierTranscript<'_>,
        >(&preprocessing, &device, &proof, None);
        let duration = start.elapsed();
        println!("Verification took: {} ms", duration.as_millis());
        assert!(result.is_ok(), "Verifier failed: {:?}", result.err());
    }
}
