use std::sync::OnceLock;

use super::{Fr, MODULUS_HEX};
use jolt_algebra::{CanonicalBytes, CanonicalEncoding};
use libfuzzer_sys::fuzz_target;
use num_bigint::BigUint;

fn modulus() -> &'static BigUint {
    static R: OnceLock<BigUint> = OnceLock::new();
    R.get_or_init(|| BigUint::parse_bytes(MODULUS_HEX, 16).expect("scalar modulus literal parses"))
}

fuzz_target!(|data: &[u8]| {
    let a = <Fr as CanonicalEncoding>::from_bytes_le_reduced(data);
    let canonical = a.to_bytes_le_vec();

    let got = BigUint::from_bytes_le(&canonical);
    assert!(&got < modulus(), "canonical encoding is not fully reduced");
    assert_eq!(
        got,
        BigUint::from_bytes_le(data) % modulus(),
        "from_bytes_le_reduced disagrees with num-bigint reduction"
    );
});
