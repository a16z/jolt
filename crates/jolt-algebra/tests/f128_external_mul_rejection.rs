#![cfg(feature = "f128-external-mul")]

use jolt_algebra::F128;

// SAFETY: this test binary supplies the sole symbol with the required Rust
// ABI and signature. It accepts all inputs, is thread-safe, and cannot unwind.
#[unsafe(no_mangle)]
extern "Rust" fn __jolt_f128_mul(a: u128, b: u128) -> u128 {
    a.wrapping_mul(b)
}

#[test]
#[should_panic(expected = "f128-external-mul provider failed its known-answer self-test")]
fn f128_rejects_wrapping_integer_multiplication() {
    let _ = F128::from_raw(1 << 127) * F128::from_raw(2);
}
