//! The binary-field moduli and the `F128` shift-and-XOR reduction. Every
//! backend takes its reduction constants from here; GFNI matrices are derived
//! from this reducer and `scalar::reduce64` rather than written out.

/// Degrees of the non-leading, non-constant terms of `x^64 + x^4 + x^3 + x + 1`.
pub(super) const TAPS64: [u32; 3] = [1, 3, 4];
/// Degrees of the non-leading, non-constant terms of `x^128 + x^7 + x^2 + x + 1`.
pub(super) const TAPS128: [i32; 3] = [1, 2, 7];
/// `x^64 mod` the `F64` modulus.
#[cfg(any(binary_arm_pmull, all(binary_x86_clmul, not(binary_x86_gfni))))]
pub(super) const MODULUS64: u64 = 1 | 1 << TAPS64[0] | 1 << TAPS64[1] | 1 << TAPS64[2];
/// `x^128 mod` the `F128` modulus.
pub(super) const MODULUS128: u128 = 1 | 1 << TAPS128[0] | 1 << TAPS128[1] | 1 << TAPS128[2];
/// `x^8 mod` the AES polynomial `x^8 + x^4 + x^3 + x + 1` defining `F8`.
pub(super) const MODULUS8: u8 = 0x1b;

/// Reduces a 256-bit carry-less product `low + high * x^128` modulo the
/// `F128` polynomial by shifts and XORs.
#[cfg(any(
    test,
    binary_x86_gfni,
    all(
        target_arch = "x86_64",
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    ),
    all(
        not(binary_clmul),
        not(all(target_arch = "riscv64", feature = "xgf128"))
    )
))]
#[inline]
pub(super) const fn reduce128([low, high]: [u128; 2]) -> u128 {
    const fn times_taps(high: u128) -> u128 {
        high ^ (high << TAPS128[0]) ^ (high << TAPS128[1]) ^ (high << TAPS128[2])
    }
    let overflow =
        (high >> (128 - TAPS128[0])) ^ (high >> (128 - TAPS128[1])) ^ (high >> (128 - TAPS128[2]));
    low ^ times_taps(high) ^ times_taps(overflow)
}

/// GFNI affine matrix mapping each input byte at `input_shift` bits above the
/// field width to its reduced image's byte at `output_shift`.
#[cfg(any(
    test,
    binary_x86_gfni,
    all(
        target_arch = "x86_64",
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    )
))]
pub(super) const fn affine_matrix<const FIELD128: bool>(
    input_shift: u32,
    output_shift: u32,
) -> u64 {
    let mut matrix = 0;
    let mut input_bit = 0;
    while input_bit < 8 {
        let image = if FIELD128 {
            reduce128([0, 1u128 << (input_shift + input_bit)])
        } else {
            super::scalar::reduce64(1u128 << (64 + input_shift + input_bit)) as u128
        };
        let mut output_bit = 0;
        while output_bit < 8 {
            let bit = (image >> (output_shift + output_bit)) & 1;
            // GFNI numbers the matrix's output rows from the most significant byte.
            matrix |= (bit as u64) << ((7 - output_bit) * 8 + input_bit);
            output_bit += 1;
        }
        input_bit += 1;
    }
    matrix
}
