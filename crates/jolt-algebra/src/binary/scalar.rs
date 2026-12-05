use super::reduction::TAPS64;
#[cfg(not(all(target_arch = "riscv64", feature = "xgf128")))]
use std::ops::BitXorAssign;

#[cfg(not(all(target_arch = "riscv64", feature = "xgf128")))]
#[inline]
pub(super) fn merge128<W: BitXorAssign, const N: usize>(mut sum: [W; N], other: [W; N]) -> [W; N] {
    for (word, other) in sum.iter_mut().zip(other) {
        *word ^= other;
    }
    sum
}

/// Reduces a 128-bit carry-less product modulo the `F64` polynomial.
/// The GFNI matrices also use this reducer at compile time.
#[inline]
pub(super) const fn reduce64(product: u128) -> u64 {
    let low = product as u64;
    let high = product >> 64;
    let [a, b, c] = TAPS64;
    let first = high ^ (high << a) ^ (high << b) ^ (high << c);
    let overflow = (first >> 64) as u64;
    let second = overflow ^ (overflow << a) ^ (overflow << b) ^ (overflow << c);
    low ^ first as u64 ^ second
}
