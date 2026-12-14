//! The 128-bit carry-less word that the scalar kernels are written against.
//! Each architecture implements it once for its `NativeWord`; the flags
//! record per-target choices measured on that architecture.

use super::arch::NativeWord;
use std::ops::{BitXor, BitXorAssign};

pub(super) trait Word: Copy + Default + BitXor<Output = Self> + BitXorAssign {
    /// State that `F64` accumulators XOR into between reductions.
    type Unreduced64: Copy + Default + BitXorAssign;
    /// Reduces `F64` accumulators with the scalar shift reducer.
    const SCALAR_ACCUMULATOR64: bool;
    /// Multiplies `F128` elements with three Karatsuba products, not four.
    const KARATSUBA128: bool;
    /// As `KARATSUBA128`, for products folded into accumulators.
    const KARATSUBA_ACCUMULATOR128: bool;
    /// Reduces `F128` squares with lane shifts instead of `reduce128`.
    const SHIFT_SQUARE128: bool;

    fn add128(a: u128, b: u128) -> u128;
    fn from_u64(value: u64) -> Self;
    fn from_u128(value: u128) -> Self;
    fn from_accumulator_u128(value: u128) -> Self;
    fn from_unreduced64(value: Self::Unreduced64) -> Self;
    fn into_unreduced64(self) -> Self::Unreduced64;
    fn to_u128(self) -> u128;
    fn xor(self, rhs: Self) -> Self;
    #[inline]
    fn xor3(self, b: Self, c: Self) -> Self {
        self ^ b ^ c
    }
    /// Carry-less product of the low 64-bit lanes.
    fn mul_ll(self, rhs: Self) -> Self;
    /// Carry-less product of the high 64-bit lanes.
    fn mul_hh(self, rhs: Self) -> Self;
    fn swap64(self) -> Self;
    /// Packs `[self.lo, rhs.lo]` into the two 64-bit lanes.
    #[cfg(any(
        test,
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    ))]
    fn zip_lo64(self, rhs: Self) -> Self;
    /// Packs `[self.hi, rhs.hi]` into the two 64-bit lanes.
    #[cfg(any(
        test,
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    ))]
    fn zip_hi64(self, rhs: Self) -> Self;
    fn low_to_high(self) -> Self;
    fn high_to_low(self) -> Self;
    /// Shifts each 64-bit lane left by `N` in `1..64`.
    fn shl<const N: i32>(self) -> Self;
    /// Shifts each 64-bit lane right by `N` in `1..64`.
    fn shr<const N: i32>(self) -> Self;
    /// The four limb products `[ll, lh, hl, hh]` of two 128-bit words.
    fn schoolbook128(self, rhs: Self) -> [Self; 4];
    /// The products of both limbs of `self` with the low limb of `rhs`.
    fn word_products128(self, rhs: Self) -> [Self; 2];
    /// The high limb times `x^128 mod` the `F128` modulus.
    fn tail128(self) -> Self;
    fn reduce64(self) -> u64;
    /// Reduces the overlapping words `[t0, t1, t2]` representing
    /// `t0 + t1*x^64 + t2*x^128`.
    fn reduce128(product: [Self; 3]) -> u128;
}

impl Default for NativeWord {
    #[inline]
    fn default() -> Self {
        Self::from_u64(0)
    }
}

impl BitXor for NativeWord {
    type Output = Self;

    #[inline]
    fn bitxor(self, rhs: Self) -> Self {
        self.xor(rhs)
    }
}

impl BitXorAssign for NativeWord {
    #[inline]
    fn bitxor_assign(&mut self, rhs: Self) {
        *self = self.xor(rhs);
    }
}
