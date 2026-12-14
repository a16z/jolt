use super::reduction::{MODULUS128, MODULUS64};
use super::word::Word;
#[cfg(target_feature = "sha3")]
use std::arch::aarch64::veor3q_u64;
use std::arch::aarch64::{
    uint64x2_t, vcombine_u64, vcreate_u64, vdupq_laneq_u64, vdupq_n_u64, veorq_u64, vextq_u64,
    vgetq_lane_u64, vmull_high_p64, vmull_p64, vreinterpretq_p128_u64, vreinterpretq_p64_u64,
    vreinterpretq_u64_p128, vshlq_n_u64, vshrq_n_u64,
};
#[cfg(any(
    test,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
use std::arch::aarch64::{vzip1q_u64, vzip2q_u64};

#[derive(Clone, Copy)]
pub(super) struct NativeWord(uint64x2_t);

impl Word for NativeWord {
    // Scalar XOR has lower recurrence latency than NEON XOR on M4.
    // On Apple M-series, 4-wide PMULL makes 4-pmull schoolbook + 2-pmull
    // (`pmull2` + `eor3`) faster than 3-pmull Karatsuba and shift-XOR reduction.
    type Unreduced64 = u128;
    const SCALAR_ACCUMULATOR64: bool = true;
    const KARATSUBA128: bool = false;
    const KARATSUBA_ACCUMULATOR128: bool = false;
    const SHIFT_SQUARE128: bool = false;

    #[inline]
    fn add128(a: u128, b: u128) -> u128 {
        a ^ b
    }

    #[inline]
    fn reduce128(product: [Self; 3]) -> u128 {
        super::kernels::reduce128_products(product)
    }

    #[inline]
    fn tail128(self) -> Self {
        // SAFETY: NEON is baseline and the module cfg guarantees aes (PMULL).
        // `vmull_high_p64` multiplies lane 1 directly without a lane extract.
        unsafe {
            let modulus = vdupq_n_u64(MODULUS128 as u64);
            Self(vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(self.0),
                vreinterpretq_p64_u64(modulus),
            )))
        }
    }

    #[inline]
    fn schoolbook128(self, rhs: Self) -> [Self; 4] {
        let rhs_swapped = rhs.swap64();
        [
            self.mul_ll(rhs),
            self.mul_ll(rhs_swapped),
            self.mul_hh(rhs_swapped),
            self.mul_hh(rhs),
        ]
    }

    #[inline]
    fn word_products128(self, rhs: Self) -> [Self; 2] {
        // SAFETY: NEON is baseline on AArch64; lane 0 exists.
        let rhs_dup = unsafe { Self(vdupq_laneq_u64::<0>(rhs.0)) };
        [self.mul_ll(rhs_dup), self.mul_hh(rhs_dup)]
    }

    #[inline]
    fn reduce64(self) -> u64 {
        // SAFETY: NEON is baseline on AArch64.
        let k = unsafe { Self(vdupq_n_u64(MODULUS64)) };
        let first = self.mul_hh(k);
        self.xor3(first, first.mul_hh(k)).low()
    }

    #[inline]
    fn from_unreduced64(value: u128) -> Self {
        Self::from_u128(value)
    }

    #[inline]
    fn into_unreduced64(self) -> u128 {
        self.to_u128()
    }

    #[inline]
    fn from_u64(value: u64) -> Self {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { Self(vcombine_u64(vcreate_u64(value), vcreate_u64(0))) }
    }

    #[inline]
    fn from_u128(value: u128) -> Self {
        // SAFETY: the module cfg guarantees aes; the reinterpret intrinsic preserves lane order.
        unsafe { Self(vreinterpretq_u64_p128(value)) }
    }

    #[inline]
    fn from_accumulator_u128(value: u128) -> Self {
        Self::from_u128(value)
    }

    #[inline]
    fn swap64(self) -> Self {
        // SAFETY: NEON is baseline on AArch64; the one-lane offset exchanges the lanes.
        unsafe { Self(vextq_u64::<1>(self.0, self.0)) }
    }

    #[cfg(any(
        test,
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    ))]
    #[inline]
    fn zip_lo64(self, rhs: Self) -> Self {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { Self(vzip1q_u64(self.0, rhs.0)) }
    }

    #[cfg(any(
        test,
        not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
    ))]
    #[inline]
    fn zip_hi64(self, rhs: Self) -> Self {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { Self(vzip2q_u64(self.0, rhs.0)) }
    }

    #[inline]
    fn to_u128(self) -> u128 {
        // SAFETY: the module cfg guarantees aes; the reinterpret intrinsic preserves lane order.
        unsafe { vreinterpretq_p128_u64(self.0) }
    }

    #[inline]
    fn xor(self, rhs: Self) -> Self {
        // SAFETY: NEON is baseline on AArch64.
        unsafe { Self(veorq_u64(self.0, rhs.0)) }
    }

    #[inline]
    fn xor3(self, b: Self, c: Self) -> Self {
        #[cfg(target_feature = "sha3")]
        // SAFETY: `target_feature = "sha3"` enables `veor3q_u64`.
        unsafe {
            Self(veor3q_u64(self.0, b.0, c.0))
        }
        #[cfg(not(target_feature = "sha3"))]
        {
            self ^ b ^ c
        }
    }

    #[inline]
    fn mul_ll(self, rhs: Self) -> Self {
        // SAFETY: the module cfg guarantees aes, enabling polynomial multiplication; both lanes exist.
        unsafe {
            Self(vreinterpretq_u64_p128(vmull_p64(
                vgetq_lane_u64::<0>(self.0),
                vgetq_lane_u64::<0>(rhs.0),
            )))
        }
    }

    #[inline]
    fn mul_hh(self, rhs: Self) -> Self {
        // SAFETY: the module cfg guarantees aes, enabling polynomial multiplication.
        unsafe {
            Self(vreinterpretq_u64_p128(vmull_high_p64(
                vreinterpretq_p64_u64(self.0),
                vreinterpretq_p64_u64(rhs.0),
            )))
        }
    }

    #[inline]
    fn high_to_low(self) -> Self {
        // SAFETY: NEON is baseline on AArch64, and the one-lane offset is in range.
        unsafe { Self(vextq_u64::<1>(self.0, vdupq_n_u64(0))) }
    }

    #[inline]
    fn shl<const N: i32>(self) -> Self {
        // SAFETY: NEON is baseline on AArch64; callers use shifts in 1..64.
        unsafe { Self(vshlq_n_u64::<N>(self.0)) }
    }

    #[inline]
    fn shr<const N: i32>(self) -> Self {
        // SAFETY: NEON is baseline on AArch64; callers use shifts in 1..64.
        unsafe { Self(vshrq_n_u64::<N>(self.0)) }
    }

    #[inline]
    fn low_to_high(self) -> Self {
        // SAFETY: NEON is baseline on AArch64, and the one-lane offset is in range.
        unsafe { Self(vextq_u64::<1>(vdupq_n_u64(0), self.0)) }
    }
}

impl NativeWord {
    #[inline]
    fn low(self) -> u64 {
        // SAFETY: NEON is baseline on AArch64, and lane 0 exists.
        unsafe { vgetq_lane_u64::<0>(self.0) }
    }
}
