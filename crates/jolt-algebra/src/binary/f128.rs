use super::accumulator::F128Accumulator;
use super::reduction::MODULUS128;
use super::{arithmetic, inverse};
use crate::{CanonicalBytes, CanonicalEncoding, Field, Ring, WithAccumulator};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_utils::alloc::ZeroBytesValid;
use rand_core::RngCore;
use std::fmt::{Display, Formatter, Result as FmtResult};
#[cfg(feature = "binary-mul-count")]
use std::sync::atomic::{AtomicU64, Ordering};

/// `F_2[x]/(x^128 + x^7 + x^2 + x + 1)`, with bit i the coefficient of x^i.
///
/// With `f128-external-mul`, `Mul` and `MulAssign` call a symbol supplied by
/// the guest. Define `#[unsafe(no_mangle)] pub extern "Rust" fn
/// __jolt_f128_mul(a: u128, b: u128) -> u128` exactly once in the linked
/// program. The function takes and returns raw coefficients in the layout
/// of [`F128::from_raw`] and must compute the reduced product. It can use
/// hardware or inline instructions. The specialized square, word and
/// accumulator operations still use the built-in kernels.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct F128(u128);

#[cfg(feature = "f128-external-mul")]
unsafe extern "Rust" {
    fn __jolt_f128_mul(a: u128, b: u128) -> u128;
}

#[cfg(feature = "binary-mul-count")]
static PRODUCTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cfg(feature = "binary-mul-count")]
static ADDITIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl F128 {
    /// Borrows the polynomial coefficients of each element as one native word.
    pub fn as_raw_slice(elements: &[Self]) -> &[u128] {
        // SAFETY: F128 is transparent over u128, with the same layout and lifetime.
        unsafe { std::slice::from_raw_parts(elements.as_ptr().cast(), elements.len()) }
    }

    /// Process-wide product totals without resetting active measurement spans.
    #[cfg(feature = "binary-mul-count")]
    pub fn multiplication_counts() -> [u64; 4] {
        PRODUCTS
            .each_ref()
            .map(|count| count.load(Ordering::Relaxed))
    }

    /// Drains process-wide counts of field products, accumulator products,
    /// word products and accumulator word products, in that order.
    /// Measurements must exclude concurrent proofs.
    #[cfg(feature = "binary-mul-count")]
    pub fn take_multiplication_counts() -> [u64; 4] {
        PRODUCTS
            .each_ref()
            .map(|count| count.swap(0, Ordering::Relaxed))
    }

    #[cfg(feature = "binary-mul-count")]
    #[inline]
    pub(crate) fn count_product(kind: usize) {
        let _ = PRODUCTS[kind].fetch_add(1, Ordering::Relaxed);
    }

    /// Drains process-wide counts of reduced additions (`+`, `-`, `Sum`)
    /// and accumulator merges (`Accumulator::add`, `merge`).
    /// The addition inside `fmadd` and `fmadd_word` is not counted here; the
    /// accumulator product counts already count those calls one for one.
    /// Measurements must exclude concurrent proofs.
    #[cfg(feature = "binary-mul-count")]
    pub fn take_addition_counts() -> [u64; 2] {
        ADDITIONS
            .each_ref()
            .map(|count| count.swap(0, Ordering::Relaxed))
    }

    #[cfg(feature = "binary-mul-count")]
    #[inline]
    pub(crate) fn count_addition(kind: usize) {
        let _ = ADDITIONS[kind].fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    fn multiply_coefficients(self, other: Self) -> Self {
        #[cfg(feature = "binary-mul-count")]
        Self::count_product(0);
        #[cfg(feature = "f128-external-mul")]
        {
            // SAFETY: the guest supplies the documented Rust ABI symbol. Every
            // u128 is a valid coefficient vector for both arguments and result.
            Self(unsafe { __jolt_f128_mul(self.0, other.0) })
        }
        #[cfg(not(feature = "f128-external-mul"))]
        Self(arithmetic::multiply128(self.0, other.0))
    }

    /// Embeds polynomial coefficients, distinct from the integer ring map.
    pub const fn from_raw(value: u128) -> Self {
        Self(value)
    }

    /// Returns the polynomial coefficient vector in low-bit-first order.
    pub const fn to_raw(self) -> u128 {
        self.0
    }

    /// Multiplies by the polynomial `x`, represented by `from_raw(2)`.
    /// This is distinct from the integer ring map, which retains only parity.
    #[inline]
    pub const fn mul_x(self) -> Self {
        Self((self.0 << 1) ^ if self.0 >> 127 != 0 { MODULUS128 } else { 0 })
    }

    /// Multiplies by the degree-below-64 polynomial whose coefficients are
    /// the bits of `word`, rather than the parity scalar of `Ring::mul_u64`.
    /// The carry-less backends compute the two limb products together where
    /// vector width permits, then fold the degree-below-64 overflow once.
    #[inline]
    pub fn mul_word(self, word: u64) -> Self {
        #[cfg(feature = "binary-mul-count")]
        Self::count_product(2);
        Self(arithmetic::multiply128_word(self.0, word))
    }

    fn add_coefficients(self, rhs: Self) -> Self {
        #[cfg(feature = "binary-mul-count")]
        Self::count_addition(0);
        Self(arithmetic::add128(self.0, rhs.0))
    }
}

impl Display for F128 {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        write!(f, "{:x}", self.0)
    }
}

crate::impl_ring_ops!(impl[] F128 {
    add(a, b): a.add_coefficients(b),
    sub(a, b): a.add_coefficients(b),
    mul(a, b): a.multiply_coefficients(b),
    neg(a): a,
    zero: F128(0),
    one: F128(1),
});

impl Ring for F128 {
    #[inline]
    fn square(&self) -> Self {
        Self(arithmetic::square128(self.0))
    }

    fn from_u64(v: u64) -> Self {
        Self((v & 1) as u128)
    }

    fn from_i64(v: i64) -> Self {
        Self::from_u64(v as u64)
    }

    fn from_u128(v: u128) -> Self {
        Self::from_u64(v as u64)
    }

    fn from_i128(v: i128) -> Self {
        Self::from_u64(v as u64)
    }
}

// SAFETY: the stored polynomial coefficients are integers (or F64 integers),
// and the additive identity has every coefficient and bit equal to zero.
unsafe impl ZeroBytesValid for F128 {}

impl Field for F128 {
    zeroed_field_vec!();
    fn inverse(&self) -> Option<Self> {
        inverse(*self)
    }

    fn random<R: RngCore>(rng: &mut R) -> Self {
        let mut bytes = [0; 16];
        rng.fill_bytes(&mut bytes);
        Self(u128::from_le_bytes(bytes))
    }
}

impl CanonicalBytes for F128 {
    const NUM_BYTES: usize = 16;

    fn to_bytes_le(&self, out: &mut [u8]) {
        out.copy_from_slice(&self.0.to_le_bytes());
    }
}

impl CanonicalEncoding for F128 {
    const MODULUS_BITS: u32 = 129;
    /// The canonical encoding: a bijection onto the field.
    const CHALLENGE_SET_LIMBS: [u64; 4] = [0, 0, 1, 0];

    fn from_bytes_le_reduced(bytes: &[u8]) -> Self {
        let mut word = [0; 16];
        for (dest, src) in word.iter_mut().zip(bytes) {
            *dest = *src;
        }
        Self(u128::from_le_bytes(word))
    }

    fn from_bytes_le_checked(bytes: &[u8]) -> Option<Self> {
        Some(Self(u128::from_le_bytes(bytes.try_into().ok()?)))
    }

    fn to_u128_checked(&self) -> Option<u128> {
        Some(self.0)
    }

    fn from_u128_checked(v: u128) -> Option<Self> {
        Some(Self(v))
    }

    fn from_u128_reduced(v: u128) -> Self {
        Self(v)
    }

    fn num_bits(&self) -> u32 {
        self.0.bit_width()
    }
}

impl WithAccumulator for F128 {
    type SumAccumulator = Self::Accumulator;
    type Accumulator = F128Accumulator;
    type SmallScalarAccumulator = F128Accumulator;
    type SignedProductAccumulator = F128Accumulator;
}

crate::impl_serde_bytes!(impl[] F128, 16);
