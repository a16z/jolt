use super::accumulator::F192Accumulator;
use super::{arithmetic, F64};
use crate::{CanonicalBytes, CanonicalEncoding, ExtField, Field, One, Ring, WithAccumulator, Zero};
#[cfg(feature = "allocative")]
use allocative::Allocative;
use jolt_utils::alloc::ZeroBytesValid;
use rand_core::RngCore;
use std::fmt::{Display, Formatter, Result as FmtResult};

/// `F64[y]/(y^3 + y + 1)`, with coefficients in ascending degree order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "allocative", derive(Allocative))]
pub struct F192([F64; 3]);

impl F192 {
    fn add_coefficients(self, rhs: Self) -> Self {
        Self(std::array::from_fn(|i| self.0[i] + rhs.0[i]))
    }
}

impl Display for F192 {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let [c0, c1, c2] = self.0;
        write!(
            f,
            "{:016x}{:016x}{:016x}",
            c2.to_raw(),
            c1.to_raw(),
            c0.to_raw()
        )
    }
}

crate::impl_ring_ops!(impl[] F192 {
    add(a, b): a.add_coefficients(b),
    sub(a, b): a.add_coefficients(b),
    mul(a, b): F192(arithmetic::multiply192(a.0.map(F64::to_raw), b.0.map(F64::to_raw)).map(F64::from_raw)),
    neg(a): a,
    zero: F192([F64::zero(); 3]),
    one: F192::lift_base(F64::one()),
});

impl Ring for F192 {
    #[inline]
    fn square(&self) -> Self {
        Self(arithmetic::square192(self.0.map(F64::to_raw)).map(F64::from_raw))
    }

    fn from_u64(v: u64) -> Self {
        Self::lift_base(F64::from_u64(v))
    }

    fn from_i64(v: i64) -> Self {
        Self::lift_base(F64::from_i64(v))
    }

    fn from_u128(v: u128) -> Self {
        Self::lift_base(F64::from_u128(v))
    }

    fn from_i128(v: i128) -> Self {
        Self::lift_base(F64::from_i128(v))
    }
}

// SAFETY: the stored polynomial coefficients are integers (or F64 integers),
// and the additive identity has every coefficient and bit equal to zero.
unsafe impl ZeroBytesValid for F192 {}

impl Field for F192 {
    zeroed_field_vec!();
    /// Inverts through the norm to `F64`: `adj = a^q * a^(q^2)` with
    /// `q = 2^64`, so `a * adj` lies in `F64` and `a^-1 = adj / (a * adj)`.
    fn inverse(&self) -> Option<Self> {
        let [a0, a1, a2] = self.0;
        let s0 = a0.square();
        let s1 = a1.square();
        let s2 = a2.square();
        let s12 = s1 + s2;
        let adj0 = s0 + s12 + a1 * a2;
        let adj1 = a0 * a1 + s2;
        let adj2 = a0 * a2 + s12;
        let norm = a0 * adj0 + a1 * adj2 + a2 * adj1;
        let inv_norm = norm.inverse()?;
        Some(Self([adj0 * inv_norm, adj1 * inv_norm, adj2 * inv_norm]))
    }

    fn random<R: RngCore>(rng: &mut R) -> Self {
        let mut bytes = [0; 24];
        rng.fill_bytes(&mut bytes);
        Self::from_bytes_le_reduced(&bytes)
    }
}

impl ExtField<F64> for F192 {
    const DEGREE: usize = 3;

    fn lift_base(x: F64) -> Self {
        Self([x, F64::zero(), F64::zero()])
    }

    fn mul_base(self, x: F64) -> Self {
        Self(self.0.map(|c| c * x))
    }

    fn from_base_fn<G: FnMut(usize) -> F64>(f: G) -> Self {
        Self(std::array::from_fn(f))
    }

    fn base_coefficient(&self, index: usize) -> F64 {
        self.0[index]
    }

    fn frobenius_pow(self, power: usize) -> Self {
        let mut result = self;
        for _ in 0..power % Self::DEGREE {
            let [c0, c1, c2] = result.0;
            result = Self([c0, c2, c1 + c2]);
        }
        result
    }
}

impl CanonicalBytes for F192 {
    const NUM_BYTES: usize = 24;

    fn to_bytes_le(&self, out: &mut [u8]) {
        assert_eq!(out.len(), Self::NUM_BYTES);
        for (coefficient, bytes) in self
            .0
            .iter()
            .zip(out.as_chunks_mut::<{ F64::NUM_BYTES }>().0)
        {
            coefficient.to_bytes_le(bytes);
        }
    }
}

impl CanonicalEncoding for F192 {
    const MODULUS_BITS: u32 = 193;
    /// The canonical encoding: a bijection onto the field.
    const CHALLENGE_SET_LIMBS: [u64; 4] = [0, 0, 0, 1];

    fn from_bytes_le_reduced(bytes: &[u8]) -> Self {
        let mut coefficients = [F64::zero(); 3];
        for (coefficient, bytes) in coefficients.iter_mut().zip(bytes.chunks(F64::NUM_BYTES)) {
            *coefficient = F64::from_bytes_le_reduced(bytes);
        }
        Self(coefficients)
    }

    fn from_bytes_le_checked(bytes: &[u8]) -> Option<Self> {
        (bytes.len() == Self::NUM_BYTES).then(|| Self::from_bytes_le_reduced(bytes))
    }

    fn to_u128_checked(&self) -> Option<u128> {
        let [c0, c1, c2] = self.0;
        if c1.is_zero() && c2.is_zero() {
            c0.to_u128_checked()
        } else {
            None
        }
    }

    fn from_u128_checked(v: u128) -> Option<Self> {
        F64::from_u128_checked(v).map(Self::lift_base)
    }

    fn from_u128_reduced(v: u128) -> Self {
        Self::lift_base(F64::from_u128_reduced(v))
    }

    fn num_bits(&self) -> u32 {
        self.0
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, c)| (!c.is_zero()).then(|| i as u32 * 64 + c.num_bits()))
            .unwrap_or(0)
    }
}

impl WithAccumulator for F192 {
    type SumAccumulator = Self::Accumulator;
    type Accumulator = F192Accumulator;
    type SmallScalarAccumulator = F192Accumulator;
    type SignedProductAccumulator = F192Accumulator;
}

crate::impl_serde_bytes!(impl[] F192, 24);
