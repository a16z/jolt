//! BN254 backend with optional field-inline arithmetic for the scalar field.

use crate::prime_field::mont::{
    FrSignedProductAccumulator as SignedProduct, FrSmallScalarAccumulator as SmallScalar,
    Precomputed, Scalar, WideAccumulator as Wide,
};
#[cfg(all(feature = "field-inline-guest-bn254", target_arch = "riscv64"))]
use crate::prime_field::InlineArith;
use crate::prime_field::{
    impl_ark_base_ring, impl_ark_scalar_ring, native_ark_arithmetic, wrap_ark_field,
};
use crate::{CanonicalBytes, CanonicalEncoding, Field, NaiveAccumulator, Ring, WithAccumulator};
use ark_bn254::{Fq as ArkFq, Fr as ArkFr, FrConfig};
use ark_ff::{
    small_element_montgomery_precomputation, BigInt, BigInteger, PrimeField, UniformRand,
    PRECOMP_TABLE_SIZE,
};
use rand_core::RngCore;

pub type WideAccumulator = Wide<Fr>;
pub type FrSmallScalarAccumulator = SmallScalar<Fr>;
pub type FrSignedProductAccumulator = SignedProduct<Fr>;

wrap_ark_field!(
    /// BN254 scalar field element (`#[repr(transparent)]` over `ark_bn254::Fr`).
    Fr,
    ArkFr,
    4,
    accumulators(WideAccumulator, FrSmallScalarAccumulator, FrSignedProductAccumulator)
);

wrap_ark_field!(
    /// BN254 base field element (`#[repr(transparent)]` over `ark_bn254::Fq`).
    Fq,
    ArkFq,
    4,
    accumulators(NaiveAccumulator<Fq>, NaiveAccumulator<Fq>, NaiveAccumulator<Fq>)
);

impl Fr {
    /// The modulus as canonical little-endian limbs.
    pub const MODULUS_LIMBS: [u64; 4] = ArkFr::MODULUS.0;
    /// Montgomery R² mod p in little-endian limbs, with R = 2^256.
    pub const R2_LIMBS: [u64; 4] = ArkFr::R2.0;
    /// −p⁻¹ mod 2^64 for Montgomery reduction.
    pub const INV: u64 = ArkFr::INV;

    /// Inverse of [`Self::inner_limbs`]. Rejects Montgomery residues ≥ p.
    #[inline(always)]
    pub fn from_montgomery_limbs(limbs: [u64; 4]) -> Option<Self> {
        let raw = BigInt(limbs);
        (raw < ArkFr::MODULUS).then(|| Self(ArkFr::new_unchecked(raw)))
    }
}

impl Precomputed for FrConfig {
    const SMALL: &'static [ArkFr; PRECOMP_TABLE_SIZE] = {
        static TABLE: [ArkFr; PRECOMP_TABLE_SIZE] = small_element_montgomery_precomputation();
        &TABLE
    };
}

impl Scalar for Fr {
    type Config = FrConfig;
}

impl_ark_scalar_ring!(Fr);
impl_ark_base_ring!(Fq, ArkFq);

native_ark_arithmetic!(Fq, ArkFq);
#[cfg(not(all(feature = "field-inline-guest-bn254", target_arch = "riscv64")))]
native_ark_arithmetic!(Fr, ArkFr);

/// The guest field path: raw Montgomery limbs in, checked Montgomery limbs out
/// (see `crate::field_inline` for the representation argument).
#[cfg(any(
    test,
    all(feature = "field-inline-guest-bn254", target_arch = "riscv64")
))]
impl Fr {
    #[inline(always)]
    fn from_inline_limbs(limbs: [u64; 4]) -> Self {
        use jolt_platform::UnwrapOrSpoilProof;

        // Montgomery storage is also canonical: allowing f + p breaks limb
        // operations. The advice rows fix the result only modulo p, so the
        // limbs of p also encode zero. A panic would give a dishonest prover a
        // valid proof of a panicking guest; spoil the proof instead.
        Self::from_montgomery_limbs(limbs).unwrap_or_spoil_proof()
    }
}

#[cfg(all(feature = "field-inline-guest-bn254", target_arch = "riscv64"))]
impl InlineArith for Fr {
    fn add(a: Self, b: Self) -> Self {
        Fr::from_inline_limbs(crate::field_inline::add(&a.inner_limbs(), &b.inner_limbs()))
    }
    fn sub(a: Self, b: Self) -> Self {
        Fr::from_inline_limbs(crate::field_inline::sub(&a.inner_limbs(), &b.inner_limbs()))
    }
    fn mul(a: Self, b: Self) -> Self {
        Fr::from_inline_limbs(crate::field_inline::mul(
            &a.inner_limbs(),
            &b.inner_limbs(),
            true,
        ))
    }
    fn neg(a: Self) -> Self {
        Fr::from_inline_limbs(crate::field_inline::neg(&a.inner_limbs()))
    }
    fn inverse(a: Self) -> Option<Self> {
        if a.inner_limbs() == [0; 4] {
            return None;
        }
        Some(Fr::from_inline_limbs(crate::field_inline::inv(
            &a.inner_limbs(),
            true,
        )))
    }
}

#[cfg(test)]
mod inline_readout_tests {
    use super::*;

    #[test]
    fn inline_readout_accepts_canonical_boundaries() {
        assert_eq!(Fr::from_inline_limbs([0; 4]).inner_limbs(), [0; 4]);
        let mut largest = ArkFr::MODULUS.0;
        largest[0] -= 1;
        assert_eq!(Fr::from_inline_limbs(largest).inner_limbs(), largest);
    }

    #[test]
    #[should_panic(expected = "proof spoiled")]
    fn inline_readout_spoils_modulus_as_zero() {
        let _ = Fr::from_inline_limbs(ArkFr::MODULUS.0);
    }
}
