//! BLS12-381 scalar and base fields with software arithmetic.

use crate::prime_field::mont::{
    FrSignedProductAccumulator as SignedProduct, FrSmallScalarAccumulator as SmallScalar,
    Precomputed, Scalar, WideAccumulator as Wide,
};
use crate::prime_field::{
    impl_ark_base_ring, impl_ark_scalar_ring, native_ark_arithmetic, wrap_ark_field,
};
use crate::{CanonicalBytes, CanonicalEncoding, Field, NaiveAccumulator, Ring, WithAccumulator};
use ark_bls12_381::{Fq as ArkFq, Fr as ArkFr, FrConfig};
use ark_ff::{
    small_element_montgomery_precomputation, BigInteger, PrimeField, UniformRand,
    PRECOMP_TABLE_SIZE,
};
use rand_core::RngCore;

pub type WideAccumulator = Wide<Fr>;
pub type FrSmallScalarAccumulator = SmallScalar<Fr>;
pub type FrSignedProductAccumulator = SignedProduct<Fr>;

wrap_ark_field!(
    /// BLS12-381 scalar field element (`#[repr(transparent)]` over `ark_bls12_381::Fr`).
    Fr,
    ArkFr,
    4,
    accumulators(WideAccumulator, FrSmallScalarAccumulator, FrSignedProductAccumulator)
);

wrap_ark_field!(
    /// BLS12-381 base field element (`#[repr(transparent)]` over `ark_bls12_381::Fq`).
    Fq,
    ArkFq,
    6,
    accumulators(NaiveAccumulator<Fq>, NaiveAccumulator<Fq>, NaiveAccumulator<Fq>)
);

impl Fr {
    /// The modulus as canonical little-endian limbs.
    pub const MODULUS_LIMBS: [u64; 4] = ArkFr::MODULUS.0;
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
native_ark_arithmetic!(Fr, ArkFr);
