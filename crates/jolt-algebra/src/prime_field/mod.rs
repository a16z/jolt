use ark_ff::{BigInt, PrimeField};

pub(super) mod mont;

pub(super) const fn challenge_set_limbs<const N: usize>(modulus: [u64; N]) -> [u64; 4] {
    let mut i = 4;
    while i < N {
        if modulus[i] != 0 {
            return [u64::MAX; 4];
        }
        i += 1;
    }
    [modulus[0], modulus[1], modulus[2], modulus[3]]
}

/// Folds 31-byte little-endian chunks in base 2^248. Each chunk is below
/// the modulus and converts to Montgomery form in one multiplication.
pub(super) fn reduce_le_bytes<F: PrimeField<BigInt = BigInt<N>>, const N: usize>(
    bytes: &[u8],
) -> F {
    const CHUNK_BYTES: usize = 31;
    let mut shift_limbs = [0; N];
    shift_limbs[3] = 1 << (8 * CHUNK_BYTES - 192);
    let shift = F::from(BigInt(shift_limbs));
    let chunk_to_field = |chunk: &[u8]| {
        let mut limbs = [0u64; N];
        for (i, &byte) in chunk.iter().enumerate() {
            limbs[i / 8] |= u64::from(byte) << (8 * (i % 8));
        }
        F::from(BigInt(limbs))
    };
    let mut chunks = bytes.chunks(CHUNK_BYTES).rev();
    let top = chunks.next().map_or_else(F::zero, chunk_to_field);
    chunks.fold(top, |acc, chunk| acc * shift + chunk_to_field(chunk))
}

macro_rules! from_primitives {
    ($ty:ident: $via:ident[$($prim:ty),*]) => {
        $(impl From<$prim> for $ty {
            #[inline(always)]
            fn from(v: $prim) -> Self {
                <$ty as Ring>::$via(v as _)
            }
        })*
    };
}

macro_rules! serde_ark_field {
    ($ty:ident, 4) => {
        $crate::impl_serde_bytes!(impl[] $ty, 32);
    };
    ($ty:ident, 6) => {
        impl serde::Serialize for $ty {
            fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeTuple;

                let mut bytes = [0; <Self as CanonicalBytes>::NUM_BYTES];
                self.to_bytes_le(&mut bytes);
                let mut tuple = serializer.serialize_tuple(bytes.len())?;
                for byte in bytes {
                    tuple.serialize_element(&byte)?;
                }
                tuple.end()
            }
        }

        impl<'de> serde::Deserialize<'de> for $ty {
            fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
                use serde::de::{Error, SeqAccess, Visitor};

                struct FieldVisitor;
                impl<'de> Visitor<'de> for FieldVisitor {
                    type Value = $ty;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        write!(f, "{} canonical bytes", <$ty as CanonicalBytes>::NUM_BYTES)
                    }

                    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<$ty, A::Error> {
                        let mut bytes = [0; <$ty as CanonicalBytes>::NUM_BYTES];
                        for (i, byte) in bytes.iter_mut().enumerate() {
                            *byte = seq.next_element()?.ok_or_else(|| A::Error::invalid_length(i, &self))?;
                        }
                        <$ty>::from_bytes_le_checked(&bytes)
                            .ok_or_else(|| A::Error::custom("non-canonical field element encoding"))
                    }
                }

                deserializer.deserialize_tuple(<Self as CanonicalBytes>::NUM_BYTES, FieldVisitor)
            }
        }
    };
}

macro_rules! wrap_ark_field {
    ($(#[$doc:meta])* $ty:ident, $inner:ty, $limbs:tt, accumulators($accum:ty, $small_accum:ty, $signed_accum:ty)) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
        #[repr(transparent)]
        pub struct $ty(pub(crate) $inner);

        impl $ty {
            /// Access the internal Montgomery-form limbs.
            #[inline(always)]
            pub fn inner_limbs(self) -> [u64; $limbs] {
                (self.0).0 .0
            }
        }

        impl From<$inner> for $ty {
            #[inline(always)]
            fn from(inner: $inner) -> Self {
                $ty(inner)
            }
        }

        impl From<$ty> for $inner {
            #[inline(always)]
            fn from(wrapper: $ty) -> Self {
                wrapper.0
            }
        }

        $crate::prime_field::from_primitives!($ty: from_u128[bool, u8, u16, u32, u64, u128]);
        $crate::prime_field::from_primitives!($ty: from_i128[i8, i16, i32, i64, i128]);

        impl std::fmt::Debug for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Debug::fmt(&self.0, f)
            }
        }

        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                std::fmt::Display::fmt(&self.0, f)
            }
        }

        $crate::impl_ring_ops!(impl[] $ty {
            add(a, b): <$ty as $crate::prime_field::InlineArith>::add(a, b),
            sub(a, b): <$ty as $crate::prime_field::InlineArith>::sub(a, b),
            mul(a, b): <$ty as $crate::prime_field::InlineArith>::mul(a, b),
            neg(a): <$ty as $crate::prime_field::InlineArith>::neg(a),
            zero: $ty(<$inner as ::num_traits::Zero>::zero()),
            one: $ty(<$inner as ::num_traits::One>::one()),
        });

        impl std::ops::Div for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: Self) -> Self {
                $ty(self.0 / rhs.0)
            }
        }

        impl<'a> std::ops::Div<&'a $ty> for $ty {
            type Output = Self;
            #[inline]
            fn div(self, rhs: &'a $ty) -> Self {
                $ty(self.0 / rhs.0)
            }
        }

        // SAFETY: the transparent arkworks Montgomery representation stores
        // zero as all-zero limbs, with only a zero-sized PhantomData marker.
        unsafe impl jolt_utils::alloc::ZeroBytesValid for $ty {}

        impl Field for $ty {
            zeroed_field_vec!();
            #[inline]
            fn inverse(&self) -> Option<Self> {
                <$ty as $crate::prime_field::InlineArith>::inverse(*self)
            }

            #[inline]
            fn random<R: RngCore>(rng: &mut R) -> Self {
                $ty(<$inner as UniformRand>::rand(rng))
            }
        }

        impl CanonicalBytes for $ty {
            const NUM_BYTES: usize = 8 * $limbs;

            #[inline]
            fn to_bytes_le(&self, out: &mut [u8]) {
                assert_eq!(out.len(), <Self as CanonicalBytes>::NUM_BYTES);
                use ark_serialize::CanonicalSerialize;
                self.0
                    .serialize_compressed(out)
                    .expect("field element serializes to its canonical width");
            }
        }

        impl CanonicalEncoding for $ty {
            const MODULUS_BITS: u32 = <$inner as PrimeField>::MODULUS_BIT_SIZE;
            const CHALLENGE_SET_LIMBS: [u64; 4] =
                $crate::prime_field::challenge_set_limbs(<$inner as PrimeField>::MODULUS.0);

            #[inline]
            fn from_bytes_le_reduced(bytes: &[u8]) -> Self {
                $ty($crate::prime_field::reduce_le_bytes(bytes))
            }

            #[inline]
            fn from_bytes_le_checked(bytes: &[u8]) -> Option<Self> {
                use ark_serialize::CanonicalDeserialize;
                if bytes.len() != <Self as CanonicalBytes>::NUM_BYTES {
                    return None;
                }
                <$inner>::deserialize_compressed(bytes).ok().map($ty)
            }

            #[inline]
            fn to_u128_checked(&self) -> Option<u128> {
                let bigint = self.0.into_bigint();
                let limbs: &[u64] = bigint.as_ref();
                limbs[2..].iter().all(|&limb| limb == 0)
                    .then(|| ((limbs[1] as u128) << 64) | limbs[0] as u128)
            }

            #[inline]
            fn from_u128_checked(v: u128) -> Option<Self> {
                Some(<$ty as Ring>::from_u128(v))
            }

            #[inline]
            fn from_u128_reduced(v: u128) -> Self {
                <$ty as Ring>::from_u128(v)
            }

            #[inline]
            fn num_bits(&self) -> u32 {
                self.0.into_bigint().num_bits()
            }
        }

        $crate::prime_field::serde_ark_field!($ty, $limbs);

        impl ark_serialize::CanonicalSerialize for $ty {
            fn serialize_with_mode<W: ark_serialize::Write>(
                &self,
                writer: W,
                compress: ark_serialize::Compress,
            ) -> Result<(), ark_serialize::SerializationError> {
                self.0.serialize_with_mode(writer, compress)
            }

            fn serialized_size(&self, compress: ark_serialize::Compress) -> usize {
                self.0.serialized_size(compress)
            }
        }

        impl ark_serialize::Valid for $ty {
            fn check(&self) -> Result<(), ark_serialize::SerializationError> {
                self.0.check()
            }
        }

        impl ark_serialize::CanonicalDeserialize for $ty {
            fn deserialize_with_mode<R: ark_serialize::Read>(
                reader: R,
                compress: ark_serialize::Compress,
                validate: ark_serialize::Validate,
            ) -> Result<Self, ark_serialize::SerializationError> {
                <$inner>::deserialize_with_mode(reader, compress, validate).map($ty)
            }
        }

        impl UniformRand for $ty {
            fn rand<R: RngCore + ?Sized>(rng: &mut R) -> Self {
                $ty(<$inner as UniformRand>::rand(rng))
            }
        }

        #[cfg(feature = "allocative")]
        impl allocative::Allocative for $ty {
            fn visit<'a, 'b: 'a>(&self, visitor: &'a mut allocative::Visitor<'b>) {
                visitor.visit_simple_sized::<Self>();
            }
        }

        impl WithAccumulator for $ty {
            type SumAccumulator = Self::Accumulator;
            type Accumulator = $accum;
            type SmallScalarAccumulator = $small_accum;
            type SignedProductAccumulator = $signed_accum;
        }
    };
}

pub trait InlineArith: Sized {
    fn add(a: Self, b: Self) -> Self;
    fn sub(a: Self, b: Self) -> Self;
    fn mul(a: Self, b: Self) -> Self;
    fn neg(a: Self) -> Self;
    fn inverse(a: Self) -> Option<Self>;
}

macro_rules! impl_ark_scalar_ring {
    ($ty:ident) => {
        impl Ring for $ty {
            #[inline]
            fn from_u64(v: u64) -> Self {
                $ty($crate::prime_field::mont::from_u64(v))
            }

            #[inline]
            fn from_i64(v: i64) -> Self {
                if v < 0 {
                    -$ty($crate::prime_field::mont::from_u64(v.unsigned_abs()))
                } else {
                    $ty($crate::prime_field::mont::from_u64(v as u64))
                }
            }

            #[inline]
            fn from_u128(v: u128) -> Self {
                $ty($crate::prime_field::mont::from_u128(v))
            }

            #[inline]
            fn from_i128(v: i128) -> Self {
                if v < 0 {
                    -$ty($crate::prime_field::mont::from_u128(v.unsigned_abs()))
                } else {
                    $ty($crate::prime_field::mont::from_u128(v as u128))
                }
            }

            #[inline]
            fn square(&self) -> Self {
                $ty(ark_ff::Field::square(&self.0))
            }

            #[inline]
            fn mul_u64(&self, n: u64) -> Self {
                $ty($crate::prime_field::mont::mul_u64(self.0, n))
            }

            #[inline(always)]
            fn mul_i64(&self, n: i64) -> Self {
                let res = self.mul_u64(n.unsigned_abs());
                if n < 0 {
                    -res
                } else {
                    res
                }
            }

            #[inline(always)]
            fn mul_u128(&self, n: u128) -> Self {
                $ty($crate::prime_field::mont::mul_u128(self.0, n))
            }

            #[inline]
            fn mul_i128(&self, n: i128) -> Self {
                let res = self.mul_u128(n.unsigned_abs());
                if n < 0 {
                    -res
                } else {
                    res
                }
            }
        }
    };
}

macro_rules! impl_ark_base_ring {
    ($ty:ident, $inner:ty) => {
        impl Ring for $ty {
            #[inline]
            fn from_u64(v: u64) -> Self {
                $ty(<$inner>::from(v))
            }

            #[inline]
            fn from_i64(v: i64) -> Self {
                if v < 0 {
                    -Self::from_u64(v.unsigned_abs())
                } else {
                    Self::from_u64(v as u64)
                }
            }

            #[inline]
            fn from_u128(v: u128) -> Self {
                $ty(<$inner>::from(v))
            }

            #[inline]
            fn from_i128(v: i128) -> Self {
                if v < 0 {
                    -Self::from_u128(v.unsigned_abs())
                } else {
                    Self::from_u128(v as u128)
                }
            }

            #[inline]
            fn square(&self) -> Self {
                $ty(ark_ff::Field::square(&self.0))
            }
        }
    };
}

macro_rules! native_ark_arithmetic {
    ($ty:ident, $inner:ty) => {
        impl $crate::prime_field::InlineArith for $ty {
            #[inline(always)]
            fn add(a: Self, b: Self) -> Self {
                $ty(a.0 + b.0)
            }
            #[inline(always)]
            fn sub(a: Self, b: Self) -> Self {
                $ty(a.0 - b.0)
            }
            #[inline(always)]
            fn mul(a: Self, b: Self) -> Self {
                $ty(a.0 * b.0)
            }
            #[inline(always)]
            fn neg(a: Self) -> Self {
                $ty(-a.0)
            }
            #[inline(always)]
            fn inverse(a: Self) -> Option<Self> {
                <$inner as ark_ff::Field>::inverse(&a.0).map($ty)
            }
        }
    };
}

pub(super) use {
    from_primitives, impl_ark_base_ring, impl_ark_scalar_ring, native_ark_arithmetic,
    serde_ark_field, wrap_ark_field,
};
