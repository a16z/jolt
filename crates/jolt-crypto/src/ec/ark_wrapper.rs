//! Curve-neutral wrappers and scalar conversion shared by arkworks curve backends.

use ark_ec::CurveGroup;
#[cfg(debug_assertions)]
use ark_ff::BigInteger;
use ark_ff::PrimeField;
use jolt_field::JoltField;

#[cfg(debug_assertions)]
fn le_bytes_lt(lhs: &[u8], rhs: &[u8]) -> bool {
    let max_len = lhs.len().max(rhs.len());
    for i in (0..max_len).rev() {
        let a = lhs.get(i).copied().unwrap_or(0);
        let b = rhs.get(i).copied().unwrap_or(0);
        if a != b {
            return a < b;
        }
    }
    false
}

/// Converts a generic `JoltField` element to an arkworks `PrimeField` scalar
/// via little-endian canonical bytes.
///
/// WARNING: in release builds, values `>= ArkFr::MODULUS` are silently reduced
/// mod r (`from_le_bytes_mod_order`). Callers must pass scalars from a field
/// with modulus `<= ArkFr::MODULUS` (in practice the curve's own scalar field).
/// A release-mode range check is deliberately omitted because this sits in
/// per-element MSM/scalar-mul loops and the scalar type is fixed at compile
/// time by internal callers, not untrusted input.
///
/// In debug builds, asserts that the source value fits in `ArkFr::MODULUS`.
#[inline]
pub(crate) fn field_to_ark_fr<F: JoltField, ArkFr: PrimeField>(f: &F) -> ArkFr {
    let mut stack = [0u8; 64];
    let mut heap;
    let bytes: &mut [u8] = if F::NUM_BYTES <= stack.len() {
        #[expect(
            clippy::indexing_slicing,
            reason = "checked F::NUM_BYTES <= stack.len() above"
        )]
        &mut stack[..F::NUM_BYTES]
    } else {
        heap = vec![0u8; F::NUM_BYTES];
        &mut heap
    };
    f.to_bytes_le(bytes);
    #[cfg(debug_assertions)]
    {
        let modulus = ArkFr::MODULUS.to_bytes_le();
        debug_assert!(
            le_bytes_lt(bytes, &modulus),
            "field_to_ark_fr: source value >= target Fr modulus (silent reduction)",
        );
    }
    ArkFr::from_le_bytes_mod_order(bytes)
}

/// Single-point scalar multiplication through arkworks' `Projective * Fr`.
#[inline]
pub(crate) fn ark_scalar_mul<P: CurveGroup>(point: &P, scalar: P::ScalarField) -> P {
    *point * scalar
}

/// Generates a `#[repr(transparent)]` wrapper over an arkworks projective curve type,
/// with all operator impls, `CanonicalSerialize`/`CanonicalDeserialize`/`Valid`, serde,
/// `Encoding`, `JoltGroup`, compile-time size assertions, and a safe `into_inner` accessor.
///
/// `check_on_curve` adds an explicit `is_on_curve()` check to every decode path
/// and to `Valid::check`, for curves whose arkworks decoder skips the curve
/// equation. `scalar_mul` is a `fn(&$projective, $ark_fr) -> $projective`.
///
/// Paths are fully qualified so the macro does not inject `use` items into the caller's
/// module scope.
macro_rules! impl_jolt_group_wrapper {
    (
        $wrapper:ident,
        $projective:ty,
        $affine:ty,
        $ark_fr:ty,
        check_on_curve = $check_on_curve:literal,
        scalar_mul = $scalar_mul:path,
        $doc:literal
    ) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Default, Eq, PartialEq)]
        #[repr(transparent)]
        pub struct $wrapper(pub(crate) $projective);

        // SAFETY: $wrapper is #[repr(transparent)] over $projective.
        // Unsafe pointer casts in batch_addition, glv, msm, and multi_pairing rely on this.
        const _: () =
            assert!(::std::mem::size_of::<$wrapper>() == ::std::mem::size_of::<$projective>());

        impl $wrapper {
            const CHECK_ON_CURVE: bool = $check_on_curve;

            #[inline(always)]
            pub fn into_inner(self) -> $projective {
                self.0
            }

            #[inline(always)]
            pub(crate) fn as_inner_slice(slice: &[Self]) -> &[$projective] {
                // SAFETY: $wrapper is #[repr(transparent)] over $projective
                // (size equality asserted at compile time above), so a slice of
                // wrappers has the identical layout as a slice of inner values.
                unsafe {
                    ::std::slice::from_raw_parts(slice.as_ptr().cast::<$projective>(), slice.len())
                }
            }

            #[inline(always)]
            pub(crate) fn as_inner_slice_mut(slice: &mut [Self]) -> &mut [$projective] {
                // SAFETY: same repr(transparent) layout guarantee as `as_inner_slice`;
                // the exclusive borrow is carried through unchanged.
                unsafe {
                    ::std::slice::from_raw_parts_mut(
                        slice.as_mut_ptr().cast::<$projective>(),
                        slice.len(),
                    )
                }
            }
        }

        impl ::std::fmt::Debug for $wrapper {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                let affine = <$projective as ::ark_ec::CurveGroup>::into_affine(self.0);
                f.debug_tuple(stringify!($wrapper)).field(&affine).finish()
            }
        }

        // WARNING: wrapping performs no on-curve or subgroup validation — the
        // caller must supply a valid prime-order-subgroup point (relevant for
        // curves with non-trivial cofactors). Untrusted bytes must enter through
        // serde `Deserialize` or `CanonicalDeserialize` with `Validate::Yes`.
        impl From<$projective> for $wrapper {
            #[inline(always)]
            fn from(inner: $projective) -> Self {
                Self(inner)
            }
        }

        impl From<$wrapper> for $projective {
            #[inline(always)]
            fn from(w: $wrapper) -> Self {
                w.0
            }
        }

        impl ::std::ops::Add for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: Self) -> Self {
                Self(self.0 + rhs.0)
            }
        }

        impl<'a> ::std::ops::Add<&'a $wrapper> for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn add(self, rhs: &'a $wrapper) -> Self {
                Self(self.0 + rhs.0)
            }
        }

        impl ::std::ops::Sub for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: Self) -> Self {
                Self(self.0 - rhs.0)
            }
        }

        impl<'a> ::std::ops::Sub<&'a $wrapper> for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn sub(self, rhs: &'a $wrapper) -> Self {
                Self(self.0 - rhs.0)
            }
        }

        impl ::std::ops::Neg for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn neg(self) -> Self {
                Self(-self.0)
            }
        }

        impl ::std::ops::AddAssign for $wrapper {
            #[inline(always)]
            fn add_assign(&mut self, rhs: Self) {
                self.0 += rhs.0;
            }
        }

        impl ::std::ops::SubAssign for $wrapper {
            #[inline(always)]
            fn sub_assign(&mut self, rhs: Self) {
                self.0 -= rhs.0;
            }
        }

        impl ::ark_serialize::CanonicalSerialize for $wrapper {
            fn serialize_with_mode<W: ::ark_serialize::Write>(
                &self,
                writer: W,
                compress: ::ark_serialize::Compress,
            ) -> Result<(), ::ark_serialize::SerializationError> {
                self.0.serialize_with_mode(writer, compress)
            }

            fn serialized_size(&self, compress: ::ark_serialize::Compress) -> usize {
                self.0.serialized_size(compress)
            }
        }

        impl ::ark_serialize::Valid for $wrapper {
            fn check(&self) -> Result<(), ::ark_serialize::SerializationError> {
                let affine = <$projective as ::ark_ec::CurveGroup>::into_affine(self.0);
                if Self::CHECK_ON_CURVE && !affine.is_on_curve() {
                    return Err(::ark_serialize::SerializationError::InvalidData);
                }
                <$affine as ::ark_serialize::Valid>::check(&affine)
            }
        }

        impl ::ark_serialize::CanonicalDeserialize for $wrapper {
            fn deserialize_with_mode<R: ::ark_serialize::Read>(
                reader: R,
                compress: ::ark_serialize::Compress,
                validate: ::ark_serialize::Validate,
            ) -> Result<Self, ::ark_serialize::SerializationError> {
                let affine =
                    <$affine as ::ark_serialize::CanonicalDeserialize>::deserialize_with_mode(
                        reader, compress, validate,
                    )?;
                // In the a16z arkworks fork, `ark-bls12-381`'s uncompressed G1/G2
                // decoders (`curves/bls12_381/src/curves/util.rs`
                // `read_g1_uncompressed` / `read_g2_uncompressed`, called from
                // `g1.rs`/`g2.rs` `deserialize_with_mode`) build the affine point
                // with `new_unchecked` and then only run
                // `is_in_correct_subgroup_assuming_on_curve`, skipping the curve
                // equation even under `Validate::Yes`. Curves with
                // `CHECK_ON_CURVE` therefore check it here under every `Validate`
                // mode, so no decode path (serde included) yields an off-curve point.
                if Self::CHECK_ON_CURVE && !affine.is_on_curve() {
                    return Err(::ark_serialize::SerializationError::InvalidData);
                }
                Ok(Self(affine.into()))
            }
        }

        impl ::serde::Serialize for $wrapper {
            fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.compressed_size());
                self.0
                    .serialize_compressed(&mut buf)
                    .map_err(::serde::ser::Error::custom)?;
                serializer.serialize_bytes(&buf)
            }
        }

        impl<'de> ::serde::Deserialize<'de> for $wrapper {
            fn deserialize<D: ::serde::Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Self, D::Error> {
                use ::ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
                let buf = <Vec<u8>>::deserialize(deserializer)?;
                // Exact-size gate (as for GT): `deserialize_compressed` stops
                // after one point and would silently accept trailing bytes,
                // giving one group element many wire encodings.
                let expected_len = <$projective>::default().compressed_size();
                if buf.len() != expected_len {
                    return Err(::serde::de::Error::custom(format!(
                        "{} encoding must be exactly {expected_len} bytes, got {}",
                        stringify!($wrapper),
                        buf.len()
                    )));
                }
                <Self as CanonicalDeserialize>::deserialize_compressed(&buf[..])
                    .map_err(::serde::de::Error::custom)
            }
        }

        /// The compressed serialization: fixed-width.
        impl ::jolt_transcript::Encoding for $wrapper {
            fn encode(&self) -> impl AsRef<[u8]> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.compressed_size());
                self.0
                    .serialize_compressed(&mut buf)
                    .expect(concat!(stringify!($wrapper), " serialization cannot fail"));
                buf
            }
        }

        impl $crate::JoltGroup for $wrapper {
            #[inline(always)]
            fn identity() -> Self {
                Self(<$projective as ::ark_ff::Zero>::zero())
            }

            #[inline(always)]
            fn is_identity(&self) -> bool {
                <$projective as ::ark_ff::Zero>::is_zero(&self.0)
            }

            #[inline(always)]
            fn double(&self) -> Self {
                Self(<$projective as ::ark_ec::AdditiveGroup>::double(&self.0))
            }

            #[inline]
            fn scalar_mul<F: ::jolt_field::JoltField>(&self, scalar: &F) -> Self {
                Self($scalar_mul(
                    &self.0,
                    $crate::ec::ark_wrapper::field_to_ark_fr::<F, $ark_fr>(scalar),
                ))
            }

            #[inline]
            fn msm<F: ::jolt_field::JoltField>(bases: &[Self], scalars: &[F]) -> Self {
                use ::ark_ec::{CurveGroup, VariableBaseMSM};
                use ::ark_ff::{One, PrimeField};
                // Arkworks' msm_bigint silently truncates to the shorter slice,
                // producing a wrong group element instead of failing.
                assert_eq!(
                    bases.len(),
                    scalars.len(),
                    "msm: bases/scalars length mismatch"
                );
                if bases.is_empty() {
                    return Self::identity();
                }
                // Bases already in affine form (Z == 1, e.g. SRS points) are copied
                // without the batch inversion `normalize_batch` would run.
                let affines: Vec<$affine> = if bases.iter().all(|b| b.0.z.is_one()) {
                    bases
                        .iter()
                        .map(|b| <$affine>::new_unchecked(b.0.x, b.0.y))
                        .collect()
                } else {
                    <$projective as CurveGroup>::normalize_batch(Self::as_inner_slice(bases))
                };
                let fr_scalars: Vec<$ark_fr> = scalars
                    .iter()
                    .map($crate::ec::ark_wrapper::field_to_ark_fr::<F, $ark_fr>)
                    .collect();
                let bigints: Vec<_> = fr_scalars.iter().map(|s| s.into_bigint()).collect();
                Self(<$projective as VariableBaseMSM>::msm_bigint(
                    &affines, &bigints,
                ))
            }
        }
    };
}

/// Generates a `#[repr(transparent)]` wrapper over an arkworks Fq12 target group type
/// with additive `JoltGroup` notation, multiplicative `Mul`/`MulAssign` aliases,
/// cyclotomic exponentiation fast paths, and r-torsion subgroup validation on decode.
macro_rules! impl_jolt_gt_wrapper {
    ($wrapper:ident, $fq12:ty, $ark_fr:ty, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Eq, PartialEq)]
        #[repr(transparent)]
        pub struct $wrapper(pub(crate) $fq12);

        impl $wrapper {
            #[inline(always)]
            pub fn into_inner(self) -> $fq12 {
                self.0
            }

            fn validate_inner(inner: $fq12) -> Result<$fq12, &'static str> {
                use ::ark_ff::{AdditiveGroup, Field as ArkField, PrimeField};
                // Reject Fq12::ZERO: not in any multiplicative subgroup, and
                // later Neg/Sub/SubAssign would call .inverse().expect(...) and panic.
                if inner == <$fq12 as AdditiveGroup>::ZERO {
                    return Err("GT element is zero (not in r-torsion subgroup)");
                }
                // Unitarity pre-filter: GT lies in the norm-1 (unitary) subgroup
                // of Fq12 over Fq6, i.e. conj(x) * x == 1. Rejects virtually all
                // malformed Fq12 elements before the full r-power exponentiation.
                let mut conj = inner;
                let _ = conj.conjugate_in_place();
                if conj * inner != <$fq12 as ArkField>::ONE {
                    return Err("GT element is not unitary (not in the r-torsion subgroup)");
                }
                // Exact subgroup check: GT is the r-torsion subgroup (x^r == 1).
                // Must use generic `Field::pow`, not `cyclotomic_exp`, because
                // unitarity does not guarantee membership in the cyclotomic subgroup.
                if inner.pow(<$ark_fr as PrimeField>::MODULUS) != <$fq12 as ArkField>::ONE {
                    return Err("GT element is not in the r-torsion subgroup");
                }
                Ok(inner)
            }
        }

        impl ::std::fmt::Debug for $wrapper {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                f.debug_tuple(stringify!($wrapper)).field(&self.0).finish()
            }
        }

        impl From<$wrapper> for $fq12 {
            #[inline(always)]
            fn from(w: $wrapper) -> Self {
                w.0
            }
        }

        impl Default for $wrapper {
            #[inline(always)]
            fn default() -> Self {
                Self(<$fq12 as ::ark_ff::Field>::ONE)
            }
        }

        impl ::ark_serialize::CanonicalSerialize for $wrapper {
            fn serialize_with_mode<W: ::ark_serialize::Write>(
                &self,
                writer: W,
                compress: ::ark_serialize::Compress,
            ) -> Result<(), ::ark_serialize::SerializationError> {
                self.0.serialize_with_mode(writer, compress)
            }

            fn serialized_size(&self, compress: ::ark_serialize::Compress) -> usize {
                self.0.serialized_size(compress)
            }
        }

        impl ::ark_serialize::Valid for $wrapper {
            fn check(&self) -> Result<(), ::ark_serialize::SerializationError> {
                Self::validate_inner(self.0)
                    .map(|_| ())
                    .map_err(|_| ::ark_serialize::SerializationError::InvalidData)
            }
        }

        impl ::ark_serialize::CanonicalDeserialize for $wrapper {
            fn deserialize_with_mode<R: ::ark_serialize::Read>(
                reader: R,
                compress: ::ark_serialize::Compress,
                validate: ::ark_serialize::Validate,
            ) -> Result<Self, ::ark_serialize::SerializationError> {
                let inner =
                    <$fq12 as ::ark_serialize::CanonicalDeserialize>::deserialize_with_mode(
                        reader, compress, validate,
                    )?;
                // Validated under every `Validate` mode: an unchecked zero would
                // make `Neg`/`Sub` panic, and a non-r-torsion element would break
                // the cyclotomic exponentiation in `scalar_mul`/`msm`.
                let inner = Self::validate_inner(inner)
                    .map_err(|_| ::ark_serialize::SerializationError::InvalidData)?;
                Ok(Self(inner))
            }
        }

        // GT's additive notation maps to Fq12 multiplication by design.
        #[expect(clippy::suspicious_arithmetic_impl, clippy::suspicious_op_assign_impl)]
        const _: () = {
            impl ::std::ops::Add for $wrapper {
                type Output = Self;
                #[inline(always)]
                fn add(self, rhs: Self) -> Self {
                    Self(self.0 * rhs.0)
                }
            }

            impl<'a> ::std::ops::Add<&'a $wrapper> for $wrapper {
                type Output = Self;
                #[inline(always)]
                fn add(self, rhs: &'a $wrapper) -> Self {
                    Self(self.0 * rhs.0)
                }
            }

            impl ::std::ops::Sub for $wrapper {
                type Output = Self;
                #[inline(always)]
                fn sub(self, rhs: Self) -> Self {
                    use ::ark_ff::Field as ArkField;
                    Self(self.0 * rhs.0.inverse().expect("GT element has no inverse"))
                }
            }

            impl<'a> ::std::ops::Sub<&'a $wrapper> for $wrapper {
                type Output = Self;
                #[inline(always)]
                fn sub(self, rhs: &'a $wrapper) -> Self {
                    use ::ark_ff::Field as ArkField;
                    Self(self.0 * rhs.0.inverse().expect("GT element has no inverse"))
                }
            }

            impl ::std::ops::Neg for $wrapper {
                type Output = Self;
                #[inline(always)]
                fn neg(self) -> Self {
                    use ::ark_ff::Field as ArkField;
                    Self(self.0.inverse().expect("GT element has no inverse"))
                }
            }

            impl ::std::ops::AddAssign for $wrapper {
                #[inline(always)]
                fn add_assign(&mut self, rhs: Self) {
                    self.0 *= rhs.0;
                }
            }

            impl ::std::ops::SubAssign for $wrapper {
                #[inline(always)]
                fn sub_assign(&mut self, rhs: Self) {
                    use ::ark_ff::Field as ArkField;
                    self.0 *= rhs.0.inverse().expect("GT element has no inverse");
                }
            }
        };

        impl ::std::ops::Mul for $wrapper {
            type Output = Self;
            #[inline(always)]
            fn mul(self, rhs: Self) -> Self {
                Self(self.0 * rhs.0)
            }
        }

        impl ::std::ops::MulAssign for $wrapper {
            #[inline(always)]
            fn mul_assign(&mut self, rhs: Self) {
                self.0 *= rhs.0;
            }
        }

        /// The uncompressed Fq12 serialization: fixed-width.
        impl ::jolt_transcript::Encoding for $wrapper {
            fn encode(&self) -> impl AsRef<[u8]> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.uncompressed_size());
                self.0
                    .serialize_uncompressed(&mut buf)
                    .expect("GT serialization cannot fail");
                buf
            }
        }

        impl $crate::JoltGroup for $wrapper {
            #[inline(always)]
            fn identity() -> Self {
                Self(<$fq12 as ::ark_ff::Field>::ONE)
            }

            #[inline(always)]
            fn is_identity(&self) -> bool {
                self.0 == <$fq12 as ::ark_ff::Field>::ONE
            }

            #[inline(always)]
            fn double(&self) -> Self {
                Self(<$fq12 as ::ark_ff::Field>::square(&self.0))
            }

            #[inline]
            fn scalar_mul<F: ::jolt_field::JoltField>(&self, scalar: &F) -> Self {
                use ::ark_ff::{CyclotomicMultSubgroup, PrimeField};
                // GT exponentiation: self^scalar (written additively as scalar * self).
                // Cyclotomic squaring is valid only in the cyclotomic subgroup, which
                // contains GT. This wrapper has no unchecked public constructor: values
                // are pairing outputs, products of them, or subgroup-checked on decode.
                let fr = $crate::ec::ark_wrapper::field_to_ark_fr::<F, $ark_fr>(scalar);
                Self(self.0.cyclotomic_exp(fr.into_bigint()))
            }

            #[inline]
            fn msm<F: ::jolt_field::JoltField>(bases: &[Self], scalars: &[F]) -> Self {
                use ::ark_ff::{CyclotomicMultSubgroup, Field as ArkField, PrimeField};
                // zip would silently truncate to the shorter slice.
                assert_eq!(
                    bases.len(),
                    scalars.len(),
                    "msm: bases/scalars length mismatch"
                );
                // GT "MSM" is Π bases[i]^scalars[i] (written additively as Σ scalars[i] * bases[i]).
                let mut acc = <$fq12 as ArkField>::ONE;
                for (base, scalar) in bases.iter().zip(scalars.iter()) {
                    let fr = $crate::ec::ark_wrapper::field_to_ark_fr::<F, $ark_fr>(scalar);
                    acc *= base.0.cyclotomic_exp(fr.into_bigint());
                }
                Self(acc)
            }
        }

        impl ::serde::Serialize for $wrapper {
            fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.compressed_size());
                self.0
                    .serialize_compressed(&mut buf)
                    .map_err(::serde::ser::Error::custom)?;
                serializer.serialize_bytes(&buf)
            }
        }

        impl<'de> ::serde::Deserialize<'de> for $wrapper {
            fn deserialize<D: ::serde::Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Self, D::Error> {
                use ::ark_ff::Field as ArkField;
                use ::ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
                let buf = <Vec<u8>>::deserialize(deserializer)?;
                // Exact-size gate: rejects oversized/truncated payloads before any
                // field parsing and makes the encoding canonical (no trailing bytes).
                let expected_len = <$fq12 as ArkField>::ONE.compressed_size();
                if buf.len() != expected_len {
                    return Err(::serde::de::Error::custom(format!(
                        "GT element encoding must be exactly {expected_len} bytes, got {}",
                        buf.len()
                    )));
                }
                let inner = <$fq12>::deserialize_compressed(&buf[..])
                    .map_err(::serde::de::Error::custom)?;
                let inner = Self::validate_inner(inner).map_err(::serde::de::Error::custom)?;
                Ok(Self(inner))
            }
        }
    };
}

pub(crate) use impl_jolt_group_wrapper;
pub(crate) use impl_jolt_gt_wrapper;
