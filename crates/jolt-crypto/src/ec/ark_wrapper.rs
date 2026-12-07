//! Curve-neutral wrappers and scalar conversion shared by arkworks curve backends.

use ark_ec::short_weierstrass::{Affine, Bucket, Projective, SWCurveConfig};
use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM};
use ark_ff::{serial_batch_inversion_and_mul, BigInteger, Field, PrimeField, Zero};
use jolt_field::JoltField;
#[cfg(feature = "parallel")]
use rayon::prelude::*;

/// Runs `k` on the little-endian canonical bytes of `f`, without a heap
/// allocation for fields of at most 64 bytes.
#[inline]
fn with_le_bytes<F: JoltField, R>(f: &F, k: impl FnOnce(&[u8]) -> R) -> R {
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
    k(bytes)
}

/// Parses little-endian bytes into `B` when their value is below `modulus`,
/// and returns `None` otherwise.
#[inline]
fn canonical_bigint<B: BigInteger>(bytes: &[u8], modulus: &B) -> Option<B> {
    let mut value = B::default();
    let mut chunks = bytes.chunks(8);
    for (limb, chunk) in value.as_mut().iter_mut().zip(&mut chunks) {
        let mut word = [0u8; 8];
        word.iter_mut().zip(chunk).for_each(|(w, b)| *w = *b);
        *limb = u64::from_le_bytes(word);
    }
    let overflow = chunks.any(|chunk| chunk.iter().any(|&b| b != 0));
    (!overflow && value < *modulus).then_some(value)
}

/// Converts a generic `JoltField` element to the canonical integer of an
/// arkworks `PrimeField` scalar via little-endian canonical bytes.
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
pub(crate) fn field_to_ark_bigint<F: JoltField, ArkFr: PrimeField>(f: &F) -> ArkFr::BigInt {
    with_le_bytes(f, |bytes| {
        let canonical = canonical_bigint(bytes, &ArkFr::MODULUS);
        debug_assert!(
            canonical.is_some(),
            "field_to_ark_bigint: source value >= target Fr modulus (silent reduction)",
        );
        canonical.unwrap_or_else(|| ArkFr::from_le_bytes_mod_order(bytes).into_bigint())
    })
}

/// Converts a generic `JoltField` element to an arkworks `PrimeField` scalar,
/// with the same contract as [`field_to_ark_bigint`].
#[inline]
pub(crate) fn field_to_ark_fr<F: JoltField, ArkFr: PrimeField>(f: &F) -> ArkFr {
    with_le_bytes(f, |bytes| {
        let canonical = canonical_bigint(bytes, &ArkFr::MODULUS);
        debug_assert!(
            canonical.is_some(),
            "field_to_ark_fr: source value >= target Fr modulus (silent reduction)",
        );
        canonical
            .and_then(ArkFr::from_bigint)
            .unwrap_or_else(|| ArkFr::from_le_bytes_mod_order(bytes))
    })
}

/// Single-point scalar multiplication through arkworks' `Projective * Fr`.
#[inline]
pub(crate) fn ark_scalar_mul<P: CurveGroup>(point: &P, scalar: P::ScalarField) -> P {
    *point * scalar
}

/// Smallest batch that [`unit_scalar_msm`] and [`normalize`] split across
/// rayon threads (as `normalize_batch` does with `ark-ec/parallel`); below it
/// the dispatch overhead exceeds the work it spreads.
#[cfg_attr(not(feature = "parallel"), expect(dead_code))]
const PARALLEL_MIN_LEN: usize = 1 << 10;

/// Converts Jacobian points to affine with one batched inversion, serially
/// below [`PARALLEL_MIN_LEN`] points.
pub(crate) fn normalize<C: SWCurveConfig>(points: &[Projective<C>]) -> Vec<Affine<C>> {
    #[cfg(feature = "parallel")]
    if points.len() >= PARALLEL_MIN_LEN {
        return Projective::normalize_batch(points);
    }
    let mut z_inverses: Vec<C::BaseField> = points.iter().map(|p| p.z).collect();
    serial_batch_inversion_and_mul(&mut z_inverses, &C::BaseField::ONE);
    points
        .iter()
        .zip(z_inverses)
        .map(|(p, z_inv)| {
            if p.is_zero() {
                Affine::identity()
            } else {
                let z_inv2 = z_inv.square();
                Affine::new_unchecked(p.x * z_inv2, p.y * z_inv2 * z_inv)
            }
        })
        .collect()
}

/// Computes `Σᵢ scalars[i] · to_affine(&bases[i])` when every scalar is the
/// canonical integer of 0, 1 or -1, with one mixed addition per nonzero term.
///
/// This replaces arkworks' `msm_bigint` on these inputs, which sorts the
/// scalars by width class and allocates per-class base and scalar vectors
/// before reaching the same additions.
///
/// Callers must check that every scalar is 0, 1 or `MODULUS - 1`: any other
/// nonzero scalar is treated as -1.
pub(crate) fn unit_scalar_msm<P, B, A>(
    bases: &[B],
    scalars: &[<P::ScalarField as PrimeField>::BigInt],
    to_affine: impl Fn(&B) -> A + Sync,
) -> P
where
    P: VariableBaseMSM<MulBase = A>,
    A: AffineRepr,
    B: Sync,
{
    let one = P::ScalarField::ONE.into_bigint();
    let sum = |bases: &[B], scalars: &[<P::ScalarField as PrimeField>::BigInt]| {
        let mut acc = P::ZERO_BUCKET;
        for (base, scalar) in bases.iter().zip(scalars) {
            if scalar.is_zero() {
                continue;
            }
            let base = to_affine(base);
            if base.is_zero() {
                continue;
            }
            if *scalar == one {
                acc += &base;
            } else {
                debug_assert!(
                    {
                        let mut minus_one = P::ScalarField::MODULUS;
                        let _ = minus_one.sub_with_borrow(&one);
                        *scalar == minus_one
                    },
                    "unit_scalar_msm: scalar outside {{-1, 0, 1}}"
                );
                acc -= &base;
            }
        }
        acc
    };
    #[cfg(feature = "parallel")]
    if bases.len() >= PARALLEL_MIN_LEN {
        let chunk_len = bases
            .len()
            .div_ceil(rayon::current_num_threads())
            .max(PARALLEL_MIN_LEN / 8);
        return bases
            .par_chunks(chunk_len)
            .zip(scalars.par_chunks(chunk_len))
            .map(|(bases, scalars)| sum(bases, scalars))
            .reduce(
                || P::ZERO_BUCKET,
                |mut lhs, rhs| {
                    lhs += &rhs;
                    lhs
                },
            )
            .into();
    }
    sum(bases, scalars).into()
}

/// Largest batch, times the base field's extension degree, that
/// [`straus_msm`] handles. Above it arkworks' parallel bucket MSM is faster;
/// the cutoff shrinks for G2 because costlier additions gain more from
/// threads (measured on BN254: G1 crossover near 32 terms, G2 near 16).
const STRAUS_MAX_WORK: u64 = 32;

/// Whether [`straus_msm`] is the faster MSM for this many bases.
pub(crate) fn prefers_straus<C: SWCurveConfig>(bases: &[Projective<C>]) -> bool {
    u64::try_from(bases.len())
        .is_ok_and(|len| len.saturating_mul(C::BaseField::extension_degree()) <= STRAUS_MAX_WORK)
}

const STRAUS_WINDOW_BITS: usize = 4;

/// Serial interleaved fixed-window (Straus) MSM: one shared doubling chain
/// over an XYZZ accumulator, adding affine multiples `1..2^4` of each base
/// with mixed additions.
///
/// For a few terms this beats arkworks' `msm_bigint`, which sorts, buckets
/// and (with `ark-ec/parallel`) dispatches rayon jobs per window regardless
/// of size.
pub(crate) fn straus_msm<C: SWCurveConfig>(
    bases: &[Projective<C>],
    scalars: &[<C::ScalarField as PrimeField>::BigInt],
) -> Projective<C> {
    const TABLE_LEN: usize = (1 << STRAUS_WINDOW_BITS) - 1;
    let terms: Vec<_> = bases
        .iter()
        .zip(scalars)
        .filter(|(base, scalar)| !base.is_zero() && !scalar.is_zero())
        .collect();
    let mut multiples = Vec::with_capacity(terms.len() * TABLE_LEN);
    for (base, _) in &terms {
        let mut multiple = Projective::<C>::zero();
        for _ in 0..TABLE_LEN {
            multiple += *base;
            multiples.push(multiple);
        }
    }
    let tables = normalize(&multiples);
    let windows = (C::ScalarField::MODULUS_BIT_SIZE as usize).div_ceil(STRAUS_WINDOW_BITS);
    let mut acc = Bucket::<C>::ZERO;
    for window in (0..windows).rev() {
        for _ in 0..STRAUS_WINDOW_BITS {
            acc.double_in_place();
        }
        let bit = window * STRAUS_WINDOW_BITS;
        for (table, (_, scalar)) in tables.as_chunks::<TABLE_LEN>().0.iter().zip(&terms) {
            // 64 is a multiple of the window width, so no digit straddles two limbs.
            let limb = scalar.as_ref().get(bit / 64).copied().unwrap_or(0);
            let digit = (limb >> (bit % 64)) as usize & TABLE_LEN;
            if let Some(multiple) = digit.checked_sub(1).and_then(|i| table.get(i)) {
                acc += multiple;
            }
        }
    }
    acc.into()
}

/// Generates a `#[repr(transparent)]` wrapper over an arkworks projective curve type,
/// with all operator impls, serde, `Encoding`, `JoltGroup`, `GroupScalarField`,
/// compile-time size assertions, and a safe `into_inner` accessor.
///
/// `$jolt_fr` is the jolt-field scalar field of the curve. `check_on_curve`
/// adds an explicit `is_on_curve()` check to every decode path, for curves
/// whose arkworks decoder skips the curve equation. `ark_serialize = true`
/// also implements `CanonicalSerialize`/`CanonicalDeserialize`/`Valid`; BN254
/// passes `false` to keep its public trait set unchanged. `scalar_mul` is a
/// `fn(&$projective, $ark_fr) -> $projective`.
///
/// Paths are fully qualified so the macro does not inject `use` items into the caller's
/// module scope.
macro_rules! impl_jolt_group_wrapper {
    (@ark_serialize false, $wrapper:ident, $projective:ty, $affine:ty) => {};
    (@ark_serialize true, $wrapper:ident, $projective:ty, $affine:ty) => {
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
                // `Valid for short_weierstrass::Affine` checks the curve
                // equation before subgroup membership.
                <$affine as ::ark_serialize::Valid>::check(
                    &<$projective as ::ark_ec::CurveGroup>::into_affine(self.0),
                )
            }
        }

        impl ::ark_serialize::CanonicalDeserialize for $wrapper {
            fn deserialize_with_mode<R: ::ark_serialize::Read>(
                reader: R,
                compress: ::ark_serialize::Compress,
                validate: ::ark_serialize::Validate,
            ) -> Result<Self, ::ark_serialize::SerializationError> {
                Self::decode(reader, compress, validate)
            }
        }
    };
    (
        $wrapper:ident,
        $projective:ty,
        $affine:ty,
        $ark_fr:ty,
        $jolt_fr:ty,
        check_on_curve = $check_on_curve:literal,
        ark_serialize = $ark_serialize:tt,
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

            fn encode_compressed(&self) -> Result<Vec<u8>, ::ark_serialize::SerializationError> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.compressed_size());
                self.0.serialize_compressed(&mut buf)?;
                Ok(buf)
            }

            fn decode<R: ::ark_serialize::Read>(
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

            /// One-term MSM without the batch path's vector allocations.
            fn msm_single<F: ::jolt_field::JoltField>(&self, scalar: &F) -> Self {
                use ::ark_ff::{AdditiveGroup, Field as ArkField};
                let s = $crate::ec::ark_wrapper::field_to_ark_fr::<F, $ark_fr>(scalar);
                if s == <$ark_fr as AdditiveGroup>::ZERO
                    || <$projective as ::ark_ff::Zero>::is_zero(&self.0)
                {
                    Self(<$projective as ::ark_ff::Zero>::zero())
                } else if s == <$ark_fr as ArkField>::ONE {
                    *self
                } else if s == -<$ark_fr as ArkField>::ONE {
                    -*self
                } else {
                    Self($scalar_mul(&self.0, s))
                }
            }

            fn msm_batch<F: ::jolt_field::JoltField>(bases: &[Self], scalars: &[F]) -> Self {
                use ::ark_ec::VariableBaseMSM;
                use ::ark_ff::{Field as ArkField, One, PrimeField, Zero};
                let one = <$ark_fr as ArkField>::ONE.into_bigint();
                let minus_one = (-<$ark_fr as ArkField>::ONE).into_bigint();
                let mut all_unit = true;
                let bigints: Vec<_> = scalars
                    .iter()
                    .map(|s| {
                        let b = $crate::ec::ark_wrapper::field_to_ark_bigint::<F, $ark_fr>(s);
                        all_unit &= b.is_zero() || b == one || b == minus_one;
                        b
                    })
                    .collect();
                // Bases with Z == 0 (identity) or Z == 1 (e.g. SRS points) are
                // already affine, so they skip the inversion in `normalize`.
                let trivial_z = bases.iter().all(|b| b.0.z.is_one() || b.0.z.is_zero());
                if all_unit && trivial_z {
                    return Self($crate::ec::ark_wrapper::unit_scalar_msm(
                        bases,
                        &bigints,
                        Self::trivial_z_affine,
                    ));
                }
                if !all_unit && $crate::ec::ark_wrapper::prefers_straus(Self::as_inner_slice(bases)) {
                    return Self($crate::ec::ark_wrapper::straus_msm(
                        Self::as_inner_slice(bases),
                        &bigints,
                    ));
                }
                let affines: Vec<$affine> = if trivial_z {
                    bases.iter().map(Self::trivial_z_affine).collect()
                } else {
                    $crate::ec::ark_wrapper::normalize(Self::as_inner_slice(bases))
                };
                if all_unit {
                    return Self($crate::ec::ark_wrapper::unit_scalar_msm(
                        &affines,
                        &bigints,
                        |a: &$affine| *a,
                    ));
                }
                Self(<$projective as VariableBaseMSM>::msm_bigint(
                    &affines, &bigints,
                ))
            }

            /// Affine form of a point whose `Z` is 0 or 1, without an inversion.
            #[inline(always)]
            fn trivial_z_affine(&self) -> $affine {
                if ::ark_ff::Zero::is_zero(&self.0.z) {
                    <$affine as ::ark_ec::AffineRepr>::zero()
                } else {
                    <$affine>::new_unchecked(self.0.x, self.0.y)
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
        // serde `Deserialize` (or `CanonicalDeserialize` with `Validate::Yes`
        // where implemented).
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

        $crate::ec::ark_wrapper::impl_jolt_group_wrapper!(
            @ark_serialize $ark_serialize, $wrapper, $projective, $affine
        );

        impl ::serde::Serialize for $wrapper {
            fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let buf = self
                    .encode_compressed()
                    .map_err(::serde::ser::Error::custom)?;
                serializer.serialize_bytes(&buf)
            }
        }

        impl<'de> ::serde::Deserialize<'de> for $wrapper {
            fn deserialize<D: ::serde::Deserializer<'de>>(
                deserializer: D,
            ) -> Result<Self, D::Error> {
                use ::ark_serialize::CanonicalSerialize;
                let buf = <Vec<u8>>::deserialize(deserializer)?;
                // Exact-size gate (as for GT): `decode` stops after one point
                // and would silently accept trailing bytes, giving one group
                // element many wire encodings.
                let expected_len = <$projective>::default().compressed_size();
                if buf.len() != expected_len {
                    return Err(::serde::de::Error::custom(format!(
                        "{} encoding must be exactly {expected_len} bytes, got {}",
                        stringify!($wrapper),
                        buf.len()
                    )));
                }
                Self::decode(
                    &buf[..],
                    ::ark_serialize::Compress::Yes,
                    ::ark_serialize::Validate::Yes,
                )
                .map_err(::serde::de::Error::custom)
            }
        }

        /// The compressed serialization: fixed-width.
        impl ::jolt_transcript::Encoding for $wrapper {
            fn encode(&self) -> impl AsRef<[u8]> {
                self.encode_compressed()
                    .expect(concat!(stringify!($wrapper), " serialization cannot fail"))
            }
        }

        impl $crate::ec::group::sealed::Sealed for $wrapper {}

        impl $crate::GroupScalarField for $wrapper {
            type ScalarField = $jolt_fr;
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
                // Arkworks' msm_bigint silently truncates to the shorter slice,
                // producing a wrong group element instead of failing.
                assert_eq!(
                    bases.len(),
                    scalars.len(),
                    "msm: bases/scalars length mismatch"
                );
                match (bases, scalars) {
                    ([], []) => Self::identity(),
                    ([base], [scalar]) => base.msm_single(scalar),
                    _ => Self::msm_batch(bases, scalars),
                }
            }
        }
    };
}

/// Generates a `#[repr(transparent)]` wrapper over an arkworks Fq12 target group type
/// with additive `JoltGroup` notation, multiplicative `Mul`/`MulAssign` aliases,
/// cyclotomic exponentiation fast paths, and r-torsion subgroup validation on decode.
///
/// `CanonicalSerialize` is always implemented. `ark_deserialize = true` also
/// implements `CanonicalDeserialize`/`Valid`; BN254 passes `false` to keep its
/// public trait set unchanged.
macro_rules! impl_jolt_gt_wrapper {
    (@ark_deserialize false, $wrapper:ident, $fq12:ty) => {};
    (@ark_deserialize true, $wrapper:ident, $fq12:ty) => {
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
    };
    (
        $wrapper:ident,
        $fq12:ty,
        $ark_fr:ty,
        $jolt_fr:ty,
        ark_deserialize = $ark_deserialize:tt,
        $doc:literal
    ) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Eq, PartialEq)]
        #[repr(transparent)]
        pub struct $wrapper(pub(crate) $fq12);

        impl $wrapper {
            #[inline(always)]
            pub fn into_inner(self) -> $fq12 {
                self.0
            }

            fn encode_with_mode(
                &self,
                compress: ::ark_serialize::Compress,
            ) -> Result<Vec<u8>, ::ark_serialize::SerializationError> {
                use ::ark_serialize::CanonicalSerialize;
                let mut buf = Vec::with_capacity(self.0.serialized_size(compress));
                self.0.serialize_with_mode(&mut buf, compress)?;
                Ok(buf)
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

        $crate::ec::ark_wrapper::impl_jolt_gt_wrapper!(@ark_deserialize $ark_deserialize, $wrapper, $fq12);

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
                self.encode_with_mode(::ark_serialize::Compress::No)
                    .expect("GT serialization cannot fail")
            }
        }

        impl $crate::ec::group::sealed::Sealed for $wrapper {}

        impl $crate::GroupScalarField for $wrapper {
            type ScalarField = $jolt_fr;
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
                use ::ark_ff::CyclotomicMultSubgroup;
                // GT exponentiation: self^scalar (written additively as scalar * self).
                // Cyclotomic squaring is valid only in the cyclotomic subgroup, which
                // contains GT. This wrapper has no unchecked public constructor: values
                // are pairing outputs, products of them, or subgroup-checked on decode.
                let exponent = $crate::ec::ark_wrapper::field_to_ark_bigint::<F, $ark_fr>(scalar);
                Self(self.0.cyclotomic_exp(exponent))
            }

            #[inline]
            fn msm<F: ::jolt_field::JoltField>(bases: &[Self], scalars: &[F]) -> Self {
                use ::ark_ff::{CyclotomicMultSubgroup, Field as ArkField};
                // zip would silently truncate to the shorter slice.
                assert_eq!(
                    bases.len(),
                    scalars.len(),
                    "msm: bases/scalars length mismatch"
                );
                // GT "MSM" is Π bases[i]^scalars[i] (written additively as Σ scalars[i] * bases[i]).
                let mut acc = <$fq12 as ArkField>::ONE;
                for (base, scalar) in bases.iter().zip(scalars.iter()) {
                    let exponent =
                        $crate::ec::ark_wrapper::field_to_ark_bigint::<F, $ark_fr>(scalar);
                    acc *= base.0.cyclotomic_exp(exponent);
                }
                Self(acc)
            }
        }

        impl ::serde::Serialize for $wrapper {
            fn serialize<S: ::serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let buf = self.encode_with_mode(::ark_serialize::Compress::Yes)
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
