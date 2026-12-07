//! Curve-neutral wrappers and scalar conversion shared by arkworks curve backends.

use std::ops::AddAssign;

use ark_ec::short_weierstrass::{Affine, Bucket, Projective, SWCurveConfig};
use ark_ec::{AffineRepr, CurveConfig, CurveGroup, VariableBaseMSM};
use ark_ff::{serial_batch_inversion_and_mul, BigInteger, Field, One, PrimeField, Zero};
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

/// Smallest batch that the signed-narrow MSMs and [`normalize`] split across
/// rayon threads (as `normalize_batch` does with `ark-ec/parallel`); below it
/// the dispatch overhead exceeds the work it spreads.
const PARALLEL_MIN_LEN: usize = 1 << 10;

/// Converts Jacobian points to affine with one batched inversion, serially
/// below [`PARALLEL_MIN_LEN`] points.
fn normalize<C: SWCurveConfig>(points: &[Projective<C>]) -> Vec<Affine<C>> {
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

/// Affine form of a point whose `Z` is 0 or 1, without an inversion.
#[inline(always)]
fn trivial_z_affine<C: SWCurveConfig>(point: &Projective<C>) -> Affine<C> {
    if point.z.is_zero() {
        Affine::identity()
    } else {
        Affine::new_unchecked(point.x, point.y)
    }
}

/// Affine forms of `points`, skipping the inversion when every `Z` is 0 or 1
/// (identities and points built from affine ones, e.g. SRS points).
fn to_affines<C: SWCurveConfig>(points: &[Projective<C>], trivial_z: bool) -> Vec<Affine<C>> {
    if trivial_z {
        points.iter().map(trivial_z_affine).collect()
    } else {
        normalize(points)
    }
}

/// A scalar whose canonical integer `s` has `s < 2^64` or `MODULUS - s < 2^64`,
/// as a sign and a magnitude.
#[derive(Clone, Copy)]
pub(crate) struct SmallScalar {
    negative: bool,
    magnitude: u64,
}

impl SmallScalar {
    /// Returns `None` when neither `scalar` nor `modulus - scalar` fits in 64 bits.
    #[inline]
    fn new<B: BigInteger>(scalar: &B, modulus: &B) -> Option<Self> {
        let fits = |value: &B| {
            let (low, high) = value.as_ref().split_first()?;
            high.iter().all(|&limb| limb == 0).then_some(*low)
        };
        if let Some(magnitude) = fits(scalar) {
            return Some(Self {
                negative: false,
                magnitude,
            });
        }
        let mut negated = *modulus;
        // `scalar` is canonical (below `modulus`), so this cannot borrow.
        let _ = negated.sub_with_borrow(scalar);
        fits(&negated).map(|magnitude| Self {
            negative: true,
            magnitude,
        })
    }
}

/// The routine that sums a scalar: [`unit_scalar_msm`] for signed magnitude
/// 1, [`signed_narrow_msm`] at the smallest arkworks width that holds a
/// magnitude below `2^64`, and a full-width MSM otherwise.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Width {
    Zero,
    Unit,
    U8,
    U16,
    U32,
    U64,
    Wide,
}

impl Width {
    #[inline]
    fn of(scalar: Option<SmallScalar>) -> Self {
        match scalar.map(|s| s.magnitude.bit_width()) {
            None => Self::Wide,
            Some(0) => Self::Zero,
            Some(1) => Self::Unit,
            Some(2..=8) => Self::U8,
            Some(9..=16) => Self::U16,
            Some(17..=32) => Self::U32,
            Some(_) => Self::U64,
        }
    }

    /// This class's bit in a set of classes.
    #[inline]
    fn bit(self) -> u8 {
        1 << self as u8
    }
}

type ScalarBigInt<C> = <<C as CurveConfig>::ScalarField as PrimeField>::BigInt;

/// Batch MSM `Σᵢ scalars[i] · bases[i]` for two or more terms.
///
/// Sums each [`Width`] class with its own routine, so a few wide or 64-bit
/// scalars do not move the rest of the batch into a wider MSM. A batch with
/// at least [`parallel_msm_min_len`] full-width scalars goes whole to
/// arkworks' `msm_bigint`, which classifies its scalars the same way.
/// `scalar_mul` multiplies a lone full-width term.
pub(crate) fn msm<C: SWCurveConfig, F: JoltField>(
    bases: &[Projective<C>],
    scalars: &[F],
    scalar_mul: impl Fn(&Projective<C>, C::ScalarField) -> Projective<C>,
) -> Projective<C> {
    let trivial_z = bases.iter().all(|b| b.z.is_one() || b.z.is_zero());
    let bigints: Vec<_> = scalars
        .iter()
        .map(field_to_ark_bigint::<F, C::ScalarField>)
        .collect();
    let mut smalls = Vec::with_capacity(bigints.len());
    let mut widths = 0u8;
    let mut wide_len = 0;
    for bigint in &bigints {
        let small = SmallScalar::new(bigint, &C::ScalarField::MODULUS);
        widths |= Width::of(small).bit();
        if small.is_none() {
            wide_len += 1;
            if wide_len == parallel_msm_min_len::<C>() {
                return Projective::msm_bigint(&to_affines(bases, trivial_z), &bigints);
            }
        }
        smalls.push(small);
    }
    if widths & !(Width::Zero.bit() | Width::Wide.bit()) == 0 {
        return if wide_len == 0 {
            Projective::zero()
        } else {
            full_width_msm(bases, &bigints, trivial_z)
        };
    }
    let terms = MixedTerms {
        bases,
        scalars,
        bigints: &bigints,
        smalls: &smalls,
        widths,
        wide_len,
    };
    if trivial_z {
        terms.sum(bases, trivial_z_affine, scalar_mul)
    } else {
        terms.sum(&normalize(bases), |a: &Affine<C>| *a, scalar_mul)
    }
}

/// Straus for few terms, else [`serial_wnaf_msm`] below the parallel cutoff
/// and arkworks' `msm_bigint` above it.
fn full_width_msm<C: SWCurveConfig>(
    bases: &[Projective<C>],
    bigints: &[ScalarBigInt<C>],
    trivial_z: bool,
) -> Projective<C> {
    if bases.len() <= straus_max_len::<C>() {
        return straus_msm(
            bases
                .iter()
                .zip(bigints)
                .filter(|(base, scalar)| !base.is_zero() && !scalar.is_zero()),
        );
    }
    let affines = to_affines(bases, trivial_z);
    if bases.len() < parallel_msm_min_len::<C>() {
        return serial_wnaf_msm(affines.iter().zip(bigints));
    }
    Projective::msm_bigint(&affines, bigints)
}

/// A batch with a nonzero scalar of at most 64 bits and fewer than
/// [`parallel_msm_min_len`] full-width scalars, classified per scalar.
struct MixedTerms<'a, C: SWCurveConfig, F> {
    bases: &'a [Projective<C>],
    scalars: &'a [F],
    bigints: &'a [ScalarBigInt<C>],
    /// `None` for a full-width scalar.
    smalls: &'a [Option<SmallScalar>],
    /// The [`Width::bit`] of every class present.
    widths: u8,
    wide_len: usize,
}

impl<C: SWCurveConfig, F: JoltField> MixedTerms<'_, C, F> {
    /// Sums every class over `points`, the bases in a form that `to_affine`
    /// maps to affine without an inversion.
    fn sum<B: Sync>(
        &self,
        points: &[B],
        to_affine: impl Fn(&B) -> Affine<C> + Sync,
        scalar_mul: impl Fn(&Projective<C>, C::ScalarField) -> Projective<C>,
    ) -> Projective<C> {
        let has = |width: Width| self.widths & width.bit() != 0;
        let mut acc = Projective::zero();
        if has(Width::Unit) {
            acc += unit_scalar_msm(points, self.smalls, &to_affine);
        }
        if has(Width::U8) {
            acc += signed_narrow_msm::<C, B, u8>(points, self.smalls, Width::U8, &to_affine);
        }
        if has(Width::U16) {
            acc += signed_narrow_msm::<C, B, u16>(points, self.smalls, Width::U16, &to_affine);
        }
        if has(Width::U32) {
            acc += signed_narrow_msm::<C, B, u32>(points, self.smalls, Width::U32, &to_affine);
        }
        if has(Width::U64) {
            acc += signed_narrow_msm::<C, B, u64>(points, self.smalls, Width::U64, &to_affine);
        }
        if has(Width::Wide) {
            acc += self.wide_sum(points, &to_affine, scalar_mul);
        }
        acc
    }

    /// Sums the full-width terms: `scalar_mul` for one, else Straus or
    /// [`serial_wnaf_msm`] by count.
    fn wide_sum<B>(
        &self,
        points: &[B],
        to_affine: impl Fn(&B) -> Affine<C>,
        scalar_mul: impl Fn(&Projective<C>, C::ScalarField) -> Projective<C>,
    ) -> Projective<C> {
        let mut terms = points
            .iter()
            .zip(self.bases)
            .zip(self.scalars.iter().zip(self.bigints))
            .zip(self.smalls)
            .filter(|(_, small)| small.is_none())
            .map(|(term, _)| term);
        if self.wide_len == 1 {
            return terms
                .next()
                .map_or_else(Projective::zero, |((_, base), (scalar, _))| {
                    scalar_mul(base, field_to_ark_fr::<F, C::ScalarField>(scalar))
                });
        }
        let terms: Vec<_> = terms
            .map(|((point, _), (_, bigint))| (to_affine(point), bigint))
            .filter(|(point, _)| !point.is_zero())
            .collect();
        let terms = terms.iter().map(|(point, bigint)| (point, *bigint));
        if self.wide_len <= straus_max_len::<C>() {
            straus_msm(terms)
        } else {
            serial_wnaf_msm(terms)
        }
    }
}

/// Computes `Σᵢ scalars[i] · to_affine(&bases[i])` over the terms whose
/// scalar is 1 or -1, with one mixed addition each, skipping all others.
fn unit_scalar_msm<C: SWCurveConfig, B: Sync>(
    bases: &[B],
    scalars: &[Option<SmallScalar>],
    to_affine: impl Fn(&B) -> Affine<C> + Sync,
) -> Projective<C> {
    let sum = |bases: &[B], scalars: &[Option<SmallScalar>]| {
        let mut acc = Bucket::<C>::ZERO;
        for (base, scalar) in bases.iter().zip(scalars) {
            let Some(SmallScalar {
                negative,
                magnitude: 1,
            }) = scalar
            else {
                continue;
            };
            let base = to_affine(base);
            if base.is_zero() {
                continue;
            }
            if *negative {
                acc -= &base;
            } else {
                acc += &base;
            }
        }
        acc
    };
    #[cfg(feature = "parallel")]
    if bases.len() >= unit_parallel_min_len::<C>() {
        let chunk_len = bases
            .len()
            .div_ceil(rayon::current_num_threads())
            .max(PARALLEL_MIN_LEN / 8);
        return bases
            .par_chunks(chunk_len)
            .zip(scalars.par_chunks(chunk_len))
            .map(|(bases, scalars)| sum(bases, scalars))
            .reduce(
                || Bucket::<C>::ZERO,
                |mut lhs, rhs| {
                    lhs += &rhs;
                    lhs
                },
            )
            .into();
    }
    sum(bases, scalars).into()
}

/// Smallest batch that [`unit_scalar_msm`] splits across rayon threads, for
/// G1 and for G2 (base field extension degree 1 and 2): the first measured
/// power of two at which the split sum, with 16 rayon threads, is more than
/// 2.5 times as fast.
#[cfg(feature = "parallel")]
const G1_UNIT_PARALLEL_MIN_LEN: usize = 1 << 11;
#[cfg(feature = "parallel")]
const G2_UNIT_PARALLEL_MIN_LEN: usize = 1 << 11;

#[cfg(feature = "parallel")]
fn unit_parallel_min_len<C: SWCurveConfig>() -> usize {
    if C::BaseField::extension_degree() == 1 {
        G1_UNIT_PARALLEL_MIN_LEN
    } else {
        G2_UNIT_PARALLEL_MIN_LEN
    }
}

/// Unsigned scalar width with an arkworks small-scalar MSM.
trait NarrowScalar: Copy + Into<u64> {
    /// `magnitude` as `Self`; callers check it fits.
    fn truncate(magnitude: u64) -> Self;

    fn msm<C: SWCurveConfig>(bases: &[Affine<C>], scalars: &[Self], serial: bool) -> Projective<C>;
}

macro_rules! impl_narrow_scalar {
    ($($ty:ty => $msm:ident),*) => {$(
        impl NarrowScalar for $ty {
            #[inline(always)]
            fn truncate(magnitude: u64) -> Self {
                magnitude as $ty
            }

            fn msm<C: SWCurveConfig>(
                bases: &[Affine<C>],
                scalars: &[Self],
                serial: bool,
            ) -> Projective<C> {
                Projective::$msm(bases, scalars, serial)
            }
        }
    )*};
}

impl_narrow_scalar!(u8 => msm_u8, u16 => msm_u16, u32 => msm_u32, u64 => msm_u64);

/// Largest number of nonzero terms that [`signed_narrow_msm`] sums with one
/// shared doubling chain instead of arkworks' bucket MSM, whose per-window
/// bucket sums dominate for few terms (measured on BN254 and BLS12-381 G1/G2
/// with 4- and 16-bit scalars: the shared chain is faster up to 32 terms and
/// slower from 64, on G1 and G2 alike).
const SHARED_DOUBLING_MAX_TERMS: usize = 32;

/// Computes `Σᵢ scalars[i] · to_affine(&bases[i])` over the terms of class
/// `width`, whose magnitudes fit in `S`: one shared doubling chain for few
/// terms, else arkworks' `S`-width MSM over the positive terms minus the one
/// over the negative terms.
fn signed_narrow_msm<C: SWCurveConfig, B, S: NarrowScalar>(
    bases: &[B],
    scalars: &[Option<SmallScalar>],
    width: Width,
    to_affine: impl Fn(&B) -> Affine<C>,
) -> Projective<C> {
    let (points, magnitudes, neg_start) =
        split_by_sign::<C, B, S>(bases, scalars, width, to_affine);
    if points.len() <= SHARED_DOUBLING_MAX_TERMS {
        let bits = magnitudes
            .iter()
            .fold(0u64, |acc, &m| acc | m.into())
            .bit_width();
        return shared_doubling_msm(&points, &magnitudes, neg_start, bits);
    }
    let serial = points.len() < PARALLEL_MIN_LEN;
    let (pos_points, neg_points) = points.split_at(neg_start);
    let (pos_magnitudes, neg_magnitudes) = magnitudes.split_at(neg_start);
    let pos = S::msm(pos_points, pos_magnitudes, serial);
    if neg_points.is_empty() {
        pos
    } else {
        pos - S::msm(neg_points, neg_magnitudes, serial)
    }
}

/// MSB-first binary MSM over `bits`-bit magnitudes with one doubling chain:
/// terms before `neg_start` are added and the rest subtracted.
fn shared_doubling_msm<C: SWCurveConfig, S: NarrowScalar>(
    points: &[Affine<C>],
    magnitudes: &[S],
    neg_start: usize,
    bits: u32,
) -> Projective<C> {
    let mut acc = Bucket::<C>::ZERO;
    for bit in (0..bits).rev() {
        acc.double_in_place();
        for (i, (point, &magnitude)) in points.iter().zip(magnitudes).enumerate() {
            if (magnitude.into() >> bit) & 1 == 1 {
                if i < neg_start {
                    acc += point;
                } else {
                    acc -= point;
                }
            }
        }
    }
    acc.into()
}

/// Collects the affine base and magnitude of every term of class `width`
/// with a nonzero base, positive scalars first, and returns the index of the
/// first negative one.
fn split_by_sign<C: SWCurveConfig, B, S: NarrowScalar>(
    bases: &[B],
    scalars: &[Option<SmallScalar>],
    width: Width,
    to_affine: impl Fn(&B) -> Affine<C>,
) -> (Vec<Affine<C>>, Vec<S>, usize) {
    let mut points = Vec::with_capacity(bases.len());
    let mut magnitudes = Vec::with_capacity(bases.len());
    let mut neg_points = Vec::with_capacity(bases.len());
    let mut neg_magnitudes = Vec::with_capacity(bases.len());
    for (base, &scalar) in bases.iter().zip(scalars) {
        let Some(scalar) = scalar.filter(|&s| Width::of(Some(s)) == width) else {
            continue;
        };
        let point = to_affine(base);
        if point.is_zero() {
            continue;
        }
        let magnitude = S::truncate(scalar.magnitude);
        if scalar.negative {
            neg_points.push(point);
            neg_magnitudes.push(magnitude);
        } else {
            points.push(point);
            magnitudes.push(magnitude);
        }
    }
    let neg_start = points.len();
    points.append(&mut neg_points);
    magnitudes.append(&mut neg_magnitudes);
    (points, magnitudes, neg_start)
}

/// Largest full-width batch that [`straus_msm`] handles, for G1 and for G2
/// (base field extension degree 1 and 2). Above it [`serial_wnaf_msm`] is
/// faster: measured on BN254 and BLS12-381, Straus wins through 17 terms on
/// both groups, ties at 24, and loses from 32 terms on G2 and 33 on G1.
const G1_STRAUS_MAX_LEN: usize = 32;
const G2_STRAUS_MAX_LEN: usize = 24;

fn straus_max_len<C: SWCurveConfig>() -> usize {
    if C::BaseField::extension_degree() == 1 {
        G1_STRAUS_MAX_LEN
    } else {
        G2_STRAUS_MAX_LEN
    }
}

/// Smallest full-width batch that [`msm`] hands to arkworks' rayon-parallel
/// `msm_bigint` instead of [`serial_wnaf_msm`], for G1 and for G2 (base field
/// extension degree 1 and 2). On BN254 with 16 rayon threads and load
/// averages of 8 to 19, `msm_bigint` after one inversion per point beat
/// [`serial_wnaf_msm`] from 64 terms on G1 (559–595 µs against 631–652 µs)
/// and 32 on G2 (887–965 µs against 1,208–1,283 µs), and lost at 33 terms
/// on G1 (437–454 µs against 395–409 µs).
const G1_PARALLEL_MSM_MIN_LEN: usize = 1 << 6;
const G2_PARALLEL_MSM_MIN_LEN: usize = 1 << 5;

fn parallel_msm_min_len<C: SWCurveConfig>() -> usize {
    if C::BaseField::extension_degree() == 1 {
        G1_PARALLEL_MSM_MIN_LEN
    } else {
        G2_PARALLEL_MSM_MIN_LEN
    }
}

/// Serial bucket (Pippenger) MSM over signed `c`-bit window digits, with
/// `2^(c-1)` buckets per window.
///
/// Arkworks' `msm_bigint` sorts the scalars by width class and runs its
/// windows as rayon jobs even for a few dozen terms, where the thread
/// dispatch costs more than the additions it spreads.
fn serial_wnaf_msm<'a, C: SWCurveConfig>(
    terms: impl IntoIterator<Item = (&'a Affine<C>, &'a ScalarBigInt<C>)>,
) -> Projective<C> {
    let terms: Vec<_> = terms
        .into_iter()
        .filter(|(base, scalar)| !base.is_zero() && !scalar.is_zero())
        .collect();
    let len = terms.len();
    // Canonical scalars are below 2^bits. One window more than that width
    // needs whenever `c` divides it: the top window then has a clear high
    // bit, so its digit, carry included, is at most 2^(c-1).
    let bits = C::ScalarField::MODULUS_BIT_SIZE as usize + 1;
    let c = bucket_window_bits(len, bits);
    let windows = bits.div_ceil(c);
    // Window-major: the digits of window `w` are `digits[w * len..][..len]`.
    let mut digits = vec![0i32; windows * len];
    for (i, (_, scalar)) in terms.iter().enumerate() {
        let slots = digits.iter_mut().skip(i).step_by(len.max(1));
        for (slot, digit) in slots.zip(signed_digits(*scalar, c, windows)) {
            *slot = digit;
        }
    }
    let mut buckets = vec![Bucket::<C>::ZERO; 1 << (c - 1)];
    let mut acc = Bucket::<C>::ZERO;
    for window_digits in digits.chunks_exact(len.max(1)).rev() {
        for _ in 0..c {
            acc.double_in_place();
        }
        buckets.fill(Bucket::<C>::ZERO);
        for (&digit, (base, _)) in window_digits.iter().zip(&terms) {
            if let Some(bucket) = buckets.get_mut(digit.unsigned_abs().wrapping_sub(1) as usize) {
                if digit > 0 {
                    *bucket += *base;
                } else {
                    *bucket -= *base;
                }
            }
        }
        // Σ_k k · buckets[k - 1] as a running suffix sum.
        let mut running = Bucket::<C>::ZERO;
        for bucket in buckets.iter().rev() {
            running += bucket;
            acc += &running;
        }
    }
    acc.into()
}

/// Window width minimizing the estimated cost over `bits.div_ceil(c)`
/// windows of `len` mixed additions plus `2^c` bucket-sum additions each.
fn bucket_window_bits(len: usize, bits: usize) -> usize {
    (2..=16)
        .min_by_key(|&c| bits.div_ceil(c) * (len + (1 << c)))
        .unwrap_or(2)
}

/// Signed base-`2^c` digits of `scalar`, least significant first: every
/// digit but the last lies in `[-2^(c-1), 2^(c-1))` and passes a carry up.
/// The last digit takes the final carry unchanged, so it lies in
/// `[0, 2^(c-1)]` when `scalar < 2^((windows - 1) · c + c - 1)`.
fn signed_digits<B: BigInteger>(
    scalar: &B,
    c: usize,
    windows: usize,
) -> impl Iterator<Item = i32> + '_ {
    let limbs = scalar.as_ref();
    let mask = (1u64 << c) - 1;
    let mut carry = 0u64;
    (0..windows).map(move |window| {
        let bit = window * c;
        let (limb, shift) = (bit / 64, bit % 64);
        let low = limbs.get(limb).map_or(0, |l| l >> shift);
        let high = match shift {
            0 => 0,
            _ => limbs.get(limb + 1).map_or(0, |l| l << (64 - shift)),
        };
        let value = ((low | high) & mask) + carry;
        carry = u64::from(window + 1 < windows && value > mask >> 1);
        (value as i64 - ((carry << c) as i64)) as i32
    })
}

const STRAUS_WINDOW_BITS: usize = 4;

/// Serial interleaved fixed-window (Straus) MSM: one shared doubling chain
/// over an XYZZ accumulator, adding affine multiples `1..2^4` of each base
/// with mixed additions. Every base must be nonzero.
///
/// For a few terms this beats arkworks' `msm_bigint`, which sorts, buckets
/// and (with `ark-ec/parallel`) dispatches rayon jobs per window regardless
/// of size.
fn straus_msm<'a, C: SWCurveConfig, B: 'a>(
    terms: impl IntoIterator<Item = (&'a B, &'a ScalarBigInt<C>)>,
) -> Projective<C>
where
    Projective<C>: AddAssign<&'a B>,
{
    const TABLE_LEN: usize = (1 << STRAUS_WINDOW_BITS) - 1;
    let terms: Vec<_> = terms.into_iter().collect();
    let mut multiples = Vec::with_capacity(terms.len() * TABLE_LEN);
    for &(base, _) in &terms {
        let mut multiple = Projective::<C>::zero();
        for _ in 0..TABLE_LEN {
            multiple += base;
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

        /// `Validate::Yes` checks the curve equation and prime-order subgroup
        /// membership. `Validate::No` (`deserialize_compressed_unchecked`,
        /// `deserialize_uncompressed_unchecked`) still checks the curve
        /// equation but not subgroup membership, so the caller must trust the
        /// source or call `Valid::check` before any group arithmetic:
        /// `scalar_mul` (GLV/GLS), `msm` (Straus and bucket MSMs) and every
        /// other routine assume an order-r point and give inconsistent results
        /// off the subgroup.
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
                    _ => Self($crate::ec::ark_wrapper::msm(
                        Self::as_inner_slice(bases),
                        scalars,
                        $scalar_mul,
                    )),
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
/// implements `CanonicalDeserialize`/`Valid`, and `into_inner = true` adds an
/// inherent `into_inner`; BN254 passes `false` to both to keep its public API
/// unchanged.
macro_rules! impl_jolt_gt_wrapper {
    (@into_inner false, $wrapper:ident, $fq12:ty) => {};
    (@into_inner true, $wrapper:ident, $fq12:ty) => {
        impl $wrapper {
            #[inline(always)]
            pub fn into_inner(self) -> $fq12 {
                self.0
            }
        }
    };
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
        into_inner = $into_inner:tt,
        $doc:literal
    ) => {
        #[doc = $doc]
        #[derive(Clone, Copy, Eq, PartialEq)]
        #[repr(transparent)]
        pub struct $wrapper(pub(crate) $fq12);

        $crate::ec::ark_wrapper::impl_jolt_gt_wrapper!(@into_inner $into_inner, $wrapper, $fq12);

        impl $wrapper {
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
