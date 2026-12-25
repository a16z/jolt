use core::{cmp::Ordering, fmt::Debug, marker::PhantomData};

use ark_ff::{BigInt, Fp, MontBackend, MontConfig, PRECOMP_TABLE_SIZE};
use num_traits::Zero;

use crate::{signed::S256, Accumulator, Limbs, Ring};

const N: usize = 4;
type InnerFr<C> = Fp<MontBackend<C, N>, N>;

pub trait Scalar: Ring + From<InnerFr<Self::Config>> + Into<InnerFr<Self::Config>> {
    type Config: SmallScalarLayout;

    #[inline(always)]
    fn montgomery(self) -> InnerFr<Self::Config> {
        self.into()
    }

    #[inline(always)]
    fn limbs(self) -> [u64; N] {
        self.montgomery().0 .0
    }
}

#[inline(always)]
const fn mac_with_carry(a: u64, b: u64, c: u64, carry: &mut u64) -> u64 {
    let tmp = (a as u128) + (b as u128) * (c as u128) + (*carry as u128);
    *carry = (tmp >> 64) as u64;
    tmp as u64
}

#[inline(always)]
fn adc(a: &mut u64, b: u64, carry: u64) -> u64 {
    let tmp = (*a as u128) + (b as u128) + (carry as u128);
    *a = tmp as u64;
    (tmp >> 64) as u64
}

#[inline(always)]
fn sbb(a: &mut u64, b: u64, borrow: u64) -> u64 {
    let tmp = (1u128 << 64) + (*a as u128) - (b as u128) - (borrow as u128);
    *a = tmp as u64;
    u64::from(tmp >> 64 == 0)
}

pub trait Precomputed: MontConfig<N> {
    const SMALL: &'static [InnerFr<Self>; PRECOMP_TABLE_SIZE];
}

#[inline(always)]
fn compare_4(a: [u64; N], b: [u64; N]) -> Ordering {
    let mut i = N;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return if a[i] > b[i] {
                Ordering::Greater
            } else {
                Ordering::Less
            };
        }
    }
    Ordering::Equal
}

/// The low four limbs of a subtraction, with the borrow discarded.
#[inline(always)]
fn sub_4(a: [u64; N], b: [u64; N]) -> [u64; N] {
    let mut result = a;
    let mut borrow = 0u64;
    borrow = sbb(&mut result[0], b[0], borrow);
    borrow = sbb(&mut result[1], b[1], borrow);
    borrow = sbb(&mut result[2], b[2], borrow);
    let _ = sbb(&mut result[3], b[3], borrow);
    result
}

/// Reduces a Barrett intermediate below 4p. With two spare bits the
/// whole intermediate fits in four limbs. With one spare bit only 2p
/// fits, and the intermediate can carry past it into the fifth limb.
#[inline(always)]
fn barrett_cond_subtract<C: MontConfig<N>>(r_tmp: BigInt<5>) -> BigInt<N> {
    let [r0, r1, r2, r3, hi] = r_tmp.0;
    let lo = [r0, r1, r2, r3];
    let (p2, hi2) = C::MODULUS_TIMES_2_NPLUS1;
    let (p3, hi3) = C::MODULUS_TIMES_3_NPLUS1;
    let at_least_2p = if C::MODULUS_NUM_SPARE_BITS >= 2 {
        compare_4(lo, p2) != Ordering::Less
    } else {
        compare_5((lo, hi), (p2, hi2)) != Ordering::Less
    };
    // The selected difference lies in [0, p), so its high limb is zero.
    if at_least_2p {
        let at_least_3p = if C::MODULUS_NUM_SPARE_BITS >= 2 {
            compare_4(lo, p3) != Ordering::Less
        } else {
            compare_5((lo, hi), (p3, hi3)) != Ordering::Less
        };
        if at_least_3p {
            BigInt(sub_4(lo, p3))
        } else {
            BigInt(sub_4(lo, p2))
        }
    } else if (C::MODULUS_NUM_SPARE_BITS == 0 && hi != 0)
        || compare_4(lo, C::MODULUS.0) != Ordering::Less
    {
        BigInt(sub_4(lo, C::MODULUS.0))
    } else {
        BigInt(lo)
    }
}

#[inline(always)]
fn compare_5(a: ([u64; N], u64), b: ([u64; N], u64)) -> Ordering {
    a.1.cmp(&b.1).then_with(|| compare_4(a.0, b.0))
}

const fn barrett_reciprocal_is_bounded(modulus: BigInt<N>, mu: u64) -> bool {
    let [p0, p1, p2, p3] = modulus.0;
    let mut carry = 0;
    let mut product = BigInt([
        mac_with_carry(0, p0, mu, &mut carry),
        mac_with_carry(0, p1, mu, &mut carry),
        mac_with_carry(0, p2, mu, &mut carry),
        mac_with_carry(0, p3, mu, &mut carry),
        carry,
    ]);
    let mut shift = modulus.const_num_bits() - 64;
    while shift != 0 {
        product = product.const_shr();
        shift -= 1;
    }
    let [lo, hi, ..] = product.0;
    let scaled_product = (hi as u128) << 64 | lo as u128;

    // For n = 2^k and B = 2^64, this difference is ceil((n*B/2 - mu*p)/(n/B)).
    // Bounding it by B-1-mu gives a total error below one since n/(2p) < (mu+1)/B.
    match (1u128 << 127).checked_sub(scaled_product) {
        Some(error) => error != 0 && error <= (!mu) as u128,
        None => false,
    }
}

/// One Barrett step on c < p * 2^64 using the arkworks reciprocal for 2p.
/// For k = bit_length(p) and mu = floor(2^(k+63) / p), the error before
/// rounding the estimated quotient down is bounded by
/// 2^k / (2p) + (2^(k+63) - mu*p) / 2^k. The compile-time check keeps
/// this below one, leaving a remainder below 4p after rounding.
#[inline(always)]
fn barrett_reduce_5_to_4<C: MontConfig<N>>(c: BigInt<5>) -> BigInt<N> {
    const {
        assert!(
            barrett_reciprocal_is_bounded(C::MODULUS, C::BARRETT_MU),
            "Barrett reciprocal can leave a remainder at or above 4p"
        );
    }
    let tilde_c: u64 = if C::MODULUS_HAS_SPARE_BIT {
        (c.0[N] << C::MODULUS_NUM_SPARE_BITS) + (c.0[N - 1] >> (64 - C::MODULUS_NUM_SPARE_BITS))
    } else {
        c.0[N]
    };
    let m: u64 = ((tilde_c as u128 * C::BARRETT_MU as u128) >> 64) as u64;

    let (m2p_lo, m2p_hi) = C::MODULUS_TIMES_2_NPLUS1;
    if C::MODULUS_HAS_SPARE_BIT {
        // 2p fits in four limbs and its low limb is nonzero because p is odd.
        // Add m*(-2p) modulo 2^320 to fuse the product and subtraction.
        let [p0, p1, p2, p3] = m2p_lo;
        let [c0, c1, c2, c3, c4] = c.0;
        let mut carry = 0;
        let r0 = mac_with_carry(c0, p0.wrapping_neg(), m, &mut carry);
        let r1 = mac_with_carry(c1, !p1, m, &mut carry);
        let r2 = mac_with_carry(c2, !p2, m, &mut carry);
        let r3 = mac_with_carry(c3, !p3, m, &mut carry);
        let r4 = c4.wrapping_add(carry).wrapping_sub(m);
        return barrett_cond_subtract::<C>(BigInt([r0, r1, r2, r3, r4]));
    }
    let mut m2p = BigInt([m2p_lo[0], m2p_lo[1], m2p_lo[2], m2p_lo[3], m2p_hi]);
    let mut carry = 0u64;
    for limb in &mut m2p.0 {
        let prod = (*limb as u128) * (m as u128) + (carry as u128);
        *limb = prod as u64;
        carry = (prod >> 64) as u64;
    }
    let mut r_tmp = c.0;
    let mut borrow = 0u64;
    for (r, &sub) in r_tmp.iter_mut().zip(m2p.0.iter()) {
        borrow = sbb(r, sub, borrow);
    }
    debug_assert!(borrow == 0, "borrow in Barrett c - m*2p");

    barrett_cond_subtract::<C>(BigInt(r_tmp))
}

/// N Montgomery reduction steps on a buffer of L >= 2N limbs; returns the
/// final carry.
#[inline(always)]
fn montgomery_reduce_in_place<C: MontConfig<N>, const L: usize>(limbs: &mut [u64; L]) -> u64 {
    let mut carry2 = 0u64;
    for i in 0..N {
        let tmp = limbs[i].wrapping_mul(C::INV);
        let mut carry = 0u64;
        let _ = mac_with_carry(limbs[i], tmp, C::MODULUS.0[0], &mut carry);
        for j in 1..N {
            limbs[i + j] = mac_with_carry(limbs[i + j], tmp, C::MODULUS.0[j], &mut carry);
        }
        carry2 = adc(&mut limbs[i + N], carry, carry2);
    }
    carry2
}

/// Montgomery reduce an L-limb integer (L >= 2N) to a field element.
///
/// For L > 2N the tail is first folded down via Barrett, then the standard
/// N-step Montgomery REDC runs.
#[inline(always)]
fn from_montgomery_reduce<C: MontConfig<N>, const L: usize>(unreduced: BigInt<L>) -> InnerFr<C> {
    debug_assert!(L >= 2 * N, "montgomery_reduce requires L >= 2N");
    let mut buf = unreduced.0;

    if L > 2 * N {
        let mut acc = [0u64; N];
        let mut i = L;
        while i > N {
            i -= 1;
            let c5 = BigInt([buf[i], acc[0], acc[1], acc[2], acc[3]]);
            acc = barrett_reduce_5_to_4::<C>(c5).0;
        }
        buf[N..2 * N].copy_from_slice(&acc);
        for slot in &mut buf[2 * N..L] {
            *slot = 0;
        }
    }

    let carry = montgomery_reduce_in_place::<C, L>(&mut buf);

    let mut result_limbs = [0u64; N];
    result_limbs.copy_from_slice(&buf[N..2 * N]);
    let mut result = Fp::new_unchecked(BigInt::<N>(result_limbs));

    let needs_sub = if C::MODULUS_HAS_SPARE_BIT {
        compare_4(result.0 .0, C::MODULUS.0) != Ordering::Less
    } else {
        carry != 0 || compare_4(result.0 .0, C::MODULUS.0) != Ordering::Less
    };
    if needs_sub {
        result.0 = BigInt(sub_4(result.0 .0, C::MODULUS.0));
    }
    result
}

#[inline(always)]
fn bigint4_mul_u64(a: &BigInt<N>, b: u64) -> BigInt<5> {
    let mut res = BigInt::<5>([0u64; 5]);
    let mut carry = 0u64;
    for i in 0..N {
        res.0[i] = mac_with_carry(0, a.0[i], b, &mut carry);
    }
    res.0[N] = carry;
    res
}

#[inline(always)]
fn bigint4_mul_u128(a: &BigInt<N>, b: u128) -> BigInt<6> {
    let (b_lo, b_hi) = (b as u64, (b >> 64) as u64);
    let mut res = BigInt::<6>([0u64; 6]);
    let mut carry = 0u64;
    for i in 0..N {
        res.0[i] = mac_with_carry(res.0[i], a.0[i], b_lo, &mut carry);
    }
    res.0[N] = carry;
    let mut carry2 = 0u64;
    for i in 0..N {
        res.0[i + 1] = mac_with_carry(res.0[i + 1], a.0[i], b_hi, &mut carry2);
    }
    res.0[N + 1] = carry2;
    res
}

#[inline(always)]
fn from_unchecked_nplus2<C: MontConfig<N>>(element: BigInt<6>) -> InnerFr<C> {
    let c1 = BigInt::<5>([
        element.0[1],
        element.0[2],
        element.0[3],
        element.0[4],
        element.0[5],
    ]);
    let r1 = barrett_reduce_5_to_4::<C>(c1);
    let c2 = BigInt([element.0[0], r1.0[0], r1.0[1], r1.0[2], r1.0[3]]);
    Fp::new_unchecked(barrett_reduce_5_to_4::<C>(c2))
}

#[inline(always)]
pub(crate) fn mul_u64<C: MontConfig<N>>(a: InnerFr<C>, b: u64) -> InnerFr<C> {
    if b == 0 || Zero::is_zero(&a) {
        return InnerFr::<C>::zero();
    }
    if b == 1 {
        return a;
    }
    Fp::new_unchecked(barrett_reduce_5_to_4::<C>(bigint4_mul_u64(&a.0, b)))
}

#[inline(always)]
pub(crate) fn mul_u128<C: MontConfig<N>>(a: InnerFr<C>, b: u128) -> InnerFr<C> {
    if b >> 64 == 0 {
        mul_u64(a, b as u64)
    } else {
        from_unchecked_nplus2(bigint4_mul_u128(&a.0, b))
    }
}

#[inline(always)]
pub(crate) fn from_u64<C: Precomputed>(n: u64) -> InnerFr<C> {
    if n < PRECOMP_TABLE_SIZE as u64 {
        C::SMALL[n as usize]
    } else {
        mul_u64(Fp::new_unchecked(C::R), n)
    }
}

#[inline(always)]
pub(crate) fn from_u128<C: Precomputed>(n: u128) -> InnerFr<C> {
    if n < PRECOMP_TABLE_SIZE as u128 {
        C::SMALL[n as usize]
    } else {
        mul_u128(Fp::new_unchecked(C::R), n)
    }
}

/// Deferred sum of 4×4 Montgomery products.
///
/// For a 255-bit modulus, each product is below p² < 2^510, and an
/// aligned add is below p * 2^256 < 2^511. Each u128 slot receives at most
/// seven u64 contributions per operation, giving at least 2^61 operations
/// of headroom across merges. Their sum is below 2^572 and fits in nine limbs.
#[derive(Clone, Copy)]
pub struct WideAccumulator<F> {
    slots: [u128; 8],
    field: PhantomData<fn() -> F>,
}

/// Bucket layout of [`FrSmallScalarAccumulator`] for one modulus.
///
/// A 255-bit modulus leaves room in five limbs for only two products with
/// full-u64 scalars, so it uses the folding six-limb bucket. A modulus with
/// two spare bits keeps the faster five-limb bucket, whose headroom callers
/// respect (see its impl).
pub trait SmallScalarLayout: MontConfig<N> {
    type Bucket: SmallScalarBucket<Self>;
}

#[cfg(feature = "bls12-381")]
use ark_bls12_381::FrConfig as Bls12381FrConfig;
#[cfg(feature = "bn254")]
use ark_bn254::FrConfig as Bn254FrConfig;

#[cfg(feature = "bn254")]
impl SmallScalarLayout for Bn254FrConfig {
    type Bucket = Limbs<5>;
}

#[cfg(feature = "bls12-381")]
impl SmallScalarLayout for Bls12381FrConfig {
    type Bucket = Limbs<6>;
}

/// Unreduced sum of one sign's terms. Values are Montgomery limbs below p.
pub trait SmallScalarBucket<C: MontConfig<N>>: Copy + Send + Sync + Debug + Eq {
    const ZERO: Self;

    fn add_value(&mut self, value: [u64; N]);

    /// Adds `value * scalar`.
    fn add_product(&mut self, value: [u64; N], scalar: u64);

    fn merge_bucket(&mut self, other: &Self);

    /// Returns `(pos - neg) mod p`.
    fn reduce_signed(pos: Self, neg: Self) -> InnerFr<C>;
}

/// Five limbs per sign with no overflow check: each sign's sum must stay
/// below `p * 2^64` (about `2^317` for BN254) so Barrett reduction remains
/// exact without a cold overflow branch. A `u32` scalar product is below
/// `2^286`, leaving more than `2^31` terms; a single full-`u64` product
/// fits, and callers with wider scalars split them into `u32` halves. Only
/// the caller's term sizes enforce this bound.
impl<C: MontConfig<N>> SmallScalarBucket<C> for Limbs<5> {
    const ZERO: Self = Limbs::zero();

    #[inline(always)]
    fn add_value(&mut self, value: [u64; N]) {
        self.add_assign_trunc(&Limbs(value));
    }

    #[inline(always)]
    fn add_product(&mut self, value: [u64; N], scalar: u64) {
        self.add_assign_trunc(&Limbs(bigint4_mul_u64(&BigInt(value), scalar).0));
    }

    #[inline(always)]
    fn merge_bucket(&mut self, other: &Self) {
        self.add_assign_trunc(other);
    }

    #[inline(always)]
    fn reduce_signed(pos: Self, neg: Self) -> InnerFr<C> {
        const {
            assert!(
                C::MODULUS_NUM_SPARE_BITS >= 2,
                "five-limb buckets need a modulus with two spare bits"
            );
        }
        #[inline(always)]
        fn reduce_mag<C: MontConfig<N>>(magnitude: Limbs<5>) -> InnerFr<C> {
            debug_assert!(
                compare_4(
                    [
                        magnitude.0[1],
                        magnitude.0[2],
                        magnitude.0[3],
                        magnitude.0[4],
                    ],
                    C::MODULUS.0,
                ) == Ordering::Less,
                "five-limb small-scalar bucket exceeded p * 2^64"
            );
            Fp::new_unchecked(barrett_reduce_5_to_4::<C>(BigInt(magnitude.0)))
        }
        if pos >= neg {
            reduce_mag::<C>(pos.sub_trunc::<5, 5>(&neg))
        } else {
            -reduce_mag::<C>(neg.sub_trunc::<5, 5>(&pos))
        }
    }
}

/// Six limbs per sign, exact for any number of terms. For a 255-bit
/// modulus each term is below 2^319, so it carries at most one into the
/// top limb. An update folds the bucket modulo p first when the top limb
/// has its high bit set, and a merge folds both buckets first when either
/// does, so neither can overflow. Both checks are single-bit tests, keeping
/// the carry chain free of extra compares.
impl<C: MontConfig<N>> SmallScalarBucket<C> for Limbs<6> {
    const ZERO: Self = Limbs::zero();

    #[inline(always)]
    fn add_value(&mut self, value: [u64; N]) {
        reserve_update::<C>(self);
        let [v0, v1, v2, v3] = value;
        let s = &mut self.0;
        let mut carry = adc(&mut s[0], v0, 0);
        carry = adc(&mut s[1], v1, carry);
        carry = adc(&mut s[2], v2, carry);
        carry = adc(&mut s[3], v3, carry);
        carry = adc(&mut s[4], 0, carry);
        s[5] = s[5].wrapping_add(carry);
    }

    #[inline(always)]
    fn add_product(&mut self, value: [u64; N], scalar: u64) {
        reserve_update::<C>(self);
        let BigInt([p0, p1, p2, p3, p4]) = bigint4_mul_u64(&BigInt(value), scalar);
        let s = &mut self.0;
        let mut carry = adc(&mut s[0], p0, 0);
        carry = adc(&mut s[1], p1, carry);
        carry = adc(&mut s[2], p2, carry);
        carry = adc(&mut s[3], p3, carry);
        carry = adc(&mut s[4], p4, carry);
        s[5] = s[5].wrapping_add(carry);
    }

    #[inline(always)]
    fn merge_bucket(&mut self, other: &Self) {
        if (self.0[5] | other.0[5]) >> 63 != 0 {
            *self = merge_folded::<C>(*self, *other);
            return;
        }
        let s = &mut self.0;
        let o = &other.0;
        let mut carry = adc(&mut s[0], o[0], 0);
        carry = adc(&mut s[1], o[1], carry);
        carry = adc(&mut s[2], o[2], carry);
        carry = adc(&mut s[3], o[3], carry);
        carry = adc(&mut s[4], o[4], carry);
        s[5] = s[5].wrapping_add(o[5]).wrapping_add(carry);
    }

    #[inline(always)]
    fn reduce_signed(pos: Self, neg: Self) -> InnerFr<C> {
        #[inline(always)]
        fn reduce_mag<C: MontConfig<N>>(magnitude: Limbs<6>) -> InnerFr<C> {
            let [a, b, c, d, e, f] = magnitude.0;
            // Barrett needs a magnitude below p * 2^64.
            if f == 0 && e < C::MODULUS.0[N - 1] {
                Fp::new_unchecked(barrett_reduce_5_to_4::<C>(BigInt([a, b, c, d, e])))
            } else {
                reduce_wide_cold::<C>(a, b, c, d, e, f)
            }
        }
        if pos >= neg {
            reduce_mag::<C>(pos.sub_trunc::<6, 6>(&neg))
        } else {
            -reduce_mag::<C>(neg.sub_trunc::<6, 6>(&pos))
        }
    }
}

#[cold]
#[inline(never)]
fn reduce_wide_cold<C: MontConfig<N>>(
    a: u64,
    b: u64,
    c: u64,
    d: u64,
    e: u64,
    f: u64,
) -> InnerFr<C> {
    reduce_wide::<C>(Limbs([a, b, c, d, e, f]), 0)
}

#[inline(always)]
fn reserve_update<C: MontConfig<N>>(bucket: &mut Limbs<6>) {
    if bucket.0[5] >> 63 != 0 {
        *bucket = fold_bucket::<C>(*bucket);
    }
}

#[cold]
#[inline(never)]
fn fold_bucket<C: MontConfig<N>>(bucket: Limbs<6>) -> Limbs<6> {
    let [r0, r1, r2, r3] = reduce_wide::<C>(bucket, 0).0 .0;
    Limbs([r0, r1, r2, r3, 0, 0])
}

#[cold]
#[inline(never)]
fn merge_folded<C: MontConfig<N>>(mut bucket: Limbs<6>, other: Limbs<6>) -> Limbs<6> {
    let carry = bucket.add_with_carry(&other);
    let [r0, r1, r2, r3] = reduce_wide::<C>(bucket, u64::from(carry)).0 .0;
    Limbs([r0, r1, r2, r3, 0, 0])
}

/// Reduces the seven-limb integer `magnitude + carry * 2^384`.
#[inline]
fn reduce_wide<C: MontConfig<N>>(magnitude: Limbs<6>, carry: u64) -> InnerFr<C> {
    let [a, b, c, d, e, f] = magnitude.0;
    let BigInt([r0, r1, r2, r3]) = barrett_reduce_5_to_4::<C>(BigInt([c, d, e, f, carry]));
    from_unchecked_nplus2::<C>(BigInt([a, b, r0, r1, r2, r3]))
}

type Bucket<F> = <<F as Scalar>::Config as SmallScalarLayout>::Bucket;

/// Deferred sum of signed small-scalar products, one unreduced bucket per
/// sign. [`SmallScalarLayout`] selects the bucket width for the modulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrSmallScalarAccumulator<F: Scalar> {
    pos: Bucket<F>,
    neg: Bucket<F>,
    field: PhantomData<fn() -> F>,
}

impl<F: Scalar> Default for FrSmallScalarAccumulator<F> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            pos: <Bucket<F> as SmallScalarBucket<F::Config>>::ZERO,
            neg: <Bucket<F> as SmallScalarBucket<F::Config>>::ZERO,
            field: PhantomData,
        }
    }
}

impl<F: Scalar> FrSmallScalarAccumulator<F> {
    #[inline(always)]
    fn fmadd_magnitude(bucket: &mut Bucket<F>, value: F, scalar: u64) {
        if scalar == 0 {
            return;
        }
        if scalar == 1 {
            bucket.add_value(value.limbs());
            return;
        }
        bucket.add_product(value.limbs(), scalar);
    }
}

impl<F: Scalar> Accumulator for FrSmallScalarAccumulator<F> {
    type Element = F;

    #[inline(always)]
    fn add(&mut self, value: F) {
        self.pos.add_value(value.limbs());
    }

    #[inline(always)]
    fn merge(&mut self, other: Self) {
        self.pos.merge_bucket(&other.pos);
        self.neg.merge_bucket(&other.neg);
    }

    #[inline(always)]
    fn reduce(self) -> F {
        F::from(Bucket::<F>::reduce_signed(self.pos, self.neg))
    }

    #[inline(always)]
    fn fmadd(&mut self, a: F, b: F) {
        self.add(a * b);
    }

    #[inline(always)]
    fn fmadd_u64(&mut self, value: F, scalar: u64) {
        Self::fmadd_magnitude(&mut self.pos, value, scalar);
    }

    #[inline(always)]
    fn fmadd_i64(&mut self, value: F, scalar: i64) {
        let magnitude = scalar.unsigned_abs();
        if scalar >= 0 {
            Self::fmadd_magnitude(&mut self.pos, value, magnitude);
        } else {
            Self::fmadd_magnitude(&mut self.neg, value, magnitude);
        }
    }
}

/// Deferred sum of field elements times signed 256-bit integers.
///
/// An S256 magnitude can use all 256 bits, giving products below 2^511
/// for a 255-bit modulus. Each u128 slot receives at most seven u64
/// contributions per term. At least 2^61 terms per sign fit across merges,
/// with each sign normalizing to a sum below 2^572 in nine limbs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrSignedProductAccumulator<F> {
    pos: [u128; 8],
    neg: [u128; 8],
    field: PhantomData<fn() -> F>,
}

impl<F> Default for FrSignedProductAccumulator<F> {
    #[inline(always)]
    fn default() -> Self {
        Self {
            pos: [0; 8],
            neg: [0; 8],
            field: PhantomData,
        }
    }
}

impl<F: Scalar> FrSignedProductAccumulator<F> {
    #[inline(always)]
    fn fmadd_magnitude<const M: usize>(slots: &mut [u128; 8], value: F, magnitude: Limbs<M>) {
        const { assert!(M <= 4, "magnitudes wider than 256 bits overflow the slots") }
        for (i, value_limb) in value.limbs().into_iter().enumerate() {
            for (j, magnitude_limb) in magnitude.0.into_iter().enumerate() {
                let product = (value_limb as u128) * (magnitude_limb as u128);
                slots[i + j] += (product as u64) as u128;
                slots[i + j + 1] += ((product >> 64) as u64) as u128;
            }
        }
    }

    #[inline(always)]
    fn fmadd_unsigned(&mut self, value: F, scalar: u64) {
        Self::fmadd_magnitude(&mut self.pos, value, Limbs::<1>::from_u64(scalar));
    }
}

impl<F: Scalar> Accumulator for FrSignedProductAccumulator<F> {
    type Element = F;

    #[inline(always)]
    fn add(&mut self, value: F) {
        self.fmadd_unsigned(value, 1);
    }

    #[inline(always)]
    fn merge(&mut self, other: Self) {
        for (lhs, rhs) in self.pos.iter_mut().zip(other.pos) {
            *lhs += rhs;
        }
        for (lhs, rhs) in self.neg.iter_mut().zip(other.neg) {
            *lhs += rhs;
        }
    }

    #[inline]
    fn reduce(self) -> F {
        let pos = normalize(self.pos);
        let neg = normalize(self.neg);
        let correction = F::from(Fp::new_unchecked(F::Config::R2));
        let reduced = if pos >= neg {
            F::from(from_montgomery_reduce::<F::Config, _>(BigInt(
                Limbs(pos.0).sub_trunc::<9, 9>(&Limbs(neg.0)).0,
            )))
        } else {
            -F::from(from_montgomery_reduce::<F::Config, _>(BigInt(
                Limbs(neg.0).sub_trunc::<9, 9>(&Limbs(pos.0)).0,
            )))
        };
        reduced * correction
    }

    #[inline(always)]
    fn fmadd(&mut self, a: F, b: F) {
        self.add(a * b);
    }

    #[inline(always)]
    fn fmadd_u64(&mut self, value: F, scalar: u64) {
        self.fmadd_unsigned(value, scalar);
    }

    #[inline(always)]
    fn fmadd_i64(&mut self, value: F, scalar: i64) {
        let magnitude = Limbs::<1>::from_u64(scalar.unsigned_abs());
        if scalar >= 0 {
            Self::fmadd_magnitude(&mut self.pos, value, magnitude);
        } else {
            Self::fmadd_magnitude(&mut self.neg, value, magnitude);
        }
    }

    #[inline(always)]
    fn fmadd_i128(&mut self, value: F, scalar: i128) {
        let value = if scalar < 0 { -value } else { value };
        let magnitude = scalar.unsigned_abs();
        Self::fmadd_magnitude(
            &mut self.pos,
            value,
            Limbs([magnitude as u64, (magnitude >> 64) as u64]),
        );
    }

    #[inline(always)]
    fn fmadd_signed_u64(&mut self, value: F, magnitude: u64, is_positive: bool) {
        let magnitude = Limbs::<1>::from_u64(magnitude);
        if is_positive {
            Self::fmadd_magnitude(&mut self.pos, value, magnitude);
        } else {
            Self::fmadd_magnitude(&mut self.neg, value, magnitude);
        }
    }

    #[inline(always)]
    fn fmadd_s256(&mut self, value: F, scalar: &S256) {
        if scalar.magnitude.is_zero() {
            return;
        }
        if scalar.is_positive {
            Self::fmadd_magnitude(&mut self.pos, value, scalar.magnitude);
        } else {
            Self::fmadd_magnitude(&mut self.neg, value, scalar.magnitude);
        }
    }
}

impl<F> Default for WideAccumulator<F> {
    #[inline]
    fn default() -> Self {
        Self {
            slots: [0; 8],
            field: PhantomData,
        }
    }
}

#[inline]
fn normalize(slots: [u128; 8]) -> BigInt<9> {
    let mut out = [0u64; 9];
    let mut carry = 0u128;
    for (index, slot) in slots.into_iter().enumerate() {
        let (sum, overflow) = slot.overflowing_add(carry);
        out[index] = sum as u64;
        carry = (sum >> 64) + ((overflow as u128) << 64);
    }
    out[8] = carry as u64;
    BigInt(out)
}

impl<F: Scalar> Accumulator for WideAccumulator<F> {
    type Element = F;

    /// Adds `value` in four limb additions instead of a full 4×4 `fmadd` by
    /// `one()`. The slots hold products of Montgomery forms, so a plain
    /// element must enter as `value * R`. Since `2^256 = R (mod p)`, placing
    /// the element limbs at positions 4 through 7 contributes exactly that
    /// value, and [`Accumulator::reduce`] folds the high limbs modulo `p`.
    #[inline(always)]
    fn add(&mut self, value: F) {
        for (slot, limb) in self.slots[4..].iter_mut().zip(value.limbs()) {
            *slot += limb as u128;
        }
    }

    #[inline(always)]
    fn merge(&mut self, other: Self) {
        for (lhs, rhs) in self.slots.iter_mut().zip(other.slots) {
            *lhs += rhs;
        }
    }

    fn reduce(self) -> F {
        F::from(from_montgomery_reduce::<F::Config, _>(normalize(
            self.slots,
        )))
    }

    #[inline(always)]
    fn fmadd(&mut self, a: F, b: F) {
        let (a, b) = (a.limbs(), b.limbs());
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                let product = (ai as u128) * (bj as u128);
                self.slots[i + j] += (product as u64) as u128;
                self.slots[i + j + 1] += ((product >> 64) as u64) as u128;
            }
        }
    }

    /// One Barrett round beats the default's `from_u64` conversion plus a
    /// full 4×4 limb product.
    #[inline(always)]
    fn fmadd_u64(&mut self, value: F, scalar: u64) {
        self.add(F::from(mul_u64(value.montgomery(), scalar)));
    }

    #[inline(always)]
    fn fmadd_u128(&mut self, value: F, scalar: u128) {
        self.add(F::from(mul_u128(value.montgomery(), scalar)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{BigInteger, UniformRand};
    use num_bigint::BigUint;
    use num_traits::One;
    use rand::{Rng, SeedableRng};
    use rand_chacha::ChaCha20Rng;

    fn spread<F: Scalar>(seed: u64) -> F {
        let a = F::from_u64(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let b = F::from_u64(seed.wrapping_mul(0xBF58_476D_1CE4_E5B9) | 1);
        a * b * b + a
    }

    fn s256_to_fr<F: Scalar>(value: &S256) -> F {
        let mut magnitude = F::zero();
        for limb in value.magnitude_limbs().into_iter().rev() {
            magnitude = magnitude.mul_pow_2(64) + F::from_u64(limb);
        }
        if value.is_positive {
            magnitude
        } else {
            -magnitude
        }
    }

    fn accumulator_add_matches_fmadd_by_one<F: Scalar>() {
        for seed in 0..100u64 {
            let value = spread::<F>(seed);
            let a = spread::<F>(seed + 1000);
            let b = spread::<F>(seed + 2000);

            let mut via_add = WideAccumulator::default();
            via_add.fmadd(a, b);
            via_add.add(value);

            let mut via_fmadd = WideAccumulator::default();
            via_fmadd.fmadd(a, b);
            via_fmadd.fmadd(value, <F as One>::one());

            assert_eq!(via_add.reduce(), via_fmadd.reduce());
            assert_eq!(via_add.reduce(), a * b + value);
        }
    }

    fn accumulator_repeated_add_reduces_exactly<F: Scalar>() {
        let mut acc = WideAccumulator::default();
        let mut expected = F::from_u64(0);
        for seed in 0..1000u64 {
            let value = spread::<F>(seed);
            acc.add(value);
            expected += value;
        }
        assert_eq!(acc.reduce(), expected);
    }

    fn small_scalar_accumulator_reduces_signed_terms<F: Scalar>() {
        let mut left = FrSmallScalarAccumulator::default();
        left.fmadd_u64(F::from_u64(3), 16);
        left.fmadd_i64(F::from_u64(5), -7);

        let mut right = FrSmallScalarAccumulator::default();
        right.add(F::from_u64(11));
        right.fmadd_i64(F::from_u64(9), -13);
        right.fmadd_u64(F::from_u64(2), 7);

        left.merge(right);
        assert_eq!(left.reduce(), -F::from_u64(79));
    }

    fn small_scalar_accumulator_reduces_full_width_sums_and_merges<F: Scalar>() {
        let mut limbs = F::Config::MODULUS;
        assert!(!limbs.sub_with_borrow(&BigInt::from(1u64)));
        let value = InnerFr::<F::Config>::new_unchecked(limbs);
        let x = F::from(value);
        let positive_term = value * InnerFr::<F::Config>::from(u64::MAX);
        let negative_term = value * InnerFr::<F::Config>::from(i64::MIN);
        let mut positive = FrSmallScalarAccumulator::default();
        let mut negative = FrSmallScalarAccumulator::default();
        let mut mixed = FrSmallScalarAccumulator::default();

        // Five-limb buckets require sums below `p * 2^64` (one full-`u64`
        // product or two `i64::MIN` products fit). Six-limb buckets fold past
        // 2^320 and hold any number of full-`u64` terms.
        let five_limb = F::Config::MODULUS_NUM_SPARE_BITS >= 2;
        let max_steps = if five_limb { 1 } else { 12 };
        for steps in 1..=max_steps {
            positive.fmadd_u64(x, u64::MAX);
            negative.fmadd_i64(x, i64::MIN);
            mixed.fmadd_u64(x, u64::MAX);
            mixed.fmadd_i64(x, i64::MIN);
            let count = InnerFr::<F::Config>::from(steps);
            for (idx, (acc, term)) in [
                (positive, positive_term),
                (negative, negative_term),
                (mixed, positive_term + negative_term),
            ]
            .into_iter()
            .enumerate()
            {
                let expected = count * term;
                assert_eq!(acc.reduce().montgomery(), expected);

                if !five_limb || idx > 0 {
                    let mut merged = acc;
                    merged.merge(acc);
                    assert_eq!(merged.reduce().montgomery(), expected + expected);
                }
            }
        }
    }

    #[cfg(feature = "bls12-381")]
    fn small_scalar_accumulator_reduces_beyond_six_limbs<F: Scalar>()
    where
        F::Config: SmallScalarLayout<Bucket = Limbs<6>>,
    {
        use ark_ff::PrimeField;

        let raw = BigInt([u64::MAX; 6]);
        let radix_inverse = InnerFr::<F::Config>::new_unchecked(BigInt::from(1u64));
        let expected =
            InnerFr::<F::Config>::from_le_bytes_mod_order(&raw.to_bytes_le()) * radix_inverse;
        let full = FrSmallScalarAccumulator::<F> {
            pos: Limbs(raw.0),
            ..FrSmallScalarAccumulator::default()
        };
        let value = InnerFr::<F::Config>::from(23u64);
        let x = F::from(value);

        let mut added = full;
        added.add(x);
        assert_eq!(added.reduce().montgomery(), expected + value);

        let mut multiplied = full;
        multiplied.fmadd_u64(x, u64::MAX);
        assert_eq!(
            multiplied.reduce().montgomery(),
            expected + value * InnerFr::<F::Config>::from(u64::MAX)
        );

        let mut merged = full;
        let mut doubled = expected;
        for _ in 0..130 {
            merged.merge(merged);
            doubled += doubled;
            assert_eq!(merged.reduce().montgomery(), doubled);
        }
    }

    fn signed_product_accumulator_reduces_and_merges<F: Scalar>() {
        let terms = [
            (F::from_u64(3), S256::from_i128(17)),
            (F::from_u64(11), S256::from_i128(-9)),
            (F::from_u64(42), S256::new([7, 5, 3, 1], true)),
            (F::from_u64(6), S256::new([u64::MAX, 19, 0, 0], false)),
        ];

        let mut left = FrSignedProductAccumulator::default();
        let mut right = FrSignedProductAccumulator::default();
        let mut expected = F::zero();
        for (index, (field, scalar)) in terms.into_iter().enumerate() {
            if index % 2 == 0 {
                left.fmadd_s256(field, &scalar);
            } else {
                right.fmadd_s256(field, &scalar);
            }
            expected += field * s256_to_fr::<F>(&scalar);
        }

        left.merge(right);
        assert_eq!(left.reduce(), expected);
    }

    fn signed_product_accumulator_i128_matches_field<F: Scalar>() {
        let mut rng = ChaCha20Rng::seed_from_u64(9);
        let mut accumulator = FrSignedProductAccumulator::default();
        let mut expected = F::zero();
        let scalars = (0..256)
            .map(|_| rng.gen::<i128>())
            .chain([i128::MIN, i128::MAX, -1, 0]);
        for (seed, scalar) in scalars.enumerate() {
            let value = spread::<F>(seed as u64);
            accumulator.fmadd_i128(value, scalar);
            expected += value * F::from_i128(scalar);
        }
        assert_eq!(accumulator.reduce(), expected);
    }

    fn kernel_matches_arkworks<C: Precomputed>() {
        let mut rng = ChaCha20Rng::seed_from_u64(7);
        for _ in 0..500 {
            let a = InnerFr::<C>::rand(&mut rng);
            let b: u64 = rng.gen();
            let c: u128 = rng.gen();
            assert_eq!(mul_u64(a, b), a * InnerFr::<C>::from(b));
            assert_eq!(mul_u128(a, c), a * InnerFr::<C>::from(c));
            assert_eq!(from_u64::<C>(b), InnerFr::<C>::from(b));
            assert_eq!(from_u128::<C>(c), InnerFr::<C>::from(c));
        }
        let boundary = PRECOMP_TABLE_SIZE as u64;
        assert_eq!(
            from_u64::<C>(boundary - 1),
            InnerFr::<C>::from(boundary - 1)
        );
        assert_eq!(from_u64::<C>(boundary), InnerFr::<C>::from(boundary));
    }

    fn montgomery_reduce_roundtrip<C: MontConfig<N>>() {
        let mut rng = ChaCha20Rng::seed_from_u64(8);
        for _ in 0..200 {
            let a = InnerFr::<C>::rand(&mut rng);
            let b = InnerFr::<C>::rand(&mut rng);
            let mut prod = BigInt::<8>([0u64; 8]);
            for (i, &ai) in a.0 .0.iter().enumerate() {
                let mut carry = 0u64;
                for (j, &bj) in b.0 .0.iter().enumerate() {
                    prod.0[i + j] = mac_with_carry(prod.0[i + j], ai, bj, &mut carry);
                }
                prod.0[i + 4] = carry;
            }
            assert_eq!(from_montgomery_reduce::<C, 8>(prod), a * b);
        }
    }
    #[expect(clippy::unwrap_used, reason = "fixture limbs fit the selected width")]
    fn fixed_limbs<const L: usize>(value: &BigUint) -> BigInt<L> {
        let mut limbs = value.to_u64_digits();
        assert!(limbs.len() <= L);
        limbs.resize(L, 0);
        BigInt(limbs.try_into().unwrap())
    }

    fn barrett_boundaries<C: MontConfig<N>>() {
        let p = BigUint::from_bytes_le(&C::MODULUS.to_bytes_le());
        let normalized = BigUint::from(1u8) << p.bits();
        let reciprocal_remainder = (&normalized << 63usize) - &p * C::BARRETT_MU;
        let twice_p = &p * 2u8;
        assert!(
            &normalized * &normalized + reciprocal_remainder * &twice_p < &normalized * &twice_p
        );

        let radix = BigUint::from(1u8) << 256usize;
        let upper = &p << 64usize;
        for boundary in [&p * 2u8, &p * 3u8, &p * 4u8, radix] {
            for value in [&boundary - 1u8, boundary.clone(), &boundary + 1u8] {
                let expected = fixed_limbs(&(&value % &p));
                let wide = fixed_limbs(&value);
                assert_eq!(barrett_reduce_5_to_4::<C>(wide), expected);
                if value < &p * 4u8 {
                    assert_eq!(barrett_cond_subtract::<C>(wide), expected);
                }
            }
        }
        let value = upper - 1u8;
        assert_eq!(
            barrett_reduce_5_to_4::<C>(fixed_limbs(&value)),
            fixed_limbs(&(&value % &p)),
        );
    }

    #[test]
    fn barrett_reciprocal_rejects_modulus_with_remainder_above_4p() {
        let modulus = BigInt([
            0x1c28_0bce_f853_8dc7,
            0xb9b3_c8ea_28eb_119b,
            0x0610_8d51_7dc5_4582,
            0x7e60_097c_e28d_48bb,
        ]);
        assert!(!barrett_reciprocal_is_bounded(
            modulus,
            0x81a5_4fa6_c0bc_8738
        ));
    }

    #[derive(MontConfig)]
    #[modulus = "115792089237316195423570985008687907853269984665640564039457584007908834671663"]
    #[generator = "3"]
    struct Secp256k1FqConfig;

    #[test]
    fn barrett_without_spare_bits() {
        barrett_boundaries::<Secp256k1FqConfig>();
        montgomery_reduce_roundtrip::<Secp256k1FqConfig>();
    }

    macro_rules! cases {
        ($ty:ty; $($case:ident),+ $(,)?) => {$(
            #[test]
            fn $case() {
                super::$case::<$ty>();
            }
        )+};
    }

    macro_rules! scalar_tests {
        ($module:ident, $field:ty, $config:ty $(, $extra:ident)*) => {
            mod $module {
                use super::*;
                cases!($field;
                    accumulator_add_matches_fmadd_by_one,
                    accumulator_repeated_add_reduces_exactly,
                    small_scalar_accumulator_reduces_signed_terms,
                    small_scalar_accumulator_reduces_full_width_sums_and_merges,
                    signed_product_accumulator_reduces_and_merges,
                    signed_product_accumulator_i128_matches_field,
                    $($extra,)*
                );
                cases!($config;
                    kernel_matches_arkworks,
                    montgomery_reduce_roundtrip,
                    barrett_boundaries,
                );
            }
        };
    }

    #[cfg(feature = "bls12-381")]
    use {crate::Bls12381Fr, ark_bls12_381::FrConfig as Bls12381Config};
    #[cfg(feature = "bn254")]
    use {crate::Fr, ark_bn254::FrConfig as Bn254Config};

    #[cfg(feature = "bn254")]
    scalar_tests!(bn254, Fr, Bn254Config);
    #[cfg(feature = "bls12-381")]
    scalar_tests!(
        bls12_381,
        Bls12381Fr,
        Bls12381Config,
        small_scalar_accumulator_reduces_beyond_six_limbs
    );
}
