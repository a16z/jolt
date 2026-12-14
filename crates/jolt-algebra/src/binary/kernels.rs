use super::arch::NativeWord;
use super::reduction::TAPS128;
use super::word::Word;

pub(super) type Unreduced64 = <NativeWord as Word>::Unreduced64;

#[inline]
pub(super) fn add128(a: u128, b: u128) -> u128 {
    NativeWord::add128(a, b)
}

// Represents t0 + t1*x^64 + t2*x^128 without extracting product lanes.
pub(super) type Unreduced128 = [NativeWord; 3];
pub(super) type Unreduced192 = [NativeWord; 3];

#[inline]
pub(super) fn multiply64(a: u64, b: u64) -> u64 {
    reduce64(product64(a, b))
}

#[inline]
pub(super) fn product64(a: u64, b: u64) -> Unreduced64 {
    product_word64(a, b).into_unreduced64()
}

#[inline]
fn product_word64(a: u64, b: u64) -> NativeWord {
    NativeWord::from_u64(a).mul_ll(NativeWord::from_u64(b))
}

#[inline]
pub(super) fn reduce64(product: Unreduced64) -> u64 {
    reduce_word64(NativeWord::from_unreduced64(product))
}

#[inline]
pub(super) fn reduce_accumulator64(product: Unreduced64) -> u64 {
    if NativeWord::SCALAR_ACCUMULATOR64 {
        super::scalar::reduce64(NativeWord::from_unreduced64(product).to_u128())
    } else {
        reduce64(product)
    }
}

#[inline]
fn reduce_word64(product: NativeWord) -> u64 {
    product.reduce64()
}

#[inline]
pub(super) fn square64(a: u64) -> u64 {
    reduce64(product64(a, a))
}

#[inline]
pub(super) fn multiply128(a: u128, b: u128) -> u128 {
    reduce128(product128(a, b))
}

#[inline]
pub(super) fn multiply128_word(a: u128, word: u64) -> u128 {
    let a = NativeWord::from_u128(a);
    let b = NativeWord::from_u64(word);
    let [low, middle] = a.word_products128(b);
    low.xor3(middle.low_to_high(), middle.tail128()).to_u128()
}

/// Precomputed scalar multiplier `t` for slice kernels, storing `[t_lo, u_lo]`
/// and `[t_hi, u_hi]` where `u = x^64 * t mod P`. Eliminates the `x^128..x^255`
/// limb so each multiply-add needs only one `tail128` fold.
#[cfg(any(
    test,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
#[derive(Clone, Copy)]
pub(super) struct PrecomputedScalar128 {
    k_lo: NativeWord,
    k_hi: NativeWord,
}

#[cfg(any(
    test,
    not(any(feature = "f128-external-mul", feature = "binary-mul-count"))
))]
impl PrecomputedScalar128 {
    #[inline]
    pub(super) fn new(scalar: u128) -> Self {
        let t = NativeWord::from_u128(scalar);
        let u = t.low_to_high() ^ t.tail128();
        Self {
            k_lo: t.zip_lo64(u),
            k_hi: t.zip_hi64(u),
        }
    }

    #[inline]
    pub(super) fn mul_add_word(self, addend: NativeWord, rhs: NativeWord) -> NativeWord {
        let low = addend.xor3(rhs.mul_ll(self.k_lo), rhs.mul_hh(self.k_lo));
        let mid = rhs.mul_ll(self.k_hi) ^ rhs.mul_hh(self.k_hi);
        low.xor3(mid.low_to_high(), mid.tail128())
    }
}

#[inline]
pub(super) fn accumulate128_word(acc: Unreduced128, a: u128, word: u64) -> Unreduced128 {
    let a = NativeWord::from_accumulator_u128(a);
    let b = NativeWord::from_accumulator_u128(u128::from(word));
    let [low, middle] = a.word_products128(b);
    [acc[0] ^ low, acc[1] ^ middle, acc[2]]
}

#[inline]
pub(super) fn product128(a: u128, b: u128) -> Unreduced128 {
    product128_with::<{ NativeWord::KARATSUBA128 }>(a, b)
}

#[inline]
fn product128_with<const KARATSUBA: bool>(a: u128, b: u128) -> Unreduced128 {
    product128_words_with::<KARATSUBA>(NativeWord::from_u128(a), NativeWord::from_u128(b))
}

#[inline]
fn product128_words_with<const KARATSUBA: bool>(a: NativeWord, b: NativeWord) -> Unreduced128 {
    if KARATSUBA {
        let t0 = a.mul_ll(b);
        let t2 = a.mul_hh(b);
        [t0, (a ^ a.swap64()).mul_ll(b ^ b.swap64()).xor3(t0, t2), t2]
    } else {
        let [low, cross0, cross1, high] = a.schoolbook128(b);
        [low, cross0 ^ cross1, high]
    }
}

#[inline]
pub(super) fn accumulate128(acc: Unreduced128, a: u128, b: u128) -> Unreduced128 {
    let a = NativeWord::from_accumulator_u128(a);
    let b = NativeWord::from_accumulator_u128(b);
    if NativeWord::KARATSUBA_ACCUMULATOR128 {
        let product = product128_words_with::<true>(a, b);
        std::array::from_fn(|i| acc[i] ^ product[i])
    } else {
        let [low, cross0, cross1, high] = a.schoolbook128(b);
        [acc[0] ^ low, acc[1].xor3(cross0, cross1), acc[2] ^ high]
    }
}

#[inline]
pub(super) fn reduce128(product: Unreduced128) -> u128 {
    reduce128_with::<false>(product)
}

#[inline]
fn reduce128_with<const SHIFT: bool>([t0, t1, t2]: Unreduced128) -> u128 {
    if SHIFT {
        const A: i32 = TAPS128[0];
        const B: i32 = TAPS128[1];
        const C: i32 = TAPS128[2];
        let low = t0 ^ t1.low_to_high();
        let high = t2 ^ t1.high_to_low();
        let carry = high.shr::<{ 64 - A }>() ^ high.shr::<{ 64 - B }>() ^ high.shr::<{ 64 - C }>();
        let first =
            high ^ high.shl::<A>() ^ high.shl::<B>() ^ high.shl::<C>() ^ carry.low_to_high();
        let overflow = carry.high_to_low();
        let second = overflow ^ overflow.shl::<A>() ^ overflow.shl::<B>() ^ overflow.shl::<C>();
        return (low ^ first ^ second).to_u128();
    }
    NativeWord::reduce128([t0, t1, t2])
}

#[cfg(not(binary_x86_gfni))]
#[inline]
pub(super) fn reduce128_products([t0, t1, t2]: Unreduced128) -> u128 {
    let t1 = t1.xor3(t2.low_to_high(), t2.tail128());
    t0.xor3(t1.low_to_high(), t1.tail128()).to_u128()
}

#[inline]
pub(super) fn square128(a: u128) -> u128 {
    let a = NativeWord::from_u128(a);
    reduce128_with::<{ NativeWord::SHIFT_SQUARE128 }>([
        a.mul_ll(a),
        NativeWord::from_u64(0),
        a.mul_hh(a),
    ])
}

#[inline]
pub(super) fn multiply192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    reduce192(product192(a, b))
}

#[inline]
pub(super) fn product192(a: [u64; 3], b: [u64; 3]) -> Unreduced192 {
    let [a0, a1, a2] = a.map(NativeWord::from_u64);
    let [b0, b1, b2] = b.map(NativeWord::from_u64);
    let d0 = a0.mul_ll(b0);
    let d1 = a1.mul_ll(b1);
    let d2 = a2.mul_ll(b2);
    let c01 = (a0 ^ a1).mul_ll(b0 ^ b1) ^ d0 ^ d1;
    let c02 = (a0 ^ a2).mul_ll(b0 ^ b2) ^ d0 ^ d2;
    let c12 = (a1 ^ a2).mul_ll(b1 ^ b2) ^ d1 ^ d2;
    // Reduce y^3 = y + 1 and y^4 = y^2 + y before the three base-field reductions.
    [d0 ^ c12, c01 ^ c12 ^ d2, d1 ^ c02 ^ d2]
}

#[inline]
pub(super) fn reduce192(product: Unreduced192) -> [u64; 3] {
    product.map(reduce_word64)
}

#[inline]
pub(super) fn square192([a0, a1, a2]: [u64; 3]) -> [u64; 3] {
    let d0 = product_word64(a0, a0);
    let d1 = product_word64(a1, a1);
    let d2 = product_word64(a2, a2);
    reduce192([d0, d2, d1 ^ d2])
}

#[inline]
pub(super) fn embed64(value: u64) -> Unreduced64 {
    NativeWord::from_u64(value).into_unreduced64()
}

#[inline]
pub(super) fn embed128(value: u128) -> Unreduced128 {
    [
        NativeWord::from_u128(value),
        NativeWord::from_u64(0),
        NativeWord::from_u64(0),
    ]
}

#[inline]
pub(super) fn embed192(value: [u64; 3]) -> Unreduced192 {
    value.map(NativeWord::from_u64)
}

#[cfg(test)]
pub(super) fn canonical64(product: Unreduced64) -> u128 {
    NativeWord::from_unreduced64(product).to_u128()
}

#[cfg(test)]
pub(super) fn canonical128(product: Unreduced128) -> [u128; 2] {
    let [t0, t1, t2] = product.map(NativeWord::to_u128);
    [t0 ^ (t1 << 64), t2 ^ (t1 >> 64)]
}

#[cfg(test)]
pub(super) fn canonical192(product: Unreduced192) -> [u128; 3] {
    product.map(NativeWord::to_u128)
}

#[cfg(test)]
pub(super) fn variants128(a: u128, b: u128) -> [([u128; 2], [u128; 2]); 2] {
    fn variant<const KARATSUBA: bool>(a: u128, b: u128) -> ([u128; 2], [u128; 2]) {
        let product = product128_with::<KARATSUBA>(a, b);
        (canonical128(product), reductions128(product))
    }
    [variant::<false>(a, b), variant::<true>(a, b)]
}

#[cfg(test)]
pub(super) fn reductions128(product: Unreduced128) -> [u128; 2] {
    [
        reduce128_with::<false>(product),
        reduce128_with::<true>(product),
    ]
}
