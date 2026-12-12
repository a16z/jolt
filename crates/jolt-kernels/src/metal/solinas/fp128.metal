#include <metal_stdlib>
using namespace metal;

// Apple Metal compilers can miscompile outlined device helper calls under
// concurrent GPU load; force-inline every Solinas helper so Metal emits no
// outlined device calls (checked by `no_production_metal_kernel_outlines_helpers`).
#define SOLINAS_INLINE inline __attribute__((always_inline))

#ifndef SOLINAS_OFFSET
#define SOLINAS_OFFSET 275u
#endif

struct SolinasFp128 {
    uint4 limb;
};

struct SolinasWide256 {
    uint limb[8];
};

struct SolinasSum160 {
    uint limb[5];
};

struct SolinasWide288 {
    uint limb[9];
};

struct SolinasCorrection {
    SolinasFp128 value;
    uint carry;
};

struct SolinasHalfWidthWide192 {
    uint limb[6];
};

SOLINAS_INLINE SolinasFp128 solinas_zero() {
    SolinasFp128 result;
    for (uint i = 0; i < 4; i++) {
        result.limb[i] = 0;
    }
    return result;
}

SOLINAS_INLINE SolinasFp128 solinas_select(bool take_lhs, SolinasFp128 lhs, SolinasFp128 rhs) {
    SolinasFp128 result;
    uint mask = take_lhs ? 0xffffffffu : 0u;
    for (uint i = 0; i < 4; i++) {
        result.limb[i] = (lhs.limb[i] & mask) | (rhs.limb[i] & ~mask);
    }
    return result;
}

SOLINAS_INLINE SolinasCorrection solinas_add_offset(SolinasFp128 value) {
    SolinasCorrection result;
    uint low = value.limb.x + SOLINAS_OFFSET;
    bool carry_x = low < value.limb.x;
    bool carry_y = carry_x & (value.limb.y == 0xffffffffu);
    bool carry_z = carry_y & (value.limb.z == 0xffffffffu);
    result.value.limb = uint4(low, value.limb.y + uint(carry_x),
                             value.limb.z + uint(carry_y), value.limb.w + uint(carry_z));
    result.carry = uint(carry_z & (value.limb.w == 0xffffffffu));
    return result;
}

SOLINAS_INLINE SolinasFp128 solinas_sub_offset(SolinasFp128 value) {
    SolinasFp128 result;
    ulong subtrahend = (ulong)SOLINAS_OFFSET;
    for (uint i = 0; i < 4; i++) {
        ulong word = (ulong)value.limb[i];
        result.limb[i] = (uint)(word - subtrahend);
        subtrahend = word < subtrahend ? 1u : 0u;
    }
    return result;
}

SOLINAS_INLINE SolinasFp128 solinas_add(SolinasFp128 lhs, SolinasFp128 rhs) {
    uint4 sums = lhs.limb + rhs.limb;
    bool4 generates = sums < lhs.limb;
    bool4 propagates = sums == 0xffffffffu;
    bool carry_y = generates.y | (propagates.y & generates.x);
    bool carry_z = generates.z | (propagates.z & carry_y);
    bool carry_w = generates.w | (propagates.w & carry_z);
    SolinasFp128 sum = {sums + uint4(0u, uint(generates.x), uint(carry_y), uint(carry_z))};
    SolinasCorrection corrected = solinas_add_offset(sum);
    return solinas_select(carry_w || corrected.carry != 0u, corrected.value, sum);
}

SOLINAS_INLINE SolinasFp128 solinas_sub(SolinasFp128 lhs, SolinasFp128 rhs) {
    SolinasFp128 difference;
    ulong borrow = 0;
    for (uint i = 0; i < 4; i++) {
        ulong subtrahend = (ulong)rhs.limb[i] + borrow;
        ulong word = (ulong)lhs.limb[i];
        difference.limb[i] = (uint)(word - subtrahend);
        borrow = word < subtrahend ? 1u : 0u;
    }

    SolinasFp128 corrected = solinas_sub_offset(difference);
    return solinas_select(borrow != 0, corrected, difference);
}

SOLINAS_INLINE SolinasWide256 solinas_product_wide(SolinasFp128 lhs, SolinasFp128 rhs) {
    SolinasWide256 product;
    for (uint i = 0; i < 8; i++) {
        product.limb[i] = 0;
    }
    for (uint i = 0; i < 4; i++) {
        ulong carry = 0;
        for (uint j = 0; j < 4; j++) {
            uint k = i + j;
            ulong word = (ulong)lhs.limb[i] * (ulong)rhs.limb[j]
                + (ulong)product.limb[k]
                + carry;
            product.limb[k] = (uint)word;
            carry = word >> 32;
        }
        product.limb[i + 4] = (uint)carry;
    }
    return product;
}

SOLINAS_INLINE SolinasFp128 solinas_reduce(SolinasWide256 product) {
    SolinasFp128 folded;
    ulong carry = 0;
    for (uint i = 0; i < 4; i++) {
        ulong word = (ulong)product.limb[i + 4] * (ulong)SOLINAS_OFFSET
            + (ulong)product.limb[i]
            + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }

    ulong word = (ulong)folded.limb[0] + carry * (ulong)SOLINAS_OFFSET;
    folded.limb[0] = (uint)word;
    carry = word >> 32;
    for (uint i = 1; i < 4; i++) {
        word = (ulong)folded.limb[i] + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(carry != 0 || corrected.carry != 0, corrected.value, folded);
}

SOLINAS_INLINE SolinasFp128 solinas_mul_wide(SolinasFp128 lhs, SolinasFp128 rhs) {
    return solinas_reduce(solinas_product_wide(lhs, rhs));
}

SOLINAS_INLINE SolinasWide256 solinas_sqr_wide(SolinasFp128 a) {
    // 10 32x32->64 products instead of 16: accumulate the 6 off-diagonal
    // products (sum < 2^255), double by a 1-bit left shift, then add the 4
    // diagonal squares.
    SolinasWide256 p;
    for (uint i = 0; i < 8; i++) {
        p.limb[i] = 0u;
    }
    ulong a0 = (ulong)a.limb[0];
    ulong a1 = (ulong)a.limb[1];
    ulong a2 = (ulong)a.limb[2];
    ulong a3 = (ulong)a.limb[3];

    ulong w = a0 * a1;
    p.limb[1] = (uint)w;
    ulong carry = w >> 32;
    w = a0 * a2 + carry;
    p.limb[2] = (uint)w;
    carry = w >> 32;
    w = a0 * a3 + carry;
    p.limb[3] = (uint)w;
    p.limb[4] = (uint)(w >> 32);

    w = a1 * a2 + (ulong)p.limb[3];
    p.limb[3] = (uint)w;
    carry = w >> 32;
    w = a1 * a3 + (ulong)p.limb[4] + carry;
    p.limb[4] = (uint)w;
    p.limb[5] = (uint)(w >> 32);

    w = a2 * a3 + (ulong)p.limb[5];
    p.limb[5] = (uint)w;
    p.limb[6] = (uint)(w >> 32);

    p.limb[7] = p.limb[6] >> 31;
    for (uint i = 6; i >= 2; i--) {
        p.limb[i] = (p.limb[i] << 1) | (p.limb[i - 1] >> 31);
    }
    p.limb[1] = p.limb[1] << 1;

    ulong d = a0 * a0;
    p.limb[0] = (uint)d;
    carry = d >> 32;
    w = (ulong)p.limb[1] + carry;
    p.limb[1] = (uint)w;
    carry = w >> 32;

    d = a1 * a1;
    w = (ulong)p.limb[2] + (d & 0xfffffffful) + carry;
    p.limb[2] = (uint)w;
    carry = (w >> 32) + (d >> 32);
    w = (ulong)p.limb[3] + carry;
    p.limb[3] = (uint)w;
    carry = w >> 32;

    d = a2 * a2;
    w = (ulong)p.limb[4] + (d & 0xfffffffful) + carry;
    p.limb[4] = (uint)w;
    carry = (w >> 32) + (d >> 32);
    w = (ulong)p.limb[5] + carry;
    p.limb[5] = (uint)w;
    carry = w >> 32;

    d = a3 * a3;
    w = (ulong)p.limb[6] + (d & 0xfffffffful) + carry;
    p.limb[6] = (uint)w;
    carry = (w >> 32) + (d >> 32);
    p.limb[7] = (uint)((ulong)p.limb[7] + carry);
    return p;
}

SOLINAS_INLINE SolinasSum160 solinas_sum160_zero() {
    SolinasSum160 acc;
    for (uint i = 0; i < 5; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

SOLINAS_INLINE void solinas_sum160_add(thread SolinasSum160& acc, SolinasFp128 value) {
    ulong carry = 0ul;
    for (uint i = 0; i < 4; i++) {
        ulong word = (ulong)acc.limb[i] + (ulong)value.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    acc.limb[4] += (uint)carry;
}

SOLINAS_INLINE SolinasFp128 solinas_reduce_sum160(SolinasSum160 acc) {
    SolinasFp128 low;
    ulong c = (ulong)acc.limb[4] * (ulong)SOLINAS_OFFSET;
    ulong word = (ulong)acc.limb[0] + (c & 0xfffffffful);
    low.limb[0] = (uint)word;
    ulong carry = (word >> 32) + (c >> 32);
    for (uint i = 1; i < 4; i++) {
        word = (ulong)acc.limb[i] + carry;
        low.limb[i] = (uint)word;
        carry = word >> 32;
    }
    SolinasCorrection corrected = solinas_add_offset(low);
    return solinas_select(carry != 0ul || corrected.carry != 0u, corrected.value, low);
}

SOLINAS_INLINE SolinasWide288 solinas_wide288_zero() {
    SolinasWide288 acc;
    for (uint i = 0; i < 9; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

SOLINAS_INLINE void solinas_wide288_add(thread SolinasWide288& acc, SolinasWide256 product) {
    ulong carry = 0ul;
    for (uint i = 0; i < 8; i++) {
        ulong word = (ulong)acc.limb[i] + (ulong)product.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    acc.limb[8] += (uint)carry;
}

SOLINAS_INLINE SolinasFp128 solinas_reduce_wide288(SolinasWide288 acc) {
    // Reduce L + 2^128 * H mod p where p = 2^128 - O, L = acc[0..3],
    // H = acc[4..8]. First fold L + O * H into (folded, carry) with
    // carry < 2^63 + 2^31, then fold carry * O into folded.
    SolinasFp128 folded;
    ulong carry = 0ul;
    for (uint i = 0; i < 4; i++) {
        ulong word = (ulong)acc.limb[i + 4] * (ulong)SOLINAS_OFFSET
            + (ulong)acc.limb[i]
            + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }
    carry += (ulong)acc.limb[8] * (ulong)SOLINAS_OFFSET;

    ulong lo_prod = (carry & 0xfffffffful) * (ulong)SOLINAS_OFFSET;
    ulong hi_prod = (carry >> 32) * (ulong)SOLINAS_OFFSET;

    ulong word = (ulong)folded.limb[0] + (lo_prod & 0xfffffffful);
    folded.limb[0] = (uint)word;
    ulong c2 = (word >> 32) + (lo_prod >> 32);

    word = (ulong)folded.limb[1] + (hi_prod & 0xfffffffful) + c2;
    folded.limb[1] = (uint)word;
    c2 = (word >> 32) + (hi_prod >> 32);

    word = (ulong)folded.limb[2] + c2;
    folded.limb[2] = (uint)word;
    c2 = word >> 32;

    word = (ulong)folded.limb[3] + c2;
    folded.limb[3] = (uint)word;
    c2 = word >> 32;

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(c2 != 0ul || corrected.carry != 0u, corrected.value, folded);
}

SOLINAS_INLINE SolinasHalfWidthWide192 solinas_half_width_product_u64(
    SolinasFp128 lhs,
    ulong rhs)
{
    uint rhs_lo = (uint)rhs;
    uint rhs_hi = (uint)(rhs >> 32);
    SolinasHalfWidthWide192 product;
    product.limb[0] = 0u;
    product.limb[1] = 0u;
    product.limb[2] = 0u;
    product.limb[3] = 0u;
    product.limb[4] = 0u;
    product.limb[5] = 0u;

    ulong carry = 0ul;
    ulong word = (ulong)lhs.limb[0] * (ulong)rhs_lo;
    product.limb[0] = (uint)word;
    carry = word >> 32;
    word = (ulong)lhs.limb[0] * (ulong)rhs_hi + carry;
    product.limb[1] = (uint)word;
    product.limb[2] = (uint)(word >> 32);

    word = (ulong)lhs.limb[1] * (ulong)rhs_lo
        + (ulong)product.limb[1];
    product.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)lhs.limb[1] * (ulong)rhs_hi
        + (ulong)product.limb[2]
        + carry;
    product.limb[2] = (uint)word;
    product.limb[3] = (uint)(word >> 32);

    word = (ulong)lhs.limb[2] * (ulong)rhs_lo
        + (ulong)product.limb[2];
    product.limb[2] = (uint)word;
    carry = word >> 32;
    word = (ulong)lhs.limb[2] * (ulong)rhs_hi
        + (ulong)product.limb[3]
        + carry;
    product.limb[3] = (uint)word;
    product.limb[4] = (uint)(word >> 32);

    word = (ulong)lhs.limb[3] * (ulong)rhs_lo
        + (ulong)product.limb[3];
    product.limb[3] = (uint)word;
    carry = word >> 32;
    word = (ulong)lhs.limb[3] * (ulong)rhs_hi
        + (ulong)product.limb[4]
        + carry;
    product.limb[4] = (uint)word;
    product.limb[5] = (uint)(word >> 32);
    return product;
}

SOLINAS_INLINE SolinasFp128 solinas_half_width_reduce_u192(
    SolinasHalfWidthWide192 product)
{
    SolinasFp128 folded;
    ulong word = (ulong)product.limb[4] * (ulong)SOLINAS_OFFSET
        + (ulong)product.limb[0];
    folded.limb[0] = (uint)word;
    ulong carry = word >> 32;
    word = (ulong)product.limb[5] * (ulong)SOLINAS_OFFSET
        + (ulong)product.limb[1]
        + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)product.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    word = (ulong)product.limb[3] + carry;
    folded.limb[3] = (uint)word;
    ulong first_fold_carry = word >> 32;

    // For a canonical 128-by-64 product, the first carry is at most one and
    // its residue is below 2^96. Adding one offset therefore cannot overflow.
    word = (ulong)folded.limb[0]
        + first_fold_carry * (ulong)SOLINAS_OFFSET;
    folded.limb[0] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[1] + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[3] + carry;
    folded.limb[3] = (uint)word;

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(corrected.carry != 0u, corrected.value, folded);
}

SOLINAS_INLINE SolinasFp128 solinas_half_width_mul_u64(
    SolinasFp128 coefficient,
    ulong scalar)
{
    return solinas_half_width_reduce_u192(
        solinas_half_width_product_u64(coefficient, scalar));
}

SOLINAS_INLINE SolinasFp128 solinas_half_width_mul_signed_u64(
    SolinasFp128 coefficient,
    ulong magnitude,
    bool negative)
{
    SolinasFp128 positive = solinas_half_width_mul_u64(coefficient, magnitude);
    SolinasFp128 negated = solinas_sub(solinas_zero(), positive);
    return solinas_select(!negative, positive, negated);
}

SOLINAS_INLINE SolinasFp128 solinas_half_width_mul_signed_diff_u64(
    SolinasFp128 coefficient,
    ulong mag_lo,
    bool neg_lo,
    ulong mag_hi,
    bool neg_hi)
{
    ulong diff;
    bool carry;
    bool diff_neg;
    if (neg_hi == neg_lo) {
        bool ge = mag_hi >= mag_lo;
        diff = ge ? (mag_hi - mag_lo) : (mag_lo - mag_hi);
        diff_neg = ge ? neg_hi : !neg_hi;
        carry = false;
    } else {
        diff = mag_hi + mag_lo;
        carry = diff < mag_hi;
        diff_neg = neg_hi;
    }
    SolinasFp128 positive = solinas_half_width_mul_u64(coefficient, diff);
    if (carry) {
        SolinasHalfWidthWide192 shifted;
        shifted.limb[0] = 0u;
        shifted.limb[1] = 0u;
        shifted.limb[2] = coefficient.limb[0];
        shifted.limb[3] = coefficient.limb[1];
        shifted.limb[4] = coefficient.limb[2];
        shifted.limb[5] = coefficient.limb[3];
        positive = solinas_add(positive, solinas_half_width_reduce_u192(shifted));
    }
    SolinasFp128 negated = solinas_sub(solinas_zero(), positive);
    return solinas_select(!diff_neg, positive, negated);
}
