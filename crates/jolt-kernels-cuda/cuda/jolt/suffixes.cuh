#pragma once
#include "../read_raf.cuh"
#include <stdint.h>

namespace read_raf {
using u128 = __uint128_t;
#define SFX_XLEN 64
#define SFX_LOG_XLEN 6

typedef struct {
    u128 bits;
    unsigned int len;
} sfx_bits;

__device__ __forceinline__ u128 sfx_mask(unsigned int len) {
    if (len >= 128) return ~(u128)0;
    if (len == 0) return 0;
    return (((u128)1) << len) - 1;
}

__device__ __forceinline__ sfx_bits sfx_new(u128 bits, unsigned int len) {
    sfx_bits out;
    out.len = len;
    out.bits = bits & sfx_mask(len);
    return out;
}

__device__ __forceinline__ unsigned long long sfx_u64(sfx_bits b) {
    return (unsigned long long)b.bits;
}

__device__ __forceinline__ unsigned int sfx_ctz128(u128 v, unsigned int len) {
    if (v == 0) return len;
    unsigned long long lo = (unsigned long long)v;
    unsigned int tz = (lo != 0) ? (unsigned int)__ffsll((long long)lo) - 1u
                                : 64u + (unsigned int)__ffsll((long long)(unsigned long long)(v >> 64)) - 1u;
    return tz < len ? tz : len;
}

__device__ __forceinline__ unsigned int sfx_trailing_zeros(sfx_bits b) {
    return sfx_ctz128(b.bits, b.len);
}

__device__ __forceinline__ unsigned int sfx_leading_ones(sfx_bits b) {
    if (b.len == 0) return 0;
    u128 shifted = b.len >= 128 ? b.bits : (b.bits << (128 - b.len));
    unsigned int count = 0;
    for (unsigned int i = 0; i < 128; i++) {
        if (((shifted >> (127 - i)) & 1) == 0) break;
        count++;
    }
    return count;
}

__device__ __forceinline__ void sfx_uninterleave(sfx_bits b, sfx_bits *x_out, sfx_bits *y_out) {
    const u128 M0 = ((u128)0x5555555555555555ULL << 64) | 0x5555555555555555ULL;
    const u128 M1 = ((u128)0x3333333333333333ULL << 64) | 0x3333333333333333ULL;
    const u128 M2 = ((u128)0x0F0F0F0F0F0F0F0FULL << 64) | 0x0F0F0F0F0F0F0F0FULL;
    const u128 M3 = ((u128)0x00FF00FF00FF00FFULL << 64) | 0x00FF00FF00FF00FFULL;
    const u128 M4 = ((u128)0x0000FFFF0000FFFFULL << 64) | 0x0000FFFF0000FFFFULL;
    const u128 M5 = ((u128)0x00000000FFFFFFFFULL << 64) | 0x00000000FFFFFFFFULL;
    const u128 M6 = (u128)0xFFFFFFFFFFFFFFFFULL;

    u128 x = (b.bits >> 1) & M0;
    u128 y = b.bits & M0;
    x = (x | (x >> 1)) & M1;
    x = (x | (x >> 2)) & M2;
    x = (x | (x >> 4)) & M3;
    x = (x | (x >> 8)) & M4;
    x = (x | (x >> 16)) & M5;
    x = (x | (x >> 32)) & M6;
    y = (y | (y >> 1)) & M1;
    y = (y | (y >> 2)) & M2;
    y = (y | (y >> 4)) & M3;
    y = (y | (y >> 8)) & M4;
    y = (y | (y >> 16)) & M5;
    y = (y | (y >> 32)) & M6;

    unsigned int x_len = b.len / 2;
    *x_out = sfx_new(x, x_len);
    *y_out = sfx_new(y, b.len - x_len);
}

__device__ __forceinline__ void sfx_split(sfx_bits b,
                                          unsigned int suffix_len,
                                          sfx_bits *prefix,
                                          sfx_bits *suffix) {
    *suffix = sfx_new(b.bits & sfx_mask(suffix_len), suffix_len);
    u128 upper = suffix_len >= 128 ? 0 : (b.bits >> suffix_len);
    *prefix = sfx_new(upper, b.len - suffix_len);
}

__device__ __forceinline__ unsigned long long sfx_shl_u64(unsigned long long v, unsigned int s) {
    return s >= 64 ? 0ULL : (v << s);
}

__device__ __forceinline__ unsigned long long sfx_shr_u64(unsigned long long v, unsigned int s) {
    return s >= 64 ? 0ULL : (v >> s);
}

__device__ __forceinline__ unsigned int sfx_shl_u32(unsigned int v, unsigned int s) {
    return s >= 32 ? 0u : (v << s);
}

__device__ __forceinline__ unsigned int sfx_shr_u32(unsigned int v, unsigned int s) {
    return s >= 32 ? 0u : (v >> s);
}

__device__ __forceinline__ unsigned long long sfx_rotr_u64(unsigned long long v, unsigned int r) {
    r &= 63u;
    return r == 0 ? v : ((v >> r) | (v << (64 - r)));
}

__device__ __forceinline__ unsigned int sfx_rotr_u32(unsigned int v, unsigned int r) {
    r &= 31u;
    return r == 0 ? v : ((v >> r) | (v << (32 - r)));
}

__device__ __forceinline__ unsigned long long sfx_rev8w(unsigned long long v) {
    unsigned int lo = __byte_perm((unsigned int)v, 0, 0x0123);
    unsigned int hi = __byte_perm((unsigned int)(v >> 32), 0, 0x0123);
    return (unsigned long long)lo + ((unsigned long long)hi << 32);
}

__device__ __forceinline__ unsigned long long sfx_xor_rot(sfx_bits b, unsigned int r) {
    sfx_bits x, y;
    sfx_uninterleave(b, &x, &y);
    return sfx_rotr_u64(sfx_u64(x) ^ sfx_u64(y), r);
}

__device__ __forceinline__ unsigned long long sfx_xor_rotw(sfx_bits b, unsigned int r) {
    sfx_bits x, y;
    sfx_uninterleave(b, &x, &y);
    return sfx_rotr_u32((unsigned int)sfx_u64(x) ^ (unsigned int)sfx_u64(y), r);
}

__device__ __forceinline__ unsigned long long sfx_shift_data(sfx_bits b, unsigned int bytes) {
    sfx_bits x, y;
    sfx_uninterleave(b, &x, &y);
    unsigned long long lane = sfx_u64(x) & ((1ULL << (8u * bytes)) - 1ULL);
    return lane << (8u * (sfx_u64(y) & (8u - bytes)));
}

__device__ __forceinline__ unsigned long long sfx_offset_scale(sfx_bits b, unsigned int bytes) {
    sfx_bits x, y;
    sfx_uninterleave(b, &x, &y);
    return 1ULL << (8u * (sfx_u64(y) & (8u - bytes)));
}

static_assert(SUFFIXES == 66, "sfx_eval must handle every Suffixes variant");

__device__ unsigned long long sfx_eval(unsigned int suffix, sfx_bits b) {
    sfx_bits x, y;
    const Suffix op = Suffix(suffix);
    switch (op) {
        case Suffix::One:
            return 1ULL;
        case Suffix::And:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) & sfx_u64(y);
        case Suffix::AndNot:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) & ~sfx_u64(y);
        case Suffix::Xor:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) ^ sfx_u64(y);
        case Suffix::Or:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) | sfx_u64(y);
        case Suffix::RightOperand:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(y);
        case Suffix::RightOperandW:
            sfx_uninterleave(b, &x, &y);
            return (unsigned long long)(unsigned int)sfx_u64(y);
        case Suffix::UpperWord:
            return (unsigned long long)(b.bits >> SFX_XLEN);
        case Suffix::LowerWord:
            return (unsigned long long)(b.bits & sfx_mask(SFX_XLEN));
        case Suffix::LowerHalfWord:
            return (unsigned long long)(b.bits & sfx_mask(SFX_XLEN / 2));
        case Suffix::LessThan:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) < sfx_u64(y) ? 1ULL : 0ULL;
        case Suffix::GreaterThan:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) > sfx_u64(y) ? 1ULL : 0ULL;
        case Suffix::Eq:
            sfx_uninterleave(b, &x, &y);
            return (x.bits == y.bits) ? 1ULL : 0ULL;
        case Suffix::LeftOperandIsZero:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) == 0 ? 1ULL : 0ULL;
        case Suffix::RightOperandIsZero:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(y) == 0 ? 1ULL : 0ULL;
        case Suffix::Lsb:
            return b.len == 0 ? 1ULL : (unsigned long long)(b.bits & 1);
        case Suffix::DivByZero: {
            sfx_uninterleave(b, &x, &y);
            bool divisor_zero = sfx_u64(x) == 0;
            unsigned long long ones = sfx_shl_u64(1ULL, y.len) - 1ULL;
            return (divisor_zero && sfx_u64(y) == ones) ? 1ULL : 0ULL;
        }
        case Suffix::Pow2: {
            if (b.len == 0) return 1ULL;
            sfx_bits hi, shift;
            sfx_split(b, SFX_LOG_XLEN, &hi, &shift);
            return sfx_shl_u64(1ULL, (unsigned int)sfx_u64(shift));
        }
        case Suffix::Pow2W: {
            if (b.len == 0) return 1ULL;
            sfx_bits hi, shift;
            sfx_split(b, 5, &hi, &shift);
            return sfx_shl_u64(1ULL, (unsigned int)sfx_u64(shift));
        }
        case Suffix::Rev8W:
            return sfx_rev8w((unsigned long long)b.bits);
        case Suffix::RightShiftPadding: {
            if (b.len == 0) return 1ULL;
            sfx_bits hi, shift;
            sfx_split(b, SFX_LOG_XLEN, &hi, &shift);
            return sfx_shl_u64(1ULL, SFX_XLEN - 1u - (unsigned int)sfx_u64(shift));
        }
        case Suffix::RightShift:
            sfx_uninterleave(b, &x, &y);
            return sfx_shr_u64(sfx_u64(x), sfx_trailing_zeros(y));
        case Suffix::RightShiftHelper:
            sfx_uninterleave(b, &x, &y);
            return sfx_shl_u64(1ULL, sfx_leading_ones(y));
        case Suffix::SignExtension: {
            sfx_uninterleave(b, &x, &y);
            unsigned int tz = sfx_ctz128(y.bits, 128);
            unsigned int padding = tz < y.len ? tz : y.len;
            u128 full = ((u128)1 << SFX_XLEN);
            u128 keep = ((u128)1 << (SFX_XLEN - padding));
            return (unsigned long long)(full - keep);
        }
        case Suffix::LeftShift: {
            sfx_uninterleave(b, &x, &y);
            unsigned long long xv = sfx_u64(x) & ~sfx_u64(y);
            return sfx_shl_u64(xv, sfx_leading_ones(y));
        }
        case Suffix::SignExtensionUpperHalf: {
            unsigned int half = SFX_XLEN / 2;
            if (b.len >= half) {
                unsigned long long sign = (unsigned long long)((b.bits >> (half - 1)) & 1);
                if (sign == 1) {
                    return (sfx_shl_u64(1ULL, half) - 1ULL) << half;
                }
                return 0ULL;
            }
            return 1ULL;
        }
        case Suffix::SignExtensionRightOperand: {
            if (b.len >= SFX_XLEN) {
                unsigned long long sign =
                    (unsigned long long)((b.bits >> (SFX_XLEN - 2)) & 1);
                if (sign == 1) {
                    u128 full = ((u128)1 << SFX_XLEN);
                    u128 keep = ((u128)1 << (SFX_XLEN / 2));
                    return (unsigned long long)(full - keep);
                }
                return 0ULL;
            }
            return 1ULL;
        }
        case Suffix::RightShiftW: {
            sfx_uninterleave(b, &x, &y);
            unsigned int tz = sfx_trailing_zeros(y);
            unsigned int limit = SFX_XLEN / 2;
            unsigned int shift = tz < limit ? tz : limit;
            return (unsigned long long)sfx_shr_u32((unsigned int)sfx_u64(x), shift);
        }
        case Suffix::RightShiftWHelper: {
            sfx_uninterleave(b, &x, &y);
            unsigned int y_len = y.len < (SFX_XLEN / 2) ? y.len : (SFX_XLEN / 2);
            sfx_bits y_trunc = sfx_new(y.bits, y_len);
            return sfx_shl_u64(1ULL, sfx_leading_ones(y_trunc));
        }
        case Suffix::LeftShiftWHelper:
            sfx_uninterleave(b, &x, &y);
            return (unsigned long long)sfx_shl_u32(1u, sfx_leading_ones(y));
        case Suffix::LeftShiftW: {
            sfx_uninterleave(b, &x, &y);
            unsigned int y_len = y.len < (SFX_XLEN / 2) ? y.len : (SFX_XLEN / 2);
            sfx_bits y_trunc = sfx_new(y.bits, y_len);
            unsigned int xv = (unsigned int)sfx_u64(x);
            unsigned int yv = (unsigned int)sfx_u64(y_trunc);
            xv &= ~yv;
            return (unsigned long long)sfx_shl_u32(xv, sfx_leading_ones(y_trunc));
        }
        case Suffix::OverflowBitsZero:
            return ((b.bits >> SFX_XLEN) == 0) ? 1ULL : 0ULL;
        case Suffix::XorRot16: return sfx_xor_rot(b, 16);
        case Suffix::XorRot24: return sfx_xor_rot(b, 24);
        case Suffix::XorRot32: return sfx_xor_rot(b, 32);
        case Suffix::XorRot63: return sfx_xor_rot(b, 63);
        case Suffix::XorRotW16: return sfx_xor_rotw(b, 16);
        case Suffix::XorRotW12: return sfx_xor_rotw(b, 12);
        case Suffix::XorRotW8: return sfx_xor_rotw(b, 8);
        case Suffix::XorRotW7: return sfx_xor_rotw(b, 7);
        case Suffix::Pow2OffsetW:
            return b.len < 3 ? 1ULL : 1ULL << (32u * ((sfx_u64(b) >> 2) & 1u));
        case Suffix::Pext: {
            sfx_uninterleave(b, &x, &y);
            unsigned long long mask = sfx_u64(y), value = sfx_u64(x), out = 0ULL;
            unsigned int count = 0;
            while (mask != 0ULL) {
                unsigned int bit = (unsigned int)__ffsll((long long)mask) - 1;
                out |= ((value >> bit) & 1ULL) << count++;
                mask &= mask - 1;
            }
            return out;
        }
        case Suffix::PextHelper:
            sfx_uninterleave(b, &x, &y);
            return sfx_shl_u64(1ULL, __popcll(sfx_u64(y)));
        case Suffix::WindowSign:
        case Suffix::WindowSignPow2: {
            sfx_uninterleave(b, &x, &y);
            unsigned long long mask = sfx_u64(y);
            unsigned long long sign = mask == 0ULL ? 0ULL : ((sfx_u64(x) >> (63 - __clzll(mask))) & 1ULL);
            return op == Suffix::WindowSign ? sign : sfx_shl_u64(sign, __popcll(mask));
        }
        case Suffix::XorRotW22: return sfx_xor_rotw(b, 22);
        case Suffix::XorRotW19: return sfx_xor_rotw(b, 19);
        case Suffix::XorRotW6: return sfx_xor_rotw(b, 6);
        case Suffix::SignExtensionW: {
            if (b.len == 0) return 0ULL;
            sfx_uninterleave(b, &x, &y);
            unsigned long long fill = 0ULL;
            if (b.len >= 64) {
                if (((sfx_u64(x) >> 31) & 1ULL) == 0) return 0ULL;
                fill = 0xffffffff00000000ULL;
            }
            unsigned int count = y.len < 32 ? y.len : 32;
            for (unsigned int offset = 0; offset < count; ++offset) {
                unsigned int position = 32 - count + offset;
                if (position != 0) fill += (1ULL - ((sfx_u64(y) >> (count - 1 - offset)) & 1ULL)) << position;
            }
            return fill;
        }
        case Suffix::X31Y0:
            if (b.len < 64) return 0ULL;
            sfx_uninterleave(b, &x, &y);
            return ((sfx_u64(x) >> 31) & 1ULL) * (sfx_u64(y) & 1ULL);
        case Suffix::Pow2OffsetB: return 1ULL << (8u * (sfx_u64(b) & 7u));
        case Suffix::Pow2OffsetH: return 1ULL << (8u * (sfx_u64(b) & 6u));
        case Suffix::ShiftDataB: return sfx_shift_data(b, 1);
        case Suffix::ShiftDataH: return sfx_shift_data(b, 2);
        case Suffix::ShiftDataW: return sfx_shift_data(b, 4);
        case Suffix::OffsetScaleB: return sfx_offset_scale(b, 1);
        case Suffix::OffsetScaleH: return sfx_offset_scale(b, 2);
        case Suffix::OffsetScaleW: return sfx_offset_scale(b, 4);
        case Suffix::XorRotL1Pairs: {
            unsigned int pairs = b.len / 2;
            sfx_uninterleave(b, &x, &y);
            unsigned long long value = sfx_u64(x) ^ (sfx_u64(y) << 1);
            if (pairs == 64) return value ^ (sfx_u64(y) >> 63);
            return value & ((1ULL << pairs) - 1ULL) & ~1ULL;
        }
        case Suffix::TopYBit:
            if (b.len < 2) return 0ULL;
            sfx_uninterleave(b, &x, &y);
            return (sfx_u64(y) >> (b.len / 2 - 1)) & 1ULL;
        case Suffix::BottomXBit:
            sfx_uninterleave(b, &x, &y);
            return sfx_u64(x) & 1ULL;
        case Suffix::AddressOffsetB: return sfx_u64(b) & 7ULL;
        case Suffix::AddressOffsetH: return sfx_u64(b) & 6ULL;
        case Suffix::AddressOffsetW: return sfx_u64(b) & 4ULL;
        case Suffix::XorRot2: return sfx_xor_rot(b, 2);
        case Suffix::XorRot61: return sfx_xor_rot(b, 61);
        default:
            return 0ULL;
    }
}
}
