#define ADDRESS_SUFFIX_FULL_BINS 256u
#define ADDRESS_SUFFIX_FULL_MAX_SUFFIXES 5u
#define ADDRESS_SUFFIX_KIND_ONE 0u

struct AddressSuffixFullTable {
    uint job_start;
    uint job_end;
    uint output_start;
    uint suffix_count;
};

struct AddressSuffixFullLookup {
    ulong2 limbs;
};

struct AddressSuffixFullBits {
    ulong lo;
    ulong hi;
    ulong x;
    ulong y;
    uint len;
    uint operand_len;
};

SOLINAS_INLINE ulong address_suffix_full_compact_even_bits(ulong value) {
    value &= 0x5555555555555555ul;
    value = (value | (value >> 1)) & 0x3333333333333333ul;
    value = (value | (value >> 2)) & 0x0f0f0f0f0f0f0f0ful;
    value = (value | (value >> 4)) & 0x00ff00ff00ff00fful;
    value = (value | (value >> 8)) & 0x0000ffff0000fffful;
    value = (value | (value >> 16)) & 0x00000000fffffffful;
    return value;
}

SOLINAS_INLINE ulong address_suffix_full_mask(uint bits) {
    return bits == 0 ? 0ul : ((1ul << bits) - 1ul);
}

SOLINAS_INLINE uint address_suffix_full_lookup_byte(AddressSuffixFullLookup lookup, uint shift) {
    return shift < 64
        ? (uint)(lookup.limbs[0] >> shift) & 0xffu
        : (uint)(lookup.limbs[1] >> (shift - 64)) & 0xffu;
}

SOLINAS_INLINE uint address_suffix_full_trailing_zeros(ulong value, uint len) {
    return value == 0 ? len : min((uint)ctz(value), len);
}

SOLINAS_INLINE uint address_suffix_full_leading_ones(ulong value, uint len) {
    if (len == 0) {
        return 0;
    }
    ulong inverse = (~value) & address_suffix_full_mask(len);
    return inverse == 0 ? len : (uint)clz(inverse << (64 - len));
}

SOLINAS_INLINE ulong address_suffix_full_rotate_right(ulong value, uint shift) {
    return (value >> shift) | (value << (64 - shift));
}

SOLINAS_INLINE uint address_suffix_full_rotate_right_32(uint value, uint shift) {
    return (value >> shift) | (value << (32 - shift));
}

SOLINAS_INLINE uint address_suffix_full_swap_bytes_32(uint value) {
    return ((value & 0x000000ffu) << 24)
        | ((value & 0x0000ff00u) << 8)
        | ((value & 0x00ff0000u) >> 8)
        | ((value & 0xff000000u) >> 24);
}

SOLINAS_INLINE ulong address_suffix_full_pext(ulong x, ulong y) {
    ulong output = 0;
    for (uint dst = 0; y != 0; dst++, y &= y - 1) {
        output |= ((x >> ctz(y)) & 1ul) << dst;
    }
    return output;
}

SOLINAS_INLINE ulong address_suffix_full_window_sign(ulong x, ulong y) {
    return y == 0 ? 0ul : ((x >> (63u - (uint)clz(y))) & 1ul);
}

SOLINAS_INLINE ulong address_suffix_full_sign_extension_w(AddressSuffixFullBits bits) {
    if (bits.len == 0) {
        return 0ul;
    }
    uint count = min(bits.operand_len, 32u);
    ulong fill = 0;
    if (bits.len >= 64) {
        if (((bits.x >> 31) & 1ul) == 0) {
            return 0ul;
        }
        fill = 0xffffffff00000000ul;
    }
    uint first_position = 32u - count;
    for (uint offset = 0; offset < count; offset++) {
        uint position = first_position + offset;
        if (position != 0) {
            fill += (1ul - ((bits.y >> (count - 1 - offset)) & 1ul)) << position;
        }
    }
    return fill;
}

SOLINAS_INLINE ulong address_suffix_full_shift_data(AddressSuffixFullBits bits, uint eighths) {
    uint lane_bits = eighths * 8u;
    ulong lane = lane_bits >= 64u ? bits.x : (bits.x & address_suffix_full_mask(lane_bits));
    return lane << (8u * (uint)(bits.y & (ulong)(8u - eighths)));
}

SOLINAS_INLINE ulong address_suffix_full_offset_scale(AddressSuffixFullBits bits, uint eighths) {
    uint mask = 8u - eighths;
    uint shift = 0u;
    for (uint i = 0; i < 3u; i++) {
        if (((mask >> i) & 1u) != 0u && 2u * i < bits.len && ((bits.lo >> (2u * i)) & 1ul) != 0ul) {
            shift += 8u << i;
        }
    }
    return 1ul << shift;
}

SOLINAS_INLINE ulong address_suffix_full_evaluate(uchar kind, AddressSuffixFullBits bits) {
    ulong operand_mask = address_suffix_full_mask(bits.operand_len);
    switch (kind) {
        case ADDRESS_SUFFIX_KIND_ONE: return 1ul;
        case 1: return bits.x & bits.y;
        case 2: return bits.x & ~bits.y;
        case 3: return bits.x ^ bits.y;
        case 4: return bits.x | bits.y;
        case 5: return bits.y;
        case 6: return (ulong)(uint)bits.y;
        case 9: return bits.hi;
        case 10: return bits.lo;
        case 11: return (ulong)(uint)bits.lo;
        case 12: return (ulong)(bits.x < bits.y);
        case 13: return (ulong)(bits.x > bits.y);
        case 14: return (ulong)(bits.x == bits.y);
        case 15: return (ulong)(bits.x == 0);
        case 16: return (ulong)(bits.y == 0);
        case 17: return bits.len == 0 ? 1ul : bits.lo & 1ul;
        case 18: return (ulong)(bits.x == 0 && bits.y == operand_mask);
        case 19: return bits.len == 0 ? 1ul : 1ul << (bits.lo & 63ul);
        case 20: return bits.len == 0 ? 1ul : 1ul << (bits.lo & 31ul);
        case 21: return (ulong)address_suffix_full_swap_bytes_32((uint)bits.lo)
            | ((ulong)address_suffix_full_swap_bytes_32((uint)(bits.lo >> 32)) << 32);
        case 22: return bits.len == 0 ? 1ul : 1ul << (63u - (uint)(bits.lo & 63ul));
        case 23: {
            uint sh = address_suffix_full_trailing_zeros(bits.y, bits.operand_len);
            return sh >= 64 ? 0ul : bits.x >> sh;
        }
        case 24: return 1ul << address_suffix_full_leading_ones(bits.y, bits.operand_len);
        case 25: {
            uint pad = address_suffix_full_trailing_zeros(bits.y, bits.operand_len);
            return pad == 0 ? 0ul : (~0ul << (64 - pad));
        }
        case 26: {
            uint sh = address_suffix_full_leading_ones(bits.y, bits.operand_len);
            return sh >= 64 ? 0ul : (bits.x & ~bits.y) << sh;
        }
        case 28: return bits.len < 32 ? 1ul : (((bits.lo >> 31) & 1ul) != 0 ? 0xffffffff00000000ul : 0ul);
        case 29: return bits.len < 64 ? 1ul : (((bits.lo >> 62) & 1ul) != 0 ? 0xffffffff00000000ul : 0ul);
        case 30: {
            uint sh = min(address_suffix_full_trailing_zeros(bits.y, bits.operand_len), 32u);
            return sh == 32 ? 0ul : (ulong)((uint)bits.x >> sh);
        }
        case 31: return 1ul << address_suffix_full_leading_ones((uint)bits.y, min(bits.operand_len, 32u));
        case 32: {
            uint leading = address_suffix_full_leading_ones((uint)bits.y, bits.operand_len);
            return leading >= 32 ? 0ul : (ulong)(1u << leading);
        }
        case 33: {
            uint leading = address_suffix_full_leading_ones((uint)bits.y, min(bits.operand_len, 32u));
            return leading >= 32 ? 0ul : (ulong)(((uint)bits.x & ~(uint)bits.y) << leading);
        }
        case 34: return (ulong)(bits.hi == 0);
        case 35: return address_suffix_full_rotate_right(bits.x ^ bits.y, 16);
        case 36: return address_suffix_full_rotate_right(bits.x ^ bits.y, 24);
        case 37: return address_suffix_full_rotate_right(bits.x ^ bits.y, 32);
        case 38: return address_suffix_full_rotate_right(bits.x ^ bits.y, 63);
        case 39: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 16);
        case 40: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 12);
        case 41: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 8);
        case 42: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 7);
        case 43: return bits.len < 3 ? 1ul : (1ul << (((bits.lo >> 2) & 1ul) * 32));
        case 44: return address_suffix_full_pext(bits.x, bits.y);
        case 45: {
            uint count = popcount(bits.y);
            return count < 64 ? 1ul << count : 0ul;
        }
        case 46: return address_suffix_full_window_sign(bits.x, bits.y);
        case 47: {
            uint count = popcount(bits.y);
            return address_suffix_full_window_sign(bits.x, bits.y) != 0 && count < 64 ? 1ul << count : 0ul;
        }
        case 48: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 22);
        case 49: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 19);
        case 50: return (ulong)address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, 6);
        case 51: return address_suffix_full_sign_extension_w(bits);
        case 52: return bits.len < 64 ? 0ul : ((bits.x >> 31) & 1ul) * (bits.y & 1ul);
        case 53: return 1ul << (8 * (uint)(bits.lo & 7ul));
        case 54: return 1ul << (8 * (uint)(bits.lo & 6ul));
        case 56: return address_suffix_full_shift_data(bits, 1u);
        case 57: return address_suffix_full_shift_data(bits, 2u);
        case 58: return address_suffix_full_shift_data(bits, 4u);
        case 59: return address_suffix_full_offset_scale(bits, 1u);
        case 60: return address_suffix_full_offset_scale(bits, 2u);
        case 61: return address_suffix_full_offset_scale(bits, 4u);
        case 62: {
            uint pairs = bits.len / 2u;
            return pairs == 64u
                ? (bits.x ^ ((bits.y << 1) | (bits.y >> 63)))
                : ((bits.x ^ (bits.y << 1)) & address_suffix_full_mask(pairs) & ~1ul);
        }
        case 63: return bits.len == 0u ? 0ul : (bits.y >> (bits.len / 2u - 1u)) & 1ul;
        case 64: return bits.len == 0u ? 0ul : (bits.x & 1ul);
        case 65: return bits.lo & 7ul;
        case 66: return bits.lo & 6ul;
        case 67: return bits.lo & 4ul;
        case 68: return address_suffix_full_rotate_right(bits.x ^ bits.y, 2);
        case 69: return address_suffix_full_rotate_right(bits.x ^ bits.y, 61);
        default: return 0ul;
    }
}

#define ADDRESS_FUSED_RAF_LANES 3u
#define ADDRESS_FUSED_SLOTS (ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + ADDRESS_FUSED_RAF_LANES)
#define ADDRESS_FUSED_FIELDS (ADDRESS_FUSED_SLOTS * ADDRESS_SUFFIX_FULL_BINS)
#define ADDRESS_FUSED_WORDS 4u
#define ADDRESS_FUSED_SOA5_WORDS 5u
#define ADDRESS_FUSED_NO_TABLE 0xffffffffu

struct AddressFusedParams {
    uint suffix_len;
    uint job_count;
    uint output_elements;
    uint condense;
    uint _pad;
    uint phase;
    uint skip_active;
    uint skip_write_weights;
    SolinasFp128 skip_scale;
};

SOLINAS_INLINE uint address_fused_planes_needed(uint suffix_len, bool need_prev) {
    uint top_bits = suffix_len + (need_prev ? 16u : 8u);
    return (top_bits + 31u) >> 5;
}

SOLINAS_INLINE AddressSuffixFullLookup address_fused_load_lookup(
    device const AddressSuffixFullLookup* lookups,
    uint row,
    uint planes_needed)
{
    device const uint* planes = (device const uint*)lookups;
    ulong base = (((ulong)row >> 5) << 7) | (ulong)(row & 31u);
    uint w0 = planes[base];
    uint w1 = planes_needed >= 2u ? planes[base + 32ul] : 0u;
    uint w2 = planes_needed >= 3u ? planes[base + 64ul] : 0u;
    uint w3 = planes_needed >= 4u ? planes[base + 96ul] : 0u;
    AddressSuffixFullLookup out;
    out.limbs = ulong2(
        (ulong)w0 | ((ulong)w1 << 32),
        (ulong)w2 | ((ulong)w3 << 32));
    return out;
}

struct AddressFusedJob {
    uint start;
    uint end;
    uint table;
    uint raf_flag;
};

SOLINAS_INLINE uint address_fused_compact_even_bits_32(uint value) {
    value &= 0x55555555u;
    value = (value | (value >> 1)) & 0x33333333u;
    value = (value | (value >> 2)) & 0x0f0f0f0fu;
    value = (value | (value >> 4)) & 0x00ff00ffu;
    value = (value | (value >> 8)) & 0x0000ffffu;
    return value;
}

SOLINAS_INLINE bool address_fused_kind_uses_xy(uchar kind) {
    constexpr ulong NO_XY_LO = (1ul << 0) | (1ul << 9) | (1ul << 10) | (1ul << 11)
        | (1ul << 17) | (0xful << 19) | (0x7ul << 27) | (1ul << 34)
        | (1ul << 43) | (0x7ul << 53) | (0x7ul << 59);
    return kind < 64u ? (((NO_XY_LO >> kind) & 1ul) == 0ul) : !(kind >= 65u && kind <= 67u);
}

SOLINAS_INLINE AddressSuffixFullBits address_fused_bits(
    AddressSuffixFullLookup lookup,
    uint suffix_len,
    bool need_xy)
{
    AddressSuffixFullBits bits;
    bits.len = suffix_len;
    bits.operand_len = suffix_len / 2u;
    bits.lo = 0ul;
    bits.hi = 0ul;
    if (suffix_len == 64u) {
        bits.lo = lookup.limbs[0];
    } else if (suffix_len > 64u) {
        bits.lo = lookup.limbs[0];
        bits.hi = lookup.limbs[1] & address_suffix_full_mask(suffix_len - 64u);
    } else if (suffix_len != 0u) {
        bits.lo = lookup.limbs[0] & address_suffix_full_mask(suffix_len);
    }
    if (need_xy) {
        if (suffix_len <= 32u) {
            uint lo32 = (uint)bits.lo;
            bits.x = (ulong)address_fused_compact_even_bits_32(lo32 >> 1);
            bits.y = (ulong)address_fused_compact_even_bits_32(lo32);
        } else if (suffix_len <= 64u || bits.hi == 0ul) {
            bits.x = address_suffix_full_compact_even_bits(bits.lo >> 1);
            bits.y = address_suffix_full_compact_even_bits(bits.lo);
        } else {
            bits.x = address_suffix_full_compact_even_bits(bits.lo >> 1)
                | (address_suffix_full_compact_even_bits(bits.hi >> 1) << 32);
            bits.y = address_suffix_full_compact_even_bits(bits.lo)
                | (address_suffix_full_compact_even_bits(bits.hi) << 32);
        }
    } else {
        bits.x = 0ul;
        bits.y = 0ul;
    }
    return bits;
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_u32(SolinasFp128 lhs, uint rhs) {
    ulong r = (ulong)rhs;
    ulong w0 = (ulong)lhs.limb.x * r;
    ulong w1 = (ulong)lhs.limb.y * r + (w0 >> 32);
    ulong w2 = (ulong)lhs.limb.z * r + (w1 >> 32);
    ulong w3 = (ulong)lhs.limb.w * r + (w2 >> 32);
    ulong c = (w3 >> 32) * (ulong)SOLINAS_OFFSET;
    ulong f0 = (w0 & 0xfffffffful) + (c & 0xfffffffful);
    ulong f1 = (w1 & 0xfffffffful) + (c >> 32) + (f0 >> 32);
    ulong f2 = (w2 & 0xfffffffful) + (f1 >> 32);
    ulong f3 = (w3 & 0xfffffffful) + (f2 >> 32);
    SolinasFp128 folded = {uint4((uint)f0, (uint)f1, (uint)f2, (uint)f3)};
    SolinasCorrection corr = solinas_add_offset(folded);
    return solinas_select((f3 >> 32) != 0ul || corr.carry != 0u, corr.value, folded);
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_pow2_le32(SolinasFp128 lhs, uint shift) {
    if (shift == 0u) {
        return lhs;
    }
    uint w0, w1, w2, w3, hi;
    if (shift == 32u) {
        w0 = 0u;
        w1 = lhs.limb.x;
        w2 = lhs.limb.y;
        w3 = lhs.limb.z;
        hi = lhs.limb.w;
    } else {
        uint r = 32u - shift;
        w0 = lhs.limb.x << shift;
        w1 = (lhs.limb.y << shift) | (lhs.limb.x >> r);
        w2 = (lhs.limb.z << shift) | (lhs.limb.y >> r);
        w3 = (lhs.limb.w << shift) | (lhs.limb.z >> r);
        hi = lhs.limb.w >> r;
    }
    ulong c = (ulong)hi * (ulong)SOLINAS_OFFSET;
    ulong f0 = (ulong)w0 + (c & 0xfffffffful);
    ulong f1 = (ulong)w1 + (c >> 32) + (f0 >> 32);
    ulong f2 = (ulong)w2 + (f1 >> 32);
    ulong f3 = (ulong)w3 + (f2 >> 32);
    SolinasFp128 folded = {uint4((uint)f0, (uint)f1, (uint)f2, (uint)f3)};
    SolinasCorrection corr = solinas_add_offset(folded);
    return solinas_select((f3 >> 32) != 0ul || corr.carry != 0u, corr.value, folded);
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_scalar(SolinasFp128 weight, ulong scalar) {
    if (scalar == 1ul) {
        return weight;
    }
    if ((scalar >> 32) == 0ul) {
        return address_fused_mul_u32(weight, (uint)scalar);
    }
    return solinas_half_width_mul_u64(weight, scalar);
}

// SoA 4-word atomic add: sums[(slot * 4 + limb) * 256 + chunk] gives unit bank
// stride across chunk bins instead of the 4-way bank conflict of AoS layout.
SOLINAS_INLINE void address_fused_atomic_add_soa4(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk,
    SolinasFp128 value)
{
    uint base = slot * (ADDRESS_FUSED_WORDS * ADDRESS_SUFFIX_FULL_BINS) + chunk;
    uint carry = 0u;
    for (uint limb = 0u; limb < 4u; limb++) {
        ulong addend = (ulong)value.limb[limb] + (ulong)carry;
        uint low = (uint)addend;
        uint previous = atomic_fetch_add_explicit(
            &sums[base + limb * ADDRESS_SUFFIX_FULL_BINS],
            low,
            memory_order_relaxed);
        carry = (uint)(addend >> 32) | (uint)(previous > 0xffffffffu - low);
    }
    while (carry != 0u) {
        uint addend = SOLINAS_OFFSET;
        for (uint limb = 0u; limb < 4u && addend != 0u; limb++) {
            uint previous = atomic_fetch_add_explicit(
                &sums[base + limb * ADDRESS_SUFFIX_FULL_BINS],
                addend,
                memory_order_relaxed);
            addend = (uint)(previous > 0xffffffffu - addend);
        }
        carry = addend;
    }
}

SOLINAS_INLINE SolinasFp128 address_fused_reduce_soa4(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk)
{
    uint base = slot * (ADDRESS_FUSED_WORDS * ADDRESS_SUFFIX_FULL_BINS) + chunk;
    SolinasFp128 value;
    value.limb.x = atomic_load_explicit(&sums[base + 0u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    value.limb.y = atomic_load_explicit(&sums[base + 1u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    value.limb.z = atomic_load_explicit(&sums[base + 2u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    value.limb.w = atomic_load_explicit(&sums[base + 3u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    SolinasCorrection canonical = solinas_add_offset(value);
    return solinas_select(canonical.carry != 0u, canonical.value, value);
}

// Packs c1 | (c3 << 16); the host caps each job at 65,536 rows so both carries fit in 16 bits.
SOLINAS_INLINE void address_fused_atomic_add_soa5_carry(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk,
    uint s0,
    uint s1,
    uint s2,
    uint s3,
    uint extra_c3)
{
    uint base = slot * (ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS) + chunk;
    uint p0 = atomic_fetch_add_explicit(&sums[base + 0u * ADDRESS_SUFFIX_FULL_BINS], s0, memory_order_relaxed);
    uint p2 = atomic_fetch_add_explicit(&sums[base + 2u * ADDRESS_SUFFIX_FULL_BINS], s2, memory_order_relaxed);
    uint c0 = (uint)(p0 > 0xffffffffu - s0);
    uint c2 = (uint)(p2 > 0xffffffffu - s2);
    ulong a1 = (ulong)s1 + (ulong)c0;
    ulong a3 = (ulong)s3 + (ulong)c2;
    uint l1 = (uint)a1;
    uint l3 = (uint)a3;
    uint p1 = atomic_fetch_add_explicit(&sums[base + 1u * ADDRESS_SUFFIX_FULL_BINS], l1, memory_order_relaxed);
    uint p3 = atomic_fetch_add_explicit(&sums[base + 3u * ADDRESS_SUFFIX_FULL_BINS], l3, memory_order_relaxed);
    uint c1 = (uint)(a1 >> 32) | (uint)(p1 > 0xffffffffu - l1);
    uint c3 = ((uint)(a3 >> 32) | (uint)(p3 > 0xffffffffu - l3)) + extra_c3;
    uint c13 = c1 | (c3 << 16);
    if (c13 != 0u) {
        atomic_fetch_add_explicit(&sums[base + 4u * ADDRESS_SUFFIX_FULL_BINS], c13, memory_order_relaxed);
    }
}

SOLINAS_INLINE void address_fused_atomic_add_soa5(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk,
    SolinasFp128 value)
{
    address_fused_atomic_add_soa5_carry(
        sums, slot, chunk, value.limb.x, value.limb.y, value.limb.z, value.limb.w, 0u);
}

SOLINAS_INLINE SolinasFp128 address_fused_reduce_soa5(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk)
{
    uint base = slot * (ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS) + chunk;
    uint w0 = atomic_load_explicit(&sums[base + 0u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    uint w1 = atomic_load_explicit(&sums[base + 1u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    uint w2 = atomic_load_explicit(&sums[base + 2u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    uint w3 = atomic_load_explicit(&sums[base + 3u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    uint w4 = atomic_load_explicit(&sums[base + 4u * ADDRESS_SUFFIX_FULL_BINS], memory_order_relaxed);
    uint c1 = w4 & 0xffffu;
    uint c3 = w4 >> 16;
    ulong s2 = (ulong)w2 + (ulong)c1;
    ulong s3 = (ulong)w3 + (s2 >> 32);
    SolinasSum160 acc;
    acc.limb[0] = w0;
    acc.limb[1] = w1;
    acc.limb[2] = (uint)s2;
    acc.limb[3] = (uint)s3;
    acc.limb[4] = c3 + (uint)(s3 >> 32);
    return solinas_reduce_sum160(acc);
}

// Within one bin, SIMD-sum 26-bit limbs: even 32 maximal limbs sum to less than 2^32.
SOLINAS_INLINE void address_fused_stream_add(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk,
    uint first_chunk,
    bool all_same,
    SolinasFp128 value,
    bool active,
    uint lane,
    bool soa5 = true)
{
    if (all_same) {
        uint x = active ? value.limb.x : 0u;
        uint y = active ? value.limb.y : 0u;
        uint z = active ? value.limb.z : 0u;
        uint w = active ? value.limb.w : 0u;
        uint l0 = simd_sum(x & 0x03ffffffu);
        uint l1 = simd_sum(((x >> 26) | (y << 6)) & 0x03ffffffu);
        uint l2 = simd_sum(((y >> 20) | (z << 12)) & 0x03ffffffu);
        uint l3 = simd_sum(((z >> 14) | (w << 18)) & 0x03ffffffu);
        uint l4 = simd_sum(w >> 8);
        if (lane == 0u) {
            ulong t0 = (ulong)l0 + ((ulong)l1 << 26);
            ulong t1 = (t0 >> 32) + ((ulong)l2 << 20);
            ulong t2 = (t1 >> 32) + ((ulong)l3 << 14);
            ulong t3 = (t2 >> 32) + ((ulong)l4 << 8);
            if (soa5) {
                address_fused_atomic_add_soa5_carry(
                    sums, slot, first_chunk, (uint)t0, (uint)t1, (uint)t2, (uint)t3, (uint)(t3 >> 32));
            } else {
                SolinasSum160 acc;
                acc.limb[0] = (uint)t0;
                acc.limb[1] = (uint)t1;
                acc.limb[2] = (uint)t2;
                acc.limb[3] = (uint)t3;
                acc.limb[4] = (uint)(t3 >> 32);
                address_fused_atomic_add_soa4(sums, slot, first_chunk, solinas_reduce_sum160(acc));
            }
        }
    } else if (active) {
        if (soa5) {
            address_fused_atomic_add_soa5(sums, slot, chunk, value);
        } else {
            address_fused_atomic_add_soa4(sums, slot, chunk, value);
        }
    }
}

SOLINAS_INLINE void address_fused_sg_row_bounds(
    AddressFusedJob job,
    uint sg_id,
    uint lane,
    uint simdgroups,
    uint simd_width,
    thread uint& row_start,
    thread uint& row_end)
{
    uint total = job.end - job.start;
    uint sg_chunks = (total + simd_width - 1u) / simd_width;
    uint chunks_per_sg = (sg_chunks + simdgroups - 1u) / simdgroups;
    uint sg_offset = sg_id * chunks_per_sg * simd_width;
    uint sg_limit = (sg_id + 1u) * chunks_per_sg * simd_width;
    row_start = job.start + min(sg_offset, total) + lane;
    row_end = job.start + min(sg_limit, total);
}

SOLINAS_INLINE void address_fused_clear_sums(
    threadgroup atomic_uint* sums,
    uint words,
    uint tid,
    uint threads)
{
    for (uint c = tid; c < words; c += threads) {
        atomic_store_explicit(&sums[c], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

SOLINAS_INLINE SolinasFp128 address_fused_load_weight(
    device SolinasFp128* weights,
    AddressSuffixFullLookup lookup,
    uint row,
    constant SolinasFp128* previous_phase_table,
    constant AddressFusedParams& params,
    bool use_skip_scale,
    bool write_back)
{
    SolinasFp128 weight = weights[row];
    if (params.condense != 0u) {
        if (use_skip_scale) {
            weight = solinas_mul_wide(weight, params.skip_scale);
        } else {
            uint previous_chunk = address_suffix_full_lookup_byte(lookup, params.suffix_len + 8u);
            weight = solinas_mul_wide(weight, previous_phase_table[previous_chunk]);
        }
        if (write_back) {
            weights[row] = weight;
        }
    }
    return weight;
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_operand(SolinasFp128 weight, ulong operand, bool le64) {
    if (le64 || ((operand >> 32) == 0ul)) {
        uint v = (uint)operand;
        return v == 1u ? weight : address_fused_mul_u32(weight, v);
    }
    return solinas_half_width_mul_u64(weight, operand);
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_raf1_index(
    SolinasFp128 weight,
    AddressSuffixFullBits bits)
{
    if (bits.hi == 0ul) {
        return address_fused_mul_scalar(weight, bits.lo);
    }
    SolinasFp128 idx = {uint4((uint)bits.lo, (uint)(bits.lo >> 32), (uint)bits.hi, (uint)(bits.hi >> 32))};
    return solinas_mul_wide(weight, idx);
}

SOLINAS_INLINE SolinasFp128 address_fused_mul_pow2_64(SolinasFp128 value) {
    return address_fused_mul_pow2_le32(address_fused_mul_pow2_le32(value, 32u), 32u);
}

SOLINAS_INLINE uint address_fused_single_target_slot(
    device const uchar* suffix_kinds,
    device const uchar* suffix_counts,
    uint table,
    thread uchar& kind)
{
    uint sc = (uint)suffix_counts[table];
    uchar k0 = suffix_kinds[table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES];
    uint target_slot = (sc == 2u && k0 == ADDRESS_SUFFIX_KIND_ONE) ? 1u : 0u;
    kind = suffix_kinds[table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + target_slot];
    return target_slot;
}

SOLINAS_INLINE void address_fused_sg_chunk_info(
    uint chunk,
    uint row,
    uint lane,
    uint row_end,
    uint simd_width,
    thread uint& first_chunk,
    thread bool& all_same)
{
    bool full_sg = (simd_width == 32u) && ((row - lane + simd_width) <= row_end);
    first_chunk = full_sg ? simd_broadcast_first(chunk) : 0u;
    all_same = full_sg && simd_all(chunk == first_chunk);
}

SOLINAS_INLINE SolinasFp128 address_fused_reduce_soa(
    threadgroup atomic_uint* sums,
    uint slot,
    uint chunk,
    bool soa5)
{
    return soa5
        ? address_fused_reduce_soa5(sums, slot, chunk)
        : address_fused_reduce_soa4(sums, slot, chunk);
}

SOLINAS_INLINE void address_fused_flush_soa5(
    threadgroup atomic_uint* sums,
    uint run_chunk,
    uint run_slots,
    SolinasFp128 a0,
    SolinasFp128 a1,
    SolinasFp128 a2,
    SolinasFp128 a3 = {uint4(0u)},
    SolinasFp128 a4 = {uint4(0u)})
{
    if (run_slots & 1u) address_fused_atomic_add_soa5(sums, 0u, run_chunk, a0);
    if (run_slots & 2u) address_fused_atomic_add_soa5(sums, 1u, run_chunk, a1);
    if (run_slots & 4u) address_fused_atomic_add_soa5(sums, 2u, run_chunk, a2);
    if (run_slots & 8u) address_fused_atomic_add_soa5(sums, 3u, run_chunk, a3);
    if (run_slots & 16u) address_fused_atomic_add_soa5(sums, 4u, run_chunk, a4);
}

#define ADDRESS_FUSED_REG_ACC(var, bit, val) \
    do { \
        var = ((run_slots >> (bit)) & 1u) ? solinas_add(var, (val)) : (val); \
        run_slots |= 1u << (bit); \
    } while (false)

#define ADDRESS_FUSED_ACCUMULATE(slot, value) \
    do { \
        run_sums[slot] = ((run_slots >> (slot)) & 1u) \
            ? solinas_add(run_sums[slot], (value)) \
            : (value); \
        run_slots |= 1u << (slot); \
    } while (false)

SOLINAS_INLINE void address_fused_acc_raf(
    SolinasFp128 weight,
    AddressSuffixFullBits bits,
    uint raf_flag,
    bool le64,
    ulong upper_mask,
    thread uint& run_slots,
    thread SolinasFp128& r0,
    uint b0,
    thread SolinasFp128& r1,
    uint b1,
    thread SolinasFp128& r2,
    uint b2)
{
    ADDRESS_FUSED_REG_ACC(r0, b0, weight);
    if (raf_flag == 0u) {
        if (bits.x != 0ul) {
            ADDRESS_FUSED_REG_ACC(r1, b1, address_fused_mul_operand(weight, bits.x, le64));
        }
        if (bits.y != 0ul) {
            ADDRESS_FUSED_REG_ACC(r2, b2, address_fused_mul_operand(weight, bits.y, le64));
        }
    } else {
        if (bits.hi != 0ul || bits.lo != 0ul) {
            ADDRESS_FUSED_REG_ACC(r1, b1, address_fused_mul_raf1_index(weight, bits));
        }
        if (!le64 && bits.hi == upper_mask) {
            ADDRESS_FUSED_REG_ACC(r2, b2, weight);
        }
    }
}

#define ADDRESS_FUSED_TILE_SETUP() \
    uint job_index = job_indices[dispatch_index]; \
    AddressFusedJob job = jobs[job_index]; \
    uint raf_flag = job.raf_flag & 1u; \
    bool use_skip_scale = (params.skip_active != 0u) && ((job.raf_flag >> 8) == params.phase); \
    bool le64 = params.suffix_len <= 64u; \
    ulong upper_mask = address_suffix_full_mask(le64 ? 0u : params.suffix_len - 64u); \
    uint row_start, row_end; \
    address_fused_sg_row_bounds(job, sg_id, lane, simdgroups, simd_width, row_start, row_end); \
    uint planes_needed = address_fused_planes_needed( \
        params.suffix_len, params.condense != 0u && !use_skip_scale)

#define ADDRESS_FUSED_LOAD_ROW() \
    AddressSuffixFullLookup lookup = address_fused_load_lookup(lookups, row, planes_needed); \
    SolinasFp128 weight = address_fused_load_weight( \
        weights, lookup, row, previous_phase_table, params, use_skip_scale, true); \
    uint chunk = address_suffix_full_lookup_byte(lookup, params.suffix_len)

#define ADDRESS_FUSED_LOAD_STREAM_ROW() \
    ADDRESS_FUSED_LOAD_ROW(); \
    uint first_chunk; \
    bool all_same; \
    address_fused_sg_chunk_info(chunk, row, lane, row_end, simd_width, first_chunk, all_same); \
    AddressSuffixFullBits bits = address_fused_bits(lookup, params.suffix_len, true)

SOLINAS_INLINE void address_fused_stream_raf(
    threadgroup atomic_uint* sums,
    SolinasFp128 weight,
    AddressSuffixFullBits bits,
    uint raf_flag,
    bool le64,
    ulong upper_mask,
    uint chunk,
    uint first_chunk,
    bool all_same,
    uint lane)
{
    address_fused_stream_add(sums, 1u, chunk, first_chunk, all_same, weight, true, lane);
    if (raf_flag == 0u) {
        SolinasFp128 left = bits.x != 0ul ? address_fused_mul_operand(weight, bits.x, le64) : solinas_zero();
        address_fused_stream_add(sums, 2u, chunk, first_chunk, all_same, left, bits.x != 0ul, lane);
        SolinasFp128 right = bits.y == bits.x
            ? left
            : (bits.y != 0ul ? address_fused_mul_operand(weight, bits.y, le64) : solinas_zero());
        address_fused_stream_add(sums, 3u, chunk, first_chunk, all_same, right, bits.y != 0ul, lane);
    } else {
        bool has_idx = bits.hi != 0ul || bits.lo != 0ul;
        SolinasFp128 idx_val = has_idx ? address_fused_mul_raf1_index(weight, bits) : solinas_zero();
        address_fused_stream_add(sums, 2u, chunk, first_chunk, all_same, idx_val, has_idx, lane);
        if (!le64) {
            address_fused_stream_add(sums, 3u, chunk, first_chunk, all_same, weight, bits.hi == upper_mask, lane);
        }
    }
}

SOLINAS_INLINE void address_fused_write_single_soa5(
    threadgroup atomic_uint* sums,
    device SolinasFp128* partials,
    uint job_index,
    uint tid,
    uint threads,
    bool has_suffix,
    uint target_slot,
    bool raf1_le64)
{
    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    uint r = has_suffix ? 1u : 0u;
    for (uint ch = tid; ch < ADDRESS_SUFFIX_FULL_BINS; ch += threads) {
        if (has_suffix) {
            partials[output_base + target_slot * ADDRESS_SUFFIX_FULL_BINS + ch] =
                address_fused_reduce_soa5(sums, 0u, ch);
        }
        SolinasFp128 v0 = address_fused_reduce_soa5(sums, r, ch);
        partials[output_base + 5u * ADDRESS_SUFFIX_FULL_BINS + ch] = v0;
        partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] = address_fused_reduce_soa5(sums, r + 1u, ch);
        partials[output_base + 7u * ADDRESS_SUFFIX_FULL_BINS + ch] =
            raf1_le64 ? v0 : address_fused_reduce_soa5(sums, r + 2u, ch);
    }
}

#define ADDRESS_FUSED_TG_PARAMS \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg_id [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint simdgroups [[simdgroups_per_threadgroup]], \
    uint simd_width [[threads_per_simdgroup]], \
    uint threads [[threads_per_threadgroup]]

#define ADDRESS_FUSED_TILE_PARAMS \
    device const AddressSuffixFullLookup* lookups [[buffer(0)]], \
    device SolinasFp128* weights [[buffer(1)]], \
    device const AddressFusedJob* jobs [[buffer(2)]], \
    device const uint* job_indices [[buffer(3)]], \
    constant SolinasFp128* previous_phase_table [[buffer(5)]], \
    device SolinasFp128* partials [[buffer(6)]], \
    constant AddressFusedParams& params [[buffer(7)]], \
    threadgroup atomic_uint* sums [[threadgroup(0)]], \
    uint dispatch_index [[threadgroup_position_in_grid]], \
    ADDRESS_FUSED_TG_PARAMS

#define ADDRESS_FUSED_TILE_META_PARAMS \
    ADDRESS_FUSED_TILE_PARAMS, \
    device const uchar* suffix_kinds [[buffer(4)]], \
    device const uchar* suffix_counts [[buffer(8)]]

// With an empty suffix all terms are 0 or 1, so each chunk needs only one sum of weights.
kernel void solinas_address_fused_tile_phase15(
    device const AddressSuffixFullLookup* lookups [[buffer(0)]],
    device SolinasFp128* weights [[buffer(1)]],
    device const AddressFusedJob* jobs [[buffer(2)]],
    device const uchar* suffix_kinds [[buffer(3)]],
    device const uchar* suffix_counts [[buffer(4)]],
    constant SolinasFp128* previous_phase_table [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant AddressFusedParams& params [[buffer(7)]],
    threadgroup atomic_uint* sums [[threadgroup(0)]],
    uint job_index [[threadgroup_position_in_grid]],
    ADDRESS_FUSED_TG_PARAMS)
{
    address_fused_clear_sums(sums, ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS, tid, threads);

    AddressFusedJob job = jobs[job_index];
    uint raf_flag = job.raf_flag & 1u;
    uint row_start, row_end;
    address_fused_sg_row_bounds(job, sg_id, lane, simdgroups, simd_width, row_start, row_end);
    uint run_chunk = 0xffffffffu;
    bool has_run = false;
    SolinasFp128 run_mass = solinas_zero();
    uint planes_needed = address_fused_planes_needed(0u, params.condense != 0u);
    bool write_weights = params.skip_write_weights == 0u;
    for (uint row = row_start; row < row_end; row += simd_width) {
        AddressSuffixFullLookup lookup = address_fused_load_lookup(lookups, row, planes_needed);
        SolinasFp128 weight = address_fused_load_weight(
            weights, lookup, row, previous_phase_table, params, false, write_weights);
        uint chunk = (uint)lookup.limbs[0] & 0xffu;
        if (chunk != run_chunk) {
            if (has_run) {
                address_fused_atomic_add_soa5(sums, 0u, run_chunk, run_mass);
            }
            run_chunk = chunk;
            run_mass = weight;
            has_run = true;
        } else {
            run_mass = solinas_add(run_mass, weight);
        }
    }
    if (has_run) {
        address_fused_atomic_add_soa5(sums, 0u, run_chunk, run_mass);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint suffix_count = job.table == ADDRESS_FUSED_NO_TABLE ? 0u : (uint)suffix_counts[job.table];
    AddressSuffixFullBits zero_bits = {0ul, 0ul, 0ul, 0ul, 0u, 0u};
    ulong suffix_scalars[ADDRESS_SUFFIX_FULL_MAX_SUFFIXES];
    for (uint s = 0u; s < ADDRESS_SUFFIX_FULL_MAX_SUFFIXES; s++) {
        uchar kind = s < suffix_count
            ? suffix_kinds[job.table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + s]
            : ADDRESS_SUFFIX_KIND_ONE;
        suffix_scalars[s] = kind == ADDRESS_SUFFIX_KIND_ONE
            ? 0ul
            : address_suffix_full_evaluate(kind, zero_bits);
    }

    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    SolinasFp128 zero = solinas_zero();
    for (uint ch = tid; ch < ADDRESS_SUFFIX_FULL_BINS; ch += threads) {
        SolinasFp128 mass = address_fused_reduce_soa5(sums, 0u, ch);
        for (uint s = 0u; s < suffix_count; s++) {
            ulong sc = suffix_scalars[s];
            if (sc != 0ul) {
                partials[output_base + s * ADDRESS_SUFFIX_FULL_BINS + ch] =
                    address_fused_mul_scalar(mass, sc);
            } else if (suffix_kinds[job.table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + s] != ADDRESS_SUFFIX_KIND_ONE) {
                partials[output_base + s * ADDRESS_SUFFIX_FULL_BINS + ch] = zero;
            }
        }
        partials[output_base + 5u * ADDRESS_SUFFIX_FULL_BINS + ch] = mass;
        partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] = zero;
        partials[output_base + 7u * ADDRESS_SUFFIX_FULL_BINS + ch] = raf_flag != 0u ? mass : zero;
    }
}

kernel void solinas_address_fused_tile_simple(ADDRESS_FUSED_TILE_META_PARAMS)
{
    ADDRESS_FUSED_TILE_SETUP();
    bool has_suffix = false;
    uchar kind = 0u;
    uint target_slot = 0u;
    if (job.table != ADDRESS_FUSED_NO_TABLE) {
        uint sc = (uint)suffix_counts[job.table];
        for (uint s = 0u; s < sc; s++) {
            uchar k = suffix_kinds[job.table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + s];
            if (k != ADDRESS_SUFFIX_KIND_ONE) {
                has_suffix = true;
                kind = k;
                target_slot = s;
                break;
            }
        }
    }
    bool raf1_le64 = raf_flag != 0u && le64;
    uint base_slots = raf1_le64 ? 2u : 3u;
    address_fused_clear_sums(
        sums, (base_slots + (has_suffix ? 1u : 0u)) * ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS, tid, threads);

    bool need_xy = raf_flag == 0u || (has_suffix && address_fused_kind_uses_xy(kind));
    uint run_chunk = 0xffffffffu;
    uint run_slots = 0u;
    SolinasFp128 s0 = solinas_zero(), r0 = solinas_zero(), r1 = solinas_zero(), r2 = solinas_zero();
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_ROW();
        if (chunk != run_chunk) {
            if (has_suffix) {
                address_fused_flush_soa5(sums, run_chunk, run_slots, s0, r0, r1, r2);
            } else {
                address_fused_flush_soa5(sums, run_chunk, run_slots, r0, r1, r2);
            }
            run_chunk = chunk;
            run_slots = 0u;
        }
        AddressSuffixFullBits bits = address_fused_bits(lookup, params.suffix_len, need_xy);
        if (has_suffix) {
            ulong scalar = address_suffix_full_evaluate(kind, bits);
            if (scalar != 0ul) {
                ADDRESS_FUSED_REG_ACC(s0, 0u, address_fused_mul_scalar(weight, scalar));
            }
            address_fused_acc_raf(weight, bits, raf_flag, le64, upper_mask, run_slots, r0, 1u, r1, 2u, r2, 3u);
        } else {
            address_fused_acc_raf(weight, bits, raf_flag, le64, upper_mask, run_slots, r0, 0u, r1, 1u, r2, 2u);
        }
    }
    if (has_suffix) {
        address_fused_flush_soa5(sums, run_chunk, run_slots, s0, r0, r1, r2);
    } else {
        address_fused_flush_soa5(sums, run_chunk, run_slots, r0, r1, r2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    address_fused_write_single_soa5(sums, partials, job_index, tid, threads, has_suffix, target_slot, raf1_le64);
}

// `RangeCheck` (`aligned == false`) and `RangeCheckAligned` (`aligned == true`):
// splits `RAF1 = LowerWord + 2^64 * sum(weight * hi)` so `hi == 0` avoids `solinas_mul_wide`.
kernel void solinas_address_fused_tile_range_check(ADDRESS_FUSED_TILE_META_PARAMS)
{
    ADDRESS_FUSED_TILE_SETUP();
    (void)raf_flag;
    (void)suffix_kinds;
    bool aligned = suffix_counts[job.table] == 3u;
    uint slots = (le64 ? 2u : 4u) + (aligned ? 1u : 0u);
    address_fused_clear_sums(sums, slots * ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS, tid, threads);

    ulong lo_mask = params.suffix_len < 64u ? address_suffix_full_mask(params.suffix_len) : 0xfffffffffffffffful;
    uint run_chunk = 0xffffffffu;
    uint run_slots = 0u;
    SolinasFp128 r0 = solinas_zero(), s1 = solinas_zero(), s2 = solinas_zero();
    SolinasFp128 h1 = solinas_zero(), r2 = solinas_zero();
    uint hi_slot = aligned ? 3u : 2u;
    uint r2_slot = aligned ? 4u : 3u;
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_ROW();
        if (chunk != run_chunk) {
            if (aligned) {
                address_fused_flush_soa5(sums, run_chunk, run_slots, r0, s1, s2, h1, r2);
            } else {
                address_fused_flush_soa5(sums, run_chunk, run_slots, r0, s1, h1, r2);
            }
            run_chunk = chunk;
            run_slots = 0u;
        }
        ADDRESS_FUSED_REG_ACC(r0, 0u, weight);
        ulong lo = lookup.limbs[0] & lo_mask;
        if (lo != 0ul) {
            ADDRESS_FUSED_REG_ACC(s1, 1u, address_fused_mul_scalar(weight, lo));
            if (aligned && (lo & 1ul) != 0ul) {
                ADDRESS_FUSED_REG_ACC(s2, 2u, weight);
            }
        }
        if (!le64) {
            ulong hi = lookup.limbs[1] & upper_mask;
            if (hi != 0ul) {
                ADDRESS_FUSED_REG_ACC(h1, hi_slot, address_fused_mul_scalar(weight, hi));
                if (hi == upper_mask) {
                    ADDRESS_FUSED_REG_ACC(r2, r2_slot, weight);
                }
            }
        }
    }
    if (aligned) {
        address_fused_flush_soa5(sums, run_chunk, run_slots, r0, s1, s2, h1, r2);
    } else {
        address_fused_flush_soa5(sums, run_chunk, run_slots, r0, s1, h1, r2);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    for (uint ch = tid; ch < ADDRESS_SUFFIX_FULL_BINS; ch += threads) {
        SolinasFp128 v0 = address_fused_reduce_soa5(sums, 0u, ch);
        SolinasFp128 v_lo = address_fused_reduce_soa5(sums, 1u, ch);
        partials[output_base + 1u * ADDRESS_SUFFIX_FULL_BINS + ch] = v_lo;
        if (aligned) {
            partials[output_base + 2u * ADDRESS_SUFFIX_FULL_BINS + ch] = address_fused_reduce_soa5(sums, 2u, ch);
        }
        partials[output_base + 5u * ADDRESS_SUFFIX_FULL_BINS + ch] = v0;
        if (le64) {
            partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] = v_lo;
            partials[output_base + 7u * ADDRESS_SUFFIX_FULL_BINS + ch] = v0;
        } else {
            SolinasFp128 v_hi = address_fused_reduce_soa5(sums, hi_slot, ch);
            partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] =
                solinas_add(v_lo, address_fused_mul_pow2_64(v_hi));
            partials[output_base + 7u * ADDRESS_SUFFIX_FULL_BINS + ch] = address_fused_reduce_soa5(sums, r2_slot, ch);
        }
    }
}

kernel void solinas_address_fused_tile_single_stream(ADDRESS_FUSED_TILE_META_PARAMS)
{
    ADDRESS_FUSED_TILE_SETUP();
    uchar kind;
    uint target_slot = address_fused_single_target_slot(suffix_kinds, suffix_counts, job.table, kind);
    bool is_cmp = kind >= 12u && kind <= 16u;
    bool raf1_le64 = raf_flag != 0u && le64;
    address_fused_clear_sums(
        sums, (raf1_le64 ? 3u : 4u) * ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS, tid, threads);

    uint rot_shift = (kind == 39u) ? 16u : (kind == 40u) ? 12u : (kind == 41u) ? 8u
        : (kind == 42u) ? 7u : (kind == 48u) ? 22u : (kind == 49u) ? 19u : (kind == 50u) ? 6u : 0u;
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_STREAM_ROW();
        SolinasFp128 sv = weight;
        bool sv_active;
        if (is_cmp) {
            sv_active = (kind == 12u) ? (bits.x < bits.y)
                : (kind == 13u) ? (bits.x > bits.y)
                : (kind == 14u) ? (bits.x == bits.y)
                : (kind == 15u) ? (bits.x == 0ul)
                : (bits.y == 0ul);
        } else if (rot_shift != 0u) {
            uint rot = address_suffix_full_rotate_right_32((uint)bits.x ^ (uint)bits.y, rot_shift);
            sv_active = rot != 0u;
            if (sv_active && rot != 1u) {
                sv = address_fused_mul_u32(weight, rot);
            }
        } else {
            ulong scalar = (kind == 1u) ? (bits.x & bits.y)
                : (kind == 2u) ? (bits.x & ~bits.y)
                : (kind == 3u) ? (bits.x ^ bits.y)
                : (bits.x | bits.y);
            sv_active = scalar != 0ul;
            if (sv_active) {
                sv = address_fused_mul_operand(weight, scalar, le64);
            }
        }
        address_fused_stream_add(sums, 0u, chunk, first_chunk, all_same, sv, sv_active, lane);
        address_fused_stream_raf(sums, weight, bits, raf_flag, le64, upper_mask, chunk, first_chunk, all_same, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    address_fused_write_single_soa5(sums, partials, job_index, tid, threads, true, target_slot, raf1_le64);
}

kernel void solinas_address_fused_tile_shiftw(ADDRESS_FUSED_TILE_META_PARAMS)
{
    ADDRESS_FUSED_TILE_SETUP();
    (void)raf_flag;
    (void)upper_mask;
    (void)suffix_counts;
    bool is_srlw = suffix_kinds[job.table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES] == 30u;
    bool need_x31y0 = is_srlw && params.suffix_len >= 64u;
    bool soa5 = !need_x31y0;
    uint clear_words = need_x31y0
        ? (7u * ADDRESS_FUSED_WORDS * ADDRESS_SUFFIX_FULL_BINS)
        : (6u * ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS);
    address_fused_clear_sums(sums, clear_words, tid, threads);

    uint op_len = params.suffix_len / 2u;
    uint len32 = min(op_len, 32u);
    uint mask32 = len32 == 32u ? 0xffffffffu : ((1u << len32) - 1u);
    uint r_off = need_x31y0 ? 4u : 3u;
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_STREAM_ROW();
        uint x32 = (uint)bits.x;
        uint y32 = (uint)bits.y;
        uint inv = (~y32) & mask32;
        uint leading = inv == 0u ? len32 : (uint)clz(inv << (32u - len32));
        uint tz = bits.y == 0ul ? op_len : min((uint)ctz(bits.y), op_len);
        bool x_is_32 = le64 || ((bits.x >> 32) == 0ul);
        SolinasFp128 cx = bits.x != 0ul ? address_fused_mul_operand(weight, bits.x, le64) : solinas_zero();
        SolinasFp128 cy = bits.y != 0ul ? address_fused_mul_operand(weight, bits.y, le64) : solinas_zero();
        uint rsw = tz < 32u ? (x32 >> tz) : 0u;
        SolinasFp128 v_rsw = (tz == 0u && x_is_32)
            ? cx
            : (rsw <= 1u ? weight : address_fused_mul_u32(weight, rsw));
        SolinasFp128 v_help = address_fused_mul_pow2_le32(weight, leading);

        if (is_srlw) {
            address_fused_stream_add(sums, 0u, chunk, first_chunk, all_same, v_rsw, rsw != 0u, lane, soa5);
            address_fused_stream_add(sums, 1u, chunk, first_chunk, all_same, v_help, true, lane, soa5);
            address_fused_stream_add(sums, 2u, chunk, first_chunk, all_same, weight, (bits.lo & 1ul) != 0ul, lane, soa5);
            if (need_x31y0) {
                bool x31y0 = ((x32 >> 31) & (y32 & 1u)) != 0u;
                address_fused_stream_add(sums, 3u, chunk, first_chunk, all_same, weight, x31y0, lane, false);
            }
        } else {
            uint lsw = leading < 32u ? ((x32 & ~y32) << leading) : 0u;
            SolinasFp128 v_lsw = lsw <= 1u ? weight : address_fused_mul_u32(weight, lsw);
            address_fused_stream_add(sums, 0u, chunk, first_chunk, all_same, v_help, true, lane);
            address_fused_stream_add(sums, 1u, chunk, first_chunk, all_same, v_rsw, rsw != 0u, lane);
            address_fused_stream_add(sums, 2u, chunk, first_chunk, all_same, v_lsw, lsw != 0u, lane);
        }
        address_fused_stream_add(sums, r_off, chunk, first_chunk, all_same, weight, true, lane, soa5);
        address_fused_stream_add(sums, r_off + 1u, chunk, first_chunk, all_same, cx, bits.x != 0ul, lane, soa5);
        address_fused_stream_add(sums, r_off + 2u, chunk, first_chunk, all_same, cy, bits.y != 0ul, lane, soa5);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    SolinasFp128 zero = solinas_zero();
    for (uint ch = tid; ch < ADDRESS_SUFFIX_FULL_BINS; ch += threads) {
        for (uint s = 0u; s < 3u; s++) {
            partials[output_base + s * ADDRESS_SUFFIX_FULL_BINS + ch] = address_fused_reduce_soa(sums, s, ch, soa5);
        }
        if (is_srlw) {
            partials[output_base + 3u * ADDRESS_SUFFIX_FULL_BINS + ch] =
                need_x31y0 ? address_fused_reduce_soa4(sums, 3u, ch) : zero;
        }
        for (uint l = 0u; l < 3u; l++) {
            partials[output_base + (5u + l) * ADDRESS_SUFFIX_FULL_BINS + ch] =
                address_fused_reduce_soa(sums, r_off + l, ch, soa5);
        }
    }
}

kernel void solinas_address_fused_tile_sign_extend_w(ADDRESS_FUSED_TILE_PARAMS)
{
    ADDRESS_FUSED_TILE_SETUP();
    (void)raf_flag;
    bool lt32 = params.suffix_len < 32u;
    bool le32 = params.suffix_len <= 32u;
    uint slots = lt32 ? 2u : (le32 ? 3u : (le64 ? 4u : 5u));
    address_fused_clear_sums(sums, slots * ADDRESS_FUSED_SOA5_WORDS * ADDRESS_SUFFIX_FULL_BINS, tid, threads);

    ulong lo_mask = params.suffix_len < 64u ? address_suffix_full_mask(params.suffix_len) : 0xfffffffffffffffful;
    uint run_chunk = 0xffffffffu;
    uint run_slots = 0u;
    SolinasFp128 r0 = solinas_zero(), r1 = solinas_zero(), s2 = solinas_zero(), s1 = solinas_zero(), r2 = solinas_zero();
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_ROW();
        if (chunk != run_chunk) {
            address_fused_flush_soa5(sums, run_chunk, run_slots, r0, r1, s2, s1, r2);
            run_chunk = chunk;
            run_slots = 0u;
        }
        ADDRESS_FUSED_REG_ACC(r0, 0u, weight);
        ulong lo = lookup.limbs[0] & lo_mask;
        uint lo32 = (uint)lo;
        if (le32) {
            if (lo32 != 0u) {
                ADDRESS_FUSED_REG_ACC(r1, 1u, lo32 == 1u ? weight : address_fused_mul_u32(weight, lo32));
            }
            if (!lt32 && ((lo32 >> 31) != 0u)) {
                ADDRESS_FUSED_REG_ACC(s2, 2u, weight);
            }
        } else {
            if (lo32 != 0u) {
                ADDRESS_FUSED_REG_ACC(s1, 3u, lo32 == 1u ? weight : address_fused_mul_u32(weight, lo32));
            }
            if ((lo32 >> 31) != 0u) {
                ADDRESS_FUSED_REG_ACC(s2, 2u, weight);
            }
            uint lo_hi = (uint)(lo >> 32);
            ulong hi = le64 ? 0ul : (lookup.limbs[1] & upper_mask);
            if (hi == 0ul) {
                if (lo_hi != 0u) {
                    ADDRESS_FUSED_REG_ACC(r1, 1u, lo_hi == 1u ? weight : address_fused_mul_u32(weight, lo_hi));
                }
            } else {
                SolinasFp128 contrib = (hi >> 32) == 0ul
                    ? solinas_half_width_mul_u64(weight, (ulong)lo_hi | (hi << 32))
                    : solinas_mul_wide(weight, SolinasFp128{uint4(lo_hi, (uint)hi, (uint)(hi >> 32), 0u)});
                ADDRESS_FUSED_REG_ACC(r1, 1u, contrib);
                if (hi == upper_mask) {
                    ADDRESS_FUSED_REG_ACC(r2, 4u, weight);
                }
            }
        }
    }
    address_fused_flush_soa5(sums, run_chunk, run_slots, r0, r1, s2, s1, r2);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    for (uint ch = tid; ch < ADDRESS_SUFFIX_FULL_BINS; ch += threads) {
        SolinasFp128 v0 = address_fused_reduce_soa5(sums, 0u, ch);
        SolinasFp128 v1 = address_fused_reduce_soa5(sums, 1u, ch);
        if (le32) {
            partials[output_base + 1u * ADDRESS_SUFFIX_FULL_BINS + ch] = v1;
            partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] = v1;
        } else {
            SolinasFp128 v_lo32 = address_fused_reduce_soa5(sums, 3u, ch);
            partials[output_base + 1u * ADDRESS_SUFFIX_FULL_BINS + ch] = v_lo32;
            partials[output_base + 6u * ADDRESS_SUFFIX_FULL_BINS + ch] =
                solinas_add(v_lo32, address_fused_mul_pow2_le32(v1, 32u));
        }
        partials[output_base + 2u * ADDRESS_SUFFIX_FULL_BINS + ch] = lt32
            ? v0
            : solinas_half_width_mul_u64(address_fused_reduce_soa5(sums, 2u, ch), 0xffffffff00000000ul);
        partials[output_base + 5u * ADDRESS_SUFFIX_FULL_BINS + ch] = v0;
        partials[output_base + 7u * ADDRESS_SUFFIX_FULL_BINS + ch] = le64 ? v0 : address_fused_reduce_soa5(sums, 4u, ch);
    }
}

kernel void solinas_address_fused_tile(ADDRESS_FUSED_TILE_META_PARAMS)
{
    address_fused_clear_sums(sums, ADDRESS_FUSED_FIELDS * ADDRESS_FUSED_WORDS, tid, threads);
    ADDRESS_FUSED_TILE_SETUP();
    uint suffix_count = job.table == ADDRESS_FUSED_NO_TABLE ? 0u : (uint)suffix_counts[job.table];
    uchar kinds[ADDRESS_SUFFIX_FULL_MAX_SUFFIXES];
    bool need_xy = raf_flag == 0u;
    for (uint s = 0u; s < ADDRESS_SUFFIX_FULL_MAX_SUFFIXES; s++) {
        uchar k = s < suffix_count
            ? suffix_kinds[job.table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + s]
            : ADDRESS_SUFFIX_KIND_ONE;
        kinds[s] = k;
        if (k != ADDRESS_SUFFIX_KIND_ONE && address_fused_kind_uses_xy(k)) {
            need_xy = true;
        }
    }
    uint run_chunk = 0xffffffffu;
    uint run_slots = 0u;
    SolinasFp128 run_sums[ADDRESS_FUSED_SLOTS];
    for (uint row = row_start; row < row_end; row += simd_width) {
        ADDRESS_FUSED_LOAD_ROW();
        if (chunk != run_chunk) {
            for (uint slot = 0u; slot < ADDRESS_FUSED_SLOTS; slot++) {
                if ((run_slots >> slot) & 1u) {
                    address_fused_atomic_add_soa4(sums, slot, run_chunk, run_sums[slot]);
                }
            }
            run_chunk = chunk;
            run_slots = 0u;
        }
        AddressSuffixFullBits bits = address_fused_bits(lookup, params.suffix_len, need_xy);
        for (uint suffix = 0u; suffix < suffix_count; suffix++) {
            uchar kind = kinds[suffix];
            if (kind == ADDRESS_SUFFIX_KIND_ONE) {
                continue;
            }
            ulong scalar = address_suffix_full_evaluate(kind, bits);
            if (scalar != 0ul) {
                ADDRESS_FUSED_ACCUMULATE(suffix, address_fused_mul_scalar(weight, scalar));
            }
        }
        ADDRESS_FUSED_ACCUMULATE(ADDRESS_SUFFIX_FULL_MAX_SUFFIXES, weight);
        if (raf_flag == 0u) {
            if (bits.x != 0ul) {
                ADDRESS_FUSED_ACCUMULATE(
                    ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + 1u,
                    address_fused_mul_operand(weight, bits.x, le64));
            }
            if (bits.y != 0ul) {
                ADDRESS_FUSED_ACCUMULATE(
                    ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + 2u,
                    address_fused_mul_operand(weight, bits.y, le64));
            }
        } else {
            if (bits.hi != 0ul || bits.lo != 0ul) {
                ADDRESS_FUSED_ACCUMULATE(
                    ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + 1u,
                    address_fused_mul_raf1_index(weight, bits));
            }
            if (bits.hi == upper_mask) {
                ADDRESS_FUSED_ACCUMULATE(ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + 2u, weight);
            }
        }
    }
    for (uint slot = 0u; slot < ADDRESS_FUSED_SLOTS; slot++) {
        if ((run_slots >> slot) & 1u) {
            address_fused_atomic_add_soa4(sums, slot, run_chunk, run_sums[slot]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_base = job_index * ADDRESS_FUSED_FIELDS;
    for (uint field = tid; field < ADDRESS_FUSED_FIELDS; field += threads) {
        uint slot = field / ADDRESS_SUFFIX_FULL_BINS;
        uint ch = field & (ADDRESS_SUFFIX_FULL_BINS - 1u);
        partials[output_base + field] = address_fused_reduce_soa4(sums, slot, ch);
    }
}

// Split a table's chunks across eight threadgroups so large tables do not serialize on one group.
kernel void solinas_address_fused_suffix_finalize(
    device const SolinasFp128* partials [[buffer(0)]],
    device const AddressSuffixFullTable* tables [[buffer(1)]],
    device SolinasFp128* output [[buffer(2)]],
    device const uchar* suffix_kinds [[buffer(3)]],
    device const AddressFusedJob* jobs [[buffer(4)]],
    constant AddressFusedParams& params [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup SolinasFp128 shared[256];
    uint table = tg_id >> 3;
    uint sub = tg_id & 7u;
    uint chunk = (sub << 5) + lane;
    AddressSuffixFullTable descriptor = tables[table];
    uint sc = descriptor.suffix_count;
    if (descriptor.job_start == descriptor.job_end) {
        if (sg_id == 0u) {
            SolinasFp128 zero = solinas_zero();
            for (uint slot = 0u; slot < sc; slot++) {
                output[(descriptor.output_start + slot) * ADDRESS_SUFFIX_FULL_BINS + chunk] = zero;
            }
        }
        return;
    }
    for (uint slot = 0u; slot < sc; slot++) {
        // The constant-one suffix sums the same weights as the RAF mass lane.
        uint source = suffix_kinds[table * ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + slot]
                == ADDRESS_SUFFIX_KIND_ONE
            ? ADDRESS_SUFFIX_FULL_MAX_SUFFIXES * ADDRESS_SUFFIX_FULL_BINS + chunk
            : slot * ADDRESS_SUFFIX_FULL_BINS + chunk;
        SolinasFp128 sum = solinas_zero();
        for (uint job = descriptor.job_start + sg_id; job < descriptor.job_end; job += 8u) {
            uint skip_until = jobs[job].raf_flag >> 8;
            if (params.skip_active != 0u && params.phase < skip_until) {
                continue;
            }
            sum = solinas_add(sum, partials[job * ADDRESS_FUSED_FIELDS + source]);
        }
        shared[(sg_id << 5) + lane] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0u) {
            SolinasFp128 total = shared[lane];
            for (uint s = 1u; s < 8u; s++) {
                total = solinas_add(total, shared[(s << 5) + lane]);
            }
            output[(descriptor.output_start + slot) * ADDRESS_SUFFIX_FULL_BINS + chunk] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct AddressFusedRafFinalizeParams {
    uint raf0_offset;
    uint raf0_count;
    uint raf1_offset;
    uint raf1_count;
};

// The host partitions `raf_job_indices` by flag and phase, so the kernel only visits active jobs.
kernel void solinas_address_fused_raf_finalize(
    device const SolinasFp128* partials [[buffer(0)]],
    device const uint* raf_job_indices [[buffer(1)]],
    device SolinasFp128* output [[buffer(2)]],
    constant AddressFusedRafFinalizeParams& params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint simd_width [[threads_per_simdgroup]])
{
    threadgroup SolinasFp128 shared[256];
    uint group = tg_id >> 3;
    uint sub = tg_id & 7u;
    uint chunk = sub * simd_width + lane;
    uint raf_flag = group / ADDRESS_FUSED_RAF_LANES;
    uint raf_lane = group % ADDRESS_FUSED_RAF_LANES;
    uint field = (ADDRESS_SUFFIX_FULL_MAX_SUFFIXES + raf_lane) * ADDRESS_SUFFIX_FULL_BINS + chunk;
    uint start = raf_flag == 0u ? params.raf0_offset : params.raf1_offset;
    uint count = raf_flag == 0u ? params.raf0_count : params.raf1_count;
    SolinasFp128 sum = solinas_zero();
    for (uint idx = sg_id; idx < count; idx += simdgroups) {
        uint job = raf_job_indices[start + idx];
        sum = solinas_add(sum, partials[job * ADDRESS_FUSED_FIELDS + field]);
    }
    shared[sg_id * simd_width + lane] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u) {
        SolinasFp128 total = shared[lane];
        for (uint s = 1u; s < simdgroups; s++) {
            total = solinas_add(total, shared[s * simd_width + lane]);
        }
        output[group * ADDRESS_SUFFIX_FULL_BINS + chunk] = total;
    }
}
