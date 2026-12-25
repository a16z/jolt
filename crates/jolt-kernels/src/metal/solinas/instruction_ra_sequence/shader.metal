#define INSTRUCTION_RA_GROUPS 8u
#define INSTRUCTION_RA_SAMPLES 4u
#define INSTRUCTION_RA_PAD_PAIR_STRIDE 260u
#define INSTRUCTION_RA_PAD_BR8_STRIDE 132u
#define INSTRUCTION_RA_PAD_BR16_STRIDE 260u

struct InstructionRaFirstMessageParams {
    uint e_in_length;
    uint e_out_length;
    uint rows;
    uint x_out_base;
};

struct InstructionRaMaterializeParams {
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint rows;
};

struct InstructionRaReductionParams {
    uint input_count;
    uint output_count;
    uint2 reserved;
};

struct InstructionRaLinear {
    SolinasFp128 at_one;
    SolinasFp128 at_infinity;
};

struct InstructionRaQuadratic {
    SolinasFp128 at_one;
    SolinasFp128 at_two;
    SolinasFp128 at_infinity;
};

SOLINAS_INLINE InstructionRaQuadratic instruction_ra_quadratic(
    InstructionRaLinear lhs,
    InstructionRaLinear rhs)
{
    InstructionRaQuadratic result;
    result.at_one = solinas_mul_wide(lhs.at_one, rhs.at_one);
    result.at_two = solinas_mul_wide(
        solinas_add(lhs.at_one, lhs.at_infinity),
        solinas_add(rhs.at_one, rhs.at_infinity));
    result.at_infinity = solinas_mul_wide(lhs.at_infinity, rhs.at_infinity);
    return result;
}

SOLINAS_INLINE uint instruction_ra_group_word_offset(uint group, uint rows) {
    return group < (INSTRUCTION_RA_GROUPS / 2u) ? rows : 0u;
}

SOLINAS_INLINE SolinasFp128 instruction_ra_sub_fast(SolinasFp128 a, SolinasFp128 b) {
    ulong a_lo = as_type<ulong>(a.limb.xy);
    ulong a_hi = as_type<ulong>(a.limb.zw);
    ulong b_lo = as_type<ulong>(b.limb.xy);
    ulong b_hi = as_type<ulong>(b.limb.zw);
    ulong d_lo = a_lo - b_lo;
    ulong bor0 = a_lo < b_lo ? 1ul : 0ul;
    ulong d_hi = a_hi - b_hi - bor0;
    if ((a_hi < b_hi) || ((a_hi == b_hi) && (a_lo < b_lo))) {
        ulong bor1 = d_lo < (ulong)SOLINAS_OFFSET ? 1ul : 0ul;
        d_lo -= (ulong)SOLINAS_OFFSET;
        d_hi -= bor1;
    }
    SolinasFp128 out;
    out.limb.xy = as_type<uint2>(d_lo);
    out.limb.zw = as_type<uint2>(d_hi);
    return out;
}

SOLINAS_INLINE ulong instruction_ra_simd_or_u64(ulong v) {
    return ((ulong)simd_or((uint)(v >> 32)) << 32) | (ulong)simd_or((uint)v);
}

SOLINAS_INLINE SolinasFp128 instruction_ra_quadratic_at_three_fast(InstructionRaQuadratic value) {
    SolinasFp128 sum = solinas_add(value.at_two, value.at_infinity);
    return instruction_ra_sub_fast(solinas_add(sum, sum), value.at_one);
}

SOLINAS_INLINE SolinasFp128 instruction_ra_u64sum_reduce(ulong s0, ulong s1, ulong s2, ulong s3) {
    SolinasSum160 acc;
    acc.limb[0] = (uint)s0;
    ulong t = s1 + (s0 >> 32);
    acc.limb[1] = (uint)t;
    t = s2 + (t >> 32);
    acc.limb[2] = (uint)t;
    t = s3 + (t >> 32);
    acc.limb[3] = (uint)t;
    acc.limb[4] = (uint)(t >> 32);
    return solinas_reduce_sum160(acc);
}

SOLINAS_INLINE SolinasFp128 instruction_ra_shuffle_xor_1(SolinasFp128 v) {
    SolinasFp128 o;
    o.limb = simd_shuffle_xor(v.limb, 1u);
    return o;
}

SOLINAS_INLINE SolinasFp128 instruction_ra_simd_sum_16_eo(SolinasFp128 v) {
    for (uint offset = 16u; offset >= 2u; offset >>= 1u) {
        SolinasFp128 other;
        other.limb = simd_shuffle_down(v.limb, offset);
        v = solinas_add(v, other);
    }
    return v;
}

SOLINAS_INLINE void instruction_ra_coop_finish_block(
    SolinasFp128 s0,
    SolinasFp128 s1,
    SolinasFp128 e_out,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups,
    bool scale_e_out = true)
{
    SolinasFp128 r0 = instruction_ra_simd_sum_16_eo(s0);
    SolinasFp128 r1 = instruction_ra_simd_sum_16_eo(s1);
    if (lane_in_simd == 0u) {
        shared[0u * simdgroups + simdgroup] = r0;
        shared[1u * simdgroups + simdgroup] = r1;
    } else if (lane_in_simd == 1u) {
        shared[2u * simdgroups + simdgroup] = r0;
        shared[3u * simdgroups + simdgroup] = r1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        for (uint sample = 0u; sample < INSTRUCTION_RA_SAMPLES; sample++) {
            SolinasFp128 v = lane_in_simd < simdgroups
                ? shared[sample * simdgroups + lane_in_simd]
                : solinas_zero();
            v = solinas_simd_sum_32(v);
            if (lane_in_simd == 0u) {
                partials[sample * e_out_length + x_out] =
                    scale_e_out ? solinas_mul_wide(e_out, v) : v;
            }
        }
    }
}

// Symmetric two-lane cooperative evaluation of one four-factor group into two
// wide accumulators per thread. Even lane (`side == 0`) holds `at_zero[0..3]`
// and accumulates q(1), q(2); odd lane (`side == 1`) holds `at_one[0..3]` and
// accumulates q(3), q(inf).
SOLINAS_INLINE void instruction_ra_coop_group(
    thread const SolinasFp128* my_val,
    uint side,
    thread SolinasWide288& q0,
    thread SolinasWide288& q1)
{
    SolinasFp128 other0 = instruction_ra_shuffle_xor_1(side == 0u ? my_val[2] : my_val[0]);
    SolinasFp128 other1 = instruction_ra_shuffle_xor_1(side == 0u ? my_val[3] : my_val[1]);

    SolinasFp128 z0 = (side == 0u) ? my_val[0] : other0;
    SolinasFp128 o0 = (side == 0u) ? other0 : my_val[2];
    SolinasFp128 z1 = (side == 0u) ? my_val[1] : other1;
    SolinasFp128 o1 = (side == 0u) ? other1 : my_val[3];

    InstructionRaLinear f0 = {o0, instruction_ra_sub_fast(o0, z0)};
    InstructionRaLinear f1 = {o1, instruction_ra_sub_fast(o1, z1)};

    InstructionRaQuadratic quad = instruction_ra_quadratic(f0, f1);
    SolinasFp128 at3 = instruction_ra_quadratic_at_three_fast(quad);

    SolinasFp128 p0_other = instruction_ra_shuffle_xor_1(side == 0u ? at3 : quad.at_one);
    SolinasFp128 p1_other = instruction_ra_shuffle_xor_1(side == 0u ? quad.at_infinity : quad.at_two);

    SolinasFp128 a0 = (side == 0u) ? quad.at_one : p0_other;
    SolinasFp128 b0 = (side == 0u) ? p0_other : at3;
    SolinasFp128 a1 = (side == 0u) ? quad.at_two : p1_other;
    SolinasFp128 b1 = (side == 0u) ? p1_other : quad.at_infinity;

    solinas_wide288_add(q0, solinas_product_wide(a0, b0));
    solinas_wide288_add(q1, solinas_product_wide(a1, b1));
}

SOLINAS_INLINE void instruction_ra_precompute_zeros_4bit(
    uint branch_width,
    uint factor_stride,
    bool use_pairs,
    device const SolinasFp128* tables,
    threadgroup SolinasFp128* zero_factors,
    threadgroup SolinasFp128* zero_prods,
    threadgroup SolinasFp128* zero_half_prods,
    uint simdgroup,
    uint lane_in_simd)
{
    if (simdgroup == 0u && lane_in_simd < 32u) {
        uint factor = lane_in_simd;
        SolinasSum160 sum = solinas_sum160_zero();
        if (use_pairs) {
            uint pairs_per_side = branch_width / 2u;
            for (uint rp = 0u; rp < pairs_per_side; rp++) {
                solinas_sum160_add(sum, tables[(factor * pairs_per_side + rp) * factor_stride]);
            }
        } else {
            uint base = factor * factor_stride;
            for (uint offset = 0u; offset < branch_width; offset++) {
                solinas_sum160_add(sum, tables[base + offset * 16u]);
            }
        }
        zero_factors[factor] = solinas_reduce_sum160(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u && lane_in_simd < 8u) {
        uint first = lane_in_simd * 4u;
        SolinasFp128 p01 = solinas_mul_wide(zero_factors[first], zero_factors[first + 1u]);
        SolinasFp128 p23 = solinas_mul_wide(zero_factors[first + 2u], zero_factors[first + 3u]);
        zero_prods[lane_in_simd] = solinas_mul_wide(p01, p23);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u && lane_in_simd < 2u) {
        SolinasSum160 sum = solinas_sum160_zero();
        for (uint g = 0u; g < 4u; g++) {
            solinas_sum160_add(sum, zero_prods[lane_in_simd * 4u + g]);
        }
        zero_half_prods[lane_in_simd] = solinas_reduce_sum160(sum);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Position of the `k`-th (from 0) set bit of an even-bit `mask` (every odd bit
// zero). Returns an even lane in 0..=30 for every `k` (clamping to 30 when
// `k >= popcount(mask)`), so adding `side` (0 or 1) always yields a valid
// SIMD lane ID in 0..31 for `simd_shuffle`.
SOLINAS_INLINE uint instruction_ra_select_even_bit(uint mask, uint k) {
    uint position = 0u;
    for (uint width = 16u; width >= 2u; width >>= 1u) {
        uint low = popcount(mask & ((1u << width) - 1u));
        if (k >= low) {
            k -= low;
            mask >>= width;
            position += width;
        }
    }
    return position;
}

// One width-2 (x_in, group) item: `bits` holds the group's 16-bit chunks of
// this lane's two rows, `xg` is `(x_in << 3) | group`, which fits 32 bits
// because x_in < rows / 4 and the host admits only power-of-two `rows` that
// convert to u32. `e_in[x_in]` is folded into the first factor, so items of
// different x_in share `q0` and `q1`.
SOLINAS_INLINE void instruction_ra_coop_w2_item(
    uint bits,
    uint xg,
    uint side,
    device const SolinasFp128* tables,
    device const SolinasFp128* e_in,
    thread SolinasWide288& q0,
    thread SolinasWide288& q1)
{
    uint ff = (xg & 7u) * 4u;
    uint first_row = bits >> 16;
    uint second_row = bits & 0xffffu;
    SolinasFp128 mv[4];
    for (uint l = 0u; l < 4u; l++) {
        uint sh = (3u - l) * 4u;
        uint idx = (((first_row >> sh) & 15u) << 4) | ((second_row >> sh) & 15u);
        mv[l] = tables[(ff + l) * INSTRUCTION_RA_PAD_PAIR_STRIDE + idx];
    }
    mv[0] = solinas_mul_wide(e_in[xg >> 3], mv[0]);
    instruction_ra_coop_group(mv, side, q0, q1);
}

#define INSTRUCTION_RA_LAZY_PARAMS \
    device const ulong* lookups [[buffer(0)]], \
    device const SolinasFp128* tables [[buffer(2)]], \
    device const SolinasFp128* e_in [[buffer(3)]], \
    device const SolinasFp128* e_out [[buffer(4)]], \
    device SolinasFp128* partials [[buffer(5)]], \
    constant InstructionRaFirstMessageParams& params [[buffer(6)]], \
    threadgroup SolinasFp128* shared [[threadgroup(0)]], \
    uint x_out [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint simd_width [[threads_per_simdgroup]], \
    uint simdgroups [[simdgroups_per_threadgroup]]

kernel void solinas_instruction_ra_message_width_2(INSTRUCTION_RA_LAZY_PARAMS)
{
    threadgroup SolinasFp128 zero_factors[32];
    threadgroup SolinasFp128 zero_prods[8];
    threadgroup SolinasFp128 zero_half_prods[2];
    instruction_ra_precompute_zeros_4bit(
        2u, INSTRUCTION_RA_PAD_PAIR_STRIDE, true, tables,
        zero_factors, zero_prods, zero_half_prods, sg, lane);

    uint side = lane & 1u;
    uint slot = lane >> 1;
    uint pair_tid = (sg * simd_width + lane) >> 1u;
    uint pairs_step = (simdgroups * simd_width) >> 1u;
    SolinasWide288 q0 = solinas_wide288_zero();
    SolinasWide288 q1 = solinas_wide288_zero();
    // Slots below `queued` (SIMD-uniform) hold one item each.
    uint queued = 0u;
    uint queued_bits = 0u;
    uint queued_xg = 0u;

    for (uint x_base = 0u; x_base < params.e_in_length; x_base += pairs_step) {
        uint x_in = x_base + pair_tid;
        bool valid = x_in < params.e_in_length;
        ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
        ulong orig = 4ul * pair + 2ul * (ulong)side;
        SolinasSum160 zero_q = solinas_sum160_zero();
        bool any_zero = false;
        for (uint wh = 0u; wh < 2u; wh++) {
            ulong2 w = valid
                ? *(device const ulong2*)(lookups + (wh == 0u ? (ulong)params.rows : 0ul) + orig)
                : ulong2(0ul);
            for (uint g = 0u; g < 4u; g++) {
                uint group = wh * 4u + g;
                uint gshift = (3u - g) * 16u;
                uint bits = (((uint)(w.x >> gshift) & 0xffffu) << 16)
                    | ((uint)(w.y >> gshift) & 0xffffu);
                bool pair_zero = valid && (bits | simd_shuffle_xor(bits, (ushort)1)) == 0u;
                if (pair_zero) {
                    solinas_sum160_add(zero_q, zero_prods[group]);
                    any_zero = true;
                }
                // Even lanes stand for their pair; `valid && !pair_zero` is pair-uniform.
                uint fresh_mask =
                    (uint)(ulong)simd_ballot(valid && !pair_zero) & 0x55555555u;
                uint fresh = popcount(fresh_mask);
                uint xg = (x_in << 3) | group;
                uint source = instruction_ra_select_even_bit(fresh_mask, (slot - queued) & 15u) + side;
                uint moved_bits = simd_shuffle(bits, (ushort)source);
                uint moved_xg = simd_shuffle(xg, (ushort)source);
                if (queued + fresh >= 16u) {
                    uint run_bits = slot < queued ? queued_bits : moved_bits;
                    uint run_xg = slot < queued ? queued_xg : moved_xg;
                    uint carry = instruction_ra_select_even_bit(fresh_mask, (16u - queued + slot) & 15u) + side;
                    queued_bits = simd_shuffle(bits, (ushort)carry);
                    queued_xg = simd_shuffle(xg, (ushort)carry);
                    queued = queued + fresh - 16u;
                    instruction_ra_coop_w2_item(run_bits, run_xg, side, tables, e_in, q0, q1);
                } else {
                    if (slot >= queued) {
                        queued_bits = moved_bits;
                        queued_xg = moved_xg;
                    }
                    queued += fresh;
                }
            }
        }
        if (any_zero) {
            SolinasWide256 z = solinas_product_wide(e_in[x_in], solinas_reduce_sum160(zero_q));
            solinas_wide288_add(q0, z);
            if (side == 0u) {
                solinas_wide288_add(q1, z);
            }
        }
    }
    if (slot < queued) {
        instruction_ra_coop_w2_item(queued_bits, queued_xg, side, tables, e_in, q0, q1);
    }

    instruction_ra_coop_finish_block(
        solinas_reduce_wide288(q0),
        solinas_reduce_wide288(q1),
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane,
        sg,
        simdgroups);
}

#define RA_ACC4(tbl, base, vec, sh) \
    do { \
        SolinasFp128 _v; \
        _v = (tbl)[(base) +  0u + ((uint)((vec).x >> (sh)) & 15u)]; s0 += _v.limb.x; s1 += _v.limb.y; s2 += _v.limb.z; s3 += _v.limb.w; \
        _v = (tbl)[(base) + 16u + ((uint)((vec).y >> (sh)) & 15u)]; s0 += _v.limb.x; s1 += _v.limb.y; s2 += _v.limb.z; s3 += _v.limb.w; \
        _v = (tbl)[(base) + 32u + ((uint)((vec).z >> (sh)) & 15u)]; s0 += _v.limb.x; s1 += _v.limb.y; s2 += _v.limb.z; s3 += _v.limb.w; \
        _v = (tbl)[(base) + 48u + ((uint)((vec).w >> (sh)) & 15u)]; s0 += _v.limb.x; s1 += _v.limb.y; s2 += _v.limb.z; s3 += _v.limb.w; \
    } while (false)

SOLINAS_INLINE void instruction_ra_coop_accum_row(
    SolinasFp128 ew,
    SolinasSum160 zero_q,
    bool any_nz,
    SolinasWide288 q0,
    SolinasWide288 q1,
    uint side,
    thread SolinasSum160& ls0,
    thread SolinasSum160& ls1)
{
    SolinasFp128 zr = solinas_reduce_sum160(zero_q);
    if (!any_nz) {
        SolinasFp128 sc = solinas_mul_wide(ew, zr);
        solinas_sum160_add(ls0, sc);
        if (side == 0u) {
            solinas_sum160_add(ls1, sc);
        }
    } else {
        SolinasFp128 r0 = solinas_reduce_wide288(q0);
        SolinasFp128 r1 = solinas_reduce_wide288(q1);
        solinas_sum160_add(ls0, solinas_mul_wide(ew, solinas_add(r0, zr)));
        solinas_sum160_add(ls1, solinas_mul_wide(ew, side == 0u ? solinas_add(r1, zr) : r1));
    }
}

kernel void solinas_instruction_ra_message_width_4(INSTRUCTION_RA_LAZY_PARAMS)
{
    threadgroup SolinasFp128 zero_factors[32];
    threadgroup SolinasFp128 zero_prods[8];
    threadgroup SolinasFp128 zero_half_prods[2];
    instruction_ra_precompute_zeros_4bit(
        4u, INSTRUCTION_RA_PAD_PAIR_STRIDE, true, tables,
        zero_factors, zero_prods, zero_half_prods, sg, lane);

    uint side = lane & 1u;
    uint pair_tid = (sg * simd_width + lane) >> 1u;
    uint pairs_step = (simdgroups * simd_width) >> 1u;
    SolinasSum160 ls0 = solinas_sum160_zero();
    SolinasSum160 ls1 = solinas_sum160_zero();

    for (uint x_in = pair_tid; x_in < params.e_in_length; x_in += pairs_step) {
        ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
        ulong orig = 8ul * pair + 4ul * (ulong)side;
        SolinasSum160 zero_q = solinas_sum160_zero();
        bool any_nz = false;
        SolinasWide288 q0 = solinas_wide288_zero();
        SolinasWide288 q1 = solinas_wide288_zero();
        for (uint wh = 0u; wh < 2u; wh++) {
            ulong4 w = *(device const ulong4*)(lookups + (wh == 0u ? (ulong)params.rows : 0ul) + orig);
            ulong swor = instruction_ra_simd_or_u64(w.x | w.y | w.z | w.w);
            if (swor == 0ul) {
                solinas_sum160_add(zero_q, zero_half_prods[wh]);
                continue;
            }
            for (uint g = 0u; g < 4u; g++) {
                uint group = wh * 4u + g;
                uint gshift = (3u - g) * 16u;
                if (((swor >> gshift) & 0xfffful) == 0ul) {
                    solinas_sum160_add(zero_q, zero_prods[group]);
                    continue;
                }
                any_nz = true;
                uint ff = group * 4u;
                SolinasFp128 mv[4];
                for (uint l = 0u; l < 4u; l++) {
                    uint sh = gshift + (3u - l) * 4u;
                    uint tb = (ff + l) * 2u * INSTRUCTION_RA_PAD_PAIR_STRIDE;
                    mv[l] = solinas_add(
                        tables[tb + ((((uint)(w.x >> sh) & 15u) << 4) | ((uint)(w.y >> sh) & 15u))],
                        tables[tb + INSTRUCTION_RA_PAD_PAIR_STRIDE
                            + ((((uint)(w.z >> sh) & 15u) << 4) | ((uint)(w.w >> sh) & 15u))]);
                }
                instruction_ra_coop_group(mv, side, q0, q1);
            }
        }
        instruction_ra_coop_accum_row(e_in[x_in], zero_q, any_nz, q0, q1, side, ls0, ls1);
    }

    instruction_ra_coop_finish_block(
        solinas_reduce_sum160(ls0),
        solinas_reduce_sum160(ls1),
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane,
        sg,
        simdgroups);
}

kernel void solinas_instruction_ra_message_width_8(
    INSTRUCTION_RA_LAZY_PARAMS,
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    threadgroup SolinasFp128 zero_factors[32];
    threadgroup SolinasFp128 zero_prods[8];
    threadgroup SolinasFp128 zero_half_prods[2];
    threadgroup SolinasFp128 tg_tbl[512];
    instruction_ra_precompute_zeros_4bit(
        8u, INSTRUCTION_RA_PAD_BR8_STRIDE, false, tables,
        zero_factors, zero_prods, zero_half_prods, sg, lane);

    uint side = lane & 1u;
    uint pair_tid = (sg * simd_width + lane) >> 1u;
    uint pairs_step = (simdgroups * simd_width) >> 1u;
    SolinasWide288 q0 = solinas_wide288_zero();
    SolinasWide288 q1 = solinas_wide288_zero();

    for (uint wh = 0u; wh < 2u; wh++) {
        ulong half_off = wh == 0u ? (ulong)params.rows : 0ul;
        for (uint g = 0u; g < 4u; g++) {
            uint group = wh * 4u + g;
            uint gshift = (3u - g) * 16u;
            uint ff = group * 4u;
            // Cache this group's four 128-entry branch tables (8 KiB) in
            // threadgroup memory so all eight gathers per factor avoid L1 misses.
            for (uint i = x_in_thread; i < 512u; i += threads) {
                uint l = i >> 7;
                uint idx = i & 127u;
                tg_tbl[i] = tables[(ff + l) * INSTRUCTION_RA_PAD_BR8_STRIDE + idx];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            SolinasSum160 group_zero_e_in = solinas_sum160_zero();
            bool any_zero = false;
            for (uint x_base = 0u; x_base < params.e_in_length; x_base += pairs_step) {
                uint x_in = x_base + pair_tid;
                bool valid = x_in < params.e_in_length;
                ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
                ulong orig = 16ul * pair + 8ul * (ulong)side;
                ulong4 a = ulong4(0ul), b = ulong4(0ul);
                if (valid) {
                    device const ulong4* wp =
                        (device const ulong4*)(lookups + half_off + orig);
                    a = wp[0];
                    b = wp[1];
                }
                uint gbits = (uint)(((a.x | a.y | a.z | a.w | b.x | b.y | b.z | b.w) >> gshift)
                    & 0xfffful);
                uint swg = simd_or(gbits);
                if (swg == 0u) {
                    if (valid) {
                        solinas_sum160_add(group_zero_e_in, e_in[x_in]);
                        any_zero = true;
                    }
                    continue;
                }
                if (valid) {
                    SolinasFp128 mv[4];
                    for (uint l = 0u; l < 4u; l++) {
                        uint lshift = (3u - l) * 4u;
                        if (((swg >> lshift) & 15u) == 0u) {
                            mv[l] = zero_factors[ff + l];
                            continue;
                        }
                        uint sh = gshift + lshift;
                        uint tb = l * 128u;
                        ulong s0 = 0ul, s1 = 0ul, s2 = 0ul, s3 = 0ul;
                        RA_ACC4(tg_tbl, tb +  0u, a, sh);
                        RA_ACC4(tg_tbl, tb + 64u, b, sh);
                        mv[l] = instruction_ra_u64sum_reduce(s0, s1, s2, s3);
                    }
                    mv[0] = solinas_mul_wide(e_in[x_in], mv[0]);
                    instruction_ra_coop_group(mv, side, q0, q1);
                }
            }
            if (any_zero) {
                SolinasWide256 z = solinas_product_wide(
                    solinas_reduce_sum160(group_zero_e_in), zero_prods[group]);
                solinas_wide288_add(q0, z);
                if (side == 0u) {
                    solinas_wide288_add(q1, z);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    instruction_ra_coop_finish_block(
        solinas_reduce_wide288(q0),
        solinas_reduce_wide288(q1),
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane,
        sg,
        simdgroups);
}

kernel void solinas_instruction_ra_materialize_width_16(
    device const ulong* lookups [[buffer(0)]],
    device const SolinasFp128* tables [[buffer(2)]],
    device SolinasFp128* dense [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant InstructionRaMaterializeParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]])
{
    threadgroup SolinasFp128 zero_factors[32];
    threadgroup SolinasFp128 zero_prods[8];
    threadgroup SolinasFp128 zero_half_prods[2];
    instruction_ra_precompute_zeros_4bit(
        16u, INSTRUCTION_RA_PAD_BR16_STRIDE, false, tables,
        zero_factors, zero_prods, zero_half_prods, sg, lane);

    uint side = lane & 1u;
    uint pair_tid = (sg * simd_width + lane) >> 1u;
    uint pairs_step = (simdgroups * simd_width) >> 1u;
    SolinasSum160 ls0 = solinas_sum160_zero();
    SolinasSum160 ls1 = solinas_sum160_zero();

    for (uint x_in = pair_tid; x_in < params.e_in_length; x_in += pairs_step) {
        ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
        ulong orig = 32ul * pair + 16ul * (ulong)side;
        ulong dense_col = 2ul * pair + (ulong)side;
        SolinasSum160 zero_q = solinas_sum160_zero();
        bool any_nz = false;
        SolinasWide288 q0 = solinas_wide288_zero();
        SolinasWide288 q1 = solinas_wide288_zero();
        for (uint wh = 0u; wh < 2u; wh++) {
            device const ulong4* wp =
                (device const ulong4*)(lookups + (wh == 0u ? (ulong)params.rows : 0ul) + orig);
            ulong4 r0 = wp[0];
            ulong4 r1 = wp[1];
            ulong4 r2 = wp[2];
            ulong4 r3 = wp[3];
            ulong swor = instruction_ra_simd_or_u64(
                r0.x | r0.y | r0.z | r0.w | r1.x | r1.y | r1.z | r1.w
                | r2.x | r2.y | r2.z | r2.w | r3.x | r3.y | r3.z | r3.w);
            if (swor == 0ul) {
                uint ff = wh * 16u;
                for (uint f = 0u; f < 16u; f++) {
                    dense[(ulong)(ff + f) * (ulong)params.source_elements + dense_col] =
                        zero_factors[ff + f];
                }
                solinas_sum160_add(zero_q, zero_half_prods[wh]);
                continue;
            }
            for (uint g = 0u; g < 4u; g++) {
                uint group = wh * 4u + g;
                uint gshift = (3u - g) * 16u;
                if (((swor >> gshift) & 0xfffful) == 0ul) {
                    uint ff = group * 4u;
                    for (uint l = 0u; l < 4u; l++) {
                        dense[(ulong)(ff + l) * (ulong)params.source_elements + dense_col] =
                            zero_factors[ff + l];
                    }
                    solinas_sum160_add(zero_q, zero_prods[group]);
                    continue;
                }
                any_nz = true;
                uint ff = group * 4u;
                SolinasFp128 mv[4];
                for (uint l = 0u; l < 4u; l++) {
                    uint f = ff + l;
                    uint sh = gshift + (3u - l) * 4u;
                    if (((swor >> sh) & 15ul) == 0ul) {
                        SolinasFp128 z = zero_factors[f];
                        mv[l] = z;
                        dense[(ulong)f * (ulong)params.source_elements + dense_col] = z;
                        continue;
                    }
                    uint tb = f * INSTRUCTION_RA_PAD_BR16_STRIDE;
                    ulong s0 = 0ul, s1 = 0ul, s2 = 0ul, s3 = 0ul;
                    RA_ACC4(tables, tb +   0u, r0, sh);
                    RA_ACC4(tables, tb +  64u, r1, sh);
                    RA_ACC4(tables, tb + 128u, r2, sh);
                    RA_ACC4(tables, tb + 192u, r3, sh);
                    SolinasFp128 val = instruction_ra_u64sum_reduce(s0, s1, s2, s3);
                    mv[l] = val;
                    dense[(ulong)f * (ulong)params.source_elements + dense_col] = val;
                }
                instruction_ra_coop_group(mv, side, q0, q1);
            }
        }
        instruction_ra_coop_accum_row(e_in[x_in], zero_q, any_nz, q0, q1, side, ls0, ls1);
    }

    instruction_ra_coop_finish_block(
        solinas_reduce_sum160(ls0),
        solinas_reduce_sum160(ls1),
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane,
        sg,
        simdgroups);
}

SOLINAS_INLINE void instruction_ra_dense_pair(
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    SolinasFp128 challenge,
    ulong src_elements,
    ulong bound_elements,
    ulong pair,
    uint side,
    thread SolinasWide288& q0,
    thread SolinasWide288& q1)
{
    ulong src_col = 4ul * pair + 2ul * (ulong)side;
    ulong dst_col = 2ul * pair + (ulong)side;
    for (uint group = 0u; group < 8u; group++) {
        SolinasFp128 mv[4];
        for (uint l = 0u; l < 4u; l++) {
            ulong f = (ulong)(group * 4u + l);
            ulong src = f * src_elements + src_col;
            SolinasFp128 lo = tables[src];
            SolinasFp128 hi = tables[src + 1ul];
            SolinasFp128 b =
                solinas_add(lo, solinas_mul_wide(challenge, instruction_ra_sub_fast(hi, lo)));
            bound[f * bound_elements + dst_col] = b;
            mv[l] = b;
        }
        instruction_ra_coop_group(mv, side, q0, q1);
    }
}

kernel void solinas_instruction_ra_dense_transition(
    device const SolinasFp128* tables [[buffer(0)]],
    device SolinasFp128* bound [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant InstructionRaMaterializeParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint num_groups [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]])
{
    uint side = lane & 1u;
    uint pair_tid = (sg * simd_width + lane) >> 1u;
    uint pairs_step = (simdgroups * simd_width) >> 1u;
    ulong src_elements = (ulong)params.source_elements;
    ulong bound_elements = src_elements / 2ul;

    if (params.e_in_length < 16u) {
        ulong total_pairs = (ulong)params.e_out_length * (ulong)params.e_in_length;
        ulong pair = (ulong)x_out * (ulong)pairs_step + (ulong)pair_tid;
        SolinasFp128 s0 = solinas_zero();
        SolinasFp128 s1 = solinas_zero();
        if (pair < total_pairs) {
            uint real_x_out = (uint)(pair / (ulong)params.e_in_length);
            uint real_x_in = (uint)(pair - (ulong)real_x_out * (ulong)params.e_in_length);
            SolinasWide288 q0 = solinas_wide288_zero();
            SolinasWide288 q1 = solinas_wide288_zero();
            instruction_ra_dense_pair(
                tables, bound, challenge, src_elements, bound_elements, pair, side, q0, q1);
            SolinasFp128 w = solinas_mul_wide(e_in[real_x_in], e_out[real_x_out]);
            s0 = solinas_mul_wide(w, solinas_reduce_wide288(q0));
            s1 = solinas_mul_wide(w, solinas_reduce_wide288(q1));
        }
        instruction_ra_coop_finish_block(
            s0, s1, solinas_zero(), partials, shared, x_out, num_groups, lane, sg, simdgroups, false);
        return;
    }

    SolinasSum160 ls0 = solinas_sum160_zero();
    SolinasSum160 ls1 = solinas_sum160_zero();

    for (uint x_in = pair_tid; x_in < params.e_in_length; x_in += pairs_step) {
        ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
        SolinasWide288 q0 = solinas_wide288_zero();
        SolinasWide288 q1 = solinas_wide288_zero();
        instruction_ra_dense_pair(
            tables, bound, challenge, src_elements, bound_elements, pair, side, q0, q1);
        SolinasFp128 ew = e_in[x_in];
        solinas_sum160_add(ls0, solinas_mul_wide(ew, solinas_reduce_wide288(q0)));
        solinas_sum160_add(ls1, solinas_mul_wide(ew, solinas_reduce_wide288(q1)));
    }

    instruction_ra_coop_finish_block(
        solinas_reduce_sum160(ls0),
        solinas_reduce_sum160(ls1),
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane,
        sg,
        simdgroups);
}

#define INSTRUCTION_RA_PAIRED_GROUPS 8u
#define INSTRUCTION_RA_PAIRED_QUEUE 64u

SOLINAS_INLINE void instruction_ra_paired_group_item(
    uint2 item,
    uint left_base,
    uint right_base,
    device const InstructionRaQuadratic* pair_tables,
    device const SolinasFp128* e_in,
    thread SolinasWide288* q_wide)
{
    uint lo = item.x >> 16;
    uint hi = item.x & 0xffffu;
    InstructionRaQuadratic left = pair_tables[left_base + (((lo >> 8) << 8) | (hi >> 8))];
    InstructionRaQuadratic rhs = pair_tables[right_base + (((lo & 0xffu) << 8) | (hi & 0xffu))];
    SolinasFp128 weight = e_in[item.y];
    InstructionRaQuadratic lhs;
    lhs.at_one = solinas_mul_wide(weight, left.at_one);
    lhs.at_two = solinas_mul_wide(weight, left.at_two);
    lhs.at_infinity = solinas_mul_wide(weight, left.at_infinity);
    solinas_wide288_add(q_wide[0], solinas_product_wide(lhs.at_one, rhs.at_one));
    solinas_wide288_add(q_wide[1], solinas_product_wide(lhs.at_two, rhs.at_two));
    solinas_wide288_add(
        q_wide[2],
        solinas_product_wide(
            instruction_ra_quadratic_at_three_fast(lhs),
            instruction_ra_quadratic_at_three_fast(rhs)));
    solinas_wide288_add(q_wide[3], solinas_product_wide(lhs.at_infinity, rhs.at_infinity));
}

kernel void solinas_instruction_ra_paired_group_first_message(
    device const ulong* lookups [[buffer(0)]],
    device const InstructionRaQuadratic* pair_tables [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant InstructionRaFirstMessageParams& params [[buffer(6)]],
    uint block [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint group [[simdgroup_index_in_threadgroup]])
{
    // Holds fewer than 32 items between batches plus at most 32 new ones.
    threadgroup uint2 queue_storage[INSTRUCTION_RA_PAIRED_GROUPS * INSTRUCTION_RA_PAIRED_QUEUE];
    threadgroup uint2* queue = queue_storage + group * INSTRUCTION_RA_PAIRED_QUEUE;

    uint x_out = block + params.x_out_base;
    uint word_offset = instruction_ra_group_word_offset(group, params.rows);
    uint group_shift = ((INSTRUCTION_RA_GROUPS - 1u - group) * 16u) & 63u;
    uint left_base = (2u * group) * 65536u;
    uint right_base = (2u * group + 1u) * 65536u;
    SolinasFp128 zero_prod = solinas_mul_wide(
        pair_tables[left_base].at_one,
        pair_tables[right_base].at_one);
    SolinasFp128 ones_prod = solinas_mul_wide(
        pair_tables[left_base + 0xffffu].at_one,
        pair_tables[right_base + 0xffffu].at_one);

    SolinasWide288 q_wide[INSTRUCTION_RA_SAMPLES];
    for (uint sample = 0; sample < INSTRUCTION_RA_SAMPLES; sample++) {
        q_wide[sample] = solinas_wide288_zero();
    }
    SolinasSum160 zero_e_in = solinas_sum160_zero();
    SolinasSum160 ones_e_in = solinas_sum160_zero();
    uint queued = 0u;

    for (uint x_base = 0u; x_base < params.e_in_length; x_base += 32u) {
        uint x_in = x_base + lane_in_simd;
        bool valid = x_in < params.e_in_length;
        uint lo = 0u;
        uint hi = 0u;
        if (valid) {
            ulong pair = (ulong)x_out * (ulong)params.e_in_length + (ulong)x_in;
            ulong2 w = *(device const ulong2*)(lookups + word_offset + 2ul * pair);
            lo = (uint)(w.x >> group_shift) & 0xffffu;
            hi = (uint)(w.y >> group_shift) & 0xffffu;
        }
        bool is_zero = valid && (lo | hi) == 0u;
        bool is_ones = valid && (lo & hi) == 0xffffu;
        if (is_zero) {
            solinas_sum160_add(zero_e_in, e_in[x_in]);
        } else if (is_ones) {
            solinas_sum160_add(ones_e_in, e_in[x_in]);
        }
        bool take = valid && !is_zero && !is_ones;
        uint ballot = (uint)(ulong)simd_ballot(take);
        if (take) {
            queue[queued + popcount(ballot & ((1u << lane_in_simd) - 1u))] =
                uint2((lo << 16) | hi, x_in);
        }
        queued += popcount(ballot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (queued >= 32u) {
            instruction_ra_paired_group_item(
                queue[lane_in_simd], left_base, right_base, pair_tables, e_in, q_wide);
            queued -= 32u;
            uint2 carried = lane_in_simd < queued ? queue[32u + lane_in_simd] : uint2(0u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane_in_simd < queued) {
                queue[lane_in_simd] = carried;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (lane_in_simd < queued) {
        instruction_ra_paired_group_item(
            queue[lane_in_simd], left_base, right_base, pair_tables, e_in, q_wide);
    }

    SolinasFp128 zero_contrib = solinas_add(
        solinas_mul_wide(solinas_reduce_sum160(zero_e_in), zero_prod),
        solinas_mul_wide(solinas_reduce_sum160(ones_e_in), ones_prod));
    SolinasFp128 q[INSTRUCTION_RA_SAMPLES];
    q[0] = solinas_add(solinas_reduce_wide288(q_wide[0]), zero_contrib);
    q[1] = solinas_add(solinas_reduce_wide288(q_wide[1]), zero_contrib);
    q[2] = solinas_add(solinas_reduce_wide288(q_wide[2]), zero_contrib);
    q[3] = solinas_reduce_wide288(q_wide[3]);

    for (uint sample = 0; sample < INSTRUCTION_RA_SAMPLES; sample++) {
        SolinasFp128 sum = solinas_simd_sum_32(q[sample]);
        if (lane_in_simd == 0) {
            partials[(group * INSTRUCTION_RA_SAMPLES + sample) * params.e_out_length + x_out] =
                solinas_mul_wide(e_out[x_out], sum);
        }
    }
}

kernel void solinas_instruction_ra_reduce(
    device const SolinasFp128* input [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant InstructionRaReductionParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]])
{
    for (uint sample = 0; sample < INSTRUCTION_RA_SAMPLES; sample++) {
        SolinasFp128 value = gid < params.input_count
            ? input[sample * params.input_count + gid]
            : solinas_zero();
        value = solinas_simd_sum_32(value);
        if (lane_in_simd == 0) {
            output[sample * params.output_count + gid / 32u] = value;
        }
    }
}
