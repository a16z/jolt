constant uint BOOLEANITY_PAIR_WIDTH_RAW [[function_constant(27)]];
constant uint BOOLEANITY_PAIR_WIDTH =
    is_function_constant_defined(BOOLEANITY_PAIR_WIDTH_RAW) ? BOOLEANITY_PAIR_WIDTH_RAW : 0u;

#define BOOLEANITY_CANONICAL_LU_STRIDE 260u
#define BOOLEANITY_CANONICAL_COLD_STATES 289u
#define BOOLEANITY_BC_MASK 0x00ffFFFFFFFFFFFFul

struct BooleanityParams {
    uint rows;
    uint polys;
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint materialize;
    // Packed (n_ram << 16) | n_bc for canonical 4-bit layout.
    uint canonical_counts;
    uint reserved;
};

SOLINAS_INLINE ulong booleanity_simd_or_u64(ulong value) {
    return (ulong)simd_or((uint)value) | ((ulong)simd_or((uint)(value >> 32)) << 32);
}

SOLINAS_INLINE void booleanity_finish_block(
    SolinasFp128 constant_lane,
    SolinasFp128 leading_lane,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint group,
    uint group_count,
    uint lane,
    uint simdgroup,
    uint simdgroups,
    bool simd_reduce,
    bool scale_outer)
{
    if (simd_reduce) {
        constant_lane = solinas_simd_sum_32(constant_lane);
        leading_lane = solinas_simd_sum_32(leading_lane);
    }
    if (lane == 0u) {
        shared[simdgroup] = constant_lane;
        shared[simdgroups + simdgroup] = leading_lane;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u) {
        SolinasFp128 constant_sum = lane < simdgroups ? shared[lane] : solinas_zero();
        SolinasFp128 leading_sum = lane < simdgroups ? shared[simdgroups + lane] : solinas_zero();
        constant_sum = solinas_simd_sum_32(constant_sum);
        leading_sum = solinas_simd_sum_32(leading_sum);
        if (lane == 0u) {
            partials[group] = scale_outer ? solinas_mul_wide(outer_weight, constant_sum) : constant_sum;
            partials[group_count + group] =
                scale_outer ? solinas_mul_wide(outer_weight, leading_sum) : leading_sum;
        }
    }
}

struct BooleanityWideCols {
    ulong col[8];
};

SOLINAS_INLINE BooleanityWideCols booleanity_wide_zero() {
    BooleanityWideCols w;
    for (uint i = 0u; i < 8u; i++) {
        w.col[i] = 0ul;
    }
    return w;
}

// Each product splits into 32-bit lo/hi limbs (< 2^32), so up to 7 terms per
// column per polynomial stay below 2^41 across all canonical counts (<= 54).
SOLINAS_INLINE void booleanity_wide_sqr_acc(thread BooleanityWideCols& acc, SolinasFp128 a) {
    uint a0 = a.limb.x, a1 = a.limb.y, a2 = a.limb.z, a3 = a.limb.w;
    ulong p01 = (ulong)a0 * (ulong)a1;
    acc.col[1] += ((ulong)(uint)p01) << 1;
    acc.col[2] += (p01 >> 32) << 1;
    ulong p02 = (ulong)a0 * (ulong)a2;
    acc.col[2] += ((ulong)(uint)p02) << 1;
    acc.col[3] += (p02 >> 32) << 1;
    ulong p03 = (ulong)a0 * (ulong)a3;
    acc.col[3] += ((ulong)(uint)p03) << 1;
    acc.col[4] += (p03 >> 32) << 1;
    ulong p12 = (ulong)a1 * (ulong)a2;
    acc.col[3] += ((ulong)(uint)p12) << 1;
    acc.col[4] += (p12 >> 32) << 1;
    ulong p13 = (ulong)a1 * (ulong)a3;
    acc.col[4] += ((ulong)(uint)p13) << 1;
    acc.col[5] += (p13 >> 32) << 1;
    ulong p23 = (ulong)a2 * (ulong)a3;
    acc.col[5] += ((ulong)(uint)p23) << 1;
    acc.col[6] += (p23 >> 32) << 1;

    ulong d0 = (ulong)a0 * (ulong)a0;
    acc.col[0] += (ulong)(uint)d0;
    acc.col[1] += d0 >> 32;
    ulong d1 = (ulong)a1 * (ulong)a1;
    acc.col[2] += (ulong)(uint)d1;
    acc.col[3] += d1 >> 32;
    ulong d2 = (ulong)a2 * (ulong)a2;
    acc.col[4] += (ulong)(uint)d2;
    acc.col[5] += d2 >> 32;
    ulong d3 = (ulong)a3 * (ulong)a3;
    acc.col[6] += (ulong)(uint)d3;
    acc.col[7] += d3 >> 32;
}

SOLINAS_INLINE SolinasFp128 booleanity_wide_reduce(BooleanityWideCols w) {
    SolinasWide288 acc;
    ulong carry = 0ul;
    for (uint i = 0u; i < 8u; i++) {
        ulong sum = w.col[i] + carry;
        acc.limb[i] = (uint)sum;
        carry = sum >> 32;
    }
    acc.limb[8] = (uint)carry;
    return solinas_reduce_wide288(acc);
}

SOLINAS_INLINE SolinasFp128 booleanity_sub_fast(SolinasFp128 a, SolinasFp128 b) {
    ulong a_lo = as_type<ulong>(a.limb.xy), a_hi = as_type<ulong>(a.limb.zw);
    ulong b_lo = as_type<ulong>(b.limb.xy), b_hi = as_type<ulong>(b.limb.zw);
    ulong d_lo = a_lo - b_lo;
    ulong d_hi = a_hi - b_hi - (a_lo < b_lo ? 1ul : 0ul);
    if ((a_hi < b_hi) || ((a_hi == b_hi) && (a_lo < b_lo))) {
        ulong c_lo = d_lo - (ulong)SOLINAS_OFFSET;
        d_hi -= (d_lo < (ulong)SOLINAS_OFFSET ? 1ul : 0ul);
        d_lo = c_lo;
    }
    SolinasFp128 out;
    out.limb.xy = as_type<uint2>(d_lo);
    out.limb.zw = as_type<uint2>(d_hi);
    return out;
}

// Unsigned |a - b| in [0, p - 1]; valid only when squared, since (-x)^2 == x^2 (mod p).
SOLINAS_INLINE SolinasFp128 booleanity_abs_diff(SolinasFp128 a, SolinasFp128 b) {
    ulong a_lo = as_type<ulong>(a.limb.xy), a_hi = as_type<ulong>(a.limb.zw);
    ulong b_lo = as_type<ulong>(b.limb.xy), b_hi = as_type<ulong>(b.limb.zw);
    bool ge = (a_hi > b_hi) || ((a_hi == b_hi) && (a_lo >= b_lo));
    ulong lo_mx = ge ? a_lo : b_lo, hi_mx = ge ? a_hi : b_hi;
    ulong lo_mn = ge ? b_lo : a_lo, hi_mn = ge ? b_hi : a_hi;
    ulong d_lo = lo_mx - lo_mn;
    ulong d_hi = hi_mx - hi_mn - (lo_mx < lo_mn ? 1ul : 0ul);
    SolinasFp128 out;
    out.limb.xy = as_type<uint2>(d_lo);
    out.limb.zw = as_type<uint2>(d_hi);
    return out;
}

SOLINAS_INLINE SolinasFp128 booleanity_simd_sum_16_even_odd(SolinasFp128 v) {
    for (uint offset = 16u; offset >= 2u; offset >>= 1u) {
        SolinasFp128 other;
        other.limb = simd_shuffle_down(v.limb, offset);
        v = solinas_add(v, other);
    }
    return v;
}

SOLINAS_INLINE void booleanity_u64sum_add(
    thread ulong& s0, thread ulong& s1, thread ulong& s2, thread ulong& s3,
    SolinasFp128 value)
{
    s0 += (ulong)value.limb.x;
    s1 += (ulong)value.limb.y;
    s2 += (ulong)value.limb.z;
    s3 += (ulong)value.limb.w;
}

SOLINAS_INLINE SolinasFp128 booleanity_u64sum_reduce(ulong s0, ulong s1, ulong s2, ulong s3) {
    SolinasSum160 acc;
    ulong t1 = s1 + (s0 >> 32);
    ulong t2 = s2 + (t1 >> 32);
    ulong t3 = s3 + (t2 >> 32);
    acc.limb[0] = (uint)s0;
    acc.limb[1] = (uint)t1;
    acc.limb[2] = (uint)t2;
    acc.limb[3] = (uint)t3;
    acc.limb[4] = (uint)(t3 >> 32);
    return solinas_reduce_sum160(acc);
}

SOLINAS_INLINE uint booleanity_cold_pair_state(ulong a, ulong b, uint sh) {
    uint lo = a == 0ul ? 16u : ((uint)((a - 1ul) >> sh) & 15u);
    uint hi = b == 0ul ? 16u : ((uint)((b - 1ul) >> sh) & 15u);
    return lo + 17u * hi;
}

SOLINAS_INLINE void booleanity_canonical_w1_lookup_word(
    ulong w0, ulong w1,
    uint byte_base, uint lead_lu_base, uint lead_poly_base,
    device const SolinasFp128* tables,
    thread ulong& l0, thread ulong& l1, thread ulong& l2, thread ulong& l3,
    thread ulong& c0, thread ulong& c1, thread ulong& c2, thread ulong& c3)
{
    for (uint b = 0u; b < 8u; b++) {
        uint bv = (uint)(w0 >> (56u - 8u * b)) & 0xffu;
        booleanity_u64sum_add(
            c0, c1, c2, c3, tables[(byte_base + b) * BOOLEANITY_CANONICAL_LU_STRIDE + bv]);
    }
    for (uint i = 0u; i < 16u; i++) {
        uint sh = 60u - 4u * i;
        uint idx = ((uint)(w0 >> sh) & 15u) | (((uint)(w1 >> sh) & 15u) << 4);
        booleanity_u64sum_add(
            l0, l1, l2, l3,
            tables[lead_lu_base + (lead_poly_base + i) * BOOLEANITY_CANONICAL_LU_STRIDE + idx]);
    }
}

SOLINAS_INLINE void booleanity_canonical_w1_cold(
    device const ulong* rows, uint row_count, uint orig, uint word_id, ulong mask,
    uint count, uint pair_base, uint rem_offset, uint lead_offset, bool is_ram,
    device const SolinasFp128* tables,
    thread ulong& l0, thread ulong& l1, thread ulong& l2, thread ulong& l3,
    thread ulong& c0, thread ulong& c1, thread ulong& c2, thread ulong& c3)
{
    if (count == 0u) {
        return;
    }
    ulong2 v = *(device const ulong2*)(rows + word_id * row_count + orig);
    ulong v0 = v.x & mask, v1 = v.y & mask;
    if (is_ram && booleanity_simd_or_u64(v0 | v1) == 0ul) {
        return;
    }
    if (v0 != 0ul) {
        ulong v0m = v0 - 1ul;
        uint pairs = count >> 1u;
        for (uint j = 0u; j < pairs; j++) {
            uint bv = (uint)(v0m >> ((count - 2u - 2u * j) * 4u)) & 0xffu;
            booleanity_u64sum_add(
                c0, c1, c2, c3, tables[(pair_base + j) * BOOLEANITY_CANONICAL_LU_STRIDE + bv]);
        }
        if ((count & 1u) != 0u) {
            booleanity_u64sum_add(c0, c1, c2, c3, tables[rem_offset + ((uint)v0m & 15u)]);
        }
    }
    for (uint i = 0u; i < count; i++) {
        uint st = booleanity_cold_pair_state(v0, v1, (count - 1u - i) * 4u);
        booleanity_u64sum_add(
            l0, l1, l2, l3, tables[lead_offset + i * BOOLEANITY_CANONICAL_COLD_STATES + st]);
    }
}

SOLINAS_INLINE void booleanity_canonical_w2_cold(
    device const ulong* rows, uint row_count, uint orig, uint word_id, ulong mask,
    uint count, uint cold_offset, bool is_ram,
    device const SolinasFp128* tables,
    thread SolinasSum160& cs,
    thread BooleanityWideCols& lw)
{
    if (count == 0u) {
        return;
    }
    device const ulong2* p = (device const ulong2*)(rows + word_id * row_count + orig);
    ulong2 v0 = p[0], v1 = p[1];
    ulong r0 = v0.x & mask, r1 = v0.y & mask, r2 = v1.x & mask, r3 = v1.y & mask;
    if (is_ram && booleanity_simd_or_u64(r0 | r1 | r2 | r3) == 0ul) {
        return;
    }
    uint states_full = 2u * BOOLEANITY_CANONICAL_COLD_STATES;
    for (uint i = 0u; i < count; i++) {
        uint sh = (count - 1u - i) * 4u;
        uint s0 = booleanity_cold_pair_state(r0, r1, sh);
        uint s1 = booleanity_cold_pair_state(r2, r3, sh);
        uint tbl = cold_offset + i * states_full;
        solinas_sum160_add(cs, tables[tbl + 2u * s0 + 1u]);
        SolinasFp128 h0 = tables[tbl + 2u * s0];
        SolinasFp128 h1 = tables[tbl + 2u * s1];
        booleanity_wide_sqr_acc(lw, booleanity_abs_diff(h1, h0));
    }
}

SOLINAS_INLINE SolinasFp128 booleanity_w48_lookup_half(
    uint sub,
    thread const ulong2* v,
    uint sh,
    uint tbl,
    device const SolinasFp128* tables)
{
    if (sub == 2u) {
        uint sa = ((uint)(v[0].x >> sh) & 15u) | (((uint)(v[0].y >> sh) & 15u) << 4);
        uint sb = ((uint)(v[1].x >> sh) & 15u) | (((uint)(v[1].y >> sh) & 15u) << 4);
        return solinas_add(tables[tbl + sa], tables[tbl + BOOLEANITY_CANONICAL_LU_STRIDE + sb]);
    }
    ulong a0 = 0ul, a1 = 0ul, a2 = 0ul, a3 = 0ul;
    for (uint t = 0u; t < sub; t++) {
        uint s = ((uint)(v[t].x >> sh) & 15u) | (((uint)(v[t].y >> sh) & 15u) << 4);
        booleanity_u64sum_add(a0, a1, a2, a3, tables[tbl + t * BOOLEANITY_CANONICAL_LU_STRIDE + s]);
    }
    return booleanity_u64sum_reduce(a0, a1, a2, a3);
}

SOLINAS_INLINE bool booleanity_canonical_w48_cold(
    uint sub, device const ulong* rows, uint row_count, uint orig, uint word_id, ulong mask,
    uint count, uint cold_base, uint cold_idx, uint poly_base, bool is_ram,
    device const SolinasFp128* tables,
    device const SolinasFp128* half_rho,
    thread BooleanityWideCols& cw,
    thread BooleanityWideCols& lw)
{
    if (count == 0u) {
        return false;
    }
    device const ulong2* lp = (device const ulong2*)(rows + word_id * row_count + orig);
    device const ulong2* hp = lp + sub;
    ulong2 lv[4], hv[4];
    ulong ror = 0ul;
    for (uint t = 0u; t < sub; t++) {
        ulong2 a = lp[t], b = hp[t];
        lv[t] = ulong2(a.x & mask, a.y & mask);
        hv[t] = ulong2(b.x & mask, b.y & mask);
        ror |= lv[t].x | lv[t].y | hv[t].x | hv[t].y;
    }
    if (is_ram && booleanity_simd_or_u64(ror) == 0ul) {
        return true;
    }
    uint states_full = BOOLEANITY_CANONICAL_COLD_STATES;
    for (uint i = 0u; i < count; i++) {
        uint sh = (count - 1u - i) * 4u;
        uint tbl = cold_base + (cold_idx + i) * sub * states_full;
        SolinasFp128 h0, h1;
        if (sub == 2u) {
            h0 = solinas_add(
                tables[tbl + booleanity_cold_pair_state(lv[0].x, lv[0].y, sh)],
                tables[tbl + states_full + booleanity_cold_pair_state(lv[1].x, lv[1].y, sh)]);
            h1 = solinas_add(
                tables[tbl + booleanity_cold_pair_state(hv[0].x, hv[0].y, sh)],
                tables[tbl + states_full + booleanity_cold_pair_state(hv[1].x, hv[1].y, sh)]);
        } else {
            ulong a0 = 0ul, a1 = 0ul, a2 = 0ul, a3 = 0ul;
            ulong b0 = 0ul, b1 = 0ul, b2 = 0ul, b3 = 0ul;
            for (uint t = 0u; t < sub; t++) {
                uint base = tbl + t * states_full;
                booleanity_u64sum_add(
                    a0, a1, a2, a3, tables[base + booleanity_cold_pair_state(lv[t].x, lv[t].y, sh)]);
                booleanity_u64sum_add(
                    b0, b1, b2, b3, tables[base + booleanity_cold_pair_state(hv[t].x, hv[t].y, sh)]);
            }
            h0 = booleanity_u64sum_reduce(a0, a1, a2, a3);
            h1 = booleanity_u64sum_reduce(b0, b1, b2, b3);
        }
        booleanity_wide_sqr_acc(cw, booleanity_sub_fast(h0, half_rho[poly_base + i]));
        booleanity_wide_sqr_acc(lw, booleanity_abs_diff(h1, h0));
    }
    return false;
}

SOLINAS_INLINE void booleanity_canonical_w16_finish_poly(
    SolinasFp128 h, uint poly, uint side, uint pair, uint source_elements, uint materialize,
    device const SolinasFp128* half_rho,
    device SolinasFp128* dense,
    thread BooleanityWideCols& acc)
{
    if (materialize != 0u) {
        dense[poly * source_elements + 2u * pair + side] = h;
    }
    SolinasFp128 other;
    other.limb = simd_shuffle_xor(h.limb, 1u);
    SolinasFp128 val = (side == 0u)
        ? booleanity_sub_fast(h, half_rho[poly])
        : booleanity_abs_diff(h, other);
    booleanity_wide_sqr_acc(acc, val);
}

SOLINAS_INLINE bool booleanity_canonical_w16_cold(
    device const ulong* rows, uint row_count, uint half_row_base, uint word_id, ulong mask,
    uint count, uint poly_base, uint side, uint pair, uint source_elements, uint materialize,
    bool is_ram,
    device const SolinasFp128* tables,
    device const SolinasFp128* half_rho,
    device SolinasFp128* dense,
    thread BooleanityWideCols& my_acc)
{
    if (count == 0u) {
        return false;
    }
    device const ulong2* hp = (device const ulong2*)(rows + word_id * row_count + half_row_base);
    ulong2 r[8];
    ulong ror = 0ul;
    for (uint t = 0u; t < 8u; t++) {
        ulong2 v = hp[t];
        r[t] = ulong2(v.x & mask, v.y & mask);
        ror |= r[t].x | r[t].y;
    }
    if (is_ram && booleanity_simd_or_u64(ror) == 0ul) {
        if (materialize != 0u) {
            for (uint i = 0u; i < count; i++) {
                dense[(poly_base + i) * source_elements + 2u * pair + side] = solinas_zero();
            }
        }
        return true;
    }
    for (uint i = 0u; i < count; i++) {
        uint poly_i = poly_base + i;
        uint sh = (count - 1u - i) * 4u;
        uint tbl = poly_i * BOOLEANITY_CANONICAL_LU_STRIDE;
        ulong s0 = 0ul, s1 = 0ul, s2 = 0ul, s3 = 0ul;
        for (uint t = 0u; t < 8u; t++) {
            ulong a = r[t].x, b = r[t].y;
            if (a != 0ul) {
                booleanity_u64sum_add(
                    s0, s1, s2, s3, tables[tbl + (2u * t) * 16u + ((uint)((a - 1ul) >> sh) & 15u)]);
            }
            if (b != 0ul) {
                booleanity_u64sum_add(
                    s0, s1, s2, s3,
                    tables[tbl + (2u * t + 1u) * 16u + ((uint)((b - 1ul) >> sh) & 15u)]);
            }
        }
        SolinasFp128 h = booleanity_u64sum_reduce(s0, s1, s2, s3);
        booleanity_canonical_w16_finish_poly(
            h, poly_i, side, pair, source_elements, materialize, half_rho, dense, my_acc);
    }
    return false;
}

// Canonical 4-bit layout: 16 Lookup-hi, 16 Lookup-lo, n_bc Bytecode, n_ram RAM (MSB-first).
kernel void solinas_booleanity_canonical_message(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* tables [[buffer(1)]],
    device const SolinasFp128* rho [[buffer(2)]],
    device SolinasFp128* dense [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant BooleanityParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint bw = BOOLEANITY_PAIR_WIDTH;
    uint n_bc = params.canonical_counts & 0xffffu;
    uint n_ram = params.canonical_counts >> 16u;

    if (bw == 1u) {
        uint bc_pairs = n_bc >> 1u, bc_rem = n_bc & 1u;
        uint ram_pairs = n_ram >> 1u, ram_rem = n_ram & 1u;
        uint rem_base = (16u + bc_pairs + ram_pairs) * BOOLEANITY_CANONICAL_LU_STRIDE;
        uint lead_lu_base = rem_base + (bc_rem + ram_rem) * 16u;
        uint lead_cold_base = lead_lu_base + 32u * BOOLEANITY_CANONICAL_LU_STRIDE;

        SolinasFp128 constant_sum = solinas_zero();
        SolinasFp128 leading_sum = solinas_zero();
        for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
            uint orig = 2u * (x_out * params.e_in_length + x_in);
            ulong l0 = 0ul, l1 = 0ul, l2 = 0ul, l3 = 0ul;
            ulong c0 = 0ul, c1 = 0ul, c2 = 0ul, c3 = 0ul;

            ulong2 v_hi = *(device const ulong2*)(rows + 1u * params.rows + orig);
            booleanity_canonical_w1_lookup_word(
                v_hi.x, v_hi.y, 0u, lead_lu_base, 0u, tables, l0, l1, l2, l3, c0, c1, c2, c3);
            ulong2 v_lo = *(device const ulong2*)(rows + 0u * params.rows + orig);
            booleanity_canonical_w1_lookup_word(
                v_lo.x, v_lo.y, 8u, lead_lu_base, 16u, tables, l0, l1, l2, l3, c0, c1, c2, c3);
            booleanity_canonical_w1_cold(
                rows, params.rows, orig, 4u, BOOLEANITY_BC_MASK, n_bc, 16u, rem_base,
                lead_cold_base, false, tables, l0, l1, l2, l3, c0, c1, c2, c3);
            booleanity_canonical_w1_cold(
                rows, params.rows, orig, 3u, BOOLEANITY_SOURCE_RAM_MASK, n_ram, 16u + bc_pairs,
                rem_base + bc_rem * 16u, lead_cold_base + n_bc * BOOLEANITY_CANONICAL_COLD_STATES,
                true, tables, l0, l1, l2, l3, c0, c1, c2, c3);

            SolinasFp128 ew = e_in[x_in];
            constant_sum = solinas_add(
                constant_sum, solinas_mul_wide(ew, booleanity_u64sum_reduce(c0, c1, c2, c3)));
            leading_sum = solinas_add(
                leading_sum, solinas_mul_wide(ew, booleanity_u64sum_reduce(l0, l1, l2, l3)));
        }
        booleanity_finish_block(
            constant_sum, leading_sum, e_out[x_out], partials, shared,
            x_out, params.e_out_length, lane, simdgroup, threads / 32u, true, true);
        return;
    }

    if (bw == 2u) {
        SolinasFp128 constant_sum = solinas_zero();
        SolinasFp128 leading_sum = solinas_zero();
        uint cold_base = 32u * 2u * BOOLEANITY_CANONICAL_LU_STRIDE;
        uint states_full = 2u * BOOLEANITY_CANONICAL_COLD_STATES;
        for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
            uint orig = 4u * (x_out * params.e_in_length + x_in);
            SolinasSum160 cs = solinas_sum160_zero();
            BooleanityWideCols lw = booleanity_wide_zero();

            for (uint w_idx = 0u; w_idx < 2u; w_idx++) {
                uint wid = (w_idx == 0u) ? 1u : 0u;
                device const ulong2* wp = (device const ulong2*)(rows + wid * params.rows + orig);
                ulong2 a = wp[0], b = wp[1];
                for (uint i = 0u; i < 16u; i++) {
                    uint sh = 60u - 4u * i;
                    uint s0 = ((uint)(a.x >> sh) & 15u) | (((uint)(a.y >> sh) & 15u) << 4);
                    uint s1 = ((uint)(b.x >> sh) & 15u) | (((uint)(b.y >> sh) & 15u) << 4);
                    uint tbl = (w_idx * 16u + i) * (2u * BOOLEANITY_CANONICAL_LU_STRIDE);
                    solinas_sum160_add(cs, tables[tbl + 2u * s0 + 1u]);
                    booleanity_wide_sqr_acc(
                        lw, booleanity_abs_diff(tables[tbl + 2u * s1], tables[tbl + 2u * s0]));
                }
            }
            booleanity_canonical_w2_cold(
                rows, params.rows, orig, 4u, BOOLEANITY_BC_MASK, n_bc, cold_base, false,
                tables, cs, lw);
            booleanity_canonical_w2_cold(
                rows, params.rows, orig, 3u, BOOLEANITY_SOURCE_RAM_MASK, n_ram,
                cold_base + n_bc * states_full, true, tables, cs, lw);

            SolinasFp128 ew = e_in[x_in];
            constant_sum = solinas_add(constant_sum, solinas_mul_wide(ew, solinas_reduce_sum160(cs)));
            leading_sum = solinas_add(leading_sum, solinas_mul_wide(ew, booleanity_wide_reduce(lw)));
        }
        booleanity_finish_block(
            constant_sum, leading_sum, e_out[x_out], partials, shared,
            x_out, params.e_out_length, lane, simdgroup, threads / 32u, true, true);
        return;
    }

    device const SolinasFp128* half_rho = rho + params.polys;

    if (bw == 4u || bw == 8u) {
        uint sub = bw >> 1u;
        SolinasFp128 constant_sum = solinas_zero();
        SolinasFp128 leading_sum = solinas_zero();
        SolinasFp128 ram_skip_e_in = solinas_zero();
        uint cold_base = 32u * sub * BOOLEANITY_CANONICAL_LU_STRIDE;
        for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
            uint orig = (2u * bw) * (x_out * params.e_in_length + x_in);
            BooleanityWideCols cw = booleanity_wide_zero();
            BooleanityWideCols lw = booleanity_wide_zero();

            for (uint w_idx = 0u; w_idx < 2u; w_idx++) {
                uint wid = (w_idx == 0u) ? 1u : 0u;
                uint poly_base = w_idx * 16u;
                device const ulong2* lp = (device const ulong2*)(rows + wid * params.rows + orig);
                device const ulong2* hp = lp + sub;
                ulong2 lv[4], hv[4];
                ulong xor_all = 0ul;
                for (uint t = 0u; t < sub; t++) {
                    lv[t] = lp[t];
                    hv[t] = hp[t];
                    if (bw == 8u && w_idx == 0u) {
                        xor_all |= (lv[t].x ^ hv[t].x) | (lv[t].y ^ hv[t].y);
                    }
                }
                ulong diff_or = (bw == 8u && w_idx == 0u) ? booleanity_simd_or_u64(xor_all) : ~0ul;
                for (uint i = 0u; i < 16u; i++) {
                    uint sh = 60u - 4u * i;
                    uint tbl = (poly_base + i) * (sub * BOOLEANITY_CANONICAL_LU_STRIDE);
                    SolinasFp128 h0 = booleanity_w48_lookup_half(sub, lv, sh, tbl, tables);
                    booleanity_wide_sqr_acc(cw, booleanity_sub_fast(h0, half_rho[poly_base + i]));
                    if (bw == 8u && w_idx == 0u && ((diff_or >> sh) & 15ul) == 0ul) {
                        continue;
                    }
                    SolinasFp128 h1 = booleanity_w48_lookup_half(sub, hv, sh, tbl, tables);
                    booleanity_wide_sqr_acc(lw, booleanity_abs_diff(h1, h0));
                }
            }

            booleanity_canonical_w48_cold(
                sub, rows, params.rows, orig, 4u, BOOLEANITY_BC_MASK, n_bc, cold_base, 0u, 32u,
                false, tables, half_rho, cw, lw);
            bool ram_skipped = booleanity_canonical_w48_cold(
                sub, rows, params.rows, orig, 3u, BOOLEANITY_SOURCE_RAM_MASK, n_ram, cold_base,
                n_bc, 32u + n_bc, true, tables, half_rho, cw, lw);

            SolinasFp128 ew = e_in[x_in];
            if (ram_skipped) {
                ram_skip_e_in = solinas_add(ram_skip_e_in, ew);
            }
            constant_sum = solinas_add(constant_sum, solinas_mul_wide(ew, booleanity_wide_reduce(cw)));
            leading_sum = solinas_add(leading_sum, solinas_mul_wide(ew, booleanity_wide_reduce(lw)));
        }
        constant_sum = solinas_add(constant_sum, solinas_mul_wide(ram_skip_e_in, rho[2u * params.polys]));
        booleanity_finish_block(
            constant_sum, leading_sum, e_out[x_out], partials, shared,
            x_out, params.e_out_length, lane, simdgroup, threads / 32u, true, true);
        return;
    }

    // Width 16: two SIMD lanes share one pair (even = h0/constant, odd = h1/leading)
    // and read padded 260-entry branch tables (16 branches * 16 entries + 4 pad).
    uint side = lane & 1u;
    uint pair_stride = threads >> 1u;
    SolinasFp128 my_sum = solinas_zero();
    SolinasFp128 ram_skip_e_in = solinas_zero();

    for (uint x_in = (simdgroup << 4u) | (lane >> 1u); x_in < params.e_in_length; x_in += pair_stride) {
        uint pair = x_out * params.e_in_length + x_in;
        uint half_row_base = (2u * pair + side) * 16u;
        BooleanityWideCols my_acc = booleanity_wide_zero();

        for (uint w_idx = 0u; w_idx < 2u; w_idx++) {
            uint wid = (w_idx == 0u) ? 1u : 0u;
            uint poly_base = w_idx * 16u;
            device const ulong2* hp =
                (device const ulong2*)(rows + wid * params.rows + half_row_base);
            ulong2 r[8];
            for (uint t = 0u; t < 8u; t++) {
                r[t] = hp[t];
            }
            for (uint i = 0u; i < 16u; i++) {
                uint sh = 60u - 4u * i;
                uint tbl = (poly_base + i) * BOOLEANITY_CANONICAL_LU_STRIDE;
                ulong s0 = 0ul, s1 = 0ul, s2 = 0ul, s3 = 0ul;
                for (uint t = 0u; t < 8u; t++) {
                    booleanity_u64sum_add(
                        s0, s1, s2, s3, tables[tbl + (2u * t) * 16u + ((uint)(r[t].x >> sh) & 15u)]);
                    booleanity_u64sum_add(
                        s0, s1, s2, s3, tables[tbl + (2u * t + 1u) * 16u + ((uint)(r[t].y >> sh) & 15u)]);
                }
                SolinasFp128 h = booleanity_u64sum_reduce(s0, s1, s2, s3);
                booleanity_canonical_w16_finish_poly(
                    h, poly_base + i, side, pair, params.source_elements, params.materialize,
                    half_rho, dense, my_acc);
            }
        }

        booleanity_canonical_w16_cold(
            rows, params.rows, half_row_base, 4u, BOOLEANITY_BC_MASK, n_bc, 32u, side, pair,
            params.source_elements, params.materialize, false, tables, half_rho, dense, my_acc);
        bool ram_skipped = booleanity_canonical_w16_cold(
            rows, params.rows, half_row_base, 3u, BOOLEANITY_SOURCE_RAM_MASK, n_ram, 32u + n_bc,
            side, pair, params.source_elements, params.materialize, true, tables, half_rho, dense,
            my_acc);

        SolinasFp128 ew = e_in[x_in];
        if (ram_skipped && side == 0u) {
            ram_skip_e_in = solinas_add(ram_skip_e_in, ew);
        }
        my_sum = solinas_add(my_sum, solinas_mul_wide(ew, booleanity_wide_reduce(my_acc)));
    }

    if (side == 0u) {
        my_sum = solinas_add(my_sum, solinas_mul_wide(ram_skip_e_in, rho[2u * params.polys]));
    }
    my_sum = booleanity_simd_sum_16_even_odd(my_sum);
    SolinasFp128 lead_from_1;
    lead_from_1.limb = simd_shuffle_down(my_sum.limb, 1u);
    booleanity_finish_block(
        my_sum, lead_from_1, e_out[x_out], partials, shared,
        x_out, params.e_out_length, lane, simdgroup, threads / 32u, false, true);
}

SOLINAS_INLINE void booleanity_dense_pair(
    device const SolinasFp128* source,
    device SolinasFp128* destination,
    device const SolinasFp128* rho,
    SolinasFp128 challenge,
    uint pair,
    uint polys,
    uint source_elements,
    uint bound_elements,
    thread SolinasFp128& constant_lane,
    thread SolinasFp128& leading_lane)
{
    SolinasWide288 constant_wide = solinas_wide288_zero();
    SolinasWide288 leading_wide = solinas_wide288_zero();
    for (uint poly = 0u; poly < polys; poly++) {
        uint source_base = poly * source_elements + 4u * pair;
        SolinasFp128 lo_0 = source[source_base], hi_0 = source[source_base + 1u];
        SolinasFp128 lo_1 = source[source_base + 2u], hi_1 = source[source_base + 3u];
        SolinasFp128 h_0 = solinas_add(lo_0, solinas_mul_wide(challenge, solinas_sub(hi_0, lo_0)));
        SolinasFp128 h_1 = solinas_add(lo_1, solinas_mul_wide(challenge, solinas_sub(hi_1, lo_1)));
        uint output = poly * bound_elements + 2u * pair;
        destination[output] = h_0;
        destination[output + 1u] = h_1;
        SolinasFp128 delta = solinas_sub(h_1, h_0);
        solinas_wide288_add(constant_wide, solinas_product_wide(h_0, solinas_sub(h_0, rho[poly])));
        solinas_wide288_add(leading_wide, solinas_sqr_wide(delta));
    }
    constant_lane = solinas_reduce_wide288(constant_wide);
    leading_lane = solinas_reduce_wide288(leading_wide);
}

kernel void solinas_booleanity_dense_transition(
    device const SolinasFp128* source [[buffer(0)]],
    device SolinasFp128* destination [[buffer(1)]],
    device const SolinasFp128* rho [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant SolinasFp128& challenge [[buffer(6)]],
    constant BooleanityParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint bound_elements = params.source_elements / 2u;
    SolinasFp128 constant_sum = solinas_zero();
    SolinasFp128 leading_sum = solinas_zero();
    if (params.e_in_length < 32u) {
        uint total_pairs = params.e_in_length * params.e_out_length;
        uint dispatch_groups = (total_pairs + threads - 1u) / threads;
        uint pair = x_out * threads + x_in_thread;
        if (pair < total_pairs) {
            SolinasFp128 c_lane, l_lane;
            booleanity_dense_pair(
                source, destination, rho, challenge, pair, params.polys, params.source_elements,
                bound_elements, c_lane, l_lane);
            uint eo_idx = pair / params.e_in_length;
            uint ei_idx = pair - eo_idx * params.e_in_length;
            SolinasFp128 weight = solinas_mul_wide(e_in[ei_idx], e_out[eo_idx]);
            constant_sum = solinas_mul_wide(weight, c_lane);
            leading_sum = solinas_mul_wide(weight, l_lane);
        }
        booleanity_finish_block(
            constant_sum, leading_sum, solinas_zero(), partials, shared,
            x_out, dispatch_groups, lane, simdgroup, threads / 32u, true, false);
        return;
    }
    for (uint x_in = x_in_thread; x_in < params.e_in_length; x_in += threads) {
        SolinasFp128 c_lane, l_lane;
        booleanity_dense_pair(
            source, destination, rho, challenge, x_out * params.e_in_length + x_in, params.polys,
            params.source_elements, bound_elements, c_lane, l_lane);
        constant_sum = solinas_add(constant_sum, solinas_mul_wide(e_in[x_in], c_lane));
        leading_sum = solinas_add(leading_sum, solinas_mul_wide(e_in[x_in], l_lane));
    }
    booleanity_finish_block(
        constant_sum, leading_sum, e_out[x_out], partials, shared,
        x_out, params.e_out_length, lane, simdgroup, threads / 32u, true, true);
}
