constant uint PRODUCT_FACTORS [[function_constant(24)]];
// The fused summand `(f0 + f1 * f2) * f3 * ...` has degree at most `PRODUCT_FACTORS - 1`.
constant bool PRODUCT_FUSED_RAW [[function_constant(40)]];
constant bool PRODUCT_FUSED =
    is_function_constant_defined(PRODUCT_FUSED_RAW) ? PRODUCT_FUSED_RAW : false;

struct ProductSequenceParams {
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint reserved;
};

struct ProductSequenceReductionParams {
    uint input_count;
    uint output_count;
    uint2 reserved;
};

SOLINAS_INLINE bool solinas_is_one(SolinasFp128 value) {
    return value.limb[0] == 1u
        && (value.limb[1] | value.limb[2] | value.limb[3]) == 0u;
}

SOLINAS_INLINE SolinasFp128 product_sequence_sub_fast(SolinasFp128 a, SolinasFp128 b) {
    ulong a_lo = as_type<ulong>(uint2(a.limb[0], a.limb[1]));
    ulong a_hi = as_type<ulong>(uint2(a.limb[2], a.limb[3]));
    ulong b_lo = as_type<ulong>(uint2(b.limb[0], b.limb[1]));
    ulong b_hi = as_type<ulong>(uint2(b.limb[2], b.limb[3]));
    ulong d_lo = a_lo - b_lo;
    ulong borrow = a_lo < b_lo ? 1ul : 0ul;
    ulong d_hi = a_hi - b_hi - borrow;
    if ((a_hi < b_hi) || ((a_hi == b_hi) && (a_lo < b_lo))) {
        ulong prev = d_lo;
        d_lo -= (ulong)SOLINAS_OFFSET;
        d_hi -= (prev < (ulong)SOLINAS_OFFSET) ? 1ul : 0ul;
    }
    uint2 lo = as_type<uint2>(d_lo);
    uint2 hi = as_type<uint2>(d_hi);
    SolinasFp128 out;
    out.limb = uint4(lo.x, lo.y, hi.x, hi.y);
    return out;
}

SOLINAS_INLINE SolinasFp128 product_sequence_simd_shuffle_down(SolinasFp128 v, ushort off) {
    return { simd_shuffle_down(v.limb, off) };
}

// Fold factors one at a time and unroll early factor selection to avoid thread-local
// register spilling in the gathered and fused transition kernels.
SOLINAS_INLINE void product_sequence_open(
    thread SolinasFp128* products,
    SolinasFp128 at_one,
    SolinasFp128 step)
{
    for (uint sample = 0; sample < PRODUCT_FACTORS - 1; sample++) {
        products[sample] = at_one;
        if (sample + 1 < PRODUCT_FACTORS - 1) {
            at_one = solinas_add(at_one, step);
        }
    }
    products[PRODUCT_FACTORS - 1] = step;
}

SOLINAS_INLINE void product_sequence_fold(
    thread SolinasFp128* products,
    SolinasFp128 at_one,
    SolinasFp128 step)
{
    for (uint sample = 0; sample < PRODUCT_FACTORS - 1; sample++) {
        products[sample] = solinas_mul_wide(products[sample], at_one);
        if (sample + 1 < PRODUCT_FACTORS - 1) {
            at_one = solinas_add(at_one, step);
        }
    }
    if (!PRODUCT_FUSED) {
        products[PRODUCT_FACTORS - 1] = solinas_mul_wide(products[PRODUCT_FACTORS - 1], step);
    }
}

SOLINAS_INLINE void product_sequence_quad_from_pair(
    SolinasFp128 a1,
    SolinasFp128 sa,
    SolinasFp128 b1,
    SolinasFp128 sb,
    thread SolinasFp128& q1,
    thread SolinasFp128& q2,
    thread SolinasFp128& qc2)
{
    q1 = solinas_mul_wide(a1, b1);
    q2 = solinas_mul_wide(solinas_add(a1, sa), solinas_add(b1, sb));
    qc2 = solinas_mul_wide(sa, sb);
}

SOLINAS_INLINE void product_sequence_apply_quad(
    thread SolinasFp128* products,
    uint count,
    SolinasFp128 g1,
    SolinasFp128 g2,
    SolinasFp128 gc2,
    bool multiply)
{
    products[0] = multiply ? solinas_mul_wide(products[0], g1) : g1;
    if (count > 1u) {
        products[1] = multiply ? solinas_mul_wide(products[1], g2) : g2;
        SolinasFp128 d2 = solinas_add(gc2, gc2);
        SolinasFp128 d = product_sequence_sub_fast(g2, g1);
        SolinasFp128 g = g2;
        for (uint sample = 2u; sample < count; sample++) {
            d = solinas_add(d, d2);
            g = solinas_add(g, d);
            products[sample] = multiply ? solinas_mul_wide(products[sample], g) : g;
        }
    }
}

SOLINAS_INLINE void product_sequence_quad_eval(
    SolinasFp128 a1, SolinasFp128 sa, SolinasFp128 b1, SolinasFp128 sb,
    thread SolinasFp128* products, uint count, uint c2_slot)
{
    SolinasFp128 q1, q2, qc2;
    product_sequence_quad_from_pair(a1, sa, b1, sb, q1, q2, qc2);
    products[c2_slot] = qc2;
    product_sequence_apply_quad(products, count, q1, q2, qc2, false);
}

SOLINAS_INLINE void product_sequence_mul_quad_c(
    SolinasFp128 a1, SolinasFp128 sa, SolinasFp128 b1, SolinasFp128 sb,
    thread SolinasFp128* products, uint count, uint c_slot)
{
    SolinasFp128 q1, q2, qc2;
    product_sequence_quad_from_pair(a1, sa, b1, sb, q1, q2, qc2);
    product_sequence_apply_quad(products, count, q1, q2, qc2, true);
    products[c_slot] = solinas_mul_wide(products[c_slot], qc2);
}

SOLINAS_INLINE void product_sequence_mul_lin3(
    SolinasFp128 a1,
    SolinasFp128 sa,
    thread SolinasFp128* products)
{
    products[0] = solinas_mul_wide(products[0], a1);
    a1 = solinas_add(a1, sa);
    products[1] = solinas_mul_wide(products[1], a1);
    a1 = solinas_add(a1, sa);
    products[2] = solinas_mul_wide(products[2], a1);
    products[3] = solinas_mul_wide(products[3], sa);
}

SOLINAS_INLINE SolinasFp128 product_sequence_extrapolate_deg3(
    thread SolinasFp128* products,
    uint target_count)
{
    SolinasFp128 r1 = products[0], r2 = products[1], r3 = products[2], c3 = products[3];
    SolinasFp128 d1_1 = solinas_sub(r2, r1);
    SolinasFp128 d1_2 = solinas_sub(r3, r2);
    SolinasFp128 d2 = solinas_sub(d1_2, d1_1);
    SolinasFp128 c3_2 = solinas_add(c3, c3);
    SolinasFp128 c3_3 = solinas_add(c3_2, c3);
    SolinasFp128 d3 = solinas_add(c3_3, c3_3);
    SolinasFp128 r = r3;
    for (uint sample = 3u; sample < target_count; sample++) {
        d2 = solinas_add(d2, d3);
        d1_2 = solinas_add(d1_2, d2);
        r = solinas_add(r, d1_2);
        products[sample] = r;
    }
    return c3;
}

SOLINAS_INLINE SolinasFp128 product_sequence_extrapolate_deg4(
    thread SolinasFp128* products,
    uint c4_slot,
    uint target_count)
{
    SolinasFp128 r1 = products[0], r2 = products[1], r3 = products[2], r4 = products[3];
    SolinasFp128 c4 = products[c4_slot];
    SolinasFp128 d1_1 = product_sequence_sub_fast(r2, r1);
    SolinasFp128 d1_2 = product_sequence_sub_fast(r3, r2);
    SolinasFp128 d1_3 = product_sequence_sub_fast(r4, r3);
    SolinasFp128 d2_1 = product_sequence_sub_fast(d1_2, d1_1);
    SolinasFp128 d2_2 = product_sequence_sub_fast(d1_3, d1_2);
    SolinasFp128 d3 = product_sequence_sub_fast(d2_2, d2_1);
    SolinasFp128 c4_2 = solinas_add(c4, c4);
    SolinasFp128 c4_3 = solinas_add(c4_2, c4);
    SolinasFp128 c4_6 = solinas_add(c4_3, c4_3);
    SolinasFp128 c4_12 = solinas_add(c4_6, c4_6);
    SolinasFp128 d4 = solinas_add(c4_12, c4_12);
    SolinasFp128 r = r4;
    for (uint sample = 4u; sample < target_count; sample++) {
        d3 = solinas_add(d3, d4);
        d2_2 = solinas_add(d2_2, d3);
        d1_3 = solinas_add(d1_3, d2_2);
        r = solinas_add(r, d1_3);
        products[sample] = r;
    }
    return c4;
}

#define PRODUCT_SEQUENCE_DEG4_PAIR(LOAD_FACTOR, f0, f1, f2, f3, products, c_slot, out_count, out_c) \
    { \
        SolinasFp128 a1, sa, b1, sb; \
        { LOAD_FACTOR(f0, a1, sa) } \
        { LOAD_FACTOR(f1, b1, sb) } \
        product_sequence_quad_eval(a1, sa, b1, sb, products, 4u, c_slot); \
        { LOAD_FACTOR(f2, a1, sa) } \
        { LOAD_FACTOR(f3, b1, sb) } \
        product_sequence_mul_quad_c(a1, sa, b1, sb, products, 4u, c_slot); \
        out_c = product_sequence_extrapolate_deg4(products, c_slot, out_count); \
    }

#define PRODUCT_SEQUENCE_DEG3_TRIPLE(LOAD_FACTOR, f0, f1, f2, products, out_count, out_c) \
    { \
        SolinasFp128 a1, sa, b1, sb; \
        { LOAD_FACTOR(f0, a1, sa) } \
        { LOAD_FACTOR(f1, b1, sb) } \
        product_sequence_quad_eval(a1, sa, b1, sb, products, 3u, 3u); \
        { LOAD_FACTOR(f2, a1, sa) } \
        product_sequence_mul_lin3(a1, sa, products); \
        out_c = product_sequence_extrapolate_deg3(products, out_count); \
    }

#define PRODUCT_SEQUENCE_FUSED_PRODUCTS(LOAD_FACTOR, COMPUTE_G_QUAD, products) \
    { \
        SolinasFp128 g1, g2, gc2, _unused_c; \
        { COMPUTE_G_QUAD(LOAD_FACTOR, g1, g2, gc2) } \
        if (PRODUCT_FACTORS == 7u) { \
            PRODUCT_SEQUENCE_DEG4_PAIR(LOAD_FACTOR, 3u, 4u, 5u, 6u, products, 4u, 6u, _unused_c) \
            product_sequence_apply_quad(products, 6u, g1, g2, gc2, true); \
        } else if (PRODUCT_FACTORS == 6u) { \
            PRODUCT_SEQUENCE_DEG3_TRIPLE(LOAD_FACTOR, 3u, 4u, 5u, products, 5u, _unused_c) \
            product_sequence_apply_quad(products, 5u, g1, g2, gc2, true); \
        } else { \
            product_sequence_apply_quad(products, PRODUCT_FACTORS - 1u, g1, g2, gc2, false); \
            for (uint factor = 3u; factor < PRODUCT_FACTORS; factor++) { \
                SolinasFp128 at_one, step; \
                { LOAD_FACTOR(factor, at_one, step) } \
                product_sequence_fold(products, at_one, step); \
            } \
        } \
    }

#define PRODUCT_SEQUENCE_FUSED_G_QUAD_DEFAULT(LOAD_FACTOR, g1, g2, gc2) \
    SolinasFp128 first, first_step, second, second_step, third, third_step; \
    { LOAD_FACTOR(0u, first, first_step) } \
    { LOAD_FACTOR(1u, second, second_step) } \
    { LOAD_FACTOR(2u, third, third_step) } \
    g1 = solinas_add(first, solinas_mul_wide(second, third)); \
    g2 = solinas_add( \
        solinas_add(first, first_step), \
        solinas_mul_wide(solinas_add(second, second_step), solinas_add(third, third_step))); \
    gc2 = solinas_mul_wide(second_step, third_step);

SOLINAS_INLINE void product_sequence_fold_8(
    thread SolinasFp128* products,
    SolinasFp128 at_one,
    SolinasFp128 step)
{
    for (uint sample = 0u; sample < 8u; sample++) {
        products[sample] = solinas_mul_wide(products[sample], at_one);
        if (sample + 1u < 8u) {
            at_one = solinas_add(at_one, step);
        }
    }
}

#define PRODUCT_SEQUENCE_PRODUCTS_9(LOAD_FACTOR, products) \
    { \
        SolinasFp128 _unused_c; \
        PRODUCT_SEQUENCE_DEG4_PAIR(LOAD_FACTOR, 0u, 1u, 2u, 3u, products, 8u, 8u, _unused_c) \
        { \
            SolinasFp128 a1, sa, b1, sb; \
            { LOAD_FACTOR(4u, a1, sa) } \
            { LOAD_FACTOR(5u, b1, sb) } \
            product_sequence_mul_quad_c(a1, sa, b1, sb, products, 8u, 8u); \
            { LOAD_FACTOR(6u, a1, sa) } \
            { LOAD_FACTOR(7u, b1, sb) } \
            product_sequence_mul_quad_c(a1, sa, b1, sb, products, 8u, 8u); \
            { LOAD_FACTOR(8u, a1, sa) } \
            product_sequence_fold(products, a1, sa); \
        } \
    }

#define PRODUCT_SEQUENCE_PRODUCTS(LOAD_FACTOR, products) \
    { \
        if (PRODUCT_FUSED) { \
            PRODUCT_SEQUENCE_FUSED_PRODUCTS( \
                LOAD_FACTOR, PRODUCT_SEQUENCE_FUSED_G_QUAD_DEFAULT, products) \
        } else if (PRODUCT_FACTORS == 9u) { \
            PRODUCT_SEQUENCE_PRODUCTS_9(LOAD_FACTOR, products) \
        } else { \
            SolinasFp128 at_one, step; \
            { LOAD_FACTOR(0u, at_one, step) } \
            product_sequence_open(products, at_one, step); \
            for (uint factor = 1u; factor < PRODUCT_FACTORS; factor++) { \
                { LOAD_FACTOR(factor, at_one, step) } \
                product_sequence_fold(products, at_one, step); \
            } \
        } \
    }

SOLINAS_INLINE void product_sequence_reduce_shared(
    uint count,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        bool unit_outer = solinas_is_one(outer_weight);
        for (uint sample = 0u; sample < count; sample++) {
            SolinasFp128 sum = lane_in_simd < simdgroups
                ? shared[sample * simdgroups + lane_in_simd]
                : solinas_zero();
            sum = solinas_simd_sum_32(sum);
            if (lane_in_simd == 0u) {
                partials[sample * e_out_length + x_out] =
                    unit_outer ? sum : solinas_mul_wide(outer_weight, sum);
            }
        }
    }
}

SOLINAS_INLINE void product_sequence_finish_lanes(
    thread const SolinasFp128* lanes,
    uint count,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    for (uint sample = 0u; sample < count; sample++) {
        SolinasFp128 sum = solinas_simd_sum_32(lanes[sample]);
        if (lane_in_simd == 0u) {
            shared[sample * simdgroups + simdgroup] = sum;
        }
    }
    product_sequence_reduce_shared(
        count, outer_weight, partials, shared, x_out, e_out_length,
        lane_in_simd, simdgroup, simdgroups);
}

SOLINAS_INLINE void product_sequence_finish_block(
    thread const SolinasFp128* lanes,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    uint active_samples = PRODUCT_FUSED ? PRODUCT_FACTORS - 1u : PRODUCT_FACTORS;
    product_sequence_finish_lanes(
        lanes, active_samples, outer_weight, partials, shared, x_out, e_out_length,
        lane_in_simd, simdgroup, simdgroups);
    if (PRODUCT_FUSED && simdgroup == 0u && lane_in_simd == 0u) {
        partials[(PRODUCT_FACTORS - 1u) * e_out_length + x_out] = solinas_zero();
    }
}

#define PRODUCT_SEQUENCE_MESSAGE_FACTOR(factor, at_one, step) \
    uint base = factor * params.source_elements + 2 * pair; \
    SolinasFp128 lo = tables[base]; \
    SolinasFp128 hi = tables[base + 1]; \
    if (factor == 0) { \
        SolinasFp128 weight = e_in[x_in]; \
        if (!solinas_is_one(weight)) { \
            lo = solinas_mul_wide(weight, lo); \
            hi = solinas_mul_wide(weight, hi); \
        } \
    } \
    at_one = hi; \
    step = solinas_sub(hi, lo);

#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 1
kernel void solinas_product_sequence_message(
    device const SolinasFp128* tables [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant ProductSequenceParams& params [[buffer(4)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    uint active_samples = PRODUCT_FUSED ? PRODUCT_FACTORS - 1u : PRODUCT_FACTORS;
    SolinasFp128 lanes[9];
    for (uint sample = 0; sample < active_samples; sample++) {
        lanes[sample] = solinas_zero();
    }

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        SolinasFp128 products[9];
        PRODUCT_SEQUENCE_PRODUCTS(PRODUCT_SEQUENCE_MESSAGE_FACTOR, products)
        for (uint sample = 0; sample < active_samples; sample++) {
            lanes[sample] = solinas_add(lanes[sample], products[sample]);
        }
    }

    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        threads_per_threadgroup / 32);
}
#endif

#define PRODUCT_SEQUENCE_FUSED_TRANSITION_FACTOR(factor, at_one, step) \
    uint source = factor * params.source_elements + 4 * pair; \
    SolinasFp128 lo_0 = tables[source]; \
    SolinasFp128 hi_0 = tables[source + 1]; \
    SolinasFp128 lo_1 = tables[source + 2]; \
    SolinasFp128 hi_1 = tables[source + 3]; \
    SolinasFp128 bound_0 = solinas_add( \
        lo_0, \
        solinas_mul_wide(challenge, solinas_sub(hi_0, lo_0))); \
    SolinasFp128 bound_1 = solinas_add( \
        lo_1, \
        solinas_mul_wide(challenge, solinas_sub(hi_1, lo_1))); \
    uint destination = factor * bound_elements + 2 * pair; \
    bound[destination] = bound_0; \
    bound[destination + 1] = bound_1; \
    if (factor == 0) { \
        SolinasFp128 weight = e_in[x_in]; \
        if (!solinas_is_one(weight)) { \
            bound_0 = solinas_mul_wide(weight, bound_0); \
            bound_1 = solinas_mul_wide(weight, bound_1); \
        } \
    } \
    at_one = bound_1; \
    step = solinas_sub(bound_1, bound_0);

SOLINAS_INLINE SolinasFp128 product_sequence_simd_xor1(SolinasFp128 v) {
    return { simd_shuffle_xor(v.limb, 1u) };
}

SOLINAS_INLINE SolinasFp128 product_sequence_simd_sum_even_odd(SolinasFp128 v, uint simd_width) {
    for (ushort off = (ushort)(simd_width >> 1u); off >= 2u; off >>= 1u) {
        v = solinas_add(v, product_sequence_simd_shuffle_down(v, off));
    }
    return v;
}

SOLINAS_INLINE void product_sequence_deg4_from_4(
    SolinasFp128 a1, SolinasFp128 sa, SolinasFp128 b1, SolinasFp128 sb,
    SolinasFp128 c1, SolinasFp128 sc, SolinasFp128 d1, SolinasFp128 sd,
    thread SolinasFp128* h)
{
    product_sequence_quad_eval(a1, sa, b1, sb, h, 4u, 8u);
    product_sequence_mul_quad_c(c1, sc, d1, sd, h, 4u, 8u);
    product_sequence_extrapolate_deg4(h, 8u, 8u);
}

SOLINAS_INLINE SolinasFp128 product_sequence_bind_dense_lane(
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    uint factor,
    uint source_elements,
    uint bound_elements,
    uint half_idx,
    SolinasFp128 challenge)
{
    ulong base = (ulong)factor * (ulong)source_elements + 2ul * (ulong)half_idx;
    SolinasFp128 lo = tables[base];
    SolinasFp128 hi = tables[base + 1ul];
    SolinasFp128 b = solinas_add(
        lo,
        solinas_mul_wide(challenge, product_sequence_sub_fast(hi, lo)));
    bound[(ulong)factor * (ulong)bound_elements + (ulong)half_idx] = b;
    return b;
}

SOLINAS_INLINE void product_sequence_coop9_pair(
    bool is_even, SolinasFp128 lo_v, SolinasFp128 hi_v,
    thread SolinasFp128& v1, thread SolinasFp128& step)
{
    SolinasFp128 peer = product_sequence_simd_xor1(solinas_select(is_even, hi_v, lo_v));
    SolinasFp128 v0 = solinas_select(is_even, lo_v, peer);
    v1 = solinas_select(is_even, peer, hi_v);
    step = product_sequence_sub_fast(v1, v0);
}

SOLINAS_INLINE void product_sequence_coop9_outer8(
    bool is_even,
    SolinasFp128 v1, SolinasFp128 v2, SolinasFp128 v3, SolinasFp128 v4,
    SolinasFp128 v5, SolinasFp128 v6, SolinasFp128 v7, SolinasFp128 v8,
    thread SolinasFp128& p0, thread SolinasFp128& p1, thread SolinasFp128& p2,
    thread SolinasFp128& p3, thread SolinasFp128& c8)
{
    SolinasFp128 a1, sa, b1, sb, c1, sc, d1, sd;
    product_sequence_coop9_pair(is_even, v1, v5, a1, sa);
    product_sequence_coop9_pair(is_even, v2, v6, b1, sb);
    product_sequence_coop9_pair(is_even, v3, v7, c1, sc);
    product_sequence_coop9_pair(is_even, v4, v8, d1, sd);

    SolinasFp128 h[9];
    product_sequence_deg4_from_4(a1, sa, b1, sb, c1, sc, d1, sd, h);

    p0 = solinas_mul_wide(
        solinas_select(is_even, h[0], h[4]),
        product_sequence_simd_xor1(solinas_select(is_even, h[4], h[0])));
    p1 = solinas_mul_wide(
        solinas_select(is_even, h[1], h[5]),
        product_sequence_simd_xor1(solinas_select(is_even, h[5], h[1])));
    p2 = solinas_mul_wide(
        solinas_select(is_even, h[2], h[6]),
        product_sequence_simd_xor1(solinas_select(is_even, h[6], h[2])));
    p3 = solinas_mul_wide(
        solinas_select(is_even, h[3], h[7]),
        product_sequence_simd_xor1(solinas_select(is_even, h[7], h[3])));
    c8 = solinas_mul_wide(h[8], product_sequence_simd_xor1(h[8]));
}

SOLINAS_INLINE void product_sequence_coop9_acc_f0(
    bool is_even,
    SolinasFp128 p0,
    SolinasFp128 p1,
    SolinasFp128 p2,
    SolinasFp128 p3,
    SolinasFp128 c8,
    SolinasFp128 f0_bound,
    SolinasFp128 w,
    thread SolinasSum160* acc)
{
    SolinasFp128 f0_me = solinas_is_one(w) ? f0_bound : solinas_mul_wide(w, f0_bound);
    SolinasFp128 f0_peer = product_sequence_simd_xor1(f0_me);
    SolinasFp128 f0_lo = solinas_select(is_even, f0_me, f0_peer);
    SolinasFp128 f0_hi = solinas_select(is_even, f0_peer, f0_me);
    SolinasFp128 f0_step = product_sequence_sub_fast(f0_hi, f0_lo);
    SolinasFp128 f0_cur = f0_hi;
    if (!is_even) {
        SolinasFp128 s2 = solinas_add(f0_step, f0_step);
        SolinasFp128 s4 = solinas_add(s2, s2);
        f0_cur = solinas_add(f0_cur, s4);
    }
    solinas_sum160_add(acc[0], solinas_mul_wide(p0, f0_cur));
    f0_cur = solinas_add(f0_cur, f0_step);
    solinas_sum160_add(acc[1], solinas_mul_wide(p1, f0_cur));
    f0_cur = solinas_add(f0_cur, f0_step);
    solinas_sum160_add(acc[2], solinas_mul_wide(p2, f0_cur));
    f0_cur = solinas_add(f0_cur, f0_step);
    solinas_sum160_add(acc[3], solinas_mul_wide(p3, f0_cur));
    if (is_even) {
        solinas_sum160_add(acc[4], solinas_mul_wide(c8, f0_step));
    }
}

SOLINAS_INLINE void product_sequence_coop9_finish(
    thread SolinasSum160* acc,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane_in_simd,
    uint simdgroup,
    uint simd_width,
    uint simdgroups)
{
    SolinasFp128 red[5];
    for (uint i = 0u; i < 5u; i++) {
        red[i] = product_sequence_simd_sum_even_odd(solinas_reduce_sum160(acc[i]), simd_width);
    }
    if (lane_in_simd == 0u) {
        for (uint i = 0u; i < 4u; i++) {
            shared[i * simdgroups + simdgroup] = red[i];
        }
        shared[8u * simdgroups + simdgroup] = red[4];
    } else if (lane_in_simd == 1u) {
        for (uint i = 0u; i < 4u; i++) {
            shared[(4u + i) * simdgroups + simdgroup] = red[i];
        }
    }
    product_sequence_reduce_shared(
        9u, outer_weight, partials, shared, x_out, e_out_length,
        lane_in_simd, simdgroup, simdgroups);
}

#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 2
kernel void solinas_product_sequence_fused_transition(
    device const SolinasFp128* tables [[buffer(0)]],
    device SolinasFp128* bound [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant ProductSequenceParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    uint bound_elements = params.source_elements / 2u;

    if (!PRODUCT_FUSED && PRODUCT_FACTORS == 9u && simd_width == 32u) {
        uint side = lane_in_simd & 1u;
        bool is_even = (side == 0u);
        uint pair_tid = simdgroup * (simd_width >> 1u) + (lane_in_simd >> 1u);
        uint pairs_step = simdgroups * (simd_width >> 1u);

        SolinasSum160 acc[5];
        for (uint i = 0u; i < 5u; i++) {
            acc[i] = solinas_sum160_zero();
        }

        for (uint x_in = pair_tid; x_in < params.e_in_length; x_in += pairs_step) {
            uint pair = x_out * params.e_in_length + x_in;
            uint half_idx = 2u * pair + side;

            SolinasFp128 v1 = product_sequence_bind_dense_lane(
                tables, bound, 1u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v2 = product_sequence_bind_dense_lane(
                tables, bound, 2u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v3 = product_sequence_bind_dense_lane(
                tables, bound, 3u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v4 = product_sequence_bind_dense_lane(
                tables, bound, 4u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v5 = product_sequence_bind_dense_lane(
                tables, bound, 5u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v6 = product_sequence_bind_dense_lane(
                tables, bound, 6u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v7 = product_sequence_bind_dense_lane(
                tables, bound, 7u, params.source_elements, bound_elements, half_idx, challenge);
            SolinasFp128 v8 = product_sequence_bind_dense_lane(
                tables, bound, 8u, params.source_elements, bound_elements, half_idx, challenge);

            SolinasFp128 p0, p1, p2, p3, c8;
            product_sequence_coop9_outer8(
                is_even, v1, v2, v3, v4, v5, v6, v7, v8, p0, p1, p2, p3, c8);

            SolinasFp128 f0_bound = product_sequence_bind_dense_lane(
                tables, bound, 0u, params.source_elements, bound_elements, half_idx, challenge);
            product_sequence_coop9_acc_f0(
                is_even, p0, p1, p2, p3, c8, f0_bound, e_in[x_in], acc);
        }

        product_sequence_coop9_finish(
            acc, e_out[x_out], partials, shared, x_out, params.e_out_length,
            lane_in_simd, simdgroup, simd_width, simdgroups);
        return;
    }

    uint active_samples = PRODUCT_FUSED ? PRODUCT_FACTORS - 1u : PRODUCT_FACTORS;
    SolinasSum160 acc[9];
    for (uint sample = 0; sample < active_samples; sample++) {
        acc[sample] = solinas_sum160_zero();
    }

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        SolinasFp128 products[9];
        PRODUCT_SEQUENCE_PRODUCTS(PRODUCT_SEQUENCE_FUSED_TRANSITION_FACTOR, products)
        for (uint sample = 0; sample < active_samples; sample++) {
            solinas_sum160_add(acc[sample], products[sample]);
        }
    }

    SolinasFp128 lanes[9];
    for (uint sample = 0; sample < active_samples; sample++) {
        lanes[sample] = solinas_reduce_sum160(acc[sample]);
    }
    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        simdgroups);
}
#endif

// Factor 0 is `tables[claim_bytes[cycle]]`; factor `f >= 1` is the 65536-entry
// table at `256 + (f - 1) * 65536`, indexed by a 16-bit chunk of the 128-bit
// lookup index, most-significant chunk first. Requires PRODUCT_FACTORS <= 9.
SOLINAS_INLINE SolinasFp128 product_sequence_gather_from_word(
    device const SolinasFp128* tables,
    uint factor,
    ulong word)
{
    uint chunk = PRODUCT_FACTORS - 1u - factor;
    uint index = (uint)(word >> (16u * (chunk & 3u))) & 0xffffu;
    return tables[256u + (factor - 1u) * 65536u + index];
}

#define PRODUCT_SEQUENCE_GATHER_MESSAGE_FACTOR(factor, at_one, step) \
    SolinasFp128 lo; \
    SolinasFp128 hi; \
    if ((factor) == 0u) { \
        SolinasFp128 w = e_in[x_in]; \
        lo = solinas_mul_wide(w, tables[cb.x]); \
        hi = solinas_mul_wide(w, tables[cb.y]); \
    } else { \
        bool hi_word = ((PRODUCT_FACTORS - 1u - (factor)) >> 2u) != 0u; \
        lo = product_sequence_gather_from_word(tables, (factor), hi_word ? lk.y : lk.x); \
        hi = product_sequence_gather_from_word(tables, (factor), hi_word ? lk.w : lk.z); \
    } \
    at_one = hi; \
    step = solinas_sub(hi, lo);

#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 3
kernel void solinas_product_sequence_gather_message(
    device const ulong* lookups [[buffer(0)]],
    device const uchar* claim_bytes [[buffer(1)]],
    device const SolinasFp128* tables [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant ProductSequenceParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    threadgroup SolinasFp128 tg_zero[5];
    if (PRODUCT_FACTORS == 9u) {
        if (x_in_thread < 4u) {
            tg_zero[x_in_thread] = tables[256u + x_in_thread * 65536u];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (x_in_thread == 0u) {
            tg_zero[4] = solinas_mul_wide(
                solinas_mul_wide(tg_zero[0], tg_zero[1]),
                solinas_mul_wide(tg_zero[2], tg_zero[3]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    SolinasFp128 lanes[9];
    for (uint sample = 0; sample < PRODUCT_FACTORS; sample++) {
        lanes[sample] = solinas_zero();
    }
    device const ulong4* lookups_pair = (device const ulong4*)lookups;
    device const uchar2* claims_pair = (device const uchar2*)claim_bytes;
    bool simd_uniform_grid = (params.e_in_length >= threads_per_threadgroup)
        && ((params.e_in_length % threads_per_threadgroup) == 0u);

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong4 lk = lookups_pair[pair];
        uchar2 cb = claims_pair[pair];
        SolinasFp128 products[9];
        if (PRODUCT_FACTORS == 9u && simd_uniform_grid && simd_all((lk.y | lk.w) == 0ul)) {
            SolinasFp128 a0 = product_sequence_gather_from_word(tables, 5u, lk.x);
            SolinasFp128 a1 = product_sequence_gather_from_word(tables, 5u, lk.z);
            SolinasFp128 b0 = product_sequence_gather_from_word(tables, 6u, lk.x);
            SolinasFp128 b1 = product_sequence_gather_from_word(tables, 6u, lk.z);
            SolinasFp128 c0 = product_sequence_gather_from_word(tables, 7u, lk.x);
            SolinasFp128 c1 = product_sequence_gather_from_word(tables, 7u, lk.z);
            SolinasFp128 d0 = product_sequence_gather_from_word(tables, 8u, lk.x);
            SolinasFp128 d1 = product_sequence_gather_from_word(tables, 8u, lk.z);
            product_sequence_deg4_from_4(
                a1, product_sequence_sub_fast(a1, a0), b1, product_sequence_sub_fast(b1, b0),
                c1, product_sequence_sub_fast(c1, c0), d1, product_sequence_sub_fast(d1, d0),
                products);
            SolinasFp128 w = solinas_mul_wide(e_in[x_in], tg_zero[4]);
            SolinasFp128 lo = solinas_mul_wide(w, tables[cb.x]);
            SolinasFp128 hi = solinas_mul_wide(w, tables[cb.y]);
            product_sequence_fold_8(products, hi, product_sequence_sub_fast(hi, lo));
            for (uint sample = 0u; sample < 8u; sample++) {
                lanes[sample] = solinas_add(lanes[sample], products[sample]);
            }
        } else {
            PRODUCT_SEQUENCE_PRODUCTS(PRODUCT_SEQUENCE_GATHER_MESSAGE_FACTOR, products)
            for (uint sample = 0; sample < PRODUCT_FACTORS; sample++) {
                lanes[sample] = solinas_add(lanes[sample], products[sample]);
            }
        }
    }

    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        threads_per_threadgroup / 32);
}
#endif

SOLINAS_INLINE SolinasFp128 product_sequence_bind_gather_lane(
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    uint factor,
    ulong w0,
    ulong w1,
    SolinasFp128 challenge,
    uint bound_elements,
    uint half_idx)
{
    uint shift = 16u * ((8u - factor) & 3u);
    uint table_base = 256u + (factor - 1u) * 65536u;
    uint i0 = (uint)(w0 >> shift) & 0xffffu;
    uint i1 = (uint)(w1 >> shift) & 0xffffu;
    SolinasFp128 b = tables[table_base + i0];
    if (i0 != i1) {
        b = solinas_add(
            b,
            solinas_mul_wide(challenge, product_sequence_sub_fast(tables[table_base + i1], b)));
    }
    bound[(ulong)factor * (ulong)bound_elements + (ulong)half_idx] = b;
    return b;
}

// Host enforces `PRODUCT_FACTORS == 9` and `simd_width == 32`.
#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 4
kernel void solinas_product_sequence_gather_fused_transition(
    device const ulong* lookups [[buffer(0)]],
    device const uchar* claim_bytes [[buffer(1)]],
    device const SolinasFp128* tables [[buffer(2)]],
    device SolinasFp128* bound [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant SolinasFp128& challenge [[buffer(7)]],
    constant ProductSequenceParams& params [[buffer(8)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]])
{
    if (PRODUCT_FACTORS != 9u || simd_width != 32u) {
        return;
    }
    uint bound_elements = params.source_elements / 2u;
    uint side = lane_in_simd & 1u;
    bool is_even = (side == 0u);
    uint pair_tid = simdgroup * (simd_width >> 1u) + (lane_in_simd >> 1u);
    uint pairs_step = simdgroups * (simd_width >> 1u);

    SolinasSum160 acc[5];
    for (uint i = 0u; i < 5u; i++) {
        acc[i] = solinas_sum160_zero();
    }

    device const ulong4* lookups_pair = (device const ulong4*)lookups;
    device const uchar2* claims_pair = (device const uchar2*)claim_bytes;

    for (uint x_in = pair_tid; x_in < params.e_in_length; x_in += pairs_step) {
        uint pair = x_out * params.e_in_length + x_in;
        uint half_idx = 2u * pair + side;
        ulong4 lk = lookups_pair[half_idx];
        uchar2 cb = claims_pair[half_idx];

        SolinasFp128 v1 = product_sequence_bind_gather_lane(
            tables, bound, 1u, lk.y, lk.w, challenge, bound_elements, half_idx);
        SolinasFp128 v2 = product_sequence_bind_gather_lane(
            tables, bound, 2u, lk.y, lk.w, challenge, bound_elements, half_idx);
        SolinasFp128 v3 = product_sequence_bind_gather_lane(
            tables, bound, 3u, lk.y, lk.w, challenge, bound_elements, half_idx);
        SolinasFp128 v4 = product_sequence_bind_gather_lane(
            tables, bound, 4u, lk.y, lk.w, challenge, bound_elements, half_idx);
        SolinasFp128 v5 = product_sequence_bind_gather_lane(
            tables, bound, 5u, lk.x, lk.z, challenge, bound_elements, half_idx);
        SolinasFp128 v6 = product_sequence_bind_gather_lane(
            tables, bound, 6u, lk.x, lk.z, challenge, bound_elements, half_idx);
        SolinasFp128 v7 = product_sequence_bind_gather_lane(
            tables, bound, 7u, lk.x, lk.z, challenge, bound_elements, half_idx);
        SolinasFp128 v8 = product_sequence_bind_gather_lane(
            tables, bound, 8u, lk.x, lk.z, challenge, bound_elements, half_idx);

        SolinasFp128 p0, p1, p2, p3, c8;
        product_sequence_coop9_outer8(
            is_even, v1, v2, v3, v4, v5, v6, v7, v8, p0, p1, p2, p3, c8);

        SolinasFp128 fb = tables[cb.x];
        if (cb.x != cb.y) {
            fb = solinas_add(
                fb,
                solinas_mul_wide(challenge, product_sequence_sub_fast(tables[cb.y], fb)));
        }
        bound[(ulong)half_idx] = fb;
        product_sequence_coop9_acc_f0(
            is_even, p0, p1, p2, p3, c8, fb, e_in[x_in], acc);
    }

    product_sequence_coop9_finish(
        acc, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, simd_width, simdgroups);
}
#endif

// Evaluates a pair `(out0, out1)` of split-eq table `factor` (`0` or `2`).
// When `bound` is true, reads the host-prebound `eq_lo`/`eq_hi` tables for
// round 1. `layout` packs chunk_bits, lo_bits, n0, n1, and log2(span) in
// 5, 5, 4, 4, and 5 bits from LSB.
SOLINAS_INLINE void product_sequence_fused_gather_eq_pair(
    device const SolinasFp128* eq,
    uint factor,
    uint pair,
    uint layout,
    bool bound,
    thread SolinasFp128& out0,
    thread SolinasFp128& out1)
{
    uint lo_bits = (layout >> 5) & 31u;
    uint eff_lo_bits = bound ? (lo_bits > 0u ? lo_bits - 1u : 0u) : lo_bits;
    uint n0 = (layout >> 10) & 15u;
    uint n1 = (layout >> 14) & 15u;
    uint span = 1u << ((layout >> 18) & 31u);
    uint first = factor == 0u ? 0u : n0;
    uint last = factor == 0u ? n0 : n0 + n1;
    uint c0 = 2u * pair;
    SolinasWide288 sum0 = solinas_wide288_zero();
    SolinasWide288 sum1 = solinas_wide288_zero();
    if (eff_lo_bits >= 1u) {
        uint hi = c0 >> eff_lo_bits;
        uint lo = c0 & ((1u << eff_lo_bits) - 1u);
        for (uint term = first; term < last; term++) {
            SolinasFp128 eq_hi = eq[2u * term * span + hi];
            uint lo_base = (2u * term + 1u) * span + lo;
            solinas_wide288_add(sum0, solinas_product_wide(eq_hi, eq[lo_base]));
            solinas_wide288_add(sum1, solinas_product_wide(eq_hi, eq[lo_base + 1u]));
        }
    } else {
        for (uint term = first; term < last; term++) {
            uint hi_base = 2u * term * span;
            SolinasFp128 eq_lo = eq[(2u * term + 1u) * span];
            solinas_wide288_add(sum0, solinas_product_wide(eq[hi_base + c0], eq_lo));
            solinas_wide288_add(sum1, solinas_product_wide(eq[hi_base + c0 + 1u], eq_lo));
        }
    }
    out0 = solinas_reduce_wide288(sum0);
    out1 = solinas_reduce_wide288(sum1);
    if (factor == 0u && pair == 0u) {
        out0 = solinas_add(out0, eq[2u * (n0 + n1) * span]);
    }
}

SOLINAS_INLINE SolinasFp128 product_sequence_fused_signed_u64(ulong magnitude, bool negative) {
    SolinasFp128 value;
    value.limb = uint4((uint)magnitude, (uint)(magnitude >> 32), 0u, 0u);
    return negative ? solinas_sub(solinas_zero(), value) : value;
}

SOLINAS_INLINE uint product_sequence_fused_chunk_idx(uint word, uint factor, uint chunk_bits) {
    uint shift = (PRODUCT_FACTORS - 1u - factor) * chunk_bits;
    return ((word & 0x7fffffffu) >> shift) & ((1u << chunk_bits) - 1u);
}

SOLINAS_INLINE SolinasFp128 product_sequence_fused_gather_ra_from_packed(
    uint word,
    device const SolinasFp128* tables,
    uint factor,
    uint chunk_bits)
{
    uint column = factor - 3u;
    return tables[(column << chunk_bits) + product_sequence_fused_chunk_idx(word, factor, chunk_bits)];
}

// Reads `(1 - r) * lo + r * hi` for one RA chunk column from host-prebound
// tables (pair table when bit 24 of `params.reserved` is set, else scaled sum).
SOLINAS_INLINE SolinasFp128 product_sequence_fused_gather_ra_bound(
    uint lo_word,
    uint hi_word,
    device const SolinasFp128* tables,
    uint factor,
    uint chunk_bits,
    bool pair_bind)
{
    uint column = factor - 3u;
    uint i0 = product_sequence_fused_chunk_idx(lo_word, factor, chunk_bits);
    uint i1 = product_sequence_fused_chunk_idx(hi_word, factor, chunk_bits);
    if (pair_bind) {
        return tables[(column << (2u * chunk_bits)) + (i0 << chunk_bits) + i1];
    }
    uint stride = (PRODUCT_FACTORS - 3u) << chunk_bits;
    uint base = column << chunk_bits;
    return solinas_add(tables[base + i0], tables[stride + base + i1]);
}

// Reads doubly-bound `(r0, r1)` quad for one RA chunk column from host-prebound tables.
SOLINAS_INLINE SolinasFp128 product_sequence_fused_gather_ra_quad(
    uint w0,
    uint w1,
    uint w2,
    uint w3,
    device const SolinasFp128* tables,
    uint factor,
    uint chunk_bits,
    bool pair_bind)
{
    uint column = factor - 3u;
    uint i0 = product_sequence_fused_chunk_idx(w0, factor, chunk_bits);
    uint i1 = product_sequence_fused_chunk_idx(w1, factor, chunk_bits);
    uint i2 = product_sequence_fused_chunk_idx(w2, factor, chunk_bits);
    uint i3 = product_sequence_fused_chunk_idx(w3, factor, chunk_bits);
    if (pair_bind) {
        uint half_stride = (PRODUCT_FACTORS - 3u) << (2u * chunk_bits);
        uint col_base = column << (2u * chunk_bits);
        return solinas_add(
            tables[col_base + (i0 << chunk_bits) + i1],
            tables[half_stride + col_base + (i2 << chunk_bits) + i3]);
    }
    uint stride = (PRODUCT_FACTORS - 3u) << chunk_bits;
    uint base = column << chunk_bits;
    return solinas_add(
        solinas_add(tables[base + i0], tables[stride + base + i1]),
        solinas_add(tables[2u * stride + base + i2], tables[3u * stride + base + i3]));
}

SOLINAS_INLINE SolinasFp128 product_sequence_fused_gather_ra_quad_const(
    uint word,
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    uint bound_elements,
    uint pair,
    uint factor,
    uint chunk_bits,
    bool pair_bind)
{
    SolinasFp128 value = product_sequence_fused_gather_ra_quad(
        word, word, word, word, tables, factor, chunk_bits, pair_bind);
    uint destination = factor * bound_elements + 2u * pair;
    bound[destination] = value;
    bound[destination + 1u] = value;
    return value;
}

SOLINAS_INLINE SolinasFp128 product_sequence_fused_gather_pair01_lookup(
    uint word,
    device const SolinasFp128* tables,
    uint pair01_base,
    uint chunk_bits)
{
    uint shift = (PRODUCT_FACTORS - 5u) * chunk_bits;
    uint pair_mask = (1u << (2u * chunk_bits)) - 1u;
    uint index = ((word & 0x7fffffffu) >> shift) & pair_mask;
    return tables[pair01_base + index];
}

SOLINAS_INLINE void product_sequence_mul_quad_pair(
    thread SolinasFp128* products,
    uint count,
    SolinasFp128 r1,
    SolinasFp128 r2,
    SolinasFp128 rc2,
    SolinasFp128 g1,
    SolinasFp128 g2,
    SolinasFp128 gc2)
{
    products[0] = solinas_mul_wide(r1, g1);
    products[1] = solinas_mul_wide(r2, g2);
    SolinasFp128 rd2 = solinas_add(rc2, rc2);
    SolinasFp128 rd = solinas_sub(r2, r1);
    SolinasFp128 rv = r2;
    SolinasFp128 gd2 = solinas_add(gc2, gc2);
    SolinasFp128 gd = solinas_sub(g2, g1);
    SolinasFp128 gv = g2;
    for (uint s = 2u; s < count; s++) {
        rd = solinas_add(rd, rd2);
        rv = solinas_add(rv, rd);
        gd = solinas_add(gd, gd2);
        gv = solinas_add(gv, gd);
        products[s] = solinas_mul_wide(rv, gv);
    }
}

SOLINAS_INLINE void product_sequence_mul_lin_quad_extrap(
    thread SolinasFp128* products,
    uint count,
    SolinasFp128 a1,
    SolinasFp128 sa,
    SolinasFp128 g1,
    SolinasFp128 g2,
    SolinasFp128 gc2)
{
    products[0] = solinas_mul_wide(a1, g1);
    SolinasFp128 a2 = solinas_add(a1, sa);
    products[1] = solinas_mul_wide(a2, g2);
    SolinasFp128 gd2 = solinas_add(gc2, gc2);
    SolinasFp128 g3 = solinas_add(g2, solinas_add(solinas_sub(g2, g1), gd2));
    products[2] = solinas_mul_wide(solinas_add(a2, sa), g3);
    products[3] = solinas_mul_wide(sa, gc2);
    product_sequence_extrapolate_deg3(products, count);
}

#define PRODUCT_SEQUENCE_FUSED_GATHER_PAIR01(LOAD_CONST_RA, WRITE_BOUND, PAIR01_BASE, out) \
    if (has_pair01) { \
        if (WRITE_BOUND) { \
            SolinasFp128 k3, k4; \
            { LOAD_CONST_RA(3u, k3) } \
            { LOAD_CONST_RA(4u, k4) } \
        } \
        out = product_sequence_fused_gather_pair01_lookup( \
            packed_0, tables, PAIR01_BASE, chunk_bits); \
    } else { \
        SolinasFp128 k3, k4; \
        { LOAD_CONST_RA(3u, k3) } \
        { LOAD_CONST_RA(4u, k4) } \
        out = solinas_mul_wide(k3, k4); \
    }

// For 6 or 7 factors, let `d = PRODUCT_FACTORS - 1`; emit `P(1), ..., P(d-1)` and its degree-`d` coefficient.
// The host's `metal_message` recovers `P(d)` by interpolation using `P(0) = claim - P(1)`.
#define PRODUCT_SEQUENCE_FUSED_GATHER_PRODUCTS( \
    LOAD_FACTOR, LOAD_CONST_RA, COMPUTE_G_QUAD, WRITE_BOUND, PAIR01_BASE, products) \
    { \
        if (PRODUCT_FACTORS == 7u || PRODUCT_FACTORS == 6u) { \
            SolinasFp128 g1, g2, gc2; \
            { COMPUTE_G_QUAD(LOAD_FACTOR, g1, g2, gc2) } \
            uint chunk_mask = (1u << chunk_bits) - 1u; \
            bool has_pair01 = ((params.reserved >> 23u) & 1u) != 0u; \
            uint eval_count = PRODUCT_FACTORS - 2u; \
            bool const0 = simd_all(((pc_diff >> ((PRODUCT_FACTORS - 4u) * chunk_bits)) & chunk_mask) == 0u); \
            bool const1 = const0 && simd_all(((pc_diff >> ((PRODUCT_FACTORS - 5u) * chunk_bits)) & chunk_mask) == 0u); \
            bool const_all_but_1 = PRODUCT_FACTORS == 7u \
                ? (const1 && simd_all(((pc_diff >> chunk_bits) & chunk_mask) == 0u)) : const1; \
            bool const_all_but_2 = PRODUCT_FACTORS == 7u ? const1 : const0; \
            if (const_all_but_1) { \
                SolinasFp128 c, a1, sa; \
                PRODUCT_SEQUENCE_FUSED_GATHER_PAIR01(LOAD_CONST_RA, WRITE_BOUND, PAIR01_BASE, c) \
                if (PRODUCT_FACTORS == 7u) { \
                    SolinasFp128 k5; \
                    { LOAD_CONST_RA(5u, k5) } \
                    c = solinas_mul_wide(c, k5); \
                } \
                { LOAD_FACTOR((PRODUCT_FACTORS - 1u), a1, sa) } \
                product_sequence_mul_lin_quad_extrap( \
                    products, eval_count, solinas_mul_wide(c, a1), solinas_mul_wide(c, sa), g1, g2, gc2); \
                products[eval_count] = solinas_zero(); \
            } else if (const_all_but_2) { \
                SolinasFp128 c, a1, sa, b1, sb, r1, r2, rc2; \
                if (PRODUCT_FACTORS == 7u) { \
                    PRODUCT_SEQUENCE_FUSED_GATHER_PAIR01(LOAD_CONST_RA, WRITE_BOUND, PAIR01_BASE, c) \
                } else { \
                    { LOAD_CONST_RA(3u, c) } \
                } \
                { LOAD_FACTOR((PRODUCT_FACTORS - 2u), a1, sa) } \
                { LOAD_FACTOR((PRODUCT_FACTORS - 1u), b1, sb) } \
                product_sequence_quad_from_pair( \
                    solinas_mul_wide(c, a1), solinas_mul_wide(c, sa), b1, sb, r1, r2, rc2); \
                product_sequence_mul_quad_pair(products, eval_count, r1, r2, rc2, g1, g2, gc2); \
                products[eval_count] = solinas_zero(); \
            } else if (PRODUCT_FACTORS == 6u || const0) { \
                SolinasFp128 a1, sa, b1, sb; \
                { LOAD_FACTOR((PRODUCT_FACTORS - 3u), a1, sa) } \
                if (PRODUCT_FACTORS == 7u) { \
                    SolinasFp128 k3; \
                    { LOAD_CONST_RA(3u, k3) } \
                    a1 = solinas_mul_wide(k3, a1); \
                    sa = solinas_mul_wide(k3, sa); \
                } \
                { LOAD_FACTOR((PRODUCT_FACTORS - 2u), b1, sb) } \
                product_sequence_quad_eval(a1, sa, b1, sb, products, 3u, 3u); \
                { LOAD_FACTOR((PRODUCT_FACTORS - 1u), a1, sa) } \
                product_sequence_mul_lin3(a1, sa, products); \
                SolinasFp128 r_c3 = product_sequence_extrapolate_deg3(products, eval_count); \
                product_sequence_apply_quad(products, eval_count, g1, g2, gc2, true); \
                products[eval_count] = PRODUCT_FACTORS == 6u ? solinas_mul_wide(r_c3, gc2) : solinas_zero(); \
            } else { \
                SolinasFp128 r_c4; \
                PRODUCT_SEQUENCE_DEG4_PAIR(LOAD_FACTOR, 3u, 4u, 5u, 6u, products, 4u, 5u, r_c4) \
                product_sequence_apply_quad(products, 5u, g1, g2, gc2, true); \
                products[5] = solinas_mul_wide(r_c4, gc2); \
            } \
        } else { \
            PRODUCT_SEQUENCE_FUSED_PRODUCTS(LOAD_FACTOR, COMPUTE_G_QUAD, products) \
        } \
    }

#define PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_CONST_RA(factor, value) \
    value = product_sequence_fused_gather_ra_from_packed(packed_0, tables, factor, chunk_bits);

#define PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_RA_FACTOR(factor, at_one, step) \
    SolinasFp128 lo = product_sequence_fused_gather_ra_from_packed( \
        packed_0, tables, factor, chunk_bits); \
    SolinasFp128 hi = product_sequence_fused_gather_ra_from_packed( \
        packed_1, tables, factor, chunk_bits); \
    at_one = hi; \
    step = solinas_sub(hi, lo);

#define PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_G_QUAD(_unused_loader, g1, g2, gc2) \
    SolinasFp128 lo_0, hi_0, lo_2, hi_2; \
    product_sequence_fused_gather_eq_pair(eq, 0u, pair, params.reserved, false, lo_0, hi_0); \
    { \
        SolinasFp128 weight = e_in[x_in]; \
        if (!solinas_is_one(weight)) { \
            lo_0 = solinas_mul_wide(weight, lo_0); \
            hi_0 = solinas_mul_wide(weight, hi_0); \
        } \
    } \
    product_sequence_fused_gather_eq_pair(eq, 2u, pair, params.reserved, false, lo_2, hi_2); \
    ulong mag_0 = magnitudes[2u * pair]; \
    ulong mag_1 = magnitudes[2u * pair + 1u]; \
    bool neg_0 = (packed_0 >> 31) != 0u; \
    bool neg_1 = (packed_1 >> 31) != 0u; \
    SolinasFp128 g0 = solinas_add( \
        lo_0, solinas_half_width_mul_signed_u64(lo_2, mag_0, neg_0)); \
    g1 = solinas_add( \
        hi_0, solinas_half_width_mul_signed_u64(hi_2, mag_1, neg_1)); \
    gc2 = solinas_half_width_mul_signed_diff_u64( \
        solinas_sub(hi_2, lo_2), mag_0, neg_0, mag_1, neg_1); \
    g2 = solinas_add(solinas_add(g1, solinas_sub(g1, g0)), solinas_add(gc2, gc2));

#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 5
kernel void solinas_product_sequence_fused_gather_message(
    device const uint* packed [[buffer(0)]],
    device const ulong* magnitudes [[buffer(1)]],
    device const SolinasFp128* eq [[buffer(2)]],
    device const SolinasFp128* tables [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant ProductSequenceParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    uint active_samples = PRODUCT_FACTORS - 1u;
    uint chunk_bits = params.reserved & 31u;
    SolinasFp128 lanes[9];
    for (uint sample = 0; sample < active_samples; sample++) {
        lanes[sample] = solinas_zero();
    }

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        uint packed_0 = packed[2u * pair];
        uint packed_1 = packed[2u * pair + 1u];
        uint pc_diff = (packed_0 ^ packed_1) & 0x7fffffffu;
        SolinasFp128 products[9];
        PRODUCT_SEQUENCE_FUSED_GATHER_PRODUCTS(
            PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_RA_FACTOR,
            PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_CONST_RA,
            PRODUCT_SEQUENCE_FUSED_GATHER_MESSAGE_G_QUAD,
            false,
            ((PRODUCT_FACTORS - 3u) << chunk_bits),
            products)
        for (uint sample = 0; sample < active_samples; sample++) {
            lanes[sample] = solinas_add(lanes[sample], products[sample]);
        }
    }

    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        threads_per_threadgroup / 32);
}
#endif

#define PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R1_CONST_RA(factor, value) \
    value = product_sequence_fused_gather_ra_bound( \
        packed_0, packed_0, tables, factor, chunk_bits, \
        ((params.reserved >> 24u) & 1u) != 0u);

#define PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R1_FACTOR(factor, at_one, step) \
    uint source = 4u * pair; \
    SolinasFp128 bound_0; \
    SolinasFp128 bound_1; \
    if (factor == 0u || factor == 2u) { \
        product_sequence_fused_gather_eq_pair( \
            eq, factor, pair, params.reserved, true, bound_0, bound_1); \
        uint destination = factor * bound_elements + 2u * pair; \
        bound[destination] = bound_0; \
        bound[destination + 1u] = bound_1; \
    } else if (factor == 1u) { \
        ulong mag_0 = magnitudes[source]; \
        ulong mag_1 = magnitudes[source + 1u]; \
        ulong mag_2 = magnitudes[source + 2u]; \
        ulong mag_3 = magnitudes[source + 3u]; \
        bool neg_0 = (packed_0 >> 31) != 0u; \
        bool neg_1 = (packed_1 >> 31) != 0u; \
        bool neg_2 = (packed_2 >> 31) != 0u; \
        bool neg_3 = (packed_3 >> 31) != 0u; \
        SolinasFp128 lo_0 = product_sequence_fused_signed_u64(mag_0, neg_0); \
        SolinasFp128 lo_1 = product_sequence_fused_signed_u64(mag_2, neg_2); \
        bound_0 = solinas_add( \
            lo_0, solinas_half_width_mul_signed_diff_u64(challenge, mag_0, neg_0, mag_1, neg_1)); \
        bound_1 = solinas_add( \
            lo_1, solinas_half_width_mul_signed_diff_u64(challenge, mag_2, neg_2, mag_3, neg_3)); \
        uint destination = bound_elements + 2u * pair; \
        bound[destination] = bound_0; \
        bound[destination + 1u] = bound_1; \
    } else { \
        bool pair_bind = ((params.reserved >> 24u) & 1u) != 0u; \
        bound_0 = product_sequence_fused_gather_ra_bound( \
            packed_0, packed_1, tables, factor, chunk_bits, pair_bind); \
        bound_1 = product_sequence_fused_gather_ra_bound( \
            packed_2, packed_3, tables, factor, chunk_bits, pair_bind); \
    } \
    if (factor == 0u) { \
        SolinasFp128 weight = e_in[x_in]; \
        if (!solinas_is_one(weight)) { \
            bound_0 = solinas_mul_wide(weight, bound_0); \
            bound_1 = solinas_mul_wide(weight, bound_1); \
        } \
    } \
    at_one = bound_1; \
    step = solinas_sub(bound_1, bound_0);

// Hybrid round-1 transition: materializes only dense factors 0..2 at N/2 and
// leaves RA chunk factors gathered for round 2 (saving 4/7 of R1 dense writes).
#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 7
kernel void solinas_product_sequence_fused_gather_hybrid_transition(
    device const uint* packed [[buffer(0)]],
    device const ulong* magnitudes [[buffer(1)]],
    device const SolinasFp128* eq [[buffer(2)]],
    device const SolinasFp128* tables [[buffer(3)]],
    device SolinasFp128* bound [[buffer(4)]],
    device const SolinasFp128* e_in [[buffer(5)]],
    device const SolinasFp128* e_out [[buffer(6)]],
    device SolinasFp128* partials [[buffer(7)]],
    constant SolinasFp128& challenge [[buffer(8)]],
    constant ProductSequenceParams& params [[buffer(9)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    uint active_samples = PRODUCT_FACTORS - 1u;
    uint chunk_bits = params.reserved & 31u;
    SolinasFp128 lanes[8];
    for (uint sample = 0; sample < active_samples; sample++) {
        lanes[sample] = solinas_zero();
    }
    uint bound_elements = params.source_elements / 2u;

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        uint packed_0 = packed[4u * pair];
        uint packed_1 = packed[4u * pair + 1u];
        uint packed_2 = packed[4u * pair + 2u];
        uint packed_3 = packed[4u * pair + 3u];
        uint pc_diff =
            ((packed_0 ^ packed_1) | (packed_0 ^ packed_2) | (packed_0 ^ packed_3)) & 0x7fffffffu;
        SolinasFp128 products[8];
        PRODUCT_SEQUENCE_FUSED_GATHER_PRODUCTS(
            PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R1_FACTOR,
            PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R1_CONST_RA,
            PRODUCT_SEQUENCE_FUSED_G_QUAD_DEFAULT,
            false,
            ((PRODUCT_FACTORS - 3u) << (2u * chunk_bits)),
            products)
        for (uint sample = 0; sample < active_samples; sample++) {
            lanes[sample] = solinas_add(lanes[sample], products[sample]);
        }
    }

    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        threads_per_threadgroup / 32);
}
#endif

#define PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R2_CONST_RA(factor, value) \
    value = product_sequence_fused_gather_ra_quad_const( \
        packed_0, tables, bound, bound_elements, pair, factor, chunk_bits, \
        ((params.reserved >> 24u) & 1u) != 0u);

#define PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R2_FACTOR(factor, at_one, step) \
    SolinasFp128 bound_0; \
    SolinasFp128 bound_1; \
    if ((factor) < 3u) { \
        uint source = (factor) * params.source_elements + 4u * pair; \
        SolinasFp128 lo_0 = dense_g[source]; \
        SolinasFp128 hi_0 = dense_g[source + 1u]; \
        SolinasFp128 lo_1 = dense_g[source + 2u]; \
        SolinasFp128 hi_1 = dense_g[source + 3u]; \
        bound_0 = solinas_add(lo_0, solinas_mul_wide(challenge, solinas_sub(hi_0, lo_0))); \
        bound_1 = solinas_add(lo_1, solinas_mul_wide(challenge, solinas_sub(hi_1, lo_1))); \
    } else { \
        bool pair_bind = ((params.reserved >> 24u) & 1u) != 0u; \
        bound_0 = product_sequence_fused_gather_ra_quad( \
            packed_0, packed_1, packed_2, packed_3, tables, factor, chunk_bits, pair_bind); \
        bound_1 = product_sequence_fused_gather_ra_quad( \
            packed_4, packed_5, packed_6, packed_7, tables, factor, chunk_bits, pair_bind); \
    } \
    uint destination = (factor) * bound_elements + 2u * pair; \
    bound[destination] = bound_0; \
    bound[destination + 1u] = bound_1; \
    if ((factor) == 0u) { \
        SolinasFp128 weight = e_in[x_in]; \
        if (!solinas_is_one(weight)) { \
            bound_0 = solinas_mul_wide(weight, bound_0); \
            bound_1 = solinas_mul_wide(weight, bound_1); \
        } \
    } \
    at_one = bound_1; \
    step = solinas_sub(bound_1, bound_0);

// Hybrid round-2 transition: binds dense factors 0..2 from N/2 -> N/4 while
// evaluating doubly-bound RA chunks via prebound L1 tables with constant-chunk
// degree reduction, writing all dense factors at N/4 for round 3+.
#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 8
kernel void solinas_product_sequence_fused_gather_hybrid_r2(
    device const uint* packed [[buffer(0)]],
    device const SolinasFp128* dense_g [[buffer(1)]],
    device const SolinasFp128* tables [[buffer(2)]],
    device SolinasFp128* bound [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant SolinasFp128& challenge [[buffer(7)]],
    constant ProductSequenceParams& params [[buffer(8)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    uint active_samples = PRODUCT_FACTORS - 1u;
    uint chunk_bits = params.reserved & 31u;
    SolinasSum160 acc[8];
    for (uint sample = 0; sample < active_samples; sample++) {
        acc[sample] = solinas_sum160_zero();
    }
    uint bound_elements = params.source_elements / 2u;

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong base8 = 8ul * (ulong)pair;
        uint packed_0 = packed[base8];
        uint packed_1 = packed[base8 + 1ul];
        uint packed_2 = packed[base8 + 2ul];
        uint packed_3 = packed[base8 + 3ul];
        uint packed_4 = packed[base8 + 4ul];
        uint packed_5 = packed[base8 + 5ul];
        uint packed_6 = packed[base8 + 6ul];
        uint packed_7 = packed[base8 + 7ul];
        uint pc_diff =
            ((packed_0 ^ packed_1) | (packed_0 ^ packed_2) | (packed_0 ^ packed_3)
             | (packed_0 ^ packed_4) | (packed_0 ^ packed_5) | (packed_0 ^ packed_6)
             | (packed_0 ^ packed_7)) & 0x7fffffffu;
        SolinasFp128 products[8];
        PRODUCT_SEQUENCE_FUSED_GATHER_PRODUCTS(
            PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R2_FACTOR,
            PRODUCT_SEQUENCE_FUSED_GATHER_HYBRID_R2_CONST_RA,
            PRODUCT_SEQUENCE_FUSED_G_QUAD_DEFAULT,
            true,
            (2u * ((PRODUCT_FACTORS - 3u) << (2u * chunk_bits))),
            products)
        for (uint sample = 0; sample < active_samples; sample++) {
            solinas_sum160_add(acc[sample], products[sample]);
        }
    }

    SolinasFp128 lanes[8];
    for (uint sample = 0; sample < active_samples; sample++) {
        lanes[sample] = solinas_reduce_sum160(acc[sample]);
    }
    product_sequence_finish_block(
        lanes,
        e_out[x_out],
        partials,
        shared,
        x_out,
        params.e_out_length,
        lane_in_simd,
        simdgroup,
        threads_per_threadgroup / 32);
}
#endif

#if !defined(SOLINAS_PS_UNIT) || SOLINAS_PS_UNIT == 1
kernel void solinas_product_sequence_reduce(
    device const SolinasFp128* input [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant ProductSequenceReductionParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]])
{
    for (uint sample = 0; sample < PRODUCT_FACTORS; sample++) {
        SolinasFp128 value = gid < params.input_count
            ? input[sample * params.input_count + gid]
            : solinas_zero();
        value = solinas_simd_sum_32(value);
        if (lane_in_simd == 0) {
            output[sample * params.output_count + gid / 32] = value;
        }
    }
}
#endif
