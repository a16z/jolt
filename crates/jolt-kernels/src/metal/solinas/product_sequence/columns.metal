// Stage-2 tables built on the device from per-cycle trace columns. A cycle's
// columns are STAGE2_COLUMN_WORDS little-endian 64-bit words: left
// instruction input, lookup output, right instruction input magnitude, right
// lookup operand (low, high), flags. The left lookup operand is the left
// instruction input or zero, by a flag.
#define STAGE2_COLUMN_WORDS 6u
#define STAGE2_RIGHT_INPUT_NEGATIVE 1ul
#define STAGE2_BRANCH 2ul
#define STAGE2_NOOP_STEP_UP 4ul
#define STAGE2_NOOP_STEP_DOWN 8ul
#define STAGE2_IS_NOOP 16ul
#define STAGE2_NEXT_IS_NOOP 32ul
#define STAGE2_LEFT_OPERAND_IS_INPUT 64ul
#ifndef SOLINAS_OMIT_PRODUCT_COLUMNS_KERNELS

struct Stage2ColumnParams {
    SolinasFp128 weights[6];
    uint cycles;
};

struct Stage2Sum224 {
    uint limb[7];
};

SOLINAS_INLINE Stage2Sum224 stage2_sum224_zero() {
    Stage2Sum224 acc;
    for (uint i = 0u; i < 7u; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

SOLINAS_INLINE void stage2_sum224_add_u192(
    thread Stage2Sum224& acc,
    SolinasHalfWidthWide192 product)
{
    ulong carry = 0ul;
    for (uint i = 0u; i < 6u; i++) {
        ulong word = (ulong)acc.limb[i] + (ulong)product.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    acc.limb[6] += (uint)carry;
}

SOLINAS_INLINE void stage2_sum224_add_fp128_shl64(
    thread Stage2Sum224& acc,
    SolinasFp128 value)
{
    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; i++) {
        ulong word = (ulong)acc.limb[i + 2u] + (ulong)value.limb[i] + carry;
        acc.limb[i + 2u] = (uint)word;
        carry = word >> 32;
    }
    acc.limb[6] += (uint)carry;
}

SOLINAS_INLINE SolinasFp128 stage2_reduce_sum224(Stage2Sum224 acc) {
    SolinasWide256 wide;
    for (uint i = 0u; i < 7u; i++) {
        wide.limb[i] = acc.limb[i];
    }
    wide.limb[7] = 0u;
    return solinas_reduce(wide);
}

SOLINAS_INLINE void stage2_sum224_madd_u64(
    thread Stage2Sum224& acc,
    SolinasFp128 w,
    ulong v)
{
    if (v != 0ul) {
        stage2_sum224_add_u192(acc, solinas_half_width_product_u64(w, v));
    }
}

SOLINAS_INLINE SolinasFp128 stage2_product_left_fast(
    ulong c0,
    ulong c1,
    constant SolinasFp128* weights)
{
    if (c0 == 0ul && c1 == 0ul) {
        return weights[3];
    }
    Stage2Sum224 sum = stage2_sum224_zero();
    for (uint i = 0u; i < 4u; i++) {
        sum.limb[i] = weights[3].limb[i];
    }
    stage2_sum224_madd_u64(sum, weights[0], c0);
    stage2_sum224_madd_u64(sum, weights[1], c1);
    return stage2_reduce_sum224(sum);
}

SOLINAS_INLINE SolinasFp128 stage2_product_right_fast(
    ulong c2,
    ulong flags,
    constant SolinasFp128* weights)
{
    SolinasFp128 right = c2 != 0ul
        ? solinas_half_width_mul_signed_u64(
              weights[0], c2, (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul)
        : solinas_zero();
    if ((flags & (STAGE2_BRANCH | STAGE2_NOOP_STEP_UP | STAGE2_NOOP_STEP_DOWN)) != 0ul) {
        if ((flags & STAGE2_BRANCH) != 0ul) {
            right = solinas_add(right, weights[1]);
        }
        if ((flags & STAGE2_NOOP_STEP_UP) != 0ul) {
            right = solinas_add(right, weights[2]);
        }
        if ((flags & STAGE2_NOOP_STEP_DOWN) != 0ul) {
            right = solinas_sub(right, weights[2]);
        }
    }
    return right;
}

SOLINAS_INLINE SolinasFp128 stage2_claim_reduction_at(
    device const ulong* columns,
    ulong base,
    constant SolinasFp128* weights,
    SolinasFp128 w_left_both)
{
    ulong c0 = columns[base], c1 = columns[base + 1u], c2 = columns[base + 2u];
    ulong c3 = columns[base + 3u], c4 = columns[base + 4u], flags = columns[base + 5u];
    SolinasFp128 w_left = (flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul ? w_left_both : weights[3];
    SolinasFp128 value = solinas_half_width_mul_u64(weights[0], c1);
    value = solinas_add(value, solinas_half_width_mul_u64(w_left, c0));
    value = solinas_add(value, solinas_half_width_mul_u64(weights[2], c3));
    if (c4 != 0ul) {
        value = solinas_add(value, solinas_half_width_mul_u64(weights[5], c4));
    }
    return solinas_add(
        value,
        solinas_half_width_mul_signed_u64(
            weights[4], c2, (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul));
}

SOLINAS_INLINE SolinasFp128 stage2_lerp(
    SolinasFp128 lo,
    SolinasFp128 hi,
    SolinasFp128 challenge)
{
    return solinas_add(lo, solinas_mul_wide(challenge, solinas_sub(hi, lo)));
}

SOLINAS_INLINE void stage2_pr_acc(
    thread SolinasSum160& acc0,
    thread SolinasSum160& acc1,
    SolinasFp128 e,
    SolinasFp128 l0,
    SolinasFp128 r0,
    SolinasFp128 l1,
    SolinasFp128 r1)
{
    SolinasFp128 l0_e = solinas_mul_wide(e, l0);
    SolinasFp128 l1_e = solinas_mul_wide(e, l1);
    solinas_sum160_add(acc0, solinas_mul_wide(l1_e, r1));
    solinas_sum160_add(acc1, solinas_mul_wide(solinas_sub(l1_e, l0_e), solinas_sub(r1, r0)));
}

kernel void solinas_product_sequence_column_message(
    device const ulong* columns [[buffer(0)]],
    constant Stage2ColumnParams& column_params [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant ProductSequenceParams& params [[buffer(5)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    SolinasSum160 acc0 = solinas_sum160_zero();
    SolinasSum160 acc1 = solinas_sum160_zero();
    SolinasFp128 w_left_both = solinas_add(column_params.weights[1], column_params.weights[3]);

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong base0 = (ulong)(2u * pair) * (ulong)STAGE2_COLUMN_WORDS;
        ulong base1 = base0 + (ulong)STAGE2_COLUMN_WORDS;
        SolinasFp128 e = e_in[x_in];
        if (PRODUCT_FACTORS == 1u) {
            SolinasFp128 v0 = stage2_claim_reduction_at(columns, base0, column_params.weights, w_left_both);
            SolinasFp128 v1 = stage2_claim_reduction_at(columns, base1, column_params.weights, w_left_both);
            solinas_sum160_add(acc0, solinas_mul_wide(e, solinas_sub(v1, v0)));
        } else {
            SolinasFp128 l0 = stage2_product_left_fast(columns[base0], columns[base0 + 1u], column_params.weights);
            SolinasFp128 r0 = stage2_product_right_fast(columns[base0 + 2u], columns[base0 + 5u], column_params.weights);
            SolinasFp128 l1 = stage2_product_left_fast(columns[base1], columns[base1 + 1u], column_params.weights);
            SolinasFp128 r1 = stage2_product_right_fast(columns[base1 + 2u], columns[base1 + 5u], column_params.weights);
            stage2_pr_acc(acc0, acc1, e, l0, r0, l1, r1);
        }
    }

    SolinasFp128 lanes[2] = { solinas_reduce_sum160(acc0), solinas_reduce_sum160(acc1) };
    product_sequence_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads_per_threadgroup / 32);
}

kernel void solinas_product_sequence_column_fused_transition(
    device const ulong* columns [[buffer(0)]],
    constant Stage2ColumnParams& column_params [[buffer(1)]],
    device SolinasFp128* bound [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant SolinasFp128& challenge [[buffer(6)]],
    constant ProductSequenceParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    SolinasSum160 acc0 = solinas_sum160_zero();
    SolinasSum160 acc1 = solinas_sum160_zero();
    uint bound_elements = params.source_elements / 2;
    SolinasFp128 w_left_both = solinas_add(column_params.weights[1], column_params.weights[3]);

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong b0 = (ulong)(4u * pair) * (ulong)STAGE2_COLUMN_WORDS;
        ulong b1 = b0 + (ulong)STAGE2_COLUMN_WORDS;
        ulong b2 = b1 + (ulong)STAGE2_COLUMN_WORDS;
        ulong b3 = b2 + (ulong)STAGE2_COLUMN_WORDS;
        SolinasFp128 e = e_in[x_in];
        if (PRODUCT_FACTORS == 1u) {
            SolinasFp128 vb0 = stage2_lerp(
                stage2_claim_reduction_at(columns, b0, column_params.weights, w_left_both),
                stage2_claim_reduction_at(columns, b1, column_params.weights, w_left_both),
                challenge);
            SolinasFp128 vb1 = stage2_lerp(
                stage2_claim_reduction_at(columns, b2, column_params.weights, w_left_both),
                stage2_claim_reduction_at(columns, b3, column_params.weights, w_left_both),
                challenge);
            bound[2u * pair] = vb0;
            bound[2u * pair + 1u] = vb1;
            solinas_sum160_add(acc0, solinas_mul_wide(e, solinas_sub(vb1, vb0)));
        } else {
            SolinasFp128 lb0 = stage2_lerp(
                stage2_product_left_fast(columns[b0], columns[b0 + 1u], column_params.weights),
                stage2_product_left_fast(columns[b1], columns[b1 + 1u], column_params.weights),
                challenge);
            SolinasFp128 rb0 = stage2_lerp(
                stage2_product_right_fast(columns[b0 + 2u], columns[b0 + 5u], column_params.weights),
                stage2_product_right_fast(columns[b1 + 2u], columns[b1 + 5u], column_params.weights),
                challenge);
            SolinasFp128 lb1 = stage2_lerp(
                stage2_product_left_fast(columns[b2], columns[b2 + 1u], column_params.weights),
                stage2_product_left_fast(columns[b3], columns[b3 + 1u], column_params.weights),
                challenge);
            SolinasFp128 rb1 = stage2_lerp(
                stage2_product_right_fast(columns[b2 + 2u], columns[b2 + 5u], column_params.weights),
                stage2_product_right_fast(columns[b3 + 2u], columns[b3 + 5u], column_params.weights),
                challenge);
            bound[2u * pair] = lb0;
            bound[bound_elements + 2u * pair] = rb0;
            bound[2u * pair + 1u] = lb1;
            bound[bound_elements + 2u * pair + 1u] = rb1;
            stage2_pr_acc(acc0, acc1, e, lb0, rb0, lb1, rb1);
        }
    }

    SolinasFp128 lanes[2] = { solinas_reduce_sum160(acc0), solinas_reduce_sum160(acc1) };
    product_sequence_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads_per_threadgroup / 32);
}

struct Stage2FusedColumnParams {
    SolinasFp128 pr_weights[4];
    SolinasFp128 icr_weights[6];
    SolinasFp128 icr_w_left_both;
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint reserved;
};

struct Stage2FusedTransitionParams {
    SolinasFp128 pr_lo[3];
    SolinasFp128 pr_hi[3];
    SolinasFp128 pr_const;
    SolinasFp128 icr_lo[6];
    SolinasFp128 icr_hi[6];
    SolinasFp128 icr_lo_left_both;
    SolinasFp128 icr_hi_left_both;
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint reserved;
};

SOLINAS_INLINE void stage2_sum224_add_signed_diff_u64(
    thread Stage2Sum224& acc,
    SolinasFp128 e,
    SolinasFp128 neg_e,
    ulong lo,
    ulong hi)
{
    if (hi != lo) {
        bool ge = hi >= lo;
        ulong diff = ge ? (hi - lo) : (lo - hi);
        stage2_sum224_add_u192(acc, solinas_half_width_product_u64(ge ? e : neg_e, diff));
    }
}

SOLINAS_INLINE SolinasFp128 stage2_claim_reduction_pair_fast(
    ulong a0, ulong a1, ulong a2, ulong a3, ulong a4, ulong a5,
    ulong c0, ulong c1, ulong c2, ulong c3, ulong c4, ulong c5,
    constant SolinasFp128* lo, SolinasFp128 lo_left_both, SolinasFp128 lo_neg4,
    constant SolinasFp128* hi, SolinasFp128 hi_left_both, SolinasFp128 hi_neg4)
{
    Stage2Sum224 sum = stage2_sum224_zero();
    stage2_sum224_madd_u64(sum, lo[0], a1);
    stage2_sum224_madd_u64(sum, hi[0], c1);
    stage2_sum224_madd_u64(sum, (a5 & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul ? lo_left_both : lo[3], a0);
    stage2_sum224_madd_u64(sum, (c5 & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul ? hi_left_both : hi[3], c0);
    stage2_sum224_madd_u64(sum, lo[2], a3);
    stage2_sum224_madd_u64(sum, hi[2], c3);
    stage2_sum224_madd_u64(sum, lo[5], a4);
    stage2_sum224_madd_u64(sum, hi[5], c4);
    stage2_sum224_madd_u64(sum, (a5 & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul ? lo_neg4 : lo[4], a2);
    stage2_sum224_madd_u64(sum, (c5 & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul ? hi_neg4 : hi[4], c2);
    return stage2_reduce_sum224(sum);
}

kernel void solinas_stage2_fused_column_message(
    device const ulong* columns [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant Stage2FusedColumnParams& params [[buffer(4)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    SolinasWide288 acc0 = solinas_wide288_zero();
    SolinasWide288 acc1 = solinas_wide288_zero();
    Stage2Sum224 d0 = stage2_sum224_zero();
    Stage2Sum224 d1 = stage2_sum224_zero();
    Stage2Sum224 d2 = stage2_sum224_zero();
    Stage2Sum224 d3 = stage2_sum224_zero();
    Stage2Sum224 d4 = stage2_sum224_zero();
    Stage2Sum224 d5 = stage2_sum224_zero();

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong b0 = (ulong)(2u * pair) * (ulong)STAGE2_COLUMN_WORDS;
        ulong b1 = b0 + (ulong)STAGE2_COLUMN_WORDS;

        ulong a0 = columns[b0], a1 = columns[b0 + 1u], a2 = columns[b0 + 2u];
        ulong a3 = columns[b0 + 3u], a4 = columns[b0 + 4u], a5 = columns[b0 + 5u];
        ulong c0 = columns[b1], c1 = columns[b1 + 1u], c2 = columns[b1 + 2u];
        ulong c3 = columns[b1 + 3u], c4 = columns[b1 + 4u], c5 = columns[b1 + 5u];

        SolinasFp128 e = e_in[x_in];
        SolinasFp128 neg_e = solinas_sub(solinas_zero(), e);

        SolinasFp128 l0 = stage2_product_left_fast(a0, a1, params.pr_weights);
        SolinasFp128 r0 = stage2_product_right_fast(a2, a5, params.pr_weights);
        SolinasFp128 l1 = stage2_product_left_fast(c0, c1, params.pr_weights);
        SolinasFp128 r1 = stage2_product_right_fast(c2, c5, params.pr_weights);
        SolinasFp128 l0_e = solinas_mul_wide(e, l0);
        SolinasFp128 l1_e = solinas_mul_wide(e, l1);
        solinas_wide288_add(acc0, solinas_product_wide(l1_e, r1));
        solinas_wide288_add(
            acc1, solinas_product_wide(solinas_sub(l1_e, l0_e), solinas_sub(r1, r0)));

        // Each 224-bit accumulator holds up to 2^25 * (p - 1) * (2^65 - 2) < 2^218 < 2^224.
        stage2_sum224_add_signed_diff_u64(d0, e, neg_e, a1, c1);
        bool a_left = (a5 & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul;
        bool c_left = (c5 & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul;
        if (a_left == c_left) {
            if (c0 != a0) {
                bool ge = c0 >= a0;
                SolinasHalfWidthWide192 p = solinas_half_width_product_u64(
                    ge ? e : neg_e, ge ? (c0 - a0) : (a0 - c0));
                stage2_sum224_add_u192(d3, p);
                if (a_left) {
                    stage2_sum224_add_u192(d1, p);
                }
            }
        } else {
            stage2_sum224_add_signed_diff_u64(d3, e, neg_e, a0, c0);
            if (c_left) {
                if (c0 != 0ul) {
                    stage2_sum224_add_u192(d1, solinas_half_width_product_u64(e, c0));
                }
            } else if (a0 != 0ul) {
                stage2_sum224_add_u192(d1, solinas_half_width_product_u64(neg_e, a0));
            }
        }
        stage2_sum224_add_signed_diff_u64(d2, e, neg_e, a3, c3);
        bool neg0 = (a5 & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul;
        bool neg1 = (c5 & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul;
        if (neg0 == neg1) {
            if (c2 != a2) {
                bool ge = c2 >= a2;
                ulong diff = ge ? (c2 - a2) : (a2 - c2);
                bool term_neg = ge ? neg1 : !neg1;
                stage2_sum224_add_u192(
                    d4, solinas_half_width_product_u64(term_neg ? neg_e : e, diff));
            }
        } else {
            ulong mag = c2 + a2;
            bool carry = mag < c2;
            SolinasFp128 base_e = neg1 ? neg_e : e;
            if (mag != 0ul) {
                stage2_sum224_add_u192(d4, solinas_half_width_product_u64(base_e, mag));
            }
            if (carry) {
                stage2_sum224_add_fp128_shl64(d4, base_e);
            }
        }
        stage2_sum224_add_signed_diff_u64(d5, e, neg_e, a4, c4);
    }

    SolinasSum160 acc2 = solinas_sum160_zero();
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[0], stage2_reduce_sum224(d0)));
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[1], stage2_reduce_sum224(d1)));
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[2], stage2_reduce_sum224(d2)));
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[3], stage2_reduce_sum224(d3)));
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[4], stage2_reduce_sum224(d4)));
    solinas_sum160_add(acc2, solinas_mul_wide(params.icr_weights[5], stage2_reduce_sum224(d5)));

    SolinasFp128 vals[3] = {
        solinas_reduce_wide288(acc0),
        solinas_reduce_wide288(acc1),
        solinas_reduce_sum160(acc2),
    };
    product_sequence_finish_lanes(
        vals, 3u, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads_per_threadgroup / 32u);
}

SOLINAS_INLINE void stage2_fused_bind_slot(
    device const ulong* columns,
    ulong b0,
    ulong b1,
    device SolinasFp128* pr_bound,
    device SolinasFp128* icr_bound,
    uint out_idx,
    uint bound_elements,
    constant Stage2FusedTransitionParams& params,
    SolinasFp128 icr_lo_neg4,
    SolinasFp128 icr_hi_neg4,
    thread SolinasFp128& lb,
    thread SolinasFp128& rb,
    thread SolinasFp128& vb)
{
    ulong a0 = columns[b0], a1 = columns[b0 + 1u], a2 = columns[b0 + 2u];
    ulong a3 = columns[b0 + 3u], a4 = columns[b0 + 4u], a5 = columns[b0 + 5u];
    ulong c0 = columns[b1], c1 = columns[b1 + 1u], c2 = columns[b1 + 2u];
    ulong c3 = columns[b1 + 3u], c4 = columns[b1 + 4u], c5 = columns[b1 + 5u];

    Stage2Sum224 lb_sum = stage2_sum224_zero();
    for (uint i = 0u; i < 4u; i++) {
        lb_sum.limb[i] = params.pr_const.limb[i];
    }
    stage2_sum224_madd_u64(lb_sum, params.pr_lo[0], a0);
    stage2_sum224_madd_u64(lb_sum, params.pr_hi[0], c0);
    stage2_sum224_madd_u64(lb_sum, params.pr_lo[1], a1);
    stage2_sum224_madd_u64(lb_sum, params.pr_hi[1], c1);
    lb = stage2_reduce_sum224(lb_sum);
    pr_bound[out_idx] = lb;

    rb = solinas_add(
        stage2_product_right_fast(a2, a5, params.pr_lo),
        stage2_product_right_fast(c2, c5, params.pr_hi));
    pr_bound[bound_elements + out_idx] = rb;

    vb = stage2_claim_reduction_pair_fast(
        a0, a1, a2, a3, a4, a5, c0, c1, c2, c3, c4, c5,
        params.icr_lo, params.icr_lo_left_both, icr_lo_neg4,
        params.icr_hi, params.icr_hi_left_both, icr_hi_neg4);
    icr_bound[out_idx] = vb;
}

kernel void solinas_stage2_fused_column_fused_transition(
    device const ulong* columns [[buffer(0)]],
    device SolinasFp128* pr_bound [[buffer(1)]],
    device SolinasFp128* icr_bound [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant Stage2FusedTransitionParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads_per_threadgroup [[threads_per_threadgroup]])
{
    SolinasSum160 acc0 = solinas_sum160_zero();
    SolinasSum160 acc1 = solinas_sum160_zero();
    SolinasSum160 acc2 = solinas_sum160_zero();
    uint bound_elements = params.source_elements / 2u;
    SolinasFp128 icr_lo_neg4 = solinas_sub(solinas_zero(), params.icr_lo[4]);
    SolinasFp128 icr_hi_neg4 = solinas_sub(solinas_zero(), params.icr_hi[4]);

    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        uint pair = x_out * params.e_in_length + x_in;
        ulong b0 = (ulong)(4u * pair) * (ulong)STAGE2_COLUMN_WORDS;
        ulong b1 = b0 + (ulong)STAGE2_COLUMN_WORDS;
        ulong b2 = b1 + (ulong)STAGE2_COLUMN_WORDS;
        ulong b3 = b2 + (ulong)STAGE2_COLUMN_WORDS;
        SolinasFp128 lb0, rb0, vb0, lb1, rb1, vb1;
        stage2_fused_bind_slot(
            columns, b0, b1, pr_bound, icr_bound, 2u * pair, bound_elements,
            params, icr_lo_neg4, icr_hi_neg4, lb0, rb0, vb0);
        stage2_fused_bind_slot(
            columns, b2, b3, pr_bound, icr_bound, 2u * pair + 1u, bound_elements,
            params, icr_lo_neg4, icr_hi_neg4, lb1, rb1, vb1);

        SolinasFp128 e = e_in[x_in];
        stage2_pr_acc(acc0, acc1, e, lb0, rb0, lb1, rb1);
        solinas_sum160_add(acc2, solinas_mul_wide(e, solinas_sub(vb1, vb0)));
    }

    SolinasFp128 vals[3] = {
        solinas_reduce_sum160(acc0),
        solinas_reduce_sum160(acc1),
        solinas_reduce_sum160(acc2),
    };
    product_sequence_finish_lanes(
        vals, 3u, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads_per_threadgroup / 32u);
}

SOLINAS_INLINE void stage2_bind_pair_fp128(
    device const SolinasFp128* src,
    uint src_off,
    device SolinasFp128* dst,
    uint dst_off,
    SolinasFp128 challenge,
    thread SolinasFp128& b0,
    thread SolinasFp128& b1)
{
    b0 = stage2_lerp(src[src_off], src[src_off + 1u], challenge);
    b1 = stage2_lerp(src[src_off + 2u], src[src_off + 3u], challenge);
    dst[dst_off] = b0;
    dst[dst_off + 1u] = b1;
}

SOLINAS_INLINE void stage2_fused_dense_pair(
    device const SolinasFp128* pr_source,
    device SolinasFp128* pr_bound,
    device const SolinasFp128* icr_source,
    device SolinasFp128* icr_bound,
    uint pair,
    uint source_elements,
    uint bound_elements,
    SolinasFp128 challenge,
    SolinasFp128 e,
    thread SolinasFp128& v0,
    thread SolinasFp128& v1,
    thread SolinasFp128& v2)
{
    uint s4 = 4u * pair;
    uint d2 = 2u * pair;
    SolinasFp128 b0_a, b1_a, b0_b, b1_b, b0_c, b1_c;
    stage2_bind_pair_fp128(pr_source, s4, pr_bound, d2, challenge, b0_a, b1_a);
    stage2_bind_pair_fp128(
        pr_source, source_elements + s4, pr_bound, bound_elements + d2, challenge, b0_b, b1_b);
    stage2_bind_pair_fp128(icr_source, s4, icr_bound, d2, challenge, b0_c, b1_c);
    SolinasFp128 a0_e = solinas_mul_wide(e, b0_a);
    SolinasFp128 a1_e = solinas_mul_wide(e, b1_a);
    v0 = solinas_mul_wide(a1_e, b1_b);
    v1 = solinas_mul_wide(solinas_sub(a1_e, a0_e), solinas_sub(b1_b, b0_b));
    v2 = solinas_mul_wide(e, solinas_sub(b1_c, b0_c));
}

// Single-pass Stage-2 dense R2+ bind + message for ProductRemainder (lanes 0..1)
// and InstructionClaimReduction (lane 2). When `params.reserved != 0`, packs
// multiple `x_out` blocks per SIMD group (`e_in_length < 32`, power of two).
kernel void solinas_stage2_fused_dense_transition(
    device const SolinasFp128* pr_source [[buffer(0)]],
    device SolinasFp128* pr_bound [[buffer(1)]],
    device const SolinasFp128* icr_source [[buffer(2)]],
    device SolinasFp128* icr_bound [[buffer(3)]],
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
    uint bound_elements = params.source_elements / 2u;
    if (params.reserved != 0u) {
        uint blocks_per_simd = 32u / params.e_in_length;
        uint simdgroups = threads_per_threadgroup / 32u;
        uint local_block = simdgroup * blocks_per_simd + (lane_in_simd / params.e_in_length);
        uint x_out_idx = x_out * (simdgroups * blocks_per_simd) + local_block;
        uint x_in = lane_in_simd & (params.e_in_length - 1u);

        SolinasFp128 v0 = solinas_zero();
        SolinasFp128 v1 = solinas_zero();
        SolinasFp128 v2 = solinas_zero();
        if (x_out_idx < params.e_out_length) {
            stage2_fused_dense_pair(
                pr_source, pr_bound, icr_source, icr_bound,
                x_out_idx * params.e_in_length + x_in,
                params.source_elements, bound_elements, challenge, e_in[x_in],
                v0, v1, v2);
        }
        for (uint off = params.e_in_length >> 1u; off > 0u; off >>= 1u) {
            v0 = solinas_add(v0, product_sequence_simd_shuffle_down(v0, (ushort)off));
            v1 = solinas_add(v1, product_sequence_simd_shuffle_down(v1, (ushort)off));
            v2 = solinas_add(v2, product_sequence_simd_shuffle_down(v2, (ushort)off));
        }
        if (x_in == 0u && x_out_idx < params.e_out_length) {
            SolinasFp128 outer = e_out[x_out_idx];
            if (!solinas_is_one(outer)) {
                v0 = solinas_mul_wide(outer, v0);
                v1 = solinas_mul_wide(outer, v1);
                v2 = solinas_mul_wide(outer, v2);
            }
        } else {
            v0 = solinas_zero();
            v1 = solinas_zero();
            v2 = solinas_zero();
        }
        SolinasFp128 unit_weight = solinas_zero();
        unit_weight.limb[0] = 1u;
        SolinasFp128 vals[3] = { v0, v1, v2 };
        product_sequence_finish_lanes(
            vals, 3u, unit_weight, partials, shared, x_out, params.reserved,
            lane_in_simd, simdgroup, simdgroups);
        return;
    }

    SolinasSum160 acc0 = solinas_sum160_zero();
    SolinasSum160 acc1 = solinas_sum160_zero();
    SolinasSum160 acc2 = solinas_sum160_zero();
    for (uint x_in = x_in_thread; x_in < params.e_in_length;
         x_in += threads_per_threadgroup) {
        SolinasFp128 v0, v1, v2;
        stage2_fused_dense_pair(
            pr_source, pr_bound, icr_source, icr_bound,
            x_out * params.e_in_length + x_in,
            params.source_elements, bound_elements, challenge, e_in[x_in],
            v0, v1, v2);
        solinas_sum160_add(acc0, v0);
        solinas_sum160_add(acc1, v1);
        solinas_sum160_add(acc2, v2);
    }
    SolinasFp128 vals[3] = {
        solinas_reduce_sum160(acc0),
        solinas_reduce_sum160(acc1),
        solinas_reduce_sum160(acc2),
    };
    product_sequence_finish_lanes(
        vals, 3u, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads_per_threadgroup / 32u);
}

// Stage-1 columns: flags carry (from bit 9) imm-neg, should-branch,
// next-is-virtual, next-is-first-in-sequence, and (from bit 16) circuit flags.
#endif
#define STAGE1_COLUMN_WORDS 9u
#define STAGE1_WORD_LANES 19u
#define STAGE1_MAX_BOOL_LANES 35u
#ifndef SOLINAS_OMIT_PRODUCT_COLUMNS_KERNELS

SOLINAS_INLINE void stage1_acc_outer_pair(
    thread SolinasWide288& acc_one,
    thread SolinasWide288& acc_inf,
    SolinasFp128 w,
    SolinasFp128 az0,
    SolinasFp128 az1,
    SolinasFp128 bz0,
    SolinasFp128 bz1)
{
    if (!solinas_is_one(w)) {
        az0 = solinas_mul_wide(w, az0);
        az1 = solinas_mul_wide(w, az1);
    }
    solinas_wide288_add(acc_one, solinas_product_wide(az1, bz1));
    solinas_wide288_add(
        acc_inf,
        solinas_product_wide(solinas_sub(az1, az0), solinas_sub(bz1, bz0)));
}

SOLINAS_INLINE void stage1_finish_outer_pair(
    SolinasWide288 acc_one,
    SolinasWide288 acc_inf,
    SolinasFp128 outer,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint x_out,
    uint e_out_length,
    uint lane,
    uint simdgroup,
    uint simdgroups)
{
    SolinasFp128 sums[2] = { solinas_reduce_wide288(acc_one), solinas_reduce_wide288(acc_inf) };
    product_sequence_finish_block(
        sums, outer, partials, shared, x_out, e_out_length, lane, simdgroup, simdgroups);
}

struct Stage1Rv64TableParams {
    SolinasFp128 suffix_f1;
    SolinasFp128 suffix_df;
    SolinasFp128 suffix_f2;
    SolinasFp128 suffix_f3;
    ulong any_bool_mask;
    uint cycles;
    uint prefix_cycles;
    uint e_in_len;
    uint active_e_out;
    uint _pad0;
    uint _pad1;
};

struct Stage1FastDotSum {
    uint l0;
    uint l1;
    uint l2;
    uint l3;
    ulong l4;
    ulong l5;
};

SOLINAS_INLINE void stage1_fds_init(thread Stage1FastDotSum& s, SolinasFp128 v) {
    s.l0 = v.limb.x;
    s.l1 = v.limb.y;
    s.l2 = v.limb.z;
    s.l3 = v.limb.w;
    s.l4 = 0ul;
    s.l5 = 0ul;
}

SOLINAS_INLINE void stage1_fds_add_fp128(thread Stage1FastDotSum& s, SolinasFp128 v) {
    ulong c = (ulong)s.l0 + (ulong)v.limb.x;
    s.l0 = (uint)c;
    c = (c >> 32) + (ulong)s.l1 + (ulong)v.limb.y;
    s.l1 = (uint)c;
    c = (c >> 32) + (ulong)s.l2 + (ulong)v.limb.z;
    s.l2 = (uint)c;
    c = (c >> 32) + (ulong)s.l3 + (ulong)v.limb.w;
    s.l3 = (uint)c;
    s.l4 += c >> 32;
}

SOLINAS_INLINE void stage1_fds_madd_u32(
    thread Stage1FastDotSum& s, SolinasFp128 c, uint w)
{
    ulong rw = (ulong)w;
    ulong t = (ulong)c.limb.x * rw + (ulong)s.l0;
    s.l0 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.y * rw + (ulong)s.l1;
    s.l1 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.z * rw + (ulong)s.l2;
    s.l2 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.w * rw + (ulong)s.l3;
    s.l3 = (uint)t;
    s.l4 += t >> 32;
}

SOLINAS_INLINE void stage1_fds_madd_u64(
    thread Stage1FastDotSum& s, SolinasFp128 c, ulong w)
{
    stage1_fds_madd_u32(s, c, (uint)w);
    ulong hi = (ulong)(uint)(w >> 32);
    ulong t = (ulong)c.limb.x * hi + (ulong)s.l1;
    s.l1 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.y * hi + (ulong)s.l2;
    s.l2 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.z * hi + (ulong)s.l3;
    s.l3 = (uint)t;
    t = (t >> 32) + (ulong)c.limb.w * hi;
    s.l4 += (ulong)(uint)t;
    s.l5 += t >> 32;
}

SOLINAS_INLINE SolinasFp128 stage1_fds_reduce(Stage1FastDotSum s) {
    SolinasWide256 w;
    w.limb[0] = s.l0;
    w.limb[1] = s.l1;
    w.limb[2] = s.l2;
    w.limb[3] = s.l3;
    w.limb[4] = (uint)s.l4;
    ulong c5 = s.l5 + (s.l4 >> 32);
    w.limb[5] = (uint)c5;
    w.limb[6] = (uint)(c5 >> 32);
    w.limb[7] = 0u;
    return solinas_reduce(w);
}

// Specialized outer fill for RV64 R1CS sparsity (`columns.rs::fill_outer_tables`
// enforces supported form masks, `w_pc_bz0 == -w_next_pc_bz0`, 14-bit Az guard key,
// 2-bit Bz bool mask, and weight layout in `W[0..576]`). Writes `u16` guard keys
// at `tables + cycles` (non-overlapping with round-2 dense output `tables[0..cycles]`).
kernel void solinas_stage1_rv64_outer_tables(
    device const ulong* stage1 [[buffer(0)]],
    device const ulong* stage2 [[buffer(1)]],
    constant SolinasFp128* W [[buffer(2)]],
    device SolinasFp128* tables [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant Stage1Rv64TableParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (x_out >= params.active_e_out) {
        return;
    }
    SolinasWide288 acc_one = solinas_wide288_zero();
    SolinasWide288 acc_inf = solinas_wide288_zero();
    ulong block_base = (ulong)x_out * (ulong)params.e_in_len;
    device ushort* guards = (device ushort*)(tables + (ulong)params.cycles);

    for (uint x_in = tid; x_in < params.e_in_len; x_in += threads) {
        ulong cycle = block_base + (ulong)x_in;
        SolinasFp128 f1;
        SolinasFp128 df;
        SolinasFp128 f2;
        SolinasFp128 f3;
        ushort guard_key = 0u;

        if (cycle >= (ulong)params.prefix_cycles) {
            f1 = params.suffix_f1;
            df = params.suffix_df;
            f2 = params.suffix_f2;
            f3 = params.suffix_f3;
        } else {
            ulong a = cycle * (ulong)STAGE1_COLUMN_WORDS;
            ulong b = cycle * (ulong)STAGE2_COLUMN_WORDS;
            ulong flags = stage2[b + 5ul];
            uint raw_bools =
                (uint)((((flags >> 10) & 7ul) | ((flags >> 16) << 3)) & params.any_bool_mask);
            uint az_key = (raw_bools & 0xfffu)
                | ((raw_bools >> 1u) & 0x1000u)
                | ((raw_bools >> 3u) & 0x2000u);
            guard_key = (ushort)az_key;
            uint bz_bits = ((raw_bools >> 12u) & 1u) | (((raw_bools >> 14u) & 1u) << 1u);

            ulong left_input = stage2[b];
            ulong lookup_output = stage2[b + 1ul];
            ulong pcs = stage1[a];
            ulong upcs = stage1[a + 1ul];
            ulong raddr = stage1[a + 3ul];
            ulong rdw = stage1[a + 6ul];

            Stage1FastDotSum bz;
            stage1_fds_init(bz, W[bz_bits]);
            uint pc = (uint)pcs;
            uint npc = (uint)(pcs >> 32);
            if ((ulong)npc == (ulong)pc + 1ul) {
                stage1_fds_add_fp128(bz, W[12]);
            } else {
                if (pc != 0u) {
                    stage1_fds_madd_u32(bz, W[11], pc);
                }
                if (npc != 0u) {
                    stage1_fds_madd_u32(bz, W[12], npc);
                }
            }
            uint nupc = (uint)(upcs >> 32);
            if (nupc != 0u) {
                stage1_fds_madd_u32(bz, W[13], nupc);
            }
            if (left_input != 0ul) {
                uint widx = ((flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul) ? 9u : 8u;
                stage1_fds_madd_u64(bz, W[widx], left_input);
            }
            if (raddr != 0ul) {
                stage1_fds_madd_u64(bz, W[14], raddr);
            }
            ulong rs2 = stage1[a + 5ul];
            if (rs2 != 0ul) {
                stage1_fds_madd_u64(bz, W[16], rs2);
            }
            ulong ramr = stage1[a + 7ul];
            ulong ramw = stage1[a + 8ul];
            bool same_ram = (ramr == ramw);
            if (ramr != 0ul) {
                stage1_fds_madd_u64(bz, W[same_ram ? 19u : 17u], ramr);
            }
            if (!same_ram && ramw != 0ul) {
                stage1_fds_madd_u64(bz, W[18], ramw);
            }
            bool same_rd = (rdw == lookup_output);
            if (rdw != 0ul) {
                stage1_fds_madd_u64(bz, W[same_rd ? 39u : 15u], rdw);
            }
            if (!same_rd && lookup_output != 0ul) {
                stage1_fds_madd_u64(bz, W[10], lookup_output);
            }
            f2 = stage1_fds_reduce(bz);

            stage1_fds_init(bz, W[4u + bz_bits]);
            uint upc = (uint)upcs;
            if (upc != 0u) {
                stage1_fds_madd_u32(bz, W[22], upc);
            }
            if (nupc != 0u) {
                stage1_fds_madd_u32(bz, W[23], nupc);
            }
            ulong rs1 = stage1[a + 4ul];
            bool same_lr = (left_input == rs1);
            if (left_input != 0ul) {
                stage1_fds_madd_u64(bz, W[same_lr ? 37u : 20u], left_input);
            }
            if (!same_lr && rs1 != 0ul) {
                stage1_fds_madd_u64(bz, W[36], rs1);
            }
            if (rdw != 0ul) {
                stage1_fds_madd_u64(bz, W[same_rd ? 38u : 25u], rdw);
            }
            if (!same_rd && lookup_output != 0ul) {
                stage1_fds_madd_u64(bz, W[21], lookup_output);
            }
            if (raddr != 0ul) {
                stage1_fds_madd_u64(bz, W[24], raddr);
            }
            ulong right_input = stage2[b + 2ul];
            if (right_input != 0ul) {
                uint neg = ((flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul) ? 1u : 0u;
                stage1_fds_madd_u64(bz, W[26u + neg], right_input);
                if (left_input != 0ul) {
                    ulong plo = left_input * right_input;
                    ulong phi = mulhi(left_input, right_input);
                    if (plo != 0ul) {
                        stage1_fds_madd_u64(bz, W[28u + neg], plo);
                    }
                    if (phi != 0ul) {
                        stage1_fds_madd_u64(bz, W[30u + neg], phi);
                    }
                }
            }
            ulong op_lo = stage2[b + 3ul];
            if (op_lo != 0ul) {
                stage1_fds_madd_u64(bz, W[32], op_lo);
            }
            ulong op_hi = stage2[b + 4ul];
            if (op_hi != 0ul) {
                stage1_fds_madd_u64(bz, W[33], op_hi);
            }
            ulong imm = stage1[a + 2ul];
            if (imm != 0ul) {
                uint neg = (((flags >> 9) & 1ul) != 0ul) ? 1u : 0u;
                stage1_fds_madd_u64(bz, W[34u + neg], imm);
            }
            f3 = stage1_fds_reduce(bz);

            uint lo = 64u + 2u * (az_key & 127u);
            uint hi = 320u + 2u * (az_key >> 7u);
            f1 = solinas_add(W[lo], W[hi]);
            df = solinas_add(W[lo + 1u], W[hi + 1u]);
        }

        guards[cycle] = guard_key;
        ulong bz_off = 2ul * (ulong)params.cycles + 2ul * cycle;
        tables[bz_off] = f2;
        tables[bz_off + 1ul] = f3;

        SolinasFp128 w = e_in[x_in];
        SolinasFp128 p_one = solinas_mul_wide(f1, f3);
        SolinasFp128 p_inf = solinas_mul_wide(df, solinas_sub(f3, f2));
        solinas_wide288_add(acc_one, solinas_product_wide(w, p_one));
        solinas_wide288_add(acc_inf, solinas_product_wide(w, p_inf));
    }

    SolinasFp128 sums[2] = { solinas_reduce_wide288(acc_one), solinas_reduce_wide288(acc_inf) };
    product_sequence_finish_lanes(
        sums, 2u, e_out[x_out], partials, shared, x_out, params.active_e_out,
        lane_in_simd, simdgroup, threads / 32u);
}

SOLINAS_INLINE SolinasFp128 stage1_rv64_eval_scaled_az(
    device const ushort* guards,
    device const SolinasFp128* table,
    SolinasFp128 suffix_val,
    uint prefix,
    uint t)
{
    if (t >= prefix) {
        return suffix_val;
    }
    uint k = (uint)guards[t];
    return solinas_add(table[k & 127u], table[128u + (k >> 7u)]);
}

SOLINAS_INLINE void stage1_rv64_r1_slot(
    device const ushort* guards,
    device const SolinasFp128* lookup,
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    uint cycles,
    uint source_elements,
    uint prefix,
    uint t,
    SolinasFp128 challenge,
    thread SolinasFp128& az,
    thread SolinasFp128& bz)
{
    az = stage1_rv64_eval_scaled_az(guards, lookup, lookup[256u], prefix, t);
    if (t < prefix) {
        ulong b_off = (ulong)source_elements + 2ul * (ulong)t;
        bz = stage2_lerp(tables[b_off], tables[b_off + 1ul], challenge);
    } else {
        bz = lookup[257u];
    }
    bound[(ulong)cycles + (ulong)t] = bz;
}

kernel void solinas_stage1_rv64_compact_bind_r1(
    device const SolinasFp128* tables [[buffer(0)]],
    device SolinasFp128* bound [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant ProductSequenceParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint cycles = params.source_elements / 2u;
    device const ushort* guards = (device const ushort*)(tables + (ulong)cycles);
    device const SolinasFp128* lookup = tables + (ulong)cycles + (ulong)(cycles / 8u);
    SolinasWide288 acc_one = solinas_wide288_zero();
    SolinasWide288 acc_inf = solinas_wide288_zero();
    for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
        uint cycle = 2u * (x_out * params.e_in_length + x_in);
        SolinasFp128 az0, az1, bz0, bz1;
        stage1_rv64_r1_slot(
            guards, lookup, tables, bound, cycles, params.source_elements, params.reserved,
            cycle, challenge, az0, bz0);
        stage1_rv64_r1_slot(
            guards, lookup, tables, bound, cycles, params.source_elements, params.reserved,
            cycle + 1u, challenge, az1, bz1);
        stage1_acc_outer_pair(acc_one, acc_inf, e_in[x_in], az0, az1, bz0, bz1);
    }
    stage1_finish_outer_pair(
        acc_one, acc_inf, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane, simdgroup, threads / 32u);
}

SOLINAS_INLINE void stage1_rv64_r2_slot(
    device const ushort* guards,
    device const SolinasFp128* lookup,
    device const SolinasFp128* tables_b,
    device SolinasFp128* tables_a,
    uint cycles,
    uint out_idx,
    uint prefix,
    uint t0,
    SolinasFp128 challenge,
    thread SolinasFp128& az,
    thread SolinasFp128& bz)
{
    SolinasFp128 a0 = stage1_rv64_eval_scaled_az(guards, lookup, lookup[256u], prefix, t0);
    SolinasFp128 a1 = stage1_rv64_eval_scaled_az(guards, lookup, lookup[256u], prefix, t0 + 1u);
    SolinasFp128 b0 = t0 < prefix ? tables_b[(ulong)cycles + (ulong)t0] : lookup[257u];
    SolinasFp128 b1 = (t0 + 1u) < prefix ? tables_b[(ulong)cycles + (ulong)(t0 + 1u)] : lookup[257u];
    az = stage2_lerp(a0, a1, challenge);
    bz = stage2_lerp(b0, b1, challenge);
    tables_a[(ulong)out_idx] = bz;
}

kernel void solinas_stage1_rv64_compact_bind_r2(
    device const SolinasFp128* tables_b [[buffer(0)]],
    device SolinasFp128* tables_a [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant ProductSequenceParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint cycles = params.source_elements;
    uint bound_elements = cycles / 2u;
    device const ushort* guards = (device const ushort*)(tables_a + (ulong)cycles);
    device const SolinasFp128* lookup = tables_a + (ulong)cycles + (ulong)(cycles / 8u);
    SolinasWide288 acc_one = solinas_wide288_zero();
    SolinasWide288 acc_inf = solinas_wide288_zero();
    for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
        uint pair = x_out * params.e_in_length + x_in;
        uint base = 4u * pair;
        SolinasFp128 az0, az1, bz0, bz1;
        stage1_rv64_r2_slot(
            guards, lookup, tables_b, tables_a, cycles, bound_elements + 2u * pair,
            params.reserved, base, challenge, az0, bz0);
        stage1_rv64_r2_slot(
            guards, lookup, tables_b, tables_a, cycles, bound_elements + 2u * pair + 1u,
            params.reserved, base + 2u, challenge, az1, bz1);
        stage1_acc_outer_pair(acc_one, acc_inf, e_in[x_in], az0, az1, bz0, bz1);
    }
    stage1_finish_outer_pair(
        acc_one, acc_inf, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane, simdgroup, threads / 32u);
}

SOLINAS_INLINE void stage1_rv64_r3_slot(
    device const ushort* guards,
    device const SolinasFp128* lookup,
    device const SolinasFp128* tables_a,
    device SolinasFp128* tables_b,
    ulong source_elements,
    ulong bound_elements,
    ulong out_idx,
    uint prefix,
    uint bz_prefix,
    uint gbase,
    uint ubase,
    SolinasFp128 challenge,
    thread SolinasFp128& az,
    thread SolinasFp128& bz)
{
    SolinasFp128 v0 = stage1_rv64_eval_scaled_az(guards, lookup + 258u, lookup[1282u], prefix, gbase);
    SolinasFp128 v1 = stage1_rv64_eval_scaled_az(guards, lookup + 514u, lookup[1283u], prefix, gbase + 1u);
    SolinasFp128 v2 = stage1_rv64_eval_scaled_az(guards, lookup + 770u, lookup[1284u], prefix, gbase + 2u);
    SolinasFp128 v3 = stage1_rv64_eval_scaled_az(guards, lookup + 1026u, lookup[1285u], prefix, gbase + 3u);
    az = solinas_add(solinas_add(v0, v1), solinas_add(v2, v3));
    SolinasFp128 suffix_bz = lookup[257u];
    SolinasFp128 b0 = ubase < bz_prefix ? tables_a[source_elements + (ulong)ubase] : suffix_bz;
    SolinasFp128 b1 = (ubase + 1u) < bz_prefix ? tables_a[source_elements + (ulong)(ubase + 1u)] : suffix_bz;
    bz = stage2_lerp(b0, b1, challenge);
    tables_b[out_idx] = az;
    tables_b[bound_elements + out_idx] = bz;
}

// Round-3 bind: 4 host-prescaled 256-entry lookups at `lookup + 258` -> dense N/4 `tables_b`.
kernel void solinas_stage1_rv64_compact_bind_r3(
    device const SolinasFp128* tables_a [[buffer(0)]],
    device SolinasFp128* tables_b [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant ProductSequenceParams& params [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    ulong source_elements = (ulong)params.source_elements;
    ulong bound_elements = source_elements / 2ul;
    ulong cycles = 2ul * source_elements;
    device const ushort* guards = (device const ushort*)(tables_a + cycles);
    device const SolinasFp128* lookup = tables_a + cycles + (cycles / 8ul);
    uint bz_prefix = (params.reserved >> 1u) + (params.reserved & 1u);
    SolinasWide288 acc_one = solinas_wide288_zero();
    SolinasWide288 acc_inf = solinas_wide288_zero();
    for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
        uint pair = x_out * params.e_in_length + x_in;
        SolinasFp128 az0, az1, bz0, bz1;
        stage1_rv64_r3_slot(
            guards, lookup, tables_a, tables_b, source_elements, bound_elements,
            2ul * (ulong)pair, params.reserved, bz_prefix, 8u * pair, 4u * pair,
            challenge, az0, bz0);
        stage1_rv64_r3_slot(
            guards, lookup, tables_a, tables_b, source_elements, bound_elements,
            2ul * (ulong)pair + 1ul, params.reserved, bz_prefix, 8u * pair + 4u, 4u * pair + 2u,
            challenge, az1, bz1);
        stage1_acc_outer_pair(acc_one, acc_inf, e_in[x_in], az0, az1, bz0, bz1);
    }
    stage1_finish_outer_pair(
        acc_one, acc_inf, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane, simdgroup, threads / 32u);
}

struct Stage1FusedSumParams {
    uint first_block;
    uint num_blocks;
    uint e_low_len;
    uint bool_lanes;
    uint total_lanes;
};

constant uint STAGE1_FUSED_WORD_LANES[20] = {
    0u,  12u, 1u,  2u,  17u,
    16u, 13u, 18u, 5u,  6u,
    7u,  8u,  9u,  10u, 11u,
    3u,  15u, 4u,  14u, 99u
};

// Fused Stage-1 opening sums: 19 word lanes + up to 20 bool lanes (256 threads = 4 roles x 2 simdgroups).
kernel void solinas_stage1_input_sums_fused(
    device const ulong* stage1 [[buffer(0)]],
    device const ulong* stage2 [[buffer(1)]],
    device const SolinasFp128* e_low [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant Stage1FusedSumParams& params [[buffer(4)]],
    uint block_rel [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    if (block_rel >= params.num_blocks) {
        return;
    }
    threadgroup SolinasFp128 red[4 * 10 * 2];
    uint role = simdgroup >> 1u;
    uint half_id = simdgroup & 1u;
    uint block_idx = params.first_block + block_rel;
    ulong block_base = (ulong)block_idx * (ulong)params.e_low_len;

    Stage2Sum224 w0 = stage2_sum224_zero();
    Stage2Sum224 w1 = stage2_sum224_zero();
    Stage2Sum224 w2 = stage2_sum224_zero();
    Stage2Sum224 w3 = stage2_sum224_zero();
    Stage2Sum224 w4 = stage2_sum224_zero();
    SolinasSum160 b0 = solinas_sum160_zero();
    SolinasSum160 b1 = solinas_sum160_zero();
    SolinasSum160 b2 = solinas_sum160_zero();
    SolinasSum160 b3 = solinas_sum160_zero();
    SolinasSum160 b4 = solinas_sum160_zero();
    uint bool_base = 5u * role;

    for (uint row = half_id * 32u + lane_in_simd; row < params.e_low_len; row += 64u) {
        SolinasFp128 w = e_low[row];
        ulong cycle = block_base + (ulong)row;
        ulong a = cycle * (ulong)STAGE1_COLUMN_WORDS;
        ulong b = cycle * (ulong)STAGE2_COLUMN_WORDS;
        ulong flags = stage2[b + 5ul];
        ulong v0 = 0ul, v1 = 0ul, v2 = 0ul, v3 = 0ul, v4 = 0ul;
        uint neg_mask = 0u;
        if (role == 0u) {
            v0 = stage2[b];
            v1 = ((flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul) ? v0 : 0ul;
            v2 = stage2[b + 2ul];
            if (v2 != 0ul) {
                if ((flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul) {
                    neg_mask = 28u;
                }
                if (v0 != 0ul) {
                    v3 = v0 * v2;
                    v4 = mulhi(v0, v2);
                }
            }
        } else if (role == 1u) {
            v0 = stage2[b + 1ul];
            v1 = stage2[b + 3ul];
            v2 = stage2[b + 4ul];
            v3 = stage1[a + 2ul];
            if (((flags >> 9) & 1ul) != 0ul) {
                neg_mask = 8u;
            }
            v4 = stage1[a + 3ul];
        } else if (role == 2u) {
            v0 = stage1[a + 4ul];
            v1 = stage1[a + 5ul];
            v2 = stage1[a + 6ul];
            v3 = stage1[a + 7ul];
            v4 = stage1[a + 8ul];
        } else {
            ulong pcs = stage1[a];
            ulong upcs = stage1[a + 1ul];
            v0 = (ulong)(uint)pcs;
            v1 = (ulong)(uint)(pcs >> 32);
            v2 = (ulong)(uint)upcs;
            v3 = (ulong)(uint)(upcs >> 32);
        }
        SolinasFp128 nw = (neg_mask != 0u) ? solinas_sub(solinas_zero(), w) : w;
        stage2_sum224_madd_u64(w0, w, v0);
        stage2_sum224_madd_u64(w1, w, v1);
        stage2_sum224_madd_u64(w2, (neg_mask & 4u) != 0u ? nw : w, v2);
        stage2_sum224_madd_u64(w3, (neg_mask & 8u) != 0u ? nw : w, v3);
        stage2_sum224_madd_u64(w4, (neg_mask & 16u) != 0u ? nw : w, v4);

        ulong bools = ((flags >> 10) & 7ul) | ((flags >> 16) << 3);
        uint bits = (uint)((bools >> bool_base) & 31ul);
        if (bits != 0u) {
            if ((bits & 1u) != 0u) solinas_sum160_add(b0, w);
            if ((bits & 2u) != 0u) solinas_sum160_add(b1, w);
            if ((bits & 4u) != 0u) solinas_sum160_add(b2, w);
            if ((bits & 8u) != 0u) solinas_sum160_add(b3, w);
            if ((bits & 16u) != 0u) solinas_sum160_add(b4, w);
        }
    }

    uint rb = role * 20u + half_id;
    SolinasFp128 vals[10] = {
        stage2_reduce_sum224(w0),
        stage2_reduce_sum224(w1),
        stage2_reduce_sum224(w2),
        stage2_reduce_sum224(w3),
        stage2_reduce_sum224(w4),
        solinas_reduce_sum160(b0),
        solinas_reduce_sum160(b1),
        solinas_reduce_sum160(b2),
        solinas_reduce_sum160(b3),
        solinas_reduce_sum160(b4),
    };
    for (uint i = 0u; i < 10u; i++) {
        SolinasFp128 s = solinas_simd_sum_32(vals[i]);
        if (lane_in_simd == 0u) red[rb + 2u * i] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (half_id == 0u && lane_in_simd < 10u) {
        ulong out_base = (ulong)block_rel * (ulong)params.total_lanes;
        SolinasFp128 out_v = solinas_add(
            red[role * 20u + lane_in_simd * 2u],
            red[role * 20u + lane_in_simd * 2u + 1u]);
        if (lane_in_simd < 5u) {
            uint wl = STAGE1_FUSED_WORD_LANES[role * 5u + lane_in_simd];
            if (wl < STAGE1_WORD_LANES) {
                partials[out_base + (ulong)wl] = out_v;
            }
        } else {
            uint bl = bool_base + (lane_in_simd - 5u);
            if (bl < params.bool_lanes) {
                partials[out_base + (ulong)STAGE1_WORD_LANES + (ulong)bl] = out_v;
            }
        }
    }
}

#define STAGE2_UNISKIP_SUM_LANES 22u
#define STAGE2_OPENING_SUM_LANES 11u

struct Stage2UniskipSumParams {
    uint first_block;
    uint num_blocks;
    uint e_low_len;
};

struct Stage2OpeningSumParams {
    uint first_block;
    uint num_blocks;
    uint e_low_len;
    uint write_lookup_output_bit;
    uint virtual_instruction_bit;
};

#define STAGE2_SIMD_STORE_SHARED(lane_idx, var) \
    { \
        SolinasFp128 reduced = solinas_simd_sum_32(var); \
        if (lane_in_simd == 0u) { \
            shared[(lane_idx) * simdgroups + simdgroup] = reduced; \
        } \
    }

SOLINAS_INLINE void stage2_acc_rare_triple(
    bool cond,
    SolinasFp128 weight,
    SolinasFp128 weighted_left,
    SolinasFp128 weighted_output,
    threadgroup SolinasFp128* shared,
    uint base_lane,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    if (!simd_any(cond)) {
        return;
    }
    SolinasFp128 z = solinas_zero();
    SolinasFp128 t0 = solinas_simd_sum_32(cond ? weight : z);
    SolinasFp128 t1 = solinas_simd_sum_32(cond ? weighted_left : z);
    SolinasFp128 t2 = solinas_simd_sum_32(cond ? weighted_output : z);
    if (lane_in_simd == 0u) {
        shared[base_lane * simdgroups + simdgroup] =
            solinas_add(shared[base_lane * simdgroups + simdgroup], t0);
        shared[(base_lane + 1u) * simdgroups + simdgroup] =
            solinas_add(shared[(base_lane + 1u) * simdgroups + simdgroup], t1);
        shared[(base_lane + 2u) * simdgroups + simdgroup] =
            solinas_add(shared[(base_lane + 2u) * simdgroups + simdgroup], t2);
    }
}

SOLINAS_INLINE void stage2_finish_lane_partials(
    SolinasFp128 outer,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint block_rel,
    uint num_lanes,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        ulong out_base = (ulong)block_rel * (ulong)num_lanes;
        for (uint lane = 0u; lane < num_lanes; lane++) {
            SolinasFp128 sum = lane_in_simd < simdgroups
                ? shared[lane * simdgroups + lane_in_simd]
                : solinas_zero();
            sum = solinas_simd_sum_32(sum);
            if (lane_in_simd == 0u) {
                partials[out_base + lane] = solinas_mul_wide(outer, sum);
            }
        }
    }
}

// Stage-2 product uni-skip sums (22 lanes): 0 left_input, 1 lookup_output,
// 2 right_input, 3..4 left*right (lo,hi), 5..6 output*right (lo,hi),
// 7..9 branch, 10..12 noop_up, 13..15 noop_dn, 16..18 branch&up, 19..21 branch&dn.
kernel void solinas_stage2_uniskip_sums(
    device const ulong* stage2 [[buffer(0)]],
    device const SolinasFp128* e_high [[buffer(1)]],
    device const SolinasFp128* e_low [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant Stage2UniskipSumParams& params [[buffer(4)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint block_rel [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (block_rel >= params.num_blocks) {
        return;
    }
    uint block_idx = params.first_block + block_rel;
    ulong block_base = (ulong)block_idx * (ulong)params.e_low_len;
    uint simdgroups = threads / 32u;

    if (lane_in_simd == 0u) {
        for (uint lane = 10u; lane < STAGE2_UNISKIP_SUM_LANES; lane++) {
            shared[lane * simdgroups + simdgroup] = solinas_zero();
        }
    }

    SolinasSum160 s0 = solinas_sum160_zero();
    SolinasSum160 s1 = solinas_sum160_zero();
    Stage2Sum224 s2 = stage2_sum224_zero();
    Stage2Sum224 s3 = stage2_sum224_zero();
    Stage2Sum224 s4 = stage2_sum224_zero();
    Stage2Sum224 s5 = stage2_sum224_zero();
    Stage2Sum224 s6 = stage2_sum224_zero();
    SolinasSum160 s7 = solinas_sum160_zero();
    SolinasSum160 s8 = solinas_sum160_zero();
    SolinasSum160 s9 = solinas_sum160_zero();

    uint num_iters = (params.e_low_len + threads - 1u) / threads;
    for (uint iter = 0u; iter < num_iters; iter++) {
        uint low = iter * threads + tid;
        SolinasFp128 weight = solinas_zero();
        SolinasFp128 weighted_left = solinas_zero();
        SolinasFp128 weighted_output = solinas_zero();
        ulong flags = 0ul;
        bool branch = false;

        if (low < params.e_low_len) {
            ulong base = (block_base + (ulong)low) * (ulong)STAGE2_COLUMN_WORDS;
            weight = e_low[low];
            flags = stage2[base + 5ul];
            ulong left_input = stage2[base];
            ulong lookup_output = stage2[base + 1ul];
            ulong right_input = stage2[base + 2ul];

            if (left_input != 0ul) {
                weighted_left = solinas_half_width_mul_u64(weight, left_input);
                solinas_sum160_add(s0, weighted_left);
            }
            if (lookup_output != 0ul) {
                weighted_output = solinas_half_width_mul_u64(weight, lookup_output);
                solinas_sum160_add(s1, weighted_output);
            }
            if (right_input != 0ul) {
                SolinasFp128 w_signed = (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul
                    ? solinas_sub(solinas_zero(), weight)
                    : weight;
                stage2_sum224_add_u192(s2, solinas_half_width_product_u64(w_signed, right_input));
                if (left_input != 0ul) {
                    stage2_sum224_madd_u64(s3, w_signed, left_input * right_input);
                    stage2_sum224_madd_u64(s4, w_signed, mulhi(left_input, right_input));
                }
                if (lookup_output != 0ul) {
                    stage2_sum224_madd_u64(s5, w_signed, lookup_output * right_input);
                    stage2_sum224_madd_u64(s6, w_signed, mulhi(lookup_output, right_input));
                }
            }
            branch = (flags & STAGE2_BRANCH) != 0ul;
            if (branch) {
                solinas_sum160_add(s7, weight);
                solinas_sum160_add(s8, weighted_left);
                solinas_sum160_add(s9, weighted_output);
            }
        }

        ulong rare_flags = flags & (STAGE2_NOOP_STEP_UP | STAGE2_NOOP_STEP_DOWN);
        if (simd_any(rare_flags != 0ul)) {
            bool is_up = (rare_flags & STAGE2_NOOP_STEP_UP) != 0ul;
            bool is_dn = (rare_flags & STAGE2_NOOP_STEP_DOWN) != 0ul;
            stage2_acc_rare_triple(
                is_up, weight, weighted_left, weighted_output, shared, 10u, lane_in_simd, simdgroup, simdgroups);
            stage2_acc_rare_triple(
                is_up && branch, weight, weighted_left, weighted_output, shared, 16u, lane_in_simd, simdgroup, simdgroups);
            stage2_acc_rare_triple(
                is_dn, weight, weighted_left, weighted_output, shared, 13u, lane_in_simd, simdgroup, simdgroups);
            stage2_acc_rare_triple(
                is_dn && branch, weight, weighted_left, weighted_output, shared, 19u, lane_in_simd, simdgroup, simdgroups);
        }
    }

    STAGE2_SIMD_STORE_SHARED(0u, solinas_reduce_sum160(s0))
    STAGE2_SIMD_STORE_SHARED(1u, solinas_reduce_sum160(s1))
    STAGE2_SIMD_STORE_SHARED(2u, stage2_reduce_sum224(s2))
    STAGE2_SIMD_STORE_SHARED(3u, stage2_reduce_sum224(s3))
    STAGE2_SIMD_STORE_SHARED(4u, stage2_reduce_sum224(s4))
    STAGE2_SIMD_STORE_SHARED(5u, stage2_reduce_sum224(s5))
    STAGE2_SIMD_STORE_SHARED(6u, stage2_reduce_sum224(s6))
    STAGE2_SIMD_STORE_SHARED(7u, solinas_reduce_sum160(s7))
    STAGE2_SIMD_STORE_SHARED(8u, solinas_reduce_sum160(s8))
    STAGE2_SIMD_STORE_SHARED(9u, solinas_reduce_sum160(s9))
    stage2_finish_lane_partials(
        e_high[block_idx], partials, shared, block_rel, STAGE2_UNISKIP_SUM_LANES,
        lane_in_simd, simdgroup, simdgroups);
}

// Stage-2 opening-value sums (11 lanes): 0 left_input, 1 lookup_output,
// 2 left_operand, 3 right_input, 4 operand_low, 5 operand_high,
// 6 branch, 7 is_noop, 8 next_is_noop, 9 write_lookup_to_rd, 10 virtual_instr.
kernel void solinas_stage2_opening_sums(
    device const ulong* stage2 [[buffer(0)]],
    device const SolinasFp128* e_high [[buffer(1)]],
    device const SolinasFp128* e_low [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant Stage2OpeningSumParams& params [[buffer(4)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint block_rel [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (block_rel >= params.num_blocks) {
        return;
    }
    uint block_idx = params.first_block + block_rel;
    ulong block_base = (ulong)block_idx * (ulong)params.e_low_len;

    Stage2Sum224 s0 = stage2_sum224_zero();
    Stage2Sum224 s1 = stage2_sum224_zero();
    Stage2Sum224 s2 = stage2_sum224_zero();
    Stage2Sum224 s3 = stage2_sum224_zero();
    Stage2Sum224 s4 = stage2_sum224_zero();
    Stage2Sum224 s5 = stage2_sum224_zero();
    SolinasSum160 s6 = solinas_sum160_zero();
    SolinasSum160 s7 = solinas_sum160_zero();
    SolinasSum160 s8 = solinas_sum160_zero();
    SolinasSum160 s9 = solinas_sum160_zero();
    SolinasSum160 s10 = solinas_sum160_zero();

    for (uint low = tid; low < params.e_low_len; low += threads) {
        ulong base = (block_base + (ulong)low) * (ulong)STAGE2_COLUMN_WORDS;
        SolinasFp128 weight = e_low[low];
        ulong flags = stage2[base + 5ul];
        ulong left_input = stage2[base];
        ulong lookup_output = stage2[base + 1ul];
        ulong right_input = stage2[base + 2ul];
        ulong operand_low = stage2[base + 3ul];
        ulong operand_high = stage2[base + 4ul];

        if (left_input != 0ul) {
            SolinasHalfWidthWide192 wl = solinas_half_width_product_u64(weight, left_input);
            stage2_sum224_add_u192(s0, wl);
            if ((flags & STAGE2_LEFT_OPERAND_IS_INPUT) != 0ul) {
                stage2_sum224_add_u192(s2, wl);
            }
        }
        stage2_sum224_madd_u64(s1, weight, lookup_output);
        if (right_input != 0ul) {
            SolinasFp128 w_signed = (flags & STAGE2_RIGHT_INPUT_NEGATIVE) != 0ul
                ? solinas_sub(solinas_zero(), weight)
                : weight;
            stage2_sum224_add_u192(s3, solinas_half_width_product_u64(w_signed, right_input));
        }
        stage2_sum224_madd_u64(s4, weight, operand_low);
        stage2_sum224_madd_u64(s5, weight, operand_high);
        if ((flags & STAGE2_BRANCH) != 0ul) solinas_sum160_add(s6, weight);
        if ((flags & STAGE2_IS_NOOP) != 0ul) solinas_sum160_add(s7, weight);
        if ((flags & STAGE2_NEXT_IS_NOOP) != 0ul) solinas_sum160_add(s8, weight);
        if (((flags >> params.write_lookup_output_bit) & 1ul) != 0ul) solinas_sum160_add(s9, weight);
        if (((flags >> params.virtual_instruction_bit) & 1ul) != 0ul) solinas_sum160_add(s10, weight);
    }

    uint simdgroups = threads / 32u;
    STAGE2_SIMD_STORE_SHARED(0u, stage2_reduce_sum224(s0))
    STAGE2_SIMD_STORE_SHARED(1u, stage2_reduce_sum224(s1))
    STAGE2_SIMD_STORE_SHARED(2u, stage2_reduce_sum224(s2))
    STAGE2_SIMD_STORE_SHARED(3u, stage2_reduce_sum224(s3))
    STAGE2_SIMD_STORE_SHARED(4u, stage2_reduce_sum224(s4))
    STAGE2_SIMD_STORE_SHARED(5u, stage2_reduce_sum224(s5))
    STAGE2_SIMD_STORE_SHARED(6u, solinas_reduce_sum160(s6))
    STAGE2_SIMD_STORE_SHARED(7u, solinas_reduce_sum160(s7))
    STAGE2_SIMD_STORE_SHARED(8u, solinas_reduce_sum160(s8))
    STAGE2_SIMD_STORE_SHARED(9u, solinas_reduce_sum160(s9))
    STAGE2_SIMD_STORE_SHARED(10u, solinas_reduce_sum160(s10))
    stage2_finish_lane_partials(
        e_high[block_idx], partials, shared, block_rel, STAGE2_OPENING_SUM_LANES,
        lane_in_simd, simdgroup, simdgroups);
}

#undef STAGE2_SIMD_STORE_SHARED
#endif
