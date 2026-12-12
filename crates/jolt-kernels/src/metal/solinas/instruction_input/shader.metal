#define INSTRUCTION_INPUT_COEFFICIENTS 2u

struct InstructionInputParams {
    uint source_elements;
    uint e_in_length;
    uint e_out_length;
    uint active_pairs;
};

// Host trace rows read in place (8 x u64 per row, jolt_riscv::TraceRowDeviceLayout);
// rows from `physical_rows` on decode `padding`.
struct InstructionInputSource {
    uint reserved0;
    uint physical_rows;
    uint load_bit;
    uint store_bit;
    uint imm_negative_bit;
    uint flag_bits[5];
    uint reserved[2];
    ulong padding[8];
};

// Precomputed tensor weights for up to 3 bound native coordinates (M <= 8 rows
// per bound entry), their additive inverses mod p for signed immediates, and
// 4-bit subset-sum lookup tables for the binary flag columns.
struct InstructionInputNativeWeights {
    SolinasFp128 w[8];
    SolinasFp128 w_neg[8];
    SolinasFp128 flag_lut_lo[16];
    SolinasFp128 flag_lut_hi[16];
};

struct DecodedInstructionInputRow {
    ulong rs1;
    ulong pc;
    ulong rs2;
    ulong imm_abs;
    ulong rd;
    uint flags;
};

struct InstructionInputSigned96 {
    uint lo;
    uint mid;
    int hi;
};

struct InstructionInputWide224 {
    uint limb[7];
};

SOLINAS_INLINE DecodedInstructionInputRow instruction_input_load_row(
    device const ulong* rows,
    constant InstructionInputSource& source,
    uint index)
{
    ulong w0, w1, w3, w4, w5, meta, control;
    if (index < source.physical_rows) {
        // TracePlane buffers are page-aligned with 64-byte (8 x u64) rows.
        device const ulong4* vec_rows = (device const ulong4*)rows;
        ulong vec_base = 2ul * (ulong)index;
        ulong4 lo = vec_rows[vec_base];
        ulong4 hi = vec_rows[vec_base + 1ul];
        w0 = lo.x;
        w1 = lo.y;
        w3 = lo.w;
        w4 = hi.x;
        w5 = hi.y;
        meta = hi.z;
        control = hi.w;
    } else {
        w0 = source.padding[0];
        w1 = source.padding[1];
        w3 = source.padding[3];
        w4 = source.padding[4];
        w5 = source.padding[5];
        meta = source.padding[6];
        control = source.padding[7];
    }
    DecodedInstructionInputRow row;
    row.rs1 = w0;
    row.pc = w4;
    row.rs2 = ((meta >> source.load_bit) & 1ul) != 0ul ? 0ul : w1;
    row.imm_abs = w5;
    row.rd = ((meta >> source.store_bit) & 1ul) != 0ul ? 0ul : w3;
    uint f = (uint)((meta >> source.flag_bits[0]) & 1ul)
        | ((uint)((meta >> source.flag_bits[1]) & 1ul) << 1u)
        | ((uint)((meta >> source.flag_bits[2]) & 1ul) << 2u)
        | ((uint)((meta >> source.flag_bits[3]) & 1ul) << 3u)
        | ((uint)((meta >> source.flag_bits[4]) & 1ul) << 4u);
    uint imm_neg = (uint)((control >> source.imm_negative_bit) & 1ul);
    row.flags = f | (imm_neg << 5u);
    return row;
}

SOLINAS_INLINE InstructionInputSigned96 instruction_input_s96_zero() {
    InstructionInputSigned96 acc;
    acc.lo = 0u;
    acc.mid = 0u;
    acc.hi = 0;
    return acc;
}

SOLINAS_INLINE void instruction_input_s96_add_signed(
    thread InstructionInputSigned96& acc,
    ulong v,
    bool neg)
{
    if (neg) {
        ulong lo = (ulong)acc.lo - (ulong)(uint)v;
        acc.lo = (uint)lo;
        ulong mid = (ulong)acc.mid - (ulong)(uint)(v >> 32) - ((lo >> 63) & 1ul);
        acc.mid = (uint)mid;
        acc.hi -= (int)((mid >> 63) & 1ul);
    } else {
        ulong lo = (ulong)acc.lo + (ulong)(uint)v;
        acc.lo = (uint)lo;
        ulong mid = (ulong)acc.mid + (ulong)(uint)(v >> 32) + (lo >> 32);
        acc.mid = (uint)mid;
        acc.hi += (int)(mid >> 32);
    }
}

SOLINAS_INLINE InstructionInputWide224 instruction_input_u224_zero() {
    InstructionInputWide224 acc;
    for (uint i = 0; i < 7u; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

template <uint SHIFT>
SOLINAS_INLINE void instruction_input_u224_mac32(
    thread InstructionInputWide224& acc,
    SolinasFp128 w,
    uint factor)
{
    ulong carry = 0ul;
    for (uint i = 0; i < 4u; i++) {
        ulong word = (ulong)w.limb[i] * (ulong)factor + (ulong)acc.limb[i + SHIFT] + carry;
        acc.limb[i + SHIFT] = (uint)word;
        carry = word >> 32;
    }
    for (uint i = SHIFT + 4u; i < 7u; i++) {
        ulong tail = (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)tail;
        carry = tail >> 32;
    }
}

SOLINAS_INLINE void instruction_input_u224_mac(
    thread InstructionInputWide224& acc,
    SolinasFp128 w,
    ulong v)
{
    if (v == 0ul) {
        return;
    }
    instruction_input_u224_mac32<0u>(acc, w, (uint)v);
    uint v_hi = (uint)(v >> 32);
    if (v_hi != 0u) {
        instruction_input_u224_mac32<1u>(acc, w, v_hi);
    }
}

// Reduces any 224-bit unsigned integer < 2^224 mod (2^128 - SOLINAS_OFFSET).
// Native accumulators stay below 2^224: at most 2^30 row pairs (u32 power-of-two rows), each adding < 3 * 2^192.
// Since acc[4..7] * SOLINAS_OFFSET < 2^96 * 2^31 = 2^127, first_fold_carry <= 1;
// when it is 1, folded < 2^127, so the second fold cannot carry out of limb[3].
SOLINAS_INLINE SolinasFp128 instruction_input_reduce_u224(InstructionInputWide224 acc) {
    SolinasFp128 folded;
    ulong carry = 0ul;
    for (uint i = 0; i < 3u; i++) {
        ulong word = (ulong)acc.limb[i + 4u] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[i] + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }
    ulong word = (ulong)acc.limb[3] + carry;
    folded.limb[3] = (uint)word;
    carry = (word >> 32) * (ulong)SOLINAS_OFFSET;
    for (uint i = 0; i < 4u; i++) {
        ulong sum = (ulong)folded.limb[i] + carry;
        folded.limb[i] = (uint)sum;
        carry = sum >> 32;
    }
    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(corrected.carry != 0u, corrected.value, folded);
}

SOLINAS_INLINE void instruction_input_u224_mac_s96(
    thread InstructionInputWide224& acc,
    SolinasFp128 w_pos,
    SolinasFp128 w_neg,
    InstructionInputSigned96 s)
{
    if (s.lo == 0u && s.mid == 0u && s.hi == 0) {
        return;
    }
    bool neg = s.hi < 0;
    uint lo = s.lo;
    uint mid = s.mid;
    uint hi = (uint)s.hi;
    if (neg) {
        ulong w0 = (ulong)(~lo) + 1ul;
        lo = (uint)w0;
        ulong w1 = (ulong)(~mid) + (w0 >> 32);
        mid = (uint)w1;
        hi = (~hi) + (uint)(w1 >> 32);
    }
    SolinasFp128 w = neg ? w_neg : w_pos;
    instruction_input_u224_mac(acc, w, ((ulong)mid << 32) | (ulong)lo);
    if (hi != 0u) {
        instruction_input_u224_mac32<2u>(acc, w, hi);
    }
}

SOLINAS_INLINE void instruction_input_eval_native_point_4(
    device const ulong* rows,
    constant InstructionInputSource& source,
    constant InstructionInputNativeWeights& weights,
    uint base_row,
    thread SolinasFp128* b_out,
    thread uint* mask_out)
{
    InstructionInputWide224 acc[5];
    for (uint t = 0; t < 5u; t++) {
        acc[t] = instruction_input_u224_zero();
        mask_out[t] = 0u;
    }
    for (uint m = 0; m < 4u; m++) {
        DecodedInstructionInputRow r = instruction_input_load_row(rows, source, base_row + m);
        SolinasFp128 w = weights.w[m];
        uint f = r.flags;
        uint bit = 1u << m;
        for (uint t = 0u; t < 5u; t++) {
            if (((f >> t) & 1u) != 0u) {
                mask_out[t] |= bit;
            }
        }
        instruction_input_u224_mac(acc[0], w, r.rs1);
        instruction_input_u224_mac(acc[1], w, r.pc);
        instruction_input_u224_mac(acc[2], w, r.rs2);
        SolinasFp128 w_imm = (f & 32u) != 0u ? weights.w_neg[m] : w;
        instruction_input_u224_mac(acc[3], w_imm, r.imm_abs);
        instruction_input_u224_mac(acc[4], w, r.rd);
    }
    for (uint t = 0; t < 5u; t++) {
        b_out[t] = instruction_input_reduce_u224(acc[t]);
    }
}

SOLINAS_INLINE SolinasFp128 instruction_input_bind(
    SolinasFp128 low,
    SolinasFp128 high,
    SolinasFp128 challenge)
{
    return solinas_add(low, solinas_mul_wide(challenge, solinas_sub(high, low)));
}

SOLINAS_INLINE void instruction_input_accum_factor_pair(
    bool first,
    SolinasFp128 a_at_0,
    SolinasFp128 a_at_1,
    SolinasFp128 b_at_0,
    SolinasFp128 b_at_1,
    thread SolinasFp128* relation)
{
    SolinasFp128 p0 = solinas_mul_wide(a_at_0, b_at_0);
    SolinasFp128 p1 = solinas_mul_wide(solinas_sub(a_at_1, a_at_0), solinas_sub(b_at_1, b_at_0));
    relation[0] = first ? p0 : solinas_add(relation[0], p0);
    relation[1] = first ? p1 : solinas_add(relation[1], p1);
}

SOLINAS_INLINE SolinasFp128 instruction_input_masked_product(
    uint mask,
    uint all_ones,
    SolinasFp128 a,
    SolinasFp128 b)
{
    if (mask == 0u) {
        return solinas_zero();
    }
    if (mask == all_ones) {
        return b;
    }
    return solinas_mul_wide(a, b);
}

SOLINAS_INLINE SolinasFp128 instruction_input_masked_step_product(
    uint mask0,
    uint mask1,
    uint all_ones,
    SolinasFp128 a0,
    SolinasFp128 a1,
    SolinasFp128 b0,
    SolinasFp128 b1)
{
    if (mask0 == mask1) {
        return solinas_zero();
    }
    SolinasFp128 db = solinas_sub(b1, b0);
    if (mask0 == 0u && mask1 == all_ones) {
        return db;
    }
    if (mask0 == all_ones && mask1 == 0u) {
        return solinas_sub(solinas_zero(), db);
    }
    return solinas_mul_wide(solinas_sub(a1, a0), db);
}

SOLINAS_INLINE void instruction_input_bind_store_pair(
    device const SolinasFp128* src_vals,
    device SolinasFp128* dst_vals,
    ulong col_src,
    ulong col_dst,
    SolinasFp128 challenge,
    thread SolinasFp128& out0,
    thread SolinasFp128& out1)
{
    out0 = instruction_input_bind(src_vals[col_src], src_vals[col_src + 1ul], challenge);
    out1 = instruction_input_bind(src_vals[col_src + 2ul], src_vals[col_src + 3ul], challenge);
    dst_vals[col_dst] = out0;
    dst_vals[col_dst + 1ul] = out1;
}

SOLINAS_INLINE void instruction_input_accum_factor_pair_masked(
    bool first,
    uint mask0,
    uint mask1,
    uint all_ones,
    SolinasFp128 a_at_0,
    SolinasFp128 a_at_1,
    SolinasFp128 b_at_0,
    SolinasFp128 b_at_1,
    thread SolinasFp128* relation)
{
    if (first) {
        relation[0] = instruction_input_masked_product(mask0, all_ones, a_at_0, b_at_0);
        relation[1] = instruction_input_masked_step_product(
            mask0, mask1, all_ones, a_at_0, a_at_1, b_at_0, b_at_1);
        return;
    }
    if (mask0 != 0u) {
        relation[0] = solinas_add(
            relation[0],
            instruction_input_masked_product(mask0, all_ones, a_at_0, b_at_0));
    }
    if (mask0 != mask1) {
        relation[1] = solinas_add(
            relation[1],
            instruction_input_masked_step_product(
                mask0, mask1, all_ones, a_at_0, a_at_1, b_at_0, b_at_1));
    }
}

SOLINAS_INLINE void instruction_input_accumulate_relation(
    thread const SolinasFp128* left,
    thread const SolinasFp128* right,
    SolinasFp128 gamma,
    SolinasFp128 weight,
    thread SolinasFp128* lanes)
{
    for (uint descriptor = 0u; descriptor < INSTRUCTION_INPUT_COEFFICIENTS; descriptor++) {
        SolinasFp128 q = solinas_add(
            right[descriptor],
            solinas_mul_wide(gamma, left[descriptor]));
        lanes[descriptor] = solinas_add(
            lanes[descriptor],
            solinas_mul_wide(weight, q));
    }
}

template <bool SCALE_OUTER = true>
SOLINAS_INLINE void instruction_input_finish_block(
    thread SolinasFp128* lanes,
    SolinasFp128 outer_weight,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint block_index,
    uint block_stride,
    uint lane_in_simd,
    uint simdgroup,
    uint simdgroups)
{
    for (uint descriptor = 0u; descriptor < INSTRUCTION_INPUT_COEFFICIENTS; descriptor++) {
        SolinasFp128 sum = solinas_simd_sum_32(lanes[descriptor]);
        if (lane_in_simd == 0u) {
            shared[descriptor * simdgroups + simdgroup] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u) {
        for (uint descriptor = 0u; descriptor < INSTRUCTION_INPUT_COEFFICIENTS; descriptor++) {
            SolinasFp128 sum = lane_in_simd < simdgroups
                ? shared[descriptor * simdgroups + lane_in_simd]
                : solinas_zero();
            sum = solinas_simd_sum_32(sum);
            if (lane_in_simd == 0u) {
                partials[(ulong)descriptor * (ulong)block_stride + (ulong)block_index] =
                    SCALE_OUTER ? solinas_mul_wide(outer_weight, sum) : sum;
            }
        }
    }
}

// Precomputed 4-bit subset-sum lookup tables for 16-bit packed flag masks
// (4 bound native coordinates): flag(m) = sum_{g=0..3} lut[g][(m >> 4g) & 15].
struct InstructionInputPacked16Luts {
    SolinasFp128 lut[4][16];
};

SOLINAS_INLINE SolinasFp128 instruction_input_one() {
    SolinasFp128 result = { uint4(1u, 0u, 0u, 0u) };
    return result;
}

SOLINAS_INLINE SolinasFp128 instruction_input_shuffle_xor_fp128(SolinasFp128 v, ushort mask) {
    SolinasFp128 result;
    result.limb.x = simd_shuffle_xor(v.limb.x, mask);
    result.limb.y = simd_shuffle_xor(v.limb.y, mask);
    result.limb.z = simd_shuffle_xor(v.limb.z, mask);
    result.limb.w = simd_shuffle_xor(v.limb.w, mask);
    return result;
}

SOLINAS_INLINE SolinasFp128 instruction_input_packed16_flag_fast(
    constant InstructionInputPacked16Luts& luts,
    uint mask16)
{
    if (mask16 == 0u) {
        return solinas_zero();
    }
    if (mask16 == 0xffffu) {
        return instruction_input_one();
    }
    SolinasFp128 lo = solinas_add(
        luts.lut[0][mask16 & 15u],
        luts.lut[1][(mask16 >> 4u) & 15u]);
    SolinasFp128 hi = solinas_add(
        luts.lut[2][(mask16 >> 8u) & 15u],
        luts.lut[3][(mask16 >> 12u) & 15u]);
    return solinas_add(lo, hi);
}

SOLINAS_INLINE SolinasFp128 instruction_input_packed8_flag_fast(
    constant InstructionInputNativeWeights& weights,
    uint mask8)
{
    if (mask8 == 0u) {
        return solinas_zero();
    }
    if (mask8 == 0xffu) {
        return instruction_input_one();
    }
    return solinas_add(
        weights.flag_lut_lo[mask8 & 15u],
        weights.flag_lut_hi[mask8 >> 4u]);
}

struct InstructionInputBilinearCoopWeights {
    SolinasFp128 q0_r[2][4];
    SolinasFp128 q0_r_neg[2][4];
    SolinasFp128 q0_l[2][4];
    SolinasFp128 q2_r[2][9];
    SolinasFp128 q2_l[2][9];
};

SOLINAS_INLINE uint instruction_input_q2_diff_idx(
    uint f0,
    uint f1,
    uint f2,
    uint f3,
    uint shift,
    bool flip)
{
    uint idx = (1u + ((f2 >> shift) & 1u) - ((f0 >> shift) & 1u)) * 3u
        + (1u + ((f3 >> shift) & 1u) - ((f1 >> shift) & 1u));
    return flip ? (8u - idx) : idx;
}

SOLINAS_INLINE void instruction_input_s96_accum_row(
    DecodedInstructionInputRow r,
    uint active,
    uint flags,
    bool invert_neg,
    SolinasFp128 w,
    SolinasFp128 w_neg,
    thread InstructionInputWide224& acc_l,
    thread InstructionInputWide224& acc_r)
{
    InstructionInputSigned96 l = instruction_input_s96_zero();
    InstructionInputSigned96 ri = instruction_input_s96_zero();
    ulong vals[5] = { r.rs1, r.pc, r.rs2, r.imm_abs, r.rd };
    bool imm_neg = (flags & 32u) != 0u;
    for (uint t = 0u; t < 5u; t++) {
        if (((active >> t) & 1u) != 0u) {
            bool neg = invert_neg && ((flags >> t) & 1u) == 0u;
            if (t == 3u) {
                neg = neg != imm_neg;
            }
            instruction_input_s96_add_signed(t < 2u ? l : ri, vals[t], neg);
        }
    }
    instruction_input_u224_mac_s96(acc_l, w, w_neg, l);
    instruction_input_u224_mac_s96(acc_r, w, w_neg, ri);
}

kernel void solinas_instruction_input_native_message_q2(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant SolinasFp128& gamma [[buffer(4)]],
    constant InstructionInputParams& params [[buffer(5)]],
    constant InstructionInputSource& source [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    InstructionInputWide224 acc_l0 = instruction_input_u224_zero();
    InstructionInputWide224 acc_r0 = instruction_input_u224_zero();
    InstructionInputWide224 acc_l2 = instruction_input_u224_zero();
    InstructionInputWide224 acc_r2 = instruction_input_u224_zero();

    uint simd_tid = simdgroup * 32u + lane_in_simd;
    uint pair_lane = simd_tid >> 1u;
    uint half_lane = lane_in_simd & 1u;
    uint pair_stride = threads >> 1u;
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);

    for (uint x_in = pair_lane; x_in < inner_count; x_in += pair_stride) {
        uint pair = pair_start + x_in;
        DecodedInstructionInputRow r = instruction_input_load_row(rows, source, 2u * pair + half_lane);
        uint f = r.flags;
        uint f_peer = simd_shuffle_xor(f, (ushort)1u);
        SolinasFp128 w = e_in[x_in];
        SolinasFp128 w_neg = solinas_sub(solinas_zero(), w);

        if (half_lane == 0u && (f & 0x1fu) != 0u) {
            instruction_input_s96_accum_row(r, f, f, false, w, w_neg, acc_l0, acc_r0);
        }
        uint diff = (f ^ f_peer) & 0x1fu;
        if (diff != 0u) {
            instruction_input_s96_accum_row(r, diff, f, true, w, w_neg, acc_l2, acc_r2);
        }
    }

    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS];
    if (half_lane == 0u) {
        lanes[0] = solinas_add(
            instruction_input_reduce_u224(acc_r0),
            solinas_mul_wide(gamma, instruction_input_reduce_u224(acc_l0)));
    } else {
        lanes[0] = solinas_zero();
    }
    lanes[1] = solinas_add(
        instruction_input_reduce_u224(acc_r2),
        solinas_mul_wide(gamma, instruction_input_reduce_u224(acc_l2)));

    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_native_bound_message_2_q2(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant InstructionInputBilinearCoopWeights& cw [[buffer(4)]],
    constant InstructionInputParams& params [[buffer(5)]],
    constant InstructionInputSource& row_source [[buffer(6)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };

    uint simd_tid = simdgroup * 32u + lane_in_simd;
    uint pair_lane = simd_tid >> 2u;
    uint q = lane_in_simd & 3u;
    uint parity = q & 1u;
    bool flip_q = q < 2u;
    ushort quad_base = (ushort)(lane_in_simd & ~3u);
    uint pair_stride = threads >> 2u;
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);

    for (uint x_in = pair_lane; x_in < inner_count; x_in += pair_stride) {
        uint pair = pair_start + x_in;
        DecodedInstructionInputRow r = instruction_input_load_row(rows, row_source, 4u * pair + q);
        ulong vals[5] = { r.rs1, r.pc, r.rs2, r.imm_abs, r.rd };
        uint f = r.flags;
        uint f0 = simd_shuffle(f, quad_base);
        uint f1 = simd_shuffle(f, (ushort)(quad_base + 1u));
        uint f2 = simd_shuffle(f, (ushort)(quad_base + 2u));
        uint f3 = simd_shuffle(f, (ushort)(quad_base + 3u));
        SolinasFp128 weight = e_in[x_in];
        bool imm_neg = (f & 32u) != 0u;

        if (flip_q && ((f0 | f1) & 0x1fu) != 0u) {
            InstructionInputWide224 acc0 = instruction_input_u224_zero();
            for (uint t = 0u; t < 5u; t++) {
                uint idx = ((f0 >> t) & 1u) | (((f1 >> t) & 1u) << 1u);
                if (idx != 0u) {
                    SolinasFp128 wt = t < 2u
                        ? cw.q0_l[parity][idx]
                        : ((t == 3u && imm_neg) ? cw.q0_r_neg[parity][idx] : cw.q0_r[parity][idx]);
                    instruction_input_u224_mac(acc0, wt, vals[t]);
                }
            }
            lanes[0] = solinas_add(lanes[0], solinas_mul_wide(weight, instruction_input_reduce_u224(acc0)));
        }

        uint diff = ((f0 ^ f2) | (f1 ^ f3)) & 0x1fu;
        if (diff != 0u) {
            InstructionInputWide224 acc2 = instruction_input_u224_zero();
            for (uint t = 0u; t < 5u; t++) {
                if (((diff >> t) & 1u) != 0u) {
                    uint idx = instruction_input_q2_diff_idx(
                        f0, f1, f2, f3, t, t == 3u ? (flip_q != imm_neg) : flip_q);
                    instruction_input_u224_mac(
                        acc2, t < 2u ? cw.q2_l[parity][idx] : cw.q2_r[parity][idx], vals[t]);
                }
            }
            lanes[1] = solinas_add(lanes[1], solinas_mul_wide(weight, instruction_input_reduce_u224(acc2)));
        }
    }

    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_native_materialize_4_packed_q2(
    device const ulong* rows [[buffer(0)]],
    device SolinasFp128* dense_vals [[buffer(1)]],
    device uint* dense_flags [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant InstructionInputNativeWeights& weights [[buffer(6)]],
    constant SolinasFp128& gamma [[buffer(7)]],
    constant InstructionInputParams& params [[buffer(8)]],
    constant InstructionInputSource& row_source [[buffer(9)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 my_lane = solinas_zero();
    ulong bound_stride = (ulong)(params.source_elements / 4u);
    uint simd_tid = simdgroup * 32u + lane_in_simd;
    uint pair_lane = simd_tid >> 1u;
    uint half_lane = lane_in_simd & 1u;
    uint pair_stride = threads >> 1u;
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);
    for (uint x_in = pair_lane; x_in < inner_count; x_in += pair_stride) {
        uint pair = pair_start + x_in;
        uint base_row = 8u * pair + half_lane * 4u;
        SolinasFp128 b[5];
        uint m[5];
        instruction_input_eval_native_point_4(rows, row_source, weights, base_row, b, m);

        ulong dst = 2ul * (ulong)pair + (ulong)half_lane;
        for (uint t = 0u; t < 5u; t++) {
            dense_vals[(ulong)t * bound_stride + dst] = b[t];
        }
        dense_flags[dst] = m[0] | (m[1] << 4u) | (m[2] << 8u) | (m[3] << 12u) | (m[4] << 16u);

        SolinasFp128 left_acc = solinas_zero();
        SolinasFp128 right_acc = solinas_zero();
        for (uint t = 0u; t < 5u; t++) {
            uint mt = m[t];
            uint m_peer = simd_shuffle_xor(mt, (ushort)1u);
            uint active_t = mt | m_peer;
            SolinasFp128 a = active_t != 0u ? weights.flag_lut_lo[mt] : solinas_zero();
            SolinasFp128 a_peer = instruction_input_shuffle_xor_fp128(a, (ushort)1u);
            SolinasFp128 b_peer = instruction_input_shuffle_xor_fp128(b[t], (ushort)1u);
            if (active_t != 0u) {
                SolinasFp128 term = (half_lane == 0u)
                    ? instruction_input_masked_product(mt, 15u, a, b[t])
                    : instruction_input_masked_step_product(
                        mt, m_peer, 15u, a, a_peer, b[t], b_peer);
                if (t < 2u) {
                    left_acc = solinas_add(left_acc, term);
                } else {
                    right_acc = solinas_add(right_acc, term);
                }
            }
        }
        SolinasFp128 q = solinas_add(right_acc, solinas_mul_wide(gamma, left_acc));
        my_lane = solinas_add(my_lane, solinas_mul_wide(e_in[x_in], q));
    }
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS];
    lanes[0] = (half_lane == 0u) ? my_lane : solinas_zero();
    lanes[1] = (half_lane == 1u) ? my_lane : solinas_zero();
    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_packed4_to_packed8_q2(
    device const SolinasFp128* src_vals [[buffer(0)]],
    device const uint* src_flags [[buffer(1)]],
    device SolinasFp128* dst_vals [[buffer(2)]],
    device ulong* dst_flags [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant SolinasFp128& challenge [[buffer(7)]],
    constant SolinasFp128& gamma [[buffer(8)]],
    constant InstructionInputNativeWeights& weights [[buffer(9)]],
    constant InstructionInputParams& params [[buffer(10)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };
    ulong src_stride = (ulong)params.source_elements;
    ulong dst_stride = (ulong)(params.source_elements / 2u);
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);
    for (uint x_in = x_in_thread; x_in < inner_count; x_in += threads) {
        uint pair = pair_start + x_in;
        ulong src = 4ul * (ulong)pair;
        ulong dst = 2ul * (ulong)pair;
        uint f0 = src_flags[src];
        uint f1 = src_flags[src + 1ul];
        uint f2 = src_flags[src + 2ul];
        uint f3 = src_flags[src + 3ul];

        ulong out_f0 = 0ul;
        ulong out_f1 = 0ul;
        SolinasFp128 left[INSTRUCTION_INPUT_COEFFICIENTS];
        SolinasFp128 right[INSTRUCTION_INPUT_COEFFICIENTS];
        for (uint t = 0u; t < 5u; t++) {
            uint sh = 4u * t;
            uint m0 = ((f0 >> sh) & 0xfu) | (((f1 >> sh) & 0xfu) << 4u);
            uint m1 = ((f2 >> sh) & 0xfu) | (((f3 >> sh) & 0xfu) << 4u);
            out_f0 |= ((ulong)m0) << (8u * t);
            out_f1 |= ((ulong)m1) << (8u * t);

            SolinasFp128 b0, b1;
            instruction_input_bind_store_pair(
                src_vals, dst_vals, (ulong)t * src_stride + src, (ulong)t * dst_stride + dst,
                challenge, b0, b1);

            SolinasFp128 a0 = instruction_input_packed8_flag_fast(weights, m0);
            SolinasFp128 a1 = instruction_input_packed8_flag_fast(weights, m1);
            instruction_input_accum_factor_pair_masked(
                t == 0u || t == 2u, m0, m1, 0xffu, a0, a1, b0, b1, t < 2u ? left : right);
        }
        dst_flags[dst] = out_f0;
        dst_flags[dst + 1ul] = out_f1;

        instruction_input_accumulate_relation(left, right, gamma, e_in[x_in], lanes);
    }
    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_packed8_to_packed16_q2(
    device const SolinasFp128* src_vals [[buffer(0)]],
    device const ulong* src_flags [[buffer(1)]],
    device SolinasFp128* dst_vals [[buffer(2)]],
    device ulong* dst_flags_lo [[buffer(3)]],
    device ushort* dst_flags_hi [[buffer(4)]],
    device const SolinasFp128* e_in [[buffer(5)]],
    device const SolinasFp128* e_out [[buffer(6)]],
    device SolinasFp128* partials [[buffer(7)]],
    constant SolinasFp128& challenge [[buffer(8)]],
    constant SolinasFp128& gamma [[buffer(9)]],
    constant InstructionInputPacked16Luts& luts [[buffer(10)]],
    constant InstructionInputParams& params [[buffer(11)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };
    ulong src_stride = (ulong)params.source_elements;
    ulong dst_stride = (ulong)(params.source_elements / 2u);
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);
    for (uint x_in = x_in_thread; x_in < inner_count; x_in += threads) {
        uint pair = pair_start + x_in;
        ulong src = 4ul * (ulong)pair;
        ulong dst = 2ul * (ulong)pair;
        ulong f0 = src_flags[src];
        ulong f1 = src_flags[src + 1ul];
        ulong f2 = src_flags[src + 2ul];
        ulong f3 = src_flags[src + 3ul];

        ulong out_lo0 = 0ul;
        ulong out_lo1 = 0ul;
        ushort out_hi0 = 0;
        ushort out_hi1 = 0;
        SolinasFp128 left[INSTRUCTION_INPUT_COEFFICIENTS];
        SolinasFp128 right[INSTRUCTION_INPUT_COEFFICIENTS];
        for (uint t = 0u; t < 5u; t++) {
            uint sh = 8u * t;
            uint m0 = (uint)((f0 >> sh) & 0xfful) | ((uint)((f1 >> sh) & 0xfful) << 8u);
            uint m1 = (uint)((f2 >> sh) & 0xfful) | ((uint)((f3 >> sh) & 0xfful) << 8u);
            if (t < 4u) {
                out_lo0 |= ((ulong)m0) << (16u * t);
                out_lo1 |= ((ulong)m1) << (16u * t);
            } else {
                out_hi0 = (ushort)m0;
                out_hi1 = (ushort)m1;
            }
            SolinasFp128 b0, b1;
            instruction_input_bind_store_pair(
                src_vals, dst_vals, (ulong)t * src_stride + src, (ulong)t * dst_stride + dst,
                challenge, b0, b1);

            SolinasFp128 a0 = instruction_input_packed16_flag_fast(luts, m0);
            SolinasFp128 a1 = instruction_input_packed16_flag_fast(luts, m1);
            instruction_input_accum_factor_pair_masked(
                t == 0u || t == 2u, m0, m1, 0xffffu, a0, a1, b0, b1, t < 2u ? left : right);
        }
        dst_flags_lo[dst] = out_lo0;
        dst_flags_lo[dst + 1ul] = out_lo1;
        dst_flags_hi[dst] = out_hi0;
        dst_flags_hi[dst + 1ul] = out_hi1;

        instruction_input_accumulate_relation(left, right, gamma, e_in[x_in], lanes);
    }
    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_packed16_to_dense_q2(
    device const SolinasFp128* src_vals [[buffer(0)]],
    device const ulong* src_flags_lo [[buffer(1)]],
    device const ushort* src_flags_hi [[buffer(2)]],
    device SolinasFp128* bound [[buffer(3)]],
    device const SolinasFp128* e_in [[buffer(4)]],
    device const SolinasFp128* e_out [[buffer(5)]],
    device SolinasFp128* partials [[buffer(6)]],
    constant SolinasFp128& challenge [[buffer(7)]],
    constant SolinasFp128& gamma [[buffer(8)]],
    constant InstructionInputPacked16Luts& luts [[buffer(9)]],
    constant InstructionInputParams& params [[buffer(10)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };
    ulong src_stride = (ulong)params.source_elements;
    ulong dst_stride = (ulong)(params.source_elements / 2u);
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);
    for (uint x_in = x_in_thread; x_in < inner_count; x_in += threads) {
        uint pair = pair_start + x_in;
        ulong src = 4ul * (ulong)pair;
        ulong dst = 2ul * (ulong)pair;
        ulong fl0 = src_flags_lo[src];
        ulong fl1 = src_flags_lo[src + 1ul];
        ulong fl2 = src_flags_lo[src + 2ul];
        ulong fl3 = src_flags_lo[src + 3ul];
        ushort fh0 = src_flags_hi[src];
        ushort fh1 = src_flags_hi[src + 1ul];
        ushort fh2 = src_flags_hi[src + 2ul];
        ushort fh3 = src_flags_hi[src + 3ul];

        SolinasFp128 left[INSTRUCTION_INPUT_COEFFICIENTS];
        SolinasFp128 right[INSTRUCTION_INPUT_COEFFICIENTS];
        for (uint t = 0u; t < 5u; t++) {
            uint m00, m01, m10, m11;
            if (t < 4u) {
                uint sh = 16u * t;
                m00 = (uint)((fl0 >> sh) & 0xfffful);
                m01 = (uint)((fl1 >> sh) & 0xfffful);
                m10 = (uint)((fl2 >> sh) & 0xfffful);
                m11 = (uint)((fl3 >> sh) & 0xfffful);
            } else {
                m00 = (uint)fh0;
                m01 = (uint)fh1;
                m10 = (uint)fh2;
                m11 = (uint)fh3;
            }
            SolinasFp128 a0 = (m00 == m01)
                ? instruction_input_packed16_flag_fast(luts, m00)
                : instruction_input_bind(
                    instruction_input_packed16_flag_fast(luts, m00),
                    instruction_input_packed16_flag_fast(luts, m01),
                    challenge);
            SolinasFp128 a1 = (m10 == m11)
                ? instruction_input_packed16_flag_fast(luts, m10)
                : instruction_input_bind(
                    instruction_input_packed16_flag_fast(luts, m10),
                    instruction_input_packed16_flag_fast(luts, m11),
                    challenge);
            ulong a_dst = (2ul * (ulong)t) * dst_stride + dst;
            bound[a_dst] = a0;
            bound[a_dst + 1ul] = a1;

            SolinasFp128 b0, b1;
            instruction_input_bind_store_pair(
                src_vals, bound, (ulong)t * src_stride + src, (2ul * (ulong)t + 1ul) * dst_stride + dst,
                challenge, b0, b1);

            instruction_input_accum_factor_pair(
                t == 0u || t == 2u, a0, a1, b0, b1, t < 2u ? left : right);
        }
        instruction_input_accumulate_relation(left, right, gamma, e_in[x_in], lanes);
    }
    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

SOLINAS_INLINE void instruction_input_dense_pair(
    device const SolinasFp128* tables,
    device SolinasFp128* bound,
    ulong src_stride,
    ulong dst_stride,
    uint pair,
    SolinasFp128 challenge,
    SolinasFp128 gamma,
    SolinasFp128 weight,
    thread SolinasFp128* lanes)
{
    ulong source = 4ul * (ulong)pair;
    ulong destination = 2ul * (ulong)pair;
    SolinasFp128 left[INSTRUCTION_INPUT_COEFFICIENTS];
    SolinasFp128 right[INSTRUCTION_INPUT_COEFFICIENTS];
    for (uint t = 0u; t < 5u; t++) {
        SolinasFp128 a0, a1, b0, b1;
        instruction_input_bind_store_pair(
            tables, bound, (2ul * (ulong)t) * src_stride + source,
            (2ul * (ulong)t) * dst_stride + destination, challenge, a0, a1);
        instruction_input_bind_store_pair(
            tables, bound, (2ul * (ulong)t + 1ul) * src_stride + source,
            (2ul * (ulong)t + 1ul) * dst_stride + destination, challenge, b0, b1);
        instruction_input_accum_factor_pair(
            t == 0u || t == 2u, a0, a1, b0, b1, t < 2u ? left : right);
    }
    instruction_input_accumulate_relation(left, right, gamma, weight, lanes);
}

kernel void solinas_instruction_input_dense_transition_q2(
    device const SolinasFp128* tables [[buffer(0)]],
    device SolinasFp128* bound [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant SolinasFp128& gamma [[buffer(6)]],
    constant InstructionInputParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_in_thread [[thread_index_in_threadgroup]],
    uint x_out [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };
    ulong src_stride = (ulong)params.source_elements;
    ulong dst_stride = (ulong)(params.source_elements / 2u);
    uint pair_start = x_out * params.e_in_length;
    uint inner_count = min(params.e_in_length, params.active_pairs - pair_start);
    for (uint x_in = x_in_thread; x_in < inner_count; x_in += threads) {
        instruction_input_dense_pair(
            tables, bound, src_stride, dst_stride, pair_start + x_in,
            challenge, gamma, e_in[x_in], lanes);
    }
    instruction_input_finish_block(
        lanes, e_out[x_out], partials, shared, x_out, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}

kernel void solinas_instruction_input_dense_transition_flat_q2(
    device const SolinasFp128* tables [[buffer(0)]],
    device SolinasFp128* bound [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant SolinasFp128& challenge [[buffer(5)]],
    constant SolinasFp128& gamma [[buffer(6)]],
    constant InstructionInputParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane_in_simd [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[INSTRUCTION_INPUT_COEFFICIENTS] = { solinas_zero(), solinas_zero() };
    uint pair = tgid * threads + tid;
    if (pair < params.active_pairs) {
        ulong src_stride = (ulong)params.source_elements;
        ulong dst_stride = (ulong)(params.source_elements / 2u);
        uint e_in_shift = ctz(params.e_in_length);
        uint x_out = pair >> e_in_shift;
        uint x_in = pair & (params.e_in_length - 1u);
        SolinasFp128 weight = solinas_mul_wide(e_out[x_out], e_in[x_in]);
        instruction_input_dense_pair(
            tables, bound, src_stride, dst_stride, pair,
            challenge, gamma, weight, lanes);
    }
    instruction_input_finish_block<false>(
        lanes, solinas_zero(), partials, shared, tgid, params.e_out_length,
        lane_in_simd, simdgroup, threads / 32u);
}
