#define REGISTERS_READ_WRITE_SEQUENCE_THREADS 256u
#define REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS 8u

struct RegistersReadWriteSequenceParams {
    uint row_count;
    uint output_blocks;
    uint output_capacity;
    uint work_items;
    uint output_stride;
    uint e_in_length;
    uint emit_operand;
};

struct RegistersReadWriteMessageTerm {
    SolinasFp128 q_zero;
    SolinasFp128 q_infinity;
};

constant uint REGISTERS_READ_WRITE_STATE_TILE_BLOCKS = 256u;
constant uint registers_read_write_operand_carry_kind [[function_constant(1)]];

struct RegistersReadWriteR1Weights {
    SolinasFp128 w[2];
    SolinasFp128 w_neg[2];
    SolinasFp128 s[1];
    SolinasFp128 s_neg[1];
    SolinasFp128 gw[2];
    SolinasFp128 g2w[2];
    SolinasFp128 wa_lut[4];
    SolinasFp128 rs1_lut[4];
    SolinasFp128 rs2_lut[4];
};

struct RegistersReadWriteR2Weights {
    SolinasFp128 w[4];
    SolinasFp128 w_neg[4];
    SolinasFp128 s[3];
    SolinasFp128 s_neg[3];
    SolinasFp128 gw[4];
    SolinasFp128 g2w[4];
    SolinasFp128 wa_lut[16];
    SolinasFp128 rs1_lut[16];
    SolinasFp128 rs2_lut[16];
};

struct RegistersReadWriteR3StatelessWeights {
    SolinasFp128 w[8];
    SolinasFp128 w_neg[8];
    SolinasFp128 s[7];
    SolinasFp128 s_neg[7];
    SolinasFp128 gw[8];
    SolinasFp128 g2w[8];
    SolinasFp128 wa_nib[2][16];
    SolinasFp128 rs1_nib[2][16];
    SolinasFp128 rs2_nib[2][16];
};

struct RegistersReadWriteR4MatWeights {
    SolinasFp128 w[16];
    SolinasFp128 w_neg[16];
    SolinasFp128 s[15];
    SolinasFp128 s_neg[15];
};

struct RegistersReadWriteR4NibbleLuts {
    SolinasFp128 ra[8][16];
    SolinasFp128 wa[4][16];
};

struct RegistersReadWriteR5NibbleLuts {
    SolinasFp128 ra[16][16];
    SolinasFp128 wa[8][16];
};

SOLINAS_INLINE void registers_read_write_add_u8_nibbles(
    thread SolinasSum160& sum,
    uint byte_val,
    constant SolinasFp128 (*tbl)[16])
{
    if (byte_val != 0u) {
        solinas_sum160_add(sum, tbl[0][byte_val & 0xfu]);
        solinas_sum160_add(sum, tbl[1][byte_val >> 4u]);
    }
}

SOLINAS_INLINE void registers_read_write_add_u16_nibbles(
    thread SolinasSum160& sum,
    uint word,
    constant SolinasFp128 (*tbl)[16])
{
    if (word != 0u) {
        solinas_sum160_add(sum, tbl[0][word & 0xfu]);
        solinas_sum160_add(sum, tbl[1][(word >> 4u) & 0xfu]);
        solinas_sum160_add(sum, tbl[2][(word >> 8u) & 0xfu]);
        solinas_sum160_add(sum, tbl[3][word >> 12u]);
    }
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_wa(
    uint wa, constant RegistersReadWriteR1Weights& w)
{
    return w.wa_lut[wa];
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_wa(
    uint wa, constant RegistersReadWriteR2Weights& w)
{
    return w.wa_lut[wa];
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_wa(
    uint wa, constant RegistersReadWriteR3StatelessWeights& w)
{
    return solinas_add(w.wa_nib[0][wa & 0xfu], w.wa_nib[1][wa >> 4u]);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_coeff(
    uint rs1, uint rs2, uint wa, constant RegistersReadWriteR1Weights& w)
{
    return solinas_add(solinas_add(w.rs1_lut[rs1], w.rs2_lut[rs2]), w.wa_lut[wa]);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_coeff(
    uint rs1, uint rs2, uint wa, constant RegistersReadWriteR2Weights& w)
{
    return solinas_add(solinas_add(w.rs1_lut[rs1], w.rs2_lut[rs2]), w.wa_lut[wa]);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_stateless_coeff(
    uint rs1, uint rs2, uint wa, constant RegistersReadWriteR3StatelessWeights& w)
{
    SolinasSum160 sum = solinas_sum160_zero();
    registers_read_write_add_u8_nibbles(sum, rs1, w.rs1_nib);
    registers_read_write_add_u8_nibbles(sum, rs2, w.rs2_nib);
    registers_read_write_add_u8_nibbles(sum, wa, w.wa_nib);
    return solinas_reduce_sum160(sum);
}

SOLINAS_INLINE uint registers_read_write_pack_indices(RegistersReadWriteRowIndices idx) {
    return uint(idx.rs1) | (uint(idx.rs2) << 8u) | (uint(idx.rd) << 16u);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_r4_wa(
    uint wp,
    constant RegistersReadWriteR4NibbleLuts& luts)
{
    SolinasSum160 sum = solinas_sum160_zero();
    registers_read_write_add_u8_nibbles(sum, wp & 0xffu, luts.wa);
    registers_read_write_add_u8_nibbles(sum, wp >> 8u, luts.wa + 2);
    return solinas_reduce_sum160(sum);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_r4_coeff(
    uint ra,
    ushort wa,
    constant RegistersReadWriteR4NibbleLuts& luts)
{
    SolinasSum160 sum = solinas_sum160_zero();
    registers_read_write_add_u16_nibbles(sum, ra & 0xffffu, luts.ra);
    registers_read_write_add_u16_nibbles(sum, ra >> 16u, luts.ra + 4);
    if (wa != 0u) {
        registers_read_write_add_u8_nibbles(sum, uint(wa) & 0xffu, luts.wa);
        registers_read_write_add_u8_nibbles(sum, uint(wa) >> 8u, luts.wa + 2);
    }
    return solinas_reduce_sum160(sum);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_r5_ra(
    uint ra_lo,
    uint ra_hi,
    constant RegistersReadWriteR5NibbleLuts& luts)
{
    if ((ra_lo | ra_hi) == 0u) {
        return solinas_zero();
    }
    SolinasSum160 sum = solinas_sum160_zero();
    registers_read_write_add_u16_nibbles(sum, ra_lo & 0xffffu, luts.ra);
    registers_read_write_add_u16_nibbles(sum, ra_lo >> 16u, luts.ra + 4);
    registers_read_write_add_u16_nibbles(sum, ra_hi & 0xffffu, luts.ra + 8);
    registers_read_write_add_u16_nibbles(sum, ra_hi >> 16u, luts.ra + 12);
    return solinas_reduce_sum160(sum);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_r5_wa(
    uint wa_lo,
    uint wa_hi,
    constant RegistersReadWriteR5NibbleLuts& luts)
{
    if ((wa_lo | wa_hi) == 0u) {
        return solinas_zero();
    }
    SolinasSum160 sum = solinas_sum160_zero();
    registers_read_write_add_u8_nibbles(sum, wa_lo & 0xffu, luts.wa);
    registers_read_write_add_u8_nibbles(sum, wa_lo >> 8u, luts.wa + 2);
    registers_read_write_add_u8_nibbles(sum, wa_hi & 0xffu, luts.wa + 4);
    registers_read_write_add_u8_nibbles(sum, wa_hi >> 8u, luts.wa + 6);
    return solinas_reduce_sum160(sum);
}

SOLINAS_INLINE uint registers_read_write_tiled_state_index(
    uint block,
    device const uint* tile_bases,
    device const ushort* offsets,
    uint slot)
{
    return tile_bases[block / REGISTERS_READ_WRITE_STATE_TILE_BLOCKS]
        + uint(offsets[block])
        + slot;
}

SOLINAS_INLINE ulong registers_read_write_simd_shuffle_mask(ulong mask, ushort source_lane) {
    ulong low = (ulong)simd_shuffle((uint)mask, source_lane);
    ulong high = (ulong)simd_shuffle((uint)(mask >> 32u), source_lane);
    return low | (high << 32u);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_eval_half_val(
    uint half_base_row,
    ulong init_v,
    uint w_mask,
    device const uchar* rows,
    constant SolinasFp128* s,
    constant SolinasFp128* s_neg)
{
    if (w_mask == 0u) {
        return registers_read_write_from_u64(init_v);
    }
    RegistersReadWriteWide224 acc = registers_read_write_u224_from_u64(init_v);
    while (w_mask != 0u) {
        uint k = ctz(w_mask);
        w_mask &= w_mask - 1u;
        ulong pre = 0ul;
        ulong post = 0ul;
        registers_read_write_load_rd_pair(half_base_row + k, rows, pre, post);
        registers_read_write_u224_mac_signed_diff_u64(acc, s[k], s_neg[k], post, pre);
    }
    return registers_read_write_reduce_u224(acc);
}

SOLINAS_INLINE SolinasFp128 registers_read_write_mixed_q_infinity(
    bool low_is_u64,
    bool high_is_u64,
    ulong low_u64,
    ulong high_u64,
    SolinasFp128 low_val,
    SolinasFp128 high_val,
    SolinasFp128 coeff_lo,
    SolinasFp128 coeff_hi)
{
    if (low_is_u64 && high_is_u64) {
        if (low_u64 != high_u64) {
            RegistersReadWriteSignedU64 delta =
                registers_read_write_signed_delta(high_u64, low_u64);
            return solinas_half_width_mul_signed_u64(
                solinas_sub(coeff_hi, coeff_lo), delta.magnitude, delta.negative);
        }
        return solinas_zero();
    }
    SolinasFp128 v_lo = low_is_u64 ? registers_read_write_from_u64(low_u64) : low_val;
    SolinasFp128 v_hi = high_is_u64 ? registers_read_write_from_u64(high_u64) : high_val;
    return all(v_lo.limb == v_hi.limb)
        ? solinas_zero()
        : solinas_mul_wide(solinas_sub(coeff_hi, coeff_lo), solinas_sub(v_hi, v_lo));
}

template <uint HALF, bool EMIT_GEOM, typename Weights>
SOLINAS_INLINE RegistersReadWriteMessageTerm registers_read_write_stateless_replay(
    uint work,
    device const uchar* rows,
    device const uchar* register_map,
    constant Weights& weights,
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    constant RegistersReadWriteSequenceParams& params,
    thread uint& next_count,
    thread ulong& next_mask)
{
    constexpr uint ROWS = 2u * HALF;
    constexpr uint VAL_WRITE_MASK = (1u << (HALF - 1u)) - 1u;
    uint base_row = ROWS * work;
    uint idx_packed[ROWS];
    ulong union_mask = 0ul;
    ulong write_mask = 0ul;
    uint wp_lo = 0u;
    uint wp_hi = 0u;
    RegistersReadWriteWide224 acc_inc_lo = {{0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    RegistersReadWriteWide224 acc_inc_hi = {{0u, 0u, 0u, 0u, 0u, 0u, 0u}};

    for (uint k = 0u; k < ROWS; k++) {
        uint row_index = base_row + k;
        RegistersReadWriteRowIndices row_idx = registers_read_write_load_row_indices(
            row_index, params.row_count, rows, register_map);
        idx_packed[k] = registers_read_write_pack_indices(row_idx);
        if (EMIT_GEOM) {
            if (row_idx.rs1 != REGISTERS_READ_WRITE_NO_REGISTER) {
                union_mask |= 1ul << uint(row_idx.rs1);
            }
            if (row_idx.rs2 != REGISTERS_READ_WRITE_NO_REGISTER) {
                union_mask |= 1ul << uint(row_idx.rs2);
            }
        }
        if (row_idx.rd != REGISTERS_READ_WRITE_NO_REGISTER) {
            if (EMIT_GEOM) {
                union_mask |= 1ul << uint(row_idx.rd);
            }
            ulong pre = 0ul;
            ulong post = 0ul;
            registers_read_write_load_rd_pair(row_index, rows, pre, post);
            if (k < HALF) {
                wp_lo |= 1u << k;
                write_mask |= 1ul << uint(row_idx.rd);
                registers_read_write_u224_mac_signed_diff_u64(
                    acc_inc_lo, weights.w[k], weights.w_neg[k], post, pre);
            } else {
                wp_hi |= 1u << (k - HALF);
                if (k + 1u < ROWS) {
                    write_mask |= 1ul << uint(row_idx.rd);
                }
                registers_read_write_u224_mac_signed_diff_u64(
                    acc_inc_hi, weights.w[k - HALF], weights.w_neg[k - HALF], post, pre);
            }
        }
    }
    if (EMIT_GEOM) {
        next_count = registers_read_write_mask_popcount(union_mask);
        next_mask = union_mask;
    }

    SolinasFp128 inc_lo = registers_read_write_reduce_u224(acc_inc_lo);
    SolinasFp128 inc_hi = registers_read_write_reduce_u224(acc_inc_hi);
    SolinasFp128 write_lo = registers_read_write_eval_stateless_wa(wp_lo, weights);
    SolinasFp128 write_hi = registers_read_write_eval_stateless_wa(wp_hi, weights);
    SolinasFp128 q_zero = solinas_mul_wide(write_lo, inc_lo);
    SolinasFp128 q_infinity = solinas_mul_wide(
        solinas_sub(write_hi, write_lo), solinas_sub(inc_hi, inc_lo));

    // A write in the last row cannot affect any read in this block. Without an earlier write,
    // the column's value slope is zero and high-half reads contribute nothing.
    RegistersReadWriteWide224 acc_ro = {{0u, 0u, 0u, 0u, 0u, 0u, 0u}};
    for (uint k = 0u; k < HALF; k++) {
        uint p = idx_packed[k];
        uint r1 = p & 0xffu;
        if (r1 != REGISTERS_READ_WRITE_NO_REGISTER && ((write_mask >> r1) & 1ul) == 0ul) {
            registers_read_write_u224_mac_u64(
                acc_ro, weights.gw[k], registers_read_write_load_rs_value(base_row + k, true, rows));
        }
        uint r2 = (p >> 8u) & 0xffu;
        if (r2 != REGISTERS_READ_WRITE_NO_REGISTER && ((write_mask >> r2) & 1ul) == 0ul) {
            registers_read_write_u224_mac_u64(
                acc_ro, weights.g2w[k], registers_read_write_load_rs_value(base_row + k, false, rows));
        }
    }
    q_zero = solinas_add(q_zero, registers_read_write_reduce_u224(acc_ro));

    ulong wm = write_mask;
    while (wm != 0ul) {
        uint col = registers_read_write_mask_first_column(wm);
        wm &= wm - 1ul;
        uint lo_rs1 = 0u, lo_rs2 = 0u, lo_wa = 0u;
        uint hi_rs1 = 0u, hi_rs2 = 0u, hi_wa = 0u;
        for (uint k = 0u; k < HALF; k++) {
            uint p = idx_packed[k];
            lo_rs1 |= uint((p & 0xffu) == col) << k;
            lo_rs2 |= uint(((p >> 8u) & 0xffu) == col) << k;
            lo_wa |= uint(((p >> 16u) & 0xffu) == col) << k;
            uint q = idx_packed[k + HALF];
            hi_rs1 |= uint((q & 0xffu) == col) << k;
            hi_rs2 |= uint(((q >> 8u) & 0xffu) == col) << k;
            hi_wa |= uint(((q >> 16u) & 0xffu) == col) << k;
        }
        ulong v0 = 0ul, v_mid = 0ul, tmp_pre = 0ul, tmp_post = 0ul;
        if (lo_wa != 0u) {
            uint k_first = ctz(lo_wa);
            uint k_last = 31u - clz(lo_wa);
            registers_read_write_load_rd_pair(base_row + k_first, rows, v0, tmp_post);
            if (k_last == k_first) {
                v_mid = tmp_post;
            } else {
                registers_read_write_load_rd_pair(base_row + k_last, rows, tmp_pre, v_mid);
            }
        } else {
            uint k_first = ctz(hi_wa);
            registers_read_write_load_rd_pair(base_row + HALF + k_first, rows, v0, tmp_post);
            v_mid = v0;
        }
        uint lo_wm = lo_wa & VAL_WRITE_MASK;
        SolinasFp128 val_lo = registers_read_write_eval_half_val(
            base_row, v0, lo_wm, rows, weights.s, weights.s_neg);
        SolinasFp128 val_hi = registers_read_write_eval_half_val(
            base_row + HALF, v_mid, hi_wa & VAL_WRITE_MASK, rows, weights.s, weights.s_neg);
        SolinasFp128 coeff_lo = registers_read_write_eval_stateless_coeff(
            lo_rs1, lo_rs2, lo_wa, weights);
        SolinasFp128 coeff_hi = registers_read_write_eval_stateless_coeff(
            hi_rs1, hi_rs2, hi_wa, weights);
        if ((lo_rs1 | lo_rs2 | lo_wa) != 0u) {
            if (lo_wm == 0u) {
                if (v0 != 0ul) {
                    q_zero = solinas_add(q_zero, solinas_half_width_mul_u64(coeff_lo, v0));
                }
            } else {
                q_zero = solinas_add(q_zero, solinas_mul_wide(coeff_lo, val_lo));
            }
        }
        if (!all(val_lo.limb == val_hi.limb)) {
            q_infinity = solinas_add(
                q_infinity,
                solinas_mul_wide(solinas_sub(coeff_hi, coeff_lo), solinas_sub(val_hi, val_lo)));
        }
    }

    SolinasFp128 weight = registers_read_write_thread_weight(
        work, e_in, e_out, params.e_in_length, REGISTERS_READ_WRITE_SEQUENCE_THREADS);
    return {solinas_mul_wide(weight, q_zero), solinas_mul_wide(weight, q_infinity)};
}

SOLINAS_INLINE void registers_read_write_replay_four_materialize_block_cooperative(
    uint block,
    uint local_lane,
    ushort subgroup_base,
    device const uchar* rows,
    device const uchar* register_map,
    device const uint* output_tile_bases,
    device const ushort* output_offsets,
    device ulong* output_previous,
    device ulong* output_next,
    device SolinasFp128* output_values,
    device uint* output_ra,
    device ushort* output_wa,
    device SolinasFp128* output_increments,
    constant RegistersReadWriteR4MatWeights& weights,
    constant RegistersReadWriteSequenceParams& params)
{
    uint base_row = 16u * block;
    uint my_idx[4];
    ulong my_mask = 0ul;
    RegistersReadWriteWide224 my_inc = {{0u, 0u, 0u, 0u, 0u, 0u, 0u}};

    for (uint j = 0u; j < 4u; j++) {
        uint k = 4u * local_lane + j;
        uint row_index = base_row + k;
        RegistersReadWriteRowIndices row_idx = registers_read_write_load_row_indices(
            row_index, params.row_count, rows, register_map);
        my_idx[j] = registers_read_write_pack_indices(row_idx);
        if (row_idx.rs1 != REGISTERS_READ_WRITE_NO_REGISTER) {
            my_mask |= 1ul << uint(row_idx.rs1);
        }
        if (row_idx.rs2 != REGISTERS_READ_WRITE_NO_REGISTER) {
            my_mask |= 1ul << uint(row_idx.rs2);
        }
        if (row_idx.rd != REGISTERS_READ_WRITE_NO_REGISTER) {
            my_mask |= 1ul << uint(row_idx.rd);
            ulong pre = 0ul, post = 0ul;
            registers_read_write_load_rd_pair(row_index, rows, pre, post);
            registers_read_write_u224_mac_signed_diff_u64(
                my_inc, weights.w[k], weights.w_neg[k], post, pre);
        }
    }

    SolinasFp128 inc_total = registers_read_write_simd_sum_sub<2u>(
        registers_read_write_reduce_u224(my_inc));
    ulong mask = 0ul;
    uint idx_packed[16];
    for (uint src = 0u; src < 4u; src++) {
        ushort src_lane = subgroup_base + (ushort)src;
        mask |= registers_read_write_simd_shuffle_mask(my_mask, src_lane);
        for (uint j = 0u; j < 4u; j++) {
            idx_packed[4u * src + j] = simd_shuffle(my_idx[j], src_lane);
        }
    }

    uint output_base = 0u;
    if (local_lane == 0u) {
        output_increments[block] = inc_total;
        output_base = registers_read_write_tiled_state_index(
            block, output_tile_bases, output_offsets, 0u);
    }
    output_base = simd_shuffle(output_base, subgroup_base);

    ulong remaining = mask;
    while (remaining != 0ul) {
        ulong lane_mask = remaining;
        for (uint rank = 0u; rank < local_lane; rank++) {
            lane_mask &= lane_mask - 1ul;
        }
        if (lane_mask != 0ul) {
            uint col = registers_read_write_mask_first_column(lane_mask);
            ulong bit = 1ul << col;
            uint slot = output_base + registers_read_write_mask_popcount(mask & (bit - 1ul));
            uint ra_bits = 0u, wa_bits = 0u, first_read_k = 16u;
            bool first_read_is_rs1 = false;
            for (uint k = 0u; k < 16u; k++) {
                uint p = idx_packed[k];
                bool is_rs1 = (p & 0xffu) == col;
                bool is_rs2 = ((p >> 8u) & 0xffu) == col;
                ra_bits |= (uint(is_rs1) | (uint(is_rs2) << 1u)) << (2u * k);
                if ((is_rs1 || is_rs2) && first_read_k == 16u) {
                    first_read_k = k;
                    first_read_is_rs1 = is_rs1;
                }
                wa_bits |= uint(((p >> 16u) & 0xffu) == col) << k;
            }
            output_ra[slot] = ra_bits;
            output_wa[slot] = (ushort)wa_bits;
            if (wa_bits == 0u) {
                ulong v = registers_read_write_load_rs_value(
                    base_row + first_read_k, first_read_is_rs1, rows);
                output_previous[slot] = v;
                output_next[slot] = v;
            } else {
                uint k_first = ctz(wa_bits);
                uint k_last = 31u - clz(wa_bits);
                ulong prev_v = 0ul, next_v = 0ul, tmp_pre = 0ul, tmp_post = 0ul;
                registers_read_write_load_rd_pair(base_row + k_first, rows, prev_v, tmp_post);
                if (k_last == k_first) {
                    next_v = tmp_post;
                } else {
                    registers_read_write_load_rd_pair(base_row + k_last, rows, tmp_pre, next_v);
                }
                output_previous[slot] = prev_v;
                output_next[slot] = next_v;
                output_values[slot] = registers_read_write_eval_half_val(
                    base_row, prev_v, wa_bits & 0x7fffu, rows, weights.s, weights.s_neg);
            }
        }
        for (uint step = 0u; step < 4u; step++) {
            remaining &= remaining - 1ul;
        }
    }
}

SOLINAS_INLINE RegistersReadWriteMessageTerm
registers_read_write_wide_indexed_state_message_lane_column(
    uint column,
    ulong low_mask,
    ulong high_mask,
    uint low_base,
    uint high_base,
    device const ulong* input_previous,
    device const ulong* input_next,
    device const SolinasFp128* input_values,
    device const uint* input_ra,
    device const ushort* input_wa,
    constant RegistersReadWriteR4NibbleLuts& luts,
    thread uint& wp_lo,
    thread uint& wp_hi)
{
    RegistersReadWriteMessageTerm term = {solinas_zero(), solinas_zero()};
    ulong bit = 1ul << column;
    ulong lower = bit - 1ul;
    bool low_present = (low_mask & bit) != 0ul;
    bool high_present = (high_mask & bit) != 0ul;

    bool low_is_u64 = true;
    ulong low_u64 = 0ul;
    SolinasFp128 low_val = solinas_zero();
    SolinasFp128 coeff_lo = solinas_zero();
    uint low_index = 0u;
    if (low_present) {
        low_index = low_base + registers_read_write_mask_popcount(low_mask & lower);
        ushort lw = input_wa[low_index];
        uint lr = input_ra[low_index];
        wp_lo |= uint(lw);
        coeff_lo = registers_read_write_eval_r4_coeff(lr, lw, luts);
        if (lw == 0u) {
            low_u64 = input_previous[low_index];
        } else {
            low_is_u64 = false;
            low_val = input_values[low_index];
        }
    }

    bool high_is_u64 = true;
    ulong high_u64 = 0ul;
    SolinasFp128 high_val = solinas_zero();
    SolinasFp128 coeff_hi = solinas_zero();
    uint high_index = 0u;
    if (high_present) {
        high_index = high_base + registers_read_write_mask_popcount(high_mask & lower);
        ushort hw = input_wa[high_index];
        uint hr = input_ra[high_index];
        wp_hi |= uint(hw);
        coeff_hi = registers_read_write_eval_r4_coeff(hr, hw, luts);
        if (hw == 0u) {
            high_u64 = (low_present && low_is_u64) ? low_u64 : input_previous[high_index];
        } else {
            high_is_u64 = false;
            high_val = input_values[high_index];
        }
    }

    if (!low_present) {
        low_u64 = high_is_u64 ? high_u64 : input_previous[high_index];
    }
    if (!high_present) {
        high_u64 = low_is_u64 ? low_u64 : input_next[low_index];
    }

    if (low_present) {
        if (low_is_u64) {
            if (low_u64 != 0ul) {
                term.q_zero = solinas_half_width_mul_u64(coeff_lo, low_u64);
            }
        } else {
            term.q_zero = solinas_mul_wide(coeff_lo, low_val);
        }
    }
    term.q_infinity = registers_read_write_mixed_q_infinity(
        low_is_u64, high_is_u64, low_u64, high_u64, low_val, high_val, coeff_lo, coeff_hi);
    return term;
}

kernel void solinas_registers_read_write_stateless_bootstrap_message(
    device const uchar* rows [[buffer(0)]],
    constant RegistersReadWriteR1Weights& weights [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(5)]],
    device const uchar* register_map [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint work = group * REGISTERS_READ_WRITE_SEQUENCE_THREADS + tid;
    RegistersReadWriteMessageTerm term = {solinas_zero(), solinas_zero()};
    uint unused_count = 0u;
    ulong unused_mask = 0ul;
    if (work < params.work_items) {
        term = registers_read_write_stateless_replay<2u, false>(
            work, rows, register_map, weights, e_in, e_out, params, unused_count, unused_mask);
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out,
        params.e_in_length, REGISTERS_READ_WRITE_SEQUENCE_THREADS,
        params.output_stride, group, lane, simdgroup, term.q_zero, term.q_infinity);
}

kernel void solinas_registers_read_write_stateless_replay_bootstrap_message(
    device const uchar* rows [[buffer(0)]],
    constant RegistersReadWriteR2Weights& weights [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(5)]],
    device const uchar* register_map [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint work = group * REGISTERS_READ_WRITE_SEQUENCE_THREADS + tid;
    RegistersReadWriteMessageTerm term = {solinas_zero(), solinas_zero()};
    uint unused_count = 0u;
    ulong unused_mask = 0ul;
    if (work < params.work_items) {
        term = registers_read_write_stateless_replay<4u, false>(
            work, rows, register_map, weights, e_in, e_out, params, unused_count, unused_mask);
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out,
        params.e_in_length, REGISTERS_READ_WRITE_SEQUENCE_THREADS,
        params.output_stride, group, lane, simdgroup, term.q_zero, term.q_infinity);
}

kernel void solinas_registers_read_write_geometry(
    device const ulong* input_masks [[buffer(0)]],
    device uint* geometry_counts [[buffer(1)]],
    device ushort* geometry_offsets [[buffer(2)]],
    device ulong* geometry_masks [[buffer(3)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint count_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint work = group * REGISTERS_READ_WRITE_SEQUENCE_THREADS + tid;
    bool valid = work < params.work_items;
    ulong mask = 0ul;
    if (valid) {
        uint fanin = params.output_capacity;
        for (uint i = 0u; i < fanin; i++) {
            mask |= input_masks[fanin * work + i];
        }
    }
    registers_read_write_store_geometry(
        registers_read_write_mask_popcount(mask), mask,
        geometry_counts, geometry_offsets, geometry_masks, count_sums,
        group, work, valid, tid, lane, simdgroup);
}

kernel void solinas_registers_read_write_stateless_replay_three_message(
    device const uchar* rows [[buffer(0)]],
    constant RegistersReadWriteR3StatelessWeights& weights [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device SolinasFp128* partials [[buffer(4)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(5)]],
    device uint* geometry_counts [[buffer(6)]],
    device ushort* geometry_offsets [[buffer(7)]],
    device ulong* geometry_masks [[buffer(8)]],
    device const uchar* register_map [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup uint count_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint work = group * REGISTERS_READ_WRITE_SEQUENCE_THREADS + tid;
    RegistersReadWriteMessageTerm term = {solinas_zero(), solinas_zero()};
    uint next_count = 0u;
    ulong next_mask = 0ul;
    if (work < params.work_items) {
        term = registers_read_write_stateless_replay<8u, true>(
            work, rows, register_map, weights, e_in, e_out, params, next_count, next_mask);
    }
    registers_read_write_store_geometry(
        next_count, next_mask, geometry_counts, geometry_offsets, geometry_masks, count_sums,
        group, work, work < params.work_items, tid, lane, simdgroup);
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out,
        params.e_in_length, REGISTERS_READ_WRITE_SEQUENCE_THREADS,
        params.output_stride, group, lane, simdgroup, term.q_zero, term.q_infinity);
}

kernel void solinas_registers_read_write_replay_four_materialize(
    device const uchar* rows [[buffer(0)]],
    device ulong* output_previous [[buffer(1)]],
    device ulong* output_next [[buffer(2)]],
    device SolinasFp128* output_values [[buffer(3)]],
    device uint* output_ra [[buffer(4)]],
    device ushort* output_wa [[buffer(5)]],
    device SolinasFp128* output_increments [[buffer(6)]],
    constant RegistersReadWriteR4MatWeights& weights [[buffer(7)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(8)]],
    device const ushort* output_offsets [[buffer(9)]],
    device const uint* output_tile_bases [[buffer(10)]],
    device const uchar* register_map [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    uint local_lane = lane & 3u;
    uint block = group * 64u + simdgroup * 8u + (lane >> 2u);
    if (block >= params.output_blocks) {
        return;
    }
    registers_read_write_replay_four_materialize_block_cooperative(
        block, local_lane, (ushort)(lane - local_lane),
        rows, register_map, output_tile_bases, output_offsets,
        output_previous, output_next, output_values, output_ra, output_wa,
        output_increments, weights, params);
}

kernel void solinas_registers_read_write_wide_indexed_state_message(
    device const ulong* input_masks [[buffer(0)]],
    device const ulong* input_previous [[buffer(1)]],
    device const ulong* input_next [[buffer(2)]],
    device const SolinasFp128* input_values [[buffer(3)]],
    device const uint* input_ra [[buffer(4)]],
    device const ushort* input_wa [[buffer(5)]],
    device const SolinasFp128* input_increments [[buffer(6)]],
    constant RegistersReadWriteR4NibbleLuts& luts [[buffer(7)]],
    device const SolinasFp128* e_in [[buffer(9)]],
    device const SolinasFp128* e_out [[buffer(10)]],
    device SolinasFp128* partials [[buffer(11)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(12)]],
    device const ushort* input_offsets [[buffer(13)]],
    device const uint* input_tile_bases [[buffer(15)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint local_lane = lane & 3u;
    uint work = group * 64u + simdgroup * 8u + (lane >> 2u);
    SolinasFp128 lane_zero = solinas_zero();
    SolinasFp128 lane_infinity = solinas_zero();
    if (work < params.work_items) {
        ushort subgroup_base = (ushort)(lane - local_lane);
        ulong owned_mask = 0ul;
        uint owned_base = 0u;
        if (local_lane < 2u) {
            uint block = 2u * work + local_lane;
            owned_mask = input_masks[block];
            owned_base = registers_read_write_tiled_state_index(
                block, input_tile_bases, input_offsets, 0u);
        }
        ulong low_mask = registers_read_write_simd_shuffle_mask(owned_mask, subgroup_base);
        ulong high_mask = registers_read_write_simd_shuffle_mask(owned_mask, subgroup_base + 1u);
        uint low_base = simd_shuffle(owned_base, subgroup_base);
        uint high_base = simd_shuffle(owned_base, subgroup_base + 1u);

        uint wp_lo = 0u, wp_hi = 0u;
        ulong remaining = low_mask | high_mask;
        while (remaining != 0ul) {
            ulong lane_mask = remaining;
            for (uint rank = 0u; rank < local_lane; rank++) {
                lane_mask &= lane_mask - 1ul;
            }
            if (lane_mask != 0ul) {
                uint column = registers_read_write_mask_first_column(lane_mask);
                RegistersReadWriteMessageTerm term =
                    registers_read_write_wide_indexed_state_message_lane_column(
                        column, low_mask, high_mask, low_base, high_base,
                        input_previous, input_next, input_values, input_ra, input_wa,
                        luts, wp_lo, wp_hi);
                lane_zero = solinas_add(lane_zero, term.q_zero);
                lane_infinity = solinas_add(lane_infinity, term.q_infinity);
            }
            for (uint step = 0u; step < 4u; step++) {
                remaining &= remaining - 1ul;
            }
        }

        lane_zero = registers_read_write_simd_sum_sub<2u>(lane_zero);
        lane_infinity = registers_read_write_simd_sum_sub<2u>(lane_infinity);
        wp_lo |= simd_shuffle_down(wp_lo, 2u);
        wp_lo |= simd_shuffle_down(wp_lo, 1u);
        wp_hi |= simd_shuffle_down(wp_hi, 2u);
        wp_hi |= simd_shuffle_down(wp_hi, 1u);
        if (local_lane == 0u) {
            SolinasFp128 inc_zero = input_increments[2u * work];
            SolinasFp128 inc_slope = solinas_sub(input_increments[2u * work + 1u], inc_zero);
            SolinasFp128 write_zero = registers_read_write_eval_r4_wa(wp_lo, luts);
            SolinasFp128 write_high = registers_read_write_eval_r4_wa(wp_hi, luts);
            lane_zero = solinas_add(lane_zero, solinas_mul_wide(write_zero, inc_zero));
            lane_infinity = solinas_add(
                lane_infinity, solinas_mul_wide(solinas_sub(write_high, write_zero), inc_slope));
            SolinasFp128 weight = registers_read_write_thread_weight(
                work, e_in, e_out, params.e_in_length, 64u);
            lane_zero = solinas_mul_wide(weight, lane_zero);
            lane_infinity = solinas_mul_wide(weight, lane_infinity);
        }
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out, params.e_in_length, 64u,
        params.output_stride, group, lane, simdgroup,
        local_lane == 0u ? lane_zero : solinas_zero(),
        local_lane == 0u ? lane_infinity : solinas_zero());
}

SOLINAS_INLINE uint registers_read_write_compact_rs1_pattern(uint packed_ra) {
    uint pattern = packed_ra & 0x55555555u;
    pattern = (pattern | (pattern >> 1u)) & 0x33333333u;
    pattern = (pattern | (pattern >> 2u)) & 0x0f0f0f0fu;
    pattern = (pattern | (pattern >> 4u)) & 0x00ff00ffu;
    return (pattern | (pattern >> 8u)) & 0x0000ffffu;
}

SOLINAS_INLINE void registers_read_write_acc_rs1_word(
    ulong pattern,
    device const SolinasFp128* nibble_lut,
    uint nib_base,
    thread SolinasSum160& acc)
{
    uint words[2] = {(uint)pattern, (uint)(pattern >> 32u)};
    for (uint h = 0u; h < 2u; h++) {
        uint w = words[h];
        for (uint i = 0u; i < 8u && w != 0u; i++, w >>= 4u) {
            uint nib = w & 0xfu;
            if (nib != 0u) {
                solinas_sum160_add(acc, nibble_lut[(nib_base + h * 8u + i) * 16u + nib]);
            }
        }
    }
}

SOLINAS_INLINE void registers_read_write_store_bound_operand(
    bool low_present,
    uint low_index,
    bool high_present,
    uint high_index,
    uint output_index,
    device const uchar* input_bytes,
    device uchar* output_bytes,
    device const SolinasFp128* weights,
    SolinasFp128 challenge)
{
    if (registers_read_write_operand_carry_kind == 1u) {
        device const uint* input = (device const uint*)input_bytes;
        ulong low = low_present ? ulong(input[low_index]) : 0ul;
        ulong high = high_present ? ulong(input[high_index]) : 0ul;
        ((device ulong*)output_bytes)[output_index] = low | (high << 32u);
    } else if (registers_read_write_operand_carry_kind == 2u) {
        device const ulong* input = (device const ulong*)input_bytes;
        ((device ulong2*)output_bytes)[output_index] = ulong2(
            low_present ? input[low_index] : 0ul,
            high_present ? input[high_index] : 0ul);
    } else if (registers_read_write_operand_carry_kind == 3u) {
        device const ulong2* input = (device const ulong2*)input_bytes;
        SolinasSum160 acc = solinas_sum160_zero();
        if (low_present) {
            ulong2 pat = input[low_index];
            if (pat.x != 0ul) { registers_read_write_acc_rs1_word(pat.x, weights, 0u, acc); }
            if (pat.y != 0ul) { registers_read_write_acc_rs1_word(pat.y, weights, 16u, acc); }
        }
        if (high_present) {
            ulong2 pat = input[high_index];
            if (pat.x != 0ul) { registers_read_write_acc_rs1_word(pat.x, weights, 32u, acc); }
            if (pat.y != 0ul) { registers_read_write_acc_rs1_word(pat.y, weights, 48u, acc); }
        }
        ((device SolinasFp128*)output_bytes)[output_index] = solinas_reduce_sum160(acc);
    } else if (registers_read_write_operand_carry_kind == 4u) {
        device const SolinasFp128* input = (device const SolinasFp128*)input_bytes;
        ((device SolinasFp128*)output_bytes)[output_index] = registers_read_write_bind(
            low_present ? input[low_index] : solinas_zero(),
            high_present ? input[high_index] : solinas_zero(),
            challenge);
    }
}

SOLINAS_INLINE void registers_read_write_load_coop_4to2(
    uint work,
    uint local_lane,
    ushort subgroup_base,
    device const ulong* input_masks,
    device const uint* input_tile_bases,
    device const ushort* input_offsets,
    device const uint* output_tile_bases,
    device const ushort* output_offsets,
    thread ulong* input_mask,
    thread uint* input_base,
    thread ulong& low_mask,
    thread ulong& high_mask,
    thread uint& low_output_base,
    thread uint& high_output_base)
{
    ulong owned_mask = 0ul;
    uint owned_base = 0u;
    if (local_lane < 4u) {
        uint block = 4u * work + local_lane;
        owned_mask = input_masks[block];
        owned_base = registers_read_write_tiled_state_index(
            block, input_tile_bases, input_offsets, 0u);
    }
    for (uint i = 0u; i < 4u; i++) {
        ushort src = subgroup_base + (ushort)i;
        input_mask[i] = registers_read_write_simd_shuffle_mask(owned_mask, src);
        input_base[i] = simd_shuffle(owned_base, src);
    }
    low_mask = input_mask[0] | input_mask[1];
    high_mask = input_mask[2] | input_mask[3];
    uint owned_out = 0u;
    if (local_lane < 2u) {
        owned_out = registers_read_write_tiled_state_index(
            2u * work + local_lane, output_tile_bases, output_offsets, 0u);
    }
    low_output_base = simd_shuffle(owned_out, subgroup_base);
    high_output_base = simd_shuffle(owned_out, subgroup_base + 1u);
}

SOLINAS_INLINE void registers_read_write_finish_coop_round(
    uint work,
    SolinasFp128 challenge,
    SolinasFp128 wa_lo_sum,
    SolinasFp128 wa_hi_sum,
    device const SolinasFp128* input_increments,
    device SolinasFp128* output_increments,
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    uint e_in_length,
    thread SolinasFp128& lane_zero,
    thread SolinasFp128& lane_infinity)
{
    SolinasFp128 inc_zero = registers_read_write_bind(
        input_increments[4u * work], input_increments[4u * work + 1u], challenge);
    SolinasFp128 inc_high = registers_read_write_bind(
        input_increments[4u * work + 2u], input_increments[4u * work + 3u], challenge);
    output_increments[2u * work] = inc_zero;
    output_increments[2u * work + 1u] = inc_high;
    lane_zero = solinas_add(lane_zero, solinas_mul_wide(wa_lo_sum, inc_zero));
    lane_infinity = solinas_add(
        lane_infinity,
        solinas_mul_wide(solinas_sub(wa_hi_sum, wa_lo_sum), solinas_sub(inc_high, inc_zero)));
    SolinasFp128 weight = registers_read_write_thread_weight(work, e_in, e_out, e_in_length, 32u);
    lane_zero = solinas_mul_wide(weight, lane_zero);
    lane_infinity = solinas_mul_wide(weight, lane_infinity);
}

SOLINAS_INLINE void registers_read_write_bind_direct_half_streamed(
    uint column,
    ulong bit,
    ulong lower,
    ulong mask0,
    ulong mask1,
    uint base0,
    uint base1,
    ulong out_mask,
    uint out_base,
    device const ulong* input_previous,
    device const ulong* input_next,
    device const SolinasFp128* input_values,
    device const SolinasFp128* input_ra,
    device const SolinasFp128* input_wa,
    device uchar* output_columns,
    device ulong* output_previous,
    device ulong* output_next,
    device SolinasFp128* output_values,
    device SolinasFp128* output_ra,
    device SolinasFp128* output_wa,
    device const uchar* input_operand,
    device uchar* output_operand,
    device const SolinasFp128* operand_weights,
    SolinasFp128 challenge,
    bool write_columns,
    thread ulong& out_prev,
    thread ulong& out_next,
    thread SolinasFp128& out_val,
    thread SolinasFp128& out_coeff,
    thread SolinasFp128& wa_sum)
{
    bool p0 = (mask0 & bit) != 0ul;
    bool p1 = (mask1 & bit) != 0ul;
    uint idx0 = p0 ? (base0 + registers_read_write_mask_popcount(mask0 & lower)) : 0u;
    uint idx1 = p1 ? (base1 + registers_read_write_mask_popcount(mask1 & lower)) : 0u;
    uint output = out_base + registers_read_write_mask_popcount(out_mask & lower);

    ulong prev_v = p0 ? input_previous[idx0] : input_previous[idx1];
    ulong next_v = p1 ? input_next[idx1] : input_next[idx0];
    if (write_columns) {
        output_columns[output] = (uchar)column;
    }
    output_previous[output] = prev_v;
    output_next[output] = next_v;
    out_prev = prev_v;
    out_next = next_v;

    SolinasFp128 v0 = p0 ? input_values[idx0] : registers_read_write_from_u64(prev_v);
    SolinasFp128 v1 = p1 ? input_values[idx1] : registers_read_write_from_u64(next_v);
    out_val = all(v0.limb == v1.limb) ? v0 : registers_read_write_bind(v0, v1, challenge);
    output_values[output] = out_val;

    SolinasFp128 r0 = p0 ? input_ra[idx0] : solinas_zero();
    SolinasFp128 r1 = p1 ? input_ra[idx1] : solinas_zero();
    SolinasFp128 ra_v = all(r0.limb == r1.limb) ? r0 : registers_read_write_bind(r0, r1, challenge);
    output_ra[output] = ra_v;

    SolinasFp128 w0 = p0 ? input_wa[idx0] : solinas_zero();
    SolinasFp128 w1 = p1 ? input_wa[idx1] : solinas_zero();
    SolinasFp128 wa_v = all(w0.limb == w1.limb) ? w0 : registers_read_write_bind(w0, w1, challenge);
    output_wa[output] = wa_v;
    wa_sum = solinas_add(wa_sum, wa_v);
    out_coeff = solinas_add(ra_v, wa_v);

    registers_read_write_store_bound_operand(
        p0, idx0, p1, idx1, output, input_operand, output_operand, operand_weights, challenge);
}

SOLINAS_INLINE void registers_read_write_wide_transition_half_streamed(
    ulong bit,
    ulong lower,
    ulong mask0,
    ulong mask1,
    uint base0,
    uint base1,
    ulong out_mask,
    uint out_base,
    device const ulong* input_previous,
    device const ulong* input_next,
    device const SolinasFp128* input_values,
    device const uint* input_ra,
    device const ushort* input_wa,
    device ulong* output_previous,
    device ulong* output_next,
    device SolinasFp128* output_values,
    device SolinasFp128* output_ra,
    device SolinasFp128* output_wa,
    device uint* output_operand,
    bool emit_operand,
    constant RegistersReadWriteR5NibbleLuts& luts,
    SolinasFp128 challenge,
    thread bool& out_is_u64,
    thread ulong& out_prev,
    thread ulong& out_next,
    thread SolinasFp128& out_val,
    thread SolinasFp128& out_coeff,
    thread uint& wp_acc)
{
    bool p0 = (mask0 & bit) != 0ul;
    bool p1 = (mask1 & bit) != 0ul;
    uint idx0 = p0 ? (base0 + registers_read_write_mask_popcount(mask0 & lower)) : 0u;
    uint idx1 = p1 ? (base1 + registers_read_write_mask_popcount(mask1 & lower)) : 0u;
    uint output = out_base + registers_read_write_mask_popcount(out_mask & lower);

    uint wa0 = p0 ? uint(input_wa[idx0]) : 0u;
    uint wa1 = p1 ? uint(input_wa[idx1]) : 0u;
    uint ra0 = p0 ? input_ra[idx0] : 0u;
    uint ra1 = p1 ? input_ra[idx1] : 0u;
    wp_acc |= wa0 | (wa1 << 16u);

    out_prev = p0 ? input_previous[idx0] : input_previous[idx1];
    output_previous[output] = out_prev;

    SolinasFp128 ra_v = registers_read_write_eval_r5_ra(ra0, ra1, luts);
    output_ra[output] = ra_v;
    if (emit_operand) {
        uint op0 = p0 ? registers_read_write_compact_rs1_pattern(ra0) : 0u;
        uint op1 = p1 ? registers_read_write_compact_rs1_pattern(ra1) : 0u;
        output_operand[output] = op0 | (op1 << 16u);
    }

    if ((wa0 | wa1) == 0u) {
        out_next = out_prev;
        output_next[output] = out_next;
        out_is_u64 = true;
        output_wa[output] = solinas_zero();
        out_val = registers_read_write_from_u64(out_prev);
        output_values[output] = out_val;
        out_coeff = ra_v;
    } else {
        out_next = (wa1 != 0u) ? input_next[idx1] : input_next[idx0];
        output_next[output] = out_next;
        out_is_u64 = false;
        SolinasFp128 wa_v = registers_read_write_eval_r5_wa(wa0, wa1, luts);
        output_wa[output] = wa_v;
        out_coeff = solinas_add(ra_v, wa_v);
        SolinasFp128 v0 = (wa0 != 0u)
            ? input_values[idx0]
            : registers_read_write_from_u64(out_prev);
        SolinasFp128 v1 = (wa1 != 0u)
            ? input_values[idx1]
            : registers_read_write_from_u64(out_next);
        out_val = all(v0.limb == v1.limb) ? v0 : registers_read_write_bind(v0, v1, challenge);
        output_values[output] = out_val;
    }
}

kernel void solinas_registers_read_write_wide_transition_bind_message_cooperative(
    device const ulong* input_previous [[buffer(0)]],
    device const ulong* input_next [[buffer(1)]],
    device const SolinasFp128* input_values [[buffer(2)]],
    device const uint* input_ra [[buffer(3)]],
    device const ushort* input_wa [[buffer(4)]],
    device const SolinasFp128* input_increments [[buffer(5)]],
    device ulong* output_previous [[buffer(6)]],
    device ulong* output_next [[buffer(7)]],
    device SolinasFp128* output_values [[buffer(8)]],
    device SolinasFp128* output_ra [[buffer(9)]],
    device SolinasFp128* output_wa [[buffer(10)]],
    device SolinasFp128* output_increments [[buffer(11)]],
    constant RegistersReadWriteR5NibbleLuts& luts [[buffer(12)]],
    device const SolinasFp128* e_in [[buffer(13)]],
    device const SolinasFp128* e_out [[buffer(14)]],
    device SolinasFp128* partials [[buffer(15)]],
    constant SolinasFp128& challenge [[buffer(16)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(17)]],
    device const ushort* input_offsets [[buffer(18)]],
    device const ushort* output_offsets [[buffer(19)]],
    device uint* output_operand [[buffer(20)]],
    device const uint* input_tile_bases [[buffer(21)]],
    device const uint* output_tile_bases [[buffer(22)]],
    device const ulong* input_masks [[buffer(23)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint local_lane = lane & 7u;
    uint work = group * 32u + simdgroup * 4u + (lane >> 3u);
    SolinasFp128 lane_zero = solinas_zero();
    SolinasFp128 lane_infinity = solinas_zero();
    if (work < params.work_items) {
        ulong input_mask[4], low_mask, high_mask;
        uint input_base[4], low_output_base, high_output_base;
        registers_read_write_load_coop_4to2(
            work, local_lane, (ushort)(lane - local_lane),
            input_masks, input_tile_bases, input_offsets, output_tile_bases, output_offsets,
            input_mask, input_base, low_mask, high_mask, low_output_base, high_output_base);

        uint wp_lo = 0u, wp_hi = 0u;
        ulong remaining_mask = low_mask | high_mask;
        while (remaining_mask != 0ul) {
            ulong lane_mask = remaining_mask;
            for (uint rank = 0u; rank < local_lane; rank++) {
                lane_mask &= lane_mask - 1ul;
            }
            if (lane_mask != 0ul) {
                uint column = registers_read_write_mask_first_column(lane_mask);
                ulong bit = 1ul << column;
                ulong lower = bit - 1ul;
                bool low_present = (low_mask & bit) != 0ul;
                bool high_present = (high_mask & bit) != 0ul;
                bool low_is_u64 = true, high_is_u64 = true;
                ulong low_prev = 0ul, low_next = 0ul, high_prev = 0ul, high_next = 0ul;
                SolinasFp128 low_val = solinas_zero(), coeff_lo = solinas_zero();
                SolinasFp128 high_val = solinas_zero(), coeff_hi = solinas_zero();
                if (low_present) {
                    registers_read_write_wide_transition_half_streamed(
                        bit, lower, input_mask[0], input_mask[1], input_base[0], input_base[1],
                        low_mask, low_output_base, input_previous, input_next, input_values,
                        input_ra, input_wa, output_previous, output_next, output_values,
                        output_ra, output_wa, output_operand, params.emit_operand != 0u,
                        luts, challenge, low_is_u64, low_prev, low_next, low_val, coeff_lo, wp_lo);
                    if (low_is_u64) {
                        if (low_prev != 0ul) {
                            lane_zero = solinas_add(
                                lane_zero, solinas_half_width_mul_u64(coeff_lo, low_prev));
                        }
                    } else {
                        lane_zero = solinas_add(lane_zero, solinas_mul_wide(coeff_lo, low_val));
                    }
                }
                if (high_present) {
                    registers_read_write_wide_transition_half_streamed(
                        bit, lower, input_mask[2], input_mask[3], input_base[2], input_base[3],
                        high_mask, high_output_base, input_previous, input_next, input_values,
                        input_ra, input_wa, output_previous, output_next, output_values,
                        output_ra, output_wa, output_operand, params.emit_operand != 0u,
                        luts, challenge, high_is_u64, high_prev, high_next, high_val, coeff_hi, wp_hi);
                }
                lane_infinity = solinas_add(
                    lane_infinity,
                    registers_read_write_mixed_q_infinity(
                        low_is_u64, high_is_u64,
                        low_present ? low_prev : high_prev,
                        high_present ? high_prev : low_next,
                        low_val, high_val, coeff_lo, coeff_hi));
            }
            for (uint index = 0u; index < 8u; index++) {
                remaining_mask &= remaining_mask - 1ul;
            }
        }
        lane_zero = registers_read_write_simd_sum_sub<4u>(lane_zero);
        lane_infinity = registers_read_write_simd_sum_sub<4u>(lane_infinity);
        for (ushort off = 4u; off > 0u; off >>= 1u) {
            wp_lo |= simd_shuffle_down(wp_lo, off);
            wp_hi |= simd_shuffle_down(wp_hi, off);
        }
        if (local_lane == 0u) {
            registers_read_write_finish_coop_round(
                work, challenge,
                registers_read_write_eval_r5_wa(wp_lo & 0xffffu, wp_lo >> 16u, luts),
                registers_read_write_eval_r5_wa(wp_hi & 0xffffu, wp_hi >> 16u, luts),
                input_increments, output_increments, e_in, e_out, params.e_in_length,
                lane_zero, lane_infinity);
        }
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out, params.e_in_length, 32u,
        params.output_stride, group, lane, simdgroup,
        local_lane == 0u ? lane_zero : solinas_zero(),
        local_lane == 0u ? lane_infinity : solinas_zero());
}

kernel void solinas_registers_read_write_direct_bind_message_cooperative(
    device const ulong* input_previous [[buffer(0)]],
    device const ulong* input_next [[buffer(1)]],
    device const SolinasFp128* input_values [[buffer(2)]],
    device const SolinasFp128* input_ra [[buffer(3)]],
    device const SolinasFp128* input_wa [[buffer(4)]],
    device const SolinasFp128* input_increments [[buffer(5)]],
    device uchar* output_lengths [[buffer(6)]],
    device uchar* output_columns [[buffer(7)]],
    device ulong* output_previous [[buffer(8)]],
    device ulong* output_next [[buffer(9)]],
    device SolinasFp128* output_values [[buffer(10)]],
    device SolinasFp128* output_ra [[buffer(11)]],
    device SolinasFp128* output_wa [[buffer(12)]],
    device SolinasFp128* output_increments [[buffer(13)]],
    device const SolinasFp128* e_in [[buffer(14)]],
    device const SolinasFp128* e_out [[buffer(15)]],
    device SolinasFp128* partials [[buffer(16)]],
    constant SolinasFp128& challenge [[buffer(17)]],
    constant RegistersReadWriteSequenceParams& params [[buffer(18)]],
    device const ushort* input_offsets [[buffer(19)]],
    device const ushort* output_offsets [[buffer(20)]],
    device const SolinasFp128* operand_weights [[buffer(21)]],
    device const uint* input_tile_bases [[buffer(22)]],
    device const uint* output_tile_bases [[buffer(23)]],
    device const ulong* input_masks [[buffer(24)]],
    device const uchar* input_operand [[buffer(25)]],
    device uchar* output_operand [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SEQUENCE_SIMDGROUPS];
    uint local_lane = lane & 7u;
    uint work = group * 32u + simdgroup * 4u + (lane >> 3u);
    SolinasFp128 lane_zero = solinas_zero();
    SolinasFp128 lane_infinity = solinas_zero();
    if (work < params.work_items) {
        ulong input_mask[4], low_mask, high_mask;
        uint input_base[4], low_output_base, high_output_base;
        registers_read_write_load_coop_4to2(
            work, local_lane, (ushort)(lane - local_lane),
            input_masks, input_tile_bases, input_offsets, output_tile_bases, output_offsets,
            input_mask, input_base, low_mask, high_mask, low_output_base, high_output_base);

        SolinasFp128 wa_lo_acc = solinas_zero();
        SolinasFp128 wa_hi_acc = solinas_zero();
        bool write_columns = params.output_capacity == 0u;
        ulong remaining_mask = low_mask | high_mask;
        while (remaining_mask != 0ul) {
            ulong lane_mask = remaining_mask;
            for (uint rank = 0u; rank < local_lane; rank++) {
                lane_mask &= lane_mask - 1ul;
            }
            if (lane_mask != 0ul) {
                uint column = registers_read_write_mask_first_column(lane_mask);
                ulong bit = 1ul << column;
                ulong lower = bit - 1ul;
                bool low_present = (low_mask & bit) != 0ul;
                bool high_present = (high_mask & bit) != 0ul;
                ulong low_prev = 0ul, low_next = 0ul, high_prev = 0ul, high_next = 0ul;
                SolinasFp128 low_val = solinas_zero(), coeff_lo = solinas_zero();
                SolinasFp128 high_val = solinas_zero(), coeff_hi = solinas_zero();
                if (low_present) {
                    registers_read_write_bind_direct_half_streamed(
                        column, bit, lower,
                        input_mask[0], input_mask[1], input_base[0], input_base[1],
                        low_mask, low_output_base,
                        input_previous, input_next, input_values, input_ra, input_wa,
                        output_columns, output_previous, output_next, output_values,
                        output_ra, output_wa, input_operand, output_operand, operand_weights,
                        challenge, write_columns, low_prev, low_next, low_val, coeff_lo, wa_lo_acc);
                    lane_zero = solinas_add(lane_zero, solinas_mul_wide(coeff_lo, low_val));
                }
                if (high_present) {
                    registers_read_write_bind_direct_half_streamed(
                        column, bit, lower,
                        input_mask[2], input_mask[3], input_base[2], input_base[3],
                        high_mask, high_output_base,
                        input_previous, input_next, input_values, input_ra, input_wa,
                        output_columns, output_previous, output_next, output_values,
                        output_ra, output_wa, input_operand, output_operand, operand_weights,
                        challenge, write_columns, high_prev, high_next, high_val, coeff_hi, wa_hi_acc);
                }
                SolinasFp128 val_zero = low_present
                    ? low_val
                    : registers_read_write_from_u64(high_prev);
                SolinasFp128 val_high = high_present
                    ? high_val
                    : registers_read_write_from_u64(low_next);
                if (!all(val_zero.limb == val_high.limb)) {
                    lane_infinity = solinas_add(
                        lane_infinity,
                        solinas_mul_wide(
                            solinas_sub(coeff_hi, coeff_lo), solinas_sub(val_high, val_zero)));
                }
            }
            for (uint index = 0u; index < 8u; index++) {
                remaining_mask &= remaining_mask - 1ul;
            }
        }
        lane_zero = registers_read_write_simd_sum_sub<4u>(lane_zero);
        lane_infinity = registers_read_write_simd_sum_sub<4u>(lane_infinity);
        SolinasFp128 wa_lo_sum = registers_read_write_simd_sum_sub<4u>(wa_lo_acc);
        SolinasFp128 wa_hi_sum = registers_read_write_simd_sum_sub<4u>(wa_hi_acc);
        if (local_lane == 0u) {
            if (write_columns) {
                output_lengths[2u * work] = (uchar)registers_read_write_mask_popcount(low_mask);
                output_lengths[2u * work + 1u] = (uchar)registers_read_write_mask_popcount(high_mask);
            }
            registers_read_write_finish_coop_round(
                work, challenge, wa_lo_sum, wa_hi_sum,
                input_increments, output_increments, e_in, e_out, params.e_in_length,
                lane_zero, lane_infinity);
        }
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out, params.e_in_length, 32u,
        params.output_stride, group, lane, simdgroup,
        local_lane == 0u ? lane_zero : solinas_zero(),
        local_lane == 0u ? lane_infinity : solinas_zero());
}
