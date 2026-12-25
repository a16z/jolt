// Concatenate after fp128.metal and simd_reduce.metal.

#define REGISTERS_READ_WRITE_SIMD_WIDTH 32u
#define REGISTERS_READ_WRITE_THREADS 256u
#define REGISTERS_READ_WRITE_SIMDGROUPS \
    (REGISTERS_READ_WRITE_THREADS / REGISTERS_READ_WRITE_SIMD_WIDTH)
#define REGISTERS_READ_WRITE_NO_REGISTER 255u

constant bool registers_read_write_remap_enabled [[function_constant(2)]];

struct PackedRegisterCycleRow {
    ulong rs1_value;
    ulong rs2_value;
    ulong rd_pre_value;
    ulong rd_post_value;
    uchar rs1_index;
    uchar rs2_index;
    uchar rd_index;
    uchar padding[5];
};

struct PackedRegisterTile64 {
    uint indices[64];
    ulong2 rd[64];
    ulong rs[128];
};

struct RegistersReadWriteFirstMessageParams {
    uint row_count;
    uint pair_count;
    uint output_stride;
    uint e_in_length;
};

struct RegistersReadWriteReductionParams {
    uint input_count;
    uint output_count;
    uint columns;
    uint reserved;
};

struct RegistersReadWriteSignedU64 {
    ulong magnitude;
    bool negative;
};

struct RegistersReadWriteRowIndices {
    uchar rs1;
    uchar rs2;
    uchar rd;
};

struct RegistersReadWriteWide224 {
    uint limb[7];
};

SOLINAS_INLINE SolinasFp128 registers_read_write_bind(
    SolinasFp128 low,
    SolinasFp128 high,
    SolinasFp128 challenge)
{
    return solinas_add(low, solinas_mul_wide(challenge, solinas_sub(high, low)));
}

SOLINAS_INLINE SolinasFp128 registers_read_write_from_u64(ulong value) {
    return {{(uint)value, (uint)(value >> 32), 0u, 0u}};
}

SOLINAS_INLINE uchar registers_read_write_remap_index(
    uchar index,
    device const uchar* register_map)
{
    if (index == REGISTERS_READ_WRITE_NO_REGISTER) {
        return index;
    }
    return registers_read_write_remap_enabled ? register_map[uint(index)] : index;
}

SOLINAS_INLINE uint registers_read_write_load_index_word_packed(
    uint row_index,
    device const uchar* packed_rows)
{
    return ((device const PackedRegisterTile64*)packed_rows)[(ulong)(row_index >> 6u)]
        .indices[row_index & 63u];
}

SOLINAS_INLINE ulong registers_read_write_load_rs_value(
    uint row_index,
    bool take_rs1,
    device const uchar* packed_rows)
{
    uint local = row_index & 63u;
    uint rs_slot = (take_rs1 ? 0u : 64u) + (((local & 3u) << 4u) | (local >> 2u));
    return ((device const PackedRegisterTile64*)packed_rows)[(ulong)(row_index >> 6u)].rs[rs_slot];
}

SOLINAS_INLINE void registers_read_write_load_rd_pair(
    uint row_index,
    device const uchar* packed_rows,
    thread ulong& pre_out,
    thread ulong& post_out)
{
    uint local = row_index & 63u;
    ulong2 pair = ((device const PackedRegisterTile64*)packed_rows)[(ulong)(row_index >> 6u)]
        .rd[((local & 1u) << 5u) | (local >> 1u)];
    pre_out = pair.x;
    post_out = pair.y;
}

SOLINAS_INLINE RegistersReadWriteRowIndices registers_read_write_load_row_indices(
    uint row_index,
    uint row_count,
    device const uchar* packed_rows,
    device const uchar* register_map)
{
    if (row_index >= row_count) {
        return {
            REGISTERS_READ_WRITE_NO_REGISTER,
            REGISTERS_READ_WRITE_NO_REGISTER,
            REGISTERS_READ_WRITE_NO_REGISTER,
        };
    }
    uint word = registers_read_write_load_index_word_packed(row_index, packed_rows);
    return {
        registers_read_write_remap_index(uchar(word & 0xffu), register_map),
        registers_read_write_remap_index(uchar((word >> 8u) & 0xffu), register_map),
        registers_read_write_remap_index(uchar((word >> 16u) & 0xffu), register_map),
    };
}

SOLINAS_INLINE RegistersReadWriteWide224 registers_read_write_u224_from_u64(ulong v) {
    return {{(uint)v, (uint)(v >> 32), 0u, 0u, 0u, 0u, 0u}};
}

SOLINAS_INLINE void registers_read_write_u224_mac_u64(
    thread RegistersReadWriteWide224& acc,
    SolinasFp128 w,
    ulong v)
{
    if (v == 0ul) {
        return;
    }
    uint v_lo = (uint)v;
    uint v_hi = (uint)(v >> 32);

    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; i++) {
        ulong word = (ulong)w.limb[i] * (ulong)v_lo + (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    ulong tail = (ulong)acc.limb[4] + carry;
    acc.limb[4] = (uint)tail;
    tail = (ulong)acc.limb[5] + (tail >> 32);
    acc.limb[5] = (uint)tail;
    acc.limb[6] += (uint)(tail >> 32);

    if (v_hi != 0u) {
        carry = 0ul;
        for (uint i = 0u; i < 4u; i++) {
            ulong word = (ulong)w.limb[i] * (ulong)v_hi + (ulong)acc.limb[i + 1u] + carry;
            acc.limb[i + 1u] = (uint)word;
            carry = word >> 32;
        }
        tail = (ulong)acc.limb[5] + carry;
        acc.limb[5] = (uint)tail;
        acc.limb[6] += (uint)(tail >> 32);
    }
}

SOLINAS_INLINE void registers_read_write_u224_mac_signed_diff_u64(
    thread RegistersReadWriteWide224& acc,
    SolinasFp128 w_pos,
    SolinasFp128 w_neg,
    ulong high_v,
    ulong low_v)
{
    if (high_v == low_v) {
        return;
    }
    bool neg = high_v < low_v;
    ulong mag = neg ? (low_v - high_v) : (high_v - low_v);
    registers_read_write_u224_mac_u64(acc, neg ? w_neg : w_pos, mag);
}

// Reduces acc < 2^215 mod (2^128 - SOLINAS_OFFSET); every caller stays below 2^200.
SOLINAS_INLINE SolinasFp128 registers_read_write_reduce_u224(
    RegistersReadWriteWide224 acc)
{
    SolinasFp128 folded;
    ulong carry = 0ul;
    for (uint i = 0u; i < 3u; i++) {
        ulong word = (ulong)acc.limb[i + 4u] * (ulong)SOLINAS_OFFSET
            + (ulong)acc.limb[i] + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }
    ulong word = (ulong)acc.limb[3] + carry;
    folded.limb[3] = (uint)word;
    carry = (word >> 32) * (ulong)SOLINAS_OFFSET;
    for (uint i = 0u; i < 4u; i++) {
        word = (ulong)folded.limb[i] + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }
    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(corrected.carry != 0u, corrected.value, folded);
}

kernel void solinas_registers_read_write_reduce(
    device const SolinasFp128* input [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant RegistersReadWriteReductionParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    for (uint column = 0u; column < params.columns; column++) {
        SolinasFp128 value = gid < params.input_count
            ? input[column * params.input_count + gid]
            : solinas_zero();
        value = solinas_simd_sum_32(value);
        if (lane == 0u && gid / 32u < params.output_count) {
            output[column * params.output_count + gid / 32u] = value;
        }
    }
}

SOLINAS_INLINE uint registers_read_write_mask_popcount(ulong mask) {
    return popcount((uint)mask) + popcount((uint)(mask >> 32u));
}

SOLINAS_INLINE uint registers_read_write_mask_first_column(ulong mask) {
    uint low = (uint)mask;
    return low != 0u ? ctz(low) : 32u + ctz((uint)(mask >> 32u));
}

template <ushort START>
SOLINAS_INLINE SolinasFp128 registers_read_write_simd_sum_sub(SolinasFp128 value) {
    for (ushort offset = START; offset > 0u; offset >>= 1u) {
        SolinasFp128 other;
        other.limb = simd_shuffle_down(value.limb, offset);
        value = solinas_add(value, other);
    }
    return value;
}

SOLINAS_INLINE SolinasFp128 registers_read_write_increment(PackedRegisterCycleRow row) {
    if (row.rd_index == REGISTERS_READ_WRITE_NO_REGISTER) {
        return solinas_zero();
    }
    if (row.rd_post_value >= row.rd_pre_value) {
        return registers_read_write_from_u64(row.rd_post_value - row.rd_pre_value);
    }
    return solinas_sub(
        solinas_zero(),
        registers_read_write_from_u64(row.rd_pre_value - row.rd_post_value));
}

SOLINAS_INLINE SolinasFp128 registers_read_write_read_coefficient(
    uint mask,
    SolinasFp128 gamma,
    SolinasFp128 gamma_sq)
{
    if (mask == 1u) { return gamma; }
    if (mask == 2u) { return gamma_sq; }
    if (mask == 3u) { return solinas_add(gamma, gamma_sq); }
    return solinas_zero();
}

SOLINAS_INLINE RegistersReadWriteSignedU64 registers_read_write_signed_delta(
    ulong high,
    ulong low)
{
    bool negative = high < low;
    return {negative ? low - high : high - low, negative};
}

SOLINAS_INLINE SolinasFp128 registers_read_write_thread_weight(
    uint work,
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    uint e_in_length,
    uint work_per_group)
{
    if (e_in_length >= work_per_group) {
        return e_in[work & (e_in_length - 1u)];
    }
    uint in_bits = ctz(e_in_length);
    return solinas_mul_wide(e_out[work >> in_bits], e_in[work & (e_in_length - 1u)]);
}

SOLINAS_INLINE void registers_read_write_store_partial_factored(
    device SolinasFp128* partials,
    threadgroup SolinasFp128* zero_sums,
    threadgroup SolinasFp128* infinity_sums,
    device const SolinasFp128* e_out,
    uint e_in_length,
    uint work_per_group,
    uint output_stride,
    uint group,
    uint lane,
    uint simdgroup,
    SolinasFp128 q_zero,
    SolinasFp128 q_infinity)
{
    q_zero = solinas_simd_sum_32(q_zero);
    q_infinity = solinas_simd_sum_32(q_infinity);
    if (lane == 0u) {
        zero_sums[simdgroup] = q_zero;
        infinity_sums[simdgroup] = q_infinity;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        q_zero = lane < REGISTERS_READ_WRITE_SIMDGROUPS ? zero_sums[lane] : solinas_zero();
        q_infinity = lane < REGISTERS_READ_WRITE_SIMDGROUPS ? infinity_sums[lane] : solinas_zero();
        q_zero = solinas_simd_sum_32(q_zero);
        q_infinity = solinas_simd_sum_32(q_infinity);
        if (lane == 0u) {
            if (e_in_length >= work_per_group) {
                uint in_bits = ctz(e_in_length);
                SolinasFp128 eo = e_out[(group * work_per_group) >> in_bits];
                q_zero = solinas_mul_wide(eo, q_zero);
                q_infinity = solinas_mul_wide(eo, q_infinity);
            }
            partials[group] = q_zero;
            partials[output_stride + group] = q_infinity;
        }
    }
}

SOLINAS_INLINE void registers_read_write_store_geometry(
    uint count,
    ulong mask,
    device uint* geometry_counts,
    device ushort* geometry_offsets,
    device ulong* geometry_masks,
    threadgroup uint* count_sums,
    uint group,
    uint item,
    bool valid,
    uint tid,
    uint lane,
    uint simdgroup)
{
    uint local_offset = simd_prefix_exclusive_sum(count);
    uint simd_count = simd_sum(count);
    if (lane == 0u) {
        count_sums[simdgroup] = simd_count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint cursor = 0u;
        for (uint index = 0u; index < REGISTERS_READ_WRITE_SIMDGROUPS; index++) {
            uint group_count = count_sums[index];
            count_sums[index] = cursor;
            cursor += group_count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (valid) {
        geometry_offsets[item] = (ushort)(count_sums[simdgroup] + local_offset);
        geometry_masks[item] = mask;
    }
    if (simdgroup + 1u == REGISTERS_READ_WRITE_SIMDGROUPS && lane == 0u) {
        geometry_counts[group] = count_sums[simdgroup] + simd_count;
    }
}

SOLINAS_INLINE void registers_read_write_first_message_terms(
    PackedRegisterCycleRow low,
    PackedRegisterCycleRow high,
    SolinasFp128 gamma,
    SolinasFp128 gamma_sq,
    thread SolinasFp128& q_zero,
    thread SolinasFp128& q_infinity)
{
    if (low.rs1_index != REGISTERS_READ_WRITE_NO_REGISTER && low.rs1_value != 0ul) {
        q_zero = solinas_add(q_zero, solinas_half_width_mul_u64(gamma, low.rs1_value));
    }
    if (low.rs2_index != REGISTERS_READ_WRITE_NO_REGISTER && low.rs2_value != 0ul) {
        q_zero = solinas_add(q_zero, solinas_half_width_mul_u64(gamma_sq, low.rs2_value));
    }
    // Between consecutive cycles `low` and `high`, only `low.rd_index` can
    // change value (`value_delta == 0` for all other columns).
    if (low.rd_index != REGISTERS_READ_WRITE_NO_REGISTER) {
        q_zero = solinas_add(q_zero, registers_read_write_from_u64(low.rd_post_value));
        if (low.rd_post_value != low.rd_pre_value) {
            uchar rd = low.rd_index;
            uint low_rm = uint(low.rs1_index == rd) | (uint(low.rs2_index == rd) << 1u);
            uint high_rm = uint(high.rs1_index == rd) | (uint(high.rs2_index == rd) << 1u);
            if (low_rm != high_rm) {
                SolinasFp128 ra_slope = solinas_sub(
                    registers_read_write_read_coefficient(high_rm, gamma, gamma_sq),
                    registers_read_write_read_coefficient(low_rm, gamma, gamma_sq));
                RegistersReadWriteSignedU64 write_delta =
                    registers_read_write_signed_delta(low.rd_post_value, low.rd_pre_value);
                q_infinity = solinas_add(
                    q_infinity,
                    solinas_half_width_mul_signed_u64(
                        ra_slope, write_delta.magnitude, write_delta.negative));
            }
        }
    }
    if (high.rd_index != REGISTERS_READ_WRITE_NO_REGISTER && high.rd_index != low.rd_index) {
        q_infinity = low.rd_index == REGISTERS_READ_WRITE_NO_REGISTER
            ? solinas_add(q_infinity, registers_read_write_increment(high))
            : solinas_sub(q_infinity, registers_read_write_increment(low));
    }
}

kernel void solinas_registers_read_write_first_message_intersection(
    device const uchar* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant RegistersReadWriteFirstMessageParams& params [[buffer(4)]],
    constant SolinasFp128& gamma [[buffer(5)]],
    constant SolinasFp128& gamma_sq [[buffer(6)]],
    device const uchar* register_map [[buffer(26)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 zero_sums[REGISTERS_READ_WRITE_SIMDGROUPS];
    threadgroup SolinasFp128 infinity_sums[REGISTERS_READ_WRITE_SIMDGROUPS];
    uint pair = group * REGISTERS_READ_WRITE_THREADS + tid;
    SolinasFp128 q_zero = solinas_zero();
    SolinasFp128 q_infinity = solinas_zero();
    if (pair < params.pair_count) {
        uint low_index = 2u * pair;
        uint high_index = low_index + 1u;
        PackedRegisterCycleRow low = {
            0ul, 0ul, 0ul, 0ul,
            REGISTERS_READ_WRITE_NO_REGISTER,
            REGISTERS_READ_WRITE_NO_REGISTER,
            REGISTERS_READ_WRITE_NO_REGISTER,
            {255u, 255u, 255u, 255u, 255u},
        };
        PackedRegisterCycleRow high = low;
        if (low_index < params.row_count) {
            device const PackedRegisterTile64& tile =
                ((device const PackedRegisterTile64*)rows)[(ulong)(pair >> 5u)];
            uint pair_in_tile = pair & 31u;
            uint2 idx_pair = ((device const uint2*)tile.indices)[pair_in_tile];
            uint low_w = idx_pair.x;
            uchar raw_l_rs1 = uchar(low_w & 0xffu);
            uchar raw_l_rs2 = uchar((low_w >> 8u) & 0xffu);
            uchar raw_l_rd = uchar((low_w >> 16u) & 0xffu);
            low.rs1_index = registers_read_write_remap_index(raw_l_rs1, register_map);
            low.rs2_index = registers_read_write_remap_index(raw_l_rs2, register_map);
            low.rd_index = registers_read_write_remap_index(raw_l_rd, register_map);
            uint rs_even_slot = ((pair_in_tile & 1u) << 5u) | (pair_in_tile >> 1u);
            if (raw_l_rs1 != REGISTERS_READ_WRITE_NO_REGISTER) {
                low.rs1_value = tile.rs[rs_even_slot];
            }
            if (raw_l_rs2 != REGISTERS_READ_WRITE_NO_REGISTER) {
                low.rs2_value = tile.rs[64u + rs_even_slot];
            }
            if (raw_l_rd != REGISTERS_READ_WRITE_NO_REGISTER) {
                ulong2 rd_pair = tile.rd[pair_in_tile];
                low.rd_pre_value = rd_pair.x;
                low.rd_post_value = rd_pair.y;
            }
            if (high_index < params.row_count) {
                uint high_w = idx_pair.y;
                uchar raw_h_rd = uchar((high_w >> 16u) & 0xffu);
                high.rs1_index = registers_read_write_remap_index(uchar(high_w & 0xffu), register_map);
                high.rs2_index = registers_read_write_remap_index(uchar((high_w >> 8u) & 0xffu), register_map);
                high.rd_index = registers_read_write_remap_index(raw_h_rd, register_map);
                // `high.rd_pre/post` is only used when `low` has no write and `high` does.
                if (raw_l_rd == REGISTERS_READ_WRITE_NO_REGISTER
                    && raw_h_rd != REGISTERS_READ_WRITE_NO_REGISTER) {
                    ulong2 rd_pair = tile.rd[32u + pair_in_tile];
                    high.rd_pre_value = rd_pair.x;
                    high.rd_post_value = rd_pair.y;
                }
            }
        }
        registers_read_write_first_message_terms(low, high, gamma, gamma_sq, q_zero, q_infinity);
        SolinasFp128 weight = registers_read_write_thread_weight(
            pair, e_in, e_out, params.e_in_length, REGISTERS_READ_WRITE_THREADS);
        q_zero = solinas_mul_wide(weight, q_zero);
        q_infinity = solinas_mul_wide(weight, q_infinity);
    }
    registers_read_write_store_partial_factored(
        partials, zero_sums, infinity_sums, e_out,
        params.e_in_length, REGISTERS_READ_WRITE_THREADS,
        params.output_stride, group, lane, simdgroup, q_zero, q_infinity);
}
