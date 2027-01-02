#define RAM_VAL_SAMPLES 4u
#define RAM_VAL_COOP_BLOCKS_PER_SIMD 4u

struct RamValPrefixParams {
    uint increment_count;
    uint live_blocks32;
    uint prefix_len;
    uint lt_lo_shift;
};

struct RamValMaterializeParams {
    uint source_elements;
    uint live_blocks32;
    uint prefix_len;
    uint lt_lo_shift;
};

struct RamValDenseParams {
    uint source_elements;
    uint lt_lo_shift;
    uint lt_is_dense;
    uint reserved;
};

constant uint ram_val_prefix_width [[function_constant(21)]];

SOLINAS_INLINE SolinasFp128 ram_val_bind(SolinasFp128 low, SolinasFp128 high, SolinasFp128 ch) {
    return solinas_add(low, solinas_mul_wide(ch, solinas_sub(high, low)));
}

SOLINAS_INLINE SolinasFp128 ram_val_simd_sum_8(SolinasFp128 value) {
    for (ushort offset = 4; offset > 0; offset >>= 1) {
        SolinasFp128 other;
        other.limb = simd_shuffle_down(value.limb, offset);
        value = solinas_add(value, other);
    }
    return value;
}

SOLINAS_INLINE SolinasFp128 ram_val_lt_value(
    uint index,
    uint lt_lo_shift,
    device const SolinasFp128* lt_lo,
    device const SolinasFp128* lt_hi,
    device const SolinasFp128* eq_hi)
{
    uint high = index >> lt_lo_shift;
    uint low = index & ((1u << lt_lo_shift) - 1u);
    return solinas_add(lt_hi[high], solinas_mul_wide(eq_hi[high], lt_lo[low]));
}

SOLINAS_INLINE SolinasFp128 ram_val_accum_inc(
    SolinasFp128 acc,
    ulong mag,
    bool is_neg,
    bool unit_weight,
    SolinasFp128 weight)
{
    SolinasFp128 term;
    term.limb = uint4((uint)mag, (uint)(mag >> 32), 0u, 0u);
    if (!unit_weight) {
        term = solinas_mul_wide(term, weight);
    }
    return is_neg ? solinas_sub(acc, term) : solinas_add(acc, term);
}

SOLINAS_INLINE SolinasFp128 ram_val_address_block(
    uint block_start,
    uint branch_width,
    uint prefix_len,
    device const uint* addresses,
    device const SolinasFp128* eq_address,
    device const SolinasFp128* cycle_weights)
{
    SolinasFp128 result = solinas_zero();
    if (block_start >= prefix_len) {
        return result;
    }
    if (branch_width == 1u) {
        uint address = addresses[block_start];
        return address != 0xffffffffu ? eq_address[address] : result;
    }
    uint limit = min(branch_width, prefix_len - block_start);
    for (uint offset = 0u; offset < limit; offset++) {
        uint address = addresses[block_start + offset];
        if (address != 0xffffffffu) {
            result = solinas_add(result, solinas_mul_wide(eq_address[address], cycle_weights[offset]));
        }
    }
    return result;
}

SOLINAS_INLINE void ram_val_accumulate_pair(
    SolinasFp128 inc_0,
    SolinasFp128 inc_1,
    SolinasFp128 ra_0,
    SolinasFp128 ra_1,
    SolinasFp128 lt_0,
    SolinasFp128 lt_1,
    thread SolinasFp128* lanes)
{
    SolinasFp128 inc_d = solinas_sub(inc_1, inc_0);
    SolinasFp128 ra_d = solinas_sub(ra_1, ra_0);
    SolinasFp128 lt_d = solinas_sub(lt_1, lt_0);
    SolinasFp128 inc_2 = solinas_add(inc_1, inc_d);
    SolinasFp128 ra_2 = solinas_add(ra_1, ra_d);
    SolinasFp128 lt_2 = solinas_add(lt_1, lt_d);
    SolinasFp128 inc_at[3] = { inc_0, inc_2, solinas_add(inc_2, inc_d) };
    SolinasFp128 ra_at[3] = { ra_0, ra_2, solinas_add(ra_2, ra_d) };
    SolinasFp128 lt_at[3] = { lt_0, lt_2, solinas_add(lt_2, lt_d) };
    for (uint s = 0u; s < 3u; s++) {
        lanes[s] = solinas_add(
            lanes[s], solinas_mul_wide(solinas_mul_wide(inc_at[s], ra_at[s]), lt_at[s]));
    }
}

SOLINAS_INLINE void ram_val_finish_group(
    thread SolinasFp128* lanes,
    device SolinasFp128* partials,
    threadgroup SolinasFp128* shared,
    uint group,
    uint groups,
    uint lane,
    uint simdgroup,
    uint simdgroups)
{
    for (uint s = 0u; s < RAM_VAL_SAMPLES; s++) {
        SolinasFp128 sum = solinas_simd_sum_32(lanes[s]);
        if (lane == 0u) {
            shared[s * simdgroups + simdgroup] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0u) {
        for (uint s = 0u; s < RAM_VAL_SAMPLES; s++) {
            SolinasFp128 sum = solinas_simd_sum_32(
                lane < simdgroups ? shared[s * simdgroups + lane] : solinas_zero());
            if (lane == 0u) {
                partials[s * groups + group] = sum;
            }
        }
    }
}

kernel void solinas_ram_val_sparse_prefix(
    device const uint* addresses [[buffer(0)]],
    device const uint* cycles_and_sign [[buffer(1)]],
    device const ulong* magnitudes [[buffer(2)]],
    device const SolinasFp128* eq_address [[buffer(3)]],
    device const SolinasFp128* cycle_weights [[buffer(4)]],
    device const SolinasFp128* lt_lo [[buffer(5)]],
    device const SolinasFp128* lt_hi [[buffer(6)]],
    device const SolinasFp128* eq_hi [[buffer(7)]],
    device SolinasFp128* partials [[buffer(8)]],
    constant RamValPrefixParams& params [[buffer(9)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[RAM_VAL_SAMPLES] = {
        solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()
    };
    uint gid = group * threads + thread_index;
    uint groups = (params.increment_count + threads - 1u) / threads;
    if (gid < params.increment_count) {
        uint shift = ram_val_prefix_width == 1u ? 1u : (ram_val_prefix_width == 2u ? 2u : 3u);
        uint parent = (cycles_and_sign[gid] & 0x7fffffffu) >> shift;
        bool leader = (gid == 0u)
            || ((cycles_and_sign[gid - 1u] & 0x7fffffffu) >> shift) != parent;
        if (leader) {
            uint parent_start = parent << shift;
            uint child_start = parent_start + ram_val_prefix_width;
            uint parent_end = parent_start + 2u * ram_val_prefix_width;
            SolinasFp128 inc_0 = solinas_zero();
            SolinasFp128 inc_1 = solinas_zero();
            bool unit_weight = (ram_val_prefix_width == 1u);
            for (uint cursor = gid; cursor < params.increment_count; cursor++) {
                uint cur_cs = cycles_and_sign[cursor];
                uint record_cycle = cur_cs & 0x7fffffffu;
                if (record_cycle >= parent_end) {
                    break;
                }
                bool is_neg = (cur_cs >> 31) != 0u;
                if (record_cycle < child_start) {
                    inc_0 = ram_val_accum_inc(
                        inc_0, magnitudes[cursor], is_neg, unit_weight,
                        cycle_weights[record_cycle - parent_start]);
                } else {
                    inc_1 = ram_val_accum_inc(
                        inc_1, magnitudes[cursor], is_neg, unit_weight,
                        cycle_weights[record_cycle - child_start]);
                }
            }
            SolinasFp128 ra_0 = ram_val_address_block(
                parent_start, ram_val_prefix_width, params.prefix_len, addresses, eq_address, cycle_weights);
            SolinasFp128 ra_1 = ram_val_address_block(
                child_start, ram_val_prefix_width, params.prefix_len, addresses, eq_address, cycle_weights);
            uint lt_index = 2u * parent;
            SolinasFp128 lt_0 = ram_val_lt_value(lt_index, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
            SolinasFp128 lt_1 = ram_val_lt_value(lt_index + 1u, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
            ram_val_accumulate_pair(inc_0, inc_1, ra_0, ra_1, lt_0, lt_1, lanes);
        }
    }
    ram_val_finish_group(lanes, partials, shared, group, groups, lane, simdgroup, threads / 32u);
}

kernel void solinas_ram_val_materialize_width_8(
    device const uint* addresses [[buffer(0)]],
    device const uint* cycles_and_sign [[buffer(1)]],
    device const ulong* magnitudes [[buffer(2)]],
    device const uint* block32_offsets [[buffer(3)]],
    device const SolinasFp128* eq_address [[buffer(4)]],
    device const SolinasFp128* cycle_weights [[buffer(5)]],
    device const SolinasFp128* lt_lo [[buffer(6)]],
    device const SolinasFp128* lt_hi [[buffer(7)]],
    device const SolinasFp128* eq_hi [[buffer(8)]],
    device SolinasFp128* dense [[buffer(9)]],
    device SolinasFp128* partials [[buffer(10)]],
    constant RamValMaterializeParams& params [[buffer(11)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    threadgroup SolinasFp128* tg_inc [[threadgroup(1)]],
    threadgroup uint* tg_bkt [[threadgroup(2)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    (void)thread_index;
    SolinasFp128 lanes[RAM_VAL_SAMPLES] = {
        solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()
    };
    uint simdgroups = threads / 32u;
    uint total_blocks32 = params.source_elements / 4u;
    uint blocks_per_group = simdgroups * RAM_VAL_COOP_BLOCKS_PER_SIMD;
    uint groups = (total_blocks32 + blocks_per_group - 1u) / blocks_per_group;
    uint base_b32 = (group * simdgroups + simdgroup) * RAM_VAL_COOP_BLOCKS_PER_SIMD;
    uint sg_base = simdgroup * 32u;
    SolinasFp128 weight_lane = cycle_weights[lane & 7u];
    ushort gather_lane = (ushort)(8u * (lane & 3u));

    for (uint step = 0u; step < RAM_VAL_COOP_BLOCKS_PER_SIMD; step++) {
        uint b32 = base_b32 + step;
        if (b32 >= total_blocks32) {
            break;
        }
        SolinasFp128 inc_q = solinas_zero();
        SolinasFp128 ra_q = solinas_zero();
        uint count = 0u;

        if (b32 < params.live_blocks32) {
            uint block_base = b32 << 5u;
            uint cycle = block_base + lane;
            SolinasFp128 ra_term = solinas_zero();
            if (cycle < params.prefix_len) {
                uint addr = addresses[cycle];
                if (addr != 0xffffffffu) {
                    ra_term = solinas_mul_wide(eq_address[addr], weight_lane);
                }
            }
            ra_q.limb = simd_shuffle(ram_val_simd_sum_8(ra_term).limb, gather_lane);

            uint start = block32_offsets[b32];
            count = block32_offsets[b32 + 1u] - start;
            if (count > 0u) {
                if (lane < count) {
                    uint cursor = start + lane;
                    uint cs = cycles_and_sign[cursor];
                    uint off = (cs & 0x7fffffffu) - block_base;
                    tg_inc[sg_base + lane] = ram_val_accum_inc(
                        solinas_zero(), magnitudes[cursor], (cs >> 31) != 0u, false,
                        cycle_weights[off & 7u]);
                    tg_bkt[sg_base + lane] = off >> 3u;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                if (lane < 4u) {
                    for (uint i = 0u; i < count; i++) {
                        if (tg_bkt[sg_base + i] == lane) {
                            inc_q = solinas_add(inc_q, tg_inc[sg_base + i]);
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        uint out_idx = (b32 << 2u) + lane;
        if (lane < 4u) {
            dense[out_idx] = inc_q;
            dense[params.source_elements + out_idx] = ra_q;
        }
        if (count > 0u) {
            SolinasFp128 inc_hi, ra_hi;
            inc_hi.limb = simd_shuffle_down(inc_q.limb, 1u);
            ra_hi.limb = simd_shuffle_down(ra_q.limb, 1u);
            if (lane < 4u && (lane & 1u) == 0u) {
                SolinasFp128 lt_0 = ram_val_lt_value(out_idx, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
                SolinasFp128 lt_1 = ram_val_lt_value(out_idx + 1u, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
                ram_val_accumulate_pair(inc_q, inc_hi, ra_q, ra_hi, lt_0, lt_1, lanes);
            }
        }
    }
    ram_val_finish_group(lanes, partials, shared, group, groups, lane, simdgroup, simdgroups);
}

kernel void solinas_ram_val_dense_transition(
    device const SolinasFp128* source [[buffer(0)]],
    device SolinasFp128* destination [[buffer(1)]],
    device const SolinasFp128* lt_lo [[buffer(2)]],
    device const SolinasFp128* lt_hi [[buffer(3)]],
    device const SolinasFp128* eq_hi [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant SolinasFp128& challenge [[buffer(6)]],
    constant RamValDenseParams& params [[buffer(7)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    SolinasFp128 lanes[RAM_VAL_SAMPLES] = {
        solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()
    };
    uint pair = group * threads + thread_index;
    uint pairs = params.source_elements / 4u;
    uint dst_elems = params.source_elements / 2u;
    if (pair < pairs) {
        uint src_inc = 4u * pair;
        SolinasFp128 inc_0 = ram_val_bind(source[src_inc], source[src_inc + 1u], challenge);
        SolinasFp128 inc_1 = ram_val_bind(source[src_inc + 2u], source[src_inc + 3u], challenge);
        destination[2u * pair] = inc_0;
        destination[2u * pair + 1u] = inc_1;

        uint src_ra = params.source_elements + 4u * pair;
        SolinasFp128 ra_0 = ram_val_bind(source[src_ra], source[src_ra + 1u], challenge);
        SolinasFp128 ra_1 = ram_val_bind(source[src_ra + 2u], source[src_ra + 3u], challenge);
        destination[dst_elems + 2u * pair] = ra_0;
        destination[dst_elems + 2u * pair + 1u] = ra_1;

        uint lt_idx = 2u * pair;
        SolinasFp128 lt_0 = params.lt_is_dense != 0u
            ? lt_hi[lt_idx]
            : ram_val_lt_value(lt_idx, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
        SolinasFp128 lt_1 = params.lt_is_dense != 0u
            ? lt_hi[lt_idx + 1u]
            : ram_val_lt_value(lt_idx + 1u, params.lt_lo_shift, lt_lo, lt_hi, eq_hi);
        ram_val_accumulate_pair(inc_0, inc_1, ra_0, ra_1, lt_0, lt_1, lanes);
    }
    ram_val_finish_group(
        lanes, partials, shared, group, (pairs + threads - 1u) / threads, lane, simdgroup, threads / 32u);
}
