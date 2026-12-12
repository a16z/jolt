SOLINAS_INLINE SolinasFp128 bytecode_half_width_mul_u32(
    SolinasFp128 lhs,
    uint rhs)
{
    ulong r = (ulong)rhs;
    ulong w0 = (ulong)lhs.limb[0] * r;
    ulong w1 = (ulong)lhs.limb[1] * r + (w0 >> 32);
    ulong w2 = (ulong)lhs.limb[2] * r + (w1 >> 32);
    ulong w3 = (ulong)lhs.limb[3] * r + (w2 >> 32);
    SolinasSum160 acc;
    acc.limb[0] = (uint)w0;
    acc.limb[1] = (uint)w1;
    acc.limb[2] = (uint)w2;
    acc.limb[3] = (uint)w3;
    acc.limb[4] = (uint)(w3 >> 32);
    return solinas_reduce_sum160(acc);
}

SOLINAS_INLINE SolinasFp128 bytecode_address_major_signed_product(
    SolinasFp128 coefficient,
    ulong magnitude,
    bool negative)
{
    if ((magnitude >> 32) == 0ul) {
        SolinasFp128 pos = bytecode_half_width_mul_u32(coefficient, (uint)magnitude);
        return negative ? solinas_sub(solinas_zero(), pos) : pos;
    }
    return solinas_half_width_mul_signed_u64(coefficient, magnitude, negative);
}

#define BYTECODE_SAME_POINT_SOA6_WORDS 6u
#define BYTECODE_SAME_POINT_EMPTY_TAG 0xffffffffu
#define BYTECODE_MULTI_POINT_MAX_POINTS 6u
#define BYTECODE_MULTI_POINT_SOA5_WORDS 5u

// 2-pair decoupled 6-word SoA atomic add (w0, w1, w2, w3, c1_u32, c3_u32).
// Overflow-free up to 2^30 rows per shard (enforced on host).
SOLINAS_INLINE void bytecode_same_point_soa6_add_dev(
    device atomic_uint* buf,
    ulong stride,
    ulong idx,
    SolinasFp128 value)
{
    uint p0 = atomic_fetch_add_explicit(&buf[0ul * stride + idx], value.limb.x, memory_order_relaxed);
    uint p2 = atomic_fetch_add_explicit(&buf[2ul * stride + idx], value.limb.z, memory_order_relaxed);
    uint c0 = (uint)(p0 > 0xffffffffu - value.limb.x);
    uint c2 = (uint)(p2 > 0xffffffffu - value.limb.z);
    ulong a1 = (ulong)value.limb.y + (ulong)c0;
    ulong a3 = (ulong)value.limb.w + (ulong)c2;
    uint l1 = (uint)a1;
    uint l3 = (uint)a3;
    uint p1 = atomic_fetch_add_explicit(&buf[1ul * stride + idx], l1, memory_order_relaxed);
    uint p3 = atomic_fetch_add_explicit(&buf[3ul * stride + idx], l3, memory_order_relaxed);
    uint c1 = (uint)(a1 >> 32) | (uint)(p1 > 0xffffffffu - l1);
    uint c3 = (uint)(a3 >> 32) | (uint)(p3 > 0xffffffffu - l3);
    if (c1 != 0u) atomic_fetch_add_explicit(&buf[4ul * stride + idx], c1, memory_order_relaxed);
    if (c3 != 0u) atomic_fetch_add_explicit(&buf[5ul * stride + idx], c3, memory_order_relaxed);
}

SOLINAS_INLINE SolinasFp128 bytecode_same_point_soa6_reduce_dev(
    device const atomic_uint* buf,
    ulong stride,
    ulong idx)
{
    uint w0 = atomic_load_explicit(&buf[0ul * stride + idx], memory_order_relaxed);
    uint w1 = atomic_load_explicit(&buf[1ul * stride + idx], memory_order_relaxed);
    uint w2 = atomic_load_explicit(&buf[2ul * stride + idx], memory_order_relaxed);
    uint w3 = atomic_load_explicit(&buf[3ul * stride + idx], memory_order_relaxed);
    uint c1 = atomic_load_explicit(&buf[4ul * stride + idx], memory_order_relaxed);
    uint c3 = atomic_load_explicit(&buf[5ul * stride + idx], memory_order_relaxed);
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

struct BytecodeMultiPointParams {
    uint row_begin;
    uint row_end;
    uint first_block;
    uint num_blocks;
    uint e_in_length;
    uint addresses;
    uint num_shards;
    uint num_tgs;
    uint num_points;
    uint num_tables;
    uint point_tables;
    uint word_offset;
    uint tg_slots;
};

SOLINAS_INLINE void bytecode_multi_point_accumulate_row(
    ulong pc64,
    ulong mag,
    bool neg,
    uint inner,
    thread const SolinasFp128* outer,
    device const SolinasFp128* e_in,
    threadgroup atomic_uint* tg_tag,
    threadgroup atomic_uint* tg_tables,
    device atomic_uint* dev_tables,
    device atomic_uint* status,
    constant BytecodeMultiPointParams& params,
    ulong stride,
    ulong shard_off,
    thread uint& largest_pc)
{
    if (pc64 >= (ulong)params.addresses) {
        if (pc64 <= 0xfffffffful) {
            atomic_fetch_or_explicit(&status[0], 1u, memory_order_relaxed);
            largest_pc = max(largest_pc, (uint)pc64);
        } else {
            atomic_fetch_or_explicit(&status[0], 2u, memory_order_relaxed);
        }
        return;
    }
    uint pc = (uint)pc64;
    largest_pc = max(largest_pc, pc);

    uint tg_slots = params.tg_slots;
    uint slot = pc & (tg_slots - 1u);
    uint tag = atomic_load_explicit(&tg_tag[slot], memory_order_relaxed);
    if (tag == BYTECODE_SAME_POINT_EMPTY_TAG) {
        uint expected = BYTECODE_SAME_POINT_EMPTY_TAG;
        if (atomic_compare_exchange_weak_explicit(
                &tg_tag[slot], &expected, pc, memory_order_relaxed, memory_order_relaxed)) {
            tag = pc;
        } else {
            tag = expected;
        }
    }

    bool in_tg = (tag == pc);
    ulong index = shard_off + (ulong)pc;
    uint table = 0u;
    for (uint p = 0u; p < BYTECODE_MULTI_POINT_MAX_POINTS; p++) {
        if (p >= params.num_points) {
            break;
        }
        uint wanted = (params.point_tables >> (2u * p)) & 3u;
        SolinasFp128 base_val = e_in[p * params.e_in_length + inner];
        if (!in_tg) {
            base_val = solinas_mul_wide(outer[p], base_val);
        }
        for (uint bit = 1u; bit <= 2u; bit <<= 1u) {
            if ((wanted & bit) == 0u) {
                continue;
            }
            if (bit == 1u || mag != 0ul) {
                SolinasFp128 val = (bit == 1u)
                    ? base_val
                    : bytecode_address_major_signed_product(base_val, mag, neg);
                if (in_tg) {
                    solinas_soa5_add_tg(
                        tg_tables + table * BYTECODE_MULTI_POINT_SOA5_WORDS * tg_slots,
                        tg_slots, slot, val.limb.x, val.limb.y, val.limb.z, val.limb.w, 0u);
                } else {
                    bytecode_same_point_soa6_add_dev(
                        dev_tables + (ulong)table * (ulong)BYTECODE_SAME_POINT_SOA6_WORDS * stride,
                        stride, index, val);
                }
            }
            table++;
        }
    }
}

SOLINAS_INLINE void bytecode_multi_point_flush_block(
    thread const SolinasFp128* outer,
    threadgroup atomic_uint* tg_tag,
    threadgroup atomic_uint* tg_tables,
    device atomic_uint* dev_tables,
    constant BytecodeMultiPointParams& params,
    ulong stride,
    ulong shard_off,
    uint tid,
    uint threads)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tg_slots = params.tg_slots;
    for (uint s = tid; s < tg_slots; s += threads) {
        uint pc = atomic_load_explicit(&tg_tag[s], memory_order_relaxed);
        if (pc == BYTECODE_SAME_POINT_EMPTY_TAG) {
            continue;
        }
        atomic_store_explicit(&tg_tag[s], BYTECODE_SAME_POINT_EMPTY_TAG, memory_order_relaxed);
        ulong index = shard_off + (ulong)pc;
        uint table = 0u;
        for (uint p = 0u; p < BYTECODE_MULTI_POINT_MAX_POINTS; p++) {
            if (p >= params.num_points) {
                break;
            }
            uint wanted = (params.point_tables >> (2u * p)) & 3u;
            for (uint bit = 1u; bit <= 2u; bit <<= 1u) {
                if ((wanted & bit) == 0u) {
                    continue;
                }
                SolinasFp128 total = solinas_soa5_reduce_tg(
                    tg_tables + table * BYTECODE_MULTI_POINT_SOA5_WORDS * tg_slots,
                    tg_slots, s, true);
                if ((total.limb.x | total.limb.y | total.limb.z | total.limb.w) != 0u) {
                    bytecode_same_point_soa6_add_dev(
                        dev_tables + (ulong)table * (ulong)BYTECODE_SAME_POINT_SOA6_WORDS * stride,
                        stride, index, solinas_mul_wide(outer[p], total));
                }
                table++;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

SOLINAS_INLINE void bytecode_multi_point_run(
    bool use_columns,
    device const ulong* rows,
    device const uint* packed,
    device const ulong* magnitudes,
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    device atomic_uint* dev_tables,
    device atomic_uint* status,
    constant BytecodeMultiPointParams& params,
    threadgroup atomic_uint* tg_mem,
    uint tid,
    uint tg_id,
    uint threads)
{
    threadgroup atomic_uint* tg_tag = tg_mem;
    threadgroup atomic_uint* tg_tables = tg_mem + params.tg_slots;

    for (uint s = tid; s < params.tg_slots; s += threads) {
        atomic_store_explicit(&tg_tag[s], BYTECODE_SAME_POINT_EMPTY_TAG, memory_order_relaxed);
    }
    uint table_words = params.num_tables * BYTECODE_MULTI_POINT_SOA5_WORDS * params.tg_slots;
    for (uint i = tid; i < table_words; i += threads) {
        atomic_store_explicit(&tg_tables[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong stride = (ulong)params.num_shards * (ulong)params.addresses;
    ulong shard_off = (ulong)(tg_id % params.num_shards) * (ulong)params.addresses;

    uint base_cnt = params.num_blocks / params.num_tgs;
    uint rem = params.num_blocks - base_cnt * params.num_tgs;
    uint b_start = tg_id * base_cnt + min(tg_id, rem);
    uint b_end = b_start + base_cnt + (tg_id < rem ? 1u : 0u);

    uint largest_pc = 0u;
    for (uint b = b_start; b < b_end; b++) {
        ulong block_first = (ulong)(params.first_block + b) * (ulong)params.e_in_length;
        ulong lo = max(block_first, (ulong)params.row_begin);
        ulong hi = min(block_first + (ulong)params.e_in_length, (ulong)params.row_end);
        SolinasFp128 outer[BYTECODE_MULTI_POINT_MAX_POINTS];
        for (uint p = 0u; p < BYTECODE_MULTI_POINT_MAX_POINTS; p++) {
            if (p < params.num_points) {
                outer[p] = e_out[p * params.num_blocks + b];
            }
        }

        for (ulong cycle = lo + (ulong)tid; cycle < hi; cycle += (ulong)threads) {
            ulong pc64, mag;
            bool neg;
            if (use_columns) {
                uint pk = packed[cycle];
                pc64 = (ulong)(pk & 0x7fffffffu);
                mag = magnitudes[cycle];
                neg = (pk >> 31u) != 0u;
            } else {
                ulong word = (ulong)params.word_offset + (cycle - (ulong)params.row_begin) * 5ul;
                ulong packed_pc_flags = rows[word + 4ul];
                pc64 = packed_pc_flags & 0x00fffffffffffffful;
                mag = rows[word + 3ul];
                neg = (packed_pc_flags >> 63u) != 0ul;
            }
            bytecode_multi_point_accumulate_row(
                pc64, mag, neg, (uint)(cycle - block_first), outer, e_in, tg_tag, tg_tables,
                dev_tables, status, params, stride, shard_off, largest_pc);
        }

        bytecode_multi_point_flush_block(
            outer, tg_tag, tg_tables, dev_tables, params, stride, shard_off, tid, threads);
    }

    if (tid == 0u) {
        atomic_store_explicit(&tg_tag[0], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_fetch_max_explicit(&tg_tag[0], largest_pc, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        atomic_fetch_max_explicit(
            &status[1], atomic_load_explicit(&tg_tag[0], memory_order_relaxed), memory_order_relaxed);
    }
}

kernel void solinas_bytecode_address_multi_point_rows(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device atomic_uint* dev_tables [[buffer(3)]],
    device atomic_uint* status [[buffer(4)]],
    constant BytecodeMultiPointParams& params [[buffer(5)]],
    threadgroup atomic_uint* tg_mem [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]])
{
    bytecode_multi_point_run(
        false, rows, nullptr, nullptr, e_in, e_out, dev_tables, status, params, tg_mem,
        tid, tg_id, threads);
}

kernel void solinas_bytecode_address_multi_point_columns(
    device const uint* packed [[buffer(0)]],
    device const ulong* magnitudes [[buffer(1)]],
    device const SolinasFp128* e_in [[buffer(2)]],
    device const SolinasFp128* e_out [[buffer(3)]],
    device atomic_uint* dev_tables [[buffer(4)]],
    device atomic_uint* status [[buffer(5)]],
    constant BytecodeMultiPointParams& params [[buffer(6)]],
    threadgroup atomic_uint* tg_mem [[threadgroup(0)]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint threads [[threads_per_threadgroup]])
{
    bytecode_multi_point_run(
        true, nullptr, packed, magnitudes, e_in, e_out, dev_tables, status, params, tg_mem,
        tid, tg_id, threads);
}

kernel void solinas_bytecode_address_multi_point_reduce(
    device const atomic_uint* dev_tables [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant BytecodeMultiPointParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.num_tables * params.addresses) {
        return;
    }
    uint table = gid / params.addresses;
    uint pc = gid - table * params.addresses;
    ulong stride = (ulong)params.num_shards * (ulong)params.addresses;
    device const atomic_uint* src =
        dev_tables + (ulong)table * (ulong)BYTECODE_SAME_POINT_SOA6_WORDS * stride;
    SolinasFp128 total = solinas_zero();
    for (uint s = 0u; s < params.num_shards; s++) {
        total = solinas_add(
            total,
            bytecode_same_point_soa6_reduce_dev(src, stride, (ulong)s * (ulong)params.addresses + (ulong)pc));
    }
    output[gid] = total;
}
