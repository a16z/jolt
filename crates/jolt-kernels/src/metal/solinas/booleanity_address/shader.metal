#define BOOLEANITY_ADDRESS_BINS 256u
#define BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS 5u

struct BooleanityPairedTileParams {
    uint rows;
    uint total_bytes;
    uint e_in_length;
    uint e_out_length;
    uint x_out_base;
    uint byte_offset;
    uint bytes_in_tile;
    uint source_word;
    uint shifts[4];
    uint masks[4];
    uint active_mask_lo;
    uint active_mask_hi;
    uint num_tgs;
};

struct BooleanityPairedFinalizeParams {
    uint total_bytes;
    uint e_out_length;
};

SOLINAS_INLINE void booleanity_paired_add(
    threadgroup atomic_uint* sums,
    uint slot,
    uint bin,
    SolinasFp128 v)
{
    solinas_soa5_add_tg(
        sums + slot * (BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS * BOOLEANITY_ADDRESS_BINS),
        BOOLEANITY_ADDRESS_BINS, bin, v.limb.x, v.limb.y, v.limb.z, v.limb.w, 0u);
}

SOLINAS_INLINE void booleanity_paired_add_wide(
    threadgroup atomic_uint* sums,
    uint slot,
    uint bin,
    uint s0,
    uint s1,
    uint s2,
    uint s3,
    uint extra_c3)
{
    solinas_soa5_add_tg(
        sums + slot * (BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS * BOOLEANITY_ADDRESS_BINS),
        BOOLEANITY_ADDRESS_BINS, bin, s0, s1, s2, s3, extra_c3);
}

SOLINAS_INLINE void booleanity_paired_simd_sum_5x26(
    SolinasFp128 weight,
    thread uint& s0,
    thread uint& s1,
    thread uint& s2,
    thread uint& s3,
    thread uint& extra_c3)
{
    uint l0 = simd_sum(weight.limb.x & 0x03ffffffu);
    uint l1 = simd_sum(((weight.limb.x >> 26) | (weight.limb.y << 6)) & 0x03ffffffu);
    uint l2 = simd_sum(((weight.limb.y >> 20) | (weight.limb.z << 12)) & 0x03ffffffu);
    uint l3 = simd_sum(((weight.limb.z >> 14) | (weight.limb.w << 18)) & 0x03ffffffu);
    uint l4 = simd_sum(weight.limb.w >> 8);
    ulong t0 = (ulong)l0 + ((ulong)l1 << 26);
    ulong t1 = (t0 >> 32) + ((ulong)l2 << 20);
    ulong t2 = (t1 >> 32) + ((ulong)l3 << 14);
    ulong t3 = (t2 >> 32) + ((ulong)l4 << 8);
    s0 = (uint)t0;
    s1 = (uint)t1;
    s2 = (uint)t2;
    s3 = (uint)t3;
    extra_c3 = (uint)(t3 >> 32);
}

SOLINAS_INLINE uint2 booleanity_paired_block_range(
    constant BooleanityPairedTileParams& params,
    uint tg_id)
{
    uint base_count = params.e_out_length / params.num_tgs;
    uint rem = params.e_out_length - base_count * params.num_tgs;
    uint b_start = tg_id * base_count + min(tg_id, rem);
    return uint2(b_start, b_start + base_count + (tg_id < rem ? 1u : 0u));
}

SOLINAS_INLINE void booleanity_paired_clear_sums(
    threadgroup atomic_uint* sums,
    uint counters,
    uint tid,
    uint threads)
{
    for (uint c = tid; c < counters; c += threads) {
        atomic_store_explicit(&sums[c], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

SOLINAS_INLINE void booleanity_paired_zero_partials(
    device SolinasFp128* partials,
    constant BooleanityPairedTileParams& params,
    uint nbytes,
    uint tg_id,
    uint tid,
    uint threads)
{
    for (uint f = tid; f < nbytes * BOOLEANITY_ADDRESS_BINS; f += threads) {
        uint l = f >> 8u;
        uint bin = f & (BOOLEANITY_ADDRESS_BINS - 1u);
        ulong idx = ((ulong)(params.byte_offset + l) * (ulong)params.num_tgs + (ulong)tg_id)
            * BOOLEANITY_ADDRESS_BINS + (ulong)bin;
        partials[idx] = solinas_zero();
    }
}

SOLINAS_INLINE void booleanity_paired_flush_partials(
    threadgroup atomic_uint* sums,
    device SolinasFp128* partials,
    constant BooleanityPairedTileParams& params,
    SolinasFp128 outer,
    uint byte_base,
    uint nbytes,
    bool first_blk,
    uint tg_id,
    uint tid,
    uint threads)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint f = tid; f < nbytes * BOOLEANITY_ADDRESS_BINS; f += threads) {
        uint l = f >> 8u;
        uint bin = f & (BOOLEANITY_ADDRESS_BINS - 1u);
        ulong idx = ((ulong)(byte_base + l) * (ulong)params.num_tgs + (ulong)tg_id)
            * BOOLEANITY_ADDRESS_BINS + (ulong)bin;
        SolinasFp128 reduced = solinas_soa5_reduce_tg(
            sums + l * (BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS * BOOLEANITY_ADDRESS_BINS),
            BOOLEANITY_ADDRESS_BINS, bin, false);
        SolinasFp128 prod = solinas_mul_wide(outer, reduced);
        partials[idx] = first_blk ? prod : solinas_add(partials[idx], prod);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

kernel void solinas_booleanity_address_tile_paired_lookup_8b(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant BooleanityPairedTileParams& params [[buffer(4)]],
    threadgroup atomic_uint* sums [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint counters = 4u * BOOLEANITY_ADDRESS_BINS * BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS;
    uint2 range = booleanity_paired_block_range(params, tg_id);
    if (range.x == range.y) {
        booleanity_paired_zero_partials(partials, params, 8u, tg_id, tid, threads);
        return;
    }

    ulong word_base = (ulong)params.source_word * (ulong)params.rows;
    for (uint blk = range.x; blk < range.y; blk++) {
        ulong row_base = (ulong)(params.x_out_base + blk) * (ulong)params.e_in_length;
        device const ulong* word_ptr = rows + word_base + row_base;
        SolinasFp128 outer = e_out[params.x_out_base + blk];
        for (uint pass = 0u; pass < 2u; pass++) {
            booleanity_paired_clear_sums(sums, counters, tid, threads);
            for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
                uint w32 = pass == 0u ? (uint)(word_ptr[x_in] >> 32) : (uint)word_ptr[x_in];
                if (w32 == 0u) {
                    continue;
                }
                SolinasFp128 weight = e_in[x_in];
                uint b0 = w32 >> 24;
                uint b1 = (w32 >> 16) & 0xffu;
                uint b2 = (w32 >> 8) & 0xffu;
                uint b3 = w32 & 0xffu;
                if (b0 != 0u) booleanity_paired_add(sums, 0u, b0, weight);
                if (b1 != 0u) booleanity_paired_add(sums, 1u, b1, weight);
                if (b2 != 0u) booleanity_paired_add(sums, 2u, b2, weight);
                if (b3 != 0u) booleanity_paired_add(sums, 3u, b3, weight);
            }
            booleanity_paired_flush_partials(
                sums, partials, params, outer, params.byte_offset + 4u * pass, 4u,
                blk == range.x, tg_id, tid, threads);
        }
    }
}

kernel void solinas_booleanity_address_tile_paired_bytecode_nb(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant BooleanityPairedTileParams& params [[buffer(4)]],
    threadgroup atomic_uint* sums [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint nbytes = params.bytes_in_tile;
    uint counters = nbytes * BOOLEANITY_ADDRESS_BINS * BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS;
    bool use_simd = (simd_width == 32u) && (params.e_in_length >= 32u);
    ulong active_mask = ((ulong)params.active_mask_hi << 32) | (ulong)params.active_mask_lo;
    uint2 range = booleanity_paired_block_range(params, tg_id);
    if (range.x == range.y) {
        booleanity_paired_zero_partials(partials, params, nbytes, tg_id, tid, threads);
        return;
    }

    ulong word_base = 4ul * (ulong)params.rows;
    uint last = nbytes - 1u;
    uint s_last = params.shifts[last];
    uint m_last = params.masks[last];

    for (uint blk = range.x; blk < range.y; blk++) {
        booleanity_paired_clear_sums(sums, counters, tid, threads);
        ulong row_base = (ulong)(params.x_out_base + blk) * (ulong)params.e_in_length;
        device const ulong* word_ptr = rows + word_base + row_base;

        for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
            bool full_sg = use_simd && ((x_in - lane + 32u) <= params.e_in_length);
            ulong plus_one = word_ptr[x_in] & 0x00ffFFFFFFFFFFFFul;
            ulong val = plus_one != 0ul ? (plus_one - 1ul) : 0ul;
            bool row_active = (plus_one != 0ul) && ((val & active_mask) != 0ul);
            if (full_sg && !simd_any(row_active)) {
                continue;
            }
            SolinasFp128 weight = row_active ? e_in[x_in] : solinas_zero();
            bool has_sg = false;
            uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, ec3 = 0u;

            for (uint l = 0u; l < last; l++) {
                uint b = row_active ? ((uint)(val >> params.shifts[l]) & params.masks[l]) : 0u;
                if (full_sg) {
                    if (simd_any(b != 0u)) {
                        uint f0 = simd_broadcast_first(b);
                        if (f0 != 0u && simd_all(b == f0)) {
                            if (!has_sg) {
                                booleanity_paired_simd_sum_5x26(weight, s0, s1, s2, s3, ec3);
                                has_sg = true;
                            }
                            if (lane == 0u) {
                                booleanity_paired_add_wide(sums, l, f0, s0, s1, s2, s3, ec3);
                            }
                        } else if (b != 0u) {
                            booleanity_paired_add(sums, l, b, weight);
                        }
                    }
                } else if (b != 0u) {
                    booleanity_paired_add(sums, l, b, weight);
                }
            }
            uint bl = row_active ? ((uint)(val >> s_last) & m_last) : 0u;
            if (bl != 0u) {
                booleanity_paired_add(sums, last, bl, weight);
            }
        }
        booleanity_paired_flush_partials(
            sums, partials, params, e_out[params.x_out_base + blk], params.byte_offset, nbytes,
            blk == range.x, tg_id, tid, threads);
    }
}

kernel void solinas_booleanity_address_tile_paired_ram_nb(
    device const ulong* rows [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant BooleanityPairedTileParams& params [[buffer(4)]],
    threadgroup atomic_uint* sums [[threadgroup(0)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_width [[threads_per_simdgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint nbytes = params.bytes_in_tile;
    uint counters = nbytes * BOOLEANITY_ADDRESS_BINS * BOOLEANITY_ADDRESS_ACCUMULATOR_WORDS;
    bool use_simd = (simd_width == 32u) && (params.e_in_length >= 32u);
    uint2 range = booleanity_paired_block_range(params, tg_id);
    if (range.x == range.y) {
        booleanity_paired_zero_partials(partials, params, nbytes, tg_id, tid, threads);
        return;
    }

    ulong word_base = 3ul * (ulong)params.rows;
    uint s0 = params.shifts[0], m0 = params.masks[0];
    uint s1 = params.shifts[1], m1 = params.masks[1];
    uint s2 = params.shifts[2], m2 = params.masks[2];
    uint s3 = params.shifts[3], m3 = params.masks[3];

    for (uint blk = range.x; blk < range.y; blk++) {
        booleanity_paired_clear_sums(sums, counters, tid, threads);
        ulong row_base = (ulong)(params.x_out_base + blk) * (ulong)params.e_in_length;
        device const ulong* word_ptr = rows + word_base + row_base;

        for (uint x_in = tid; x_in < params.e_in_length; x_in += threads) {
            bool full_sg = use_simd && ((x_in - lane + 32u) <= params.e_in_length);
            ulong plus_one = word_ptr[x_in] & BOOLEANITY_SOURCE_RAM_MASK;
            bool row_active = plus_one != 0ul;
            if (full_sg && !simd_any(row_active)) {
                continue;
            }
            if (nbytes < 4u) {
                if (!row_active) {
                    continue;
                }
                ulong val = plus_one - 1ul;
                SolinasFp128 weight = e_in[x_in];
                booleanity_paired_add(sums, 0u, (uint)(val >> s0) & m0, weight);
                if (nbytes > 1u) booleanity_paired_add(sums, 1u, (uint)(val >> s1) & m1, weight);
                if (nbytes > 2u) booleanity_paired_add(sums, 2u, (uint)(val >> s2) & m2, weight);
            } else {
                ulong val = row_active ? (plus_one - 1ul) : 0ul;
                SolinasFp128 weight = row_active ? e_in[x_in] : solinas_zero();
                uint b0 = (uint)(val >> s0) & m0;
                uint b1 = (uint)(val >> s1) & m1;
                uint b2 = (uint)(val >> s2) & m2;
                uint b3 = (uint)(val >> s3) & m3;
                bool z0 = full_sg && simd_all(!row_active || b0 == 0u);
                bool z1 = z0 && simd_all(!row_active || b1 == 0u);
                if (z0) {
                    uint w0, w1, w2, w3, ec3;
                    booleanity_paired_simd_sum_5x26(weight, w0, w1, w2, w3, ec3);
                    if (lane == 0u) {
                        booleanity_paired_add_wide(sums, 0u, 0u, w0, w1, w2, w3, ec3);
                        if (z1) booleanity_paired_add_wide(sums, 1u, 0u, w0, w1, w2, w3, ec3);
                    }
                    if (row_active) {
                        if (!z1) booleanity_paired_add(sums, 1u, b1, weight);
                        booleanity_paired_add(sums, 2u, b2, weight);
                        booleanity_paired_add(sums, 3u, b3, weight);
                    }
                } else if (row_active) {
                    booleanity_paired_add(sums, 0u, b0, weight);
                    booleanity_paired_add(sums, 1u, b1, weight);
                    booleanity_paired_add(sums, 2u, b2, weight);
                    booleanity_paired_add(sums, 3u, b3, weight);
                }
            }
        }
        booleanity_paired_flush_partials(
            sums, partials, params, e_out[params.x_out_base + blk], params.byte_offset, nbytes,
            blk == range.x, tg_id, tid, threads);
    }
}

kernel void solinas_booleanity_address_finalize_paired(
    device const SolinasFp128* partials [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant BooleanityPairedFinalizeParams& params [[buffer(2)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint global_byte [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint bin = tid & (BOOLEANITY_ADDRESS_BINS - 1u);
    uint shard = tid >> 8u;
    uint shards = threads >> 8u;
    ulong base = (ulong)global_byte * (ulong)params.e_out_length * BOOLEANITY_ADDRESS_BINS;
    SolinasFp128 sum = solinas_zero();
    for (uint x_out = shard; x_out < params.e_out_length; x_out += shards) {
        sum = solinas_add(sum, partials[base + (ulong)x_out * BOOLEANITY_ADDRESS_BINS + (ulong)bin]);
    }
    shared[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shard == 0u) {
        for (uint other = 1u; other < shards; other++) {
            sum = solinas_add(sum, shared[other * BOOLEANITY_ADDRESS_BINS + bin]);
        }
        output[global_byte * BOOLEANITY_ADDRESS_BINS + bin] = sum;
    }
}
