struct PrefixShape { uint pairs, low_bits, tile, needs_linear; };
struct PrefixGridShape { uint pairs, pair_tile, low_bits, total_tiles, tiles_per_group; };
struct PrefixAlphaShape { uint live_lanes, lanes_per_group; };
struct PrefixSourceShape { uint seg_count, segs_per_group, source_block_count, num_groups; };
struct PrefixReduceShape { uint row_len, num_groups; };
struct PrefixLaneShape {
    uint pairs, low_bits, tile, needs_linear;
    uint in_live, in_weight_len, out_live, out_weight_len, fold;
};
struct PrefixTailBounds { uint start_out, end_out, in_len; };

constant uint PREFIX_THREADS = 128u;
constant uint PREFIX_CLASSES = 4096u;
constant uint PREFIX_GRID_POINTS = 9u;
constant uint PREFIX_MASS_THREADS = 256u;
constant uint PREFIX_ALPHA_BATCH = 64u;
constant uint PREFIX_SOURCE_SUBBATCH = 64u;
constant uint PREFIX_REDUCE_THREADS = 256u;

SOLINAS_INLINE uint prefix_class(device const uchar *packed, uint quad) {
    uint base = (quad >> 1u) * 3u;
    uint pair = uint(packed[base]) | (uint(packed[base + 1u]) << 8u)
                                   | (uint(packed[base + 2u]) << 16u);
    // CPU quad table biases each signed 3-bit digit by flipping its sign bit.
    return ((pair >> (12u * (quad & 1u))) & 4095u) ^ 0x924u;
}

template <uint Group>
SOLINAS_INLINE SolinasFp128 prefix_lookup(
    device const uchar *packed, device const SolinasFp128 *table, uint entry)
{
    uint offset = entry * Group;
    SolinasFp128 value = table[prefix_class(packed, offset)];
    #pragma unroll
    for (uint i = 1u; i < Group; ++i) {
        value = solinas_add(value, table[PREFIX_CLASSES * i + prefix_class(packed, offset + i)]);
    }
    return value;
}

SOLINAS_INLINE SolinasFp128 prefix_fold_pair(
    device const SolinasFp128 *src, uint s, uint len, SolinasFp128 r)
{
    SolinasFp128 a = s < len ? src[s] : solinas_zero();
    SolinasFp128 b = s + 1u < len ? src[s + 1u] : solinas_zero();
    return akita_fold(a, b, r);
}

SOLINAS_INLINE void prefix_norm_step(
    SolinasFp128 left, SolinasFp128 dw, SolinasFp128 eq, uint needs_linear, SolinasFp128 one,
    thread SolinasFp128 &s0, thread SolinasFp128 &s1, thread SolinasFp128 &s2)
{
    SolinasFp128 at_zero = solinas_add(solinas_reduce(solinas_sqr_wide(left)), left);
    SolinasFp128 at_inf = solinas_reduce(solinas_sqr_wide(dw));
    s0 = solinas_add(s0, solinas_mul_wide(eq, at_zero));
    s2 = solinas_add(s2, solinas_mul_wide(eq, at_inf));
    if (needs_linear != 0u) {
        s1 = solinas_add(s1, solinas_mul_wide(eq, solinas_mul_wide(dw, solinas_add(solinas_add(left, left), one))));
    }
}

template <uint Terms>
SOLINAS_INLINE void prefix_reduce_4simds(
    thread const SolinasFp128 (&terms)[Terms], threadgroup SolinasFp128 *scratch,
    uint local, uint lane, uint simd_id, bool single_high, SolinasFp128 high,
    device SolinasFp128 *partials, uint group)
{
    #pragma unroll
    for (uint t = 0u; t < Terms; ++t) {
        SolinasFp128 s = akita_simd_sum(terms[t]);
        if (lane == 0u) {
            scratch[t * 4u + simd_id] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < Terms) {
        SolinasFp128 sum = solinas_add(
            solinas_add(scratch[local * 4u + 0u], scratch[local * 4u + 1u]),
            solinas_add(scratch[local * 4u + 2u], scratch[local * 4u + 3u]));
        if (local < 3u && single_high) {
            sum = solinas_mul_wide(high, sum);
        }
        partials[Terms * group + local] = sum;
    }
}

template <uint Group>
SOLINAS_INLINE void prefix_norm(
    device const uchar *packed, device const SolinasFp128 *lookups,
    device const SolinasFp128 *first, device const SolinasFp128 *second,
    device SolinasFp128 *partials, device SolinasFp128 *witness,
    constant PrefixShape &shape, uint local, uint lane, uint simd_id, uint group,
    threadgroup SolinasFp128 *scratch)
{
    SolinasFp128 s0 = solinas_zero(), s1 = solinas_zero(), s2 = solinas_zero();
    SolinasFp128 one = SolinasFp128{uint4(1u, 0u, 0u, 0u)};
    uint begin = group * shape.tile, end = min(begin + shape.tile, shape.pairs);
    uint mask = (1u << shape.low_bits) - 1u;
    bool single_high = shape.tile <= (1u << shape.low_bits);
    for (uint i = begin + local; i < end; i += PREFIX_THREADS) {
        SolinasFp128 left = prefix_lookup<Group>(packed, lookups, 2u * i);
        SolinasFp128 right = prefix_lookup<Group>(packed, lookups, 2u * i + 1u);
        if (Group == 8u) {
            witness[2u * i] = left;
            witness[2u * i + 1u] = right;
        }
        SolinasFp128 eq = single_high
            ? first[i & mask]
            : solinas_mul_wide(first[i & mask], second[i >> shape.low_bits]);
        prefix_norm_step(left, solinas_sub(right, left), eq, shape.needs_linear, one, s0, s1, s2);
    }
    SolinasFp128 terms[3] = {s0, s1, s2};
    SolinasFp128 high = single_high ? second[begin >> shape.low_bits] : one;
    prefix_reduce_4simds<3u>(terms, scratch, local, lane, simd_id, single_high, high, partials, group);
}

#define AKITA_PREFIX_KERNEL(Group)                                                    \
kernel void akita_prefix_norm_##Group(                                               \
    device const uchar *packed [[buffer(0)]],                                        \
    device const SolinasFp128 *lookups [[buffer(1)]],                                 \
    device const SolinasFp128 *first [[buffer(2)]],                                   \
    device const SolinasFp128 *second [[buffer(3)]],                                  \
    device SolinasFp128 *partials [[buffer(4)]],                                      \
    device SolinasFp128 *witness [[buffer(5)]],                                       \
    constant PrefixShape &shape [[buffer(6)]],                                       \
    uint local [[thread_index_in_threadgroup]],                                      \
    uint lane [[thread_index_in_simdgroup]],                                          \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                  \
    uint group [[threadgroup_position_in_grid]])                                     \
{                                                                                    \
    threadgroup SolinasFp128 scratch[12];                                             \
    prefix_norm<Group>(packed, lookups, first, second, partials, witness, shape,       \
                       local, lane, simd_id, group, scratch);                        \
}

AKITA_PREFIX_KERNEL(1)
AKITA_PREFIX_KERNEL(2)
AKITA_PREFIX_KERNEL(4)
AKITA_PREFIX_KERNEL(8)
#undef AKITA_PREFIX_KERNEL

kernel void akita_prefix_last_bind(
    device const SolinasFp128 *input [[buffer(0)]],
    device SolinasFp128 *output [[buffer(1)]],
    constant SolinasFp128 &challenge [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i < count) {
        output[i] = akita_fold(input[2u * i], input[2u * i + 1u], challenge);
    }
}

SOLINAS_INLINE SolinasFp128 prefix_reduce_u64x4(ulong4 a) {
    SolinasSum160 acc;
    acc.limb[0] = (uint)a.x;
    ulong s1 = a.y + (a.x >> 32);
    acc.limb[1] = (uint)s1;
    ulong s2 = a.z + (s1 >> 32);
    acc.limb[2] = (uint)s2;
    ulong s3 = a.w + (s2 >> 32);
    acc.limb[3] = (uint)s3;
    acc.limb[4] = (uint)(s3 >> 32);
    return solinas_reduce_sum160(acc);
}

SOLINAS_INLINE void prefix_grid_mac(
    uint raw, uint warp, SolinasFp128 w,
    thread ulong4 &a, thread ulong4 &b, thread ulong4 &c)
{
    uint f0, f1, f2;
    int q0 = int((raw & 7u) ^ 4u) - 4;
    int q1 = int(((raw >> 3u) & 7u) ^ 4u) - 4;
    int q2 = int(((raw >> 6u) & 7u) ^ 4u) - 4;
    int q3 = int(((raw >> 9u) & 7u) ^ 4u) - 4;
    if (warp == 0u) {
        int d = q2 - q0;
        f0 = uint(q0 * (q0 + 1)); f1 = uint(q2 * (q2 + 1)); f2 = uint(d * d);
    } else if (warp == 1u) {
        int d = q3 - q1;
        f0 = uint(q1 * (q1 + 1)); f1 = uint(q3 * (q3 + 1)); f2 = uint(d * d);
    } else {
        int d0 = q1 - q0, d1 = q3 - q2, d2 = q3 - q1 - q2 + q0;
        f0 = uint(d0 * d0); f1 = uint(d1 * d1); f2 = uint(d2 * d2);
    }
    ulong4 wl = ulong4(w.limb);
    a += wl * (ulong)f0;
    b += wl * (ulong)f1;
    c += wl * (ulong)f2;
}

// Contracts the 9 `{0, 1, Infinity}^2` norm grid points using 3 warps/TG (1 warp/row).
kernel void akita_prefix_norm_grid(
    device const uchar *packed [[buffer(0)]],
    device const SolinasFp128 *eq_low_even [[buffer(1)]],
    device const SolinasFp128 *eq_low_odd [[buffer(2)]],
    device const SolinasFp128 *eq_high [[buffer(3)]],
    device SolinasFp128 *partials [[buffer(4)]],
    constant PrefixGridShape &shape [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint warp [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    uint tile_begin = group * shape.tiles_per_group;
    uint tile_end = min(tile_begin + shape.tiles_per_group, shape.total_tiles);
    uint mask = (1u << shape.low_bits) - 1u;
    SolinasFp128 tot0 = solinas_zero(), tot1 = solinas_zero(), tot2 = solinas_zero();

    for (uint tile = tile_begin; tile < tile_end; ++tile) {
        uint begin = tile * shape.pair_tile, end = min(begin + shape.pair_tile, shape.pairs);
        ulong4 a = ulong4(0ul), b = ulong4(0ul), c = ulong4(0ul);

        for (uint pair = begin + lane; pair < end; pair += 32u) {
            uint base = 3u * pair;
            uint word = uint(packed[base]) | (uint(packed[base + 1u]) << 8u)
                                           | (uint(packed[base + 2u]) << 16u);
            if (word == 0u) {
                continue;
            }
            uint idx = pair & mask;
            uint raw_e = word & 4095u, raw_o = word >> 12u;
            if (raw_e != 0u) { prefix_grid_mac(raw_e, warp, eq_low_even[idx], a, b, c); }
            if (raw_o != 0u) { prefix_grid_mac(raw_o, warp, eq_low_odd[idx], a, b, c); }
        }
        SolinasFp128 s0 = akita_simd_sum(prefix_reduce_u64x4(a));
        SolinasFp128 s1 = akita_simd_sum(prefix_reduce_u64x4(b));
        SolinasFp128 s2 = akita_simd_sum(prefix_reduce_u64x4(c));
        if (lane == 0u) {
            SolinasFp128 high = eq_high[begin >> shape.low_bits];
            tot0 = solinas_add(tot0, solinas_mul_wide(s0, high));
            tot1 = solinas_add(tot1, solinas_mul_wide(s1, high));
            tot2 = solinas_add(tot2, solinas_mul_wide(s2, high));
        }
    }
    if (lane == 0u) {
        uint out_base = group * PREFIX_GRID_POINTS + warp * 3u;
        partials[out_base + 0u] = tot0;
        partials[out_base + 1u] = tot1;
        partials[out_base + 2u] = tot2;
    }
}

struct MassLanePos {
    uint coeff, row, word_idx, bit_shift, hi_shift;
    bool straddle;
};

template <uint CoeffCount>
SOLINAS_INLINE MassLanePos prefix_mass_lane_pos(uint local) {
    uint coeff = local & (CoeffCount - 1u);
    uint bit = 3u * coeff, bit_shift = bit & 31u;
    return MassLanePos{coeff, local / CoeffCount, bit >> 5u, bit_shift, 32u - bit_shift, bit_shift > 29u};
}

template <uint CoeffCount>
SOLINAS_INLINE void prefix_mass_accum_batch(
    threadgroup const SolinasFp128 *tg_w, threadgroup const uint *tg_p,
    uint cnt, MassLanePos pos, thread ulong4 &a)
{
    constexpr uint LANE_U32 = (CoeffCount * 3u) / 32u;
    constexpr uint ROWS = PREFIX_MASS_THREADS / CoeffCount;
    for (uint k = pos.row; k < cnt; k += ROWS) {
        uint wbase = k * LANE_U32 + pos.word_idx;
        uint raw = pos.straddle
            ? (((tg_p[wbase] >> pos.bit_shift) | (tg_p[wbase + 1u] << pos.hi_shift)) & 7u)
            : ((tg_p[wbase] >> pos.bit_shift) & 7u);
        a += ulong4(tg_w[k].limb) * (ulong)(raw ^ 4u);
    }
}

template <uint CoeffCount>
SOLINAS_INLINE void prefix_mass_finish(
    ulong4 a, ulong4 fs, threadgroup SolinasFp128 *tg_w, threadgroup SolinasFp128 *tg_out,
    device SolinasFp128 *partials, uint out_row, uint local, uint lane, uint simd_id, MassLanePos pos)
{
    constexpr uint ROWS = PREFIX_MASS_THREADS / CoeffCount;
    SolinasFp128 fsum_local = akita_simd_sum(prefix_reduce_u64x4(fs));
    if (lane == 0u && simd_id < 2u) {
        tg_w[simd_id] = fsum_local;
    }
    tg_out[pos.row * CoeffCount + pos.coeff] = prefix_reduce_u64x4(a);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < CoeffCount) {
        SolinasFp128 fsum = solinas_add(tg_w[0], tg_w[1]);
        SolinasFp128 f2 = solinas_add(fsum, fsum);
        SolinasFp128 bias = solinas_add(f2, f2);
        SolinasFp128 sum = tg_out[local];
        #pragma unroll
        for (uint r = 1u; r < ROWS; ++r) {
            sum = solinas_add(sum, tg_out[r * CoeffCount + local]);
        }
        partials[out_row * CoeffCount + local] = solinas_sub(sum, bias);
    }
}

template <uint CoeffCount>
SOLINAS_INLINE void prefix_alpha_mass_impl(
    device const uchar *packed, device const SolinasFp128 *lane_weights,
    device SolinasFp128 *partials, constant PrefixAlphaShape &shape,
    threadgroup SolinasFp128 *tg_w, threadgroup uint *tg_p, threadgroup SolinasFp128 *tg_out,
    uint local, uint lane, uint simd_id, uint group)
{
    constexpr uint LANE_U32 = (CoeffCount * 3u) / 32u;
    device const uint *packed_u32 = (device const uint *)packed;
    uint lane_begin = group * shape.lanes_per_group;
    uint lane_end = min(lane_begin + shape.lanes_per_group, shape.live_lanes);
    MassLanePos pos = prefix_mass_lane_pos<CoeffCount>(local);

    ulong4 a = ulong4(0ul), fs = ulong4(0ul);
    for (uint base = lane_begin; base < lane_end; base += PREFIX_ALPHA_BATCH) {
        uint batch = min(PREFIX_ALPHA_BATCH, lane_end - base);
        if (local < batch) {
            SolinasFp128 w = lane_weights[base + local];
            tg_w[local] = w;
            fs += ulong4(w.limb);
        }
        uint total_words = batch * LANE_U32, src_base = base * LANE_U32;
        for (uint i = local; i < total_words; i += PREFIX_MASS_THREADS) {
            tg_p[i] = packed_u32[src_base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix_mass_accum_batch<CoeffCount>(tg_w, tg_p, batch, pos, a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    prefix_mass_finish<CoeffCount>(a, fs, tg_w, tg_out, partials, group, local, lane, simd_id, pos);
}

#define AKITA_PREFIX_ALPHA_KERNEL(CoeffCount)                                         \
kernel void akita_prefix_alpha_mass_##CoeffCount(                                     \
    device const uchar *packed [[buffer(0)]],                                         \
    device const SolinasFp128 *lane_weights [[buffer(1)]],                            \
    device SolinasFp128 *partials [[buffer(2)]],                                      \
    constant PrefixAlphaShape &shape [[buffer(3)]],                                   \
    uint local [[thread_index_in_threadgroup]],                                       \
    uint lane [[thread_index_in_simdgroup]],                                          \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                  \
    uint group [[threadgroup_position_in_grid]])                                      \
{                                                                                     \
    threadgroup SolinasFp128 tg_w[PREFIX_ALPHA_BATCH];                                \
    threadgroup uint tg_p[PREFIX_ALPHA_BATCH * ((CoeffCount * 3u) / 32u)];            \
    threadgroup SolinasFp128 tg_out[PREFIX_MASS_THREADS];                             \
    prefix_alpha_mass_impl<CoeffCount>(packed, lane_weights, partials, shape,         \
                                       tg_w, tg_p, tg_out, local, lane, simd_id, group); \
}

AKITA_PREFIX_ALPHA_KERNEL(64)
AKITA_PREFIX_ALPHA_KERNEL(128)
#undef AKITA_PREFIX_ALPHA_KERNEL

template <uint CoeffCount>
SOLINAS_INLINE void prefix_source_mass_impl(
    device const uchar *packed, device const uint2 *seg_meta,
    device const SolinasFp128 *seg_factor, device const uint *seg_lane,
    device SolinasFp128 *partials, constant PrefixSourceShape &shape,
    threadgroup uint *tg_simd_cnt, threadgroup uint *tg_hit_s, threadgroup uint *tg_hit_off,
    threadgroup SolinasFp128 *tg_w, threadgroup uint *tg_lane,
    threadgroup uint *tg_p, threadgroup SolinasFp128 *tg_out,
    uint local, uint lane, uint simd_id, uint group)
{
    constexpr uint LANE_U32 = (CoeffCount * 3u) / 32u;
    device const uint *packed_u32 = (device const uint *)packed;
    uint seg_group = group % shape.num_groups, block = group / shape.num_groups;
    uint seg_begin = seg_group * shape.segs_per_group;
    uint seg_end = min(seg_begin + shape.segs_per_group, shape.seg_count);
    MassLanePos pos = prefix_mass_lane_pos<CoeffCount>(local);

    ulong4 a = ulong4(0ul), fs = ulong4(0ul);
    for (uint base = seg_begin; base < seg_end; base += PREFIX_MASS_THREADS) {
        uint s = base + local;
        uint2 meta = (s < seg_end) ? seg_meta[s] : uint2(0u, 0u);
        bool hit = (s < seg_end) && (block >= meta.x) && (block < meta.x + meta.y);
        uint ballot = (uint)(simd_vote::vote_t)simd_ballot(hit);
        uint lane_off = popcount(ballot & ((1u << lane) - 1u));
        if (lane == 0u) {
            tg_simd_cnt[simd_id] = popcount(ballot);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint simd_base = 0u, nhits = 0u;
        #pragma unroll
        for (uint q = 0u; q < 8u; ++q) {
            uint c = tg_simd_cnt[q];
            if (q < simd_id) { simd_base += c; }
            nhits += c;
        }
        if (nhits == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }
        if (hit) {
            uint hit_pos = simd_base + lane_off;
            tg_hit_s[hit_pos] = s;
            tg_hit_off[hit_pos] = block - meta.x;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint h0 = 0u; h0 < nhits; h0 += PREFIX_SOURCE_SUBBATCH) {
            uint cnt = min(PREFIX_SOURCE_SUBBATCH, nhits - h0);
            if (local < cnt) {
                uint seg_idx = tg_hit_s[h0 + local];
                SolinasFp128 w = seg_factor[seg_idx];
                tg_w[local] = w;
                tg_lane[local] = seg_lane[seg_idx] + tg_hit_off[h0 + local];
                fs += ulong4(w.limb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint total_words = cnt * LANE_U32;
            for (uint i = local; i < total_words; i += PREFIX_MASS_THREADS) {
                uint k = i / LANE_U32;
                tg_p[i] = packed_u32[tg_lane[k] * LANE_U32 + (i - k * LANE_U32)];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix_mass_accum_batch<CoeffCount>(tg_w, tg_p, cnt, pos, a);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    prefix_mass_finish<CoeffCount>(
        a, fs, tg_w, tg_out, partials, seg_group * shape.source_block_count + block,
        local, lane, simd_id, pos);
}

#define AKITA_PREFIX_SOURCE_KERNEL(CoeffCount)                                        \
kernel void akita_prefix_source_mass_##CoeffCount(                                    \
    device const uchar *packed [[buffer(0)]],                                         \
    device const uint2 *seg_meta [[buffer(1)]],                                       \
    device const SolinasFp128 *seg_factor [[buffer(2)]],                              \
    device const uint *seg_lane [[buffer(3)]],                                        \
    device SolinasFp128 *partials [[buffer(4)]],                                      \
    constant PrefixSourceShape &shape [[buffer(5)]],                                  \
    uint local [[thread_index_in_threadgroup]],                                       \
    uint lane [[thread_index_in_simdgroup]],                                          \
    uint simd_id [[simdgroup_index_in_threadgroup]],                                  \
    uint group [[threadgroup_position_in_grid]])                                      \
{                                                                                     \
    threadgroup uint tg_simd_cnt[8];                                                  \
    threadgroup uint tg_hit_s[PREFIX_MASS_THREADS];                                   \
    threadgroup uint tg_hit_off[PREFIX_MASS_THREADS];                                 \
    threadgroup SolinasFp128 tg_w[PREFIX_SOURCE_SUBBATCH];                            \
    threadgroup uint tg_lane[PREFIX_SOURCE_SUBBATCH];                                 \
    threadgroup uint tg_p[PREFIX_SOURCE_SUBBATCH * ((CoeffCount * 3u) / 32u)];        \
    threadgroup SolinasFp128 tg_out[PREFIX_MASS_THREADS];                             \
    prefix_source_mass_impl<CoeffCount>(                                              \
        packed, seg_meta, seg_factor, seg_lane, partials, shape,                      \
        tg_simd_cnt, tg_hit_s, tg_hit_off, tg_w, tg_lane, tg_p, tg_out,               \
        local, lane, simd_id, group);                                                 \
}

AKITA_PREFIX_SOURCE_KERNEL(64)
AKITA_PREFIX_SOURCE_KERNEL(128)
#undef AKITA_PREFIX_SOURCE_KERNEL

kernel void akita_prefix_reduce_rows(
    device const SolinasFp128 *partials [[buffer(0)]],
    device SolinasFp128 *output [[buffer(1)]],
    constant PrefixReduceShape &shape [[buffer(2)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= shape.row_len) {
        return;
    }
    SolinasSum160 acc = solinas_sum160_zero();
    for (uint g = 0u; g < shape.num_groups; ++g) {
        solinas_sum160_add(acc, partials[g * shape.row_len + i]);
    }
    output[i] = solinas_reduce_sum160(acc);
}

kernel void akita_prefix_reduce_terms(
    device const SolinasFp128 *partials [[buffer(0)]],
    device SolinasFp128 *totals [[buffer(1)]],
    constant uint2 &shape [[buffer(2)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup SolinasFp128 scratch[40];
    uint groups = shape.x, terms = shape.y;
    SolinasFp128 acc[5] = {
        solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero(), solinas_zero()
    };
    for (uint g = local; g < groups; g += PREFIX_REDUCE_THREADS) {
        uint base = g * terms;
        for (uint t = 0u; t < terms; ++t) {
            acc[t] = solinas_add(acc[t], partials[base + t]);
        }
    }
    for (uint t = 0u; t < terms; ++t) {
        SolinasFp128 s = akita_simd_sum(acc[t]);
        if (lane == 0u) {
            scratch[t * 8u + simd_id] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local < terms) {
        SolinasFp128 total = solinas_zero();
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            total = solinas_add(total, scratch[local * 8u + s]);
        }
        totals[local] = total;
    }
}

kernel void akita_prefix_lane_round(
    device const SolinasFp128 *witness_in [[buffer(0)]],
    device const SolinasFp128 *weights_in [[buffer(1)]],
    device SolinasFp128 *witness_out [[buffer(2)]],
    device SolinasFp128 *weights_out [[buffer(3)]],
    device const SolinasFp128 *first [[buffer(4)]],
    device const SolinasFp128 *second [[buffer(5)]],
    device SolinasFp128 *partials [[buffer(6)]],
    constant PrefixLaneShape &shape [[buffer(7)]],
    constant SolinasFp128 &challenge [[buffer(8)]],
    uint local [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    threadgroup SolinasFp128 scratch[20];
    SolinasFp128 s0 = solinas_zero(), s1 = solinas_zero(), s2 = solinas_zero();
    SolinasFp128 r0 = solinas_zero(), r1 = solinas_zero();
    SolinasFp128 one = SolinasFp128{uint4(1u, 0u, 0u, 0u)};
    uint begin = group * shape.tile, end = min(begin + shape.tile, shape.pairs);
    uint mask = (1u << shape.low_bits) - 1u;
    bool single_high = shape.tile <= (1u << shape.low_bits);

    for (uint i = begin + local; i < end; i += PREFIX_THREADS) {
        uint left_idx = 2u * i, right_idx = left_idx + 1u;
        SolinasFp128 w0, w1, q0, q1;
        if (shape.fold != 0u) {
            uint s = 4u * i;
            w0 = prefix_fold_pair(witness_in, s, shape.in_live, challenge);
            witness_out[left_idx] = w0;
            if (right_idx < shape.out_live) {
                w1 = prefix_fold_pair(witness_in, s + 2u, shape.in_live, challenge);
                witness_out[right_idx] = w1;
            } else {
                w1 = solinas_zero();
            }
            q0 = prefix_fold_pair(weights_in, s, shape.in_weight_len, challenge);
            weights_out[left_idx] = q0;
            q1 = prefix_fold_pair(weights_in, s + 2u, shape.in_weight_len, challenge);
            weights_out[right_idx] = q1;
        } else {
            w0 = left_idx < shape.in_live ? witness_in[left_idx] : solinas_zero();
            w1 = right_idx < shape.in_live ? witness_in[right_idx] : solinas_zero();
            q0 = left_idx < shape.in_weight_len ? weights_in[left_idx] : solinas_zero();
            q1 = right_idx < shape.in_weight_len ? weights_in[right_idx] : solinas_zero();
        }
        SolinasFp128 dw = solinas_sub(w1, w0);
        SolinasFp128 eq = single_high
            ? first[i & mask]
            : solinas_mul_wide(first[i & mask], second[i >> shape.low_bits]);
        prefix_norm_step(w0, dw, eq, shape.needs_linear, one, s0, s1, s2);
        r0 = solinas_add(r0, solinas_mul_wide(w1, q1));
        r1 = solinas_add(r1, solinas_mul_wide(dw, solinas_sub(q1, q0)));
    }

    SolinasFp128 terms[5] = {s0, s1, s2, r0, r1};
    SolinasFp128 high = single_high ? second[begin >> shape.low_bits] : one;
    prefix_reduce_4simds<5u>(terms, scratch, local, lane, simd_id, single_high, high, partials, group);
}

kernel void akita_prefix_fold_tail(
    device const SolinasFp128 *input [[buffer(0)]],
    device SolinasFp128 *output [[buffer(1)]],
    constant SolinasFp128 &challenge [[buffer(2)]],
    constant PrefixTailBounds &bounds [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    uint out_idx = bounds.start_out + gid;
    if (out_idx < bounds.end_out) {
        output[out_idx] = prefix_fold_pair(input, 2u * out_idx, bounds.in_len, challenge);
    }
}
