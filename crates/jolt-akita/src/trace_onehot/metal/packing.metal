struct TracePackingParams {
    uint num_columns, segment_positions, num_positions, first_position, num_segments, packed_format;
};

// 4-plane compact staging (bit 63 of RAM marks committed-zero rows); bank-conflict-free
// 160-bit per-bucket sums in TG memory (`hist[limb * 512 + lane * 32 + r]`).
template <typename F>
kernel void jolt_trace_onehot_packing_compact(
    device const uchar *packed [[buffer(0)]],
    device const F *weights [[buffer(1)]],
    device F *out [[buffer(2)]],
    constant TracePackingParams &params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    threadgroup metal::atomic_uint hist[5u * 16u * 32u];

    uint segment = tg_id / params.num_columns;
    if (segment >= params.num_segments) {
        return;
    }
    uint column = tg_id % params.num_columns;
    uint instruction = params.packed_format & 255u;
    uint bytecode = (params.packed_format >> 8u) & 255u;
    uint plane, shift;
    if (column < instruction) {
        uint full_shift = 4u * (instruction - 1u - column);
        plane = full_shift < 64u ? 1u : 0u;
        shift = full_shift & 63u;
    } else if (column < instruction + bytecode) {
        plane = 2u;
        shift = 4u * (instruction + bytecode - 1u - column);
    } else {
        plane = 3u;
        shift = 4u * (params.num_columns - 1u - column);
    }
    device const ulong *words = reinterpret_cast<device const ulong *>(packed)
        + (ulong)plane * (ulong)params.num_positions * 32ul;

    for (uint i = tid; i < 5u * 16u * 32u; i += threads) {
        metal::atomic_store_explicit(&hist[i], 0u, metal::memory_order_relaxed);
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint r = tid & 31u, p_off = tid >> 5u, p_stride = threads >> 5u;
    uint position_start = segment * params.segment_positions;
    uint position_end = position_start
        + metal::min(params.segment_positions, params.num_positions - position_start);

    device const F *seg_weights = weights + (ulong)params.first_position;
    for (uint position = position_start + p_off; position < position_end; position += p_stride) {
        ulong word = words[(ulong)position * 32ul + (ulong)r];
        uint h = uint(word >> shift) & 15u;
        if (!(plane == 3u ? (word >> 63u) != 0ul : h != 0u)) {
            continue;
        }
        uint4 weight = seg_weights[position].limb;
        uint slot = h * 32u + r;
        // Carry stays in {0, 1}: if `w_k + c` wraps to 0 then `prev > 0xffffffffu - 0` is false.
        uint prev0 =
            metal::atomic_fetch_add_explicit(&hist[slot], weight.x, metal::memory_order_relaxed);
        uint c0 = prev0 > (0xffffffffu - weight.x) ? 1u : 0u;
        uint a1 = weight.y + c0;
        uint c1 = a1 < weight.y ? 1u : 0u;
        uint prev1 =
            metal::atomic_fetch_add_explicit(&hist[512u + slot], a1, metal::memory_order_relaxed);
        c1 += prev1 > (0xffffffffu - a1) ? 1u : 0u;
        uint a2 = weight.z + c1;
        uint c2 = a2 < weight.z ? 1u : 0u;
        uint prev2 =
            metal::atomic_fetch_add_explicit(&hist[1024u + slot], a2, metal::memory_order_relaxed);
        c2 += prev2 > (0xffffffffu - a2) ? 1u : 0u;
        uint a3 = weight.w + c2;
        uint c3 = a3 < weight.w ? 1u : 0u;
        uint prev3 =
            metal::atomic_fetch_add_explicit(&hist[1536u + slot], a3, metal::memory_order_relaxed);
        c3 += prev3 > (0xffffffffu - a3) ? 1u : 0u;
        if (c3 != 0u) {
            metal::atomic_fetch_add_explicit(&hist[2048u + slot], c3, metal::memory_order_relaxed);
        }
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    device F *dst = out + (((ulong)segment * (ulong)params.num_columns + (ulong)column) * 512ul);
    for (uint idx = tid; idx < 512u; idx += threads) {
        uint slot = (idx & 15u) * 32u + (idx >> 4u);
        uint4 low = uint4(
            metal::atomic_load_explicit(&hist[slot], metal::memory_order_relaxed),
            metal::atomic_load_explicit(&hist[512u + slot], metal::memory_order_relaxed),
            metal::atomic_load_explicit(&hist[1024u + slot], metal::memory_order_relaxed),
            metal::atomic_load_explicit(&hist[1536u + slot], metal::memory_order_relaxed));
        uint carries = metal::atomic_load_explicit(&hist[2048u + slot], metal::memory_order_relaxed);
        dst[idx] = F::from_carried_sum(low, (ulong)carries);
    }
}

template <typename F>
kernel void jolt_trace_onehot_packing_reduce(
    device F *out [[buffer(0)]],
    constant TracePackingParams &params [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    ulong stride = (ulong)params.num_columns * 512ul;
    if ((ulong)gid >= stride) {
        return;
    }
    uint4 low = uint4(0u);
    uint carries = 0u;
    for (uint segment = 0u; segment < params.num_segments; ++segment) {
        uint4 v = out[(ulong)segment * stride + (ulong)gid].limb;
        ulong s0 = (ulong)low.x + (ulong)v.x;
        ulong s1 = (ulong)low.y + (ulong)v.y + (s0 >> 32);
        ulong s2 = (ulong)low.z + (ulong)v.z + (s1 >> 32);
        ulong s3 = (ulong)low.w + (ulong)v.w + (s2 >> 32);
        low = uint4((uint)s0, (uint)s1, (uint)s2, (uint)s3);
        carries += (uint)(s3 >> 32);
    }
    out[gid] = F::from_carried_sum(low, (ulong)carries);
}
