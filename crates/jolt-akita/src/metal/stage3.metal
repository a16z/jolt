#define S3_INLINE static inline __attribute__((always_inline))

struct Stage3Params {
    uint coeff_len, rows, seg_rows, num_segments, coeff_tiles, group_threads;
    uint aligned_start_lo, aligned_start_hi, aligned_end_lo, aligned_end_hi;
};

template <typename F>
S3_INLINE F s3_read_setup(
    device const F *setup, device const F *edge_setup,
    ulong idx, ulong aligned_start, ulong aligned_end)
{
    if (idx >= aligned_start && idx < aligned_end) {
        return setup[idx - aligned_start];
    }
    return edge_setup[idx < aligned_start ? idx : aligned_start + (idx - aligned_end)];
}

template <typename F>
kernel void jolt_stage3_contract_coeffs(
    device const F *setup [[buffer(0)]],
    device const F *edge_setup [[buffer(1)]],
    device const F *index_weights [[buffer(2)]],
    device F *partial_out [[buffer(3)]],
    constant Stage3Params &params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    uint tile = tg_id % params.coeff_tiles, seg = tg_id / params.coeff_tiles;
    uint c = tile * threads + tid;
    if (seg >= params.num_segments || c >= params.coeff_len) {
        return;
    }
    uint r_start = seg * params.seg_rows;
    uint r_end = metal::min(r_start + params.seg_rows, params.rows);
    ulong aligned_start = akita_u64(params.aligned_start_lo, params.aligned_start_hi);
    ulong aligned_end = akita_u64(params.aligned_end_lo, params.aligned_end_hi);

    using Accum = typename jolt::WithAccumulator<F>::Accumulator;
    Accum acc = Accum::zero();
    if (r_start < r_end) {
        ulong stride = (ulong)params.coeff_len;
        ulong base_flat = (ulong)r_start * stride + (ulong)c;
        ulong last_flat = (ulong)(r_end - 1u) * stride + (ulong)c;
        if (base_flat >= aligned_start && last_flat < aligned_end) {
            ulong idx = base_flat - aligned_start;
            for (uint r = r_start; r < r_end; ++r) {
                F w = index_weights[r];
                if ((w.limb.x | w.limb.y | w.limb.z | w.limb.w) != 0u) {
                    acc.fmadd(setup[idx], w);
                }
                idx += stride;
            }
        } else {
            ulong flat = base_flat;
            for (uint r = r_start; r < r_end; ++r) {
                F w = index_weights[r];
                if ((w.limb.x | w.limb.y | w.limb.z | w.limb.w) != 0u) {
                    acc.fmadd(s3_read_setup(setup, edge_setup, flat, aligned_start, aligned_end), w);
                }
                flat += stride;
            }
        }
    }
    partial_out[(ulong)seg * (ulong)params.coeff_len + (ulong)c] = acc.reduce();
}

template <typename F>
kernel void jolt_stage3_contract_coeffs_reduce(
    device const F *partial_out [[buffer(0)]],
    device F *out [[buffer(1)]],
    constant Stage3Params &params [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.coeff_len) {
        return;
    }
    uint4 low = uint4(0u);
    ulong carries = 0ul, stride = (ulong)params.coeff_len, idx = (ulong)gid;
    for (uint seg = 0u; seg < params.num_segments; ++seg) {
        uint4 v = partial_out[idx].limb;
        ulong s0 = (ulong)low.x + (ulong)v.x;
        ulong s1 = (ulong)low.y + (ulong)v.y + (s0 >> 32);
        ulong s2 = (ulong)low.z + (ulong)v.z + (s1 >> 32);
        ulong s3 = (ulong)low.w + (ulong)v.w + (s2 >> 32);
        low = uint4(uint(s0), uint(s1), uint(s2), uint(s3));
        carries += (s3 >> 32);
        idx += stride;
    }
    out[gid] = F::from_carried_sum(low, carries);
}

template <typename F>
kernel void jolt_stage3_contract_indices(
    device const F *setup [[buffer(0)]],
    device const F *edge_setup [[buffer(1)]],
    device const F *coeff_eq [[buffer(2)]],
    device F *out [[buffer(3)]],
    constant Stage3Params &params [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    // 16 KiB + 4 KiB = 20 KiB TG memory (supports coeff_len <= 1024, threads <= 256).
    threadgroup F tg_eq[1024];
    threadgroup F red[256];

    uint coeff_len = params.coeff_len;
    for (uint i = tid; i < coeff_len; i += threads) {
        tg_eq[i] = coeff_eq[i];
    }
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);

    uint group_threads = params.group_threads;
    uint rows_per_tg = threads / group_threads;
    uint local_row = tid / group_threads, lane = tid % group_threads;
    uint row = tg_id * rows_per_tg + local_row;

    F partial = F::zero();
    if (row < params.rows) {
        ulong aligned_start = akita_u64(params.aligned_start_lo, params.aligned_start_hi);
        ulong aligned_end = akita_u64(params.aligned_end_lo, params.aligned_end_hi);
        ulong row_base = (ulong)row * (ulong)coeff_len;
        using Accum = typename jolt::WithAccumulator<F>::Accumulator;
        Accum acc = Accum::zero();
        if (row_base >= aligned_start && row_base + (ulong)coeff_len <= aligned_end) {
            ulong base = row_base - aligned_start;
            for (uint c = lane; c < coeff_len; c += group_threads) {
                F eq_val = tg_eq[c];
                if ((eq_val.limb.x | eq_val.limb.y | eq_val.limb.z | eq_val.limb.w) != 0u) {
                    acc.fmadd(setup[base + (ulong)c], eq_val);
                }
            }
        } else {
            for (uint c = lane; c < coeff_len; c += group_threads) {
                F eq_val = tg_eq[c];
                if ((eq_val.limb.x | eq_val.limb.y | eq_val.limb.z | eq_val.limb.w) != 0u) {
                    acc.fmadd(s3_read_setup(setup, edge_setup, row_base + (ulong)c, aligned_start, aligned_end), eq_val);
                }
            }
        }
        partial = acc.reduce();
    }

    red[tid] = partial;
    metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    for (uint stride = group_threads >> 1u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            red[tid] = red[tid] + red[tid + stride];
        }
        metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
    }
    if (lane == 0u && row < params.rows) {
        out[row] = red[tid];
    }
}
