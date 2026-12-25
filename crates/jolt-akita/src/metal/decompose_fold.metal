#include <metal_stdlib>
using namespace metal;

constant uint DF_BAND_SIZE = 8u;
#define DF_INLINE static inline __attribute__((always_inline))

struct DenseDecomposeFoldParams {
    uint ring_d, positions_per_block, num_chunks, num_digits, log_basis, live_ring_elems;
    uint block_segs, digit_bands;
    uint aligned_start_lo, aligned_start_hi, aligned_end_lo, aligned_end_hi;
    uint threshold[4], bias_nonneg[6], bias_neg[6];
};

struct Words6 { uint w0, w1, w2, w3, w4, w5; };

DF_INLINE uint4 df_read_fp128(
    device const uint4 *coeffs, device const uint4 *edge_coeffs,
    ulong idx, ulong aligned_start, ulong aligned_end)
{
    if (idx >= aligned_start && idx < aligned_end) {
        return coeffs[idx - aligned_start];
    }
    return edge_coeffs[idx < aligned_start ? idx : aligned_start + (idx - aligned_end)];
}

DF_INLINE Words6 df_biased_192(uint4 v, constant DenseDecomposeFoldParams &params) {
    bool neg = (v.w > params.threshold[3])
        || (v.w == params.threshold[3]
            && (v.z > params.threshold[2]
                || (v.z == params.threshold[2]
                    && (v.y > params.threshold[1]
                        || (v.y == params.threshold[1] && v.x > params.threshold[0])))));
    uint b0 = neg ? params.bias_neg[0] : params.bias_nonneg[0];
    uint b1 = neg ? params.bias_neg[1] : params.bias_nonneg[1];
    uint b2 = neg ? params.bias_neg[2] : params.bias_nonneg[2];
    uint b3 = neg ? params.bias_neg[3] : params.bias_nonneg[3];
    uint b4 = neg ? params.bias_neg[4] : params.bias_nonneg[4];
    uint b5 = neg ? params.bias_neg[5] : params.bias_nonneg[5];
    uint w0 = v.x + b0, c0 = uint(w0 < v.x);
    uint t1 = v.y + b1, w1 = t1 + c0, c1 = uint(t1 < v.y) + uint(w1 < t1);
    uint t2 = v.z + b2, w2 = t2 + c1, c2 = uint(t2 < v.z) + uint(w2 < t2);
    uint t3 = v.w + b3, w3 = t3 + c2, c3 = uint(t3 < v.w) + uint(w3 < t3);
    uint w4 = b4 + c3;
    return Words6{w0, w1, w2, w3, w4, b5 + uint(w4 < b4)};
}

DF_INLINE uint df_select_word(uint word, Words6 w) {
    return word == 0u ? w.w0
        : (word == 1u ? w.w1 : (word == 2u ? w.w2 : (word == 3u ? w.w3 : (word == 4u ? w.w4 : w.w5))));
}

DF_INLINE short df_extract_digit(
    Words6 w, uint level, uint num_digits, uint log_basis, uint mask, uint half_b)
{
    if (level >= num_digits) {
        return short(0);
    }
    uint shift = level * log_basis, word = shift >> 5u, bit = shift & 31u;
    uint field = df_select_word(word, w) >> bit;
    if (bit + log_basis > 32u) {
        field |= df_select_word(word + 1u, w) << (32u - bit);
    }
    return short(int(field & mask) - int(half_b));
}

DF_INLINE short4 df_extract_quad(
    Words6 w, uint base_level, uint num_digits, uint log_basis, uint mask, uint half_b)
{
    return short4(
        df_extract_digit(w, base_level, num_digits, log_basis, mask, half_b),
        df_extract_digit(w, base_level + 1u, num_digits, log_basis, mask, half_b),
        df_extract_digit(w, base_level + 2u, num_digits, log_basis, mask, half_b),
        df_extract_digit(w, base_level + 3u, num_digits, log_basis, mask, half_b));
}

DF_INLINE void df_write_plane(device int *out, ulong idx, int val, bool use_atomic) {
    if (!use_atomic) {
        out[idx] = val;
    } else if (val != 0) {
        atomic_fetch_add_explicit((device atomic_int *)&out[idx], val, memory_order_relaxed);
    }
}

// Scalar accumulators `a0..a7` avoid dynamically-indexed local arrays (which spill to stack).
kernel void jolt_dense_fp128_decompose_fold(
    device const uint4 *coeffs [[buffer(0)]],
    device const uint4 *edge_coeffs [[buffer(1)]],
    device const uint *challenge_offsets [[buffer(2)]],
    device const uint *challenge_terms [[buffer(3)]],
    device const uint *chunk_bounds [[buffer(4)]],
    device int *out [[buffer(5)]],
    constant DenseDecomposeFoldParams &params [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    uint band = tg_id % params.digit_bands, rem0 = tg_id / params.digit_bands;
    uint seg = rem0 % params.block_segs, rem1 = rem0 / params.block_segs;
    uint pos = rem1 % params.positions_per_block, chunk_idx = rem1 / params.positions_per_block;
    if (chunk_idx >= params.num_chunks) {
        return;
    }

    uint d_base = band * DF_BAND_SIZE;
    uint band_len = min(d_base + DF_BAND_SIZE, params.num_digits) - d_base;
    uint range_start = chunk_bounds[2u * chunk_idx], range_end = chunk_bounds[2u * chunk_idx + 1u];
    uint total_blocks = range_end > range_start ? (range_end - range_start) : 0u;
    uint blocks_per_seg = (total_blocks + params.block_segs - 1u) / params.block_segs;
    uint b_start = range_start + seg * blocks_per_seg;
    uint b_end = min(b_start + blocks_per_seg, range_end);
    if (b_start >= b_end) {
        return;
    }

    uint ring_d = params.ring_d, num_digits = params.num_digits, log_basis = params.log_basis;
    ulong aligned_start = akita_u64(params.aligned_start_lo, params.aligned_start_hi);
    ulong aligned_end = akita_u64(params.aligned_end_lo, params.aligned_end_hi);
    uint mask = (1u << log_basis) - 1u, half_b = 1u << (log_basis - 1u);

    threadgroup short4 dig_buf0[512], dig_buf1[512];
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0, a4 = 0, a5 = 0, a6 = 0, a7 = 0;

    for (uint b = b_start; b < b_end; ++b) {
        uint ring_idx = b * params.positions_per_block + pos;
        if (ring_idx >= params.live_ring_elems) {
            break;
        }
        uint4 v0 = df_read_fp128(coeffs, edge_coeffs, (ulong)ring_idx * ring_d + tid, aligned_start, aligned_end);
        Words6 w = df_biased_192(v0, params);
        dig_buf0[tid] = df_extract_quad(w, d_base, num_digits, log_basis, mask, half_b);
        if (band_len > 4u) {
            dig_buf1[tid] = df_extract_quad(w, d_base + 4u, num_digits, log_basis, mask, half_b);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint t0 = challenge_offsets[b], t1 = challenge_offsets[b + 1u];
        for (uint t = t0; t < t1; ++t) {
            uint packed = challenge_terms[t];
            uint exp = packed & 0xFFFFu;
            int coeff = int(short(packed >> 16u));
            uint src0 = (tid >= exp) ? (tid - exp) : (tid + ring_d - exp);
            int s0 = (tid >= exp) ? coeff : -coeff;
            short4 d0 = dig_buf0[src0];
            a0 += int(d0.x) * s0; a1 += int(d0.y) * s0; a2 += int(d0.z) * s0; a3 += int(d0.w) * s0;
            if (band_len > 4u) {
                short4 d1 = dig_buf1[src0];
                a4 += int(d1.x) * s0; a5 += int(d1.y) * s0; a6 += int(d1.z) * s0; a7 += int(d1.w) * s0;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool use_atomic = (params.block_segs != 1u);
    ulong pos_out_base = ((ulong)chunk_idx * params.positions_per_block + pos) * num_digits;
    #define DF_STORE(k, acc) \
        if (band_len > (k)) { \
            df_write_plane(out, (pos_out_base + d_base + (k)) * ring_d + tid, (acc), use_atomic); \
        }
    DF_STORE(0u, a0) DF_STORE(1u, a1) DF_STORE(2u, a2) DF_STORE(3u, a3)
    DF_STORE(4u, a4) DF_STORE(5u, a5) DF_STORE(6u, a6) DF_STORE(7u, a7)
    #undef DF_STORE
}
