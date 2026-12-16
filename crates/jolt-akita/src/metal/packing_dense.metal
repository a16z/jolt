#define DP_INLINE static inline __attribute__((always_inline))

struct DensePackingParams {
    uint ring_d, subring_dim, stride, positions_per_block, num_live_blocks, num_live_positions;
    uint seg_positions, segments_per_block, coeff_tiles, bit_width;
    uint live_coeff_len_lo, live_coeff_len_hi;
    uint storage_bytes_lo, storage_bytes_hi;
    uint aligned_start_lo, aligned_start_hi;
    uint aligned_end_lo, aligned_end_hi;
};

struct PackingSlot { uint block, seg, c, first_pos, p_start, p_end; };

DP_INLINE bool decode_packing_slot(
    constant DensePackingParams &params, uint tg_id, uint tid, uint threads,
    thread PackingSlot &slot)
{
    uint tile = tg_id % params.coeff_tiles;
    uint block_seg = tg_id / params.coeff_tiles;
    slot.seg = block_seg % params.segments_per_block;
    slot.block = block_seg / params.segments_per_block;
    slot.c = tile * threads + tid;
    if (slot.block >= params.num_live_blocks || slot.c >= params.ring_d) {
        return false;
    }
    slot.first_pos = slot.block * params.positions_per_block;
    uint rem = slot.first_pos < params.num_live_positions
        ? (params.num_live_positions - slot.first_pos) : 0u;
    uint block_live = metal::min(params.positions_per_block, rem);
    slot.p_start = slot.seg * params.seg_positions;
    slot.p_end = metal::min(slot.p_start + params.seg_positions, block_live);
    return true;
}

DP_INLINE jolt::fp128_detail::Words<6> scale_small_u32(uint4 a, uint mag) {
    if (mag == 1u) {
        return jolt::fp128_detail::Words<6>{a.x, a.y, a.z, a.w, 0u, 0u};
    }
    // Exact 128 x 32 -> 160 bit product; mulhi <= 0xFFFFFFFE so carry + mulhi never wraps u32.
    uint p0_lo = a.x * mag, p0_hi = metal::mulhi(a.x, mag);
    uint p1_lo = a.y * mag, p1_hi = metal::mulhi(a.y, mag);
    uint s1 = p1_lo + p0_hi, c1 = uint(s1 < p1_lo) + p1_hi;
    uint p2_lo = a.z * mag, p2_hi = metal::mulhi(a.z, mag);
    uint s2 = p2_lo + c1, c2 = uint(s2 < p2_lo) + p2_hi;
    uint p3_lo = a.w * mag, p3_hi = metal::mulhi(a.w, mag);
    uint s3 = p3_lo + c2, c3 = uint(s3 < p3_lo) + p3_hi;
    return jolt::fp128_detail::Words<6>{p0_lo, s1, s2, s3, c3, 0u};
}

DP_INLINE int decode_packed_digit(
    device const uchar *storage, ulong storage_bytes, uint bit_width, ulong index)
{
    ulong bit_pos = index * (ulong)bit_width;
    ulong byte_idx = bit_pos >> 3ul;
    uint lo = byte_idx < storage_bytes ? uint(storage[byte_idx]) : 0u;
    uint hi = (byte_idx + 1ul) < storage_bytes ? uint(storage[byte_idx + 1ul]) : 0u;
    uint bits = ((lo | (hi << 8u)) >> uint(bit_pos & 7ul)) & ((1u << bit_width) - 1u);
    return int(bits) - int((bits & (1u << (bit_width - 1u))) << 1u);
}

template <typename F>
kernel void jolt_dense_coeff_packing(
    device const F *coeffs [[buffer(0)]],
    device const F *pos_weights [[buffer(1)]],
    device F *partial_out [[buffer(2)]],
    constant DensePackingParams &params [[buffer(3)]],
    device const F *edge_coeffs [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    PackingSlot slot;
    if (!decode_packing_slot(params, tg_id, tid, threads, slot)) {
        return;
    }
    ulong live_coeff_len = akita_u64(params.live_coeff_len_lo, params.live_coeff_len_hi);
    ulong aligned_start = akita_u64(params.aligned_start_lo, params.aligned_start_hi);
    ulong aligned_end = akita_u64(params.aligned_end_lo, params.aligned_end_hi);
    using Accum = typename jolt::WithAccumulator<F>::Accumulator;
    Accum acc = Accum::zero();
    if (slot.p_start < slot.p_end) {
        ulong stride_d = (ulong)params.ring_d;
        ulong base_flat = ((ulong)slot.first_pos + (ulong)slot.p_start) * stride_d + (ulong)slot.c;
        ulong last_flat = ((ulong)slot.first_pos + (ulong)(slot.p_end - 1u)) * stride_d + (ulong)slot.c;
        if (last_flat < live_coeff_len && base_flat >= aligned_start && last_flat < aligned_end) {
            ulong idx = base_flat - aligned_start;
            for (uint p = slot.p_start; p < slot.p_end; ++p) {
                F val = coeffs[idx];
                if ((val.limb.x | val.limb.y | val.limb.z | val.limb.w) != 0u) {
                    acc.fmadd(val, pos_weights[p]);
                }
                idx += stride_d;
            }
        } else {
            for (uint p = slot.p_start; p < slot.p_end; ++p) {
                ulong flat_idx = ((ulong)slot.first_pos + (ulong)p) * stride_d + (ulong)slot.c;
                if (flat_idx >= live_coeff_len) {
                    break;
                }
                F val = (flat_idx >= aligned_start && flat_idx < aligned_end)
                    ? coeffs[flat_idx - aligned_start]
                    : edge_coeffs[flat_idx < aligned_start ? flat_idx : aligned_start + (flat_idx - aligned_end)];
                if ((val.limb.x | val.limb.y | val.limb.z | val.limb.w) != 0u) {
                    acc.fmadd(val, pos_weights[p]);
                }
            }
        }
    }
    ulong out_idx = ((ulong)slot.block * (ulong)params.segments_per_block + (ulong)slot.seg)
        * (ulong)params.ring_d + (ulong)slot.c;
    partial_out[out_idx] = acc.reduce();
}

template <typename F>
kernel void jolt_packed_digits_coeff_packing(
    device const uchar *storage [[buffer(0)]],
    device const F *pos_weights [[buffer(1)]],
    device F *partial_out [[buffer(2)]],
    constant DensePackingParams &params [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    PackingSlot slot;
    if (!decode_packing_slot(params, tg_id, tid, threads, slot)) {
        return;
    }
    ulong live_coeff_len = akita_u64(params.live_coeff_len_lo, params.live_coeff_len_hi);
    ulong storage_bytes = akita_u64(params.storage_bytes_lo, params.storage_bytes_hi);
    using SignedAccum = typename jolt::WithAccumulator<F>::SmallScalarAccumulator;
    SignedAccum acc = SignedAccum::zero();
    if (slot.p_start < slot.p_end) {
        ulong stride_d = (ulong)params.ring_d;
        ulong first_flat = ((ulong)slot.first_pos + (ulong)slot.p_start) * stride_d + (ulong)slot.c;
        ulong last_flat = ((ulong)slot.first_pos + (ulong)(slot.p_end - 1u)) * stride_d + (ulong)slot.c;
        uint bw = params.bit_width;
        // `ring_d >= 32` is a power of two, so `ring_d * bw` is byte-aligned and `bit_off` is loop-invariant.
        ulong first_bit = first_flat * (ulong)bw;
        ulong byte_idx = first_bit >> 3ul;
        ulong byte_stride = (stride_d * (ulong)bw) >> 3ul;
        ulong last_byte = byte_idx + (ulong)(slot.p_end - slot.p_start - 1u) * byte_stride;
        uint bit_off = uint(first_bit & 7ul);
        bool needs_hi = (bit_off + bw) > 8u;

        if (last_flat < live_coeff_len && (last_byte + ulong(needs_hi)) < storage_bytes) {
            uint mask = (1u << bw) - 1u, sign_bit = 1u << (bw - 1u);
            for (uint p = slot.p_start; p < slot.p_end; ++p) {
                uint raw = uint(storage[byte_idx]);
                if (needs_hi) {
                    raw |= uint(storage[byte_idx + 1ul]) << 8u;
                }
                byte_idx += byte_stride;
                uint bits = (raw >> bit_off) & mask;
                int digit = int(bits) - int((bits & sign_bit) << 1u);
                if (digit != 0) {
                    bool neg = digit < 0;
                    acc.add_signed(scale_small_u32(pos_weights[p].limb, neg ? uint(-digit) : uint(digit)), neg);
                }
            }
        } else {
            for (uint p = slot.p_start; p < slot.p_end; ++p) {
                ulong flat_idx = ((ulong)slot.first_pos + (ulong)p) * stride_d + (ulong)slot.c;
                if (flat_idx >= live_coeff_len) {
                    break;
                }
                int digit = decode_packed_digit(storage, storage_bytes, bw, flat_idx);
                if (digit != 0) {
                    bool neg = digit < 0;
                    acc.add_signed(scale_small_u32(pos_weights[p].limb, neg ? uint(-digit) : uint(digit)), neg);
                }
            }
        }
    }
    ulong out_idx = ((ulong)slot.block * (ulong)params.segments_per_block + (ulong)slot.seg)
        * (ulong)params.ring_d + (ulong)slot.c;
    partial_out[out_idx] = acc.reduce();
}

template <typename F>
kernel void jolt_dense_coeff_packing_reduce(
    device const F *partial_out [[buffer(0)]],
    device const F *packing_weights [[buffer(1)]],
    device F *out [[buffer(2)]],
    constant DensePackingParams &params [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= params.num_live_blocks * params.subring_dim) {
        return;
    }
    uint block = gid / params.subring_dim, sub = gid % params.subring_dim;
    ulong block_base = (ulong)block * (ulong)params.segments_per_block * (ulong)params.ring_d;

    using Accum = typename jolt::WithAccumulator<F>::Accumulator;
    Accum total = Accum::zero();
    for (uint j = 0u; j < params.stride; ++j) {
        uint c = sub * params.stride + j;
        uint4 low = uint4(0u);
        ulong carries = 0ul;
        for (uint seg = 0u; seg < params.segments_per_block; ++seg) {
            uint4 v = partial_out[block_base + (ulong)seg * (ulong)params.ring_d + (ulong)c].limb;
            ulong s0 = (ulong)low.x + (ulong)v.x;
            ulong s1 = (ulong)low.y + (ulong)v.y + (s0 >> 32);
            ulong s2 = (ulong)low.z + (ulong)v.z + (s1 >> 32);
            ulong s3 = (ulong)low.w + (ulong)v.w + (s2 >> 32);
            low = uint4(uint(s0), uint(s1), uint(s2), uint(s3));
            carries += (s3 >> 32);
        }
        F coeff_sum = F::from_carried_sum(low, carries);
        if ((coeff_sum.limb.x | coeff_sum.limb.y | coeff_sum.limb.z | coeff_sum.limb.w) != 0u) {
            total.fmadd(coeff_sum, packing_weights[j]);
        }
    }
    out[gid] = total.reduce();
}
