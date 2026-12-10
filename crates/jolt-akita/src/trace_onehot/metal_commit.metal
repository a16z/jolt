#include <metal_stdlib>
using namespace metal;

// 29-bit NTT prime (1024 | Q - 1, g = 13): balanced base-2^16 digits have
// |d| <= 32768 so 256 * 32 * 32768 < Q/2, and 7 * Q < 2^32 allows lazy [0, 2Q)/[0, 3Q) ops.
constant uint JOLT_COMMIT_Q = 539489281u;
constant uint JOLT_COMMIT_Q_2 = 1078978562u;
constant uint JOLT_COMMIT_Q_3 = 1618467843u;
constant uint JOLT_COMMIT_Q_INV = 3764915201u;

#define CM_INLINE __attribute__((always_inline)) static inline

CM_INLINE uint jolt_commit_add(uint a, uint b) {
    uint s = a + b;
    return s >= JOLT_COMMIT_Q ? s - JOLT_COMMIT_Q : s;
}

CM_INLINE uint jolt_commit_add2(uint a, uint b) {
    uint s = a + b;
    return s >= JOLT_COMMIT_Q_2 ? s - JOLT_COMMIT_Q_2 : s;
}

CM_INLINE uint jolt_commit_sub2(uint a, uint b) {
    return a >= b ? a - b : a + JOLT_COMMIT_Q_2 - b;
}

CM_INLINE uint jolt_commit_sub_q2(uint a) {
    return a >= JOLT_COMMIT_Q_2 ? a - JOLT_COMMIT_Q_2 : a;
}

CM_INLINE uint jolt_commit_mont_mul(uint a, uint b) {
    uint lo = a * b;
    uint hi = mulhi(a, b);
    uint k = mulhi(lo * JOLT_COMMIT_Q_INV, JOLT_COMMIT_Q);
    return hi >= k ? hi - k : hi - k + JOLT_COMMIT_Q;
}

CM_INLINE uint jolt_commit_mont_mul_pre_lazy(uint a, uint b, uint b_inv) {
    return mulhi(a, b) + JOLT_COMMIT_Q - mulhi(a * b_inv, JOLT_COMMIT_Q);
}

CM_INLINE uint jolt_commit_butterfly(
    threadgroup const uint *src,
    device const uint *twiddles,
    uint k,
    uint stage)
{
    uint span = 256u >> stage;
    uint u = src[k & ~span];
    uint v = src[k | span];
    return (k & span) != 0u
        ? jolt_commit_mont_mul(u + JOLT_COMMIT_Q - v, twiddles[(k & (span - 1u)) << stage])
        : jolt_commit_add(u, v);
}

struct TraceReduceParams {
    uint num_columns;
    uint num_groups;
};

// `MAX_DISPATCH_GROUPS` in metal_commit.rs; the dispatch checks the size.
struct TraceChunkGroups {
    uint2 chunks[16];
};

// Sums per-chunk centered i32 NTT outputs (< 2^29) over at most 32 chunks into exact i64 sums.
kernel void jolt_trace_onehot_ntt_reduce(
    device const int *chunk_out [[buffer(0)]],
    device long *reduced_out [[buffer(1)]],
    constant TraceReduceParams &params [[buffer(2)]],
    constant TraceChunkGroups &groups [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    ulong stride = (ulong)params.num_columns * 4096ul;
    ulong group = (ulong)gid / stride;
    ulong offset = (ulong)gid - group * stride;
    if (group >= (ulong)params.num_groups) {
        return;
    }
    uint2 chunks = groups.chunks[group];
    long sum = 0l;
    for (uint chunk = chunks.x; chunk < chunks.x + chunks.y; ++chunk) {
        sum += (long)chunk_out[(ulong)chunk * stride + offset];
    }
    reduced_out[gid] = sum;
}

struct TracePackedCommitParams {
    uint num_columns;
    uint chunk_positions;
    uint plane_stride;
    uint instruction_cols;
    uint bytecode_cols;
    uint ram_cols;
};

// `CHUNKS_PER_DISPATCH` in metal_commit.rs; the dispatch checks the size.
struct TraceChunkSlots {
    uint2 slots[32];
};

CM_INLINE uint jolt_commit_acc_mont4(uint acc, ulong T) {
    uint lo = (uint)T;
    uint hi = (uint)(T >> 32u);
    uint k = mulhi(lo * JOLT_COMMIT_Q_INV, JOLT_COMMIT_Q);
    uint s = acc + hi + JOLT_COMMIT_Q - k;
    return s >= JOLT_COMMIT_Q_3 ? s - JOLT_COMMIT_Q_3 : s;
}

CM_INLINE void jolt_commit_acc_col4(
    thread uint *acc, uint4 a0, uint4 a1, uint4 a2, uint4 a3, uint4 s)
{
    acc[0] = jolt_commit_acc_mont4(acc[0],
        (ulong)a0.x * s.x + (ulong)a1.x * s.y + (ulong)a2.x * s.z + (ulong)a3.x * s.w);
    acc[1] = jolt_commit_acc_mont4(acc[1],
        (ulong)a0.y * s.x + (ulong)a1.y * s.y + (ulong)a2.y * s.z + (ulong)a3.y * s.w);
    acc[2] = jolt_commit_acc_mont4(acc[2],
        (ulong)a0.z * s.x + (ulong)a1.z * s.y + (ulong)a2.z * s.z + (ulong)a3.z * s.w);
    acc[3] = jolt_commit_acc_mont4(acc[3],
        (ulong)a0.w * s.x + (ulong)a1.w * s.y + (ulong)a2.w * s.z + (ulong)a3.w * s.w);
}

// Montgomery 16-point DFT twiddles (`psi^e * 2^32 mod Q`) and `w * Q^-1 mod 2^32` partners.
constant uint JOLT_COMMIT_QT = 404342700u;
constant uint JOLT_COMMIT_QT_INV = 3948271532u;
constant uint JOLT_COMMIT_W16_1 = 236762035u;
constant uint JOLT_COMMIT_W16_1_INV = 121706419u;
constant uint JOLT_COMMIT_W16_2 = 30620817u;
constant uint JOLT_COMMIT_W16_2_INV = 1670514833u;
constant uint JOLT_COMMIT_W16_3 = 218835579u;
constant uint JOLT_COMMIT_W16_3_INV = 1962995323u;
constant uint JOLT_COMMIT_W16_6 = 85206638u;
constant uint JOLT_COMMIT_W16_6_INV = 3549515374u;
constant uint JOLT_COMMIT_W16_9 = 302727246u;
constant uint JOLT_COMMIT_W16_9_INV = 4173260878u;

// Inner 4-point DFT: inputs in [0, Q), outputs in [0, 4Q) < 2^32.
CM_INLINE uint4 jolt_commit_dft4_in(uint u0, uint u1, uint u2, uint u3) {
    uint es = u0 + u2;
    uint ed = u0 + JOLT_COMMIT_Q - u2;
    uint os = u1 + u3;
    uint od = jolt_commit_mont_mul_pre_lazy(
        u1 + JOLT_COMMIT_Q - u3, JOLT_COMMIT_QT, JOLT_COMMIT_QT_INV);
    return uint4(es + os, ed + od, es + JOLT_COMMIT_Q_2 - os, ed + JOLT_COMMIT_Q_2 - od);
}

// Outer 4-point DFT: inputs and outputs in [0, 2Q).
CM_INLINE uint4 jolt_commit_dft4_s2(uint a0, uint a1, uint a2, uint a3) {
    uint es = jolt_commit_add2(a0, a2);
    uint ed = jolt_commit_sub2(a0, a2);
    uint os = jolt_commit_add2(a1, a3);
    uint od = jolt_commit_mont_mul_pre_lazy(
        a1 + JOLT_COMMIT_Q_2 - a3, JOLT_COMMIT_QT, JOLT_COMMIT_QT_INV);
    return uint4(
        jolt_commit_add2(es, os),
        jolt_commit_add2(ed, od),
        jolt_commit_sub2(es, os),
        jolt_commit_sub2(ed, od));
}

CM_INLINE void jolt_commit_store_dft4(
    threadgroup uint *tg_s_pos, uint off, uint simd_lane, uint a0, uint a1, uint a2, uint a3)
{
    uint4 o = jolt_commit_dft4_s2(a0, a1, a2, a3);
    tg_s_pos[off + 0u + simd_lane] = o.x;
    tg_s_pos[off + 128u + simd_lane] = o.y;
    tg_s_pos[off + 256u + simd_lane] = o.z;
    tg_s_pos[off + 384u + simd_lane] = o.w;
}

CM_INLINE void jolt_commit_radix4_const(
    threadgroup const uint *src,
    threadgroup uint *dst,
    constant uint *twiddles,
    uint group,
    uint stage)
{
    uint quarter = 128u >> stage;
    uint j = group & (quarter - 1u);
    uint k = ((group & ~(quarter - 1u)) << 2u) | j;
    uint a0 = src[k];
    uint a1 = src[k + quarter];
    uint a2 = src[k + 2u * quarter];
    uint a3 = src[k + 3u * quarter];
    uint x0 = jolt_commit_add(a0, a2);
    uint x1 = jolt_commit_add(a1, a3);
    uint x2 = jolt_commit_mont_mul(a0 + JOLT_COMMIT_Q - a2, twiddles[j << stage]);
    uint x3 = jolt_commit_mont_mul(a1 + JOLT_COMMIT_Q - a3, twiddles[(j + quarter) << stage]);
    uint second = twiddles[j << (stage + 1u)];
    dst[k] = jolt_commit_add(x0, x1);
    dst[k + quarter] = jolt_commit_mont_mul(x0 + JOLT_COMMIT_Q - x1, second);
    dst[k + 2u * quarter] = jolt_commit_add(x2, x3);
    dst[k + 3u * quarter] = jolt_commit_mont_mul(x2 + JOLT_COMMIT_Q - x3, second);
}

CM_INLINE uint jolt_sum_bucket_const(
    uint mh, uint hb, constant uint *powers, uint row_step32)
{
    uint sum = 0u;
    uint base_e = (row_step32 * hb) & 1023u;
    uint step16 = (row_step32 << 4u) & 1023u;
    while (mh != 0u) {
        uint r = ctz(mh);
        mh &= mh - 1u;
        sum = jolt_commit_add(sum, powers[(base_e + r * step16) & 1023u]);
    }
    return sum;
}

CM_INLINE uint4 jolt_eval_nibble_col(
    uint m_lo, uint hi0, uint hi1, uint hi2, uint hi3,
    uint base_h, constant uint *powers, uint row_step32)
{
    return (m_lo == 0u) ? uint4(0u) : jolt_commit_dft4_in(
        jolt_sum_bucket_const(m_lo & hi0, base_h, powers, row_step32),
        jolt_sum_bucket_const(m_lo & hi1, base_h + 4u, powers, row_step32),
        jolt_sum_bucket_const(m_lo & hi2, base_h + 8u, powers, row_step32),
        jolt_sum_bucket_const(m_lo & hi3, base_h + 12u, powers, row_step32));
}

CM_INLINE void jolt_packed_col_plane_shift(
    uint column,
    constant TracePackedCommitParams &params,
    thread uint &plane,
    thread uint &shift,
    thread bool &is_ram)
{
    is_ram = false;
    if (column < params.instruction_cols) {
        uint total_shift = 4u * (params.instruction_cols - 1u - column);
        plane = total_shift >= 64u ? 0u : 1u;
        shift = total_shift >= 64u ? total_shift - 64u : total_shift;
    } else if (column < params.instruction_cols + params.bytecode_cols) {
        plane = 2u;
        shift = 4u * (params.bytecode_cols - 1u - (column - params.instruction_cols));
    } else {
        plane = 3u;
        shift = 4u * (params.ram_cols - 1u - (column - params.instruction_cols - params.bytecode_cols));
        is_ram = true;
    }
}

// Evaluates one (column, position) one-hot polynomial at all 512 negacyclic points
// via 5-ballot nibble bucketing and a 4x4 16-point DFT per 32-lane simdgroup.
CM_INLINE void jolt_eval_packed_ballot5(
    device const ulong *plane_ptr,
    ulong row_base,
    uint shift,
    bool is_ram,
    bool valid_pos,
    constant uint *powers,
    uint row_step32,
    uint simd_lane,
    threadgroup uint *tg_s_pos)
{
    if (!valid_pos) {
        for (uint m = 0u; m < 16u; ++m) {
            tg_s_pos[m * 32u + simd_lane] = 0u;
        }
        return;
    }
    ulong word = plane_ptr[row_base + (ulong)simd_lane];
    uint h = (uint)((word >> shift) & 0xful);
    bool active = is_ram ? ((word >> 63u) != 0ul) : (h != 0u);
    uint m_act = (uint)(simd_vote::vote_t)simd_ballot(active);
    if (m_act == 0u) {
        for (uint m = 0u; m < 16u; ++m) {
            tg_s_pos[m * 32u + simd_lane] = 0u;
        }
        return;
    }
    uint b0 = (uint)(simd_vote::vote_t)simd_ballot((h & 1u) != 0u);
    uint b1 = (uint)(simd_vote::vote_t)simd_ballot((h & 2u) != 0u);
    uint b2 = (uint)(simd_vote::vote_t)simd_ballot((h & 4u) != 0u);
    uint b3 = (uint)(simd_vote::vote_t)simd_ballot((h & 8u) != 0u);
    uint nb0 = ~b0, nb1 = ~b1, nb2 = ~b2, nb3 = ~b3;
    uint hi0 = nb3 & nb2, hi1 = nb3 & b2, hi2 = b3 & nb2, hi3 = b3 & b2;

    uint4 r0 = jolt_eval_nibble_col(m_act & nb1 & nb0, hi0, hi1, hi2, hi3, 0u, powers, row_step32);
    uint4 r1 = jolt_eval_nibble_col(m_act & nb1 & b0,  hi0, hi1, hi2, hi3, 1u, powers, row_step32);
    uint4 r2 = jolt_eval_nibble_col(m_act & b1 & nb0,  hi0, hi1, hi2, hi3, 2u, powers, row_step32);
    uint4 r3 = jolt_eval_nibble_col(m_act & b1 & b0,   hi0, hi1, hi2, hi3, 3u, powers, row_step32);

    jolt_commit_store_dft4(tg_s_pos, 0u, simd_lane,
        jolt_commit_sub_q2(r0.x), jolt_commit_sub_q2(r1.x),
        jolt_commit_sub_q2(r2.x), jolt_commit_sub_q2(r3.x));
    jolt_commit_store_dft4(tg_s_pos, 32u, simd_lane,
        jolt_commit_sub_q2(r0.y),
        jolt_commit_mont_mul_pre_lazy(r1.y, JOLT_COMMIT_W16_1, JOLT_COMMIT_W16_1_INV),
        jolt_commit_mont_mul_pre_lazy(r2.y, JOLT_COMMIT_W16_2, JOLT_COMMIT_W16_2_INV),
        jolt_commit_mont_mul_pre_lazy(r3.y, JOLT_COMMIT_W16_3, JOLT_COMMIT_W16_3_INV));
    jolt_commit_store_dft4(tg_s_pos, 64u, simd_lane,
        jolt_commit_sub_q2(r0.z),
        jolt_commit_mont_mul_pre_lazy(r1.z, JOLT_COMMIT_W16_2, JOLT_COMMIT_W16_2_INV),
        jolt_commit_mont_mul_pre_lazy(r2.z, JOLT_COMMIT_QT, JOLT_COMMIT_QT_INV),
        jolt_commit_mont_mul_pre_lazy(r3.z, JOLT_COMMIT_W16_6, JOLT_COMMIT_W16_6_INV));
    jolt_commit_store_dft4(tg_s_pos, 96u, simd_lane,
        jolt_commit_sub_q2(r0.w),
        jolt_commit_mont_mul_pre_lazy(r1.w, JOLT_COMMIT_W16_3, JOLT_COMMIT_W16_3_INV),
        jolt_commit_mont_mul_pre_lazy(r2.w, JOLT_COMMIT_W16_6, JOLT_COMMIT_W16_6_INV),
        jolt_commit_mont_mul_pre_lazy(r3.w, JOLT_COMMIT_W16_9, JOLT_COMMIT_W16_9_INV));
}

// Packed SoA K=16 commitment kernel: one 512-thread TG (16 32-lane simdgroups)
// owns one `(column_quad, chunk)` pair across 4-position batches.
kernel void jolt_trace_onehot_ntt_commit_packed(
    constant uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const ulong *packed_words [[buffer(2)]],
    device int *out [[buffer(3)]],
    constant TracePackedCommitParams &params [[buffer(4)]],
    constant TraceChunkSlots &slots [[buffer(5)]],
    uint t [[thread_index_in_threadgroup]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    // 32 KiB: 4 cols x 4 positions x 512 evals, reused as double-buffered INTT scratch.
    threadgroup uint tg_s[8192];

    uint col_groups = (params.num_columns + 3u) >> 2u;
    uint col_group = tg_id % col_groups;
    uint chunk = tg_id / col_groups;
    uint col0 = col_group * 4u;
    uint valid_cols = min(4u, params.num_columns - col0);

    uint position_start = chunk * params.chunk_positions;
    uint2 slot = slots.slots[chunk];
    uint chunk_positions = slot.y;

    uint row_step32 = 2u * simd_lane + 1u;
    uint eval_ci = simd_id >> 2u;
    uint eval_pi = simd_id & 3u;
    bool my_col_valid = eval_ci < valid_cols;
    uint my_plane = 0u, my_shift = 0u;
    bool my_is_ram = false;
    if (my_col_valid) {
        jolt_packed_col_plane_shift(col0 + eval_ci, params, my_plane, my_shift, my_is_ram);
    }
    device const ulong *my_plane_ptr =
        packed_words + (ulong)my_plane * (ulong)params.plane_stride;

    device const uint4 *matrix4 = reinterpret_cast<device const uint4 *>(matrix)
        + ((ulong)slot.x * 1024ul + (ulong)t);

    uint acc[32];
    for (uint i = 0u; i < 32u; ++i) {
        acc[i] = 0u;
    }

    for (uint p = 0u; p < chunk_positions; p += 4u) {
        uint my_local = p + eval_pi;
        bool valid = my_col_valid && (my_local < chunk_positions);
        ulong row_base = (ulong)(position_start + my_local) * 32ul;
        jolt_eval_packed_ballot5(
            my_plane_ptr, row_base, my_shift, my_is_ram, valid,
            tables, row_step32, simd_lane, tg_s + simd_id * 512u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint4 s0 = uint4(tg_s[0u + t], tg_s[512u + t], tg_s[1024u + t], tg_s[1536u + t]);
        uint4 s1 = uint4(tg_s[2048u + t], tg_s[2560u + t], tg_s[3072u + t], tg_s[3584u + t]);
        uint4 s2 = uint4(tg_s[4096u + t], tg_s[4608u + t], tg_s[5120u + t], tg_s[5632u + t]);
        uint4 s3 = uint4(tg_s[6144u + t], tg_s[6656u + t], tg_s[7168u + t], tg_s[7680u + t]);

        bool c0_any = simd_any((s0.x | s0.y | s0.z | s0.w) != 0u);
        bool c1_any = (valid_cols > 1u) && simd_any((s1.x | s1.y | s1.z | s1.w) != 0u);
        bool c2_any = (valid_cols > 2u) && simd_any((s2.x | s2.y | s2.z | s2.w) != 0u);
        bool c3_any = (valid_cols > 3u) && simd_any((s3.x | s3.y | s3.z | s3.w) != 0u);
        if (c0_any || c1_any || c2_any || c3_any) {
            uint b0 = p << 10u, b1 = (p + 1u) << 10u, b2 = (p + 2u) << 10u, b3 = (p + 3u) << 10u;
            bool p0_live = simd_any((s0.x | s1.x | s2.x | s3.x) != 0u);
            bool p1_live = (p + 1u < chunk_positions) && simd_any((s0.y | s1.y | s2.y | s3.y) != 0u);
            bool p2_live = (p + 2u < chunk_positions) && simd_any((s0.z | s1.z | s2.z | s3.z) != 0u);
            bool p3_live = (p + 3u < chunk_positions) && simd_any((s0.w | s1.w | s2.w | s3.w) != 0u);

            #pragma unroll
            for (uint side = 0u; side < 2u; ++side) {
                uint off = side * 512u;
                uint4 a0 = p0_live ? matrix4[b0 + off] : uint4(0u);
                uint4 a1 = p1_live ? matrix4[b1 + off] : uint4(0u);
                uint4 a2 = p2_live ? matrix4[b2 + off] : uint4(0u);
                uint4 a3 = p3_live ? matrix4[b3 + off] : uint4(0u);
                uint lo = side * 4u;
                if (c0_any) jolt_commit_acc_col4(acc + lo + 0u,  a0, a1, a2, a3, s0);
                if (c1_any) jolt_commit_acc_col4(acc + lo + 8u,  a0, a1, a2, a3, s1);
                if (c2_any) jolt_commit_acc_col4(acc + lo + 16u, a0, a1, a2, a3, s2);
                if (c3_any) jolt_commit_acc_col4(acc + lo + 24u, a0, a1, a2, a3, s3);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Reduce [0, 3Q) -> [0, Q) and publish per-simdgroup non-zero flags in upper `tg_s`
    // (`[4096..4111]`), disjoint from `limb = 0` (`bank_off = 0`).
    uint any_acc = 0u;
    for (uint i = 0u; i < 32u; ++i) {
        uint a = jolt_commit_sub_q2(acc[i]);
        if (a >= JOLT_COMMIT_Q) {
            a -= JOLT_COMMIT_Q;
        }
        acc[i] = a;
        any_acc |= a;
    }
    bool sg_any = simd_any(any_acc != 0u);
    if (simd_lane == 0u) {
        tg_s[4096u + simd_id] = sg_any ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!simd_any((simd_lane < 16u) && (tg_s[4096u + simd_lane] != 0u))) {
        for (uint c = 0u; c < valid_cols; ++c) {
            ulong ob = ((ulong)chunk * (ulong)params.num_columns + (ulong)(col0 + c)) * 512ul;
            for (uint limb = 0u; limb < 8u; ++limb) {
                out[(ob + (ulong)t) * 8ul + limb] = 0;
            }
        }
        return;
    }

    constant uint *twiddles = tables + 1024u;
    uint my_q = simd_id >> 2u;
    uint t128 = ((simd_id & 3u) << 5u) | simd_lane;
    bool my_write = my_q < valid_cols;
    ulong my_out_base =
        ((ulong)chunk * (ulong)params.num_columns + (ulong)(col0 + my_q)) * 512ul;

    // Stages >= 2 stay inside one 32-lane simdgroup; odd/even limbs ping-pong across `tg_s` halves.
    for (uint limb = 0u; limb < 8u; ++limb) {
        uint bank_off = (limb & 1u) * 4096u;
        threadgroup uint *my_buf_a = tg_s + bank_off + my_q * 1024u;
        threadgroup uint *my_buf_b = my_buf_a + 512u;
        tg_s[bank_off + 0u + t] = acc[limb];
        tg_s[bank_off + 1024u + t] = acc[8u + limb];
        tg_s[bank_off + 2048u + t] = acc[16u + limb];
        tg_s[bank_off + 3072u + t] = acc[24u + limb];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        jolt_commit_radix4_const(my_buf_a, my_buf_b, twiddles, t128, 0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        jolt_commit_radix4_const(my_buf_b, my_buf_a, twiddles, t128, 2u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        jolt_commit_radix4_const(my_buf_a, my_buf_b, twiddles, t128, 4u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        jolt_commit_radix4_const(my_buf_b, my_buf_a, twiddles, t128, 6u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (my_write) {
            uint a0 = my_buf_a[4u * t128], a1 = my_buf_a[4u * t128 + 1u];
            uint a2 = my_buf_a[4u * t128 + 2u], a3 = my_buf_a[4u * t128 + 3u];
            uint last[4] = { a0 + a1, a0 + JOLT_COMMIT_Q - a1, a2 + a3, a2 + JOLT_COMMIT_Q - a3 };
            for (uint m = 0u; m < 4u; ++m) {
                uint j = reverse_bits(4u * t128 + m) >> 23u;
                uint value = jolt_commit_mont_mul(last[m], tables[1280u + j]);
                out[(my_out_base + (ulong)j) * 8ul + limb] =
                    value > JOLT_COMMIT_Q / 2u ? int(value) - int(JOLT_COMMIT_Q) : int(value);
            }
        }
    }
}

// `P = 2^128 - 0x6a23801f`; centering `x >= 2^127` bounds `|x| < 2^127` so balanced
// base-2^16 decomposition produces 8 digits with `|d| <= 32768` and zero carry out.
constant ulong JOLT_AKITA_P_LO = 0xffffffff95dc7fe1ul;
constant ulong JOLT_AKITA_P_HI = 0xfffffffffffffffful;

kernel void jolt_trace_onehot_matrix_ntt(
    device const uint *tables [[buffer(0)]],
    device const ulong *coefficients [[buffer(1)]],
    device uint *matrix [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    threadgroup uint buffer_a[512];
    threadgroup uint buffer_b[512];
    uint k = gid & 511u;
    uint limb = (gid >> 9u) & 7u;
    ulong ring = ((ulong)(gid >> 12u)) * 512ul;
    device const uint *twiddles = tables + 2304u;
    ulong w0 = coefficients[(ring + k) * 2ul];
    ulong w1 = coefficients[(ring + k) * 2ul + 1ul];
    bool neg = (w1 >> 63u) != 0ul;
    if (neg) {
        ulong borrow = w0 > JOLT_AKITA_P_LO ? 1ul : 0ul;
        w0 = JOLT_AKITA_P_LO - w0;
        w1 = JOLT_AKITA_P_HI - w1 - borrow;
    }
    int d[8];
    int carry = 0;
    for (uint i = 0u; i < 7u; ++i) {
        ulong word = i < 4u ? w0 : w1;
        int v = (int)((word >> (16u * (i & 3u))) & 0xfffful) + carry;
        d[i] = v >= 32768 ? v - 65536 : v;
        carry = v >= 32768 ? 1 : 0;
    }
    d[7] = (int)((w1 >> 48u) & 0xfffful) + carry;
    int dv = neg ? -d[limb] : d[limb];
    uint digit = dv >= 0 ? (uint)dv : (uint)((int)JOLT_COMMIT_Q + dv);
    buffer_a[k] = jolt_commit_mont_mul(digit, tables[1792u + k]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint *src = buffer_a;
    threadgroup uint *dst = buffer_b;
    for (uint stage = 0u; stage < 9u; ++stage) {
        dst[k] = jolt_commit_butterfly(src, twiddles, k, stage);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint *next = src;
        src = dst;
        dst = next;
    }
    uint point = reverse_bits(k) >> 23u;
    matrix[ring * 8ul + (limb >> 2u) * 2048u + point * 4u + (limb & 3u)] = src[k];
}
