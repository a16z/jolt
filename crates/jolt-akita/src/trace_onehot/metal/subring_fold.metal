#include <metal_stdlib>
using namespace metal;

#define CR_INLINE static inline __attribute__((always_inline))

kernel void trace_onehot_zero_i32(
    device int *output [[buffer(0)]],
    constant uint &num_vec4 [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < num_vec4) {
        reinterpret_cast<device int4 *>(output)[gid] = int4(0);
    }
}

struct TraceCycleRowsSubringFoldParams {
    uint num_columns, pos_start, num_positions, block_positions;
    uint live_blocks, num_chunks, blocks_per_chunk, segs_per_chunk, blocks_per_seg;
    uint packed_format, stride_u64;
    uint lookup_hi_off, lookup_lo_off, bytecode_off, ram_plus_one_off;
    uint nonzero_rows_lo, nonzero_rows_hi;
    uint num_reps_lo, num_reps_hi;
    uint bytecode_mask_lo, bytecode_mask_hi;
    uint aligned_start_lo, aligned_start_hi;
    uint aligned_end_lo, aligned_end_hi;
};

struct HitPtrs { uint p0, p1, p2, p3; };
struct SubringAcc { short4 s0, s1, s2, s3, s4, s5, s6, s7; };

CR_INLINE ulong cr_read_u64(
    device const ulong *words, device const ulong *edge_words,
    ulong idx, ulong aligned_start, ulong aligned_end)
{
    if (idx >= aligned_start && idx < aligned_end) {
        return words[idx - aligned_start];
    }
    return edge_words[(idx < aligned_start) ? idx : (aligned_start + (idx - aligned_end))];
}

CR_INLINE ulong cr_ram_word(ulong ram_raw) {
    return (ram_raw != 0ul) ? (((ram_raw - 1ul) & ((1ul << 60u) - 1ul)) | (1ul << 63u)) : 0ul;
}

// Expands deduplicated `{-1, 0, +1}` subring challenges into 8-shifted 4-bit biased-`+1`
// block-major windows `[block][column][shift in 0..7][32 uints]`.
kernel void trace_onehot_expand_subring_s4_u4(
    device const uint *offsets [[buffer(0)]],
    device const ushort *terms [[buffer(1)]],
    device ushort *windows_u4 [[buffer(2)]],
    constant uint &num_entries [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint entry [[threadgroup_position_in_grid]])
{
    threadgroup uchar base_win[256];
    if (entry >= num_entries) {
        return;
    }
    uint t0 = offsets[entry], t1 = offsets[entry + 1u];
    int acc = 0;
    for (uint t = t0; t < t1; ++t) {
        uint packed = (uint)terms[t];
        if ((packed & 0xFFu) == tid) {
            acc += int(as_type<char>(uchar(packed >> 8u)));
        }
    }
    base_win[tid] = uchar(1 - acc);
    base_win[128u + tid] = uchar(1 + acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint *win_u32 = reinterpret_cast<device uint *>(windows_u4);
    ulong dst_base = (ulong)entry * 256ul;
    for (uint pass = 0u; pass < 2u; ++pass) {
        uint idx = (pass << 7u) | tid;
        uint sh = idx >> 5u;
        uint base_i = (idx & 31u) << 3u;
        uint packed_u32 = 0u;
        for (uint k = 0u; k < 8u; ++k) {
            uint i = base_i + k;
            uint nib = (i >= sh) ? (uint)base_win[i - sh] : 1u;
            packed_u32 |= nib << (k << 2u);
        }
        win_u32[dst_base + (ulong)idx] = packed_u32;
    }
}

template <bool Ram>
CR_INLINE void subring_cr_u4_extract_4res(
    uint w, uint any, uint n, uint col_base,
    bool ram_active, uint m_ram, uint lt_mask,
    threadgroup ushort *hits_flat, thread HitPtrs &p)
{
    for (uint k = 0u; k < n && (Ram || any != 0u); ++k, col_base -= 256u, w >>= 4u, any >>= 4u) {
        if (!Ram && (any & 15u) == 0u) {
            continue;
        }
        uint h = w & 15u;
        bool active = Ram ? ram_active : (h != 0u);
        uint m_act = Ram ? m_ram : uint(simd_ballot(active).operator unsigned long());
        uint b0 = uint(simd_ballot((h & 1u) != 0u).operator unsigned long());
        uint b1 = uint(simd_ballot((h & 2u) != 0u).operator unsigned long());
        uint nb0 = ~b0, nb1 = ~b1;
        uint m0 = m_act & nb1 & nb0;
        uint m1 = Ram ? (m_act & nb1 & b0) : (nb1 & b0);
        uint m2 = Ram ? (m_act & b1 & nb0) : (b1 & nb0);
        uint m3 = Ram ? (m_act & b1 & b0) : (b1 & b0);
        if (active) {
            uint mr = m_act & ((h & 1u) ? b0 : nb0) & ((h & 2u) ? b1 : nb1);
            uint pr = (h & 2u) ? ((h & 1u) ? p.p3 : p.p2) : ((h & 1u) ? p.p1 : p.p0);
            hits_flat[pr + popcount(mr & lt_mask)] = ushort(col_base + ((h & 12u) << 3u));
        }
        p.p0 += popcount(m0);
        p.p1 += popcount(m1);
        p.p2 += popcount(m2);
        p.p3 += popcount(m3);
    }
}

CR_INLINE uint4 subring_cr_u4_load16(device const uint *w32l, uint idx) {
    return uint4(*reinterpret_cast<device const packed_uint4 *>(w32l + idx));
}

CR_INLINE uint4 subring_cr_u4_sum4(device const uint *w32l, ushort4 a) {
    return (subring_cr_u4_load16(w32l, a.x) + subring_cr_u4_load16(w32l, a.y))
        + (subring_cr_u4_load16(w32l, a.z) + subring_cr_u4_load16(w32l, a.w));
}

CR_INLINE void subring_cr_u4_unpack_word(
    uint lo, uint hi, short b, thread short4 &sa, thread short4 &sb)
{
    sa += short4(short(lo & 0xFFu), short(hi & 0xFFu), short((lo >> 8u) & 0xFFu), short((hi >> 8u) & 0xFFu)) - b;
    sb += short4(short((lo >> 16u) & 0xFFu), short((hi >> 16u) & 0xFFu), short(lo >> 24u), short(hi >> 24u)) - b;
}

CR_INLINE void subring_cr_u4_flush_4res_pair2(
    threadgroup const ushort *hits, uint n0, uint n1, uint n2, uint n3,
    uint bucket_cap, device const uint *w32l, uint eid, thread SubringAcc &s)
{
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint my_res = eid >> 1u, sub = eid & 1u;
    uint nh = (my_res == 0u) ? n0 : ((my_res == 1u) ? n1 : ((my_res == 2u) ? n2 : n3));
    threadgroup const ushort *my_hits = hits + my_res * bucket_cap;
    threadgroup const ushort4 *my_hits4 = reinterpret_cast<threadgroup const ushort4 *>(my_hits);

    uint off = 0u;
    while (off < nh) {
        // Each `sub` processes <= 126 hits per chunk -> biased byte sums <= 252 <= 255.
        uint chunk = min(nh - off, 252u);
        uint4 lo = uint4(0), hi = uint4(0);
        uint n8 = chunk >> 3u, qbase = off >> 2u, q = 0u;
        for (; q + 1u < n8; q += 2u) {
            uint4 t0 = subring_cr_u4_sum4(w32l, my_hits4[qbase + (q << 1u) + sub]);
            uint4 t1 = subring_cr_u4_sum4(w32l, my_hits4[qbase + ((q + 1u) << 1u) + sub]);
            lo += (t0 & 0x0F0F0F0Fu) + (t1 & 0x0F0F0F0Fu);
            hi += ((t0 >> 4u) & 0x0F0F0F0Fu) + ((t1 >> 4u) & 0x0F0F0F0Fu);
        }
        if (q < n8) {
            uint4 t0 = subring_cr_u4_sum4(w32l, my_hits4[qbase + (q << 1u) + sub]);
            lo += t0 & 0x0F0F0F0Fu;
            hi += (t0 >> 4u) & 0x0F0F0F0Fu;
        }
        uint my_cnt = n8 << 2u;
        uint4 tail_t = uint4(0);
        for (uint k = off + (n8 << 3u) + sub; k < off + chunk; k += 2u) {
            tail_t += subring_cr_u4_load16(w32l, my_hits[k]);
            ++my_cnt;
        }
        lo += tail_t & 0x0F0F0F0Fu;
        hi += (tail_t >> 4u) & 0x0F0F0F0Fu;
        short b = short(my_cnt);
        subring_cr_u4_unpack_word(lo.x, hi.x, b, s.s0, s.s1);
        subring_cr_u4_unpack_word(lo.y, hi.y, b, s.s2, s.s3);
        subring_cr_u4_unpack_word(lo.z, hi.z, b, s.s4, s.s5);
        subring_cr_u4_unpack_word(lo.w, hi.w, b, s.s6, s.s7);
        off += chunk;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
}

CR_INLINE void subring_cr_u4_maybe_flush(
    uint threshold, threadgroup const ushort *hits, thread HitPtrs &p,
    uint bucket_cap, device const uint *w32l, uint eid, thread SubringAcc &s)
{
    if (p.p0 > threshold || p.p1 > bucket_cap + threshold
        || p.p2 > 2u * bucket_cap + threshold || p.p3 > 3u * bucket_cap + threshold)
    {
        subring_cr_u4_flush_4res_pair2(
            hits, p.p0, p.p1 - bucket_cap, p.p2 - 2u * bucket_cap, p.p3 - 3u * bucket_cap,
            bucket_cap, w32l, eid, s);
        p = {0u, bucket_cap, 2u * bucket_cap, 3u * bucket_cap};
    }
}

template <bool Ram, bool CheckFlush>
CR_INLINE void subring_cr_u4_plane(
    ulong word, uint count, thread uint &col_base_idx, uint base_off, uint lt_mask,
    threadgroup ushort *hits, uint bucket_cap, device const uint *w32l, uint eid,
    thread HitPtrs &p, thread SubringAcc &s)
{
    if (count == 0u) {
        return;
    }
    uint w_lo = uint(word), w_hi = uint(word >> 32u);
    bool ram_active = Ram && ((w_hi >> 31u) != 0u);
    uint m_ram = Ram ? uint(simd_ballot(ram_active).operator unsigned long()) : 0u;
    if (Ram && m_ram == 0u) {
        col_base_idx += count;
        return;
    }
    uint a_lo = Ram ? 0u : simd_or(w_lo);
    if (Ram || a_lo != 0u) {
        if (CheckFlush) {
            subring_cr_u4_maybe_flush(256u, hits, p, bucket_cap, w32l, eid, s);
        }
        subring_cr_u4_extract_4res<Ram>(
            w_lo, a_lo, min(count, 8u), ((col_base_idx + count - 1u) << 8u) + base_off,
            ram_active, m_ram, lt_mask, hits, p);
    }
    if (count > 8u) {
        uint a_hi = Ram ? 0u : simd_or(w_hi);
        if (Ram || a_hi != 0u) {
            if (CheckFlush) {
                subring_cr_u4_maybe_flush(256u, hits, p, bucket_cap, w32l, eid, s);
            }
            uint hi_n = count - 8u;
            subring_cr_u4_extract_4res<Ram>(
                w_hi, a_hi, hi_n, ((col_base_idx + hi_n - 1u) << 8u) + base_off,
                ram_active, m_ram, lt_mask, hits, p);
        }
    }
    col_base_idx += count;
}

// Unit-coefficient cycle-row direct subring fold (`Y = X^4`, `S = 128`).
// Host caps `blocks_per_seg <= 15` so `short4` segment sums stay within `30720 <= SHRT_MAX`.
kernel void trace_onehot_subring_fold_cycle_rows_s4_u4(
    device const ulong *cycle_words [[buffer(0)]],
    device const ulong *edge_words [[buffer(1)]],
    device const ushort *challenges_u4 [[buffer(2)]],
    device atomic_int *output [[buffer(3)]],
    constant TraceCycleRowsSubringFoldParams &params [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint group [[threadgroup_position_in_grid]])
{
    constexpr uint BUCKET_CAP = 512u;
    threadgroup ushort hits[4u * BUCKET_CAP] __attribute__((aligned(8)));

    uint seg_id = group / params.num_positions;
    if (seg_id >= params.num_chunks * params.segs_per_chunk) {
        return;
    }
    uint local_pos = (group + seg_id) % params.num_positions;
    uint chunk = seg_id / params.segs_per_chunk;
    uint seg = seg_id % params.segs_per_chunk;

    uint chunk_b_start = chunk * params.blocks_per_chunk;
    uint chunk_b_end = min(chunk_b_start + params.blocks_per_chunk, params.live_blocks);
    uint b_start = chunk_b_start + seg * params.blocks_per_seg;
    uint b_end = min(b_start + params.blocks_per_seg, chunk_b_end);
    if (b_start >= b_end) {
        return;
    }

    uint global_pos = params.pos_start + local_pos;
    uint instruction = params.packed_format & 255u;
    uint c1 = min(instruction, 16u);
    uint c0 = instruction - c1;
    uint c2 = (params.packed_format >> 8u) & 255u;
    uint c3 = params.packed_format >> 16u;

    ulong nonzero_rows = akita_u64(params.nonzero_rows_lo, params.nonzero_rows_hi);
    ulong num_reps = akita_u64(params.num_reps_lo, params.num_reps_hi);
    ulong bytecode_mask = akita_u64(params.bytecode_mask_lo, params.bytecode_mask_hi);
    ulong aligned_start = akita_u64(params.aligned_start_lo, params.aligned_start_hi);
    ulong aligned_end = akita_u64(params.aligned_end_lo, params.aligned_end_hi);

    uint lt_mask = (1u << lane) - 1u;
    uint base_off = ((lane & 1u) << 7u) + (16u - (lane >> 1u));
    uint eid = lane >> 2u, l4 = lane & 3u;
    SubringAcc s = {short4(0), short4(0), short4(0), short4(0), short4(0), short4(0), short4(0), short4(0)};

    device const uint *challenges_u32 = reinterpret_cast<device const uint *>(challenges_u4);
    for (uint b = b_start; b < b_end; ++b) {
        device const uint *w32l =
            challenges_u32 + (ulong)b * (ulong)params.num_columns * 256ul + (ulong)(l4 << 2u);
        ulong global_row =
            ((ulong)b * (ulong)params.block_positions + (ulong)global_pos) * 32ul + (ulong)lane;
        ulong r0 = 0ul, r1 = 0ul, r2 = 0ul, r3 = 0ul;
        if (global_row < nonzero_rows) {
            ulong wbase = min(global_row, num_reps - 1ul) * (ulong)params.stride_u64;
            if (wbase >= aligned_start && wbase + (ulong)params.stride_u64 <= aligned_end) {
                device const ulong *row_ptr = cycle_words + (wbase - aligned_start);
                if (c0 != 0u) { r0 = row_ptr[params.lookup_hi_off]; }
                if (c1 != 0u) { r1 = row_ptr[params.lookup_lo_off]; }
                if (c2 != 0u) { r2 = row_ptr[params.bytecode_off] & bytecode_mask; }
                if (c3 != 0u) { r3 = cr_ram_word(row_ptr[params.ram_plus_one_off]); }
            } else {
                if (c0 != 0u) { r0 = cr_read_u64(cycle_words, edge_words, wbase + params.lookup_hi_off, aligned_start, aligned_end); }
                if (c1 != 0u) { r1 = cr_read_u64(cycle_words, edge_words, wbase + params.lookup_lo_off, aligned_start, aligned_end); }
                if (c2 != 0u) { r2 = cr_read_u64(cycle_words, edge_words, wbase + params.bytecode_off, aligned_start, aligned_end) & bytecode_mask; }
                if (c3 != 0u) { r3 = cr_ram_word(cr_read_u64(cycle_words, edge_words, wbase + params.ram_plus_one_off, aligned_start, aligned_end)); }
            }
        }

        HitPtrs p = {0u, BUCKET_CAP, 2u * BUCKET_CAP, 3u * BUCKET_CAP};
        uint col_base_idx = 0u;
        subring_cr_u4_plane<false, false>(r0, c0, col_base_idx, base_off, lt_mask, hits, BUCKET_CAP, w32l, eid, p, s);
        subring_cr_u4_plane<false, true>(r1, c1, col_base_idx, base_off, lt_mask, hits, BUCKET_CAP, w32l, eid, p, s);
        subring_cr_u4_plane<false, true>(r2, c2, col_base_idx, base_off, lt_mask, hits, BUCKET_CAP, w32l, eid, p, s);
        subring_cr_u4_plane<true, true>(r3, c3, col_base_idx, base_off, lt_mask, hits, BUCKET_CAP, w32l, eid, p, s);
        subring_cr_u4_maybe_flush(0u, hits, p, BUCKET_CAP, w32l, eid, s);
    }

    uint sub = eid & 1u, my_res = eid >> 1u;
    int4 vs[4] = {
        int4(((sub == 0u) ? s.s0 : s.s4) + simd_shuffle_xor((sub == 0u) ? s.s4 : s.s0, 4u)),
        int4(((sub == 0u) ? s.s1 : s.s5) + simd_shuffle_xor((sub == 0u) ? s.s5 : s.s1, 4u)),
        int4(((sub == 0u) ? s.s2 : s.s6) + simd_shuffle_xor((sub == 0u) ? s.s6 : s.s2, 4u)),
        int4(((sub == 0u) ? s.s3 : s.s7) + simd_shuffle_xor((sub == 0u) ? s.s7 : s.s3, 4u)),
    };
    ulong ob = ((ulong)local_pos * (ulong)params.num_chunks + (ulong)chunk) * 512ul
        + (ulong)(((l4 << 5u) + (sub << 4u)) << 2u) + (ulong)my_res;
    for (uint g = 0u; g < 4u; ++g) {
        int4 v = vs[g];
        ulong base = ob + (ulong)(g << 4u);
        for (uint j = 0u; j < 4u; ++j) {
            if (v[j] != 0) {
                atomic_fetch_add_explicit(&output[base + (ulong)(j << 2u)], v[j], memory_order_relaxed);
            }
        }
    }
}

kernel void trace_onehot_prewire_u64(
    device const ulong *words [[buffer(0)]],
    device int *sink [[buffer(1)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        sink[0] = (int)(words[0] & 1ul);
    }
}
