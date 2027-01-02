#include <metal_stdlib>
using namespace metal;

// Host prepends `#define JOLT_CYC_LOG_D <log_d>u`.
#define JOLT_CYC_D (1u << JOLT_CYC_LOG_D)
#define JOLT_CYC_BATCH 4u
#define JOLT_CYC_MIDDLE_PAIRS ((JOLT_CYC_LOG_D - 3u) / 2u)
#define JOLT_CYC_MAX_ROWS 4u
// Per prime q < 2^30: [q, -q^-1 mod 2^32, 2^64 mod q, omega^0 .. omega^(D/2-1)].
#define JOLT_CYC_TABLE_LEN (3u + JOLT_CYC_D / 2u)
#define CYC_INLINE static inline __attribute__((always_inline))

struct CyclicAParams {
    uint num_primes, num_rows, width, seg_cols, num_segments, max_allowed_abs, oob_offset;
    uint z_aligned_start_lo, z_aligned_start_hi, z_aligned_end_lo, z_aligned_end_hi;
};

struct CyclicBParams {
    uint num_primes, num_rows, width, seg_cols, num_segments;
    uint num_slices, stride_per_poly, planes_per_claim, digit_bound, oob_offset;
    uint slice_plane_start[8], slice_live_planes[8];
    uint t_hat_aligned_start_lo, t_hat_aligned_start_hi, t_hat_aligned_end_lo, t_hat_aligned_end_hi;
};

struct SingleI8NttParams {
    uint num_primes, num_rows, width, seg_cols, num_segments, digit_bound, table_stride, oob_offset;
    uint mat_aligned_start_lo, mat_aligned_start_hi, mat_aligned_end_lo, mat_aligned_end_hi;
    uint digits_aligned_start_lo, digits_aligned_start_hi, digits_aligned_end_lo, digits_aligned_end_hi;
};

CYC_INLINE uint cyc_uabs(int v) {
    uint u = as_type<uint>(v);
    return v < 0 ? (0u - u) : u;
}

CYC_INLINE uint cyc_add(uint a, uint b, uint q) {
    uint s = a + b;
    return s >= q ? s - q : s;
}

CYC_INLINE uint cyc_mul(uint a, uint b, uint q, uint q_neg_inv) {
    uint lo = a * b;
    uint m = lo * q_neg_inv;
    uint t = mulhi(a, b) + mulhi(m, q) + (lo != 0u ? 1u : 0u);
    return t >= q ? t - q : t;
}

// Signed Montgomery residue in (-2q, 2q) -> [0, q) for q < 2^30.
CYC_INLINE uint cyc_from_signed(int v, uint q) {
    uint x = as_type<uint>(v);
    uint y = min(x, x + 2u * q);
    return min(y, y - q);
}

CYC_INLINE uint cyc_from_i32(int v, uint q) {
    return v < 0 ? uint(v + int(q)) : uint(v);
}

CYC_INLINE void cyc_stage1_store(
    uint a0, uint a1, uint a2, uint a3,
    uint first_low, uint first_high, uint first_second,
    uint q, uint q_neg_inv,
    threadgroup uint *dst, uint g, uint quarter)
{
    uint x0 = cyc_add(a0, a2, q);
    uint x1 = cyc_add(a1, a3, q);
    uint x2 = cyc_mul(a0 + q - a2, first_low, q, q_neg_inv);
    uint x3 = cyc_mul(a1 + q - a3, first_high, q, q_neg_inv);
    dst[g] = cyc_add(x0, x1, q);
    dst[g + quarter] = cyc_mul(x0 + q - x1, first_second, q, q_neg_inv);
    dst[g + 2u * quarter] = cyc_add(x2, x3, q);
    dst[g + 3u * quarter] = cyc_mul(x2 + q - x3, first_second, q, q_neg_inv);
}

CYC_INLINE void cyc_radix4(
    threadgroup const uint *src,
    threadgroup uint *dst,
    device const uint *forward,
    uint group, uint stage, uint q, uint q_neg_inv)
{
    uint quarter = (JOLT_CYC_D / 4u) >> stage;
    uint j = group & (quarter - 1u);
    uint k = ((group & ~(quarter - 1u)) << 2u) | j;
    uint a0 = src[k];
    uint a1 = src[k + quarter];
    uint a2 = src[k + 2u * quarter];
    uint a3 = src[k + 3u * quarter];
    uint x0 = cyc_add(a0, a2, q);
    uint x1 = cyc_add(a1, a3, q);
    uint x2 = cyc_mul(a0 + q - a2, forward[j << stage], q, q_neg_inv);
    uint x3 = cyc_mul(a1 + q - a3, forward[(j + quarter) << stage], q, q_neg_inv);
    uint second = forward[j << (stage + 1u)];
    dst[k] = cyc_add(x0, x1, q);
    dst[k + quarter] = cyc_mul(x0 + q - x1, second, q, q_neg_inv);
    dst[k + 2u * quarter] = cyc_add(x2, x3, q);
    dst[k + 3u * quarter] = cyc_mul(x2 + q - x3, second, q, q_neg_inv);
}

CYC_INLINE threadgroup uint *cyc_middle_stages(
    threadgroup uint *src,
    threadgroup uint *dst,
    device const uint *forward,
    bool active, uint own, uint g, uint q, uint q_neg_inv)
{
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stage = 2u; stage < 2u + 2u * JOLT_CYC_MIDDLE_PAIRS; stage += 2u) {
        if (active) {
            cyc_radix4(src + own, dst + own, forward, g, stage, q, q_neg_inv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint *next = src;
        src = dst;
        dst = next;
    }
    return src;
}

CYC_INLINE void cyc_final_stage(
    threadgroup const uint *src,
    uint own, uint g, uint quarter_turn, uint q, uint q_neg_inv,
    thread uint y[4])
{
    uint a0 = src[own + 4u * g];
    uint a1 = src[own + 4u * g + 1u];
    uint a2 = src[own + 4u * g + 2u];
    uint a3 = src[own + 4u * g + 3u];
    if ((JOLT_CYC_LOG_D & 1u) != 0u) {
        y[0] = cyc_add(a0, a1, q);
        y[1] = cyc_add(a0, q - a1, q);
        y[2] = cyc_add(a2, a3, q);
        y[3] = cyc_add(a2, q - a3, q);
    } else {
        uint x0 = cyc_add(a0, a2, q);
        uint x1 = cyc_add(a1, a3, q);
        uint x2 = cyc_add(a0, q - a2, q);
        uint x3 = cyc_mul(a1 + q - a3, quarter_turn, q, q_neg_inv);
        y[0] = cyc_add(x0, x1, q);
        y[1] = cyc_add(x0, q - x1, q);
        y[2] = cyc_add(x2, x3, q);
        y[3] = cyc_add(x2, q - x3, q);
    }
}

CYC_INLINE void cyc_mac_int4(
    int4 ring, thread const uint y[4], uint q, uint q_neg_inv, thread uint *acc)
{
    acc[0] = cyc_add(acc[0], cyc_mul(y[0], cyc_from_signed(ring.x, q), q, q_neg_inv), q);
    acc[1] = cyc_add(acc[1], cyc_mul(y[1], cyc_from_signed(ring.y, q), q, q_neg_inv), q);
    acc[2] = cyc_add(acc[2], cyc_mul(y[2], cyc_from_signed(ring.z, q), q, q_neg_inv), q);
    acc[3] = cyc_add(acc[3], cyc_mul(y[3], cyc_from_signed(ring.w, q), q, q_neg_inv), q);
}

CYC_INLINE uint cyc_i8_oob(char c0, char c1, char c2, char c3, uint b) {
    uint m = max(
        max(uint(int(c0) + int(b)), uint(int(c1) + int(b))),
        max(uint(int(c2) + int(b)), uint(int(c3) + int(b))));
    return m >= 2u * b ? 1u : 0u;
}

CYC_INLINE void cyc_write_oob(
    threadgroup uint *scratch, uint i, uint out_of_bounds, device uint *out, uint dst_idx)
{
    scratch[i] = out_of_bounds;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = JOLT_CYC_D / 2u; stride > 0u; stride >>= 1u) {
        if (i < stride) {
            scratch[i] |= scratch[i + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (i == 0u) {
        out[dst_idx] = scratch[0];
    }
}

CYC_INLINE uint cyc_reduce_4slots(
    threadgroup uint *buf, uint i, uint own, uint g,
    thread const uint *acc, uint q, uint r_squared, uint q_neg_inv)
{
    for (uint m = 0u; m < 4u; ++m) {
        buf[own + 4u * g + m] = acc[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint sum = cyc_add(
        cyc_add(buf[i], buf[JOLT_CYC_D + i], q),
        cyc_add(buf[2u * JOLT_CYC_D + i], buf[3u * JOLT_CYC_D + i], q),
        q);
    return cyc_mul(sum, r_squared, q, q_neg_inv);
}

template <typename T>
CYC_INLINE T read_digit_elem(
    device const T *digits, device const T *digits_edge,
    ulong idx, ulong d_start, ulong d_end)
{
    if (idx >= d_start && idx < d_end) {
        return digits[idx - d_start];
    }
    return digits_edge[idx < d_start ? idx : d_start + (idx - d_end)];
}

CYC_INLINE int4 read_matrix_int4(
    device const int *matrix, device const int *matrix_edge,
    ulong idx, ulong m_start, ulong m_end)
{
    if (idx >= m_start && idx < m_end) {
        return *(device const int4 *)(matrix + (idx - m_start));
    }
    ulong edge_off = idx < m_start ? idx : m_start + (idx - m_end);
    return *(device const int4 *)(matrix_edge + edge_off);
}

kernel void jolt_cyclic_a_i32(
    device const uint *tables [[buffer(0)]],
    device const int *matrix [[buffer(1)]],
    device const int *z_flat [[buffer(2)]],
    device const int *z_edge [[buffer(3)]],
    device uint *out [[buffer(4)]],
    constant CyclicAParams &params [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup uint buffer_a[JOLT_CYC_BATCH * JOLT_CYC_D];
    threadgroup uint buffer_b[JOLT_CYC_BATCH * JOLT_CYC_D];

    uint prime = tgid % params.num_primes;
    uint segment = tgid / params.num_primes;
    device const uint *table = tables + prime * JOLT_CYC_TABLE_LEN;
    uint q = table[0];
    uint q_neg_inv = table[1];
    uint r_squared = table[2];
    device const uint *forward = table + 3u;

    uint seg_start = segment * params.seg_cols;
    uint seg_end = min(seg_start + params.seg_cols, params.width);
    uint columns = seg_end > seg_start ? seg_end - seg_start : 0u;

    uint quarter = JOLT_CYC_D / 4u;
    uint slot = tid >> (JOLT_CYC_LOG_D - 2u);
    uint g = tid & (quarter - 1u);
    uint own = slot * JOLT_CYC_D;
    uint first_low = forward[g];
    uint first_high = forward[g + quarter];
    uint first_second = forward[2u * g];
    uint quarter_turn = forward[quarter];
    ulong z_start = akita_u64(params.z_aligned_start_lo, params.z_aligned_start_hi);
    ulong z_end = akita_u64(params.z_aligned_end_lo, params.z_aligned_end_hi);

    uint acc[JOLT_CYC_MAX_ROWS * 4u];
    for (uint idx = 0u; idx < JOLT_CYC_MAX_ROWS * 4u; ++idx) {
        acc[idx] = 0u;
    }

    uint out_of_bounds = 0u;
    uint pass = 0u;
    for (uint start = 0u; start < columns; start += JOLT_CYC_BATCH, ++pass) {
        bool active = start + slot < columns;
        bool swapped = (JOLT_CYC_MIDDLE_PAIRS % 2u == 0u) && ((pass & 1u) != 0u);
        threadgroup uint *src = swapped ? buffer_b : buffer_a;
        threadgroup uint *dst = swapped ? buffer_a : buffer_b;

        if (active) {
            uint col = seg_start + start + slot;
            ulong base = (ulong)col * JOLT_CYC_D + g;
            int z0 = read_digit_elem(z_flat, z_edge, base, z_start, z_end);
            int z1 = read_digit_elem(z_flat, z_edge, base + quarter, z_start, z_end);
            int z2 = read_digit_elem(z_flat, z_edge, base + 2u * quarter, z_start, z_end);
            int z3 = read_digit_elem(z_flat, z_edge, base + 3u * quarter, z_start, z_end);
            uint m = max(max(cyc_uabs(z0), cyc_uabs(z1)), max(cyc_uabs(z2), cyc_uabs(z3)));
            out_of_bounds |= (m > params.max_allowed_abs ? 1u : 0u);
            cyc_stage1_store(
                cyc_from_i32(z0, q), cyc_from_i32(z1, q), cyc_from_i32(z2, q), cyc_from_i32(z3, q),
                first_low, first_high, first_second, q, q_neg_inv, src + own, g, quarter);
        }
        src = cyc_middle_stages(src, dst, forward, active, own, g, q, q_neg_inv);

        if (active) {
            uint y[4];
            cyc_final_stage(src, own, g, quarter_turn, q, q_neg_inv, y);
            uint col = seg_start + start + slot;
            for (uint row = 0u; row < params.num_rows; ++row) {
                ulong mat_idx = ((((ulong)row * params.width + col) * params.num_primes) + prime)
                    * JOLT_CYC_D + 4u * g;
                cyc_mac_int4(*(device const int4 *)(matrix + mat_idx), y, q, q_neg_inv, &acc[row * 4u]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = 0u; row < params.num_rows; ++row) {
        ulong out_idx = ((((ulong)segment * params.num_rows + row) * params.num_primes) + prime)
            * JOLT_CYC_D + tid;
        out[out_idx] = cyc_reduce_4slots(buffer_a, tid, own, g, &acc[row * 4u], q, r_squared, q_neg_inv);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    cyc_write_oob(buffer_a, tid, out_of_bounds, out, params.oob_offset + tgid);
}

kernel void jolt_cyclic_b_multi_slice_i8(
    device const uint *tables [[buffer(0)]],
    device const int *matrix [[buffer(1)]],
    device const char *t_hat [[buffer(2)]],
    device const char *t_hat_edge [[buffer(3)]],
    device uint *out [[buffer(4)]],
    constant CyclicBParams &params [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup uint buffer_a[JOLT_CYC_BATCH * JOLT_CYC_D];
    threadgroup uint buffer_b[JOLT_CYC_BATCH * JOLT_CYC_D];

    uint slice_groups = (params.num_slices + 3u) / 4u;
    uint prime = tgid % params.num_primes;
    uint rem = tgid / params.num_primes;
    uint slice_group = rem % slice_groups;
    uint segment = rem / slice_groups;

    device const uint *table = tables + prime * JOLT_CYC_TABLE_LEN;
    uint q = table[0];
    uint q_neg_inv = table[1];
    uint r_squared = table[2];
    device const uint *forward = table + 3u;

    uint seg_start = segment * params.seg_cols;
    uint seg_end = min(seg_start + params.seg_cols, params.width);
    uint columns = seg_end > seg_start ? seg_end - seg_start : 0u;

    uint slice_base = slice_group * 4u;
    uint slices_in_group = min(params.num_slices - slice_base, 4u);
    uint cols_per_pass = 4u / slices_in_group;

    uint quarter = JOLT_CYC_D / 4u;
    uint slot = tid >> (JOLT_CYC_LOG_D - 2u);
    uint g = tid & (quarter - 1u);
    uint own = slot * JOLT_CYC_D;
    uint col_off = slot / slices_in_group;
    uint slice_idx = slice_base + (slot % slices_in_group);
    uint s_plane_start = params.slice_plane_start[slice_idx];
    uint s_live_planes = params.slice_live_planes[slice_idx];

    uint first_low = forward[g];
    uint first_high = forward[g + quarter];
    uint first_second = forward[2u * g];
    uint quarter_turn = forward[quarter];
    ulong t_start = akita_u64(params.t_hat_aligned_start_lo, params.t_hat_aligned_start_hi);
    ulong t_end = akita_u64(params.t_hat_aligned_end_lo, params.t_hat_aligned_end_hi);

    uint acc[JOLT_CYC_MAX_ROWS * 4u];
    for (uint idx = 0u; idx < JOLT_CYC_MAX_ROWS * 4u; ++idx) {
        acc[idx] = 0u;
    }

    uint col_init = seg_start + col_off;
    uint poly = col_init / params.stride_per_poly;
    uint off = col_init - poly * params.stride_per_poly;

    uint out_of_bounds = 0u;
    uint pass = 0u;
    for (uint start = 0u; start < columns; start += cols_per_pass, ++pass) {
        uint col = seg_start + start + col_off;
        bool active = (start + col_off < columns) && (off < s_live_planes);
        bool swapped = (JOLT_CYC_MIDDLE_PAIRS % 2u == 0u) && ((pass & 1u) != 0u);
        threadgroup uint *src = swapped ? buffer_b : buffer_a;
        threadgroup uint *dst = swapped ? buffer_a : buffer_b;

        if (active) {
            ulong plane = (ulong)poly * params.planes_per_claim + s_plane_start + off;
            ulong base = plane * JOLT_CYC_D + g;
            char c0 = read_digit_elem(t_hat, t_hat_edge, base, t_start, t_end);
            char c1 = read_digit_elem(t_hat, t_hat_edge, base + quarter, t_start, t_end);
            char c2 = read_digit_elem(t_hat, t_hat_edge, base + 2u * quarter, t_start, t_end);
            char c3 = read_digit_elem(t_hat, t_hat_edge, base + 3u * quarter, t_start, t_end);
            out_of_bounds |= cyc_i8_oob(c0, c1, c2, c3, params.digit_bound);
            cyc_stage1_store(
                cyc_from_i32(int(c0), q), cyc_from_i32(int(c1), q),
                cyc_from_i32(int(c2), q), cyc_from_i32(int(c3), q),
                first_low, first_high, first_second, q, q_neg_inv, src + own, g, quarter);
        }
        src = cyc_middle_stages(src, dst, forward, active, own, g, q, q_neg_inv);

        if (active) {
            uint y[4];
            cyc_final_stage(src, own, g, quarter_turn, q, q_neg_inv, y);
            for (uint row = 0u; row < params.num_rows; ++row) {
                ulong mat_idx = ((((ulong)row * params.width + col) * params.num_primes) + prime)
                    * JOLT_CYC_D + 4u * g;
                cyc_mac_int4(*(device const int4 *)(matrix + mat_idx), y, q, q_neg_inv, &acc[row * 4u]);
            }
        }

        off += cols_per_pass;
        while (off >= params.stride_per_poly) {
            off -= params.stride_per_poly;
            poly += 1u;
        }
    }

    if (cols_per_pass == 1u) {
        for (uint row = 0u; row < params.num_rows; ++row) {
            ulong out_base = (((((ulong)segment * params.num_slices + slice_idx) * params.num_rows
                + row) * params.num_primes) + prime) * JOLT_CYC_D + 4u * g;
            for (uint m = 0u; m < 4u; ++m) {
                out[out_base + m] = cyc_mul(acc[row * 4u + m], r_squared, q, q_neg_inv);
            }
        }
    } else {
        // `slices_in_group == 2`, `cols_per_pass == 2`: reduce slot 0+2 and slot 1+3.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0u; row < params.num_rows; ++row) {
            for (uint m = 0u; m < 4u; ++m) {
                buffer_a[own + 4u * g + m] = acc[row * 4u + m];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < 2u; ++s) {
                uint sum = cyc_add(
                    buffer_a[s * JOLT_CYC_D + tid],
                    buffer_a[(s + 2u) * JOLT_CYC_D + tid],
                    q);
                ulong out_idx = (((((ulong)segment * params.num_slices + slice_base + s)
                    * params.num_rows + row) * params.num_primes) + prime) * JOLT_CYC_D + tid;
                out[out_idx] = cyc_mul(sum, r_squared, q, q_neg_inv);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    cyc_write_oob(buffer_a, tid, out_of_bounds, out, params.oob_offset + tgid);
}

kernel void jolt_single_i8_ntt(
    device const uint *tables [[buffer(0)]],
    device const int *matrix [[buffer(1)]],
    device const int *matrix_edge [[buffer(2)]],
    device const char *digits [[buffer(3)]],
    device const char *digits_edge [[buffer(4)]],
    device uint *out [[buffer(5)]],
    constant SingleI8NttParams &params [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]])
{
    threadgroup uint buffer_a[JOLT_CYC_BATCH * JOLT_CYC_D];
    threadgroup uint buffer_b[JOLT_CYC_BATCH * JOLT_CYC_D];

    uint prime = tgid % params.num_primes;
    uint rem = tgid / params.num_primes;
    uint row = rem % params.num_rows;
    uint segment = rem / params.num_rows;
    device const uint *table = tables + prime * params.table_stride;
    uint q = table[0];
    uint q_neg_inv = table[1];
    uint r_squared = table[2];
    device const uint *forward = table + 3u;

    uint seg_start = segment * params.seg_cols;
    uint seg_end = min(seg_start + params.seg_cols, params.width);
    uint columns = seg_end > seg_start ? seg_end - seg_start : 0u;

    uint quarter = JOLT_CYC_D / 4u;
    uint slot = tid >> (JOLT_CYC_LOG_D - 2u);
    uint g = tid & (quarter - 1u);
    uint own = slot * JOLT_CYC_D;
    uint first_low = forward[g];
    uint first_high = forward[g + quarter];
    uint first_second = forward[2u * g];
    uint quarter_turn = forward[quarter];

    ulong m_start = akita_u64(params.mat_aligned_start_lo, params.mat_aligned_start_hi);
    ulong m_end = akita_u64(params.mat_aligned_end_lo, params.mat_aligned_end_hi);
    ulong d_start = akita_u64(params.digits_aligned_start_lo, params.digits_aligned_start_hi);
    ulong d_end = akita_u64(params.digits_aligned_end_lo, params.digits_aligned_end_hi);

    uint acc[4] = {0u, 0u, 0u, 0u};
    ulong row_col_base = (ulong)row * (ulong)params.width;

    uint out_of_bounds = 0u;
    uint pass = 0u;
    for (uint start = 0u; start < columns; start += JOLT_CYC_BATCH, ++pass) {
        bool active = start + slot < columns;
        bool swapped = (JOLT_CYC_MIDDLE_PAIRS % 2u == 0u) && ((pass & 1u) != 0u);
        threadgroup uint *src = swapped ? buffer_b : buffer_a;
        threadgroup uint *dst = swapped ? buffer_a : buffer_b;

        if (active) {
            uint col = seg_start + start + slot;
            ulong base = (ulong)col * JOLT_CYC_D + g;
            char c0 = read_digit_elem(digits, digits_edge, base, d_start, d_end);
            char c1 = read_digit_elem(digits, digits_edge, base + quarter, d_start, d_end);
            char c2 = read_digit_elem(digits, digits_edge, base + 2u * quarter, d_start, d_end);
            char c3 = read_digit_elem(digits, digits_edge, base + 3u * quarter, d_start, d_end);
            out_of_bounds |= cyc_i8_oob(c0, c1, c2, c3, params.digit_bound);
            cyc_stage1_store(
                cyc_from_i32(int(c0), q), cyc_from_i32(int(c1), q),
                cyc_from_i32(int(c2), q), cyc_from_i32(int(c3), q),
                first_low, first_high, first_second, q, q_neg_inv, src + own, g, quarter);
        }
        src = cyc_middle_stages(src, dst, forward, active, own, g, q, q_neg_inv);

        if (active) {
            uint y[4];
            cyc_final_stage(src, own, g, quarter_turn, q, q_neg_inv, y);
            uint col = seg_start + start + slot;
            ulong mat_idx = (((row_col_base + (ulong)col) * params.num_primes) + prime)
                * JOLT_CYC_D + 4u * g;
            cyc_mac_int4(
                read_matrix_int4(matrix, matrix_edge, mat_idx, m_start, m_end),
                y, q, q_neg_inv, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    ulong out_idx = ((((ulong)segment * params.num_rows + row) * params.num_primes) + prime)
        * JOLT_CYC_D + tid;
    out[out_idx] = cyc_reduce_4slots(buffer_a, tid, own, g, acc, q, r_squared, q_neg_inv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    cyc_write_oob(buffer_a, tid, out_of_bounds, out, params.oob_offset + tgid);
}
