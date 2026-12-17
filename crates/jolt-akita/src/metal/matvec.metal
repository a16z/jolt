#include <metal_stdlib>
using namespace metal;

// A * x over Z[X]/(X^D + 1) modulo NTT primes q < 2^31. Host prepends `JOLT_MATVEC_LOG_D`.
// Per-prime table layout (8 + 6*D words):
//   [0..5)  q, 2q, 2^32 mod q, r2 = 2^64 mod q, shoup(r2), [5..8) reserved
//   [8 + 0D..2D) psi^i, shoup(psi^i); [8 + 2D..3D) w^e, shoup; [8 + 3D..4D) w^-e, shoup
//   [8 + 4D..6D) psi^-j / D, shoup.
#define JOLT_MATVEC_D (1u << JOLT_MATVEC_LOG_D)
#define JOLT_MATVEC_MAX_ROWS 8u
#define JOLT_MATVEC_TABLE_LEN (8u + 6u * JOLT_MATVEC_D)
#define MV_INLINE static inline __attribute__((always_inline))

struct MatVecParams {
    uint num_rings;
    uint num_primes;
    uint num_rows;
    uint width;
    uint num_tasks;
    uint num_segs;
    uint seg_cols;
    uint max_col_len;
    uint digit_bits;
};

struct TaskDesc {
    uint mat_col_start;
    uint col_len;
    uint digit_start_lo;
    uint digit_start_hi;
};

MV_INLINE ulong mv_task_digit_start(TaskDesc task) {
    return (ulong)task.digit_start_lo | ((ulong)task.digit_start_hi << 32ul);
}

// Host ensures >= 1 readable padding byte past the last packed digit.
MV_INLINE int mv_digit_general(device const uchar *digits, ulong index, uint bits) {
    if (bits == 0u) {
        return int(as_type<char>(digits[index]));
    }
    ulong bit = index * (ulong)bits;
    device const uchar *bytes = digits + (bit >> 3ul);
    uint field = (uint(bytes[0]) | (uint(bytes[1]) << 8u)) >> uint(bit & 7ul);
    uint sign = 1u << (bits - 1u);
    return int((field & (2u * sign - 1u)) ^ sign) - int(sign);
}

MV_INLINE int mv_digit_bits3(device const uchar *digits, ulong index) {
    ulong bit = index * 3ul;
    device const uchar *bytes = digits + (bit >> 3ul);
    uint field = (uint(bytes[0]) | (uint(bytes[1]) << 8u)) >> uint(bit & 7ul);
    return int(field << 29u) >> 29;
}

MV_INLINE uint mv_hmul_lazy(uint a, uint w, uint ws, uint q) {
    return a * w - mulhi(a, ws) * q;
}

MV_INLINE uint mv_hmul_exact(uint a, uint w, uint ws, uint q) {
    uint r = mv_hmul_lazy(a, w, ws, q);
    return r >= q ? r - q : r;
}

MV_INLINE uint mv_add_exact(uint a, uint b, uint q) {
    uint s = a + b;
    return s >= q ? s - q : s;
}

MV_INLINE uint mv_add_lazy(uint a, uint b, uint q2) {
    uint s = a + b;
    return s >= q2 ? s - q2 : s;
}

// Branchless 1-mul twist for t < q < 2^30 and |d| <= 4 (|d| * t < 4q < 2^32), returning [0, 2q).
MV_INLINE uint mv_twist_bits3_fast(int d, uint t, uint q2) {
    uint p = uint(d < 0 ? -d : d) * t;
    p = p >= q2 ? p - q2 : p;
    return d < 0 ? (p == 0u ? 0u : q2 - p) : p;
}

MV_INLINE uint mv_reduce_u96(ulong lo, uint hi, uint q, uint r2, uint r2_s) {
    return mv_add_exact(uint(lo % (ulong)q), mv_hmul_exact(hi, r2, r2_s, q), q);
}

MV_INLINE uint mv_butterfly_exact(
    threadgroup const uint *src,
    device const uint *tw,
    device const uint *tw_s,
    uint k,
    uint stage,
    uint q)
{
    uint span = (JOLT_MATVEC_D / 2u) >> stage;
    uint u = src[k & ~span];
    uint v = src[k | span];
    if ((k & span) != 0u) {
        uint e = (k & (span - 1u)) << stage;
        return mv_hmul_exact(u + q - v, tw[e], tw_s[e], q);
    }
    return mv_add_exact(u, v, q);
}

MV_INLINE uint mv_ntt_loop(
    threadgroup uint *buf_a,
    threadgroup uint *buf_b,
    device const uint *tw,
    device const uint *tw_s,
    uint i,
    uint q)
{
    threadgroup uint *src = buf_a;
    threadgroup uint *dst = buf_b;
    for (uint stage = 0u; stage < JOLT_MATVEC_LOG_D; ++stage) {
        dst[i] = mv_butterfly_exact(src, tw, tw_s, i, stage, q);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup uint *next = src;
        src = dst;
        dst = next;
    }
    return src[i];
}

MV_INLINE void mv_radix4_store(
    threadgroup uint *dst, uint base, uint stride,
    uint a0, uint a1, uint a2, uint a3,
    uint f0, uint f0s, uint f1, uint f1s, uint fs, uint fss,
    uint q, uint q2)
{
    uint x0 = mv_add_lazy(a0, a2, q2);
    uint x1 = mv_add_lazy(a1, a3, q2);
    uint x2 = mv_hmul_lazy(a0 + q2 - a2, f0, f0s, q);
    uint x3 = mv_hmul_lazy(a1 + q2 - a3, f1, f1s, q);
    dst[base]              = mv_add_lazy(x0, x1, q2);
    dst[base + stride]     = mv_hmul_lazy(x0 + q2 - x1, fs, fss, q);
    dst[base + 2u * stride] = mv_add_lazy(x2, x3, q2);
    dst[base + 3u * stride] = mv_hmul_lazy(x2 + q2 - x3, fs, fss, q);
}

MV_INLINE uint4 mv_dft4_lazy(
    uint a0, uint a1, uint a2, uint a3, uint qtr, uint qtrs, uint q, uint q2)
{
    uint x0 = mv_add_lazy(a0, a2, q2);
    uint x1 = mv_add_lazy(a1, a3, q2);
    uint x2 = mv_add_lazy(a0, q2 - a2, q2);
    uint x3 = mv_hmul_lazy(a1 + q2 - a3, qtr, qtrs, q);
    return uint4(
        mv_add_lazy(x0, x1, q2),
        mv_add_lazy(x0, q2 - x1, q2),
        mv_add_lazy(x2, x3, q2),
        mv_add_lazy(x2, q2 - x3, q2));
}

MV_INLINE void mv_mac4_pk(thread ulong *acc_lo, thread uint &acc_hi, uint4 y, uint4 av) {
    uint c = 0u;
    ulong p0 = (ulong)y.x * (ulong)av.x; ulong s0 = acc_lo[0] + p0;
    c |= (s0 < p0 ? 1u : 0u); acc_lo[0] = s0;
    ulong p1 = (ulong)y.y * (ulong)av.y; ulong s1 = acc_lo[1] + p1;
    c |= (s1 < p1 ? 256u : 0u); acc_lo[1] = s1;
    ulong p2 = (ulong)y.z * (ulong)av.z; ulong s2 = acc_lo[2] + p2;
    c |= (s2 < p2 ? 65536u : 0u); acc_lo[2] = s2;
    ulong p3 = (ulong)y.w * (ulong)av.w; ulong s3 = acc_lo[3] + p3;
    c |= (s3 < p3 ? 16777216u : 0u); acc_lo[3] = s3;
    acc_hi += c;
}

MV_INLINE uint4 mv_reduce4_pk(
    thread const ulong *acc_lo, uint hp, uint q, uint r2, uint r2_s)
{
    return uint4(
        mv_reduce_u96(acc_lo[0], hp & 255u, q, r2, r2_s),
        mv_reduce_u96(acc_lo[1], (hp >> 8u) & 255u, q, r2, r2_s),
        mv_reduce_u96(acc_lo[2], (hp >> 16u) & 255u, q, r2, r2_s),
        mv_reduce_u96(acc_lo[3], (hp >> 24u) & 255u, q, r2, r2_s));
}

struct MatVecFieldParams {
    uint num_rings;
    uint num_primes;
    uint half_lo_0;
    uint half_lo_1;
    uint half_hi_0;
    uint half_hi_1;
    uint reserved0;
    uint reserved1;
    // Per prime k < 8: [r0_s, r1, r1_s, r2, r2_s, r3, r3_s, p_mod_q].
    uint prime_const[8][8];
};

kernel void jolt_digit_matvec_matrix_fp128(
    device const uint *tables [[buffer(0)]],
    device const uint *coeffs_words [[buffer(1)]],
    device uint *matrix [[buffer(2)]],
    constant MatVecFieldParams &fparams [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    threadgroup uint buf_a[JOLT_MATVEC_D];
    threadgroup uint buf_b[JOLT_MATVEC_D];
    uint i = gid & (JOLT_MATVEC_D - 1u);
    uint group = gid >> JOLT_MATVEC_LOG_D;
    uint prime = group % fparams.num_primes;
    uint ring = group / fparams.num_primes;
    device const uint *table = tables + prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0];
    device const uint *twist = table + 8u;
    device const uint *twist_s = table + 8u + JOLT_MATVEC_D;
    device const uint *fwd = table + 8u + 2u * JOLT_MATVEC_D;
    device const uint *fwd_s = table + 8u + 2u * JOLT_MATVEC_D + JOLT_MATVEC_D / 2u;

    ulong wb = (((ulong)ring * JOLT_MATVEC_D) + (ulong)i) * 4ul;
    uint w0 = coeffs_words[wb], w1 = coeffs_words[wb + 1ul];
    uint w2 = coeffs_words[wb + 2ul], w3 = coeffs_words[wb + 3ul];

    constant uint *pc = fparams.prime_const[prime];
    uint m0 = mv_hmul_exact(w0, 1u, pc[0], q);
    uint m1 = mv_hmul_exact(w1, pc[1], pc[2], q);
    uint m2 = mv_hmul_exact(w2, pc[3], pc[4], q);
    uint m3 = mv_hmul_exact(w3, pc[5], pc[6], q);
    uint residue = mv_add_exact(mv_add_exact(m0, m1, q), mv_add_exact(m2, m3, q), q);

    ulong c_lo = (ulong)w0 | ((ulong)w1 << 32ul);
    ulong c_hi = (ulong)w2 | ((ulong)w3 << 32ul);
    ulong half_lo = (ulong)fparams.half_lo_0 | ((ulong)fparams.half_lo_1 << 32ul);
    ulong half_hi = (ulong)fparams.half_hi_0 | ((ulong)fparams.half_hi_1 << 32ul);
    if ((c_hi > half_hi) || (c_hi == half_hi && c_lo > half_lo)) {
        uint p_mod_q = pc[7];
        residue = residue >= p_mod_q ? residue - p_mod_q : residue + q - p_mod_q;
    }

    buf_a[i] = mv_hmul_exact(residue, twist[i], twist_s[i], q);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint eval = mv_ntt_loop(buf_a, buf_b, fwd, fwd_s, i, q);
    matrix[((ulong)prime * fparams.num_rings + ring) * JOLT_MATVEC_D + i] = eval;
}

kernel void jolt_digit_matvec_reduce_intt(
    device const uint *tables [[buffer(0)]],
    device const uint *seg_out [[buffer(1)]],
    device uint *out [[buffer(2)]],
    constant MatVecParams &params [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    threadgroup uint buf_a[JOLT_MATVEC_D];
    threadgroup uint buf_b[JOLT_MATVEC_D];
    uint prime = tgid % params.num_primes;
    device const uint *table = tables + prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0];
    device const uint *inv = table + 8u + 3u * JOLT_MATVEC_D;
    device const uint *inv_s = table + 8u + 3u * JOLT_MATVEC_D + JOLT_MATVEC_D / 2u;
    device const uint *untwist = table + 8u + 4u * JOLT_MATVEC_D;
    device const uint *untwist_s = table + 8u + 5u * JOLT_MATVEC_D;

    ulong base = (ulong)tgid * params.num_segs * JOLT_MATVEC_D + i;
    ulong sum = 0ul;
    for (uint s = 0u; s < params.num_segs; ++s) {
        sum += (ulong)seg_out[base + (ulong)s * JOLT_MATVEC_D];
    }
    uint rev = reverse_bits(i) >> (32u - JOLT_MATVEC_LOG_D);
    buf_a[rev] = uint(sum % (ulong)q);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint coeff = mv_ntt_loop(buf_a, buf_b, inv, inv_s, i, q);
    out[(ulong)tgid * JOLT_MATVEC_D + rev] = mv_hmul_exact(coeff, untwist[rev], untwist_s[rev], q);
}

kernel void jolt_digit_matvec_general(
    device const uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const uchar *digits [[buffer(2)]],
    device const TaskDesc *tasks [[buffer(3)]],
    device uint *seg_out [[buffer(4)]],
    constant MatVecParams &params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]])
{
    threadgroup uint buf_a[JOLT_MATVEC_D];
    threadgroup uint buf_b[JOLT_MATVEC_D];

    uint task_idx = tgid % params.num_tasks;
    uint tmp = tgid / params.num_tasks;
    uint seg = tmp % params.num_segs;
    uint prime = tmp / params.num_segs;

    TaskDesc task = tasks[task_idx];
    uint col_start = seg * params.seg_cols;
    uint col_end = min(col_start + params.seg_cols, task.col_len);
    ulong task_digit_start = mv_task_digit_start(task);

    device const uint *table = tables + prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0], r2 = table[3], r2_s = table[4];
    uint ti = table[8u + i], ti_s = table[8u + JOLT_MATVEC_D + i];
    device const uint *fwd = table + 8u + 2u * JOLT_MATVEC_D;
    device const uint *fwd_s = fwd + JOLT_MATVEC_D / 2u;
    device const uint *prime_mat = matrix + (ulong)prime * params.num_rings * JOLT_MATVEC_D;

    ulong acc_lo[JOLT_MATVEC_MAX_ROWS];
    uint acc_hi[JOLT_MATVEC_MAX_ROWS];
    for (uint r = 0u; r < JOLT_MATVEC_MAX_ROWS; ++r) {
        acc_lo[r] = 0ul;
        acc_hi[r] = 0u;
    }

    for (uint col = col_start; col < col_end; ++col) {
        int d = mv_digit_general(
            digits, task_digit_start + (ulong)col * JOLT_MATVEC_D + i, params.digit_bits);
        uint plain = d < 0 ? q - uint(-d) : uint(d);
        buf_a[i] = mv_hmul_exact(plain, ti, ti_s, q);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint y = mv_ntt_loop(buf_a, buf_b, fwd, fwd_s, i, q);
        uint mat_col = task.mat_col_start + col;
        for (uint row = 0u; row < params.num_rows; ++row) {
            uint av = prime_mat[((ulong)row * params.width + mat_col) * JOLT_MATVEC_D + i];
            ulong p = (ulong)y * (ulong)av;
            ulong s = acc_lo[row] + p;
            acc_hi[row] += (s < p ? 1u : 0u);
            acc_lo[row] = s;
        }
    }

    for (uint row = 0u; row < params.num_rows; ++row) {
        ulong out_ring = (ulong)task_idx * params.num_rows + row;
        ulong idx = ((out_ring * params.num_primes + prime) * params.num_segs + seg)
            * JOLT_MATVEC_D + i;
        seg_out[idx] = mv_reduce_u96(acc_lo[row], acc_hi[row], q, r2, r2_s);
    }
}

#if JOLT_MATVEC_LOG_D == 9
MV_INLINE void mv_radix8_store(
    threadgroup uint *dst, uint base, uint stride,
    thread const uint *a,
    threadgroup const uint *fwd, threadgroup const uint *fwd_s,
    uint idx, uint step, uint sh, uint q, uint q2)
{
    uint b0 = mv_add_lazy(a[0], a[4], q2), b4 = mv_hmul_lazy(a[0] + q2 - a[4], fwd[idx << sh],               fwd_s[idx << sh],               q);
    uint b1 = mv_add_lazy(a[1], a[5], q2), b5 = mv_hmul_lazy(a[1] + q2 - a[5], fwd[(idx + step) << sh],      fwd_s[(idx + step) << sh],      q);
    uint b2 = mv_add_lazy(a[2], a[6], q2), b6 = mv_hmul_lazy(a[2] + q2 - a[6], fwd[(idx + 2u * step) << sh], fwd_s[(idx + 2u * step) << sh], q);
    uint b3 = mv_add_lazy(a[3], a[7], q2), b7 = mv_hmul_lazy(a[3] + q2 - a[7], fwd[(idx + 3u * step) << sh], fwd_s[(idx + 3u * step) << sh], q);

    uint tw1_0 = fwd[idx << (sh + 1u)],          tw1_0s = fwd_s[idx << (sh + 1u)];
    uint tw1_1 = fwd[(idx + step) << (sh + 1u)], tw1_1s = fwd_s[(idx + step) << (sh + 1u)];
    uint c0 = mv_add_lazy(b0, b2, q2), c2 = mv_hmul_lazy(b0 + q2 - b2, tw1_0, tw1_0s, q);
    uint c1 = mv_add_lazy(b1, b3, q2), c3 = mv_hmul_lazy(b1 + q2 - b3, tw1_1, tw1_1s, q);
    uint c4 = mv_add_lazy(b4, b6, q2), c6 = mv_hmul_lazy(b4 + q2 - b6, tw1_0, tw1_0s, q);
    uint c5 = mv_add_lazy(b5, b7, q2), c7 = mv_hmul_lazy(b5 + q2 - b7, tw1_1, tw1_1s, q);

    uint tw2 = fwd[idx << (sh + 2u)], tw2_s = fwd_s[idx << (sh + 2u)];
    dst[base]              = mv_add_lazy(c0, c1, q2);
    dst[base + stride]     = mv_hmul_lazy(c0 + q2 - c1, tw2, tw2_s, q);
    dst[base + 2u * stride] = mv_add_lazy(c2, c3, q2);
    dst[base + 3u * stride] = mv_hmul_lazy(c2 + q2 - c3, tw2, tw2_s, q);
    dst[base + 4u * stride] = mv_add_lazy(c4, c5, q2);
    dst[base + 5u * stride] = mv_hmul_lazy(c4 + q2 - c5, tw2, tw2_s, q);
    dst[base + 6u * stride] = mv_add_lazy(c6, c7, q2);
    dst[base + 7u * stride] = mv_hmul_lazy(c6 + q2 - c7, tw2, tw2_s, q);
}

// D = 512 Radix-8 (64 threads/TG, 2 barriers/col) for rows == 1, digit_bits == 3, q < 2^30.
kernel void jolt_digit_matvec_d512_r8(
    device const uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const uchar *digits [[buffer(2)]],
    device const TaskDesc *tasks [[buffer(3)]],
    device uint *seg_out [[buffer(4)]],
    constant MatVecParams &params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint g [[thread_index_in_threadgroup]])
{
    threadgroup uint buf_a[512u];
    threadgroup uint buf_b[512u];
    threadgroup uint tg_twist[512u];
    threadgroup uint tg_fwd[256u];
    threadgroup uint tg_fwd_s[256u];

    uint task_idx = tgid % params.num_tasks;
    uint tmp = tgid / params.num_tasks;
    uint seg = tmp % params.num_segs;
    uint prime = tmp / params.num_segs;

    TaskDesc task = tasks[task_idx];
    uint col_start = seg * params.seg_cols;
    uint col_end = min(col_start + params.seg_cols, task.col_len);
    ulong task_digit_start = mv_task_digit_start(task);

    device const uint *table = tables + prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0], q2 = table[1], r2 = table[3], r2_s = table[4];
    device const uint *twist = table + 8u;
    device const uint *fwd = table + 8u + 2u * 512u;
    device const uint *fwd_s = fwd + 256u;

    for (uint m = 0u; m < 8u; ++m) {
        tg_twist[g + m * 64u] = twist[g + m * 64u];
    }
    for (uint m = 0u; m < 4u; ++m) {
        uint idx = g + m * 64u;
        tg_fwd[idx] = fwd[idx];
        tg_fwd_s[idx] = fwd_s[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint j2 = g & 7u;
    uint k2 = ((g & ~7u) << 3u) | j2;
    ulong acc_lo[8] = {0ul, 0ul, 0ul, 0ul, 0ul, 0ul, 0ul, 0ul};
    uint acc_hi[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    device const uint *prime_mat = matrix + (ulong)prime * params.num_rings * 512ul;

    for (uint col = col_start; col < col_end; ++col) {
        ulong dbase = task_digit_start + (ulong)col * 512ul + g;
        uint a[8];
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            a[m] = mv_twist_bits3_fast(
                mv_digit_bits3(digits, dbase + (ulong)m * 64ul), tg_twist[g + m * 64u], q2);
        }
        mv_radix8_store(buf_a, g, 64u, a, tg_fwd, tg_fwd_s, g, 64u, 0u, q, q2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            a[m] = buf_a[k2 + m * 8u];
        }
        mv_radix8_store(buf_b, k2, 8u, a, tg_fwd, tg_fwd_s, j2, 8u, 3u, q, q2);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint k3 = 8u * g;
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            a[m] = buf_b[k3 + m];
        }
        uint w8_2 = tg_fwd[128u], w8_2s = tg_fwd_s[128u];
        uint b0 = mv_add_lazy(a[0], a[4], q2), b4 = mv_add_lazy(a[0], q2 - a[4], q2);
        uint b1 = mv_add_lazy(a[1], a[5], q2), b5 = mv_hmul_lazy(a[1] + q2 - a[5], tg_fwd[64u],  tg_fwd_s[64u],  q);
        uint b2 = mv_add_lazy(a[2], a[6], q2), b6 = mv_hmul_lazy(a[2] + q2 - a[6], w8_2,         w8_2s,          q);
        uint b3 = mv_add_lazy(a[3], a[7], q2), b7 = mv_hmul_lazy(a[3] + q2 - a[7], tg_fwd[192u], tg_fwd_s[192u], q);
        uint4 y_lo = mv_dft4_lazy(b0, b1, b2, b3, w8_2, w8_2s, q, q2);
        uint4 y_hi = mv_dft4_lazy(b4, b5, b6, b7, w8_2, w8_2s, q, q2);
        uint y[8] = {y_lo.x, y_lo.y, y_lo.z, y_lo.w, y_hi.x, y_hi.y, y_hi.z, y_hi.w};

        device const uint4 *mp =
            (device const uint4 *)(prime_mat + (ulong)(task.mat_col_start + col) * 512ul);
        uint4 m0 = mp[2u * g], m1 = mp[2u * g + 1u];
        uint av[8] = {m0.x, m0.y, m0.z, m0.w, m1.x, m1.y, m1.z, m1.w};
        #pragma unroll
        for (uint m = 0u; m < 8u; ++m) {
            ulong p = (ulong)y[m] * (ulong)av[m];
            ulong s = acc_lo[m] + p;
            acc_hi[m] += (s < p ? 1u : 0u);
            acc_lo[m] = s;
        }
    }

    device uint4 *op = (device uint4 *)(
        seg_out + (((ulong)(task_idx * params.num_primes + prime) * params.num_segs + seg) * 512ul)
    );
    op[2u * g] = uint4(
        mv_reduce_u96(acc_lo[0], acc_hi[0], q, r2, r2_s),
        mv_reduce_u96(acc_lo[1], acc_hi[1], q, r2, r2_s),
        mv_reduce_u96(acc_lo[2], acc_hi[2], q, r2, r2_s),
        mv_reduce_u96(acc_lo[3], acc_hi[3], q, r2, r2_s));
    op[2u * g + 1u] = uint4(
        mv_reduce_u96(acc_lo[4], acc_hi[4], q, r2, r2_s),
        mv_reduce_u96(acc_lo[5], acc_hi[5], q, r2, r2_s),
        mv_reduce_u96(acc_lo[6], acc_hi[6], q, r2, r2_s),
        mv_reduce_u96(acc_lo[7], acc_hi[7], q, r2, r2_s));
}
#endif

#if JOLT_MATVEC_LOG_D == 6
#define JOLT_MATVEC_D64_MAX_ROWS 6u
// D = 64 Radix-4 (4 tasks/64-thread TG) for rows <= 6, digit_bits == 3, q < 2^30, seg_cols <= 1024.
kernel void jolt_digit_matvec_d64_r4(
    device const uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const uchar *digits [[buffer(2)]],
    device const TaskDesc *tasks [[buffer(3)]],
    device uint *seg_out [[buffer(4)]],
    constant MatVecParams &params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    threadgroup uint buf_a[4u * 64u];
    threadgroup uint buf_b[4u * 64u];

    uint num_tiles = (params.num_tasks + 3u) >> 2u;
    uint tile = tgid % num_tiles;
    uint tmp = tgid / num_tiles;
    uint seg = tmp % params.num_segs;
    uint prime = tmp / params.num_segs;

    uint g = lane & 15u;
    uint slot = sg * 2u + (lane >> 4u);
    uint own = slot * 64u;
    uint task_idx = tile * 4u + slot;
    bool active = task_idx < params.num_tasks;

    uint task_mat_col_start = 0u, task_col_len = 0u;
    ulong task_digit_start = 0ul;
    if (active) {
        TaskDesc task = tasks[task_idx];
        task_mat_col_start = task.mat_col_start;
        task_col_len = task.col_len;
        task_digit_start = mv_task_digit_start(task);
    }

    device const uint *table = tables + prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0], q2 = table[1], r2 = table[3], r2_s = table[4];
    device const uint *twist = table + 8u;
    device const uint *fwd = table + 8u + 2u * 64u;
    device const uint *fwd_s = fwd + 32u;

    uint t0 = twist[g], t1 = twist[g + 16u], t2 = twist[g + 32u], t3 = twist[g + 48u];
    uint f0 = fwd[g], f0s = fwd_s[g], f1 = fwd[g + 16u], f1s = fwd_s[g + 16u];
    uint fs = fwd[2u * g], fss = fwd_s[2u * g];
    uint j2 = g & 3u, k2 = ((g & ~3u) << 2u) | j2;
    uint p2_0 = fwd[j2 << 2u], p2_0s = fwd_s[j2 << 2u];
    uint p2_1 = fwd[(j2 + 4u) << 2u], p2_1s = fwd_s[(j2 + 4u) << 2u];
    uint p2_s = fwd[j2 << 3u], p2_ss = fwd_s[j2 << 3u];
    uint qtr = fwd[16u], qtrs = fwd_s[16u];

    uint col_start = seg * params.seg_cols;
    uint seg_col_end = min(col_start + params.seg_cols, params.max_col_len);

    // 4 x 8-bit carry counters per row (seg_cols <= 1024 => carry <= 128 < 255).
    ulong acc_lo[JOLT_MATVEC_D64_MAX_ROWS * 4u];
    uint acc_hi_pk[JOLT_MATVEC_D64_MAX_ROWS];
    for (uint k = 0u; k < JOLT_MATVEC_D64_MAX_ROWS * 4u; ++k) { acc_lo[k] = 0ul; }
    for (uint r = 0u; r < JOLT_MATVEC_D64_MAX_ROWS; ++r) { acc_hi_pk[r] = 0u; }

    device const uint *prime_mat = matrix + (ulong)prime * params.num_rings * 64ul;
    uint num_rows = params.num_rows;

    for (uint col = col_start; col < seg_col_end; ++col) {
        bool col_active = active && (col < task_col_len);
        if (col_active) {
            ulong dbase = task_digit_start + (ulong)col * 64ul + g;
            mv_radix4_store(buf_a, own + g, 16u,
                mv_twist_bits3_fast(mv_digit_bits3(digits, dbase),        t0, q2),
                mv_twist_bits3_fast(mv_digit_bits3(digits, dbase + 16ul), t1, q2),
                mv_twist_bits3_fast(mv_digit_bits3(digits, dbase + 32ul), t2, q2),
                mv_twist_bits3_fast(mv_digit_bits3(digits, dbase + 48ul), t3, q2),
                f0, f0s, f1, f1s, fs, fss, q, q2);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (col_active) {
            mv_radix4_store(buf_b, own + k2, 4u,
                buf_a[own + k2], buf_a[own + k2 + 4u],
                buf_a[own + k2 + 8u], buf_a[own + k2 + 12u],
                p2_0, p2_0s, p2_1, p2_1s, p2_s, p2_ss, q, q2);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (col_active) {
            uint k3 = own + 4u * g;
            uint4 y = mv_dft4_lazy(
                buf_b[k3], buf_b[k3 + 1u], buf_b[k3 + 2u], buf_b[k3 + 3u], qtr, qtrs, q, q2);
            uint mat_col = task_mat_col_start + col;
            for (uint row = 0u; row < num_rows; ++row) {
                device const uint4 *mp =
                    (device const uint4 *)(prime_mat + ((ulong)row * params.width + mat_col) * 64ul);
                mv_mac4_pk(acc_lo + row * 4u, acc_hi_pk[row], y, mp[g]);
            }
        }
    }

    if (active) {
        for (uint row = 0u; row < num_rows; ++row) {
            ulong out_ring = (ulong)task_idx * num_rows + row;
            device uint4 *op = (device uint4 *)(
                seg_out + (((out_ring * params.num_primes + prime) * params.num_segs + seg) * 64ul)
            );
            op[g] = mv_reduce4_pk(acc_lo + row * 4u, acc_hi_pk[row], q, r2, r2_s);
        }
    }
}
#endif

#if JOLT_MATVEC_LOG_D == 7
#define MV128_TILE_TASKS 4u

struct D128Params {
    uint num_rings;
    uint num_primes;
    uint width;
    uint num_tasks;
    uint num_tiles;
    uint num_segs;
    uint seg_cols;
    uint _pad;
};

struct D128TileDesc {
    uint mat_col_start;
    uint max_col_len;
    uint tile_tasks;
    uint _pad;
    uint task_indices[MV128_TILE_TASKS];
    uint task_col_lens[MV128_TILE_TASKS];
    uint digit_start_lo[MV128_TILE_TASKS];
    uint digit_start_hi[MV128_TILE_TASKS];
};

MV_INLINE uint mv_twist_i8(int d, uint t, uint ts, uint q) {
    return mv_hmul_lazy(d < 0 ? q - uint(-d) : uint(d), t, ts, q);
}

// D = 128, rows = 1, i8-digit multi-slice Pass 1 for q < 2^30, seg_cols <= 1024.
// Groups <= 4 tasks sharing `mat_col_start` per 32-thread simdgroup.
kernel void jolt_digit_matvec_d128_i8_row1(
    device const uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const uchar *digits [[buffer(2)]],
    device const D128TileDesc *tiles [[buffer(3)]],
    device uint *seg_out [[buffer(4)]],
    constant D128Params &params [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint g [[thread_index_in_simdgroup]])
{
    threadgroup uint buf_a[128u];
    threadgroup uint buf_b[128u];

    uint prime = tgid % params.num_primes;
    uint tmp = tgid / params.num_primes;
    uint seg = tmp % params.num_segs;
    uint tile_idx = tmp / params.num_segs;

    D128TileDesc tile = tiles[tile_idx];
    uint tile_tasks = tile.tile_tasks;
    uint col_start = seg * params.seg_cols;
    uint col_end = min(col_start + params.seg_cols, tile.max_col_len);

    device const uint *table = tables + (ulong)prime * JOLT_MATVEC_TABLE_LEN;
    uint q = table[0], q2 = table[1], r2 = table[3], r2_s = table[4];
    device const uint *twist = table + 8u;
    device const uint *twist_s = table + 8u + 128u;
    device const uint *fwd = table + 8u + 256u;
    device const uint *fwd_s = table + 8u + 320u;

    uint t0 = twist[g], t1 = twist[g + 32u], t2 = twist[g + 64u], t3 = twist[g + 96u];
    uint f0 = fwd[g], f0s = fwd_s[g], f1 = fwd[g + 32u], f1s = fwd_s[g + 32u];
    uint fs = fwd[2u * g], fss = fwd_s[2u * g];
    uint j2 = g & 7u, k2 = ((g & ~7u) << 2u) | j2;
    uint p2_0 = fwd[j2 << 2u], p2_0s = fwd_s[j2 << 2u];
    uint p2_1 = fwd[(j2 + 8u) << 2u], p2_1s = fwd_s[(j2 + 8u) << 2u];
    uint p2_s = fwd[j2 << 3u], p2_ss = fwd_s[j2 << 3u];
    uint f16 = fwd[16u], f16s = fwd_s[16u];
    uint qtr = fwd[32u], qtrs = fwd_s[32u];
    uint f48 = fwd[48u], f48s = fwd_s[48u];
    bool is_odd = (g & 1u) != 0u;
    uint k3 = 4u * g;

    ulong acc_lo[MV128_TILE_TASKS * 4u];
    uint acc_hi_pk[MV128_TILE_TASKS];
    #pragma unroll
    for (uint s = 0u; s < MV128_TILE_TASKS; ++s) {
        acc_lo[s * 4u + 0u] = 0ul; acc_lo[s * 4u + 1u] = 0ul;
        acc_lo[s * 4u + 2u] = 0ul; acc_lo[s * 4u + 3u] = 0ul;
        acc_hi_pk[s] = 0u;
    }

    device const uint *prime_mat = matrix + ((ulong)prime * (ulong)params.num_rings) * 128ul;

    for (uint col = col_start; col < col_end; ++col) {
        bool av_loaded = false;
        uint4 av = uint4(0u);
        uint mat_col = tile.mat_col_start + col;

        #pragma unroll
        for (uint s = 0u; s < MV128_TILE_TASKS; ++s) {
            if (s >= tile_tasks || col >= tile.task_col_lens[s]) {
                continue;
            }
            ulong dbase = ((ulong)tile.digit_start_lo[s] | ((ulong)tile.digit_start_hi[s] << 32ul))
                + (ulong)col * 128ul + (ulong)g;
            int d0 = int(as_type<char>(digits[dbase]));
            int d1 = int(as_type<char>(digits[dbase + 32ul]));
            int d2 = int(as_type<char>(digits[dbase + 64ul]));
            int d3 = int(as_type<char>(digits[dbase + 96ul]));
            if (simd_all((d0 | d1 | d2 | d3) == 0)) {
                continue;
            }
            if (!av_loaded) {
                av = ((device const uint4 *)(prime_mat + (ulong)mat_col * 128ul))[g];
                av_loaded = true;
            }

            uint a0, a1, a2, a3;
            uint ad_max = max(
                max(uint(d0 < 0 ? -d0 : d0), uint(d1 < 0 ? -d1 : d1)),
                max(uint(d2 < 0 ? -d2 : d2), uint(d3 < 0 ? -d3 : d3)));
            if (simd_all(ad_max <= 4u)) {
                a0 = mv_twist_bits3_fast(d0, t0, q2);
                a1 = mv_twist_bits3_fast(d1, t1, q2);
                a2 = mv_twist_bits3_fast(d2, t2, q2);
                a3 = mv_twist_bits3_fast(d3, t3, q2);
            } else {
                a0 = mv_twist_i8(d0, t0, twist_s[g], q);
                a1 = mv_twist_i8(d1, t1, twist_s[g + 32u], q);
                a2 = mv_twist_i8(d2, t2, twist_s[g + 64u], q);
                a3 = mv_twist_i8(d3, t3, twist_s[g + 96u], q);
            }
            mv_radix4_store(buf_a, g, 32u, a0, a1, a2, a3, f0, f0s, f1, f1s, fs, fss, q, q2);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            mv_radix4_store(buf_b, k2, 8u,
                buf_a[k2], buf_a[k2 + 8u], buf_a[k2 + 16u], buf_a[k2 + 24u],
                p2_0, p2_0s, p2_1, p2_1s, p2_s, p2_ss, q, q2);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            uint c0 = buf_b[k3], c1 = buf_b[k3 + 1u], c2 = buf_b[k3 + 2u], c3 = buf_b[k3 + 3u];
            uint n0 = simd_shuffle_xor(c0, 1u), n1 = simd_shuffle_xor(c1, 1u);
            uint n2 = simd_shuffle_xor(c2, 1u), n3 = simd_shuffle_xor(c3, 1u);
            uint e0, e1, e2, e3;
            if (is_odd) {
                e0 = mv_add_lazy(n0, q2 - c0, q2);
                e1 = mv_hmul_lazy(n1 + q2 - c1, f16, f16s, q);
                e2 = mv_hmul_lazy(n2 + q2 - c2, qtr, qtrs, q);
                e3 = mv_hmul_lazy(n3 + q2 - c3, f48, f48s, q);
            } else {
                e0 = mv_add_lazy(c0, n0, q2);
                e1 = mv_add_lazy(c1, n1, q2);
                e2 = mv_add_lazy(c2, n2, q2);
                e3 = mv_add_lazy(c3, n3, q2);
            }
            uint4 y = mv_dft4_lazy(e0, e1, e2, e3, qtr, qtrs, q, q2);
            mv_mac4_pk(acc_lo + s * 4u, acc_hi_pk[s], y, av);
        }
    }

    #pragma unroll
    for (uint s = 0u; s < MV128_TILE_TASKS; ++s) {
        if (s >= tile_tasks) {
            break;
        }
        ulong out_base =
            (((ulong)tile.task_indices[s] * (ulong)params.num_primes + (ulong)prime)
                * (ulong)params.num_segs + (ulong)seg) * 128ul;
        ((device uint4 *)(seg_out + out_base))[g] =
            mv_reduce4_pk(acc_lo + s * 4u, acc_hi_pk[s], q, r2, r2_s);
    }
}

kernel void jolt_digit_matvec_d128_touch(
    device const uint *tables [[buffer(0)]],
    device const uint *matrix [[buffer(1)]],
    device const uchar *digits [[buffer(2)]],
    device const uint *seg_out [[buffer(3)]],
    device uint *sink [[buffer(4)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid == 0u) {
        sink[0] = tables[0] ^ matrix[0] ^ (uint)digits[0] ^ seg_out[0];
    }
}
#endif
