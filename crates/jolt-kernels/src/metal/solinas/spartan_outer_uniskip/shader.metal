#define SPARTAN_OUTER_NODES 9u

struct Stage1UniskipParams {
    uint first_cycle;
    uint cycles;
    uint pairs_per_block;
    uint rows_per_tg;
};

// Cycles in a window of up to 1024 rows are bucketed by A/B guard key in
// threadgroup memory; each SIMD group accumulates weighted 32-bit column limbs
// across runs of equal key using pre-scaled, pre-negated host cycle-weight
// tables, then flushes each run into unreduced 256-bit node accumulators.

constant int STAGE1_GROUPED_BC[18][20] = {
    { -84085, 6930, 0, -30030, 0, 2002, 0, -105105, -51480, 36465, 120120, 126126, 106470, 0, 0, 0, 0, 715, 0, 14014 },
    { -26389, 2145, 0, -9360, 0, 715, 0, -34320, -17160, 12012, 39468, 40040, 33384, 0, 0, 0, 0, 220, 0, 5005 },
    { -6755, 540, 0, -2376, 0, 220, 0, -9240, -4752, 3267, 10725, 10395, 8536, 0, 0, 0, 0, 55, 0, 1485 },
    { -1264, 99, 0, -440, 0, 55, 0, -1848, -990, 660, 2178, 1980, 1595, 0, 0, 0, 0, 10, 0, 330 },
    { -131, 10, 0, -45, 0, 10, 0, -210, -120, 75, 255, 210, 165, 0, 0, 0, 0, 1, 0, 42 },
    { -265, 45, 0, -120, 0, 1, 0, -120, -45, 35, 130, 252, 330, 0, 0, 0, 0, 10, 0, -42 },
    { -2233, 330, 0, -990, 0, 10, 0, -1155, -440, 341, 1254, 2310, 2838, 0, 0, 0, 0, 55, 0, -330 },
    { -10945, 1485, 0, -4752, 0, 55, 0, -6160, -2376, 1836, 6700, 11880, 13992, 0, 0, 0, 0, 220, 0, -1485 },
    { -40183, 5148, 0, -17160, 0, 220, 0, -24024, -9360, 7215, 26169, 45045, 51480, 0, 0, 0, 0, 715, 0, -5005 },
    { -333480, 0, -53340, -23100, 28028, 2002, -2002, 0, -49686, 0, 0, -36465, 128128, -73645, 71500, 105105, -51480, 27720, 166740, 0 },
    { -104676, 0, -16809, -7215, 8645, 715, -715, 0, -16016, 0, 0, -12012, 40755, -22737, 22737, 34320, -17160, 8580, 52338, 0 },
    { -26800, 0, -4324, -1836, 2156, 220, -220, 0, -4235, 0, 0, -3267, 10615, -5643, 5907, 9240, -4752, 2160, 13400, 0 },
    { -5016, 0, -814, -341, 385, 55, -55, 0, -825, 0, 0, -660, 2035, -990, 1122, 1848, -990, 396, 2508, 0 },
    { -520, 0, -85, -35, 35, 10, -10, 0, -90, 0, 0, -75, 220, -87, 117, 210, -120, 40, 260, 0 },
    { -1020, 0, -135, -75, 119, 1, -1, 0, -42, 0, 0, -35, 253, -155, 125, 120, -45, 180, 510, 0 },
    { -8712, 0, -1188, -660, 980, 10, -10, 0, -462, 0, 0, -341, 2320, -1441, 1166, 1155, -440, 1320, 4356, 0 },
    { -42900, 0, -5973, -3267, 4697, 55, -55, 0, -2640, 0, 0, -1836, 11935, -7479, 6071, 6160, -2376, 5940, 21450, 0 },
    { -157872, 0, -22308, -12012, 16940, 220, -220, 0, -10725, 0, 0, -7215, 45265, -28535, 23231, 24024, -9360, 20592, 78936, 0 },
};

constant uchar STAGE1_GROUPED_FLUSH_COLS[3][10] = {
    { 0, 1, 3, 5, 7, 8, 9, 10, 11, 12 },
    { 0, 2, 3, 4, 5, 6, 8, 0, 0, 0 },
    { 11, 12, 13, 14, 15, 16, 0, 0, 0, 0 },
};

constant uchar STAGE1_GROUPED_FLUSH_LEN[3] = { 10, 7, 6 };

constant int STAGE1_GROUPED_ALPHA[18][18] = {
    { -124124, 0, -715, 715, 266266, 266266, 266266, 34463, -107107, -30030, 0, 6930, 76440, 0, 0, 0, 0, -6930 },
    { -39325, 0, -220, 220, 85085, 85085, 85085, 11297, -35035, -9360, 0, 2145, 24024, 0, 0, 0, 0, -2145 },
    { -10175, 0, -55, 55, 22275, 22275, 22275, 3047, -9460, -2376, 0, 540, 6160, 0, 0, 0, 0, -540 },
    { -1925, 0, -10, 10, 4290, 4290, 4290, 605, -1903, -440, 0, 99, 1155, 0, 0, 0, 0, -99 },
    { -200, 0, -1, 1, 462, 462, 462, 65, -220, -45, 0, 10, 120, 0, 0, 0, 0, -10 },
    { -251, 0, -10, 10, 462, 462, 462, 34, -121, -120, 0, 45, 210, 0, 0, 0, 0, -45 },
    { -2300, 0, -55, 55, 4290, 4290, 4290, 331, -1165, -990, 0, 330, 1848, 0, 0, 0, 0, -330 },
    { -11825, 0, -220, 220, 22275, 22275, 22275, 1781, -6215, -4752, 0, 1485, 9240, 0, 0, 0, 0, -1485 },
    { -44825, 0, -715, 715, 85085, 85085, 85085, 6995, -24244, -17160, 0, 5148, 34320, 0, 0, 0, 0, -5148 },
    { 147070, -36960, 0, 0, -155155, -88660, -245245, 2002, 2002, 69510, -126126, 0, 0, 0, -140140, 0, 0, 0 },
    { 47190, -11505, 0, 0, -50193, -27885, -79365, 715, 715, 21879, -40040, 0, 0, 0, -45045, 0, 0, 0 },
    { 12420, -2916, 0, 0, -13365, -7128, -21120, 220, 220, 5620, -10395, 0, 0, 0, -11880, 0, 0, 0 },
    { 2409, -539, 0, 0, -2640, -1320, -4158, 55, 55, 1056, -1980, 0, 0, 0, -2310, 0, 0, 0 },
    { 262, -55, 0, 0, -297, -132, -462, 10, 10, 110, -210, 0, 0, 0, -252, 0, 0, 0 },
    { 255, -165, 0, 0, -220, -165, -330, 1, 1, 165, -252, 0, 0, 0, -210, 0, 0, 0 },
    { 2310, -1320, 0, 0, -2079, -1540, -3135, 10, 10, 1518, -2310, 0, 0, 0, -1980, 0, 0, 0 },
    { 11880, -6237, 0, 0, -10935, -8019, -16555, 55, 55, 7755, -11880, 0, 0, 0, -10395, 0, 0, 0 },
    { 45188, -22308, 0, 0, -42185, -30680, -64064, 220, 220, 29172, -45045, 0, 0, 0, -40040, 0, 0, 0 },
};

SOLINAS_INLINE uint stage1_grouped_key(ulong flags) {
    uint bools = (uint)(((flags >> 10) & 7ul) | ((flags >> 16) << 3));
    return (bools & 0x17fffu) | ((uint)((flags >> 6) & 1ul) << 15);
}

SOLINAS_INLINE uint stage1_grouped_entry(uint i, ulong flags, ulong pcs) {
    uint key = stage1_grouped_key(flags);
    uint imm_neg = (uint)((flags >> 9) & 1ul);
    uint right_neg = (uint)(flags & STAGE2_RIGHT_INPUT_NEGATIVE);
    uint pc_neg = (uint)(pcs >> 32) < (uint)pcs ? 1u : 0u;
    return i | (key << 11) | (imm_neg << 28) | (right_neg << 29) | (pc_neg << 30);
}

SOLINAS_INLINE void stage1_grouped_acc7(thread uint acc[7], uint4 x, uint c, uint negmask) {
    ulong p0 = (ulong)x.x * (ulong)c;
    ulong p1 = (ulong)x.y * (ulong)c + (p0 >> 32);
    ulong p2 = (ulong)x.z * (ulong)c + (p1 >> 32);
    ulong p3 = (ulong)x.w * (ulong)c + (p2 >> 32);
    ulong s = (ulong)acc[0] + (ulong)((uint)p0 ^ negmask) + (ulong)(negmask & 1u);
    acc[0] = (uint)s;
    s = (ulong)acc[1] + (ulong)((uint)p1 ^ negmask) + (s >> 32);
    acc[1] = (uint)s;
    s = (ulong)acc[2] + (ulong)((uint)p2 ^ negmask) + (s >> 32);
    acc[2] = (uint)s;
    s = (ulong)acc[3] + (ulong)((uint)p3 ^ negmask) + (s >> 32);
    acc[3] = (uint)s;
    s = (ulong)acc[4] + (ulong)((uint)(p3 >> 32) ^ negmask) + (s >> 32);
    acc[4] = (uint)s;
    s = (ulong)acc[5] + (ulong)negmask + (s >> 32);
    acc[5] = (uint)s;
    acc[6] += negmask + (uint)(s >> 32);
}

SOLINAS_INLINE SolinasFp128 stage1_grouped_signed_to_field(thread const uint* a, uint words) {
    uint neg = (a[words - 1u] >> 31) != 0u ? 0xffffffffu : 0u;
    SolinasWide288 m;
    ulong c = (ulong)(neg & 1u);
    for (uint i = 0u; i < 9u; i++) {
        uint word = i < words ? a[i] : neg;
        ulong s = (ulong)(word ^ neg) + c;
        m.limb[i] = i < 8u ? (uint)s : 0u;
        c = s >> 32;
    }
    SolinasFp128 r = solinas_reduce_wide288(m);
    return solinas_select(neg == 0u, r, solinas_sub(solinas_zero(), r));
}

SOLINAS_INLINE void stage1_grouped_flatten(thread const ulong a[5], thread uint out[6]) {
    long c = 0;
    for (uint k = 0u; k < 5u; k++) {
        long s = (long)a[k] + c;
        out[k] = (uint)s;
        c = s >> 32;
    }
    out[5] = (uint)c;
}

SOLINAS_INLINE uint4 stage1_grouped_fold(thread const uint x[6]) {
    ulong h0 = (ulong)x[4] * (ulong)SOLINAS_OFFSET;
    ulong h1 = (ulong)x[5] * (ulong)SOLINAS_OFFSET + (h0 >> 32);
    ulong s = (ulong)x[0] + (h0 & 0xfffffffful);
    uint r0 = (uint)s;
    s = (ulong)x[1] + (h1 & 0xfffffffful) + (s >> 32);
    uint r1 = (uint)s;
    s = (ulong)x[2] + (h1 >> 32) + (s >> 32);
    uint r2 = (uint)s;
    s = (ulong)x[3] + (s >> 32);
    uint r3 = (uint)s;
    uint c = (uint)(s >> 32);
    s = (ulong)r0 + (ulong)(c * SOLINAS_OFFSET);
    r0 = (uint)s;
    s = (ulong)r1 + (s >> 32);
    r1 = (uint)s;
    s = (ulong)r2 + (s >> 32);
    r2 = (uint)s;
    r3 += (uint)(s >> 32);
    return uint4(r0, r1, r2, r3);
}

SOLINAS_INLINE void stage1_grouped_acc_scaled(thread uint t[8], thread const uint u[7], int a) {
    uint mag = (uint)(a < 0 ? -a : a);
    uint negmask = a < 0 ? 0xffffffffu : 0u;
    uint ext = (u[6] >> 31) != 0u ? 0xffffffffu : 0u;
    ulong carry = 0ul;
    ulong cin = (ulong)(negmask & 1u);
    for (uint k = 0u; k < 8u; k++) {
        uint word = k < 7u ? u[k] : ext;
        ulong p = (ulong)word * (ulong)mag + carry;
        carry = p >> 32;
        ulong s = (ulong)t[k] + (ulong)((uint)p ^ negmask) + cin;
        t[k] = (uint)s;
        cin = s >> 32;
    }
}

SOLINAS_INLINE void stage1_grouped_node_term(
    uint lane,
    uint key,
    threadgroup const uint4* xs,
    thread uint t[8])
{
    uint s = lane < 9u ? 0u : 1u;
    uint node = lane < 9u ? lane : (lane < 18u ? lane - 9u : lane - 18u);
    uint part = lane < 9u ? 0u : (lane < 18u ? 1u : 2u);
    uint acc[7] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    if (lane < 27u) {
        constant const int* bc = STAGE1_GROUPED_BC[s * 9u + node];
        uint len = (uint)STAGE1_GROUPED_FLUSH_LEN[part];
        int c0 = bc[0] + (int)((key >> 12) & 1u) * bc[17] + (int)((key >> 14) & 1u) * bc[18];
        int c11 = bc[11] + (int)((key >> 15) & 1u) * bc[19];
        for (uint j = 0u; j < len; j++) {
            uint col = STAGE1_GROUPED_FLUSH_COLS[part][j];
            int coef = col == 0u ? c0 : (col == 11u ? c11 : bc[col]);
            uint mag = (uint)(coef < 0 ? -coef : coef);
            stage1_grouped_acc7(acc, xs[col], mag, coef < 0 ? 0xffffffffu : 0u);
        }
    }
    uint other[7];
    for (uint k = 0u; k < 7u; k++) {
        other[k] = simd_shuffle_down(acc[k], 9u);
    }
    if (lane >= 9u && lane < 18u) {
        ulong c = 0ul;
        for (uint k = 0u; k < 7u; k++) {
            c = (ulong)acc[k] + (ulong)other[k] + (c >> 32);
            acc[k] = (uint)c;
        }
    }
    if (lane < 18u) {
        constant const int* alpha = STAGE1_GROUPED_ALPHA[s * 9u + node];
        uint bools = key & 0x17fffu;
        int az = alpha[0];
        for (uint b = 0u; b < 17u; b++) {
            az += (int)((bools >> b) & 1u) * alpha[1u + b];
        }
        stage1_grouped_acc_scaled(t, acc, az);
    }
}

kernel void solinas_stage1_uniskip_sums_grouped(
    device const ulong* stage1 [[buffer(0)]],
    device const ulong* stage2 [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device const uint4* e_tables [[buffer(3)]],
    device const SolinasFp128* factors [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant Stage1UniskipParams& params [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]])
{
    constexpr uint W = 1024u;
    constexpr uint SG = 8u;
    constexpr uint T = SG * 32u;
    constexpr uint PER = (W + T - 1u) / T;
    constexpr uint SLOTS = 64u;
    constexpr uint SLOT_BITS = 6u;
    constexpr uint COLS = 17u;

    uint tg_first = params.first_cycle + tg * params.rows_per_tg;
    if (tg_first >= params.cycles) {
        return;
    }
    uint count = min(params.rows_per_tg, params.cycles - tg_first);
    uint pair_mask = params.pairs_per_block - 1u;

    threadgroup atomic_uint keys[SLOTS];
    threadgroup atomic_uint counts[SLOTS + 1u];
    threadgroup uint order[W];
    threadgroup uint4 prod[W];
    threadgroup uint4 xs[SG][COLS + 1u];
    threadgroup SolinasFp128 totals[SG][18];

    if (tid < SLOTS) {
        atomic_store_explicit(&keys[tid], 0u, memory_order_relaxed);
    }
    if (tid <= SLOTS) {
        atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const ulong* s1_tg = stage1 + (ulong)tg_first * STAGE1_COLUMN_WORDS;
    device const ulong* s2_tg = stage2 + (ulong)tg_first * STAGE2_COLUMN_WORDS;
    uint held[PER];
    uint held_slot[PER];
    for (uint k = 0u, i = tid; k < PER; k++, i += T) {
        held_slot[k] = SLOTS + 1u;
        if (i >= count) {
            continue;
        }
        ulong flags = s2_tg[i * STAGE2_COLUMN_WORDS + 5u];
        ulong li = s2_tg[i * STAGE2_COLUMN_WORDS];
        ulong ri = s2_tg[i * STAGE2_COLUMN_WORDS + 2u];
        ulong pcs = s1_tg[i * STAGE1_COLUMN_WORDS];
        ulong lo = li * ri;
        ulong hi = mulhi(li, ri);
        prod[i] = uint4((uint)lo, (uint)(lo >> 32), (uint)hi, (uint)(hi >> 32));
        uint entry = stage1_grouped_entry(i, flags, pcs);
        uint key = (entry >> 11) & 0x1ffffu;
        uint h = (key * 0x9e3779b1u) >> (32u - SLOT_BITS);
        uint slot = SLOTS;
        for (uint probe = 0u; probe < SLOTS && slot == SLOTS; probe++) {
            uint sl = (h + probe) & (SLOTS - 1u);
            for (;;) {
                uint expected = 0u;
                if (atomic_compare_exchange_weak_explicit(
                        &keys[sl], &expected, key + 1u, memory_order_relaxed, memory_order_relaxed)) {
                    slot = sl;
                    break;
                }
                if (expected == key + 1u) {
                    slot = sl;
                    break;
                }
                if (expected != 0u) {
                    break;
                }
            }
        }
        atomic_fetch_add_explicit(&counts[slot], 1u, memory_order_relaxed);
        held[k] = entry;
        held_slot[k] = slot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint run = 0u;
        for (uint sl = 0u; sl <= SLOTS; sl++) {
            uint c = atomic_load_explicit(&counts[sl], memory_order_relaxed);
            atomic_store_explicit(&counts[sl], run, memory_order_relaxed);
            run += c;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < PER; k++) {
        if (held_slot[k] <= SLOTS) {
            uint at = atomic_fetch_add_explicit(&counts[held_slot[k]], 1u, memory_order_relaxed);
            order[at] = held[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint pos = lane < 4u ? 0u : (lane < 26u ? (lane & 1u) : (lane < 28u ? lane - 24u : lane - 28u));
    bool on_s1 = lane < 18u;
    uint word = on_s1 ? lane / 2u : (lane < 28u ? (lane - 18u) / 2u : 0u);
    uint stride = on_s1 ? STAGE1_COLUMN_WORDS : STAGE2_COLUMN_WORDS;
    device const ulong* base = (on_s1 ? s1_tg : s2_tg) + word;
    bool half_hi = (lane & 1u) != 0u;
    bool is_prod = lane >= 28u;
    threadgroup const uint* prod_words = (threadgroup const uint*)prod + (is_prod ? lane - 28u : 0u);
    uint sign_bit = (lane == 4u || lane == 5u) ? 28u : (lane == 1u ? 30u : 29u);
    uint has_sign = (lane == 1u || lane == 4u || lane == 5u || lane == 22u || lane == 23u || lane >= 28u) ? 1u : 0u;
    device const uint4* wpos = e_tables + (ulong)pos * params.pairs_per_block;
    device const uint4* wneg = wpos + 4ul * (ulong)params.pairs_per_block;
    uint pair0 = tg_first & pair_mask;

    uint lo_pos = sg * count / SG;
    uint hi_pos = (sg + 1u) * count / SG;
    uint t[8] = { 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u };
    ulong acc[5] = { 0ul, 0ul, 0ul, 0ul, 0ul };
    uint run_key = 0xffffffffu;
    uint last = max(hi_pos, 1u) - 1u;

    uint r_entry = order[min(lo_pos, last)];
    uint r_i = r_entry & 0x7ffu;
    ulong r_raw = base[r_i * stride];
    uint r_prod = prod_words[r_i * 4u];
    uint4 r_w = (((r_entry >> sign_bit) & has_sign) != 0u ? wneg : wpos)[(pair0 + r_i) & pair_mask];

    for (uint p = lo_pos; p <= hi_pos; p++) {
        uint e_cur = r_entry;
        ulong raw = r_raw;
        uint pr = r_prod;
        uint4 w = r_w;
        {
            uint e = order[min(p + 1u, last)];
            uint i = e & 0x7ffu;
            r_entry = e;
            r_raw = base[i * stride];
            r_prod = prod_words[i * 4u];
            r_w = (((e >> sign_bit) & has_sign) != 0u ? wneg : wpos)[(pair0 + i) & pair_mask];
        }
        uint key = p < hi_pos ? (e_cur >> 11) & 0x1ffffu : 0xfffffffeu;
        if (key != run_key) {
            if (run_key != 0xffffffffu) {
                uint flat[6];
                stage1_grouped_flatten(acc, flat);
                uint pair[6];
                for (uint k = 0u; k < 6u; k++) {
                    pair[k] = simd_shuffle_down(flat[k], 1u);
                }
                bool lead2 = lane >= 4u && (lane & 1u) == 0u;
                {
                    ulong s = 0ul;
                    for (uint k = 0u; k < 6u; k++) {
                        s = (ulong)flat[k] + (lead2 ? (ulong)pair[k] : 0ul) + (s >> 32);
                        flat[k] = (uint)s;
                    }
                }
                for (uint k = 0u; k < 6u; k++) {
                    pair[k] = simd_shuffle_down(flat[k], 2u);
                }
                bool lead4 = lane == 24u || lane == 28u;
                {
                    ulong s = 0ul;
                    for (uint k = 0u; k < 6u; k++) {
                        s = (ulong)flat[k] + (lead4 ? (ulong)pair[k] : 0ul) + (s >> 32);
                        flat[k] = (uint)s;
                    }
                }
                uint4 x = stage1_grouped_fold(flat);
                uint col = lane < 4u ? lane : (lane < 28u ? 2u + lane / 2u : 15u);
                bool lead = lane < 4u || (lead2 && (lane < 26u || lane == 28u));
                if (lead) {
                    xs[sg][col] = x;
                }
                if (lane == 0u) {
                    ulong t0 = (ulong)x.z * (ulong)SOLINAS_OFFSET;
                    ulong t1 = (ulong)x.w * (ulong)SOLINAS_OFFSET + (t0 >> 32);
                    ulong c2 = (ulong)x.x + (t1 >> 32);
                    ulong c3 = (ulong)x.y + (c2 >> 32);
                    uint sh[6] = { (uint)t0, (uint)t1, (uint)c2, (uint)c3, (uint)(c3 >> 32), 0u };
                    xs[sg][16] = stage1_grouped_fold(sh);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                stage1_grouped_node_term(lane, run_key, xs[sg], t);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 0u; k < 5u; k++) {
                    acc[k] = 0ul;
                }
            }
            run_key = key;
        }
        if (p == hi_pos) {
            break;
        }
        uint v = half_hi ? (uint)(raw >> 32) : (uint)raw;
        v = is_prod ? pr : v;
        if (lane < 2u) {
            uint lo32 = (uint)raw;
            uint hi32 = (uint)(raw >> 32);
            v = lane == 0u ? 1u : (hi32 >= lo32 ? hi32 - lo32 : lo32 - hi32);
        }
        ulong p0 = (ulong)v * (ulong)w.x;
        ulong p1 = (ulong)v * (ulong)w.y;
        ulong p2 = (ulong)v * (ulong)w.z;
        ulong p3 = (ulong)v * (ulong)w.w;
        acc[0] += p0 & 0xfffffffful;
        acc[1] += (p0 >> 32) + (p1 & 0xfffffffful);
        acc[2] += (p1 >> 32) + (p2 & 0xfffffffful);
        acc[3] += (p2 >> 32) + (p3 & 0xfffffffful);
        acc[4] += p3 >> 32;
    }

    if (lane < 18u) {
        totals[sg][lane] = stage1_grouped_signed_to_field(t, 8u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < 9u) {
        SolinasFp128 first = solinas_zero();
        SolinasFp128 second = solinas_zero();
        for (uint k = 0u; k < SG; k++) {
            first = solinas_add(first, totals[k][lane]);
            second = solinas_add(second, totals[k][9u + lane]);
        }
        SolinasFp128 node_sum = solinas_add(
            solinas_mul_wide(factors[0], first), solinas_mul_wide(factors[1], second));
        SolinasFp128 outer = e_out[tg_first / params.pairs_per_block];
        partials[(ulong)tg * SPARTAN_OUTER_NODES + lane] = solinas_mul_wide(outer, node_sum);
    }
}
