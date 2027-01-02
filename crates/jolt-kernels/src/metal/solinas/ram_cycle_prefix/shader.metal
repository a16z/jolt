constant bool RAM_CYCLE_ROUND_ZERO [[function_constant(50)]];

struct RamCyclePrefixParams {
    SolinasFp128 one_plus_gamma;
    SolinasFp128 gamma_cubed;
    uint round;
    uint block_bits;
    uint in_bits;
    uint blocks;
    uint sub_bits;
    uint tile_count;
};

struct RamCycleTileMeta {
    uint base;
    uint max_len;
};

struct RamCyclePrefixSums {
    SolinasFp128 fields[2];
    uint invalid;
};

struct RamCyclePrefixFinalizeCounts {
    uint inc_count;
    uint val_count;
    uint ro_val_count;
    uint _pad;
};

struct RamCycleSecondFinalizeCounts {
    uint rw_count;
    uint ro_count;
    uint split_count;
    uint _pad;
};

struct RamCycleSecondParams {
    uint round;
    uint in_bits;
    uint tiles;
    uint stride_bits;
};

struct RamCycleSecondSums {
    SolinasFp128 fields[3];
    uint invalid;
};

struct RamCycleSplitSegInfo {
    ulong prev;
    ulong next;
    uint block_hi;
    uint _pad;
};

struct RamCycleSplitCellMeta {
    ulong prev_val;
    uint cell_id;
    uint seg_start;
    uint seg_count;
    uint _pad;
};

struct RamValPair {
    uint cur_pair;
    bool has_even;
    bool has_odd;
    ulong prev_even;
    ulong next_even;
    ulong prev_odd;
    SolinasFp128 ra_even;
    SolinasFp128 ra_odd;
    SolinasFp128 step_even;
    SolinasFp128 step_odd;
};

SOLINAS_INLINE RamValPair ram_val_pair_zero() {
    RamValPair p;
    p.cur_pair = 0xffffffffu;
    p.has_even = false;
    p.has_odd = false;
    p.prev_even = 0ul;
    p.next_even = 0ul;
    p.prev_odd = 0ul;
    p.ra_even = solinas_zero();
    p.ra_odd = solinas_zero();
    p.step_even = solinas_zero();
    p.step_odd = solinas_zero();
    return p;
}

SOLINAS_INLINE bool ram_cycle_is_one(SolinasFp128 value) {
    return value.limb[0] == 1u && (value.limb[1] | value.limb[2] | value.limb[3]) == 0u;
}

SOLINAS_INLINE SolinasFp128 ram_cycle_prefix_from_u64(ulong value) {
    SolinasFp128 result = solinas_zero();
    result.limb[0] = (uint)value;
    result.limb[1] = (uint)(value >> 32);
    return result;
}

SOLINAS_INLINE SolinasFp128 ram_cycle_prefix_scaled_delta(
    SolinasFp128 coefficient,
    ulong pre,
    ulong post)
{
    bool negative = post < pre;
    return solinas_half_width_mul_signed_u64(
        coefficient, negative ? pre - post : post - pre, negative);
}

SOLINAS_INLINE SolinasFp128 ram_cycle_prefix_pair_weight(
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    uint in_bits,
    uint pair_bits,
    bool shared_outer,
    uint block,
    uint pair)
{
    uint global_pair = (block << pair_bits) | pair;
    SolinasFp128 inner = e_in[global_pair & ((1u << in_bits) - 1u)];
    return shared_outer ? inner : solinas_mul_wide(e_out[global_pair >> in_bits], inner);
}

SOLINAS_INLINE SolinasFp128 ram_cycle_second_pair_weight(
    device const SolinasFp128* e_in,
    device const SolinasFp128* e_out,
    uint in_bits,
    uint in_mask,
    uint pair)
{
    return in_bits == 0u
        ? e_out[pair]
        : solinas_mul_wide(e_out[pair >> in_bits], e_in[pair & in_mask]);
}

SOLINAS_INLINE void ram_cycle_second_scale_in0(
    uint in_bits,
    device const SolinasFp128* e_in,
    thread SolinasFp128& a,
    thread SolinasFp128& b,
    thread SolinasFp128& c)
{
    if (in_bits == 0u) {
        SolinasFp128 in0 = e_in[0];
        if (!ram_cycle_is_one(in0)) {
            a = solinas_mul_wide(in0, a);
            b = solinas_mul_wide(in0, b);
            c = solinas_mul_wide(in0, c);
        }
    }
}

SOLINAS_INLINE void ram_cycle_close_value_pair(
    SolinasFp128 weight,
    thread RamValPair& p,
    thread SolinasFp128& val_zero,
    thread SolinasFp128& val_lead,
    thread SolinasFp128& addr_zero)
{
    SolinasFp128 v0 = p.has_even
        ? solinas_add(ram_cycle_prefix_from_u64(p.prev_even), p.step_even)
        : ram_cycle_prefix_from_u64(p.prev_odd);
    SolinasFp128 v1 = p.has_odd
        ? solinas_add(ram_cycle_prefix_from_u64(p.prev_odd), p.step_odd)
        : ram_cycle_prefix_from_u64(p.next_even);
    SolinasFp128 we = solinas_mul_wide(weight, p.ra_even);
    SolinasFp128 wo = solinas_mul_wide(weight, p.ra_odd);
    addr_zero = solinas_add(addr_zero, we);
    val_zero = solinas_add(val_zero, solinas_mul_wide(we, v0));
    val_lead = solinas_add(val_lead, solinas_mul_wide(solinas_sub(wo, we), solinas_sub(v1, v0)));
    p = ram_val_pair_zero();
}

SOLINAS_INLINE void ram_cycle_simd_store_2(
    SolinasFp128 a,
    SolinasFp128 b,
    uint lane,
    uint tile_id,
    device SolinasFp128* partials)
{
    a = solinas_simd_sum_32(a);
    b = solinas_simd_sum_32(b);
    if (lane == 0u) {
        partials[2u * tile_id] = a;
        partials[2u * tile_id + 1u] = b;
    }
}

SOLINAS_INLINE void ram_cycle_simd_store_3(
    SolinasFp128 a,
    SolinasFp128 b,
    SolinasFp128 c,
    uint lane,
    uint tile_id,
    device SolinasFp128* partials)
{
    a = solinas_simd_sum_32(a);
    b = solinas_simd_sum_32(b);
    c = solinas_simd_sum_32(c);
    if (lane == 0u) {
        partials[3u * tile_id] = a;
        partials[3u * tile_id + 1u] = b;
        partials[3u * tile_id + 2u] = c;
    }
}

template <uint N>
SOLINAS_INLINE void ram_cycle_finalize_reduce(
    thread SolinasSum160* acc,
    uint invalid,
    uint thread_index,
    uint simd_group,
    uint lane,
    threadgroup SolinasFp128* group_parts,
    threadgroup uint* invalid_parts,
    thread SolinasFp128* out_fields,
    thread uint& out_invalid)
{
    constexpr uint simd_groups = 8u;
    SolinasFp128 reduced[N];
    for (uint c = 0u; c < N; c++) {
        reduced[c] = solinas_simd_sum_32(solinas_reduce_sum160(acc[c]));
    }
    uint group_invalid = simd_min(invalid);
    if (lane == 0u) {
        for (uint c = 0u; c < N; c++) {
            group_parts[c * simd_groups + simd_group] = reduced[c];
        }
        invalid_parts[simd_group] = group_invalid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index == 0u) {
        for (uint group = 1u; group < simd_groups; group++) {
            for (uint c = 0u; c < N; c++) {
                reduced[c] = solinas_add(reduced[c], group_parts[c * simd_groups + group]);
            }
            group_invalid = min(group_invalid, invalid_parts[group]);
        }
        for (uint c = 0u; c < N; c++) {
            out_fields[c] = reduced[c];
        }
        out_invalid = group_invalid;
    }
}

template <uint N>
SOLINAS_INLINE void ram_cycle_finalize_accum(
    device const SolinasFp128* partials,
    uint count,
    uint index_base,
    uint thread_index,
    thread SolinasSum160* acc,
    thread uint& invalid)
{
    for (uint item = thread_index; item < count; item += 256u) {
        uint index = N * item;
        for (uint c = 0u; c < N; c++) {
            SolinasFp128 v = partials[index + c];
            if (solinas_add_offset(v).carry != 0u) {
                invalid = min(invalid, index_base + index + c);
            }
            solinas_sum160_add(acc[c], v);
        }
    }
}

// `row_flags`: low 15 bits = row; bits 15, 16, 17, 18 = mapped, protected, post != pre, post < pre.
kernel void solinas_ram_cycle_prefix_inc_message(
    device const uint* row_flags [[buffer(0)]],
    device const ulong* deltas [[buffer(1)]],
    device const RamCycleTileMeta* tiles [[buffer(2)]],
    device const uint* lane_lens [[buffer(3)]],
    device const uint* lane_blocks [[buffer(4)]],
    device const SolinasFp128* tables [[buffer(5)]],
    device const SolinasFp128* e_in [[buffer(6)]],
    device const SolinasFp128* e_out [[buffer(7)]],
    device SolinasFp128* partials [[buffer(8)]],
    constant RamCyclePrefixParams& params [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint block = lane_blocks[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint stride = 1u << params.block_bits;
    uint pair_shift = params.round + 1u;
    uint pair_bits = params.block_bits - pair_shift;
    bool shared_outer = params.in_bits >= pair_bits;
    uint low_mask = (1u << params.round) - 1u;
    device const SolinasFp128* eq_t = tables;
    device const SolinasFp128* unprot_t = tables + 2u * stride;
    device const SolinasFp128* prot_t = tables + 3u * stride;
    SolinasFp128 unprot0 = RAM_CYCLE_ROUND_ZERO ? unprot_t[0] : solinas_zero();
    SolinasFp128 prot0 = RAM_CYCLE_ROUND_ZERO ? prot_t[0] : solinas_zero();

    SolinasFp128 q_zero = solinas_zero(), q_lead = solinas_zero();
    uint cur_pair = 0xffffffffu;
    SolinasFp128 inc_even = solinas_zero(), inc_odd = solinas_zero();
    SolinasFp128 sc_even = solinas_zero(), sc_odd = solinas_zero();

    for (uint s = 0u; s <= tm.max_len; s++) {
        bool live = s < len;
        uint idx = tm.base + (s << 5u) + lane;
        uint fl = live ? row_flags[idx] : 0u;
        uint row = fl & 0x7fffu;
        uint pair = row >> pair_shift;
        if (cur_pair != 0xffffffffu && (!live || pair != cur_pair)) {
            SolinasFp128 w = ram_cycle_prefix_pair_weight(
                e_in, e_out, params.in_bits, pair_bits, shared_outer, block, cur_pair);
            q_zero = solinas_add(q_zero, solinas_mul_wide(w, solinas_mul_wide(inc_even, sc_even)));
            q_lead = solinas_add(
                q_lead,
                solinas_mul_wide(w, solinas_mul_wide(solinas_sub(inc_odd, inc_even), solinas_sub(sc_odd, sc_even))));
            cur_pair = 0xffffffffu;
            inc_even = solinas_zero(); inc_odd = solinas_zero();
            sc_even = solinas_zero(); sc_odd = solinas_zero();
        }
        if (!live) {
            continue;
        }
        cur_pair = pair;
        bool is_odd = ((row >> params.round) & 1u) != 0u;
        uint low = RAM_CYCLE_ROUND_ZERO ? 0u : (row & low_mask);
        if ((fl & (1u << 17u)) != 0u) {
            ulong mag = deltas[idx];
            bool neg = (fl & (1u << 18u)) != 0u;
            SolinasFp128 inc = RAM_CYCLE_ROUND_ZERO
                ? (neg ? solinas_sub(solinas_zero(), ram_cycle_prefix_from_u64(mag))
                       : ram_cycle_prefix_from_u64(mag))
                : solinas_half_width_mul_signed_u64(eq_t[low], mag, neg);
            if (is_odd) { inc_odd = solinas_add(inc_odd, inc); }
            else { inc_even = solinas_add(inc_even, inc); }
        }
        if ((fl & (1u << 15u)) != 0u) {
            bool is_prot = (fl & (1u << 16u)) != 0u;
            SolinasFp128 sc = RAM_CYCLE_ROUND_ZERO
                ? (is_prot ? prot0 : unprot0)
                : (is_prot ? prot_t[low] : unprot_t[low]);
            if (is_odd) { sc_odd = solinas_add(sc_odd, sc); }
            else { sc_even = solinas_add(sc_even, sc); }
        }
    }
    if (shared_outer && len > 0u) {
        SolinasFp128 outer = e_out[(block << pair_bits) >> params.in_bits];
        q_zero = solinas_mul_wide(outer, q_zero);
        q_lead = solinas_mul_wide(outer, q_lead);
    }
    ram_cycle_simd_store_2(q_zero, q_lead, lane, tile_id, partials);
}

kernel void solinas_ram_cycle_prefix_inc_subsums(
    device const uint* row_flags [[buffer(0)]],
    device const ulong* deltas [[buffer(1)]],
    device const RamCycleTileMeta* tiles [[buffer(2)]],
    device const uint* lane_lens [[buffer(3)]],
    device const uint* lane_sub_ids [[buffer(4)]],
    device const SolinasFp128* tables [[buffer(5)]],
    device SolinasFp128* sub_sums [[buffer(6)]],
    constant RamCyclePrefixParams& params [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint sub_id = lane_sub_ids[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint stride = 1u << params.block_bits;
    uint low_mask = (params.round == params.block_bits) ? (stride - 1u) : ((1u << params.round) - 1u);
    device const SolinasFp128* eq_t = tables;
    device const SolinasFp128* unprot_t = tables + 2u * stride;
    device const SolinasFp128* prot_t = tables + 3u * stride;

    SolinasFp128 inc_sum = solinas_zero(), sc_sum = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint fl = row_flags[idx];
        uint low = (fl & 0x7fffu) & low_mask;
        if ((fl & (1u << 17u)) != 0u) {
            inc_sum = solinas_add(
                inc_sum,
                solinas_half_width_mul_signed_u64(eq_t[low], deltas[idx], (fl & (1u << 18u)) != 0u));
        }
        if ((fl & (1u << 15u)) != 0u) {
            sc_sum = solinas_add(sc_sum, ((fl & (1u << 16u)) != 0u) ? prot_t[low] : unprot_t[low]);
        }
    }
    if (sub_id != 0xffffffffu) {
        sub_sums[2u * sub_id] = inc_sum;
        sub_sums[2u * sub_id + 1u] = sc_sum;
    }
}

kernel void solinas_ram_cycle_prefix_inc_combine(
    device const SolinasFp128* sub_sums [[buffer(0)]],
    device const SolinasFp128* e_in [[buffer(1)]],
    device const SolinasFp128* e_out [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    constant RamCyclePrefixParams& params [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint warp_id = tgid * sgs_per_tg + sg_id;
    if (warp_id >= params.tile_count) {
        return;
    }
    uint block = (warp_id << 5u) | lane;
    SolinasFp128 q_zero = solinas_zero(), q_lead = solinas_zero();
    if (block < params.blocks) {
        uint subs = 1u << params.sub_bits;
        uint pair_bits = params.block_bits - params.round - 1u;
        uint pairs_in_block = 1u << pair_bits;
        uint subs_per_half = subs >> (pair_bits + 1u);
        uint base = block * subs;
        for (uint p = 0u; p < pairs_in_block; p++) {
            SolinasFp128 ie = solinas_zero(), io = solinas_zero();
            SolinasFp128 se = solinas_zero(), so = solinas_zero();
            uint eb = base + (2u * p) * subs_per_half;
            uint ob = eb + subs_per_half;
            for (uint k = 0u; k < subs_per_half; k++) {
                ie = solinas_add(ie, sub_sums[2u * (eb + k)]);
                se = solinas_add(se, sub_sums[2u * (eb + k) + 1u]);
                io = solinas_add(io, sub_sums[2u * (ob + k)]);
                so = solinas_add(so, sub_sums[2u * (ob + k) + 1u]);
            }
            SolinasFp128 w = ram_cycle_prefix_pair_weight(
                e_in, e_out, params.in_bits, pair_bits, false, block, p);
            q_zero = solinas_add(q_zero, solinas_mul_wide(w, solinas_mul_wide(ie, se)));
            q_lead = solinas_add(
                q_lead, solinas_mul_wide(w, solinas_mul_wide(solinas_sub(io, ie), solinas_sub(so, se))));
        }
    }
    ram_cycle_simd_store_2(q_zero, q_lead, lane, warp_id, partials);
}

kernel void solinas_ram_cycle_prefix_inc_handoff_combine(
    device const SolinasFp128* sub_sums [[buffer(0)]],
    device SolinasFp128* increments [[buffer(1)]],
    constant RamCyclePrefixParams& params [[buffer(2)]],
    uint block [[thread_position_in_grid]])
{
    if (block >= params.blocks) {
        return;
    }
    uint subs = 1u << params.sub_bits;
    uint base = block * subs;
    SolinasFp128 inc = solinas_zero(), sc = solinas_zero();
    for (uint k = 0u; k < subs; k++) {
        inc = solinas_add(inc, sub_sums[2u * (base + k)]);
        sc = solinas_add(sc, sub_sums[2u * (base + k) + 1u]);
    }
    increments[2u * block] = inc;
    increments[2u * block + 1u] = sc;
}

// `val_keys`: low 15 bits = row, bit 15 = first in column, bit 16 = post != pre.
kernel void solinas_ram_cycle_prefix_val_message(
    device const uint* val_keys [[buffer(0)]],
    device const ulong* val_pre [[buffer(1)]],
    device const ulong* val_post [[buffer(2)]],
    device const RamCycleTileMeta* tiles [[buffer(3)]],
    device const uint* lane_lens [[buffer(4)]],
    device const uint* lane_blocks [[buffer(5)]],
    device const SolinasFp128* tables [[buffer(6)]],
    device const SolinasFp128* e_in [[buffer(7)]],
    device const SolinasFp128* e_out [[buffer(8)]],
    device SolinasFp128* partials [[buffer(9)]],
    constant RamCyclePrefixParams& params [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint block = lane_blocks[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint stride = 1u << params.block_bits;
    uint pair_shift = params.round + 1u;
    uint pair_bits = params.block_bits - pair_shift;
    bool shared_outer = params.in_bits >= pair_bits;
    uint low_mask = (1u << params.round) - 1u;
    device const SolinasFp128* eq_t = tables;
    device const SolinasFp128* suf_t = tables + stride;

    SolinasFp128 val_zero = solinas_zero(), val_lead = solinas_zero(), addr_zero = solinas_zero();
    RamValPair p = ram_val_pair_zero();

    for (uint s = 0u; s <= tm.max_len; s++) {
        bool live = s < len;
        uint idx = tm.base + (s << 5u) + lane;
        uint k = live ? val_keys[idx] : 0u;
        uint row = k & 0x7fffu;
        bool new_col = (k & (1u << 15u)) != 0u;
        uint pair = row >> pair_shift;

        if (p.cur_pair != 0xffffffffu && (!live || new_col || pair != p.cur_pair)) {
            if (RAM_CYCLE_ROUND_ZERO) {
                if (p.has_even) {
                    SolinasFp128 w = ram_cycle_prefix_pair_weight(
                        e_in, e_out, params.in_bits, pair_bits, shared_outer, block, p.cur_pair);
                    addr_zero = solinas_add(addr_zero, w);
                    val_zero = solinas_add(val_zero, solinas_half_width_mul_u64(w, p.prev_even));
                    if (!p.has_odd && p.next_even != p.prev_even) {
                        val_lead = solinas_add(
                            val_lead, ram_cycle_prefix_scaled_delta(w, p.next_even, p.prev_even));
                    }
                }
                p = ram_val_pair_zero();
            } else {
                SolinasFp128 w = ram_cycle_prefix_pair_weight(
                    e_in, e_out, params.in_bits, pair_bits, shared_outer, block, p.cur_pair);
                ram_cycle_close_value_pair(w, p, val_zero, val_lead, addr_zero);
            }
        }
        if (!live) {
            continue;
        }
        p.cur_pair = pair;
        bool is_odd = ((row >> params.round) & 1u) != 0u;
        bool is_write = (k & (1u << 16u)) != 0u;
        if (RAM_CYCLE_ROUND_ZERO) {
            if (is_odd) {
                p.has_odd = true;
            } else {
                ulong p0 = val_pre[idx];
                p.prev_even = p0;
                p.next_even = is_write ? val_post[idx] : p0;
                p.has_even = true;
            }
        } else {
            uint low = row & low_mask;
            {
                SolinasFp128 eq = eq_t[low];
                if (is_odd) { p.ra_odd = solinas_add(p.ra_odd, eq); }
                else { p.ra_even = solinas_add(p.ra_even, eq); }
            }
            ulong p0 = val_pre[idx];
            ulong p1 = is_write ? val_post[idx] : p0;
            if (is_odd) {
                if (!p.has_odd) { p.prev_odd = p0; p.has_odd = true; }
            } else {
                if (!p.has_even) { p.prev_even = p0; p.has_even = true; }
                p.next_even = p1;
            }
            if (is_write) {
                SolinasFp128 delta = ram_cycle_prefix_scaled_delta(suf_t[low], p0, p1);
                if (is_odd) { p.step_odd = solinas_add(p.step_odd, delta); }
                else { p.step_even = solinas_add(p.step_even, delta); }
            }
        }
    }

    SolinasFp128 q_zero = solinas_add(
        solinas_mul_wide(params.one_plus_gamma, val_zero),
        solinas_mul_wide(params.gamma_cubed, addr_zero));
    SolinasFp128 q_lead = solinas_mul_wide(params.one_plus_gamma, val_lead);
    if (shared_outer && len > 0u) {
        SolinasFp128 outer = e_out[(block << pair_bits) >> params.in_bits];
        q_zero = solinas_mul_wide(outer, q_zero);
        q_lead = solinas_mul_wide(outer, q_lead);
    }
    ram_cycle_simd_store_2(q_zero, q_lead, lane, tile_id, partials);
}

// `ro_keys`: low 15 bits = row, bit 15 = first in column.
kernel void solinas_ram_cycle_prefix_val_ro_message(
    device const uint* ro_keys [[buffer(0)]],
    device const ulong* ro_pre [[buffer(1)]],
    device const RamCycleTileMeta* tiles [[buffer(2)]],
    device const uint* lane_lens [[buffer(3)]],
    device const uint* lane_blocks [[buffer(4)]],
    device const SolinasFp128* tables [[buffer(5)]],
    device const SolinasFp128* e_in [[buffer(6)]],
    device const SolinasFp128* e_out [[buffer(7)]],
    device SolinasFp128* partials [[buffer(8)]],
    constant RamCyclePrefixParams& params [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint block = lane_blocks[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint pair_shift = params.round + 1u;
    uint pair_bits = params.block_bits - pair_shift;
    bool shared_outer = params.in_bits >= pair_bits;
    uint low_mask = (1u << params.round) - 1u;

    SolinasFp128 val_zero = solinas_zero(), addr_zero = solinas_zero();
    SolinasFp128 grp_addr = solinas_zero(), ra_even = solinas_zero();
    uint cur_pair = 0xffffffffu;
    ulong cur_val = 0ul;
    bool has_col = false, has_even = false;

    for (uint s = 0u; s <= tm.max_len; s++) {
        bool live = s < len;
        uint idx = tm.base + (s << 5u) + lane;
        uint k = live ? ro_keys[idx] : 0u;
        uint row = k & 0x7fffu;
        bool new_col = (k & (1u << 15u)) != 0u;
        uint pair = row >> pair_shift;

        if (has_even && (!live || new_col || pair != cur_pair)) {
            SolinasFp128 w = ram_cycle_prefix_pair_weight(
                e_in, e_out, params.in_bits, pair_bits, shared_outer, block, cur_pair);
            grp_addr = solinas_add(grp_addr, RAM_CYCLE_ROUND_ZERO ? w : solinas_mul_wide(w, ra_even));
            has_even = false;
            ra_even = solinas_zero();
        }
        if (has_col && (!live || new_col)) {
            addr_zero = solinas_add(addr_zero, grp_addr);
            val_zero = solinas_add(val_zero, solinas_half_width_mul_u64(grp_addr, cur_val));
            grp_addr = solinas_zero();
            has_col = false;
        }
        if (!live) {
            continue;
        }
        if (new_col) {
            cur_val = ro_pre[idx];
            has_col = true;
        }
        if (((row >> params.round) & 1u) == 0u) {
            cur_pair = pair;
            has_even = true;
            if (!RAM_CYCLE_ROUND_ZERO) {
                ra_even = solinas_add(ra_even, tables[row & low_mask]);
            }
        }
    }

    SolinasFp128 q_zero = solinas_add(
        solinas_mul_wide(params.one_plus_gamma, val_zero),
        solinas_mul_wide(params.gamma_cubed, addr_zero));
    if (shared_outer && len > 0u) {
        q_zero = solinas_mul_wide(e_out[(block << pair_bits) >> params.in_bits], q_zero);
    }
    q_zero = solinas_simd_sum_32(q_zero);
    if (lane == 0u) {
        partials[2u * tile_id] = q_zero;
        partials[2u * tile_id + 1u] = solinas_zero();
    }
}

kernel void solinas_ram_cycle_prefix_val_handoff(
    device const uint* val_keys [[buffer(0)]],
    device const ulong* val_pre [[buffer(1)]],
    device const ulong* val_post [[buffer(2)]],
    device const RamCycleTileMeta* tiles [[buffer(3)]],
    device const uint* lane_lens [[buffer(4)]],
    device const uint* lane_group_bases [[buffer(5)]],
    device const SolinasFp128* tables [[buffer(6)]],
    device SolinasFp128* group_values [[buffer(7)]],
    constant RamCyclePrefixParams& params [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint group = lane_group_bases[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    device const SolinasFp128* suf_t = tables + (1u << params.block_bits);

    bool active = false;
    SolinasFp128 val = solinas_zero(), ra = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint k = val_keys[idx];
        uint row = k & 0x7fffu;
        if ((k & (1u << 15u)) != 0u) {
            if (active) {
                group_values[2u * group] = val;
                group_values[2u * group + 1u] = ra;
                group += 1u;
            }
            active = true;
            val = ram_cycle_prefix_from_u64(val_pre[idx]);
            ra = solinas_zero();
        }
        if ((k & (1u << 16u)) != 0u) {
            val = solinas_add(val, ram_cycle_prefix_scaled_delta(suf_t[row], val_pre[idx], val_post[idx]));
        }
        ra = solinas_add(ra, tables[row]);
    }
    if (active) {
        group_values[2u * group] = val;
        group_values[2u * group + 1u] = ra;
    }
}

kernel void solinas_ram_cycle_prefix_val_ro_handoff(
    device const uint* ro_keys [[buffer(0)]],
    device const ulong* ro_pre [[buffer(1)]],
    device const RamCycleTileMeta* tiles [[buffer(2)]],
    device const uint* lane_lens [[buffer(3)]],
    device const uint* lane_group_bases [[buffer(4)]],
    device const SolinasFp128* tables [[buffer(5)]],
    device SolinasFp128* group_values [[buffer(6)]],
    constant RamCyclePrefixParams& params [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tile_count) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint group = lane_group_bases[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];

    bool active = false;
    ulong cur_val = 0ul;
    SolinasFp128 ra = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint k = ro_keys[idx];
        if ((k & (1u << 15u)) != 0u) {
            if (active) {
                group_values[2u * group] = ram_cycle_prefix_from_u64(cur_val);
                group_values[2u * group + 1u] = ra;
                group += 1u;
            }
            active = true;
            cur_val = ro_pre[idx];
            ra = solinas_zero();
        }
        ra = solinas_add(ra, tables[k & 0x7fffu]);
    }
    if (active) {
        group_values[2u * group] = ram_cycle_prefix_from_u64(cur_val);
        group_values[2u * group + 1u] = ra;
    }
}

kernel void solinas_ram_cycle_prefix_finalize(
    device const SolinasFp128* inc_partials [[buffer(0)]],
    device const SolinasFp128* val_partials [[buffer(1)]],
    device const SolinasFp128* ro_val_partials [[buffer(2)]],
    device RamCyclePrefixSums* result [[buffer(3)]],
    constant RamCyclePrefixFinalizeCounts& counts [[buffer(4)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup SolinasFp128 group_parts[2 * 8];
    threadgroup uint invalid_parts[8];
    SolinasSum160 acc[2] = { solinas_sum160_zero(), solinas_sum160_zero() };
    uint invalid = 0xffffffffu;
    uint val_base = 2u * counts.inc_count;
    ram_cycle_finalize_accum<2u>(inc_partials, counts.inc_count, 0u, thread_index, acc, invalid);
    ram_cycle_finalize_accum<2u>(val_partials, counts.val_count, val_base, thread_index, acc, invalid);
    ram_cycle_finalize_accum<2u>(
        ro_val_partials, counts.ro_val_count, val_base + 2u * counts.val_count, thread_index, acc, invalid);
    SolinasFp128 fields[2];
    uint out_invalid = 0xffffffffu;
    ram_cycle_finalize_reduce<2u>(
        acc, invalid, thread_index, simd_group, lane, group_parts, invalid_parts, fields, out_invalid);
    if (thread_index == 0u) {
        *result = RamCyclePrefixSums{ { fields[0], fields[1] }, out_invalid };
    }
}

kernel void solinas_ram_cycle_prefix_validate_handoff(
    device const SolinasFp128* groups [[buffer(0)]],
    device const SolinasFp128* increments [[buffer(1)]],
    device atomic_uint* invalid [[buffer(2)]],
    constant uint& group_fields [[buffer(3)]],
    uint index [[thread_position_in_grid]])
{
    SolinasFp128 value = index < group_fields ? groups[index] : increments[index - group_fields];
    if (solinas_add_offset(value).carry != 0u) {
        atomic_fetch_min_explicit(invalid, index, memory_order_relaxed);
    }
}

kernel void solinas_ram_cycle_second_load(
    device const SolinasFp128* groups [[buffer(0)]],
    device const uint* source [[buffer(1)]],
    device const ulong* pre [[buffer(2)]],
    device SolinasFp128* val_diffs [[buffer(3)]],
    device SolinasFp128* ras [[buffer(4)]],
    constant uint& total_slots [[buffer(5)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= total_slots) {
        return;
    }
    uint src = source[slot];
    if (src == 0xffffffffu) {
        return;
    }
    val_diffs[slot] = solinas_sub(groups[2u * src], ram_cycle_prefix_from_u64(pre[slot]));
    ras[slot] = groups[2u * src + 1u];
}

kernel void solinas_ram_cycle_second_ro_load(
    device const SolinasFp128* groups [[buffer(0)]],
    device const uint* ro_source [[buffer(1)]],
    device SolinasFp128* ro_ras [[buffer(2)]],
    constant uint& total_slots [[buffer(3)]],
    uint slot [[thread_position_in_grid]])
{
    if (slot >= total_slots) {
        return;
    }
    uint src = ro_source[slot];
    if (src != 0xffffffffu) {
        ro_ras[slot] = groups[2u * src + 1u];
    }
}

// `keys`: low 30 bits = block, bit 30 = first in column, bit 31 = post != pre.
kernel void solinas_ram_cycle_second_message(
    device const uint* keys [[buffer(0)]],
    device const ulong* pre [[buffer(1)]],
    device const ulong* post [[buffer(2)]],
    device const SolinasFp128* val_diffs [[buffer(3)]],
    device const SolinasFp128* ras [[buffer(4)]],
    device const RamCycleTileMeta* tiles [[buffer(5)]],
    device const uint* lane_lens [[buffer(6)]],
    device const SolinasFp128* tables [[buffer(7)]],
    device const SolinasFp128* e_in [[buffer(8)]],
    device const SolinasFp128* e_out [[buffer(9)]],
    device SolinasFp128* partials [[buffer(10)]],
    constant RamCycleSecondParams& params [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tiles) {
        return;
    }
    uint len = lane_lens[(tile_id << 5u) | lane];
    RamCycleTileMeta tm = tiles[tile_id];
    uint stride = 1u << params.stride_bits;
    uint pair_shift = params.round + 1u;
    uint low_mask = (1u << params.round) - 1u;
    uint in_mask = (1u << params.in_bits) - 1u;
    device const SolinasFp128* suf_t = tables + stride;

    SolinasFp128 val_zero = solinas_zero(), val_lead = solinas_zero(), addr_zero = solinas_zero();
    RamValPair p = ram_val_pair_zero();

    for (uint s = 0u; s <= tm.max_len; s++) {
        bool live = s < len;
        uint idx = tm.base + (s << 5u) + lane;
        uint k = live ? keys[idx] : 0u;
        uint block = k & 0x3fffffffu;
        bool new_col = (k & (1u << 30u)) != 0u;
        uint pair = block >> pair_shift;

        if (p.cur_pair != 0xffffffffu && (!live || new_col || pair != p.cur_pair)) {
            SolinasFp128 w = ram_cycle_second_pair_weight(
                e_in, e_out, params.in_bits, in_mask, p.cur_pair);
            ram_cycle_close_value_pair(w, p, val_zero, val_lead, addr_zero);
        }
        if (!live) {
            continue;
        }
        p.cur_pair = pair;
        bool is_odd = ((block >> params.round) & 1u) != 0u;
        bool is_write = (k & (1u << 31u)) != 0u;
        uint low = block & low_mask;
        SolinasFp128 eq = RAM_CYCLE_ROUND_ZERO ? solinas_zero() : tables[low];
        {
            SolinasFp128 ra = ras[idx];
            if (!RAM_CYCLE_ROUND_ZERO) {
                ra = solinas_mul_wide(eq, ra);
            }
            if (is_odd) { p.ra_odd = solinas_add(p.ra_odd, ra); }
            else { p.ra_even = solinas_add(p.ra_even, ra); }
        }
        {
            SolinasFp128 st = val_diffs[idx];
            if (!RAM_CYCLE_ROUND_ZERO) {
                st = solinas_mul_wide(eq, st);
            }
            ulong p0 = pre[idx];
            ulong p1 = is_write ? post[idx] : p0;
            if (!RAM_CYCLE_ROUND_ZERO && is_write) {
                st = solinas_add(st, ram_cycle_prefix_scaled_delta(suf_t[low], p0, p1));
            }
            if (is_odd) {
                if (!p.has_odd) { p.prev_odd = p0; p.has_odd = true; }
                p.step_odd = solinas_add(p.step_odd, st);
            } else {
                if (!p.has_even) { p.prev_even = p0; p.has_even = true; }
                p.next_even = p1;
                p.step_even = solinas_add(p.step_even, st);
            }
        }
    }

    ram_cycle_second_scale_in0(params.in_bits, e_in, val_zero, val_lead, addr_zero);
    ram_cycle_simd_store_3(val_zero, val_lead, addr_zero, lane, tile_id, partials);
}

// `ro_keys`: low 30 bits = block, bit 30 = first in column.
kernel void solinas_ram_cycle_second_ro_message(
    device const uint* ro_keys [[buffer(0)]],
    device const ulong* ro_pre [[buffer(1)]],
    device const SolinasFp128* ro_ras [[buffer(2)]],
    device const RamCycleTileMeta* tiles [[buffer(3)]],
    device const uint* lane_lens [[buffer(4)]],
    device const SolinasFp128* tables [[buffer(5)]],
    device const SolinasFp128* e_in [[buffer(6)]],
    device const SolinasFp128* e_out [[buffer(7)]],
    device SolinasFp128* partials [[buffer(8)]],
    constant RamCycleSecondParams& params [[buffer(9)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tiles) {
        return;
    }
    uint len = lane_lens[(tile_id << 5u) | lane];
    RamCycleTileMeta tm = tiles[tile_id];
    uint pair_shift = params.round + 1u;
    uint low_mask = (1u << params.round) - 1u;
    uint in_mask = (1u << params.in_bits) - 1u;

    SolinasFp128 val_zero = solinas_zero(), addr_zero = solinas_zero();
    SolinasFp128 grp_addr = solinas_zero(), ra_even = solinas_zero();
    uint cur_pair = 0xffffffffu;
    ulong cur_val = 0ul;
    bool has_col = false, has_even = false;

    for (uint s = 0u; s <= tm.max_len; s++) {
        bool live = s < len;
        uint idx = tm.base + (s << 5u) + lane;
        uint k = live ? ro_keys[idx] : 0u;
        uint block = k & 0x3fffffffu;
        bool new_col = (k & (1u << 30u)) != 0u;
        uint pair = block >> pair_shift;

        if (has_even && (!live || new_col || pair != cur_pair)) {
            SolinasFp128 w = ram_cycle_second_pair_weight(
                e_in, e_out, params.in_bits, in_mask, cur_pair);
            grp_addr = solinas_add(grp_addr, solinas_mul_wide(w, ra_even));
            has_even = false;
            ra_even = solinas_zero();
        }
        if (has_col && (!live || new_col)) {
            addr_zero = solinas_add(addr_zero, grp_addr);
            val_zero = solinas_add(val_zero, solinas_half_width_mul_u64(grp_addr, cur_val));
            grp_addr = solinas_zero();
            has_col = false;
        }
        if (!live) {
            continue;
        }
        if (new_col) {
            cur_val = ro_pre[idx];
            has_col = true;
        }
        if (((block >> params.round) & 1u) == 0u) {
            cur_pair = pair;
            has_even = true;
            SolinasFp128 rv = ro_ras[idx];
            ra_even = solinas_add(
                ra_even, RAM_CYCLE_ROUND_ZERO ? rv : solinas_mul_wide(tables[block & low_mask], rv));
        }
    }

    SolinasFp128 unused_lead = solinas_zero();
    ram_cycle_second_scale_in0(params.in_bits, e_in, val_zero, unused_lead, addr_zero);
    val_zero = solinas_simd_sum_32(val_zero);
    addr_zero = solinas_simd_sum_32(addr_zero);
    if (lane == 0u) {
        partials[3u * tile_id] = val_zero;
        partials[3u * tile_id + 1u] = solinas_zero();
        partials[3u * tile_id + 2u] = addr_zero;
    }
}

kernel void solinas_ram_cycle_second_finalize(
    device const SolinasFp128* rw_partials [[buffer(0)]],
    device const SolinasFp128* ro_partials [[buffer(1)]],
    device const SolinasFp128* split_partials [[buffer(2)]],
    device RamCycleSecondSums* result [[buffer(3)]],
    constant RamCycleSecondFinalizeCounts& counts [[buffer(4)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup SolinasFp128 group_parts[3 * 8];
    threadgroup uint invalid_parts[8];
    SolinasSum160 acc[3] = { solinas_sum160_zero(), solinas_sum160_zero(), solinas_sum160_zero() };
    uint invalid = 0xffffffffu;
    uint ro_base = 3u * counts.rw_count;
    ram_cycle_finalize_accum<3u>(rw_partials, counts.rw_count, 0u, thread_index, acc, invalid);
    ram_cycle_finalize_accum<3u>(ro_partials, counts.ro_count, ro_base, thread_index, acc, invalid);
    ram_cycle_finalize_accum<3u>(
        split_partials, counts.split_count, ro_base + 3u * counts.ro_count, thread_index, acc, invalid);
    SolinasFp128 fields[3];
    uint out_invalid = 0xffffffffu;
    ram_cycle_finalize_reduce<3u>(
        acc, invalid, thread_index, simd_group, lane, group_parts, invalid_parts, fields, out_invalid);
    if (thread_index == 0u) {
        *result = RamCycleSecondSums{ { fields[0], fields[1], fields[2] }, out_invalid };
    }
}

kernel void solinas_ram_cycle_second_handoff(
    device const uint* keys [[buffer(0)]],
    device const ulong* pre [[buffer(1)]],
    device const ulong* post [[buffer(2)]],
    device const SolinasFp128* val_diffs [[buffer(3)]],
    device const SolinasFp128* ras [[buffer(4)]],
    device const RamCycleTileMeta* tiles [[buffer(5)]],
    device const uint* lane_lens [[buffer(6)]],
    device const uint* lane_cell_bases [[buffer(7)]],
    device const SolinasFp128* tables [[buffer(8)]],
    device SolinasFp128* cell_values [[buffer(9)]],
    constant RamCycleSecondParams& params [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tiles) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint cell = lane_cell_bases[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint stride = 1u << params.stride_bits;
    uint low_mask = stride - 1u;
    device const SolinasFp128* suf_t = tables + stride;

    bool active = false;
    SolinasFp128 val = solinas_zero(), ra = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint k = keys[idx];
        ulong p0 = pre[idx];
        if ((k & (1u << 30u)) != 0u) {
            if (active) {
                cell_values[2u * cell] = val;
                cell_values[2u * cell + 1u] = ra;
                cell += 1u;
            }
            active = true;
            val = ram_cycle_prefix_from_u64(p0);
            ra = solinas_zero();
        }
        uint low = (k & 0x3fffffffu) & low_mask;
        SolinasFp128 eq = tables[low];
        val = solinas_add(val, solinas_mul_wide(eq, val_diffs[idx]));
        if ((k & (1u << 31u)) != 0u) {
            val = solinas_add(val, ram_cycle_prefix_scaled_delta(suf_t[low], p0, post[idx]));
        }
        ra = solinas_add(ra, solinas_mul_wide(eq, ras[idx]));
    }
    if (active) {
        cell_values[2u * cell] = val;
        cell_values[2u * cell + 1u] = ra;
    }
}

kernel void solinas_ram_cycle_second_ro_handoff(
    device const uint* ro_keys [[buffer(0)]],
    device const ulong* ro_pre [[buffer(1)]],
    device const SolinasFp128* ro_ras [[buffer(2)]],
    device const RamCycleTileMeta* tiles [[buffer(3)]],
    device const uint* lane_lens [[buffer(4)]],
    device const uint* lane_cell_bases [[buffer(5)]],
    device const SolinasFp128* tables [[buffer(6)]],
    device SolinasFp128* cell_values [[buffer(7)]],
    constant RamCycleSecondParams& params [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tiles) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint cell = lane_cell_bases[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint low_mask = (1u << params.stride_bits) - 1u;

    bool active = false;
    ulong cur_val = 0ul;
    SolinasFp128 ra = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint k = ro_keys[idx];
        if ((k & (1u << 30u)) != 0u) {
            if (active) {
                cell_values[2u * cell] = ram_cycle_prefix_from_u64(cur_val);
                cell_values[2u * cell + 1u] = ra;
                cell += 1u;
            }
            active = true;
            cur_val = ro_pre[idx];
            ra = solinas_zero();
        }
        ra = solinas_add(ra, solinas_mul_wide(tables[(k & 0x3fffffffu) & low_mask], ro_ras[idx]));
    }
    if (active) {
        cell_values[2u * cell] = ram_cycle_prefix_from_u64(cur_val);
        cell_values[2u * cell + 1u] = ra;
    }
}

kernel void solinas_ram_cycle_second_split_seg(
    device const uint* keys [[buffer(0)]],
    device const ulong* pre [[buffer(1)]],
    device const ulong* post [[buffer(2)]],
    device const SolinasFp128* val_diffs [[buffer(3)]],
    device const SolinasFp128* ras [[buffer(4)]],
    device const RamCycleTileMeta* tiles [[buffer(5)]],
    device const uint* lane_lens [[buffer(6)]],
    device const uint* lane_seg_ids [[buffer(7)]],
    device const SolinasFp128* tables [[buffer(8)]],
    device SolinasFp128* seg_out [[buffer(9)]],
    constant RamCycleSecondParams& params [[buffer(10)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint tile_id = tgid * sgs_per_tg + sg_id;
    if (tile_id >= params.tiles) {
        return;
    }
    uint lane_idx = (tile_id << 5u) | lane;
    uint len = lane_lens[lane_idx];
    uint seg_id = lane_seg_ids[lane_idx];
    RamCycleTileMeta tm = tiles[tile_id];
    uint low_mask = (1u << params.round) - 1u;
    device const SolinasFp128* suf_t = tables + (1u << params.stride_bits);

    SolinasFp128 ra = solinas_zero(), step = solinas_zero();
    for (uint s = 0u; s < tm.max_len && s < len; s++) {
        uint idx = tm.base + (s << 5u) + lane;
        uint k = keys[idx];
        uint low = (k & 0x3fffffffu) & low_mask;
        SolinasFp128 eq = tables[low];
        ra = solinas_add(ra, solinas_mul_wide(eq, ras[idx]));
        step = solinas_add(step, solinas_mul_wide(eq, val_diffs[idx]));
        if ((k & (1u << 31u)) != 0u) {
            step = solinas_add(step, ram_cycle_prefix_scaled_delta(suf_t[low], pre[idx], post[idx]));
        }
    }
    if (len > 0u) {
        seg_out[2u * seg_id] = ra;
        seg_out[2u * seg_id + 1u] = step;
    }
}

kernel void solinas_ram_cycle_second_split_reduce(
    device const RamCycleSplitCellMeta* split_cells [[buffer(0)]],
    device const RamCycleSplitSegInfo* seg_infos [[buffer(1)]],
    device const SolinasFp128* seg_out [[buffer(2)]],
    device const SolinasFp128* e_in [[buffer(3)]],
    device const SolinasFp128* e_out [[buffer(4)]],
    device SolinasFp128* partials [[buffer(5)]],
    constant RamCycleSecondParams& params [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint sgs_per_tg [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint warp_id = tgid * sgs_per_tg + sg_id;
    uint cell_idx = (warp_id << 5u) | lane;
    uint pair_shift = params.round + 1u;
    uint in_mask = (1u << params.in_bits) - 1u;

    SolinasFp128 val_zero = solinas_zero(), val_lead = solinas_zero(), addr_zero = solinas_zero();
    if (cell_idx < params.tiles) {
        RamCycleSplitCellMeta meta = split_cells[cell_idx];
        RamValPair p = ram_val_pair_zero();
        for (uint i = 0u; i < meta.seg_count; i++) {
            uint seg = meta.seg_start + i;
            RamCycleSplitSegInfo info = seg_infos[seg];
            uint pair = info.block_hi >> pair_shift;
            if (p.cur_pair != 0xffffffffu && pair != p.cur_pair) {
                SolinasFp128 w = ram_cycle_second_pair_weight(
                    e_in, e_out, params.in_bits, in_mask, p.cur_pair);
                ram_cycle_close_value_pair(w, p, val_zero, val_lead, addr_zero);
            }
            p.cur_pair = pair;
            SolinasFp128 ra = seg_out[2u * seg];
            SolinasFp128 st = seg_out[2u * seg + 1u];
            if (((info.block_hi >> params.round) & 1u) != 0u) {
                if (!p.has_odd) { p.prev_odd = info.prev; p.has_odd = true; }
                p.ra_odd = solinas_add(p.ra_odd, ra);
                p.step_odd = solinas_add(p.step_odd, st);
            } else {
                if (!p.has_even) { p.prev_even = info.prev; p.has_even = true; }
                p.next_even = info.next;
                p.ra_even = solinas_add(p.ra_even, ra);
                p.step_even = solinas_add(p.step_even, st);
            }
        }
        if (p.cur_pair != 0xffffffffu) {
            SolinasFp128 w = ram_cycle_second_pair_weight(
                e_in, e_out, params.in_bits, in_mask, p.cur_pair);
            ram_cycle_close_value_pair(w, p, val_zero, val_lead, addr_zero);
        }
        ram_cycle_second_scale_in0(params.in_bits, e_in, val_zero, val_lead, addr_zero);
    }

    val_zero = solinas_simd_sum_32(val_zero);
    val_lead = solinas_simd_sum_32(val_lead);
    addr_zero = solinas_simd_sum_32(addr_zero);
    if (lane == 0u && warp_id < ((params.tiles + 31u) >> 5u)) {
        partials[3u * warp_id] = val_zero;
        partials[3u * warp_id + 1u] = val_lead;
        partials[3u * warp_id + 2u] = addr_zero;
    }
}

kernel void solinas_ram_cycle_second_split_handoff_reduce(
    device const RamCycleSplitCellMeta* split_cells [[buffer(0)]],
    device const SolinasFp128* seg_out [[buffer(1)]],
    device SolinasFp128* cell_values [[buffer(2)]],
    constant uint& cell_count [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= cell_count) {
        return;
    }
    RamCycleSplitCellMeta meta = split_cells[idx];
    SolinasFp128 val = ram_cycle_prefix_from_u64(meta.prev_val), ra = solinas_zero();
    for (uint i = 0u; i < meta.seg_count; i++) {
        uint seg = meta.seg_start + i;
        ra = solinas_add(ra, seg_out[2u * seg]);
        val = solinas_add(val, seg_out[2u * seg + 1u]);
    }
    cell_values[2u * meta.cell_id] = val;
    cell_values[2u * meta.cell_id + 1u] = ra;
}
