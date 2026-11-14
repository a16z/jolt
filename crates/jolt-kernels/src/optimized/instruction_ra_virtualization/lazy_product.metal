struct LazyRaParams {
    uint prefix, pairs, width, columns, chunk_bits, active_virtuals, in_len, need_zero, dense;
};

uint ra_chunk(ulong2 index, uint column, constant LazyRaParams& p) {
    uint shift = (p.columns - 1 - column) * p.chunk_bits;
    ulong limb = shift < 64 ? index.x : index.y;
    return uint(limb >> (shift & 63)) & ((1u << p.chunk_bits) - 1);
}

// A group owns one E_out block, so its weight is applied after reduction.
// With `Paired`, `tables` holds the host's PairedBranchTables: one lookup
// covers two adjacent branches of a column.
template <typename F, bool Paired>
kernel void lazy_ra_product(
    device const ulong4* indices [[buffer(0)]],
    device const F* tables [[buffer(1)]],
    device const F* e_in [[buffer(2)]],
    device const F* e_out [[buffer(3)]],
    device F* partials [[buffer(4)]],
    constant LazyRaParams& p [[buffer(5)]],
    constant ulong4& tail [[buffer(6)]],
    device const F* dense [[buffer(7)]],
    device const F* tails [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 0xFFFFFFFFul, "group sums fit the accumulator");
    threadgroup Acc scratch[5][32];
    Acc sum0 = Acc::zero(), sum1 = Acc::zero(), sum2 = Acc::zero(), sum3 = Acc::zero(), sum4 = Acc::zero();
    uint radix = 1u << p.chunk_bits;
    for (uint inner = local; inner < p.in_len; inner += threads) {
        ulong pair = ulong(group) * p.in_len + inner;
        if (pair >= p.pairs) break;
        F row0 = F::zero(), row1 = F::zero(), row2 = F::zero(), row3 = F::zero(), row4 = F::zero();
        for (uint batch = 0; batch < p.active_virtuals; batch++) {
            // A virtual's four columns share each row's index words, so the
            // rows are loaded once per branch, not once per column.
            F lows[4] = {F::zero(), F::zero(), F::zero(), F::zero()};
            F highs[4] = {F::zero(), F::zero(), F::zero(), F::zero()};
            if (p.dense) {
                #pragma unroll
                for (uint f = 0; f < 4; f++) {
                    uint column = 4 * batch + f;
                    lows[f] = 2 * pair < p.prefix ? dense[2 * pair * p.columns + column] : tails[column];
                    highs[f] = 2 * pair + 1 < p.prefix ? dense[(2 * pair + 1) * p.columns + column] : tails[column];
                }
            } else if constexpr (Paired) {
                // Paired tables exist for four-bit chunks only, so a virtual's
                // four columns are sixteen adjacent bits of one index word.
                uint shift = (p.columns - 4 - 4 * batch) * 4;
                uint word = shift >> 6;
                shift &= 63;
                for (uint branch = 0; branch < p.width; branch += 2) {
                    ulong lo_row = 2 * pair * p.width + branch;
                    ulong hi_row = lo_row + p.width;
                    ulong lo0 = lo_row < p.prefix ? indices[lo_row][word] : tail[word];
                    ulong lo1 = lo_row + 1 < p.prefix ? indices[lo_row + 1][word] : tail[word];
                    ulong hi0 = hi_row < p.prefix ? indices[hi_row][word] : tail[word];
                    ulong hi1 = hi_row + 1 < p.prefix ? indices[hi_row + 1][word] : tail[word];
                    #pragma unroll
                    for (uint f = 0; f < 4; f++) {
                        uint column = 4 * batch + f, bit = shift + (3 - f) * 4;
                        // Pair q of a column: 17 * 17 sums at first * 17 + second.
                        uint base = (column * (p.width / 2) + branch / 2) * 289;
                        lows[f] = lows[f] + tables[base + (uint(lo0 >> bit) & 15u) * 17 + (uint(lo1 >> bit) & 15u)];
                        highs[f] = highs[f] + tables[base + (uint(hi0 >> bit) & 15u) * 17 + (uint(hi1 >> bit) & 15u)];
                    }
                }
            } else {
                for (uint branch = 0; branch < p.width; branch++) {
                    ulong lo_row = 2 * pair * p.width + branch;
                    ulong hi_row = lo_row + p.width;
                    ulong2 lo = lo_row < p.prefix ? indices[lo_row].xy : tail.xy;
                    ulong2 hi = hi_row < p.prefix ? indices[hi_row].xy : tail.xy;
                    #pragma unroll
                    for (uint f = 0; f < 4; f++) {
                        uint column = 4 * batch + f;
                        uint base = (column * p.width + branch) * radix;
                        lows[f] = lows[f] + tables[base + ra_chunk(lo, column, p)];
                        highs[f] = highs[f] + tables[base + ra_chunk(hi, column, p)];
                    }
                }
            }
            F prod0 = F::one(), prod1 = F::one(), prod2 = F::one(), prod3 = F::one(), prod4 = F::one();
            #pragma unroll
            for (uint f = 0; f < 4; f++) {
                F low = lows[f], high = highs[f];
                F delta = high - low;
                F at2 = high + delta, at3 = at2 + delta;
                if (f == 0) {
                    prod0 = high; prod1 = at2; prod2 = at3; prod3 = delta;
                    if (p.need_zero) prod4 = low;
                } else {
                    prod0 = prod0 * high; prod1 = prod1 * at2;
                    prod2 = prod2 * at3; prod3 = prod3 * delta;
                    if (p.need_zero) prod4 = prod4 * low;
                }
            }
            row0 = row0 + prod0; row1 = row1 + prod1; row2 = row2 + prod2; row3 = row3 + prod3;
            if (p.need_zero) row4 = row4 + prod4;
        }
        F weight = e_in[inner];
        sum0.fmadd(weight, row0); sum1.fmadd(weight, row1); sum2.fmadd(weight, row2); sum3.fmadd(weight, row3);
        if (p.need_zero) sum4.fmadd(weight, row4);
    }
    Acc result0 = jolt::threadgroup_merge(sum0, scratch[0], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 0] = e_out[group] * result0.reduce();
    Acc result1 = jolt::threadgroup_merge(sum1, scratch[1], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 1] = e_out[group] * result1.reduce();
    Acc result2 = jolt::threadgroup_merge(sum2, scratch[2], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 2] = e_out[group] * result2.reduce();
    Acc result3 = jolt::threadgroup_merge(sum3, scratch[3], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 3] = e_out[group] * result3.reduce();
    Acc result4 = jolt::threadgroup_merge(sum4, scratch[4], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 4] = e_out[group] * result4.reduce();
}

// The CPU categorical evaluator supplies these same endpoint product tables.
// Four reads give the quadratic at 0, 1, 2 and infinity.
template <typename F>
void ra_categorical_samples(device const F* table, uint low, uint high, uint radix, thread F* out) {
    uint mask = radix - 1;
    F ll = table[low], hh = table[high];
    F lh = table[(low & ~mask) | (high & mask)];
    F hl = table[(high & ~mask) | (low & mask)];
    F leading = hh + ll - lh - hl;
    F next = hh + leading;
    out[0] = ll; out[1] = hh; out[2] = next + next - ll; out[3] = leading;
}

template <typename F>
kernel void lazy_ra_categorical(
    device const ulong4* indices [[buffer(0)]],
    device const F* tables [[buffer(1)]],
    device const F* e_in [[buffer(2)]],
    device const F* e_out [[buffer(3)]],
    device F* partials [[buffer(4)]],
    constant LazyRaParams& p [[buffer(5)]],
    constant ulong4& tail [[buffer(6)]],
    device const F* dense [[buffer(7)]],
    device const F* tails [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 0xFFFFFFFFul, "group sums fit the accumulator");
    threadgroup Acc scratch[5][32];
    Acc sum0 = Acc::zero(), sum1 = Acc::zero(), sum2 = Acc::zero(), sum3 = Acc::zero(), sum4 = Acc::zero();
    uint radix = 1u << p.chunk_bits;
    for (uint inner = local; inner < p.in_len; inner += threads) {
        ulong pair = ulong(group) * p.in_len + inner;
        if (pair >= p.pairs) break;
        F row0 = F::zero(), row1 = F::zero(), row2 = F::zero(), row3 = F::zero(), row4 = F::zero();
        ulong2 lo = 2 * pair < p.prefix ? indices[2 * pair].xy : tail.xy;
        ulong2 hi = 2 * pair + 1 < p.prefix ? indices[2 * pair + 1].xy : tail.xy;
        for (uint batch = 0; batch < p.active_virtuals; batch++) {
            uint column = 4 * batch;
            uint llo = ra_chunk(lo, column, p) * radix + ra_chunk(lo, column + 1, p);
            uint lhi = ra_chunk(hi, column, p) * radix + ra_chunk(hi, column + 1, p);
            uint rlo = ra_chunk(lo, column + 2, p) * radix + ra_chunk(lo, column + 3, p);
            uint rhi = ra_chunk(hi, column + 2, p) * radix + ra_chunk(hi, column + 3, p);
            device const F* left_table = tables + 2 * batch * radix * radix;
            device const F* right_table = left_table + radix * radix;
            if (llo == lhi && rlo == rhi) {
                F value = left_table[llo] * right_table[rlo];
                row0 = row0 + value; row1 = row1 + value; row2 = row2 + value;
                if (p.need_zero) row4 = row4 + value;
            } else {
                F left[4], right[4];
                ra_categorical_samples(left_table, llo, lhi, radix, left);
                ra_categorical_samples(right_table, rlo, rhi, radix, right);
                F lnext = left[2] + left[3], rnext = right[2] + right[3];
                F l3 = lnext + lnext - left[1], r3 = rnext + rnext - right[1];
                row0 = row0 + left[1] * right[1];
                row1 = row1 + left[2] * right[2];
                row2 = row2 + l3 * r3;
                row3 = row3 + left[3] * right[3];
                if (p.need_zero) row4 = row4 + left[0] * right[0];
            }
        }
        F weight = e_in[inner];
        sum0.fmadd(weight, row0); sum1.fmadd(weight, row1); sum2.fmadd(weight, row2); sum3.fmadd(weight, row3);
        if (p.need_zero) sum4.fmadd(weight, row4);
    }
    Acc result0 = jolt::threadgroup_merge(sum0, scratch[0], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 0] = e_out[group] * result0.reduce();
    Acc result1 = jolt::threadgroup_merge(sum1, scratch[1], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 1] = e_out[group] * result1.reduce();
    Acc result2 = jolt::threadgroup_merge(sum2, scratch[2], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 2] = e_out[group] * result2.reduce();
    Acc result3 = jolt::threadgroup_merge(sum3, scratch[3], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 3] = e_out[group] * result3.reduce();
    Acc result4 = jolt::threadgroup_merge(sum4, scratch[4], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) partials[5 * group + 4] = e_out[group] * result4.reduce();
}
