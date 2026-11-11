struct LazyRaParams {
    uint prefix, pairs, width, columns, chunk_bits, active_virtuals, in_len, need_zero, dense;
};

uint ra_chunk(ulong2 index, uint column, constant LazyRaParams& p) {
    uint shift = (p.columns - 1 - column) * p.chunk_bits;
    ulong limb = shift < 64 ? index.x : index.y;
    return uint(limb >> (shift & 63)) & ((1u << p.chunk_bits) - 1);
}

// A group owns one E_out block, so its weight is applied after reduction.
template <typename F>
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
            F prod0 = F::one(), prod1 = F::one(), prod2 = F::one(), prod3 = F::one(), prod4 = F::one();
            #pragma unroll
            for (uint f = 0; f < 4; f++) {
                uint column = 4 * batch + f;
                F low = F::zero(), high = F::zero();
                if (p.dense) {
                    low = 2 * pair < p.prefix ? dense[2 * pair * p.columns + column] : tails[column];
                    high = 2 * pair + 1 < p.prefix ? dense[(2 * pair + 1) * p.columns + column] : tails[column];
                } else {
                    for (uint branch = 0; branch < p.width; branch++) {
                        ulong lo_row = 2 * pair * p.width + branch;
                        ulong hi_row = lo_row + p.width;
                        ulong2 lo = lo_row < p.prefix ? indices[lo_row].xy : tail.xy;
                        ulong2 hi = hi_row < p.prefix ? indices[hi_row].xy : tail.xy;
                        uint base = (column * p.width + branch) * radix;
                        low = low + tables[base + ra_chunk(lo, column, p)];
                        high = high + tables[base + ra_chunk(hi, column, p)];
                    }
                }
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
