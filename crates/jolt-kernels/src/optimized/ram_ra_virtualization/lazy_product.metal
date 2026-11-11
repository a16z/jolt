struct RamRaParams {
    uint prefix, pairs, width, columns, in_len, need_zero;
};

template <typename F>
kernel void ram_ra_zero_endpoints(
    device const uint* addresses [[buffer(0)]],
    device const F* tables [[buffer(1)]],
    device const F* e_in [[buffer(2)]],
    device F* partials [[buffer(3)]],
    constant RamRaParams& p [[buffer(4)]],
    uint block [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 0xFFFFFFFFul, "group sums fit the accumulator");
    threadgroup Acc scratch[2][32];
    Acc low_sum = Acc::zero(), high_sum = Acc::zero();
    for (uint inner = local; inner < p.in_len; inner += threads) {
        ulong pair = ulong(block) * p.in_len + inner;
        if (pair >= p.pairs) break;
        bool low_present = false, high_present = false;
        for (uint branch = 0; branch < p.width; branch++) {
            ulong lr = 2 * pair * p.width + branch, hr = lr + p.width;
            if (lr < p.prefix && addresses[lr] != 0xffffffffu) low_present = true;
            if (hr < p.prefix && addresses[hr] != 0xffffffffu) high_present = true;
        }
        if (low_present == high_present) continue;
        F product = e_in[inner];
        for (uint column = 0; column < p.columns; column++) {
            F value = F::zero();
            uint shift = (p.columns - 1 - column) * 4;
            for (uint branch = 0; branch < p.width; branch++) {
                ulong row = 2 * pair * p.width + branch + (low_present ? 0 : p.width);
                uint address = row < p.prefix ? addresses[row] : 0xffffffffu;
                if (address != 0xffffffffu)
                    value = value + tables[(column * p.width + branch) * 16 + ((address >> shift) & 15)];
            }
            if (column + 1 == p.columns) {
                if (low_present) low_sum.fmadd(product, value);
                else high_sum.fmadd(product, value);
            } else product = product * value;
        }
    }
    Acc lo = jolt::threadgroup_merge(low_sum, scratch[0], lane, simdgroup, simdgroups, simdwidth);
    Acc hi = jolt::threadgroup_merge(high_sum, scratch[1], lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) {
        partials[2 * block] = lo.reduce();
        partials[2 * block + 1] = hi.reduce();
    }
}
template <typename F>
kernel void ram_ra_lazy_message(
    device const uint* addresses [[buffer(0)]],
    device const F* tables [[buffer(1)]],
    device const F* e_in [[buffer(2)]],
    device F* partials [[buffer(3)]],
    constant RamRaParams& p [[buffer(4)]],
    device const F* zeros [[buffer(5)]],
    uint group [[threadgroup_position_in_grid]],
    uint local [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simdgroup [[simdgroup_index_in_threadgroup]],
    ushort simdgroups [[simdgroups_per_threadgroup]],
    ushort simdwidth [[threads_per_simdgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 0xFFFFFFFFul, "group sums fit the accumulator");
    threadgroup Acc scratch[32];
    uint evaluations = p.columns + p.need_zero;
    uint block = group / evaluations, point = group % evaluations;
    Acc sum = Acc::zero();
    for (uint inner = local; inner < p.in_len; inner += threads) {
        ulong pair = ulong(block) * p.in_len + inner;
        if (pair >= p.pairs) break;
        bool low_present = false, high_present = false;
        for (uint branch = 0; branch < p.width; branch++) {
            ulong lr = 2 * pair * p.width + branch, hr = lr + p.width;
            if (lr < p.prefix && addresses[lr] != 0xffffffffu) low_present = true;
            if (hr < p.prefix && addresses[hr] != 0xffffffffu) high_present = true;
        }
        if (!low_present || !high_present) continue;
        F product = e_in[inner];
        for (uint column = 0; column < p.columns; column++) {
            F lo = F::zero(), hi = F::zero();
            uint shift = (p.columns - 1 - column) * 4;
            for (uint branch = 0; branch < p.width; branch++) {
                ulong lr = 2 * pair * p.width + branch, hr = lr + p.width;
                uint low = lr < p.prefix ? addresses[lr] : 0xffffffffu;
                uint high = hr < p.prefix ? addresses[hr] : 0xffffffffu;
                uint base = (column * p.width + branch) * 16;
                if (low != 0xffffffffu) lo = lo + tables[base + ((low >> shift) & 15)];
                if (high != 0xffffffffu) hi = hi + tables[base + ((high >> shift) & 15)];
            }
            F delta = hi - lo, value = hi;
            if (point == p.columns) value = lo;
            else if (point == p.columns - 1) value = delta;
            else for (uint step = 0; step < point; step++) value = value + delta;
            if (column + 1 == p.columns) sum.fmadd(product, value);
            else product = product * value;
        }
    }
    Acc total = jolt::threadgroup_merge(sum, scratch, lane, simdgroup, simdgroups, simdwidth);
    if (simdgroup == 0 && lane == 0) {
        uint low = point == p.columns || point == p.columns - 1 ? 1 : point;
        uint high = point == p.columns ? 0 : point == p.columns - 1 ? 1 : point + 1;
        uint low_power = 1, high_power = 1;
        // Host admission limits columns to eight, so these powers fit uint.
        for (uint column = 0; column < p.columns; column++) {
            low_power *= low;
            high_power *= high;
        }
        F low_coefficient = F{uint4(low_power, 0, 0, 0)};
        if (point != p.columns && (p.columns & 1)) low_coefficient = F::zero() - low_coefficient;
        F high_coefficient = F{uint4(high_power, 0, 0, 0)};
        partials[group] = total.reduce() + zeros[2 * block] * low_coefficient
            + zeros[2 * block + 1] * high_coefficient;
    }
}

