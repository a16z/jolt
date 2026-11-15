// Parent-leader traversal from donor solinas_ram_val_sparse_prefix. The host
// supplies the unbound selector table, the bound bits' eq weights and SplitLt
// factors, not donor schedules.
struct RamValParams {
    uint records, address_prefix, width, lo_length;
};
// Rounds over the dense rows `[increment, selector]` the sparse source
// leaves the device with. `ram_val_dense_rows` and
// `ram_val_dense_increments` build them at the bind that ends the sparse
// rounds; `ram_val_dense_round` then binds and sums them as the registers
// value kernel does its own.
struct RamValRowsParams {
    uint rows, address_prefix, width;
};
// The selector of every parent after this bind, beside a zero increment.
template <typename F>
kernel void ram_val_dense_rows(
    device const uint* addresses [[buffer(0)]], device const F* table [[buffer(1)]],
    device const F* weights [[buffer(2)]], device const F* challenge [[buffer(3)]],
    device F* rows [[buffer(4)]], constant RamValRowsParams& p [[buffer(5)]],
    uint parent [[thread_position_in_grid]]) {
    if (parent >= p.rows) return;
    F ra[2] = {F::zero(), F::zero()};
    for (uint side = 0; side < 2; side++) {
        for (uint branch = 0; branch < p.width; branch++) {
            ulong row = (2ul * parent + side) * p.width + branch;
            if (row < p.address_prefix) {
                uint address = addresses[row];
                if (address != 0xffffffffu)
                    ra[side] = ra[side] + table[address] * weights[branch];
            }
        }
    }
    rows[2ul * parent] = F::zero();
    rows[2ul * parent + 1] = ra[0] + challenge[0] * (ra[1] - ra[0]);
}
struct RamValIncrementParams {
    uint records, width;
};
// The increment of every parent that has one. `weights` already hold this
// bind's challenge: `width` branches per parent.
template <typename F>
kernel void ram_val_dense_increments(
    device const uint* cycles [[buffer(0)]], device const F* increments [[buffer(1)]],
    device const F* weights [[buffer(2)]], device F* rows [[buffer(3)]],
    constant RamValIncrementParams& p [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.records) return;
    uint parent = cycles[tid] / p.width;
    if (tid != 0 && cycles[tid - 1] / p.width == parent) return;
    F inc = F::zero();
    for (uint i = tid; i < p.records && cycles[i] / p.width == parent; i++)
        inc = inc + increments[i] * weights[cycles[i] % p.width];
    rows[2ul * parent] = inc;
}
struct RamValDenseParams {
    uint previous_rows, rows, lo_length, bind;
};
template <typename F>
kernel void ram_val_dense_round(
    device const F* previous [[buffer(0)]], device F* output [[buffer(1)]],
    device const F* lt_lo [[buffer(2)]], device const F* lt_hi [[buffer(3)]],
    device const F* eq_hi [[buffer(4)]], device F* partials [[buffer(5)]],
    constant RamValDenseParams& p [[buffer(6)]], device const F* challenge [[buffer(7)]],
    uint group [[threadgroup_position_in_grid]], uint local [[thread_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 16384, "logT<=31 low-block product bound");
    threadgroup Acc scratch[6][8];
    Acc sums[6];
    for (uint i = 0; i < 6; i++) sums[i] = Acc::zero();
    for (uint pair = local; pair < p.lo_length / 2; pair += 256) {
        ulong first = ulong(group) * p.lo_length + 2 * pair;
        if (first >= p.rows) break;
        F values[2][2];
        for (uint side = 0; side < 2; side++) {
            ulong row = first + side;
            for (uint factor = 0; factor < 2; factor++) {
                F value = F::zero();
                if (row < p.rows) {
                    if (p.bind) {
                        F low = previous[4 * row + factor];
                        F high = 2 * row + 1 < p.previous_rows ? previous[4 * row + 2 + factor] : F::zero();
                        value = low + challenge[0] * (high - low);
                        output[2 * row + factor] = value;
                    } else {
                        value = previous[2 * row + factor];
                    }
                }
                values[side][factor] = value;
            }
        }
        F inc_delta = values[1][0] - values[0][0];
        F ra_delta = values[1][1] - values[0][1];
        F lt_delta = lt_lo[2 * pair + 1] - lt_lo[2 * pair];
        F a[3] = {values[0][0], values[1][0] + inc_delta, values[1][0] + inc_delta + inc_delta};
        F b[3] = {values[0][1], values[1][1] + ra_delta, values[1][1] + ra_delta + ra_delta};
        F c[3] = {lt_lo[2 * pair], lt_lo[2 * pair + 1] + lt_delta, lt_lo[2 * pair + 1] + lt_delta + lt_delta};
        for (uint sample = 0; sample < 3; sample++) {
            F product = a[sample] * b[sample];
            sums[sample].add(product);
            sums[sample + 3].fmadd(product, c[sample]);
        }
    }
    for (uint sample = 0; sample < 3; sample++) {
        auto a = jolt::threadgroup_merge(sums[sample], scratch[sample], lane, sg, 8, 32);
        auto b = jolt::threadgroup_merge(sums[sample + 3], scratch[sample + 3], lane, sg, 8, 32);
        if (lane == 0 && sg == 0)
            partials[ulong(group) * 3 + sample] = lt_hi[group] * a.reduce() + eq_hi[group] * b.reduce();
    }
}

template <typename F>
kernel void ram_val_sparse_round(
    device const uint* cycles [[buffer(0)]], device const F* increments [[buffer(1)]],
    device const uint* addresses [[buffer(2)]], device const F* table [[buffer(3)]],
    device const F* weights [[buffer(4)]], device const F* lt_lo [[buffer(5)]],
    device const F* lt_hi [[buffer(6)]], device const F* eq_hi [[buffer(7)]],
    device F* partials [[buffer(8)]], constant RamValParams& p [[buffer(9)]],
    uint tid [[thread_position_in_grid]], uint group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    using Acc = jolt::Accumulator<F>;
    static_assert(Acc::CAPACITY >= 256, "at most one product per participating tid");
    threadgroup Acc scratch[3][8];
    Acc sums[3] = {Acc::zero(), Acc::zero(), Acc::zero()};
    if (tid < p.records) {
        uint block_width = 2 * p.width;
        uint parent = cycles[tid] / block_width;
        if (tid == 0 || cycles[tid - 1] / block_width != parent) {
            F inc[2] = {F::zero(), F::zero()};
            F ra[2] = {F::zero(), F::zero()};
            for (uint i = tid; i < p.records && cycles[i] / block_width == parent; i++) {
                uint offset = cycles[i] % block_width;
                inc[offset / p.width] = inc[offset / p.width] + increments[i] * weights[offset % p.width];
            }
            // RA includes zero-increment siblings. Omitting them would change
            // the mixed terms after a cycle bind and the terminal RA opening.
            for (uint side = 0; side < 2; side++) {
                for (uint branch = 0; branch < p.width; branch++) {
                    ulong row = ulong(parent) * block_width + side * p.width + branch;
                    if (row < p.address_prefix) {
                        uint address = addresses[row];
                        if (address != 0xffffffffu)
                            ra[side] = ra[side] + table[address] * weights[branch];
                    }
                }
            }
            uint index = 2 * parent;
            uint high = index / p.lo_length;
            uint low = index % p.lo_length;
            F lt[2] = {lt_hi[high] + eq_hi[high] * lt_lo[low],
                       lt_hi[high] + eq_hi[high] * lt_lo[low + 1]};
            F di = inc[1] - inc[0], dr = ra[1] - ra[0], dl = lt[1] - lt[0];
            sums[0].fmadd(inc[0] * ra[0], lt[0]);
            sums[1].fmadd((inc[1] + di) * (ra[1] + dr), lt[1] + dl);
            sums[2].fmadd((inc[1] + di + di) * (ra[1] + dr + dr), lt[1] + dl + dl);
        }
    }
    for (uint sample = 0; sample < 3; sample++) {
        auto sum = jolt::threadgroup_merge(sums[sample], scratch[sample], lane, sg, 8, 32);
        if (lane == 0 && sg == 0) partials[ulong(group) * 3 + sample] = sum.reduce();
    }
}
