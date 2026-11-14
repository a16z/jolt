// Prefix-suffix sums of the Spartan shift, read from the native Outer rows.
// One thread owns one prefix index, so adjacent threads read adjacent rows.
// OuterExtra repeats the layout owned by outer.metal; the host asserts its size.
struct ShiftExtra { ulong pc, ram_address, ram_read, ram_write, product_lo, product_hi; };
struct ShiftQParams {
    uint prefix, prefix_vars, live_high, first_is_noop;
    uint virtual_bit, first_bit, next_noop_bit, reserved;
};
template <typename F> struct ShiftGammas { F pc, is_virtual, is_first; };
template <typename F>
kernel void spartan_shift_q(device const NativeCore* rows [[buffer(0)]],
    device const ShiftExtra* extra [[buffer(1)]], device const F* suffix [[buffer(2)]],
    device F* sums [[buffer(3)]], constant ShiftQParams& p [[buffer(4)]],
    constant ShiftGammas<F>& gamma [[buffer(5)]],
    uint x_lo [[thread_position_in_grid]]) {
    using Acc = jolt::Accumulator<F>;
    using Sum = jolt::SumAccumulator<F>;
    static_assert(Acc::CAPACITY >= (1ul << 31) && Sum::CAPACITY >= (1ul << 31),
                  "one term per suffix stripe, at most 2^31 stripes");
    Acc outer0 = Acc::zero(), outer1 = Acc::zero();
    Sum product0 = Sum::zero(), product1 = Sum::zero();
    for (uint x_hi = 0; x_hi < p.live_high; x_hi++) {
        ulong row = (ulong(x_hi) << p.prefix_vars) + x_lo;
        // Rows grow with x_hi, so the first row at or past the prefix ends the sum.
        if (row >= p.prefix) break;
        uint flags = rows[row].flags;
        F value = F::from_u64(rows[row].pc) + mul_u64(gamma.pc, extra[row].pc);
        if (flags & (1u << p.virtual_bit)) value = value + gamma.is_virtual;
        if (flags & (1u << p.first_bit)) value = value + gamma.is_first;
        ulong stripe = 4 * ulong(x_hi);
        outer0.fmadd(value, suffix[stripe]);
        outer1.fmadd(value, suffix[stripe + 1]);
        // A row is a no-op exactly when its predecessor records the next row as one.
        bool noop = row == 0 ? p.first_is_noop != 0
                             : (rows[row - 1].flags & (1u << p.next_noop_bit)) != 0;
        if (!noop) {
            product0.add(suffix[stripe + 2]);
            product1.add(suffix[stripe + 3]);
        }
    }
    ulong out = 4 * ulong(x_lo);
    sums[out] = outer0.reduce();
    sums[out + 1] = outer1.reduce();
    sums[out + 2] = product0.reduce();
    sums[out + 3] = product1.reduce();
}

// The dense transition's folds: per suffix chunk `x_hi`, the eq-weighted sums of
// the unexpanded PC, the PC and the three flags over the chunk's rows below the
// prefix. One SIMD group owns one chunk, so its lanes read adjacent rows.
struct ShiftFoldParams {
    uint prefix, prefix_vars, first_is_noop, virtual_bit, first_bit, next_noop_bit;
};
template <typename F>
kernel void spartan_shift_fold(device const NativeCore* rows [[buffer(0)]],
    device const ShiftExtra* extra [[buffer(1)]], device const F* eq [[buffer(2)]],
    device F* folds [[buffer(3)]], constant ShiftFoldParams& p [[buffer(4)]],
    uint index [[thread_position_in_grid]]) {
    using Acc = jolt::Accumulator<F>;
    using Sum = jolt::SumAccumulator<F>;
    static_assert(Acc::CAPACITY >= (1ul << 31) && Sum::CAPACITY >= (1ul << 31),
                  "one term per row of a chunk, at most 2^31 rows");
    uint lane = index % 32, x_hi = index / 32;
    Acc unexpanded = Acc::zero(), expanded = Acc::zero();
    Sum is_virtual = Sum::zero(), is_first = Sum::zero(), is_noop = Sum::zero();
    uint width = 1u << p.prefix_vars;
    for (uint x_lo = lane; x_lo < width; x_lo += 32) {
        ulong row = (ulong(x_hi) << p.prefix_vars) + x_lo;
        // Rows grow with x_lo, so the first row at or past the prefix ends the sum.
        if (row >= p.prefix) break;
        F weight = eq[x_lo];
        uint flags = rows[row].flags;
        unexpanded.fmadd(weight, F::from_u64(rows[row].pc));
        expanded.fmadd(weight, F::from_u64(extra[row].pc));
        if (flags & (1u << p.virtual_bit)) is_virtual.add(weight);
        if (flags & (1u << p.first_bit)) is_first.add(weight);
        // A row is a no-op exactly when its predecessor records the next row as one.
        bool noop = row == 0 ? p.first_is_noop != 0
                             : (rows[row - 1].flags & (1u << p.next_noop_bit)) != 0;
        if (noop) is_noop.add(weight);
    }
    unexpanded = jolt::simd_merge(unexpanded, 32);
    expanded = jolt::simd_merge(expanded, 32);
    is_virtual = jolt::simd_merge(is_virtual, 32);
    is_first = jolt::simd_merge(is_first, 32);
    is_noop = jolt::simd_merge(is_noop, 32);
    if (lane == 0) {
        ulong out = 5 * ulong(x_hi);
        folds[out] = unexpanded.reduce();
        folds[out + 1] = expanded.reduce();
        folds[out + 2] = is_virtual.reduce();
        folds[out + 3] = is_first.reduce();
        folds[out + 4] = is_noop.reduce();
    }
}
