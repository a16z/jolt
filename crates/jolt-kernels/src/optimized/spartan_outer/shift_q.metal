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
