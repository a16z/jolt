// Prefix-suffix sums of the registers claim reduction, read from the shared
// native rows: for each prefix index, sum eq_hi[x_hi] times the rd-write, rs1
// and rs2 values over the suffix stripes whose row lies below `prefix`.
// One thread owns one prefix index, so adjacent threads read adjacent rows.
struct ClaimQParams {
    uint prefix, prefix_vars, live_high, reserved;
};
template <typename F>
kernel void registers_claim_q(device const NativeCore* rows [[buffer(0)]],
    device const F* eq_hi [[buffer(1)]], device F* sums [[buffer(2)]],
    constant ClaimQParams& p [[buffer(3)]],
    uint x_lo [[thread_position_in_grid]]) {
    using Acc = jolt::SmallScalarAccumulator<F>;
    static_assert(Acc::CAPACITY >= (1ul << 31), "one term per suffix stripe, at most 2^31 stripes");
    Acc rd = Acc::zero(), rs1 = Acc::zero(), rs2 = Acc::zero();
    for (uint x_hi = 0; x_hi < p.live_high; x_hi++) {
        ulong row = (ulong(x_hi) << p.prefix_vars) + x_lo;
        // Rows grow with x_hi, so the first row at or past the prefix ends the sum.
        if (row >= p.prefix) break;
        F weight = eq_hi[x_hi];
        NativeCore value = rows[row];
        rd.fmadd_u64(weight, value.rd);
        rs1.fmadd_u64(weight, value.rs1);
        rs2.fmadd_u64(weight, value.rs2);
    }
    sums[3 * ulong(x_lo)] = rd.reduce();
    sums[3 * ulong(x_lo) + 1] = rs1.reduce();
    sums[3 * ulong(x_lo) + 2] = rs2.reduce();
}

// The dense transition's folds: for each suffix chunk, sum eq_lo[x_lo] times
// the three columns over the chunk's rows below `prefix` (`live_high` is not
// read). One SIMD group owns one chunk, so its lanes read adjacent rows.
template <typename F>
kernel void registers_claim_fold(device const NativeCore* rows [[buffer(0)]],
    device const F* eq_lo [[buffer(1)]], device F* folds [[buffer(2)]],
    constant ClaimQParams& p [[buffer(3)]],
    uint index [[thread_position_in_grid]]) {
    using Acc = jolt::SmallScalarAccumulator<F>;
    static_assert(Acc::CAPACITY >= (1ul << 31), "one term per row of a chunk, at most 2^31 rows");
    uint lane = index % 32, x_hi = index / 32;
    Acc rd = Acc::zero(), rs1 = Acc::zero(), rs2 = Acc::zero();
    uint width = 1u << p.prefix_vars;
    for (uint x_lo = lane; x_lo < width; x_lo += 32) {
        ulong row = (ulong(x_hi) << p.prefix_vars) + x_lo;
        // Rows grow with x_lo, so the first row at or past the prefix ends the sum.
        if (row >= p.prefix) break;
        F weight = eq_lo[x_lo];
        NativeCore value = rows[row];
        rd.fmadd_u64(weight, value.rd);
        rs1.fmadd_u64(weight, value.rs1);
        rs2.fmadd_u64(weight, value.rs2);
    }
    rd = jolt::simd_merge(rd, 32);
    rs1 = jolt::simd_merge(rs1, 32);
    rs2 = jolt::simd_merge(rs2, 32);
    if (lane == 0) {
        folds[3 * ulong(x_hi)] = rd.reduce();
        folds[3 * ulong(x_hi) + 1] = rs1.reduce();
        folds[3 * ulong(x_hi) + 2] = rs2.reduce();
    }
}
