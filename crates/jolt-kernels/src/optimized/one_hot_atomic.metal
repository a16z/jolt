template <typename F>
inline void address_atomic_add(threadgroup metal::atomic_uint* bins, uint field, F value) {
    uint carry = 0;
    for (uint limb = 0; limb < 4; limb++) {
        ulong addend = ulong(value.limb[limb]) + carry;
        uint low = uint(addend);
        uint old = metal::atomic_fetch_add_explicit(&bins[5 * field + limb], low, metal::memory_order_relaxed);
        carry = uint(addend >> 32) | uint(old > 0xffffffffu - low);
    }
    if (carry) metal::atomic_fetch_add_explicit(&bins[5 * field + 4], carry, metal::memory_order_relaxed);
}
template <uint C>
inline jolt::Fp128<C> address_atomic_reduce(threadgroup metal::atomic_uint* bins, uint field, jolt::Fp128<C>) {
    using F = jolt::Fp128<C>;
    uint4 low;
    for (uint limb = 0; limb < 4; limb++) low[limb] = metal::atomic_load_explicit(&bins[5 * field + limb], metal::memory_order_relaxed);
    uint overflow = metal::atomic_load_explicit(&bins[5 * field + 4], metal::memory_order_relaxed);
    // At most 65,536 canonical contributions: the exact sum is <2^144.
    // overflow <=65,535, hence overflow*C fits u64 for the current field.
    return F{jolt::fp128_detail::fold2_canonicalize<C>(low, 0)} + F::from_u64(ulong(overflow) * C);
}
