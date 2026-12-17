#pragma once
#include <jolt/field/limbs.cuh>

namespace jolt {
// Each bucket holds one u64 sum per 32-bit half-limb. Up to 2^32
// contributions fit without carries, regardless of address collisions.
template<class F>
__device__ void bucket_add(uint64_t *first, F value, uint64_t stride = 1) {
    auto *slots = reinterpret_cast<unsigned long long *>(first);
#pragma unroll
    for (int i = 0; i < F::LIMBS; ++i) {
        atomicAdd(slots + 2*i*stride, uint32_t(value.w[i]));
        atomicAdd(slots + (2*i+1)*stride, value.w[i] >> 32);
    }
}

template<class F>
__device__ F bucket_sum(const uint64_t *first, uint64_t stride = 1) {
    detail::Wide<F::LIMBS + 2> total{};
    uint64_t carry = 0;
#pragma unroll
    for (int i = 0; i < F::LIMBS; ++i) {
        const auto lo = first[2*i*stride], hi = first[(2*i+1)*stride];
        const auto limb = (detail::u128(hi) << 32) + lo + carry;
        total.w[i] = uint64_t(limb);
        carry = limb >> 64;
    }
    total.w[F::LIMBS] = carry;
    return F::reduce_scalar(total);
}
}
