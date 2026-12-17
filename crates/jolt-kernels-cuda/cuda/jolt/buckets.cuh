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

// On 1-D blocks, combine repeated addresses within each warp. Hardware
// warp sums wrap at 32 bits, so reduce each half-limb in two 16-bit parts.
template<class F>
__device__ void bucket_add_grouped(uint64_t *first, F value, uint64_t stride = 1) {
#if __CUDA_ARCH__ >= 800
    const auto address = reinterpret_cast<unsigned long long>(first);
    const unsigned peers = __match_any_sync(__activemask(), address);
    if (__popc(peers) >= 4) {
        const bool leader = (threadIdx.x & 31) == unsigned(__ffs(peers) - 1);
        auto *slots = reinterpret_cast<unsigned long long *>(first);
#pragma unroll
        for (int i = 0; i < 2 * F::LIMBS; ++i) {
            const uint32_t half = value.w[i/2] >> (32 * (i%2));
            const auto lo = __reduce_add_sync(peers, half & 0xffffu);
            const auto hi = __reduce_add_sync(peers, half >> 16);
            if (leader) atomicAdd(slots + i*stride, lo + (uint64_t(hi) << 16));
        }
        return;
    }
#endif
    bucket_add(first, value, stride);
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
