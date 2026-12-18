#pragma once
#include "field/limbs.cuh"

namespace jolt {

// Atomically add N u32 values into strided u64 sums. Any subset of a
// 1-D warp may participate. Lanes sharing a destination must agree on stride.
template <int N>
__device__ void warp_add(uint64_t *dst, const uint32_t (&values)[N], uint64_t stride) {
    auto *slots = reinterpret_cast<unsigned long long *>(dst);
#if __CUDA_ARCH__ >= 800
    const auto address = reinterpret_cast<unsigned long long>(dst);
    const unsigned peers = __match_any_sync(__activemask(), address);
    if (__popc(peers) >= 4) {
        const bool leader = (threadIdx.x & 31) == unsigned(__ffs(peers) - 1);
        // A hardware warp sum wraps at 32 bits. Both 16-bit parts fit.
#pragma unroll
        for (int i = 0; i < N; ++i) {
            const auto lo = __reduce_add_sync(peers, values[i] & 0xffffu);
            const auto hi = __reduce_add_sync(peers, values[i] >> 16);
            if (leader) atomicAdd(slots + i * stride, lo + (uint64_t(hi) << 16));
        }
        return;
    }
#endif
#pragma unroll
    for (int i = 0; i < N; ++i) atomicAdd(slots + i * stride, values[i]);
}

// Every lane of a full warp participates and receives the sum.
template <class F>
__device__ F warp_sum(F x) {
    constexpr unsigned mask = 0xffffffffu;
#if __CUDA_ARCH__ >= 800
    // A warp sum of 22-bit digits fits a 32-bit hardware reduction.
    detail::Wide<F::LIMBS + 2> t{};
    uint64_t carry = 0;
#pragma unroll
    for (int i = 0; i < F::LIMBS; ++i) {
        detail::u128 limb = carry;
#pragma unroll
        for (int shift = 0; shift < 64; shift += 22) {
            unsigned digit = (x.w[i] >> shift) & ((1u << 22) - 1);
            limb += detail::u128(__reduce_add_sync(mask, digit)) << shift;
        }
        t.w[i] = uint64_t(limb);
        carry = limb >> 64;
    }
    t.w[F::LIMBS] = carry;
    return F::reduce_scalar(t);
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset /= 2) {
        F peer;
#pragma unroll
        for (int i = 0; i < F::LIMBS; ++i)
            peer.w[i] = __shfl_xor_sync(mask, x.w[i], offset);
        x = x + peer;
    }
    return x;
#endif
}

// A one-dimensional block of whole warps. All threads call and receive
// the sum. The final barrier permits back-to-back calls with the same F.
template <class F>
__device__ F block_sum(F x) {
    __shared__ F partials[32];
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    F sum = warp_sum(x);
    if (lane == 0) partials[warp] = sum;
    __syncthreads();
    F result = warp_sum(lane < blockDim.x / 32 ? partials[lane] : F{});
    __syncthreads();
    return result;
}

}
