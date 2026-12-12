#pragma once
#include "field/limbs.cuh"

namespace jolt {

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

} // namespace jolt
