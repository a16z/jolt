#pragma once
#include <stdint.h>

namespace jolt {
namespace detail {

using u128 = unsigned __int128;

__device__ inline uint64_t adc(uint64_t a, uint64_t b, uint64_t &carry) {
    u128 t = u128(a) + b + carry;
    carry = t >> 64;
    return uint64_t(t);
}

__device__ inline uint64_t sbb(uint64_t a, uint64_t b, uint64_t &borrow) {
    u128 t = u128(a) - b - borrow;
    borrow = t >> 127;
    return uint64_t(t);
}

// Little-endian integer. The caller bounds the final sum to L limbs.
template <int L>
struct Wide {
    uint64_t w[L];

    template <int N>
    __device__ void add_multiple(const uint64_t (&a)[N], uint64_t b, int offset) {
        uint64_t carry = 0;
#pragma unroll
        for (int i = 0; i < N; ++i) {
            u128 t = u128(a[i]) * b + w[offset + i] + carry;
            w[offset + i] = uint64_t(t);
            carry = t >> 64;
        }
#pragma unroll
        for (int i = offset + N; i < L; ++i)
            w[i] = adc(w[i], 0, carry);
    }

    template <int N>
    __device__ void add_product(const uint64_t (&a)[N], const uint64_t (&b)[N]) {
        static_assert(L >= 2 * N);
#pragma unroll
        for (int i = 0; i < N; ++i)
            add_multiple(a, b[i], i);
    }

    __device__ void merge(Wide other) {
        uint64_t carry = 0;
#pragma unroll
        for (int i = 0; i < L; ++i)
            w[i] = adc(w[i], other.w[i], carry);
    }
};

} // namespace detail
} // namespace jolt
