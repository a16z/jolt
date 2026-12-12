#pragma once
#include "constants.cuh"
#include "limbs.cuh"

namespace jolt {

// Akita's p = 2^128 - C in canonical little-endian limbs.
struct Fp128 {
    static constexpr int LIMBS = 2;
    uint64_t w[LIMBS];

    __device__ Fp128 operator+(Fp128 b) const {
        return add_and_reduce(bits(), b.bits());
    }

    __device__ Fp128 operator-(Fp128 b) const {
        auto a_bits = bits(), b_bits = b.bits();
        return split(a_bits - b_bits - (a_bits < b_bits ? FP128_C : 0));
    }

    __device__ Fp128 operator-() const { return Fp128{} - *this; }

    __device__ Fp128 operator*(Fp128 b) const {
        detail::Wide<4> t{};
        t.add_product(w, b.w);
        return reduce_scalar(t);
    }

    __device__ static Fp128 from_u64(uint64_t x) { return {x, 0}; }

    __device__ static Fp128 reduce_scalar(detail::Wide<4> t) {
        return reduce_products({t.w[0], t.w[1], t.w[2], t.w[3], 0});
    }

    __device__ static Fp128 reduce_products(detail::Wide<5> t) {
        // Fold the top three limbs by C. At 2^32 products, t[4] < 2^32,
        // so the remaining carry is at most 2^32*C < 2^64.
        static_assert(FP128_C < (1ull << 32));
        detail::u128 lo = detail::u128(t.w[2]) * FP128_C + t.w[0];
        detail::u128 hi = detail::u128(t.w[3]) * FP128_C + t.w[1] + (lo >> 64);
        detail::u128 carry = detail::u128(t.w[4]) * FP128_C + (hi >> 64);
        return add_and_reduce((hi << 64) | uint64_t(lo), carry * FP128_C);
    }

  private:
    __device__ detail::u128 bits() const {
        return (detail::u128(w[1]) << 64) | w[0];
    }

    __device__ static Fp128 split(detail::u128 x) {
        return {uint64_t(x), uint64_t(x >> 64)};
    }

    // The unreduced sum must be below 2p. Either overflow or a carry
    // from adding C selects the single subtraction of p.
    __device__ static Fp128 add_and_reduce(detail::u128 a, detail::u128 b) {
        detail::u128 sum = a + b;
        detail::u128 corrected = sum + FP128_C;
        return split(sum < a || corrected < sum ? corrected : sum);
    }
};

static_assert(sizeof(Fp128) == 16 && alignof(Fp128) == 8);

} // namespace jolt
