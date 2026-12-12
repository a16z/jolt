#pragma once
#include "constants.cuh"
#include "limbs.cuh"

namespace jolt {

// Montgomery residues in [0,p), R = 2^256.
struct Bn254Fr {
    static constexpr int LIMBS = 4;
    uint64_t w[LIMBS];

    __device__ Bn254Fr operator+(Bn254Fr b) const {
        Bn254Fr sum;
        uint64_t carry = 0;
#pragma unroll
        for (int i = 0; i < LIMBS; ++i)
            sum.w[i] = detail::adc(w[i], b.w[i], carry);
        return sum.subtract_if_ge(BN254_MODULUS);
    }

    __device__ Bn254Fr operator-(Bn254Fr b) const {
        Bn254Fr result;
        uint64_t borrow = 0, carry = 0;
#pragma unroll
        for (int i = 0; i < LIMBS; ++i)
            result.w[i] = detail::sbb(w[i], b.w[i], borrow);
#pragma unroll
        for (int i = 0; i < LIMBS; ++i)
            result.w[i] = detail::adc(result.w[i], borrow ? BN254_MODULUS[i] : 0, carry);
        return result;
    }

    __device__ Bn254Fr operator-() const { return Bn254Fr{} - *this; }

    __device__ Bn254Fr operator*(Bn254Fr b) const {
        detail::Wide<9> t{};
        t.add_product(w, b.w);
        // T < p^2 gives REDC(T) < 2p, so the fifth limb is zero.
        auto q = redc(t);
        return Bn254Fr{q.w[0], q.w[1], q.w[2], q.w[3]}.subtract_if_ge(BN254_MODULUS);
    }

    __device__ static Bn254Fr from_u64(uint64_t x) { return encode(x, 0); }

    __device__ static Bn254Fr reduce_scalar(detail::Wide<6> t) {
        // All 256-bit integers are below 8p. The high part contributes
        // high * R, exactly its Montgomery encoding.
        Bn254Fr low{t.w[0], t.w[1], t.w[2], t.w[3]};
        low = low.subtract_if_ge(BN254_MODULUS_X4)
                 .subtract_if_ge(BN254_MODULUS_X2)
                 .subtract_if_ge(BN254_MODULUS);
        return low + encode(t.w[4], t.w[5]);
    }

    __device__ static Bn254Fr reduce_products(detail::Wide<9> t) {
        return reduce_scalar(redc(t));
    }

  private:
    __device__ Bn254Fr subtract_if_ge(const uint64_t (&m)[4]) const {
        Bn254Fr result;
        uint64_t borrow = 0;
#pragma unroll
        for (int i = 0; i < LIMBS; ++i)
            result.w[i] = detail::sbb(w[i], m[i], borrow);
        return borrow ? *this : result;
    }

    __device__ static Bn254Fr encode(uint64_t lo, uint64_t hi) {
        return Bn254Fr{lo, hi, 0, 0} * Bn254Fr{BN254_R2[0], BN254_R2[1], BN254_R2[2], BN254_R2[3]};
    }

    // Add m*p, m < R, to cancel the low four limbs. Even at accumulator
    // capacity T + m*p < 2^32*p^2 + p*R fits in nine limbs.
    __device__ static detail::Wide<6> redc(detail::Wide<9> t) {
#pragma unroll
        for (int i = 0; i < LIMBS; ++i)
            t.add_multiple(BN254_MODULUS, t.w[i] * BN254_INV, i);
        return {t.w[4], t.w[5], t.w[6], t.w[7], t.w[8], 0};
    }
};

static_assert(sizeof(Bn254Fr) == 32 && alignof(Bn254Fr) == 8);

} // namespace jolt
