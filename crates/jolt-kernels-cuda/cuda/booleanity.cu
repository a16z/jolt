#include "booleanity.cuh"
#include <jolt/field/accum.cuh>
#include "jolt/buckets.cuh"
#include "jolt/one_hot.cuh"
#include "jolt/rounds.cuh"

namespace booleanity {
__device__ unsigned tid() { return blockIdx.x * blockDim.x + threadIdx.x; }

template<class F>
__device__ void scatter(jolt::HotRows rows, jolt::Chunks chunks,
                        jolt::RoundEq<F> eq, unsigned stripes, uint64_t *sums) {
    const unsigned t = tid();
    if (t >= rows.live) return;
    const F weight = eq(t);
    const unsigned buckets = chunks.columns() << chunks.bits;
    const unsigned offset = ((t / 32) & (stripes - 1)) * buckets;
    for (unsigned col = 0; col < chunks.columns(); ++col) {
        const auto digit = rows.get(chunks, col, t);
        // Only instruction and bytecode are hot on every cycle. The host's
        // checked_masses owns their zero buckets: it recovers them from total
        // mass one, which covers implicit padding, or zeroes them where Akita
        // omits digit zero.
        if (!digit.hot || (digit.value == 0 && col < chunks.instruction + chunks.bytecode)) continue;
        const unsigned key = offset + (col << chunks.bits) + digit.value;
        jolt::bucket_add_grouped(sums + key, weight, buckets * stripes);
    }
}

template<class F>
__device__ void reduce(const uint64_t *sums, unsigned buckets, unsigned stripes, F *out) {
    const unsigned k = tid();
    if (k >= buckets) return;
    uint64_t parts[2*F::LIMBS]{};
    for (unsigned stripe = 0; stripe < stripes; ++stripe) {
#pragma unroll
        for (int i = 0; i < 2*F::LIMBS; ++i)
            parts[i] += sums[(i*stripes + stripe)*buckets + k];
    }
    out[k] = jolt::bucket_sum<F>(parts);
}

// Gruen recovers q(1) unless the linear equality factor vanishes there.
template<bool NEED_ONE, class F>
__device__ void cycle(jolt::Selectors<F> selectors, const F *gamma, unsigned active,
                      jolt::RoundEq<F> eq, F *partials) {
    const unsigned t = tid();
    F constant{}, leading{}, one{};
    if (t < selectors.len / 2) {
        jolt::Accumulator<F> q0{}, qinf{}, q1{};
        for (unsigned col = 0; col < selectors.chunks.columns(); ++col) {
            const F lo = selectors.value(col, 2*t);
            const F hi = selectors.value(col, 2*t+1);
            if (col >= active) continue;
            const F rho = gamma[col];
            const F delta = hi - lo;
            q0.add_product(lo, lo - rho);
            qinf.add_product(delta, delta);
            if constexpr (NEED_ONE) q1.add_product(hi, hi - rho);
        }
        const F weight = eq(t);
        constant = q0.reduce() * weight;
        leading = qinf.reduce() * weight;
        if constexpr (NEED_ONE) one = q1.reduce() * weight;
    }
    jolt::partial(constant, 0, partials);
    jolt::partial(leading, 1, partials);
    if constexpr (NEED_ONE) jolt::partial(one, 2, partials);
    else if (!threadIdx.x) partials[2*gridDim.x + blockIdx.x] = F{};
}
}

#define BOOLEANITY(F, suffix)                                                             \
extern "C" __global__ void booleanity_clear__##suffix(uint32_t slots, uint64_t *sums) {   \
    const unsigned t = booleanity::tid();                                                 \
    if (t < slots) sums[t] = 0;                                                           \
}                                                                                         \
extern "C" __global__ void booleanity_scatter__##suffix(                                  \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,    \
    uint32_t instruction, uint32_t bytecode, uint32_t ram, uint32_t bits, const F *eq,    \
    uint32_t log_width, uint32_t stripes, uint64_t *sums) {                               \
    booleanity::scatter(jolt::HotRows{lookup, pc, mapped, live},                          \
                         jolt::Chunks{instruction, bytecode, ram, bits},                  \
                         jolt::RoundEq<F>{eq, eq + (1u << log_width), log_width},         \
                         stripes, sums);                                                  \
}                                                                                         \
extern "C" __global__ void booleanity_reduce__##suffix(                                   \
    const uint64_t *sums, uint32_t buckets, uint32_t stripes, F *out) {                   \
    booleanity::reduce(sums, buckets, stripes, out);                                      \
}                                                                                         \
extern "C" __global__ void booleanity_cycle__##suffix(                                    \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,    \
    uint32_t instruction, uint32_t bytecode, uint32_t ram, uint32_t bits,                 \
    const F *branches, const F *src, F *dst, uint32_t pairs, uint32_t width,              \
    uint32_t mode, F r, const F *gamma, uint32_t active, uint32_t need_one,               \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer, F *partials) {       \
    const jolt::Selectors<F> selectors{{lookup, pc, mapped, live},                        \
                                       {instruction, bytecode, ram, bits},                \
                                       branches, src, dst, 2*pairs, width, mode, r};      \
    const jolt::RoundEq<F> weights{eq + inner, eq + outer, log_width};                    \
    if (need_one) booleanity::cycle<true>(selectors, gamma, active, weights, partials);   \
    else booleanity::cycle<false>(selectors, gamma, active, weights, partials);           \
}

BOOLEANITY(jolt::Bn254Fr, bn254_fr)
BOOLEANITY(jolt::Fp128, fp128)
