#include "booleanity.cuh"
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
        // Only instruction and bytecode are hot on every cycle. The host
        // recovers their zero buckets, including implicit padding.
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
}

#define BOOLEANITY(F, suffix)                                                              \
extern "C" __global__ void booleanity_clear__##suffix(uint32_t slots, uint64_t *sums) {    \
    const unsigned t = booleanity::tid();                                                  \
    if (t < slots) sums[t] = 0;                                                            \
}                                                                                         \
extern "C" __global__ void booleanity_scatter__##suffix(                                   \
    const uint64_t *lookup, const uint32_t *pc, const uint32_t *mapped, uint32_t live,     \
    uint32_t instruction, uint32_t bytecode, uint32_t ram, uint32_t bits, const F *eq,    \
    uint32_t log_width, uint32_t stripes, uint64_t *sums) {                               \
    booleanity::scatter(jolt::HotRows{lookup, pc, mapped, live},                           \
                         jolt::Chunks{instruction, bytecode, ram, bits},                   \
                         jolt::RoundEq<F>{eq, eq + (1u << log_width), log_width},           \
                         stripes, sums);                                                   \
}                                                                                         \
extern "C" __global__ void booleanity_reduce__##suffix(                                    \
    const uint64_t *sums, uint32_t buckets, uint32_t stripes, F *out) {                    \
    booleanity::reduce(sums, buckets, stripes, out);                                        \
}

BOOLEANITY(jolt::Bn254Fr, bn254_fr)
BOOLEANITY(jolt::Fp128, fp128)
