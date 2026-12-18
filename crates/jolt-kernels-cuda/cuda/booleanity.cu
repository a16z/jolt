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
    const unsigned step = blockDim.x * gridDim.x;
    const unsigned buckets = chunks.columns() << chunks.bits;
    if constexpr (F::LIMBS == 2) {
        if (chunks.bits == 4 && chunks.instruction == 32 && buckets <= 48*16) {
            // Up to 8 rows per thread. Accumulate 16-bit digits in native
            // shared atomics, combining them into 32-bit halves at flush.
            __shared__ unsigned bins[8*48*16];
            for (unsigned i = threadIdx.x; i < 8*buckets; i += blockDim.x) bins[i] = 0;
            __syncthreads();
            for (uint64_t t = tid(); t < rows.live; t += step) {
                const F weight = eq(t);
                auto add = [&](unsigned key) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        atomicAdd(bins + key + i*buckets, unsigned(weight.w[i/4] >> (16*(i%4))) & 65535);
                };
                const auto packed = jolt::lookup_index(rows.lookup, t);
#pragma unroll 4
                for (unsigned col = 0; col < 32; ++col) {
                    const unsigned digit = unsigned(packed >> (124 - 4*col)) & 15;
                    if (digit) add(16*col + digit);
                }
                for (unsigned col = 32; col < chunks.columns(); ++col) {
                    const auto digit = rows.get(chunks, col, t);
                    if (digit.hot && (digit.value || col >= 32 + chunks.bytecode))
                        add(16*col + digit.value);
                }
            }
            __syncthreads();
            auto *out = reinterpret_cast<unsigned long long *>(sums);
            const unsigned offset = (blockIdx.x & (stripes - 1)) * buckets;
            for (unsigned i = threadIdx.x; i < buckets; i += blockDim.x) {
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const uint64_t lo = bins[i + (2*j)*buckets], hi = bins[i + (2*j+1)*buckets];
                    if (lo || hi) atomicAdd(out + offset + i + j*buckets*stripes, lo + (hi << 16));
                }
            }
            return;
        }
    }
    const unsigned offset = ((tid() / 32) & (stripes - 1)) * buckets;
    for (uint64_t t = tid(); t < rows.live; t += step) {
        const F weight = eq(t);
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
        auto accumulate = [&](unsigned col, F lo, F hi) {
            if (col >= active) return;
            const F rho = gamma[col];
            const F delta = hi - lo;
            q0.add_product(lo, lo - rho);
            qinf.add_product(delta, delta);
            if constexpr (NEED_ONE) q1.add_product(hi, hi - rho);
        };
        unsigned col = 0;
        if (selectors.grouped()) {
            for (; col < selectors.chunks.instruction; col += 4) {
                F lo[4]{}, hi[4]{};
                selectors.instruction_four(col, 2*t, lo);
                selectors.instruction_four(col, 2*t+1, hi);
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) accumulate(col + i, lo[i], hi[i]);
            }
        }
        for (; col < selectors.chunks.columns(); ++col) {
            accumulate(col, selectors.value(col, 2*t), selectors.value(col, 2*t+1));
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
