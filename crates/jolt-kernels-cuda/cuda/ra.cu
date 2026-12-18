#include "ra.cuh"
#include "jolt/one_hot.cuh"
#include "jolt/rounds.cuh"

namespace {
template<class F>
struct Quadratic {
    F zero, one, leading;

    __device__ F next() const {
        const F x = one + leading;
        return x + x - zero;
    }
};

template<class F>
__device__ Quadratic<F> product(F a, F b, F c, F d) {
    return {a * c, b * d, (b - a) * (d - c)};
}

template<class F>
__device__ void quartics(const jolt::Selectors<F> &s, unsigned active,
                         jolt::RoundEq<F> eq, F *out) {
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    F q[5]{};
    if (pair < s.len / 2) {
        // Each pair of selectors has a constant second difference. Extrapolate
        // its values at two and three before multiplying the two quadratics.
#pragma unroll 1
        for (unsigned col = 0; col < s.chunks.columns(); col += 4) {
            F lo[4]{}, hi[4]{};
            if (s.grouped()) {
                s.instruction_four(col, 2 * pair, lo);
                s.instruction_four(col, 2 * pair + 1, hi);
            } else {
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    lo[i] = s.value(col + i, 2 * pair);
                    hi[i] = s.value(col + i, 2 * pair + 1);
                }
            }
            if (col / 4 >= active) continue;
            auto a = product(lo[0], hi[0], lo[1], hi[1]);
            auto b = product(lo[2], hi[2], lo[3], hi[3]);
            q[0] = q[0] + a.zero * b.zero;
            q[1] = q[1] + a.one * b.one;
            q[4] = q[4] + a.leading * b.leading;
#pragma unroll
            for (unsigned i = 2; i < 4; ++i) {
                a = {a.one, a.next(), a.leading};
                b = {b.one, b.next(), b.leading};
                q[i] = q[i] + a.one * b.one;
            }
        }
        const F weight = eq(pair);
#pragma unroll
        for (auto &value : q) value = value * weight;
    }
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) jolt::partial(q[i], i, out);
}

template<class F>
__device__ void ram(const jolt::Selectors<F> &s, jolt::RoundEq<F> eq, F *out) {
    const unsigned n = s.chunks.ram;
    if (n == 4) return quartics(s, 1, eq, out);
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    // MAX_RAM_FACTORS in ra.rs bounds n, so q holds all n + 1 partials.
    F q[9]{};
    if (pair < s.len / 2) {
        const F weight = eq(pair);
#pragma unroll
        for (auto &value : q) value = weight;
#pragma unroll 1
        for (unsigned col = 0; col < n; ++col) {
            F t = s.value(col, 2 * pair);
            const F slope = s.value(col, 2 * pair + 1) - t;
#pragma unroll
            for (unsigned i = 0; i < 9; ++i) {
                if (i <= n) q[i] = q[i] * (i == n ? slope : t);
                t = t + slope;
            }
        }
    }
#pragma unroll
    for (unsigned i = 0; i < 9; ++i)
        if (i <= n) jolt::partial(q[i], i, out);
}
}

#define RA(F, suffix)                                                                   \
extern "C" __global__ void instruction_ra__##suffix(                                     \
    const uint64_t *lookup, uint32_t live, uint32_t columns, uint32_t bits,             \
    uint32_t active, const F *branches, const F *src, F *dst, uint32_t len,             \
    uint32_t width, uint32_t mode, F r, const F *eq, uint32_t inner,                    \
    uint32_t outer, uint32_t log_width, F *out) {                                      \
    const jolt::HotRows rows{lookup, nullptr, nullptr, live};                           \
    const jolt::Chunks chunks{columns, 0, 0, bits};                                    \
    quartics<F>({rows, chunks, branches, src, dst, len, width, mode, r},                \
                active, {eq + inner, eq + outer, log_width}, out);                     \
}                                                                                      \
extern "C" __global__ void ram_virtual__##suffix(                                       \
    const uint32_t *words, uint32_t live, uint32_t columns, uint32_t bits,             \
    const F *branches, const F *src, F *dst, uint32_t len, uint32_t width,             \
    uint32_t mode, F r, const F *eq, uint32_t inner, uint32_t outer,                   \
    uint32_t log_width, F *out) {                                                      \
    const jolt::HotRows rows{nullptr, nullptr, words, live};                            \
    const jolt::Chunks chunks{0, 0, columns, bits};                                     \
    ram<F>({rows, chunks, branches, src, dst, len, width, mode, r},                     \
           {eq + inner, eq + outer, log_width}, out);                                  \
}

RA(jolt::Bn254Fr, bn254_fr)
RA(jolt::Fp128, fp128)
