#include "shift.cuh"
#include "jolt/trace_row.cuh"
#include <jolt/field/accum.cuh>
#include <jolt/warp.cuh>

namespace {
template <class F>
struct OuterSum {
    jolt::SmallScalarAccumulator<F> upc{}, pc{};
    static_assert(decltype(upc)::CAPACITY >= (1ull << 32));
    F is_virtual{}, first{};

    __device__ void add(const jolt::TraceRow &row, F weight) {
        upc.add_product(weight, row.upc());
        pc.add_product(weight, row.pc());
        if (row.is_virtual()) is_virtual = is_virtual + weight;
        if (row.is_first_in_sequence()) first = first + weight;
    }

    __device__ F combine(F gamma, F gamma_sq, F gamma_cu) const {
        return upc.reduce() + gamma * pc.reduce() + gamma_sq * is_virtual + gamma_cu * first;
    }
};

template <class F>
__device__ void build_q(const uint8_t *bytes, uint64_t live, const F *suffix,
                        unsigned log_width, unsigned tiles, unsigned tile_rows,
                        F gamma, F gamma_sq, F gamma_cu, F gamma_fourth, F *partials) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned width = 1u << log_width;
    if (index >= uint64_t(tiles) * width) return;
    const uint64_t first = (index >> log_width) * tile_rows;
    uint64_t cycle = first * width + (index & (width - 1));
    const auto *rows = reinterpret_cast<const jolt::TraceRow *>(bytes);
    OuterSum<F> a, b;
    F c{}, d{};
    // Padding is the default row: both PCs, both circuit flags and 1-noop vanish.
    for (unsigned i = 0; i < tile_rows && cycle < live; ++i, cycle += width) {
        const auto &row = rows[cycle];
        const F *s = suffix + 4 * (first + i);
        a.add(row, s[0]);
        b.add(row, s[1]);
        if (!row.is_noop()) {
            c = c + s[2];
            d = d + s[3];
        }
    }
    partials[4 * index] = a.combine(gamma, gamma_sq, gamma_cu);
    partials[4 * index + 1] = b.combine(gamma, gamma_sq, gamma_cu);
    partials[4 * index + 2] = gamma_fourth * c;
    partials[4 * index + 3] = gamma_fourth * d;
}

template <class F>
__device__ void reduce_q(unsigned width, unsigned tiles, F *partials) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = uint64_t(width) * 4;
    if (index >= stride) return;
    F sum = partials[index];
    for (unsigned tile = 1; tile < tiles; ++tile)
        sum = sum + partials[tile * stride + index];
    partials[index] = sum;
}

template <class F>
__device__ void fold(const uint8_t *bytes, uint64_t live, const F *eq,
                     unsigned width, F *out) {
    const auto *rows = reinterpret_cast<const jolt::TraceRow *>(bytes);
    const uint64_t high = blockIdx.x;
    OuterSum<F> outer;
    F noop{};
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const uint64_t cycle = high * width + i;
        if (cycle < live) outer.add(rows[cycle], eq[i]);
        if (cycle >= live || rows[cycle].is_noop()) noop = noop + eq[i];
    }
    F a = jolt::block_sum(outer.upc.reduce());
    F b = jolt::block_sum(outer.pc.reduce());
    F c = jolt::block_sum(outer.is_virtual);
    F d = jolt::block_sum(outer.first);
    F e = jolt::block_sum(noop);
    if (threadIdx.x == 0) {
        out[5 * high] = a;
        out[5 * high + 1] = b;
        out[5 * high + 2] = c;
        out[5 * high + 3] = d;
        out[5 * high + 4] = e;
    }
}
}

#define SHIFT(F, suffix)                                                                 \
    extern "C" __global__ void shift_q__##suffix(                                         \
        const uint8_t *rows, uint64_t live, const F *weights, uint32_t log_width,        \
        uint32_t tiles, uint32_t tile_rows, F gamma, F gamma_sq, F gamma_cu,              \
        F gamma_fourth, F *partials) {                                                   \
        build_q(rows, live, weights, log_width, tiles, tile_rows, gamma, gamma_sq,        \
                gamma_cu, gamma_fourth, partials);                                       \
    }                                                                                    \
    extern "C" __global__ void shift_q_reduce__##suffix(                                  \
        uint32_t width, uint32_t tiles, F *partials) {                                   \
        reduce_q(width, tiles, partials);                                                \
    }                                                                                    \
    extern "C" __global__ void shift_fold__##suffix(                                      \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t width, F *out) {        \
        fold(rows, live, eq, width, out);                                                \
    }

SHIFT(jolt::Bn254Fr, bn254_fr)
SHIFT(jolt::Fp128, fp128)
