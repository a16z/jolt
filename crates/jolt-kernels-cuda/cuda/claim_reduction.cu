#include "claim_reduction.cuh"
#include "jolt/instruction.cuh"

namespace {
using jolt::Columns;
using jolt::InstructionSums;

template <class F>
struct RegisterSums {
    jolt::SmallScalarAccumulator<F> rd{}, rs1{}, rs2{};

    __device__ void add(const jolt::TraceRow &row, F weight, F) {
        rd.add_product(weight, row.rd_write_value());
        rs1.add_product(weight, row.rs1_value());
        rs2.add_product(weight, row.rs2_value());
    }

    __device__ Columns<F, 3> reduce(F) const {
        return {{rd.reduce(), rs1.reduce(), rs2.reduce()}};
    }
};

template <class Sums, class F>
__device__ void build_q(const uint8_t *bytes, uint64_t live, const F *eq,
                        unsigned log_width, unsigned tiles, unsigned tile_rows,
                        F gamma, F gamma_sq, F radix, F *partials) {
    static_assert(jolt::SmallScalarAccumulator<F>::CAPACITY >= (1ull << 32));
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned width = 1u << log_width;
    if (index >= uint64_t(tiles) * width) return;
    // Adjacent threads read adjacent cycles at each high index.
    const unsigned first = (index >> log_width) * tile_rows;
    uint64_t cycle = uint64_t(first) * width + (index & (width - 1));
    if (cycle >= live) {
        partials[index] = F{};
        return;
    }
    const auto *rows = reinterpret_cast<const jolt::TraceRow *>(bytes);
    Sums sums;
    for (unsigned i = 0; i < tile_rows && cycle < live; ++i, cycle += width)
        sums.add(rows[cycle], eq[first + i], radix);
    partials[index] = sums.reduce(radix).combine(gamma, gamma_sq);
}

template <class F>
__device__ void reduce_q(unsigned width, unsigned tiles, F *partials) {
    const uint64_t low = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (low >= width) return;
    F sum = partials[low];
    for (unsigned tile = 1; tile < tiles; ++tile)
        sum = sum + partials[uint64_t(tile) * width + low];
    partials[low] = sum;
}

template <class Sums, class F>
__device__ void fold(const uint8_t *bytes, uint64_t live, const F *eq,
                     unsigned width, F radix, F *out) {
    const auto *rows = reinterpret_cast<const jolt::TraceRow *>(bytes);
    const uint64_t high = blockIdx.x;
    Sums sums;
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const uint64_t cycle = high * width + i;
        if (cycle >= live) break;
        sums.add(rows[cycle], eq[i], radix);
    }
    sums.reduce(radix).write_block_sum(out);
}
}

#define CLAIM_REDUCTION(F, suffix)                                                       \
    extern "C" __global__ void registers_q__##suffix(                                     \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t log_width,              \
        uint32_t tiles, uint32_t tile_rows, F gamma, F gamma_sq, F *partials) {           \
        build_q<RegisterSums<F>>(rows, live, eq, log_width, tiles, tile_rows,             \
                                 gamma, gamma_sq, F{}, partials);                         \
    }                                                                                    \
    extern "C" __global__ void instruction_q__##suffix(                                   \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t log_width,              \
        uint32_t tiles, uint32_t tile_rows, F gamma, F gamma_sq, F radix, F *partials) {  \
        build_q<InstructionSums<F>>(rows, live, eq, log_width, tiles, tile_rows,          \
                                    gamma, gamma_sq, radix, partials);                    \
    }                                                                                    \
    extern "C" __global__ void claim_q_reduce__##suffix(                                  \
        uint32_t width, uint32_t tiles, F *partials) {                                   \
        reduce_q(width, tiles, partials);                                                \
    }                                                                                    \
    extern "C" __global__ void registers_fold__##suffix(                                  \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t width, F *out) {        \
        fold<RegisterSums<F>>(rows, live, eq, width, F{}, out);                           \
    }                                                                                    \
    extern "C" __global__ void instruction_fold__##suffix(                                \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t width, F radix, F *out) { \
        fold<InstructionSums<F>>(rows, live, eq, width, radix, out);                     \
    }

CLAIM_REDUCTION(jolt::Bn254Fr, bn254_fr)
CLAIM_REDUCTION(jolt::Fp128, fp128)
