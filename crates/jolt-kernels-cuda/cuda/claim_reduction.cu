#include "claim_reduction.cuh"
#include "jolt/instruction.cuh"
#include "jolt/ram.cuh"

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
__device__ void build_q(jolt::TraceRows rows, uint64_t live, const F *eq,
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
__device__ void fold(jolt::TraceRows rows, uint64_t live, const F *eq,
                     unsigned width, F radix, F *out) {
    const uint64_t high = blockIdx.x;
    Sums sums;
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const uint64_t cycle = high * width + i;
        if (cycle >= live) break;
        sums.add(rows[cycle], eq[i], radix);
    }
    sums.reduce(radix).write_block_sum(out);
}

template <class F>
__device__ void add_delta(jolt::SmallScalarAccumulator<F> &sum, F weight,
                          uint64_t before, uint64_t after) {
    if (after >= before) sum.add_product(weight, after - before);
    else sum.add_product(-weight, before - after);
}

template <class F>
struct IncrementSums {
    jolt::SmallScalarAccumulator<F> ram{}, rd{};

    __device__ void add(const jolt::TraceRow &row, F weight, F) {
        if (row.store()) add_delta(ram, weight, row.ram_read_value(), row.ram_write_value());
        if (row.rd_index() != UINT32_MAX)
            add_delta(rd, weight, row.rd_pre_value(), row.rd_write_value());
    }

    __device__ Columns<F, 2> reduce(F) const {
        return {{ram.reduce(), rd.reduce()}};
    }
};

template <class F>
__device__ void increment_q(jolt::TraceRows rows, uint64_t live, const F *eq,
                            unsigned log_width, unsigned tiles, unsigned tile_rows, F *partials) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned width = 1u << log_width;
    if (index >= uint64_t(tiles) * width) return;
    const unsigned tile = index >> log_width;
    const unsigned low = index & (width - 1);
    const unsigned height = tiles * tile_rows;
    jolt::SmallScalarAccumulator<F> sums[4]{};
    for (unsigned i = 0; i < tile_rows; ++i) {
        const uint64_t high = tile * tile_rows + i;
        const uint64_t t = high * width + low;
        if (t >= live) break;
        const auto &row = rows[t];
        if (row.store()) {
            const auto before = row.ram_read_value(), after = row.ram_write_value();
            add_delta(sums[0], eq[high], before, after);
            add_delta(sums[1], eq[high + height], before, after);
        }
        if (row.rd_index() != UINT32_MAX) {
            const auto before = row.rd_pre_value(), after = row.rd_write_value();
            add_delta(sums[2], eq[high + 2ull * height], before, after);
            add_delta(sums[3], eq[high + 3ull * height], before, after);
        }
    }
#pragma unroll
    for (unsigned k = 0; k < 4; ++k)
        partials[(4ull * tile + k) * width + low] = sums[k].reduce();
}

template<class F>
struct AddressEq {
    const F *eq;
    unsigned log_width;

    __device__ F operator()(uint32_t word) const {
        const unsigned width = 1u << log_width;
        return eq[word & (width-1)] * eq[width + (word >> log_width)];
    }
};

// A tile is a contiguous strip of high indices. Each low-index thread
// reuses its address weight in all three cycle projections.
template<bool Cached, class F>
__device__ void ram_q(jolt::TraceRows rows, uint64_t live, uint64_t lowest, unsigned words,
                      AddressEq<F> address, unsigned log_width, unsigned tiles,
                      unsigned tile_rows, uint32_t *mapped, F *partials) {
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned width = 1u << log_width;
    if (index >= uint64_t(tiles) * width) return;
    const unsigned tile = index >> log_width;
    const unsigned low = index & (width-1);
    const unsigned first = tile * tile_rows;
    const F *suffix = address.eq + (1u << address.log_width) + (words >> address.log_width);
    jolt::Accumulator<F> sums[3]{};
    bool invalid = false;
    for (unsigned i = 0; i < tile_rows; ++i) {
        const unsigned high = first+i;
        const uint64_t t = uint64_t(high) * width + low;
        if (t >= live) break;
        uint32_t entry;
        if constexpr (Cached) {
            entry = mapped[t];
        } else {
            const auto access = jolt::ram_word(rows[t], lowest, words);
            invalid |= access.invalid;
            mapped[t] = entry = access.packed();
        }
        if (entry & 1) {
            const F h = address(entry >> 1);
#pragma unroll
            for (int k = 0; k < 3; ++k)
                sums[k].add_product(h, suffix[k * tiles * tile_rows + high]);
        }
    }
    F *dest = partials + uint64_t(tile) * (Cached ? 3 : 4) * width + low;
#pragma unroll
    for (int k = 0; k < 3; ++k) dest[k * width] = sums[k].reduce();
    if constexpr (!Cached) dest[3 * width] = invalid ? F::from_u64(1) : F{};
}

template<class F>
__device__ void ram_fold(const uint32_t *mapped, uint64_t live, AddressEq<F> address,
                         const F *prefix, unsigned width, F *out) {
    const uint64_t base = uint64_t(blockIdx.x) * width;
    jolt::Accumulator<F> sum{};
    for (unsigned i = threadIdx.x; i < width && base + i < live; i += blockDim.x) {
        const auto entry = mapped[base+i];
        if (entry & 1) sum.add_product(address(entry >> 1), prefix[i]);
    }
    const F value = jolt::block_sum(sum.reduce());
    if (threadIdx.x == 0) out[blockIdx.x] = value;
}

}

#define CLAIM_REDUCTION(F, suffix)                                                       \
    extern "C" __global__ void registers_q__##suffix(                                     \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t log_width,                                  \
        uint32_t tiles, uint32_t tile_rows, F gamma, F gamma_sq, F *partials) {           \
        build_q<RegisterSums<F>>({slots, ids, tails}, live, eq, log_width, tiles,        \
                                 tile_rows, gamma, gamma_sq, F{}, partials);             \
    }                                                                                    \
    extern "C" __global__ void instruction_q__##suffix(                                   \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t log_width,                                  \
        uint32_t tiles, uint32_t tile_rows, F gamma, F gamma_sq, F radix, F *partials) {  \
        build_q<InstructionSums<F>>({slots, ids, tails}, live, eq, log_width, tiles,     \
                                    tile_rows, gamma, gamma_sq, radix, partials);        \
    }                                                                                    \
    extern "C" __global__ void claim_q_reduce__##suffix(                                  \
        uint32_t width, uint32_t tiles, F *partials) {                                   \
        reduce_q(width, tiles, partials);                                                \
    }                                                                                    \
    extern "C" __global__ void registers_fold__##suffix(                                  \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t width, F *out) {                            \
        fold<RegisterSums<F>>({slots, ids, tails}, live, eq, width, F{}, out);           \
    }                                                                                    \
    extern "C" __global__ void instruction_fold__##suffix(                                \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t width, F radix, F *out) {                   \
        fold<InstructionSums<F>>({slots, ids, tails}, live, eq, width, radix, out);      \
    }                                                                                    \
    extern "C" __global__ void inc_q__##suffix(                                          \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t log_width,                                  \
        uint32_t tiles, uint32_t tile_rows, F *partials) {                               \
        increment_q({slots, ids, tails}, live, eq, log_width, tiles,                     \
                    tile_rows, partials);                                                \
    }                                                                                    \
    extern "C" __global__ void inc_fold__##suffix(                                       \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, const F *eq, uint32_t width, F *out) {                            \
        fold<IncrementSums<F>>({slots, ids, tails}, live, eq, width, F{}, out);          \
    }                                                                                    \
    extern "C" __global__ void ram_ra_q__##suffix(                                       \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, uint64_t lowest, uint32_t words,                                  \
        uint32_t log_addr, const F *eq, uint32_t log_width, uint32_t tiles,              \
        uint32_t tile_rows, uint32_t cached, uint32_t *mapped, F *partials) {            \
        const AddressEq<F> address{eq, log_addr};                                        \
        if (cached) ram_q<true>({slots, ids, tails}, live, lowest, words, address,       \
                                log_width, tiles, tile_rows, mapped, partials);          \
        else ram_q<false>({slots, ids, tails}, live, lowest, words, address, log_width,  \
                          tiles, tile_rows, mapped, partials);                           \
    }                                                                                    \
    extern "C" __global__ void ram_ra_fold__##suffix(                                    \
        const uint32_t *mapped, uint64_t live, const F *eq, uint32_t log_addr,           \
        const F *prefix, uint32_t width, F *out) {                                       \
        ram_fold(mapped, live, AddressEq<F>{eq, log_addr}, prefix, width, out);          \
    }

CLAIM_REDUCTION(jolt::Bn254Fr, bn254_fr)
CLAIM_REDUCTION(jolt::Fp128, fp128)
