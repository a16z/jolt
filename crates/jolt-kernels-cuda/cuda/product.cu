#include "product.cuh"
#include "jolt/instruction.cuh"
#include "jolt/rounds.cuh"

namespace product {
using jolt::TraceRow;

__device__ bool successor(const TraceRow *rows, uint64_t live, bool next_noop, uint64_t t) {
    if (t + 1 < live) return rows[t + 1].is_noop();
    return t >= live || next_noop;
}

struct Row {
    jolt::Operands op;
    bool branch, noop, next_noop;

    template<class F>
    __device__ void factors(const F *w, F &left, F &right) const {
        jolt::SmallScalarAccumulator<F> a{}, b{};
        a.add_product(w[0], op.left_input);
        a.add_product(w[1], op.lookup_output);
        left = a.reduce() + w[3];
        b.add_product(w[0], uint64_t(op.right_input_abs));
        b.add_product(w[4], uint64_t(op.right_input_abs >> 64));
        right = b.reduce();
        if (op.right_input_negative) right = -right;
        if (branch) right = right + w[1];
        if (noop != next_noop) right = next_noop ? right + w[2] : right - w[2];
    }
};

__device__ Row extract(const uint8_t *bytes, uint64_t live, bool next_noop, uint64_t t) {
    const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
    if (t >= live) return {{}, false, true, true};
    const auto &r = rows[t];
    return {jolt::operands(r), r.is_branch(), r.is_noop(), successor(rows, live, next_noop, t)};
}

template<class F>
__device__ void uniskip(const uint8_t *bytes, uint64_t live, bool next_noop, unsigned cycles,
                        const F *weights, const F *eq, unsigned width, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    Row row = extract(bytes, live, next_noop, t);
    F w = t < cycles ? eq[t % width] * eq[width + t / width] : F{};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        F left, right;
        row.factors(weights + 5*i, left, right);
        jolt::partial(w * left * right, i, out);
    }
}

template<class F>
__device__ void tables(const uint8_t *bytes, uint64_t live, bool next_noop,
                       unsigned pairs, const F *weights, unsigned width,
                       F *bound, jolt::RoundEq<F> eq, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4]{};
    if (t < pairs) {
#pragma unroll
        for (int bit = 0; bit < 2; ++bit) {
            for (unsigned j = 0; j < width; ++j) {
                F left, right;
                extract(bytes, live, next_noop, (2*t + bit)*width + j)
                    .factors(weights + 5*j, left, right);
                v[2*bit] = v[2*bit] + left;
                v[2*bit+1] = v[2*bit+1] + right;
            }
        }
    }
    jolt::endpoints(v, t, pairs, bound, eq, out);
}

// The instruction prefix fold visits the same rows at the same point.
// Retain the five additional flags for the product's opening claims.
template<class F>
__device__ void fold(const uint8_t *bytes, uint64_t live, bool next_noop,
                     const F *eq, unsigned width, F radix, F *out) {
    const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
    jolt::InstructionSums<F> sums;
    jolt::Columns<F, 5> flags{};
    for (uint64_t i = threadIdx.x; i < width; i += blockDim.x) {
        const uint64_t t = uint64_t(blockIdx.x) * width + i;
        const F w = eq[i];
        if (t >= live) {
            flags.values[0] = flags.values[0] + w;
            flags.values[3] = flags.values[3] + w;
            continue;
        }
        const auto &row = rows[t];
        sums.add(row, w, radix);
        const unsigned circuit = row.read<uint32_t>(TraceRow::meta);
        if (row.is_noop()) flags.values[0] = flags.values[0] + w;
        if (circuit & write_flag) flags.values[1] = flags.values[1] + w;
        if (row.is_branch()) flags.values[2] = flags.values[2] + w;
        if (successor(rows, live, next_noop, t)) flags.values[3] = flags.values[3] + w;
        if (circuit & virtual_flag) flags.values[4] = flags.values[4] + w;
    }
    sums.reduce(radix).template write_block_sum<10>(out);
    flags.template write_block_sum<10>(out + 5);
}
}

#define PRODUCT(F, suffix)                                                                  \
extern "C" __global__ void product_uniskip__##suffix(                                       \
    const uint8_t *rows, uint64_t live, uint32_t next, uint32_t cycles, const F *weights,    \
    const F *eq, uint32_t width, F *out) {                                                   \
    product::uniskip(rows, live, next, cycles, weights, eq, width, out);                      \
}                                                                                            \
extern "C" __global__ void product_tables__##suffix(                                         \
    const uint8_t *rows, uint64_t live, uint32_t next, uint32_t pairs, const F *weights,   \
    uint32_t width, uint32_t write, F *bound, const F *eq, uint32_t log_width,             \
    uint32_t inner, uint32_t outer, F *out) {                                              \
    product::tables(rows, live, next, pairs, weights, width, write ? bound : nullptr,      \
                    jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, out);             \
}                                                                                            \
extern "C" __global__ void product_fold__##suffix(                                           \
    const uint8_t *rows, uint64_t live, uint32_t next, const F *eq, uint32_t width,          \
    F radix, F *out) {                                                                      \
    product::fold(rows, live, next, eq, width, radix, out);                                  \
}

PRODUCT(jolt::Bn254Fr, bn254_fr)
PRODUCT(jolt::Fp128, fp128)
