#include "product.cuh"
#include "jolt/instruction.cuh"
#include "jolt/rounds.cuh"

namespace product {
using jolt::TraceRow;

__device__ bool successor(jolt::TraceRows rows, uint64_t live, bool next_noop, uint64_t t) {
    if (t + 1 < live) return rows[t + 1].is_noop();
    return t >= live || next_noop;
}

struct Row {
    jolt::Operands op;
    bool branch, noop, next_noop;

    // CUDA 12.8 ptxas for sm_120 corrupts the high limb of the first
    // BN254 left factor when both uniskip nodes are inlined together.
    template<class F>
    __device__ __noinline__ void factors(const F *w, F &left, F &right) const {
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

__device__ Row extract(jolt::TraceRows rows, uint64_t live, bool next_noop, uint64_t t) {
    if (t >= live) return {{}, false, true, true};
    const auto &r = rows[t];
    return {jolt::operands(r), r.is_branch(), r.is_noop(), successor(rows, live, next_noop, t)};
}

template<class F>
__device__ void uniskip(jolt::TraceRows rows, uint64_t live, bool next_noop, unsigned cycles,
                        const F *weights, const F *eq, unsigned width, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    Row row = extract(rows, live, next_noop, t);
    const bool shared_outer = width % blockDim.x == 0;
    F w = t < cycles ? eq[t % width] : F{};
    if (t < cycles && !shared_outer) w = w * eq[width + t / width];
    using Partial = decltype(jolt::Accumulator<F>::sum);
    __shared__ Partial partials[32][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        F left, right;
        row.factors(weights + 5*i, left, right);
        // One product per lane fits the wide accumulator through the
        // whole block. Reduce once, before applying the common outer factor.
        jolt::Accumulator<F> acc{};
        acc.add_product(left, w * right);
#pragma unroll
        for (int step = 16; step > 0; step /= 2) {
            Partial peer;
#pragma unroll
            for (int j = 0; j < 2*F::LIMBS + 1; ++j)
                peer.w[j] = __shfl_down_sync(0xffffffffu, acc.sum.w[j], step);
            acc.sum.merge(peer);
        }
        if (threadIdx.x % 32 == 0) partials[threadIdx.x/32][i] = acc.sum;
    }
    __syncthreads();
    const unsigned node = threadIdx.x;
    if (node < 2) {
        Partial total = partials[0][node];
        for (unsigned warp = 1; warp < blockDim.x/32; ++warp)
            total.merge(partials[warp][node]);
        F value = F::reduce_products(total);
        if (shared_outer && t < cycles) value = value * eq[width + t/width];
        out[uint64_t(node)*gridDim.x + blockIdx.x] = value;
    }
}

template<class F>
__device__ void tables(jolt::TraceRows rows, uint64_t live, bool next_noop,
                       unsigned pairs, const F *weights, unsigned width,
                       F *bound, jolt::RoundEq<F> eq, bool need_one, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4]{};
    if (t < pairs) {
#pragma unroll
        for (int bit = 0; bit < 2; ++bit) {
            for (unsigned j = 0; j < width; ++j) {
                F left, right;
                extract(rows, live, next_noop, (2*t + bit)*width + j)
                    .factors(weights + 5*j, left, right);
                v[2*bit] = v[2*bit] + left;
                v[2*bit+1] = v[2*bit+1] + right;
            }
        }
    }
    jolt::endpoints(v, t, pairs, bound, eq, need_one, out);
}

// The instruction prefix fold visits the same rows at the same point.
// Retain the five additional flags for the product's opening claims.
template<class F>
__device__ void fold(jolt::TraceRows rows, uint64_t live, bool next_noop,
                     const F *eq, unsigned width, F radix, F *out) {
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
        const unsigned circuit = row.read<uint32_t, TraceRow::meta>();
        if (row.is_noop()) flags.values[0] = flags.values[0] + w;
        if (circuit & write_flag) flags.values[1] = flags.values[1] + w;
        if (row.is_branch()) flags.values[2] = flags.values[2] + w;
        if (successor(rows, live, next_noop, t)) flags.values[3] = flags.values[3] + w;
        if (circuit & virtual_flag) flags.values[4] = flags.values[4] + w;
    }
    const auto instruction = sums.reduce(radix);
    jolt::Columns<F, 10> columns;
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
        columns.values[i] = instruction.values[i];
        columns.values[i + 5] = flags.values[i];
    }
    columns.write_block_sum(out);
}
}

#define PRODUCT(F, suffix)                                                                  \
extern "C" __global__ void product_uniskip__##suffix(                                       \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                         \
    uint64_t live, uint32_t next, uint32_t cycles, const F *weights,                         \
    const F *eq, uint32_t width, F *out) {                                                   \
    product::uniskip({slots, ids, tails}, live, next, cycles, weights, eq, width, out);      \
}                                                                                            \
extern "C" __global__ void product_tables__##suffix(                                         \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                         \
    uint64_t live, uint32_t next, uint32_t pairs, const F *weights,                          \
    uint32_t width, uint32_t write, F *bound, const F *eq, uint32_t log_width,             \
    uint32_t inner, uint32_t outer, uint32_t need_one, F *out) {                           \
    product::tables({slots, ids, tails}, live, next, pairs, weights, width,                  \
                    write ? bound : nullptr,                                                 \
                    jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, need_one, out);   \
}                                                                                            \
extern "C" __global__ void product_fold__##suffix(                                           \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                         \
    uint64_t live, uint32_t next, const F *eq, uint32_t width,                               \
    F radix, F *out) {                                                                      \
    product::fold({slots, ids, tails}, live, next, eq, width, radix, out);                   \
}

PRODUCT(jolt::Bn254Fr, bn254_fr)
PRODUCT(jolt::Fp128, fp128)
