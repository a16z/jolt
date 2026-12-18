#include "outer.cuh"
#include <jolt/field/accum.cuh>
#include "jolt/rounds.cuh"

namespace outer {
using jolt::TraceRow;
using i128 = __int128;

__device__ Row extract(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                       uint64_t next_bits, uint64_t cycle) {
    const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
    if (cycle + 1 < live) {
        const auto &next = rows[cycle + 1];
        next_upc = next.upc();
        next_bits = uint64_t(next.read<uint32_t>(TraceRow::meta)) << 32 | next.pc();
    }
    return Row(cycle < live ? rows[cycle] : padding, next_upc, next_bits);
}

template<class F>
__device__ void add(jolt::SmallScalarAccumulator<F> &sum, F weight, i128 x) {
    sum.add_product(x < 0 ? -weight : weight, uint64_t(x < 0 ? -x : x));
}

// The first bit selects a stream. After binding it, each wire has one
// pair of precombined coefficients per cycle offset, for the union of
// the streams' nonzero entries. At most 2*wires*32 terms per accumulator.
template<int forms_per_row, class F>
__device__ void evaluate(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                         uint64_t next_bits, uint64_t start, unsigned count,
                         const F *weights, F *v) {
    jolt::SmallScalarAccumulator<F> sums[forms_per_row]{};
    for (unsigned j = 0; j < count; ++j) {
        const Row row = extract(bytes, live, next_upc, next_bits, start + j);
#pragma unroll
        for (int form = 0; form < forms_per_row; ++form) {
            const unsigned mask = (forms_per_row == 4 ? 1u : 5u) << form;
#pragma unroll
            for (int i = 0; i < wires; ++i) {
                if (forms[i] & mask) {
                    const auto *w = weights + 2 * ((j*wires + i)*forms_per_row + form);
                    add(sums[form], w[0], row.lo[i]);
                    if (row.hi[i]) add(sums[form], w[1], row.hi[i]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < forms_per_row; ++i) v[i] = sums[i].reduce();
}

template<class F>
__device__ void tables(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                       uint64_t next_bits, unsigned pairs, const F *weights,
                       unsigned width, F *bound, jolt::RoundEq<F> eq, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4];
    if (t < pairs) {
        if (width == 1) {
            evaluate<4>(bytes, live, next_upc, next_bits, t, 1, weights, v);
        } else {
#pragma unroll
            for (int bit = 0; bit < 2; ++bit)
                evaluate<2>(bytes, live, next_upc, next_bits, t*width + bit*(width/2),
                            width/2, weights, v + 2*bit);
        }
    }
    jolt::endpoints(v, t, pairs, bound, eq, out);
}

template<class F>
__device__ void uniskip(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                        uint64_t next_bits, unsigned cycles, const F *eq,
                        unsigned width, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    using Partial = decltype(jolt::SmallScalarAccumulator<F>::sum);
    __shared__ Partial partials[32][domain-1];
    // Both sizes are powers of two, so wide inner tables keep the
    // outer factor constant across a whole block.
    const bool shared_outer = width >= blockDim.x;
    int a0[domain]{}, a1[domain]{};
    i128 b0[domain]{}, b1[domain]{}, top[domain]{};
    F w[5]{};
    if (t < cycles) {
        extract(bytes, live, next_upc, next_bits, t).groups(a0, a1, b0, b1, top);
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            w[i] = eq[i*width + t%width];
            if (!shared_outer) w[i] = w[i] * eq[5*width + t/width];
        }
    }
    // Same integer bound as optimized::spartan_outer::extended_products.
    // Each half-product fits in 105 bits. Carry the lower half's signed
    // high limb into the upper half before weighting its two limbs.
#pragma unroll
    for (int node = 0; node < domain-1; ++node) {
        int x = 0, y = 0;
        i128 u = 0, v = 0, h = 0;
#pragma unroll
        for (int i = 0; i < domain; ++i) {
            const int c = extension[node][i];
            x += c * a0[i];
            y += c * a1[i];
            u += c * b0[i];
            v += c * b1[i];
            h += c * top[i];
        }
        u *= x;
        v *= y;
        h = h * y + (v >> 64);
        jolt::SmallScalarAccumulator<F> sum{};
        sum.add_product(w[0], uint64_t(u));
        add(sum, w[1], u >> 64);
        sum.add_product(w[2], uint64_t(v));
        sum.add_product(w[3], uint64_t(h));
        add(sum, w[4], h >> 64);
        // At most five products per lane per node, well below the
        // accumulator capacity even after merging the entire block.
#pragma unroll
        for (int step = 16; step > 0; step /= 2) {
            Partial peer;
#pragma unroll
            for (int i = 0; i < F::LIMBS + 2; ++i)
                peer.w[i] = __shfl_down_sync(0xffffffffu, sum.sum.w[i], step);
            sum.sum.merge(peer);
        }
        if (threadIdx.x % 32 == 0) partials[threadIdx.x/32][node] = sum.sum;
    }
    __syncthreads();
    const unsigned node = threadIdx.x;
    if (node < domain-1) {
        Partial total = partials[0][node];
        for (unsigned warp = 1; warp < blockDim.x/32; ++warp)
            total.merge(partials[warp][node]);
        F value = F::reduce_scalar(total);
        if (shared_outer) value = value * eq[5*width + t/width];
        out[uint64_t(node)*gridDim.x + blockIdx.x] = value;
    }
}

template<int groups, class F>
__device__ void openings(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                         uint64_t next_bits, unsigned cycles, const F *eq,
                         unsigned width, F *out) {
    if constexpr (groups > 1) {
        static_assert((wires - 1) % groups == 0);
        constexpr int columns = (wires - 1) / groups;
        const unsigned blocks = cycles / width;
        const unsigned group = blockIdx.x / blocks;
        const unsigned block = blockIdx.x % blocks;
        // One group fits in registers. Keep the outer weight fixed and
        // apply it only after reducing the entire inner table.
        jolt::SmallScalarAccumulator<F> sums[columns]{};
#pragma unroll
        for (int g = 0; g < groups; ++g) {
            if (group != g) continue;
            for (unsigned j = threadIdx.x; j < width; j += blockDim.x) {
                const auto row = extract(bytes, live, next_upc, next_bits, uint64_t(block)*width+j);
                F w = eq[j], high = eq[width + j];
#pragma unroll
                for (int i = 0; i < columns; ++i) {
                    const int wire = 1 + columns * g + i;
                    add(sums[i], w, row.lo[wire]);
                    if (row.hi[wire]) add(sums[i], high, row.hi[wire]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < columns; ++i) {
            F sum = jolt::block_sum(sums[i].reduce());
            if (threadIdx.x == 0)
                out[uint64_t(group*columns+i)*blocks + block] = sum * eq[2*width + block];
        }
        return;
    }
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto row = extract(bytes, live, next_upc, next_bits, t);
    F outer = t < cycles ? eq[2*width + t/width] : F{};
    F w = eq[t%width] * outer, high = eq[width + t%width] * outer;
#pragma unroll
    for (int i = 1; i < wires; ++i) {
        jolt::SmallScalarAccumulator<F> sum{};
        add(sum, w, row.lo[i]);
        if (row.hi[i]) add(sum, high, row.hi[i]);
        jolt::partial(sum.reduce(), i-1, out);
    }
}

}

#define OUTER(F, suffix)                                                                   \
extern "C" __global__ void outer_tables__##suffix(                                         \
    const uint8_t *rows, uint64_t live, uint64_t upc, uint64_t bits, uint32_t pairs,       \
    const F *weights, uint32_t width, uint32_t write, F *bound, const F *eq,               \
    uint32_t log_width, uint32_t inner, uint32_t outer, F *out) {                          \
    outer::tables(rows, live, upc, bits, pairs, weights, width, write ? bound : nullptr,   \
                  jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, out);               \
}                                                                                          \
extern "C" __global__ void outer_uniskip__##suffix(                                        \
    const uint8_t *rows, uint64_t live, uint64_t upc, uint64_t bits, uint32_t cycles,      \
    const F *eq, uint32_t width, F *out) {                                                 \
    outer::uniskip(rows, live, upc, bits, cycles, eq, width, out);                          \
}                                                                                          \
extern "C" __global__ void outer_openings__##suffix(                                       \
    const uint8_t *rows, uint64_t live, uint64_t upc, uint64_t bits, uint32_t cycles,      \
    const F *eq, uint32_t width, F *out) {                                                 \
    outer::openings<outer::suffix##_groups>(rows, live, upc, bits, cycles, eq, width, out); \
}                                                                                          \
extern "C" __global__ void outer_round__##suffix(                                          \
    const F *tables, uint32_t pairs, F challenge, F *bound,                                \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer, F *out) {             \
    jolt::round(tables, pairs, challenge, bound,                                           \
                jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, out);                  \
}                                                                                          \
extern "C" __global__ void outer_reduce__##suffix(                                         \
    const F *partials, uint32_t blocks, F *out) {                                          \
    jolt::reduce(partials, blocks, out);                                                  \
}

OUTER(jolt::Bn254Fr, bn254_fr)
OUTER(jolt::Fp128, fp128)
