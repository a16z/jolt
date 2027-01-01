#include "jolt/outer.cuh"

namespace outer {
// The first bit selects a stream. After binding it, each wire has one
// pair of precombined coefficients per cycle offset, for the union of
// the streams' nonzero entries. At most 2*wires*32 terms per accumulator.
template<int forms_per_row, class F>
__device__ void evaluate(jolt::TraceRows rows, uint64_t live, uint64_t next_upc,
                         uint64_t next_bits, uint64_t start, unsigned count,
                         const F *weights, F *v) {
    jolt::SmallScalarAccumulator<F> sums[forms_per_row]{};
    for (unsigned j = 0; j < count; ++j) {
        const Row row = extract(rows, live, next_upc, next_bits, start + j);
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
__device__ void tables(jolt::TraceRows rows, uint64_t live, uint64_t next_upc,
                       uint64_t next_bits, unsigned pairs, const F *weights,
                       unsigned width, F *bound, jolt::RoundEq<F> eq, bool need_one, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4];
    if (t < pairs) {
        if (width == 1) {
            evaluate<4>(rows, live, next_upc, next_bits, t, 1, weights, v);
        } else {
#pragma unroll
            for (int bit = 0; bit < 2; ++bit)
                evaluate<2>(rows, live, next_upc, next_bits, t*width + bit*(width/2),
                            width/2, weights, v + 2*bit);
        }
    }
    jolt::endpoints(v, t, pairs, bound, eq, need_one, out);
}

// The generated forms mark at most 14 Boolean inputs to Az. The two
// 7-bit tables split its affine sum, with the constant in the low half.
constexpr int coefficients = 8*wires;
constexpr int guard_entries = 2*128;
static_assert(coefficients + 2*guard_entries + 1024*sizeof(uint16_t)/sizeof(Fp128) <= 1024);

template<class F>
__device__ void cache_rows(jolt::TraceRows rows, uint64_t live, uint64_t next_upc,
                           uint64_t next_bits, unsigned pairs, F *cache, F *bz,
                           jolt::RoundEq<F> eq, bool need_one, F *out) {
    const uint64_t t = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    F *lut = cache + coefficients;
    if (t < guard_entries) {
        const unsigned pattern = t < 128 ? t : (t-128) << 7;
#pragma unroll
        for (int stream = 0; stream < 2; ++stream) {
            F a = t < 128 ? cache[4*stream] : F{};
            unsigned bit = 1;
#pragma unroll
            for (int i = 1; i < wires; ++i) {
                if (!(forms[i] & 5)) continue;
                if (pattern & bit) a = a + cache[8*i+4*stream];
                bit *= 2;
            }
            lut[2*t+stream] = a;
        }
    }
    F v[4]{};
    if (t < pairs) {
        const auto row = extract(rows, live, next_upc, next_bits, t);
        unsigned bits = 0, bit = 1;
#pragma unroll
        for (int i = 1; i < wires; ++i) {
            if (!(forms[i] & 5)) continue;
            if (row.lo[i]) bits |= bit;
            bit *= 2;
        }
        reinterpret_cast<uint16_t *>(lut + 2*guard_entries)[t] = bits;
#pragma unroll
        for (int stream = 0; stream < 2; ++stream) {
            const auto *w = cache + 4*stream;
            F a = w[0];
            jolt::SmallScalarAccumulator<F> b{};
#pragma unroll
            for (int i = 0; i < wires; ++i) {
                if (i && (forms[i] & (1u << (2*stream))) && row.lo[i]) a = a + w[8*i];
                if (forms[i] & (2u << (2*stream))) {
                    add(b, w[8*i+2], row.lo[i]);
                    if (row.hi[i]) add(b, w[8*i+3], row.hi[i]);
                }
            }
            v[2*stream] = a;
            bz[2*t+stream] = v[2*stream+1] = b.reduce();
        }
    }
    jolt::endpoints<F>(v, t, pairs, nullptr, eq, need_one, out);
}

template<class F>
__device__ void cached_bind(const F *cache, unsigned pairs, F r, F *data,
                            jolt::RoundEq<F> eq, bool need_one, F *out) {
    const uint64_t t = uint64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    F v[4];
    if (t < pairs) {
        const F *lut = cache + coefficients;
        const auto *guards = reinterpret_cast<const uint16_t *>(lut + 2*guard_entries);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint64_t cycle = 2*t+i;
            const unsigned bits = guards[cycle];
            const F *lo = lut + 2*(bits & 127);
            const F *hi = lut + 2*(128 + (bits >> 7));
            const F a = lo[0] + hi[0], b = data[2*cycle];
            v[2*i] = a + r*(lo[1] + hi[1] - a);
            v[2*i+1] = b + r*(data[2*cycle+1] - b);
        }
    }
    jolt::endpoints(v, t, pairs, data, eq, need_one, out);
}

template<class F>
__device__ void uniskip(jolt::TraceRows rows, uint64_t live, uint64_t next_upc,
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
        extract(rows, live, next_upc, next_bits, t).groups(a0, a1, b0, b1, top);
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
__device__ void openings(jolt::TraceRows rows, uint64_t live, uint64_t next_upc,
                         uint64_t next_bits, unsigned cycles, const F *eq,
                         unsigned width, F *out) {
    if constexpr (groups == 2) {
        if (blockIdx.x & 1)
            claims<false>(rows, live, next_upc, next_bits, cycles, eq, width, out);
        else
            claims<true>(rows, live, next_upc, next_bits, cycles, eq, width, out);
    } else {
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
                const auto row = extract(rows, live, next_upc, next_bits, uint64_t(block)*width+j);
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
    }
}

}

#define OUTER(F, suffix)                                                                   \
extern "C" __global__ void outer_tables__##suffix(                                         \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                       \
    uint64_t live, uint64_t upc, uint64_t bits, uint32_t pairs,                            \
    const F *weights, uint32_t width, uint32_t write, F *bound, const F *eq,               \
    uint32_t log_width, uint32_t inner, uint32_t outer, uint32_t need_one, F *out) {       \
    outer::tables({slots, ids, tails}, live, upc, bits, pairs, weights, width,             \
                  write ? bound : nullptr,                                                 \
                  jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, need_one, out);     \
}                                                                                          \
extern "C" __global__ void outer_cache__##suffix(                                          \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                       \
    uint64_t live, uint64_t upc, uint64_t bits, uint32_t pairs,                            \
    F *cache, F *bz, const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,      \
    uint32_t need_one, F *out) {                                                           \
    outer::cache_rows({slots, ids, tails}, live, upc, bits, pairs, cache, bz,              \
                      jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, need_one, out); \
}                                                                                          \
extern "C" __global__ void outer_cached_bind__##suffix(                                    \
    const F *cache, uint32_t pairs, F challenge, F *data, const F *eq,                     \
    uint32_t log_width, uint32_t inner, uint32_t outer, uint32_t need_one, F *out) {       \
    outer::cached_bind(cache, pairs, challenge, data,                                      \
                       jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, need_one, out);\
}                                                                                          \
extern "C" __global__ void outer_uniskip__##suffix(                                        \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                       \
    uint64_t live, uint64_t upc, uint64_t bits, uint32_t cycles,                           \
    const F *eq, uint32_t width, F *out) {                                                 \
    outer::uniskip({slots, ids, tails}, live, upc, bits, cycles, eq, width, out);          \
}                                                                                          \
extern "C" __global__ void outer_openings__##suffix(                                       \
    const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                       \
    uint64_t live, uint64_t upc, uint64_t bits, uint32_t cycles,                           \
    const F *eq, uint32_t width, F *out) {                                                 \
    outer::openings<outer::suffix##_groups>({slots, ids, tails}, live, upc,                \
                                           bits, cycles, eq, width, out);                  \
}                                                                                          \
extern "C" __global__ void outer_round__##suffix(                                          \
    const F *tables, uint32_t pairs, F challenge, F *bound,                                \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,                       \
    uint32_t need_one, F *out) {                                                           \
    jolt::round(tables, pairs, challenge, bound,                                           \
                jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, need_one, out);       \
}                                                                                          \
extern "C" __global__ void outer_reduce__##suffix(                                         \
    const F *partials, uint32_t blocks, uint32_t chunks, F *out) {                         \
    jolt::reduce_chunks(partials, blocks, chunks, out);                                    \
}

OUTER(jolt::Bn254Fr, bn254_fr)
OUTER(jolt::Fp128, fp128)
