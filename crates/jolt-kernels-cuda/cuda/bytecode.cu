#include "bytecode.cuh"
#include <jolt/field/accum.cuh>
#include "jolt/buckets.cuh"
#include "jolt/one_hot.cuh"
#include "jolt/rounds.cuh"
#include "jolt/trace_row.cuh"

namespace bytecode {
struct alignas(16) Update {
    uint64_t pre, post;
};

__device__ Update update(const jolt::TraceRow &row) {
    if (row.store()) return {row.ram_read_value(), row.ram_write_value()};
    if (row.rd_index() != UINT32_MAX) return {row.rd_pre_value(), row.rd_write_value()};
    return {};
}

template<class F>
__device__ F increment(Update change) {
    const auto [pre, post] = change;
    if (pre == post) return {};
    return F::from_u64(post) - F::from_u64(pre);
}

template<class F>
__device__ void push(const uint8_t *rows, const uint32_t *pc, unsigned live,
                     unsigned words, unsigned stages, unsigned first, unsigned end,
                     const F *eq, unsigned log_width, unsigned height, uint64_t *sums, Update *updates) {
    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= live) return;
    const unsigned k = pc[j];
    const unsigned width = 1u << log_width;
    const auto change = first == end && !updates ? Update{} :
        update(reinterpret_cast<const jolt::TraceRow *>(rows)[j]);
    if (updates) updates[j] = change;
    const auto delta = increment<F>(change);
    for (unsigned s = 0; s < stages; ++s) {
        const auto *w = eq + uint64_t(s) * (width + height);
        F value = w[j & (width - 1)] * w[width + (j >> log_width)];
        if (s >= first && s < end) value = value * delta;
        jolt::bucket_add(sums + s*words + k, value, stages*words);
    }
}

// Two columns per summand. Put the stage weight entirely on the left
// so the committed raw value can be recovered even for a zero gamma.
template<class F>
__device__ void terms(const uint32_t *pc, unsigned live, unsigned words,
                      unsigned stages, const uint64_t *sums, const F *inputs,
                      unsigned first, unsigned entry, F weight, F *data) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned s = j / words;
    if (s > stages) return;
    const unsigned k = j % words;
    F left, right;
    if (s == stages) {
        left = first && k == (live ? pc[0] : 0) ? weight : F{};
        right = F::from_u64(k == entry);
    } else {
        const auto *col = inputs + uint64_t(s) * (words+3);
        F x = jolt::bucket_sum<F>(sums + j, stages*words);
        if (first && !k) x = x + col[2];
        left = x * col[0];
        right = col[k+3] + col[1] * F::from_u64(k);
    }
    data[2*s*words+k] = left;
    data[(2*s+1)*words+k] = right;
}

template<class F>
__device__ F bind(const F *p, F r) { return p[0] + r * (p[1] - p[0]); }

template<class F>
__device__ void sample(const F *src, unsigned n, unsigned terms, unsigned fold,
                       F r, F *dst, F *partials) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    F zero{}, two{};
    if (j < n * terms) {
        const unsigned i = j + (j / n)*n;
        F x[2], y[2];
#pragma unroll
        for (int d = 0; d < 2; ++d) {
            const unsigned a = 2*i+d, b = a + 2*n;
            if (fold) {
                dst[a] = x[d] = bind(src + 2*a, r);
                dst[b] = y[d] = bind(src + 2*b, r);
            } else {
                x[d] = src[a];
                y[d] = src[b];
            }
        }
        zero = x[0]*y[0];
        two = (x[1]+x[1]-x[0]) * (y[1]+y[1]-y[0]);
    }
    jolt::partial(zero, 0, partials);
    jolt::partial(two, 1, partials);
}

template<class F>
__device__ void finish(const F *src, unsigned terms, F r, F *out) {
    const unsigned s = threadIdx.x;
    F value{};
    if (s < terms) {
        const F right = bind(src + 4*s + 2, r);
        value = bind(src + 4*s, r) * right;
        if (s+1 < terms) out[s+1] = right;
    }
    jolt::partial(value, 0, out);
}

template<class F>
__device__ F coefficient(const F *eq, unsigned j, unsigned log_width,
                         unsigned height, unsigned terms) {
    const unsigned width = 1u << log_width;
    jolt::Accumulator<F> sum{};
    for (unsigned s = 0; s < terms; ++s) {
        sum.add_product(eq[j & (width - 1)], eq[width + (j >> log_width)]);
        eq += width + height;
    }
    return sum.reduce();
}

template<class F>
__device__ void bind_factors(const F *src, unsigned width, unsigned height,
                             unsigned count, F r, F *dst) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned stride = width / 2 + height;
    if (i >= uint64_t(count) * stride) return;
    const unsigned term = i / stride, j = i % stride;
    src += uint64_t(term) * (width + height);
    dst[i] = j < width / 2 ? bind(src + 2*j, r) : src[j + width / 2];
}

template<class F>
struct Pair {
    F lo, hi;
};

template<class F>
struct Dense {
    const F *src;
    F *dst;
    unsigned len, fold;
    F r;

    template<unsigned Column>
    __device__ Pair<F> pair(unsigned j) const {
        const uint64_t i = uint64_t(Column) * len + 2*j;
        if (!fold) return {src[i], src[i+1]};
        Pair<F> p{bind(src + 2*i, r), bind(src + 2*i + 2, r)};
        dst[i] = p.lo;
        dst[i+1] = p.hi;
        return p;
    }
};

template<class F>
struct Factored {
    const uint8_t *rows;
    bool projected;
    unsigned live, len;
    const F *eq;
    unsigned log_width, terms, fused;
    F entry;
    const F *weights;
    unsigned span;
    F *dst;
    const F *previous;
    F *cache;
    F r;

    __device__ Update change(unsigned j) const {
        return projected ? reinterpret_cast<const Update *>(rows)[j]
                         : update(reinterpret_cast<const jolt::TraceRow *>(rows)[j]);
    }

    // Each low-to-high bind halves the low equality axis. Increment rows
    // have no tensor structure, so gather them with the same branch weights.
    template<unsigned Column>
    __device__ F value(unsigned j) const {
        const unsigned height = len >> log_width;
        if constexpr (Column == 0) {
            auto x = coefficient(eq, j, log_width, height, terms);
            return j ? x : x + entry;
        } else if constexpr (Column == 1) {
            const auto *point = eq + uint64_t(terms) * ((1u << log_width) + height);
            return coefficient(point, j, log_width, height, fused);
        } else {
            if (previous) return bind(previous + 2ull*j, r);
            if (span == 1) return j < live ? increment<F>(change(j)) : F{};
            const unsigned start = j * span;
            jolt::SmallScalarAccumulator<F> sum{};
            for (unsigned k = 0; k < span && start + k < live; ++k) {
                const auto [pre, post] = change(start+k);
                if (post > pre) sum.add_product(weights[k], post - pre);
                else if (pre > post) sum.add_product(-weights[k], pre - post);
            }
            return sum.reduce();
        }
    }

    template<unsigned Column>
    __device__ Pair<F> pair(unsigned j) const {
        Pair<F> p{value<Column>(2*j), value<Column>(2*j+1)};
        if constexpr (Column == 2) {
            if (cache) {
                cache[2*j] = p.lo;
                cache[2*j+1] = p.hi;
            }
        }
        if (dst) {
            const uint64_t i = uint64_t(Column) * len + 2*j;
            dst[i] = p.lo;
            dst[i+1] = p.hi;
        }
        return p;
    }
};

// Evaluate at 0, 2, ..., degree. The gather runs the same binds, but the
// host samples those columns after concatenating the workers' shards.
template<int Max, class F, class Extra>
__device__ void cycle(jolt::Selectors<F> ra, unsigned degree, bool fused,
                      bool gather, Extra extra, F *partials) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t pairs = ra.len / 2;
    F samples[Max]{};
    if (j < pairs) {
        auto c = extra.template pair<0>(j);
        if (!gather) {
            samples[0] = c.lo;
            const F delta = c.hi - c.lo;
#pragma unroll
            for (int t = 1; t < Max; ++t) {
                if (t < degree) samples[t] = c.hi = c.hi + delta;
            }
        }
        if (fused) {
            auto a = extra.template pair<1>(j);
            auto b = extra.template pair<2>(j);
            if (!gather) {
                samples[0] = samples[0] + a.lo*b.lo;
                const F da = a.hi-a.lo, db = b.hi-b.lo;
#pragma unroll
                for (int t=1; t<Max; ++t) {
                    if (t < degree) {
                        a.hi = a.hi + da;
                        b.hi = b.hi + db;
                        samples[t] = samples[t] + a.hi*b.hi;
                    }
                }
            }
        }
        for (unsigned col = 0; col < ra.chunks.bytecode; ++col) {
            const F lo = ra.value(col, 2*j);
            F hi = ra.value(col, 2*j+1);
            if (!gather) {
                samples[0] = samples[0] * lo;
                const F delta = hi-lo;
#pragma unroll
                for (int t=1; t<Max; ++t) {
                    if (t < degree) {
                        hi = hi + delta;
                        samples[t] = samples[t] * hi;
                    }
                }
            }
        }
    }
    if (gather) return;
#pragma unroll
    for (int t=0; t<Max; ++t) {
        if (t < degree) jolt::partial(samples[t], t, partials);
    }
}

}

#define BYTECODE(F, suffix)                                                                                   \
    extern "C" __global__ void bytecode_bind_factors__##suffix(                                              \
        const F *src, uint32_t width, uint32_t height, uint32_t count, F r, F *dst) {                        \
        bytecode::bind_factors(src,width,height,count,r,dst);                                                \
    }                                                                                                        \
    extern "C" __global__ void bytecode_factored__##suffix(                                                  \
        const uint32_t *pc, uint32_t live, uint32_t cols, uint32_t bits, const F *branches,                  \
        const F *src, F *dst, uint32_t len, uint32_t width, uint32_t mode, F r,                              \
        uint32_t degree, const uint8_t *rows, const F *eq, uint32_t log_width, uint32_t terms,               \
        uint32_t fused, F entry, const F *weights, uint32_t span, uint32_t flags,                            \
        F *extra, F *partials) {                                                                             \
        const jolt::Selectors<F> ra{{nullptr,pc,nullptr,live},{0,cols,0,bits},branches,src,dst,              \
                                      len,width,mode,r};                                                     \
        const bytecode::Factored<F> factors{rows,(flags & 8) != 0,live,                                      \
                                            len,eq,log_width,terms,fused,entry,weights,span,                 \
                                            flags & 1 ? extra : nullptr, flags & 4 ? src : nullptr,          \
                                            flags & 2 ? dst : nullptr, r};                                   \
        bytecode::cycle<bytecode::max_degree>(ra,degree,fused,false,factors,partials);                       \
    }                                                                                                        \
    extern "C" __global__ void bytecode_cycle__##suffix(                                                      \
        const uint32_t *pc, uint32_t live, uint32_t cols, uint32_t bits, const F *branches,                   \
        const F *src, F *dst, uint32_t len, uint32_t width, uint32_t mode, F r,                               \
        uint32_t degree, uint32_t fused, uint32_t fold, uint32_t gather,                                      \
        const F *extra, F *bound, F *partials) {                                                              \
        const jolt::Selectors<F> ra{{nullptr,pc,nullptr,live},{0,cols,0,bits},branches,src,dst,               \
                                      len,width,mode,r};                                                      \
        const bytecode::Dense<F> dense{extra,bound,len,fold,r};                                              \
        bytecode::cycle<bytecode::max_degree>(ra,degree,fused,gather,dense,partials);                         \
    }                                                                                                         \
    extern "C" __global__ void bytecode_clear__##suffix(uint64_t *sums, uint32_t n) {                         \
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                             \
        if (i < n) sums[i] = 0;                                                                               \
    }                                                                                                         \
    extern "C" __global__ void bytecode_push__##suffix(                                                       \
        const uint8_t *rows, const uint32_t *pc, uint32_t live, uint32_t words,                               \
        uint32_t stages, uint32_t first, uint32_t end, const F *eq,                                           \
        uint32_t log_width, uint32_t height, uint64_t *sums, uint8_t *updates) {                              \
        bytecode::push(rows, pc, live, words, stages, first, end, eq, log_width, height, sums,                \
                       reinterpret_cast<bytecode::Update *>(updates));                                       \
    }                                                                                                         \
    extern "C" __global__ void bytecode_terms__##suffix(                                                      \
        const uint32_t *pc, uint32_t live, uint32_t words, uint32_t stages,                                   \
        const uint64_t *sums, const F *inputs, uint32_t first, uint32_t entry, F weight, F *data) {           \
        bytecode::terms(pc, live, words, stages, sums, inputs, first, entry, weight, data);                   \
    }                                                                                                         \
    extern "C" __global__ void bytecode_sample__##suffix(                                                     \
        const F *src, uint32_t pairs, uint32_t terms, uint32_t fold, F r, F *dst, F *partials) {              \
        bytecode::sample(src, pairs, terms, fold, r, dst, partials);                                          \
    }                                                                                                         \
    extern "C" __global__ void bytecode_reduce__##suffix(                                                     \
        const F *partials, uint32_t blocks, F *out) { jolt::reduce(partials, blocks, out); }                  \
    extern "C" __global__ void bytecode_finish__##suffix(                                                     \
        const F *src, uint32_t terms, F r, F *out) { bytecode::finish(src, terms, r, out); }

BYTECODE(jolt::Bn254Fr, bn254_fr)
BYTECODE(jolt::Fp128, fp128)
