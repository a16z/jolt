#include "bytecode.cuh"
#include "jolt/buckets.cuh"
#include "jolt/rounds.cuh"
#include "jolt/trace_row.cuh"

namespace bytecode {
template<class F>
__device__ F increment(const jolt::TraceRow &row) {
    if (!row.store() && row.rd_index() == UINT32_MAX) return {};
    const auto pre = row.store() ? row.ram_read_value() : row.rd_pre_value();
    const auto post = row.store() ? row.ram_write_value() : row.rd_write_value();
    return F::from_u64(post) - F::from_u64(pre);
}

template<class F>
__device__ void push(const uint8_t *rows, const uint32_t *pc, unsigned live,
                     unsigned words, unsigned stages, unsigned first, unsigned end,
                     const F *eq, unsigned log_width, unsigned height, uint64_t *sums) {
    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= live) return;
    const unsigned k = pc[j];
    const unsigned width = 1u << log_width;
    const auto delta = first == end ? F{} : increment<F>(reinterpret_cast<const jolt::TraceRow *>(rows)[j]);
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
}

#define BYTECODE(F, suffix)                                                                                   \
    extern "C" __global__ void bytecode_clear__##suffix(uint64_t *sums, uint32_t n) {                         \
        const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;                                             \
        if (i < n) sums[i] = 0;                                                                               \
    }                                                                                                         \
    extern "C" __global__ void bytecode_push__##suffix(                                                       \
        const uint8_t *rows, const uint32_t *pc, uint32_t live, uint32_t words,                               \
        uint32_t stages, uint32_t first, uint32_t end, const F *eq,                                           \
        uint32_t log_width, uint32_t height, uint64_t *sums) {                                                \
        bytecode::push(rows, pc, live, words, stages, first, end, eq, log_width, height, sums);               \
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
