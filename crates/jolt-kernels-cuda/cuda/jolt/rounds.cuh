#pragma once
#include <jolt/warp.cuh>

namespace jolt {
template<class F>
__device__ void partial(F value, unsigned column, F *out) {
    F sum = jolt::block_sum(value);
    if (threadIdx.x == 0) out[uint64_t(column) * gridDim.x + blockIdx.x] = sum;
}

template <class F>
__device__ void reduce_chunks(const F *partials, unsigned blocks, unsigned chunks, F *out) {
    const unsigned term = blockIdx.x / chunks;
    const unsigned chunk = blockIdx.x % chunks;
    F sum{};
    for (uint64_t i = uint64_t(chunk) * blockDim.x + threadIdx.x; i < blocks;
         i += uint64_t(chunks) * blockDim.x)
        sum = sum + partials[uint64_t(term) * blocks + i];
    sum = jolt::block_sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}

template<class F>
__device__ void reduce(const F *partials, unsigned blocks, F *out) {
    reduce_chunks(partials, blocks, 1, out);
}

template<class F>
struct RoundEq {
    const F *inner, *outer;
    unsigned log_width;

    // The two factors of eq(t), for callers that defer the product's
    // reduction or load the factors themselves.
    __device__ const F *inner_at(uint64_t t) const { return inner + (t & ((1u << log_width) - 1)); }
    __device__ const F *outer_at(uint64_t t) const { return outer + (t >> log_width); }

    __device__ F operator()(uint64_t t) const { return *inner_at(t) * *outer_at(t); }
};

template<class F>
__device__ void endpoints(const F (&v)[4], uint64_t t, unsigned pairs,
                          F *bound, RoundEq<F> eq, bool need_one, F *out) {
    F q0{}, qinf{}, q1{};
    if (t < pairs) {
        if (bound) {
#pragma unroll
            for (int i = 0; i < 4; ++i) bound[4*t+i] = v[i];
        }
        F w = eq(t);
        q0 = w * v[0] * v[1];
        qinf = w * (v[2]-v[0]) * (v[3]-v[1]);
        if (need_one) q1 = w * v[2] * v[3];
    }
    partial(q0, 0, out);
    partial(qinf, 1, out);
    if (need_one) partial(q1, 2, out);
}

template<class F>
__device__ void round(const F *tables, unsigned pairs, F r,
                      F *bound, RoundEq<F> eq, bool need_one, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4];
    if (t < pairs) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto *p = tables + 8*t + 4*(i/2) + i%2;
            v[i] = p[0] + r * (p[2] - p[0]);
        }
    }
    endpoints(v, t, pairs, bound, eq, need_one, out);
}
}
