#pragma once
#include <jolt/warp.cuh>

namespace jolt {
template<class F>
__device__ void partial(F value, unsigned column, F *out) {
    F sum = jolt::block_sum(value);
    if (threadIdx.x == 0) out[uint64_t(column) * gridDim.x + blockIdx.x] = sum;
}

template<class F>
__device__ void reduce(const F *partials, unsigned blocks, F *out) {
    F sum{};
    for (uint64_t i = threadIdx.x; i < blocks; i += blockDim.x)
        sum = sum + partials[uint64_t(blockIdx.x)*blocks+i];
    sum = jolt::block_sum(sum);
    if (threadIdx.x == 0) out[blockIdx.x] = sum;
}
template<class F>
struct RoundEq {
    const F *inner, *outer;
    unsigned log_width;

    __device__ F operator()(uint64_t t) const {
        return inner[t & ((1u << log_width) - 1)] * outer[t >> log_width];
    }
};

template<class F>
__device__ void endpoints(const F (&v)[4], uint64_t t, unsigned pairs,
                          F *bound, RoundEq<F> eq, F *out) {
    F q0{}, qinf{}, q1{};
    if (t < pairs) {
        if (bound) {
#pragma unroll
            for (int i = 0; i < 4; ++i) bound[4*t+i] = v[i];
        }
        F w = eq(t);
        q0 = w * v[0] * v[1];
        qinf = w * (v[2]-v[0]) * (v[3]-v[1]);
        q1 = w * v[2] * v[3];
    }
    partial(q0, 0, out);
    partial(qinf, 1, out);
    partial(q1, 2, out);
}

template<class F>
__device__ void round(const F *tables, unsigned pairs, F r,
                      F *bound, RoundEq<F> eq, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F v[4];
    if (t < pairs) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const auto *p = tables + 8*t + 4*(i/2) + i%2;
            v[i] = p[0] + r * (p[2] - p[0]);
        }
    }
    endpoints(v, t, pairs, bound, eq, out);
}
}
