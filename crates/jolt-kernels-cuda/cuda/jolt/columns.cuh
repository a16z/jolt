#pragma once
#include <jolt/warp.cuh>

namespace jolt {
template <class F, unsigned N>
struct Columns {
    F values[N];

    __device__ F combine(F gamma, F gamma_sq) const {
        F tail = values[2];
        if constexpr (N == 5)
            tail = tail + gamma * values[3] + gamma_sq * values[4];
        return values[0] + gamma * values[1] + gamma_sq * tail;
    }

    __device__ void write_block_sum(F *out) const {
        write(out + uint64_t(blockIdx.x) * N, 1);
    }

    __device__ void write_partials(F *out) const {
        write(out + blockIdx.x, gridDim.x);
    }

  private:
    // Terminal reduction of a whole-warp block. A second call for this
    // specialization would need a barrier before reusing the scratch.
    __device__ void write(F *out, uint64_t stride) const {
        __shared__ F partials[N][32];
        const unsigned lane = threadIdx.x & 31;
        const unsigned warp = threadIdx.x / 32;
#pragma unroll
        for (unsigned i = 0; i < N; ++i) {
            const F sum = warp_sum(values[i]);
            if (lane == 0) partials[i][warp] = sum;
        }
        __syncthreads();
        for (unsigned i = warp; i < N; i += blockDim.x / 32) {
            const F sum = warp_sum(lane < blockDim.x / 32 ? partials[i][lane] : F{});
            if (lane == 0) out[i * stride] = sum;
        }
    }
};

}
