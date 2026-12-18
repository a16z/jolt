#include "one_hot.cuh"
#include "jolt/rounds.cuh"

namespace {
template<class F>
__device__ void expand(F *branches, unsigned len, F r) {
    const unsigned j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= len) return;
    const F x = branches[j];
    const F right = r * x;
    branches[j] = x - right;
    branches[len + j] = right;
}
}

#define ONE_HOT(F, suffix)                                                               \
extern "C" __global__ void one_hot_double__##suffix(F *branches, uint32_t len, F r) {     \
    expand(branches, len, r);                                                           \
}                                                                                       \
extern "C" __global__ void one_hot_reduce__##suffix(                                      \
    const F *partials, uint32_t blocks, F *out) {                                       \
    jolt::reduce(partials, blocks, out);                                                \
}

ONE_HOT(jolt::Bn254Fr, bn254_fr)
ONE_HOT(jolt::Fp128, fp128)
