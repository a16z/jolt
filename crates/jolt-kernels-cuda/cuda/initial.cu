#include "initial.cuh"
#include "jolt/rounds.cuh"

namespace initial {
template<class F>
__device__ void advice(const F *input, unsigned n, unsigned log_width, F *partials) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const F *inner = input + n;
    const jolt::RoundEq<F> eq{inner, inner + (1u << log_width), log_width};
    jolt::partial(t < n ? input[t] * eq(t) : F{}, 0, partials);
}
}

#define INITIAL(F, suffix)                                                           \
extern "C" __global__ void initial_advice__##suffix(                                  \
    const F *input, unsigned n, unsigned log_width, F *partials) {                    \
    initial::advice(input, n, log_width, partials);                                   \
}                                                                                    \
extern "C" __global__ void initial_reduce__##suffix(                                  \
    const F *partials, unsigned blocks, F *out) {                                     \
    jolt::reduce(partials, blocks, out);                                              \
}

INITIAL(jolt::Bn254Fr, bn254_fr)
INITIAL(jolt::Fp128, fp128)
