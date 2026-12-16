#include "output.cuh"
#include "jolt/rounds.cuh"

namespace output {
template<class F>
__device__ void tables(const F *values, unsigned addresses, unsigned mask_start,
                       unsigned mask_end, const F *io, unsigned io_start,
                       unsigned io_len, F *out) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= addresses) return;
    const F word = t >= io_start && t - io_start < io_len ? io[t - io_start] : F{};
    out[2*t] = t >= mask_start && t < mask_end ? F::from_u64(1) : F{};
    out[2*t+1] = values[t] - word;
}
}

#define OUTPUT(F, suffix)                                                               \
extern "C" __global__ void output_tables__##suffix(                                      \
    const F *values, uint32_t addresses, uint32_t mask_start, uint32_t mask_end,         \
    const F *io, uint32_t io_start, uint32_t io_len, F *out) {                           \
    output::tables(values, addresses, mask_start, mask_end, io, io_start, io_len, out);  \
}                                                                                        \
extern "C" __global__ void output_round__##suffix(                                       \
    const F *tables, uint32_t pairs, uint32_t bind, F challenge, F *bound,               \
    const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer, F *out) {            \
    jolt::round(tables, pairs, bind, challenge, bound,                                   \
                jolt::RoundEq<F>{eq + inner, eq + outer, log_width}, out);                \
}                                                                                        \
extern "C" __global__ void output_reduce__##suffix(                                      \
    const F *partials, uint32_t blocks, F *out) {                                         \
    jolt::reduce(partials, blocks, out);                                                  \
}

OUTPUT(jolt::Bn254Fr, bn254_fr)
OUTPUT(jolt::Fp128, fp128)
