#include "output.cuh"
#include <jolt/warp.cuh>

namespace output {
template<class F>
__device__ void project(const F *values, unsigned height, unsigned first, unsigned begin,
                        unsigned end, unsigned past, const F *inputs, unsigned val_io_start,
                        unsigned val_io_len, F *image, F *out) {
    const unsigned low = blockIdx.x, width = gridDim.x;
    F sum{};
    for (unsigned h = threadIdx.x; h < height; h += blockDim.x) {
        const unsigned t = h * width + low;
        const F word = values[t];
        // RAM read/write may release its image before the low challenges arrive.
        image[t] = word;
        if (h < first || h >= past) continue;
        const F io = t >= val_io_start && t - val_io_start < val_io_len
                         ? inputs[height + t - val_io_start]
                         : F{};
        const F term = inputs[h] * (word - io);
        if (h < begin) out[low] = term;
        else if (h >= end) out[2 * width + low] = term;
        else sum = sum + term;
    }
    sum = jolt::block_sum(sum);
    if (threadIdx.x == 0) {
        if (first == begin) out[low] = F{};
        out[width + low] = sum;
        if (end == past) out[2 * width + low] = F{};
    }
}

template<class F>
__device__ void fold(const F *image, unsigned width, F *scratch) {
    F sum{};
    for (unsigned low = threadIdx.x; low < width; low += blockDim.x)
        sum = sum + image[blockIdx.x * width + low] * scratch[gridDim.x + low];
    sum = jolt::block_sum(sum);
    if (threadIdx.x == 0) scratch[blockIdx.x] = sum;
}
}

#define OUTPUT(F, suffix)                                                              \
extern "C" __global__ void output_project__##suffix(                                    \
    const F *values, uint32_t height, uint32_t first, uint32_t begin, uint32_t end,     \
    uint32_t past, const F *inputs, uint32_t val_io_start, uint32_t val_io_len,          \
    F *image, F *out) {                                                                 \
    output::project(values, height, first, begin, end, past, inputs, val_io_start,       \
                    val_io_len, image, out);                                             \
}                                                                                       \
extern "C" __global__ void output_fold__##suffix(                                       \
    const F *image, uint32_t width, F *scratch) {                                        \
    output::fold(image, width, scratch);                                                 \
}

OUTPUT(jolt::Bn254Fr, bn254_fr)
OUTPUT(jolt::Fp128, fp128)
