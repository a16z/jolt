#include "raf.cuh"
#include "jolt/buckets.cuh"
#include "jolt/ram.cuh"

namespace raf {
template<class F>
__device__ void clear(uint32_t words, uint64_t *sums) {
    const uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= words) return;
#pragma unroll
    for (uint64_t i = 0; i < 2 * F::LIMBS; ++i) sums[i*words + k] = 0;
    if (k == 0) sums[2ull * F::LIMBS * words] = 0;
}

template<class F>
__device__ void scatter(jolt::TraceRows rows, uint32_t live, uint64_t lowest,
                        uint32_t words, const F *eq, uint32_t log_width, uint64_t *sums) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= live) return;
    const auto &row = rows[t];
    const auto address = jolt::ram_word(row, lowest, words);
    auto *slots = reinterpret_cast<unsigned long long *>(sums);
    if (address.invalid) atomicExch(slots + 2ull * F::LIMBS * words, 1ull);
    if (!address.mapped) return;
    const uint64_t width = 1ull << log_width;
    const auto mid = (t >> log_width) & (width - 1);
    const F upper = eq[width + mid] * eq[2*width + (t >> (2*log_width))];
    const F w = eq[t & (width - 1)] * upper;
    jolt::bucket_add(sums + address.word, w, words);
}

template<class F>
__device__ void reduce(uint32_t words, const uint64_t *sums, F *out) {
    const uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= words) return;
    out[k] = jolt::bucket_sum<F>(sums + k, words);
    if (k == 0) out[words] = F::from_u64(sums[2ull * F::LIMBS * words]);
}
}

#define RAF(F, suffix)                                                                    \
    extern "C" __global__ void raf_clear__##suffix(uint32_t words, uint64_t *sums) {       \
        raf::clear<F>(words, sums);                                                       \
    }                                                                                     \
    extern "C" __global__ void raf_scatter__##suffix(                                      \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                   \
        uint32_t live, uint64_t lowest, uint32_t words,                                    \
        const F *eq, uint32_t log_width, uint64_t *sums) {                                \
        raf::scatter({slots, ids, tails}, live, lowest, words, eq, log_width, sums);       \
    }                                                                                     \
    extern "C" __global__ void raf_reduce__##suffix(                                       \
        uint32_t words, const uint64_t *sums, F *out) {                                    \
        raf::reduce(words, sums, out);                                                    \
    }

RAF(jolt::Bn254Fr, bn254_fr)
RAF(jolt::Fp128, fp128)
