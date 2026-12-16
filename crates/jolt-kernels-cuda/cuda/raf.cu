#include "raf.cuh"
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
__device__ void scatter(const uint8_t *bytes, uint32_t live, uint64_t lowest,
                        uint32_t words, const F *eq, uint32_t log_width, uint64_t *sums) {
    const uint64_t t = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= live) return;
    const auto &row = reinterpret_cast<const jolt::TraceRow *>(bytes)[t];
    const auto address = jolt::ram_word(row, lowest, words);
    auto *slots = reinterpret_cast<unsigned long long *>(sums);
    if (address.invalid) atomicExch(slots + 2ull * F::LIMBS * words, 1ull);
    if (!address.mapped) return;
    const uint64_t width = 1ull << log_width;
    const auto mid = (t >> log_width) & (width - 1);
    const F upper = eq[width + mid] * eq[2*width + (t >> (2*log_width))];
    const F w = eq[t & (width - 1)] * upper;
    // At most 2^32 rows contribute, so each sum of 32-bit halves fits
    // in u64 even if every access hits the same word.
#pragma unroll
    for (uint64_t i = 0; i < F::LIMBS; ++i) {
        auto *bucket = slots + 2*i*words + address.word;
        atomicAdd(bucket, uint32_t(w.w[i]));
        atomicAdd(bucket + words, w.w[i] >> 32);
    }
}

template<class F>
__device__ void reduce(uint32_t words, const uint64_t *sums, F *out) {
    const uint64_t k = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (k >= words) return;
    jolt::detail::Wide<F::LIMBS + 2> total{};
    uint64_t carry = 0;
#pragma unroll
    for (uint64_t i = 0; i < F::LIMBS; ++i) {
        const auto *bucket = sums + 2*i*words + k;
        const auto limb = (jolt::detail::u128(bucket[words]) << 32) + bucket[0] + carry;
        total.w[i] = uint64_t(limb);
        carry = limb >> 64;
    }
    total.w[F::LIMBS] = carry;
    out[k] = F::reduce_scalar(total);
    if (k == 0) out[words] = F::from_u64(sums[2ull * F::LIMBS * words]);
}
}

#define RAF(F, suffix)                                                                    \
    extern "C" __global__ void raf_clear__##suffix(uint32_t words, uint64_t *sums) {       \
        raf::clear<F>(words, sums);                                                       \
    }                                                                                     \
    extern "C" __global__ void raf_scatter__##suffix(                                      \
        const uint8_t *rows, uint32_t live, uint64_t lowest, uint32_t words,               \
        const F *eq, uint32_t log_width, uint64_t *sums) {                                \
        raf::scatter(rows, live, lowest, words, eq, log_width, sums);                      \
    }                                                                                     \
    extern "C" __global__ void raf_reduce__##suffix(                                       \
        uint32_t words, const uint64_t *sums, F *out) {                                    \
        raf::reduce(words, sums, out);                                                    \
    }

RAF(jolt::Bn254Fr, bn254_fr)
RAF(jolt::Fp128, fp128)
