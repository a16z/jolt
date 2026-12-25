#include "fields.cuh"
#include <jolt/field/accum.cuh>
#include <jolt/warp.cuh>

namespace {
template <class F>
__device__ void operations(const F *a, const F *b, const uint64_t *scalar, F *out) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    F x = a[i], y = b[i];
    uint64_t s = scalar[i];
    jolt::Accumulator<F> products{}, squares{};
    products.add_product(x, y);
    products.add_product(y, y);
    squares.add_product(x, x);
    products.merge(squares);
    jolt::SmallScalarAccumulator<F> small{};
    small.add_product(x, s);
    out += 12 * i;
    out[0] = x + y;
    out[1] = x - y;
    out[2] = -x;
    out[3] = x * y;
    out[4] = x * x;
    out[5] = F::from_u64(s);
    out[6] = small.reduce();
    small.add_product(y, UINT64_MAX);
    out[7] = small.reduce();
    out[8] = products.reduce();
    out[9] = jolt::warp_sum(x);
    out[10] = jolt::block_sum(x);

    __shared__ uint64_t sums[2];
    if (threadIdx.x < 2) sums[threadIdx.x] = 0;
    __syncthreads();
    const uint32_t term[] = {uint32_t(s)};
    jolt::warp_add(sums + i % 2, term, 1);
    __syncthreads();
    out[11] = F::from_u64(sums[i % 2]);
}

template <class F>
__device__ void block_sums(const F *a, F *out) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    out[i] = jolt::block_sum(jolt::block_sum(a[i]));
}

template <class F>
__device__ void capacity(F x, F *out, uint64_t *terms) {
    jolt::Accumulator<F> products{};
    jolt::SmallScalarAccumulator<F> small{};
    products.add_product(x, x);
    small.add_product(x, UINT64_MAX);
    static_assert(products.CAPACITY == small.CAPACITY);
    static_assert((products.CAPACITY & (products.CAPACITY - 1)) == 0);
    for (uint64_t n = 1; n < products.CAPACITY; n *= 2) {
        products.merge(products);
        small.merge(small);
    }
    out[0] = products.reduce();
    out[1] = small.reduce();
    *terms = products.CAPACITY;
}
}

#define FIELD_KERNELS(F, suffix)                                                       \
    extern "C" __global__ void operations__##suffix(                                   \
        const F *a, const F *b, const uint64_t *scalar, F *out) {                       \
        operations(a, b, scalar, out);                                                  \
    }                                                                                  \
    extern "C" __global__ void block_sums__##suffix(const F *a, F *out) {               \
        block_sums(a, out);                                                             \
    }                                                                                  \
    extern "C" __global__ void capacity__##suffix(F x, F *out, uint64_t *terms) {        \
        capacity(x, out, terms);                                                        \
    }

FIELD_KERNELS(jolt::Bn254Fr, bn254_fr)
FIELD_KERNELS(jolt::Fp128, fp128)
