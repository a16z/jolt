#pragma once
#include "limbs.cuh"

namespace jolt {

// Terms are strictly below 2^(64*N). An extra limb holds all carries
// through CAPACITY terms. Fp128's final fold needs the carry below 2^32.
// Merge counts the terms of both inputs toward the same limit.
template <int N>
struct ProductSum {
    static constexpr uint64_t CAPACITY = 1ull << 32;
    detail::Wide<N + 1> sum{};

    __device__ void merge(ProductSum other) { sum.merge(other.sum); }
};

template <class F>
struct Accumulator : ProductSum<2 * F::LIMBS> {
    __device__ void add_product(F a, F b) { this->sum.add_product(a.w, b.w); }
    __device__ F reduce() const { return F::reduce_products(this->sum); }
};

template <class F>
struct SmallScalarAccumulator : ProductSum<F::LIMBS + 1> {
    __device__ void add_product(F a, uint64_t b) { this->sum.add_multiple(a.w, b, 0); }
    __device__ F reduce() const { return F::reduce_scalar(this->sum); }
};

} // namespace jolt
