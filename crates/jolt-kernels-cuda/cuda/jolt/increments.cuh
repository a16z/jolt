#pragma once
#include "trace_row.cuh"
#include <jolt/field/accum.cuh>

namespace jolt {
struct Increment {
    uint64_t magnitude;
    bool negative;

    __device__ static Increment between(uint64_t pre, uint64_t post) {
        return post < pre ? Increment{pre - post, true} : Increment{post - pre, false};
    }

    template<class F>
    __device__ F field() const {
        if (!magnitude) return {};
        const F value = F::from_u64(magnitude);
        return negative ? -value : value;
    }

    template<class F>
    __device__ void accumulate(SmallScalarAccumulator<F> &sum, F weight) const {
        if (magnitude) sum.add_product(negative ? -weight : weight, magnitude);
    }
};

__device__ inline Increment ram_increment(const TraceRow &row) {
    return Increment::between(row.ram_read_value(), row.ram_write_value());
}

__device__ inline Increment rd_increment(const TraceRow &row) {
    return Increment::between(row.rd_pre_value(), row.rd_write_value());
}

__device__ inline Increment fused_increment(const TraceRow &row) {
    if (row.store()) return ram_increment(row);
    if (row.rd_index() != UINT32_MAX) return rd_increment(row);
    return {};
}
}
