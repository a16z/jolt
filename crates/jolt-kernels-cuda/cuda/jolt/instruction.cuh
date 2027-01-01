#pragma once
#include "columns.cuh"
#include "operands.cuh"
#include <jolt/field/accum.cuh>

namespace jolt {
template <class F>
struct InstructionSums {
    jolt::SmallScalarAccumulator<F> output{}, left_lookup{}, lookup_lo{}, lookup_hi{},
                                   left_input{}, right_input{};

    __device__ void add(const jolt::TraceRow &row, F weight, F radix) {
        const auto op = jolt::operands(row);
        output.add_product(weight, op.lookup_output);
        left_lookup.add_product(weight, op.left_lookup);
        lookup_lo.add_product(weight, op.right_lookup_lo);
        lookup_hi.add_product(weight, op.right_lookup_hi);
        left_input.add_product(weight, op.left_input);
        const F signed_weight = op.right_input_negative ? -weight : weight;
        right_input.add_product(signed_weight, uint64_t(op.right_input_abs));
        // Only a ShiftData carry needs the second product. The prefix plan
        // limits each dimension to < 2^31 rows, so both fit the term bound.
        const uint64_t hi = uint64_t(op.right_input_abs >> 64);
        if (hi) right_input.add_product(signed_weight * radix, hi);
    }

    __device__ Columns<F, 5> reduce(F radix) const {
        return {{output.reduce(), left_lookup.reduce(), lookup_lo.reduce() + radix * lookup_hi.reduce(),
                 left_input.reduce(), right_input.reduce()}};
    }
};

}
