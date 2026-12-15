#include "registers.cuh"
#include "jolt/trace_row.cuh"
#include <jolt/field/accum.cuh>
#include <jolt/warp.cuh>

namespace {
template <class F, bool build_q>
__device__ void scan(const uint8_t *bytes, uint64_t live, const F *eq,
                     unsigned terms, F gamma, F gamma_sq, F *out) {
    const auto *rows = reinterpret_cast<const jolt::TraceRow *>(bytes);
    const uint64_t index = blockIdx.x;
    jolt::SmallScalarAccumulator<F> rd{}, rs1{}, rs2{};
    static_assert(decltype(rd)::CAPACITY >= (1ull << 32));
    for (uint64_t i = threadIdx.x; i < terms; i += blockDim.x) {
        uint64_t cycle = build_q ? i * gridDim.x + index : index * terms + i;
        // Padding is a no-op with all three logical values zero.
        if (cycle >= live) break;
        const auto &row = rows[cycle];
        F weight = eq[i];
        rd.add_product(weight, row.rd_write_value());
        rs1.add_product(weight, row.rs1_value());
        rs2.add_product(weight, row.rs2_value());
    }
    F a = jolt::block_sum(rd.reduce());
    F b = jolt::block_sum(rs1.reduce());
    F c = jolt::block_sum(rs2.reduce());
    if (threadIdx.x == 0) {
        if constexpr (build_q) {
            out[index] = a + gamma * b + gamma_sq * c;
        } else {
            out[3 * index] = a;
            out[3 * index + 1] = b;
            out[3 * index + 2] = c;
        }
    }
}
}

#define REGISTERS(F, suffix)                                                           \
    extern "C" __global__ void registers_q__##suffix(                                 \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t high,                \
        F gamma, F gamma_sq, F *out) {                                                 \
        scan<F, true>(rows, live, eq, high, gamma, gamma_sq, out);                    \
    }                                                                                  \
    extern "C" __global__ void registers_fold__##suffix(                              \
        const uint8_t *rows, uint64_t live, const F *eq, uint32_t width, F *out) {     \
        scan<F, false>(rows, live, eq, width, F{}, F{}, out);                         \
    }

REGISTERS(jolt::Bn254Fr, bn254_fr)
REGISTERS(jolt::Fp128, fp128)
