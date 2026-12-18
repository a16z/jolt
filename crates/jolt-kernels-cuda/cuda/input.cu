#include "input.cuh"
#include "jolt/trace_row.cuh"
#include "jolt/rounds.cuh"
#include <jolt/field/accum.cuh>

namespace {
using jolt::TraceRow;

struct Native {
    uint64_t value;
    bool selected, negative;
};

__device__ Native native(const TraceRow *rows, uint64_t live, unsigned shift,
                         uint64_t cycle, unsigned column) {
    if (cycle >= live) return {};
    const auto &row = rows[cycle];
    const uint32_t flags = row.read<uint32_t>(TraceRow::meta) >> shift;
    switch (column) {
        case 0: return {row.rs1_value(), bool(flags & TraceRow::LEFT_RS1), false};
        case 1: return {row.upc(), bool(flags & TraceRow::LEFT_PC), false};
        case 2: return {row.rs2_value(), bool(flags & TraceRow::RIGHT_RS2), false};
        case 3: return {row.read<uint64_t>(TraceRow::imm_abs), bool(flags & TraceRow::RIGHT_IMM),
                        row.imm_negative()};
        default: return {row.rd_write_value(), bool(flags & TraceRow::RIGHT_RD), false};
    }
}

template <class F>
struct Operand {
    F flag, value;
};

template <class F>
__device__ Operand<F> bind_native(const TraceRow *rows, uint64_t live, unsigned shift,
                                  uint64_t pair, unsigned column, F lo, F hi) {
    Native a = native(rows, live, shift, 2 * pair, column);
    Native b = native(rows, live, shift, 2 * pair + 1, column);
    jolt::SmallScalarAccumulator<F> value{};
    value.add_product(a.negative ? -lo : lo, a.value);
    value.add_product(b.negative ? -hi : hi, b.value);
    return {(a.selected ? lo : F{}) + (b.selected ? hi : F{}), value.reduce()};
}

template <class F>
__device__ F bind_pair(const F *column, F r) {
    return column[0] + r * (column[1] - column[0]);
}

template <class F>
__device__ void sample(F zero, F leading, F one, jolt::RoundEq<F> eq,
                       unsigned pairs, uint64_t i, F *partials) {
    F weight{};
    if (i < pairs) weight = eq(i);
    jolt::partial(weight * zero, 0, partials);
    jolt::partial(weight * leading, 1, partials);
    jolt::partial(weight * one, 2, partials);
}

template <class F>
__device__ void first_samples(const uint8_t *bytes, uint64_t live, unsigned shift,
                              unsigned pairs, jolt::RoundEq<F> eq,
                              F gamma, F *partials) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
    F zero{}, leading{}, one{};
    if (i < pairs && 2 * i < live) {
#pragma unroll
        for (unsigned j = 0; j < 5; ++j) {
            if (j == 2) {
                zero = gamma * zero;
                leading = gamma * leading;
                one = gamma * one;
            }
            const Native a = native(rows, live, shift, 2 * i, j);
            const Native b = native(rows, live, shift, 2 * i + 1, j);
            F x = F::from_u64(a.value), y = F::from_u64(b.value);
            if (a.negative) x = -x;
            if (b.negative) y = -y;
            if (a.selected) zero = zero + x;
            if (b.selected) one = one + y;
            if (a.selected != b.selected)
                leading = leading + (a.selected ? x - y : y - x);
        }
    }
    sample(zero, leading, one, eq, pairs, i, partials);
}

template <bool First, class F>
__device__ void bind_samples(const uint8_t *bytes, uint64_t live, unsigned shift,
                             const F *data, unsigned pairs, jolt::RoundEq<F> eq,
                             F gamma, F bind, F *out, F *partials) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t stride = 2ull * pairs;
    F zero{}, leading{}, one{};
    if (i < pairs) {
        const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
        const F lo = F::from_u64(1) - bind;
#pragma unroll 1
        for (unsigned j = 0; j < 5; ++j) {
            if (j == 2) {
                zero = gamma * zero;
                leading = gamma * leading;
                one = gamma * one;
            }
            Operand<F> a, b;
            if constexpr (First) {
                a = bind_native(rows, live, shift, 2 * i, j, lo, bind);
                b = bind_native(rows, live, shift, 2 * i + 1, j, lo, bind);
            } else {
                const F *flags = data + 4 * j * stride + 4 * i;
                const F *values = flags + 2 * stride;
                a = {bind_pair(flags, bind), bind_pair(values, bind)};
                b = {bind_pair(flags + 2, bind), bind_pair(values + 2, bind)};
            }
            F *column = out + 2 * j * stride + 2 * i;
            column[0] = a.flag;
            column[1] = b.flag;
            column[stride] = a.value;
            column[stride + 1] = b.value;
            zero = zero + a.flag * a.value;
            leading = leading + (b.flag - a.flag) * (b.value - a.value);
            one = one + b.flag * b.value;
        }
    }
    sample(zero, leading, one, eq, pairs, i, partials);
}
}

#define INPUT(F, suffix)                                                                \
    extern "C" __global__ void input_native__##suffix(                                  \
        const uint8_t *rows, uint64_t live, uint32_t shift, uint32_t pairs,             \
        const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,                \
        F gamma, F *partials) {                                                         \
        first_samples(rows, live, shift, pairs,                                         \
                      jolt::RoundEq<F>{eq + inner, eq + outer, log_width},              \
                      gamma, partials);                                                 \
    }                                                                                   \
    extern "C" __global__ void input_first__##suffix(                                   \
        const uint8_t *rows, uint64_t live, uint32_t shift, uint32_t pairs,             \
        const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,                \
        F gamma, F bind, F *out, F *partials) {                                         \
        bind_samples<true, F>(rows, live, shift, nullptr, pairs,                        \
                              jolt::RoundEq<F>{eq + inner, eq + outer, log_width},      \
                              gamma, bind, out, partials);                              \
    }                                                                                   \
    extern "C" __global__ void input_bind__##suffix(                                    \
        const F *data, uint32_t pairs, const F *eq, uint32_t log_width,                 \
        uint32_t inner, uint32_t outer, F gamma, F bind, F *out, F *partials) {         \
        bind_samples<false>(nullptr, 0, 0, data, pairs,                                 \
                            jolt::RoundEq<F>{eq + inner, eq + outer, log_width},        \
                            gamma, bind, out, partials);                                \
    }                                                                                   \
    extern "C" __global__ void input_reduce__##suffix(                                  \
        const F *partials, uint32_t blocks, F *out) {                                   \
        jolt::reduce(partials, blocks, out);                                            \
    }

INPUT(jolt::Bn254Fr, bn254_fr)
INPUT(jolt::Fp128, fp128)
