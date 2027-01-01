#include "input.cuh"
#include "jolt/trace_row.cuh"
#include "jolt/rounds.cuh"
#include "jolt/columns.cuh"
#include <jolt/field/accum.cuh>

namespace {
using jolt::TraceRow;

struct Native {
    uint64_t value;
    bool selected, negative;
};

__device__ Native native(jolt::TraceRows rows, uint64_t live, unsigned shift,
                         uint64_t cycle, unsigned column) {
    if (cycle >= live) return {};
    const auto &row = rows[cycle];
    const uint32_t flags = row.read<uint32_t, TraceRow::meta>() >> shift;
    switch (column) {
        case 0: return {row.rs1_value(), bool(flags & TraceRow::LEFT_RS1), false};
        case 1: return {row.upc(), bool(flags & TraceRow::LEFT_PC), false};
        case 2: return {row.rs2_value(), bool(flags & TraceRow::RIGHT_RS2), false};
        case 3: return {row.read<uint64_t, TraceRow::imm_abs>(), bool(flags & TraceRow::RIGHT_IMM),
                        row.imm_negative()};
        default: return {row.rd_write_value(), bool(flags & TraceRow::RIGHT_RD), false};
    }
}

template <class F>
struct Operand {
    F flag, value;
};

template <unsigned Count, class F>
__device__ void bind_native(jolt::TraceRows rows, uint64_t live, unsigned shift,
                            uint64_t pair, unsigned start, F lo, F hi, const F *weights,
                            unsigned width, Operand<F> (&out)[Count]) {
    const uint64_t base = pair * width;
    jolt::SmallScalarAccumulator<F> values[Count]{};
    jolt::SmallScalarAccumulator<F> flags[Count]{};
#pragma unroll
    for (unsigned j = 0; j < Count; ++j) out[j].flag = {};
    for (unsigned k = 0; k < width; ++k) {
        const F weight = width == 2 ? (k ? hi : lo) : weights[k];
#pragma unroll
        for (unsigned j = 0; j < Count; ++j) {
            const Native a = native(rows, live, shift, base + k, start + j);
            values[j].add_product(a.negative ? -weight : weight, a.value);
            if (a.selected) {
                if constexpr (F::LIMBS == 2) flags[j].add_product(weight, 1);
                else out[j].flag = out[j].flag + weight;
            }
        }
    }
#pragma unroll
    for (unsigned j = 0; j < Count; ++j) {
        if constexpr (F::LIMBS == 2) out[j].flag = flags[j].reduce();
        out[j].value = values[j].reduce();
    }
}

template <class F>
__device__ F bind_pair(const F *column, F r) {
    return column[0] + r * (column[1] - column[0]);
}

template <class F>
__device__ void sample(F zero, F leading, F one, jolt::RoundEq<F> eq,
                       unsigned pairs, uint64_t i, bool need_one, F *partials) {
    F weight{};
    if (i < pairs) weight = eq(i);
    if (need_one)
        jolt::Columns<F, 3>{{weight * zero, weight * leading, weight * one}}.write_partials(partials);
    else
        jolt::Columns<F, 2>{{weight * zero, weight * leading}}.write_partials(partials);
}

template <class F>
__device__ void first_samples(jolt::TraceRows rows, uint64_t live, unsigned shift,
                              unsigned pairs, jolt::RoundEq<F> eq,
                              F gamma, bool need_one, F *partials) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    F zero{}, leading{}, one{};
    if (i < pairs && 2 * i < live) {
#pragma unroll
        for (unsigned j = 0; j < 5; ++j) {
            if (j == 2) {
                zero = gamma * zero;
                leading = gamma * leading;
                if (need_one) one = gamma * one;
            }
            const Native a = native(rows, live, shift, 2 * i, j);
            const Native b = native(rows, live, shift, 2 * i + 1, j);
            F x = F::from_u64(a.value), y = F::from_u64(b.value);
            if (a.negative) x = -x;
            if (b.negative) y = -y;
            if (a.selected) zero = zero + x;
            if (need_one && b.selected) one = one + y;
            if (a.selected != b.selected)
                leading = leading + (a.selected ? x - y : y - x);
        }
    }
    sample(zero, leading, one, eq, pairs, i, need_one, partials);
}

template <bool First, class F>
__device__ void bind_samples(jolt::TraceRows rows, uint64_t live, unsigned shift,
                             const F *data, unsigned width, unsigned count, jolt::RoundEq<F> eq,
                             F gamma, F bind, bool need_one, F *out, F *partials) {
    const uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const unsigned pairs = First ? count : (count + 1ull) / 2;
    const uint64_t stride = 2ull * pairs;
    const uint64_t source_stride = 2ull * count;
    F zero{}, leading{}, one{};
    if (i < pairs) {
        const F lo = F::from_u64(1) - bind;
        // BN254 exceeds the register budget with five operands live.
        // Reducing its products eagerly also avoids three wide accumulators.
        jolt::Accumulator<F> q0{}, qinf{}, q1{};
        constexpr unsigned Count = F::LIMBS == 2 ? 5 : 1;
#pragma unroll 1
        for (unsigned start = 0; start < 5; start += Count) {
            [[maybe_unused]] Operand<F> left[Count], right[Count];
            if constexpr (First) {
                bind_native<Count>(rows, live, shift, 2 * i, start, lo, bind, data, width, left);
                bind_native<Count>(rows, live, shift, 2 * i + 1, start, lo, bind, data, width, right);
            }
#pragma unroll
            for (unsigned k = 0; k < Count; ++k) {
                const unsigned j = start + k;
                if (j == 2) {
                    if constexpr (F::LIMBS == 2) {
                        zero = q0.reduce();
                        leading = qinf.reduce();
                        if (need_one) one = q1.reduce();
                        q0 = {};
                        qinf = {};
                        q1 = {};
                    }
                    zero = gamma * zero;
                    leading = gamma * leading;
                    if (need_one) one = gamma * one;
                }
                Operand<F> a, b;
                if constexpr (First) {
                    a = left[k];
                    b = right[k];
                } else {
                    const F *flags = data + 2 * j * source_stride + 4 * i;
                    const F *values = flags + source_stride;
                    a = {bind_pair(flags, bind), bind_pair(values, bind)};
                    b = {};
                    if (2 * i + 1 < count)
                        b = {bind_pair(flags + 2, bind), bind_pair(values + 2, bind)};
                }
                if (out) {
                    F *column = out + 2 * j * stride + 2 * i;
                    column[0] = a.flag;
                    column[1] = b.flag;
                    column[stride] = a.value;
                    column[stride + 1] = b.value;
                }
                const F df = b.flag - a.flag, dv = b.value - a.value;
                if constexpr (F::LIMBS == 2) {
                    q0.add_product(a.flag, a.value);
                    qinf.add_product(df, dv);
                    if (need_one) q1.add_product(b.flag, b.value);
                } else {
                    zero = zero + a.flag * a.value;
                    leading = leading + df * dv;
                    if (need_one) one = one + b.flag * b.value;
                }
            }
        }
        if constexpr (F::LIMBS == 2) {
            zero = zero + q0.reduce();
            leading = leading + qinf.reduce();
            if (need_one) one = one + q1.reduce();
        }
    }
    sample(zero, leading, one, eq, pairs, i, need_one, partials);
}
}

#define INPUT(F, suffix)                                                                 \
    extern "C" __global__ void input_native__##suffix(                                   \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, uint32_t shift, uint32_t pairs,                                   \
        const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,                 \
        F gamma, uint32_t need_one, F *partials) {                                       \
        first_samples({slots, ids, tails}, live, shift, pairs,                           \
                      jolt::RoundEq<F>{eq + inner, eq + outer, log_width},               \
                      gamma, need_one, partials);                                        \
    }                                                                                    \
    extern "C" __global__ void input_first__##suffix(                                    \
        const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,                 \
        uint64_t live, uint32_t shift, uint32_t pairs,                                   \
        const F *eq, uint32_t log_width, uint32_t inner, uint32_t outer,                 \
        F gamma, F bind, const F *weights, unsigned width, unsigned store,               \
        uint32_t need_one, F *out, F *partials) {                                        \
        bind_samples<true, F>({slots, ids, tails}, live, shift, weights, width, pairs,   \
                              jolt::RoundEq<F>{eq + inner, eq + outer, log_width},       \
                              gamma, bind, need_one, store ? out : nullptr, partials);   \
    }                                                                                    \
    extern "C" __global__ void input_bind__##suffix(                                     \
        const F *data, uint32_t source_pairs, const F *eq, uint32_t log_width,           \
        uint32_t inner, uint32_t outer, F gamma, F bind, uint32_t need_one,              \
        F *out, F *partials) {                                                           \
        bind_samples<false>({}, 0, 0, data, 2, source_pairs,                             \
                            jolt::RoundEq<F>{eq + inner, eq + outer, log_width},         \
                            gamma, bind, need_one, out, partials);                       \
    }                                                                                    \
    extern "C" __global__ void input_reduce__##suffix(                                   \
        const F *partials, uint32_t blocks, uint32_t chunks, F *out) {                   \
        jolt::reduce_chunks(partials, blocks, chunks, out);                              \
    }

INPUT(jolt::Bn254Fr, bn254_fr)
INPUT(jolt::Fp128, fp128)
