#pragma once
#include "../outer.cuh"
#include <jolt/field/accum.cuh>
#include "rounds.cuh"

namespace outer {
using jolt::Fp128;
using jolt::TraceRow;
using i128 = __int128;

__device__ Row extract(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                       uint64_t next_bits, uint64_t cycle) {
    const auto *rows = reinterpret_cast<const TraceRow *>(bytes);
    if (cycle + 1 < live) {
        const auto &next = rows[cycle + 1];
        next_upc = next.upc();
        next_bits = uint64_t(next.read<uint32_t>(TraceRow::meta)) << 32 | next.pc();
    }
    return Row(cycle < live ? rows[cycle] : padding, next_upc, next_bits);
}

template<class F>
__device__ void add(jolt::SmallScalarAccumulator<F> &sum, F weight, i128 x) {
    sum.add_product(x < 0 ? -weight : weight, uint64_t(x < 0 ? -x : x));
}

// The widest B input is a difference of two double words. The largest
// coefficient 1-norm along either diagonal is 553983, so signed 160 bits
// suffice for B, and 32 bits for guards of magnitude at most three.
struct Signed {
    uint64_t lo, mid;
    uint32_t hi;

    __device__ static Signed from(i128 low, i128 high) {
        high += low >> 64;
        return {uint64_t(low), uint64_t(high), uint32_t(high >> 64)};
    }

    __device__ Signed operator+(Signed b) const {
        uint64_t carry = 0;
        const auto l = jolt::detail::adc(lo, b.lo, carry);
        const auto m = jolt::detail::adc(mid, b.mid, carry);
        return {l, m, hi + b.hi + uint32_t(carry)};
    }

    __device__ Signed operator-(Signed b) const {
        uint64_t borrow = 0;
        const auto l = jolt::detail::sbb(lo, b.lo, borrow);
        const auto m = jolt::detail::sbb(mid, b.mid, borrow);
        return {l, m, hi - b.hi - uint32_t(borrow)};
    }

    __device__ Fp128 field() const {
        const bool negative = hi >> 31;
        const auto x = negative ? Signed{} - *this : *this;
        const auto value = Fp128::reduce_scalar({x.lo, x.mid, x.hi, 0});
        return negative ? -value : value;
    }
};

// Extrapolate from -4..5 to -9..-5 and 6..9. The two diagonals
// hold the first and last difference of each order.
template<class T>
__device__ void extend(const T *values, T *out) {
    static_assert(domain == 10);
    T trailing[domain], leading[domain];
#pragma unroll
    for (int i = 0; i < domain; ++i) trailing[i] = values[i];
    leading[0] = trailing[0];
#pragma unroll
    for (int k = 1; k < domain; ++k) {
#pragma unroll
        for (int i = 0; i + k < domain; ++i) trailing[i] = trailing[i+1] - trailing[i];
        leading[k] = trailing[0];
    }
#pragma unroll
    for (int step = 0; step < 5; ++step) {
#pragma unroll
        for (int k = domain-2; k >= 0; --k) leading[k] = leading[k] - leading[k+1];
        out[4-step] = leading[0];
    }
#pragma unroll
    for (int step = 0; step < 4; ++step) {
#pragma unroll
        for (int k = 1; k < domain; ++k) trailing[k] = trailing[k] + trailing[k-1];
        out[5+step] = trailing[domain-1];
    }
}

template<int lanes>
__device__ void partials(const Fp128 (&values)[lanes], Fp128 (&stash)[lanes][8],
                         unsigned block, unsigned blocks, Fp128 *out,
                         const unsigned *wires = nullptr) {
#pragma unroll
    for (int i = 0; i < lanes; ++i) {
        Fp128 v = values[i];
#pragma unroll
        for (int step = 16; step; step /= 2) {
            Fp128 other{__shfl_down_sync(0xffffffffu, v.w[0], step),
                        __shfl_down_sync(0xffffffffu, v.w[1], step)};
            v = v + other;
        }
        if (threadIdx.x % 32 == 0) stash[i][threadIdx.x/32] = v;
    }
    __syncthreads();
    if (threadIdx.x < lanes) {
        Fp128 sum = stash[threadIdx.x][0];
#pragma unroll
        for (unsigned warp = 1; warp < 8; ++warp) sum = sum + stash[threadIdx.x][warp];
        const auto lane = wires ? wires[threadIdx.x] - 1 : threadIdx.x;
        out[uint64_t(lane)*blocks + block] = sum;
    }
}

__device__ void uniskip(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                        uint64_t next_bits, unsigned cycles, const Fp128 *eq,
                        unsigned width, Fp128 *out) {
    constexpr int nodes = domain-1;
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    Fp128 values[nodes]{};
    if (t < cycles) {
        int a[2][domain]{};
        i128 b[2][domain]{}, high[domain]{};
        extract(bytes, live, next_upc, next_bits, t).groups(a[0], a[1], b[0], b[1], high);
        int az0[nodes], az1[nodes];
        i128 bz0[nodes];
        extend(a[0], az0);
        extend(b[0], bz0);
        // The first stream has only single-word passengers. Even the
        // extended products fit in 106 bits, below the Fp128 modulus.
#pragma unroll
        for (int i = 0; i < nodes; ++i) {
            const auto product = bz0[i] * az0[i];
            const auto mag = product < 0 ? -product : product;
            const Fp128 x{uint64_t(mag), uint64_t(mag >> 64)};
            values[i] = product < 0 ? -x : x;
        }
        Signed base[domain], bz1[nodes];
#pragma unroll
        for (int i = 0; i < domain; ++i) base[i] = Signed::from(b[1][i], high[i]);
        extend(a[1], az1);
        extend(base, bz1);
        const auto outer = eq[5*width + t/width];
        const auto first = eq[t%width] * outer;
        const auto second = eq[2*width + t%width] * outer;
#pragma unroll
        for (int i = 0; i < nodes; ++i) {
            jolt::SmallScalarAccumulator<Fp128> term{};
            add(term, bz1[i].field(), az1[i]);
            jolt::Accumulator<Fp128> sum{};
            sum.add_product(values[i], first);
            sum.add_product(term.reduce(), second);
            values[i] = sum.reduce();
        }
    }
    __shared__ Fp128 stash[nodes][8];
    partials(values, stash, blockIdx.x, gridDim.x, out);
}

// Two blocks share a row range. Grouping by wire type keeps the
// four signed/wide terms and Boolean selects apart from word products.
template<bool mixed_group>
__device__ void claims(const uint8_t *bytes, uint64_t live, uint64_t next_upc,
                       uint64_t next_bits, unsigned cycles, const Fp128 *eq,
                       unsigned width, Fp128 *out) {
    constexpr int lanes = (mixed_group ? sizeof(mixed) : sizeof(words)) / sizeof(unsigned);
    const auto *ids = mixed_group ? mixed : words;
    const unsigned blocks = gridDim.x / 2, block = blockIdx.x / 2;
    Fp128 values[lanes]{};
    for (uint64_t t = uint64_t(block)*blockDim.x + threadIdx.x; t < cycles;
         t += uint64_t(blocks)*blockDim.x) {
        const auto row = extract(bytes, live, next_upc, next_bits, t);
        const auto weight = eq[t%width] * eq[2*width + t/width];
#pragma unroll
        for (int i = 0; i < lanes; ++i) {
            const unsigned wire = ids[i];
            if (mixed_group && i >= wide) {
                if (row.lo[wire]) values[i] = values[i] + weight;
            } else {
                jolt::SmallScalarAccumulator<Fp128> term{};
                if constexpr (mixed_group) {
                    add(term, weight, row.lo[wire]);
                    if (row.hi[wire]) add(term, eq[width+t%width]*eq[2*width+t/width], row.hi[wire]);
                } else {
                    term.add_product(weight, uint64_t(row.lo[wire]));
                }
                values[i] = values[i] + term.reduce();
            }
        }
    }
    __shared__ Fp128 stash[lanes][8];
    partials(values, stash, block, blocks, out, ids);
}
}
