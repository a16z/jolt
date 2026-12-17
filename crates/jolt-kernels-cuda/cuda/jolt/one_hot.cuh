#pragma once
#include "../one_hot.cuh"
#include "lookup.cuh"

namespace jolt {
struct Chunks {
    unsigned instruction, bytecode, ram, bits;

    __device__ unsigned columns() const { return instruction + bytecode + ram; }
};

struct Digit {
    unsigned value;
    bool hot;
};

// JoltRaPolynomialLayout orders families and RaChunkSelector takes the high chunk first.
// Padded rows select digit zero for lookup and PC, and no RAM word.
struct HotRows {
    const uint64_t *lookup;
    const uint32_t *pc;
    const uint32_t *ram;
    unsigned live;

    __device__ Digit get(Chunks chunks, unsigned col, unsigned row) const {
        const unsigned mask = (1u << chunks.bits) - 1;
        if (col < chunks.instruction) {
            const unsigned shift = (chunks.instruction - 1 - col) * chunks.bits;
            const auto index = row < live ? lookup_index(lookup, row) : 0;
            return {unsigned(index >> shift) & mask, true};
        }
        const unsigned end = chunks.instruction + chunks.bytecode;
        if (col < end) {
            const unsigned shift = (end - 1 - col) * chunks.bits;
            const unsigned index = row < live ? pc[row] : 0;
            return {(index >> shift) & mask, true};
        }
        const unsigned shift = (chunks.columns() - 1 - col) * chunks.bits;
        const unsigned entry = row < live ? ram[row] : 0;
        return {((entry >> 1) >> shift) & mask, bool(entry & 1)};
    }
};

// Each sample thread owns both rows of its pair, even for columns with a
// zero batching weight. Bind all columns so their openings remain available.
template<class F>
struct Selectors {
    HotRows rows;
    Chunks chunks;
    const F *branches, *src;
    F *dst;
    unsigned len, width, mode;
    F r;

    __device__ F gather(unsigned col, unsigned row) const {
        const unsigned stride = chunks.columns() << chunks.bits;
        const unsigned start = row * width;
        const F *column = branches + (col << chunks.bits);
        F sum{};
#pragma unroll 1
        for (unsigned slot = 0; slot < width; ++slot) {
            const auto digit = rows.get(chunks, col, start + slot);
            if (digit.hot) sum = sum + column[slot * stride + digit.value];
        }
        return sum;
    }

    __device__ F value(unsigned col, unsigned row) const {
        if (mode == lazy) return gather(col, row);
        const uint64_t j = uint64_t(col) * len + row;
        F x;
        if (mode == materialize) {
            x = gather(col, row);
        } else {
            const F a = mode == dense ? src[2*j] : gather(col, 2*row);
            const F b = mode == dense ? src[2*j+1] : gather(col, 2*row+1);
            x = a + r * (b - a);
        }
        dst[j] = x;
        return x;
    }
};
}
