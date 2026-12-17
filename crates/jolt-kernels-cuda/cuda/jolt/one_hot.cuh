#pragma once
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
}
