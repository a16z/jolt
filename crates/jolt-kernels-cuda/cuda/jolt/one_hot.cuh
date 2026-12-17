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

    __device__ bool grouped() const {
        return (mode == lazy || mode == materialize) && chunks.instruction * chunks.bits == 128;
    }

    // Four aligned instruction digits fit wholly in a single limb for every
    // supported partition of 128 bits. Read each strided lookup index just once.
    __device__ void instruction_four(unsigned col, unsigned row, F (&group)[4]) const {
        const unsigned shift = (chunks.instruction - col - 4) * chunks.bits;
        const unsigned mask = (1u << chunks.bits) - 1;
        const unsigned stride = chunks.columns() << chunks.bits;
        const F *column = branches + (col << chunks.bits);
        auto load = [&](unsigned t) {
            const uint64_t limb = t < rows.live ? rows.lookup[2ull * t + (shift >> 6)] : 0;
            return unsigned(limb >> (shift & 63));
        };
        auto add = [&](unsigned slot, unsigned digits) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const auto digit = (digits >> ((3 - i) * chunks.bits)) & mask;
                group[i] = group[i] + column[slot * stride + (i << chunks.bits) + digit];
            }
        };
        if (width >= 32 && width % 8 == 0 && len % 64 == 0 && blockDim.x <= 128) {
            // A warp owns 32 pairs. Load eight adjacent slots per row,
            // then transpose into lane order with a bank rotation per slot.
            __shared__ unsigned tiles[4][8*32];
            unsigned *tile = tiles[threadIdx.x / 32];
            const unsigned lane = threadIdx.x % 32, slot = lane % 8;
            const unsigned first = row - 2*lane;
#pragma unroll 1
            for (unsigned base = 0; base < width; base += 8) {
#pragma unroll
                for (unsigned j = 0; j < 32; j += 4) {
                    const unsigned p = j + lane / 8;
                    tile[slot*32 + (p + slot*4)%32] =
                        load((first + 2*p)*width + base + slot);
                }
                __syncwarp();
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    add(base + j, tile[j*32 + (lane + j*4)%32]);
                __syncwarp();
            }
        } else {
#pragma unroll 1
            for (unsigned slot = 0; slot < width; ++slot)
                add(slot, load(row * width + slot));
        }
        if (mode == materialize) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) dst[uint64_t(col + i) * len + row] = group[i];
        }
    }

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
