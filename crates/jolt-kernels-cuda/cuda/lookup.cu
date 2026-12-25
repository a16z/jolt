#include "lookup.cuh"
#include "jolt/operands.cuh"
#include "jolt/ram.cuh"

namespace {
__device__ uint64_t spread(uint32_t word) {
    uint64_t x = word;
    x = (x | (x << 16)) & 0x0000ffff0000ffffull;
    x = (x | (x << 8)) & 0x00ff00ff00ff00ffull;
    x = (x | (x << 4)) & 0x0f0f0f0f0f0f0f0full;
    x = (x | (x << 2)) & 0x3333333333333333ull;
    return (x | (x << 1)) & 0x5555555555555555ull;
}
}

extern "C" __global__ void lookup_rows(const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,
                                      unsigned live, const uint8_t *tags, uint64_t *bits,
                                      uint8_t *flags, uint64_t *meta, uint32_t *pc) {
    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t mask = 0;
    uint32_t high = 0;
    if (j < live) {
        const auto &row = jolt::TraceRows{slots, ids, tails}[j];
        pc[j] = high = row.pc();
        const auto op = jolt::operands(row);
        const uint8_t flag = tags[uint16_t(row.tag())];
        flags[j] = flag;
        const unsigned table = flag & 127;
        if (table) mask = 1ull << (table - 1);
        if (flag & 128) {
            bits[2*j] = op.right_lookup_lo;
            bits[2*j+1] = op.right_lookup_hi;
        } else {
            const uint64_t x = op.left_lookup, y = op.right_lookup_lo;
            bits[2*j] = (spread(x) << 1) | spread(y);
            bits[2*j+1] = (spread(x >> 32) << 1) | spread(y >> 32);
        }
    }
    for (int offset = 16; offset; offset >>= 1) {
        mask |= __shfl_down_sync(0xffffffffu, mask, offset);
        high = max(high, __shfl_down_sync(0xffffffffu, high, offset));
    }
    if (threadIdx.x % 32 == 0) {
        auto *words = reinterpret_cast<unsigned long long *>(meta);
        if (mask) atomicOr(words, mask);
        if (high) atomicMax(words + 1, static_cast<unsigned long long>(high));
    }
}

extern "C" __global__ void hot_rows(const uint8_t *slots, const uint32_t *ids, const uint8_t *tails,
                                   unsigned live, uint64_t bytecode, uint64_t lowest,
                                   unsigned words, unsigned has_pc, unsigned has_ram,
                                   uint32_t *pc, uint32_t *ram, unsigned *invalid) {
    const uint64_t j = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j >= live) return;
    const auto &row = jolt::TraceRows{slots, ids, tails}[j];
    if (!has_pc) {
        pc[j] = row.pc();
        if (row.pc() >= bytecode) atomicOr(invalid, 1);
    }
    if (!has_ram) {
        const auto word = jolt::ram_word(row, lowest, words);
        ram[j] = word.packed();
        if (word.invalid) atomicOr(invalid, 1);
    }
}
