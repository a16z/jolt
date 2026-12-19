#pragma once
#include "trace_row.cuh"

namespace jolt {
struct RamWord {
    uint32_t word;
    bool mapped;
    bool invalid;

    // Callers admit at most 31 address bits, leaving bit zero for presence.
    __device__ uint32_t packed() const { return (word << 1) | mapped; }

    // An invalid word packs as unmapped; its producer reports it separately.
    __device__ static bool mapped_in(uint32_t packed) { return packed & 1; }
    __device__ static uint32_t word_in(uint32_t packed) { return packed >> 1; }
};

// RemappedRamAddress drops zero and below-base addresses. A mapped address
// outside the proof domain is an invariant violation, not a cold row.
__device__ inline RamWord ram_word(const TraceRow &row, uint64_t lowest, uint64_t words) {
    const uint64_t raw = row.ram_address();
    if (raw == 0 || raw < lowest) return {};
    const uint64_t word = (raw - lowest) / 8;
    if (word >= words || word >= UINT32_MAX) return {0, false, true};
    return {uint32_t(word), true, false};
}
}
