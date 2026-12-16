#pragma once
#include <stdint.h>

namespace jolt {
__device__ inline __uint128_t lookup_index(const uint64_t *bits, unsigned j) {
    const auto *pair = bits + 2ull*j;
    return __uint128_t(pair[1]) << 64 | pair[0];
}
}
