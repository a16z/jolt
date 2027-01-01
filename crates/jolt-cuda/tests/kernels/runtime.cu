#include "generated.cuh"

extern "C" __global__ void empty() {}

extern "C" __global__ void publish(const uint32_t* input, uint32_t* output, PublishParams params) {
    const auto start = clock64();
    while (clock64() - start < params.delay) {}
    *output = input[params.index];
}
