#include <metal_stdlib>
using namespace metal;

// Separate library from metal_cyclic_quotient.metal so the prewire thread
// compiles independently without compiling the four LOG_D quotient libraries.
kernel void jolt_cyclic_prewire(
    device const int *matrix [[buffer(0)]],
    device int *sink [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid == 0u) {
        sink[0] = matrix[0];
    }
}
