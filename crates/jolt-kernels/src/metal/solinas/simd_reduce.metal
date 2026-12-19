SOLINAS_INLINE SolinasFp128 solinas_simd_sum_32(SolinasFp128 value) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        SolinasFp128 other;
        other.limb = simd_shuffle_down(value.limb, offset);
        value = solinas_add(value, other);
    }
    return value;
}

#ifndef SOLINAS_OMIT_SIMD_REDUCE_KERNELS
struct SolinasTouchParams {
    uint pages;
    uint page_words;
};

// Reads one word of every page of a host-written buffer to fault pages outside
// the consuming kernel.
kernel void solinas_touch_pages(
    device const uint* data [[buffer(0)]],
    device uint* sink [[buffer(1)]],
    constant SolinasTouchParams& params [[buffer(2)]],
    uint page [[thread_position_in_grid]])
{
    if (page < params.pages) {
        sink[page & 255u] = data[page * params.page_words];
    }
}

// Writes one word of every page of a freshly allocated buffer: faults and
// wires writable GPU page-table entries without zero-filling the full payload.
kernel void solinas_fault_pages(
    device uint* data [[buffer(0)]],
    constant SolinasTouchParams& params [[buffer(1)]],
    uint page [[thread_position_in_grid]])
{
    if (page < params.pages) {
        data[(ulong)page * (ulong)params.page_words] = 0u;
    }
}

struct InstructionClaimReductionParams {
    uint input_count;
    uint output_count;
    uint columns;
    uint reserved;
};

kernel void solinas_instruction_claim_reduce(
    device const SolinasFp128* input [[buffer(0)]],
    device SolinasFp128* output [[buffer(1)]],
    constant InstructionClaimReductionParams& params [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    for (uint column = 0u; column < params.columns; column++) {
        SolinasFp128 value = gid < params.input_count
            ? input[column * params.input_count + gid]
            : solinas_zero();
        value = solinas_simd_sum_32(value);
        if (lane == 0u && gid / 32u < params.output_count) {
            output[column * params.output_count + gid / 32u] = value;
        }
    }
}
#endif
