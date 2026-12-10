// Concatenate after fp128.metal, simd_reduce.metal, and registers_claim_reduction/shader.metal.

#define STAGE3_TRACE_FOLD_COLUMNS 8u

struct Stage3TraceFoldParams {
    uint physical_rows;
    uint prefix_elements;
    uint suffix_elements;
    uint live_chunks;
    uint load_bit;
    uint store_bit;
    uint virtual_bit;
    uint first_bit;
};

struct Stage3Wide224 {
    uint limb[7];
};

struct Stage3Wide192 {
    uint limb[6];
};

SOLINAS_INLINE Stage3Wide224 stage3_wide224_zero() {
    Stage3Wide224 acc;
    for (uint i = 0u; i < 7u; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

SOLINAS_INLINE Stage3Wide192 stage3_wide192_zero() {
    Stage3Wide192 acc;
    for (uint i = 0u; i < 6u; i++) {
        acc.limb[i] = 0u;
    }
    return acc;
}

SOLINAS_INLINE void stage3_wide192_mac_u32(
    thread Stage3Wide192& acc,
    SolinasFp128 coefficient,
    uint scalar)
{
    ulong sl = (ulong)scalar;
    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; i++) {
        ulong word = (ulong)coefficient.limb[i] * sl + (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    ulong tail = (ulong)acc.limb[4] + carry;
    acc.limb[4] = (uint)tail;
    acc.limb[5] += (uint)(tail >> 32);
}

SOLINAS_INLINE void stage3_wide224_mac_u64(
    thread Stage3Wide224& acc,
    SolinasFp128 coefficient,
    ulong scalar)
{
    if (scalar == 0ul) {
        return;
    }
    uint s_lo = (uint)scalar;
    uint s_hi = (uint)(scalar >> 32);

    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; i++) {
        ulong word = (ulong)coefficient.limb[i] * (ulong)s_lo + (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    ulong tail = (ulong)acc.limb[4] + carry;
    acc.limb[4] = (uint)tail;
    tail = (ulong)acc.limb[5] + (tail >> 32);
    acc.limb[5] = (uint)tail;
    acc.limb[6] += (uint)(tail >> 32);

    if (s_hi != 0u) {
        carry = 0ul;
        for (uint i = 0u; i < 4u; i++) {
            ulong word = (ulong)coefficient.limb[i] * (ulong)s_hi + (ulong)acc.limb[i + 1u] + carry;
            acc.limb[i + 1u] = (uint)word;
            carry = word >> 32;
        }
        tail = (ulong)acc.limb[5] + carry;
        acc.limb[5] = (uint)tail;
        acc.limb[6] += (uint)(tail >> 32);
    }
}

SOLINAS_INLINE SolinasFp128 stage3_reduce_wide192(Stage3Wide192 acc) {
    SolinasFp128 folded;
    ulong word = (ulong)acc.limb[4] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[0];
    folded.limb[0] = (uint)word;
    ulong carry = word >> 32;
    word = (ulong)acc.limb[5] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[1] + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)acc.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    word = (ulong)acc.limb[3] + carry;
    folded.limb[3] = (uint)word;
    ulong first_fold_carry = word >> 32;

    word = (ulong)folded.limb[0] + first_fold_carry * (ulong)SOLINAS_OFFSET;
    folded.limb[0] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[1] + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    folded.limb[3] = (uint)((ulong)folded.limb[3] + carry);

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(corrected.carry != 0u, corrected.value, folded);
}

SOLINAS_INLINE SolinasFp128 stage3_reduce_wide224(Stage3Wide224 acc) {
    SolinasFp128 folded;
    ulong word = (ulong)acc.limb[4] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[0];
    folded.limb[0] = (uint)word;
    ulong carry = word >> 32;
    word = (ulong)acc.limb[5] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[1] + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)acc.limb[6] * (ulong)SOLINAS_OFFSET + (ulong)acc.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    word = (ulong)acc.limb[3] + carry;
    folded.limb[3] = (uint)word;
    ulong first_fold_carry = word >> 32;

    word = (ulong)folded.limb[0] + first_fold_carry * (ulong)SOLINAS_OFFSET;
    folded.limb[0] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[1] + carry;
    folded.limb[1] = (uint)word;
    carry = word >> 32;
    word = (ulong)folded.limb[2] + carry;
    folded.limb[2] = (uint)word;
    carry = word >> 32;
    folded.limb[3] = (uint)((ulong)folded.limb[3] + carry);

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(corrected.carry != 0u, corrected.value, folded);
}

SOLINAS_INLINE void stage3_accumulate_u32(
    thread RegistersClaimWide224& acc,
    SolinasFp128 coefficient,
    uint scalar)
{
    ulong sl = (ulong)scalar;
    ulong carry = 0ul;
    for (uint i = 0u; i < 4u; i++) {
        ulong word = (ulong)coefficient.limb[i] * sl + (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
    for (uint i = 4u; i < REGISTERS_CLAIM_WIDE_LIMBS && carry != 0ul; i++) {
        ulong word = (ulong)acc.limb[i] + carry;
        acc.limb[i] = (uint)word;
        carry = word >> 32;
    }
}

SOLINAS_INLINE void stage3_accumulate_u64(
    thread RegistersClaimWide224& acc,
    SolinasFp128 coefficient,
    ulong scalar)
{
    uint hi = (uint)(scalar >> 32);
    if (hi == 0u) {
        stage3_accumulate_u32(acc, coefficient, (uint)scalar);
        return;
    }
    registers_claim_accumulate_u64(acc, coefficient, scalar);
}

// Midpoint column order for `fold_stage3_trace_with_overlap`:
//   0: unexpanded_pc, 1: pc, 2: is_virtual, 3: is_first_in_sequence,
//   4: is_noop, 5: rd_write_value, 6: rs1_value, 7: rs2_value.
kernel void solinas_stage3_trace_fold(
    device const ulong* trace_rows [[buffer(0)]],
    device const SolinasFp128* eq_prefix [[buffer(1)]],
    device SolinasFp128* outputs [[buffer(2)]],
    constant Stage3TraceFoldParams& params [[buffer(3)]],
    threadgroup SolinasFp128* shared [[threadgroup(0)]],
    uint x_hi [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]])
{
    if (x_hi >= params.live_chunks) {
        return;
    }

    ulong row_start = (ulong)x_hi * (ulong)params.prefix_elements;
    uint live = (uint)min((ulong)params.prefix_elements, (ulong)params.physical_rows - row_start);

    Stage3Wide224 acc_upc = stage3_wide224_zero();
    Stage3Wide192 acc_pc = stage3_wide192_zero();
    SolinasSum160 acc_virt = solinas_sum160_zero();
    SolinasSum160 acc_first = solinas_sum160_zero();
    SolinasSum160 acc_noop = solinas_sum160_zero();
    Stage3Wide224 acc_rd = stage3_wide224_zero();
    Stage3Wide224 acc_rs1 = stage3_wide224_zero();
    Stage3Wide224 acc_rs2 = stage3_wide224_zero();

    ulong load_mask = 1ul << params.load_bit;
    ulong store_mask = 1ul << params.store_bit;
    ulong virt_mask = 1ul << params.virtual_bit;
    ulong first_mask = 1ul << params.first_bit;

    // TracePlane buffers are page-aligned with 64-byte (8 x u64) rows.
    device const ulong4* vec_rows = (device const ulong4*)trace_rows;
    for (uint x_lo = tid; x_lo < live; x_lo += threads) {
        SolinasFp128 weight = eq_prefix[x_lo];
        ulong vec_base = 2ul * (row_start + (ulong)x_lo);
        ulong4 lo = vec_rows[vec_base];
        ulong4 hi = vec_rows[vec_base + 1ul];
        ulong word6 = hi.z;
        uint pc = (uint)word6;
        ulong upc = hi.x;
        ulong rs1 = lo.x;
        ulong rs2 = (word6 & load_mask) != 0ul ? 0ul : lo.y;
        ulong rd = (word6 & store_mask) != 0ul ? 0ul : lo.w;

        stage3_wide224_mac_u64(acc_upc, weight, upc);
        if (pc != 0u) {
            stage3_wide192_mac_u32(acc_pc, weight, pc);
        } else {
            solinas_sum160_add(acc_noop, weight);
        }
        if ((word6 & virt_mask) != 0ul) {
            solinas_sum160_add(acc_virt, weight);
        }
        if ((word6 & first_mask) != 0ul) {
            solinas_sum160_add(acc_first, weight);
        }
        stage3_wide224_mac_u64(acc_rd, weight, rd);
        stage3_wide224_mac_u64(acc_rs1, weight, rs1);
        stage3_wide224_mac_u64(acc_rs2, weight, rs2);
    }

    SolinasFp128 cols[STAGE3_TRACE_FOLD_COLUMNS];
    cols[0] = stage3_reduce_wide224(acc_upc);
    cols[1] = stage3_reduce_wide192(acc_pc);
    cols[2] = solinas_reduce_sum160(acc_virt);
    cols[3] = solinas_reduce_sum160(acc_first);
    cols[4] = solinas_reduce_sum160(acc_noop);
    cols[5] = stage3_reduce_wide224(acc_rd);
    cols[6] = stage3_reduce_wide224(acc_rs1);
    cols[7] = stage3_reduce_wide224(acc_rs2);

    uint simdgroups = threads / 32u;
    for (uint col = 0u; col < STAGE3_TRACE_FOLD_COLUMNS; col++) {
        SolinasFp128 sum = solinas_simd_sum_32(cols[col]);
        if (lane == 0u) {
            shared[col * simdgroups + simdgroup] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simdgroup == 0u && lane < STAGE3_TRACE_FOLD_COLUMNS) {
        SolinasFp128 total = solinas_zero();
        for (uint group = 0u; group < simdgroups; group++) {
            total = solinas_add(total, shared[lane * simdgroups + group]);
        }
        outputs[(ulong)lane * (ulong)params.suffix_elements + (ulong)x_hi] = total;
    }
}

#define STAGE3_EARLY_FOLD_COLUMNS 11u
#define STAGE3_EARLY_NOOP_LIMIT 65536u

struct Stage3EarlyFoldParams {
    uint physical_rows;
    uint width;
    uint live_high;
    uint stripe_rows;
    uint stripes;
    uint load_bit;
    uint store_bit;
    uint virtual_bit;
    uint first_bit;
    uint _pad;
};

// Column order for `PendingStage3EarlyFolds::finish`:
//   0: upc*w0, 1: upc*w1, 2: pc*w0, 3: pc*w1,
//   4: is_virtual*w0, 5: is_virtual*w1, 6: is_first*w0, 7: is_first*w1,
//   8: rd_write_value*w0, 9: rs1_value*w0, 10: rs2_value*w0.
kernel void solinas_stage3_early_folds_partial(
    device const ulong* trace_rows [[buffer(0)]],
    device const SolinasFp128* suffix_0 [[buffer(1)]],
    device const SolinasFp128* suffix_1 [[buffer(2)]],
    device SolinasFp128* partials [[buffer(3)]],
    device atomic_uint* noop_count [[buffer(4)]],
    device ulong* noop_cycles [[buffer(5)]],
    constant Stage3EarlyFoldParams& params [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint x_lo = gid.x;
    uint stripe = gid.y;
    if (x_lo >= params.width || stripe >= params.stripes) {
        return;
    }

    uint hi_start = stripe * params.stripe_rows;
    uint hi_end = min(hi_start + params.stripe_rows, params.live_high);

    RegistersClaimWide224 acc_upc0 = registers_claim_wide_zero();
    RegistersClaimWide224 acc_upc1 = registers_claim_wide_zero();
    RegistersClaimWide224 acc_pc0 = registers_claim_wide_zero();
    RegistersClaimWide224 acc_pc1 = registers_claim_wide_zero();
    SolinasSum160 acc_virt0 = solinas_sum160_zero();
    SolinasSum160 acc_virt1 = solinas_sum160_zero();
    SolinasSum160 acc_first0 = solinas_sum160_zero();
    SolinasSum160 acc_first1 = solinas_sum160_zero();
    RegistersClaimWide224 acc_rd = registers_claim_wide_zero();
    RegistersClaimWide224 acc_rs1 = registers_claim_wide_zero();
    RegistersClaimWide224 acc_rs2 = registers_claim_wide_zero();

    ulong load_mask = 1ul << params.load_bit;
    ulong store_mask = 1ul << params.store_bit;
    ulong virt_mask = 1ul << params.virtual_bit;
    ulong first_mask = 1ul << params.first_bit;
    ulong width = (ulong)params.width;
    ulong physical = (ulong)params.physical_rows;

    for (uint x_hi = hi_start; x_hi < hi_end; x_hi++) {
        ulong cycle = (ulong)x_hi * width + (ulong)x_lo;
        if (cycle >= physical) {
            break;
        }
        SolinasFp128 w0 = suffix_0[x_hi];
        SolinasFp128 w1 = suffix_1[x_hi];
        ulong base = 8ul * cycle;
        ulong word6 = trace_rows[base + 6ul];
        uint pc = (uint)word6;
        ulong upc = trace_rows[base + 4ul];
        ulong rs1 = trace_rows[base];
        ulong rs2 = (word6 & load_mask) != 0ul ? 0ul : trace_rows[base + 1ul];
        ulong rd = (word6 & store_mask) != 0ul ? 0ul : trace_rows[base + 3ul];

        if (upc != 0ul) {
            stage3_accumulate_u64(acc_upc0, w0, upc);
            stage3_accumulate_u64(acc_upc1, w1, upc);
        }
        if (pc != 0u) {
            stage3_accumulate_u32(acc_pc0, w0, pc);
            stage3_accumulate_u32(acc_pc1, w1, pc);
        } else if (atomic_load_explicit(noop_count, memory_order_relaxed) <= STAGE3_EARLY_NOOP_LIMIT) {
            uint slot = atomic_fetch_add_explicit(noop_count, 1u, memory_order_relaxed);
            if (slot < STAGE3_EARLY_NOOP_LIMIT) {
                noop_cycles[slot] = cycle;
            }
        }
        if ((word6 & virt_mask) != 0ul) {
            solinas_sum160_add(acc_virt0, w0);
            solinas_sum160_add(acc_virt1, w1);
        }
        if ((word6 & first_mask) != 0ul) {
            solinas_sum160_add(acc_first0, w0);
            solinas_sum160_add(acc_first1, w1);
        }
        if (rd != 0ul) {
            stage3_accumulate_u64(acc_rd, w0, rd);
        }
        if (rs1 != 0ul) {
            stage3_accumulate_u64(acc_rs1, w0, rs1);
        }
        if (rs2 != 0ul) {
            stage3_accumulate_u64(acc_rs2, w0, rs2);
        }
    }

    ulong stripe_base = (ulong)stripe * (ulong)STAGE3_EARLY_FOLD_COLUMNS * width + (ulong)x_lo;
    partials[stripe_base + 0ul * width] = registers_claim_reduce_wide(acc_upc0);
    partials[stripe_base + 1ul * width] = registers_claim_reduce_wide(acc_upc1);
    partials[stripe_base + 2ul * width] = registers_claim_reduce_wide(acc_pc0);
    partials[stripe_base + 3ul * width] = registers_claim_reduce_wide(acc_pc1);
    partials[stripe_base + 4ul * width] = solinas_reduce_sum160(acc_virt0);
    partials[stripe_base + 5ul * width] = solinas_reduce_sum160(acc_virt1);
    partials[stripe_base + 6ul * width] = solinas_reduce_sum160(acc_first0);
    partials[stripe_base + 7ul * width] = solinas_reduce_sum160(acc_first1);
    partials[stripe_base + 8ul * width] = registers_claim_reduce_wide(acc_rd);
    partials[stripe_base + 9ul * width] = registers_claim_reduce_wide(acc_rs1);
    partials[stripe_base + 10ul * width] = registers_claim_reduce_wide(acc_rs2);
}

kernel void solinas_stage3_early_folds_reduce(
    device const SolinasFp128* partials [[buffer(0)]],
    device SolinasFp128* outputs [[buffer(1)]],
    constant Stage3EarlyFoldParams& params [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    uint x_lo = gid.x;
    uint col = gid.y;
    if (x_lo >= params.width || col >= STAGE3_EARLY_FOLD_COLUMNS) {
        return;
    }

    ulong width = (ulong)params.width;
    ulong stripe_stride = (ulong)STAGE3_EARLY_FOLD_COLUMNS * width;
    ulong col_offset = (ulong)col * width + (ulong)x_lo;

    SolinasSum160 total = solinas_sum160_zero();
    for (uint s = 0u; s < params.stripes; s++) {
        solinas_sum160_add(total, partials[(ulong)s * stripe_stride + col_offset]);
    }
    outputs[col_offset] = solinas_reduce_sum160(total);
}
