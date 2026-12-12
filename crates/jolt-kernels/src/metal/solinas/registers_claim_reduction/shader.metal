// Concatenate after the offset-specialized fp128.metal and simd_reduce.metal.

#define REGISTERS_CLAIM_WIDE_LIMBS 7u

struct RegistersClaimWide224 {
    uint limb[REGISTERS_CLAIM_WIDE_LIMBS];
};

SOLINAS_INLINE RegistersClaimWide224 registers_claim_wide_zero() {
    RegistersClaimWide224 result;
    for (uint i = 0u; i < REGISTERS_CLAIM_WIDE_LIMBS; i++) {
        result.limb[i] = 0u;
    }
    return result;
}

SOLINAS_INLINE void registers_claim_accumulate_u64(
    thread RegistersClaimWide224& accumulator,
    SolinasFp128 coefficient,
    ulong scalar)
{
    uint scalar_limb[2] = {(uint)scalar, (uint)(scalar >> 32)};
    for (uint i = 0u; i < 4u; i++) {
        ulong carry = 0ul;
        for (uint j = 0u; j < 2u; j++) {
            uint k = i + j;
            ulong word = (ulong)coefficient.limb[i] * (ulong)scalar_limb[j]
                + (ulong)accumulator.limb[k]
                + carry;
            accumulator.limb[k] = (uint)word;
            carry = word >> 32;
        }

        uint k = i + 2u;
        while (carry != 0ul && k < REGISTERS_CLAIM_WIDE_LIMBS) {
            ulong word = (ulong)accumulator.limb[k] + carry;
            accumulator.limb[k] = (uint)word;
            carry = word >> 32;
            k++;
        }
    }
}

SOLINAS_INLINE SolinasFp128 registers_claim_reduce_wide(
    RegistersClaimWide224 accumulator)
{
    // Fold the 96 bits above 2^128 with 2^128 = SOLINAS_OFFSET (mod p).
    SolinasFp128 folded;
    ulong carry = 0ul;
    for (uint i = 0u; i < 3u; i++) {
        ulong word = (ulong)accumulator.limb[i + 4u] * (ulong)SOLINAS_OFFSET
            + (ulong)accumulator.limb[i]
            + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }

    ulong word = (ulong)accumulator.limb[3] + carry;
    folded.limb[3] = (uint)word;
    carry = word >> 32;

    word = (ulong)folded.limb[0] + carry * (ulong)SOLINAS_OFFSET;
    folded.limb[0] = (uint)word;
    carry = word >> 32;
    for (uint i = 1u; i < 4u; i++) {
        word = (ulong)folded.limb[i] + carry;
        folded.limb[i] = (uint)word;
        carry = word >> 32;
    }

    SolinasCorrection corrected = solinas_add_offset(folded);
    return solinas_select(
        carry != 0ul || corrected.carry != 0u,
        corrected.value,
        folded);
}
