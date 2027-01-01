#pragma once
#include "trace_row.cuh"

namespace jolt {
struct Operands {
    uint64_t lookup_output, left_lookup, right_lookup_lo, right_lookup_hi;
    uint64_t left_input;
    __uint128_t right_input_abs;
    bool right_input_negative;

    // ShiftData adds an immediate to rs2 before truncating the lookup
    // operand. Its instruction input can require 65 bits.
    __device__ static Operands pair(uint64_t x, __int128_t y, uint64_t output) {
        return {output, x, uint64_t(y), 0, x, __uint128_t(y < 0 ? -y : y), y < 0};
    }

    __device__ static Operands combined(uint64_t x, __int128_t y, __uint128_t index, uint64_t output) {
        Operands o = pair(x, y, output);
        o.left_lookup = 0;
        o.right_lookup_lo = uint64_t(index);
        o.right_lookup_hi = uint64_t(index >> 64);
        return o;
    }
};

template<class T>
__device__ inline T rotate_right(T x, unsigned shift) {
    return shift ? T((x >> shift) | (x << (8 * sizeof(T) - shift))) : x;
}

// RV64 LookupQuery on the resident row. Compute the output even on rows
// with no destination register (branches, assertions and discarded writes).
__device__ inline Operands operands(const TraceRow &row) {
    const Tag tag = row.tag();
    const uint64_t x = row.rs1_value(), r = row.rs2_value();
    const __int128_t magnitude = row.read<uint64_t, TraceRow::imm_abs>();
    const __int128_t imm = row.imm_negative() ? -magnitude : magnitude;
    const uint64_t i = uint64_t(imm);
    const uint64_t pc = row.upc();
    switch (tag) {
    case Tag::Noop:
    case Tag::FENCE:
    case Tag::SD:
    case Tag::VirtualHostIO:
    case Tag::JoltSuccess:
    case Tag::JoltPanic:
    case Tag::FIELD_ADD:
    case Tag::FIELD_SUB:
    case Tag::FIELD_MUL:
    case Tag::FIELD_INV:
    case Tag::FIELD_ASSERT_EQ:
    case Tag::FIELD_ASSERT_ZERO:
    case Tag::FIELD_LOAD_IMM:
    case Tag::FIELD_LOAD_ACCUMULATE_FROM_REGISTER:
        return {};
    case Tag::FIELD_LOAD_ACCUMULATE_FROM_MEMORY:
    case Tag::LD: return Operands::pair(0, row.rd_write_value(), 0);
    case Tag::VirtualAdvice:
    case Tag::VirtualAdviceLoad:
    case Tag::FIELD_ADVICE_LIMB:
        return Operands::combined(0, 0, row.rd_write_value(), row.rd_write_value());
    case Tag::LUI: return Operands::pair(0, i, i);
    case Tag::AUIPC: return Operands::combined(pc, imm, pc + imm, pc + i);
    case Tag::JAL: return Operands::combined(pc, i, __uint128_t(pc) + i, pc + i);
    case Tag::JALR: return Operands::combined(x, i, __uint128_t(x) + i, (x + i) & ~1ull);
    case Tag::ADD:
    case Tag::ADDI:
    case Tag::ADDW:
    case Tag::ADDIW: {
        const uint64_t y = tag == Tag::ADD || tag == Tag::ADDW ? r : i;
        const bool word = tag == Tag::ADDW || tag == Tag::ADDIW;
        return Operands::combined(x, y, __uint128_t(x) + y, word ? uint64_t(int32_t(x + y)) : x + y);
    }
    case Tag::SUB:
    case Tag::SUBW:
        return Operands::combined(x, r, (__uint128_t(1) << 64) + x - r,
                                  tag == Tag::SUBW ? uint64_t(int32_t(x - r)) : x - r);
    case Tag::MUL:
    case Tag::MULW:
    case Tag::MULHU:
    case Tag::VirtualMULI:
    case Tag::VirtualMULIW:
    case Tag::VirtualAssertMulUNoOverflow: {
        const uint64_t y = tag == Tag::VirtualMULI || tag == Tag::VirtualMULIW ? i : r;
        const __uint128_t product = __uint128_t(x) * y;
        uint64_t output = uint64_t(product);
        if (tag == Tag::MULW || tag == Tag::VirtualMULIW) output = int32_t(output);
        if (tag == Tag::MULHU) output = product >> 64;
        if (tag == Tag::VirtualAssertMulUNoOverflow) output = (product >> 64) == 0;
        return Operands::combined(x, y, product, output);
    }
    case Tag::AND: return Operands::pair(x, r, x & r);
    case Tag::ANDI: return Operands::pair(x, i, x & i);
    case Tag::ANDN: return Operands::pair(x, r, x & ~r);
    case Tag::OR: return Operands::pair(x, r, x | r);
    case Tag::ORI: return Operands::pair(x, i, x | i);
    case Tag::XOR: return Operands::pair(x, r, x ^ r);
    case Tag::XORI: return Operands::pair(x, i, x ^ i);
    case Tag::VirtualAssertEQ:
    case Tag::BEQ: return Operands::pair(x, r, x == r);
    case Tag::BNE: return Operands::pair(x, r, x != r);
    case Tag::BGE: return Operands::pair(x, r, int64_t(x) >= int64_t(r));
    case Tag::BGEU: return Operands::pair(x, r, x >= r);
    case Tag::SLT:
    case Tag::BLT: return Operands::pair(x, r, int64_t(x) < int64_t(r));
    case Tag::SLTU:
    case Tag::BLTU: return Operands::pair(x, r, x < r);
    case Tag::SLTI: return Operands::pair(x, i, int64_t(x) < int64_t(i));
    case Tag::SLTIU: return Operands::pair(x, i, x < i);
    case Tag::VirtualAssertLTE: return Operands::pair(x, r, x <= r);
    case Tag::VirtualAssertValidDiv0: return Operands::pair(x, r, x != 0 || r == UINT64_MAX);
    case Tag::VirtualAssertValidUnsignedRemainder: return Operands::pair(x, r, r == 0 || x < r);
    case Tag::VirtualMovsign: return Operands::pair(x, i, int64_t(x) >> 63);
    case Tag::VirtualNegateIf: return Operands::pair(x, r, x >> 63 ? -r : r);
    case Tag::VirtualZeroExtendWord: return Operands::combined(x, 0, x, uint32_t(x));
    case Tag::VirtualSignExtendWord: return Operands::combined(x, 0, x, int32_t(x));
    case Tag::VirtualPow2: return Operands::combined(x, 0, x, 1ull << (x & 63));
    case Tag::VirtualPow2W: return Operands::combined(x, 0, x, 1ull << (x & 31));
    case Tag::VirtualPow2I: return Operands::combined(0, i, i, 1ull << (i & 63));
    case Tag::VirtualPow2IW: return Operands::combined(0, imm, i, 1ull << (i & 31));
    case Tag::VirtualShiftRightBitmask: return Operands::combined(x, 0, x, UINT64_MAX << (x & 63));
    case Tag::VirtualShiftRightBitmaskI: return Operands::combined(0, i, i, UINT64_MAX << (i & 63));
    case Tag::VirtualShiftRightBitmaskW: return Operands::combined(x, 0, x, uint32_t(UINT32_MAX << (x & 31)));
    case Tag::VirtualRev8W: {
        const uint64_t lo = __byte_perm(uint32_t(x), 0, 0x0123);
        const uint64_t hi = __byte_perm(uint32_t(x >> 32), 0, 0x0123);
        return Operands::combined(x, 0, x, (hi << 32) | lo);
    }
    case Tag::VirtualROTRI:
    case Tag::VirtualROTRIW: {
        const unsigned s = i ? __ffsll(i) - 1 : 64;
        return Operands::pair(x, imm, tag == Tag::VirtualROTRI ? rotate_right(x, s & 63)
                              : rotate_right(uint32_t(x), s < 32 ? s : 0));
    }
    case Tag::VirtualSRA:
    case Tag::VirtualSRAI:
    case Tag::VirtualSRL:
    case Tag::VirtualSRLI: {
        const __int128_t y = tag == Tag::VirtualSRA || tag == Tag::VirtualSRL ? __int128_t(r) : imm;
        const unsigned s = (__ffsll(uint64_t(y)) - 1) & 63;
        const bool logical = tag == Tag::VirtualSRL || tag == Tag::VirtualSRLI;
        return Operands::pair(x, y, logical ? (x >> s) : uint64_t(int64_t(x) >> s));
    }
    case Tag::VirtualSRAW:
    case Tag::VirtualSRAIW:
    case Tag::VirtualSRLW:
    case Tag::VirtualSRLIW: {
        const __int128_t y = tag == Tag::VirtualSRAW || tag == Tag::VirtualSRLW ? __int128_t(r) : imm;
        const unsigned s = __ffsll(uint64_t(y)) - 1;
        const bool logical = tag == Tag::VirtualSRLW || tag == Tag::VirtualSRLIW;
        const int32_t out = logical ? int32_t(s < 32 ? uint32_t(x) >> s : 0)
                                    : int32_t(x) >> (s < 32 ? s : 31);
        return Operands::pair(x, y, out);
    }
    case Tag::VirtualXORROTL1: return Operands::pair(x, r, x ^ rotate_right(r, 63));
    case Tag::VirtualXORROT2: return Operands::pair(x, r, rotate_right(x ^ r, 2));
    case Tag::VirtualXORROT16: return Operands::pair(x, r, rotate_right(x ^ r, 16));
    case Tag::VirtualXORROT24: return Operands::pair(x, r, rotate_right(x ^ r, 24));
    case Tag::VirtualXORROT32: return Operands::pair(x, r, rotate_right(x ^ r, 32));
    case Tag::VirtualXORROT61: return Operands::pair(x, r, rotate_right(x ^ r, 61));
    case Tag::VirtualXORROT63: return Operands::pair(x, r, rotate_right(x ^ r, 63));
    case Tag::VirtualXORROTW6: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 6));
    case Tag::VirtualXORROTW7: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 7));
    case Tag::VirtualXORROTW8: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 8));
    case Tag::VirtualXORROTW12: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 12));
    case Tag::VirtualXORROTW16: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 16));
    case Tag::VirtualXORROTW19: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 19));
    case Tag::VirtualXORROTW22: return Operands::pair(x, r, rotate_right(uint32_t(x ^ r), 22));
    case Tag::VirtualPext:
    case Tag::VirtualPextSigned: {
        uint64_t packed = 0;
        unsigned count = 0;
        for (uint64_t mask = r; mask; mask &= mask - 1) {
            packed |= uint64_t((x & mask & -mask) != 0) << count++;
        }
        if (tag == Tag::VirtualPextSigned && count && count < 64 && (packed >> (count - 1))) {
            packed |= UINT64_MAX << count;
        }
        return Operands::pair(x, r, packed);
    }
    case Tag::VirtualWindowMaskB:
    case Tag::VirtualWindowMaskH:
    case Tag::VirtualWindowMaskW: {
        const unsigned width = tag == Tag::VirtualWindowMaskB ? 1 : tag == Tag::VirtualWindowMaskH ? 2 : 4;
        const uint64_t mask = (1ull << (8 * width)) - 1;
        return Operands::combined(x, i, __uint128_t(x) + i, mask << (8 * ((x + i) & (8 - width))));
    }
    case Tag::VirtualShiftDataB:
    case Tag::VirtualShiftDataH:
    case Tag::VirtualShiftDataW: {
        const unsigned width = tag == Tag::VirtualShiftDataB ? 1 : tag == Tag::VirtualShiftDataH ? 2 : 4;
        const uint64_t mask = (1ull << (8 * width)) - 1;
        return Operands::pair(x, r + imm, (x & mask) << (8 * ((r + i) & (8 - width))));
    }
    case Tag::VirtualLoadB:
    case Tag::VirtualStoreB: return Operands::combined(x, imm, x + imm, (x + i) & 7);
    case Tag::VirtualLoadH:
    case Tag::VirtualStoreH: return Operands::combined(x, imm, x + imm, (x + i) & 6);
    case Tag::VirtualLoadW:
    case Tag::VirtualStoreW: return Operands::combined(x, imm, x + imm, (x + i) & 4);
    }
    __trap();
    return {};
}
}
