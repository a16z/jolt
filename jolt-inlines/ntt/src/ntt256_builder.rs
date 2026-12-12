//! Expansion of the 256-point NTT inlines.
//!
//! 256 coefficients exceed the 80 inline registers, so each transform runs as
//! two passes over 64-coefficient register sets. The two outer layers (half
//! lengths 128 and 64) couple coefficients `k + 64m`; they run on four strided
//! sets `{16g + k + 64m}`. The six inner layers stay within the four blocks of
//! 64 consecutive coefficients. Values are stored as `i32` between passes.

use jolt_inlines_sdk::host::{
    ExpandedInstructionSequence, ExpansionError, InlineBuilderExt, InlineExpansionBuilder,
    InlineOp, InlineOperands, InlineRegister, NoAdvice, SourceKind as Kind,
};

use crate::ntt256::{
    BLOCK, FORWARD_NTT256_FUNCT3, INVERSE_NTT256_FUNCT3, MODULUS_OFFSET, NTT256_DEGREE,
    SCALE_OFFSET,
};
use crate::{FUNCT7, OPCODE};

pub struct ForwardNtt256;
pub struct InverseNtt256;

const GROUPS: usize = NTT256_DEGREE / BLOCK;
const STRIDE_RUN: usize = BLOCK / GROUPS;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Forward,
    Inverse,
}

#[derive(Clone, Copy)]
struct Scratch {
    p: u8,
    pinv: u8,
    scale: u8,
    product: u8,
    low: u8,
    mont: u8,
    zeta_lo: u8,
    zeta_hi: u8,
    diff: u8,
}

struct Ntt256Builder {
    asm: InlineExpansionBuilder,
    operands: InlineOperands,
    direction: Direction,
    values: [InlineRegister; BLOCK],
    scratch: [InlineRegister; 9],
    regs: Scratch,
    /// Index of the zeta pair currently held in the two zeta registers.
    zeta_pair: Option<usize>,
}

impl Ntt256Builder {
    fn new(
        mut asm: InlineExpansionBuilder,
        operands: InlineOperands,
        direction: Direction,
    ) -> Result<Self, ExpansionError> {
        let values = asm.allocate_inline_array::<BLOCK>()?;
        let scratch = asm.allocate_inline_array::<9>()?;
        let [p, pinv, scale, product, low, mont, zeta_lo, zeta_hi, diff] = scratch.map(|r| *r);
        Ok(Self {
            regs: Scratch {
                p,
                pinv,
                scale,
                product,
                low,
                mont,
                zeta_lo,
                zeta_hi,
                diff,
            },
            asm,
            operands,
            direction,
            values,
            scratch,
            zeta_pair: None,
        })
    }

    fn build(mut self) -> Result<ExpandedInstructionSequence, ExpansionError> {
        let Scratch { p, pinv, scale, .. } = self.regs;
        let table = self.operands.rs2;
        self.asm.emit_ld(Kind::LD, p, table, MODULUS_OFFSET);
        self.asm.emit_i(Kind::SRAI, pinv, p, 32);
        self.asm.emit_i(Kind::ADDIW, p, p, 0);
        self.asm.emit_ld(Kind::LD, scale, table, SCALE_OFFSET);
        match self.direction {
            Direction::Forward => {
                self.asm.emit_i(Kind::ADDIW, scale, scale, 0);
                for group in 0..GROUPS {
                    self.strided_pass(group, false);
                }
                for block in 0..GROUPS {
                    self.blocked_pass(block, true);
                }
            }
            Direction::Inverse => {
                self.asm.emit_i(Kind::SRAI, scale, scale, 32);
                for block in 0..GROUPS {
                    self.blocked_pass(block, false);
                }
                for group in 0..GROUPS {
                    self.strided_pass(group, true);
                }
            }
        }
        self.asm.release_many(self.values);
        self.asm.release_many(self.scratch);
        self.asm.finalize()
    }

    /// Slot `16m + k` holds coefficient `64m + 16 * group + k`.
    fn strided_pass(&mut self, group: usize, finish: bool) {
        let coefficient =
            |slot: usize| (slot / STRIDE_RUN) * BLOCK + group * STRIDE_RUN + slot % STRIDE_RUN;
        self.load(coefficient);
        let slot = |m: usize, k: usize| m * STRIDE_RUN + k;
        // (top run, bottom run, zeta index) per layer, in execution order.
        let layers: [[(usize, usize, usize); 2]; 2] = match self.direction {
            Direction::Forward => [[(0, 2, 1), (1, 3, 1)], [(0, 1, 2), (2, 3, 3)]],
            Direction::Inverse => [[(0, 1, 3), (2, 3, 2)], [(0, 2, 1), (1, 3, 1)]],
        };
        for pairs in layers {
            for (top, bottom, zeta_index) in pairs {
                for k in 0..STRIDE_RUN {
                    self.butterfly(slot(top, k), slot(bottom, k), zeta_index);
                }
            }
        }
        if finish {
            self.finish();
        }
        self.store(coefficient);
    }

    /// Slot `s` holds coefficient `64 * block + s`.
    fn blocked_pass(&mut self, block: usize, finish: bool) {
        let coefficient = |slot: usize| block * BLOCK + slot;
        self.load(coefficient);
        let lens: [usize; 6] = match self.direction {
            Direction::Forward => [32, 16, 8, 4, 2, 1],
            Direction::Inverse => [1, 2, 4, 8, 16, 32],
        };
        for len in lens {
            for start in (0..BLOCK).step_by(2 * len) {
                let group = (block * BLOCK + start) / (2 * len);
                let zeta_index = match self.direction {
                    Direction::Forward => NTT256_DEGREE / (2 * len) + group,
                    Direction::Inverse => NTT256_DEGREE / len - 1 - group,
                };
                for j in start..start + len {
                    self.butterfly(j, j + len, zeta_index);
                }
            }
        }
        if finish {
            self.finish();
        }
        self.store(coefficient);
    }

    fn load(&mut self, coefficient: impl Fn(usize) -> usize) {
        for slot in (0..BLOCK).step_by(2) {
            let lo = *self.values[slot];
            let hi = *self.values[slot + 1];
            let offset = coefficient(slot) as i64 * 4;
            self.asm.emit_ld(Kind::LD, lo, self.operands.rs1, offset);
            self.asm.emit_i(Kind::SRAI, hi, lo, 32);
            self.asm.emit_i(Kind::ADDIW, lo, lo, 0);
        }
    }

    fn store(&mut self, coefficient: impl Fn(usize) -> usize) {
        for slot in (0..BLOCK).step_by(2) {
            let offset = coefficient(slot) as i64 * 4;
            self.asm.store_paired_u32(
                self.operands.rs1,
                offset,
                *self.values[slot],
                *self.values[slot + 1],
            );
        }
    }

    /// Returns the register holding `zetas[index]`, loading its aligned pair
    /// with one doubleword access when it is not already resident.
    fn zeta(&mut self, index: usize) -> u8 {
        let Scratch {
            zeta_lo, zeta_hi, ..
        } = self.regs;
        if self.zeta_pair != Some(index / 2) {
            let offset = (index & !1) as i64 * 4;
            self.asm
                .emit_ld(Kind::LD, zeta_hi, self.operands.rs2, offset);
            self.asm.emit_i(Kind::ADDIW, zeta_lo, zeta_hi, 0);
            self.asm.emit_i(Kind::SRAI, zeta_hi, zeta_hi, 32);
            self.zeta_pair = Some(index / 2);
        }
        if index.is_multiple_of(2) {
            zeta_lo
        } else {
            zeta_hi
        }
    }

    fn butterfly(&mut self, top: usize, bottom: usize, zeta_index: usize) {
        let zeta = self.zeta(zeta_index);
        let diff = self.regs.diff;
        let a = *self.values[top];
        let b = *self.values[bottom];
        match self.direction {
            Direction::Forward => {
                self.mont_mul(diff, b, zeta);
                self.asm.emit_r(Kind::SUB, b, a, diff);
                self.asm.emit_r(Kind::ADD, a, a, diff);
            }
            Direction::Inverse => {
                self.asm.emit_r(Kind::SUB, diff, b, a);
                self.asm.emit_r(Kind::ADD, a, a, b);
                self.mont_mul(b, diff, zeta);
            }
        }
    }

    fn finish(&mut self) {
        let Scratch {
            p,
            scale,
            diff: mask,
            ..
        } = self.regs;
        for slot in 0..BLOCK {
            let value = *self.values[slot];
            self.mont_mul(value, value, scale);
            self.asm.emit_i(Kind::SRAI, mask, value, 63);
            self.asm.emit_r(Kind::AND, mask, mask, p);
            self.asm.emit_r(Kind::ADDW, value, value, mask);
        }
    }

    fn mont_mul(&mut self, out: u8, a: u8, b: u8) {
        let Scratch {
            p,
            pinv,
            product,
            low,
            mont,
            ..
        } = self.regs;
        self.asm.emit_r(Kind::MUL, product, a, b);
        self.asm.emit_r(Kind::MULW, low, product, pinv);
        self.asm.emit_r(Kind::MUL, mont, low, p);
        self.asm.emit_r(Kind::SUB, product, product, mont);
        self.asm.emit_i(Kind::SRAI, out, product, 32);
    }
}

impl InlineOp for ForwardNtt256 {
    type Advice = NoAdvice;
    const OPCODE: u32 = OPCODE;
    const FUNCT3: u32 = FORWARD_NTT256_FUNCT3;
    const FUNCT7: u32 = FUNCT7;
    const NAME: &'static str = "NTT256_I32_FORWARD";

    fn build_sequence(
        asm: InlineExpansionBuilder,
        operands: InlineOperands,
    ) -> Result<ExpandedInstructionSequence, ExpansionError> {
        Ntt256Builder::new(asm, operands, Direction::Forward)?.build()
    }
}

impl InlineOp for InverseNtt256 {
    type Advice = NoAdvice;
    const OPCODE: u32 = OPCODE;
    const FUNCT3: u32 = INVERSE_NTT256_FUNCT3;
    const FUNCT7: u32 = FUNCT7;
    const NAME: &'static str = "NTT256_I32_INVERSE";

    fn build_sequence(
        asm: InlineExpansionBuilder,
        operands: InlineOperands,
    ) -> Result<ExpandedInstructionSequence, ExpansionError> {
        Ntt256Builder::new(asm, operands, Direction::Inverse)?.build()
    }
}
