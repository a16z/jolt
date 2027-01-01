use jolt_inlines_sdk::host::{
    ExpandedInstructionSequence, ExpansionError, InlineBuilderExt, InlineExpansionBuilder,
    InlineOp, InlineOperands, InlineRegister, NoAdvice, SourceKind as Kind,
};

use crate::pointwise::{DOT8_FUNCT3, DOT8_PRODUCTS, DOT_FUNCT7, DOT_PRODUCTS};
use crate::{DEGREE, OPCODE};

pub struct PointwiseDot64;
pub struct PointwiseDot64x8;

/// How the reduced dot product meets the existing row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Output {
    /// `acc = reduce(acc + reduce(dot))`, for `pointwise_dot64`.
    Accumulate,
    /// `out = dot + p * (dot < 0)`, for `pointwise_dot64x8`.
    Overwrite,
}

struct DotBuilder {
    asm: InlineExpansionBuilder,
    operands: InlineOperands,
    output: Output,
    sums: [InlineRegister; DEGREE / 2],
    /// `lhs` row pointers followed by `rhs` row pointers.
    pointers: Vec<InlineRegister>,
    primes: [InlineRegister; 2],
    scratch: [InlineRegister; 6],
}

impl DotBuilder {
    /// Allocation order (sums, pointers, primes, scratch) fixes the register
    /// numbering; the DOT6 and DOT8 rows of
    /// `jolt-inlines/fixtures/fixtures/registered_inline_expand_parity_hashes.jsonl`
    /// pin it.
    fn new(
        mut asm: InlineExpansionBuilder,
        operands: InlineOperands,
        products: usize,
        output: Output,
    ) -> Result<Self, ExpansionError> {
        let sums = asm.allocate_inline_array::<{ DEGREE / 2 }>()?;
        let pointers = (0..2 * products)
            .map(|_| asm.allocate_for_inline())
            .collect::<Result<Vec<_>, _>>()?;
        let primes = asm.allocate_inline_array::<2>()?;
        let scratch = asm.allocate_inline_array::<6>()?;
        Ok(Self {
            asm,
            operands,
            output,
            sums,
            pointers,
            primes,
            scratch,
        })
    }

    fn build(mut self) -> Result<ExpandedInstructionSequence, ExpansionError> {
        let products = self.pointers.len() / 2;
        let [p, pinv] = self.primes.map(|r| *r);
        let [a_lo, a_hi, b_lo, b_hi, temp, mask] = self.scratch.map(|r| *r);
        for (index, pointer) in self.pointers.iter().enumerate() {
            self.asm
                .emit_ld(Kind::LD, **pointer, self.operands.rs2, index as i64 * 8);
        }
        self.asm
            .emit_ld(Kind::LD, p, self.operands.rs2, (2 * products) as i64 * 8);
        self.asm.emit_i(Kind::SRAI, pinv, p, 32);
        self.asm.emit_i(Kind::ADDIW, p, p, 0);
        for block in (0..DEGREE).step_by(self.sums.len()) {
            for product in 0..products {
                for lane in (0..self.sums.len()).step_by(2) {
                    let offset = (block + lane) as i64 * 4;
                    self.asm
                        .emit_ld(Kind::LD, a_lo, *self.pointers[product], offset);
                    self.asm.emit_i(Kind::SRAI, a_hi, a_lo, 32);
                    self.asm.emit_i(Kind::ADDIW, a_lo, a_lo, 0);
                    self.asm
                        .emit_ld(Kind::LD, b_lo, *self.pointers[products + product], offset);
                    self.asm.emit_i(Kind::SRAI, b_hi, b_lo, 32);
                    self.asm.emit_i(Kind::ADDIW, b_lo, b_lo, 0);
                    for (sum, a, b) in [
                        (*self.sums[lane], a_lo, b_lo),
                        (*self.sums[lane + 1], a_hi, b_hi),
                    ] {
                        if product == 0 {
                            self.asm.emit_r(Kind::MUL, sum, a, b);
                        } else {
                            self.asm.emit_r(Kind::MUL, temp, a, b);
                            self.asm.emit_r(Kind::ADD, sum, sum, temp);
                        }
                    }
                }
            }
            for lane in (0..self.sums.len()).step_by(2) {
                let lo = *self.sums[lane];
                let hi = *self.sums[lane + 1];
                let offset = (block + lane) as i64 * 4;
                for sum in [lo, hi] {
                    self.asm.emit_r(Kind::MULW, temp, sum, pinv);
                    self.asm.emit_r(Kind::MUL, temp, temp, p);
                    self.asm.emit_r(Kind::SUB, sum, sum, temp);
                    self.asm.emit_i(Kind::SRAI, sum, sum, 32);
                    match self.output {
                        Output::Accumulate => reduce(&mut self.asm, sum, p, temp, mask),
                        Output::Overwrite => {
                            self.asm.emit_i(Kind::SRAI, mask, sum, 63);
                            self.asm.emit_r(Kind::AND, mask, mask, p);
                            self.asm.emit_r(Kind::ADDW, sum, sum, mask);
                        }
                    }
                }
                if self.output == Output::Accumulate {
                    self.asm.emit_ld(Kind::LD, a_lo, self.operands.rs1, offset);
                    self.asm.emit_i(Kind::SRAI, a_hi, a_lo, 32);
                    self.asm.emit_i(Kind::ADDIW, a_lo, a_lo, 0);
                    self.asm.emit_r(Kind::ADDW, lo, lo, a_lo);
                    self.asm.emit_r(Kind::ADDW, hi, hi, a_hi);
                    reduce(&mut self.asm, lo, p, temp, mask);
                    reduce(&mut self.asm, hi, p, temp, mask);
                }
                self.asm.store_paired_u32(self.operands.rs1, offset, lo, hi);
            }
        }
        self.asm.release_many(self.sums);
        for pointer in self.pointers {
            self.asm.release(pointer);
        }
        self.asm.release_many(self.primes);
        self.asm.release_many(self.scratch);
        self.asm.finalize()
    }
}

impl InlineOp for PointwiseDot64 {
    type Advice = NoAdvice;
    const OPCODE: u32 = OPCODE;
    const FUNCT3: u32 = 0;
    const FUNCT7: u32 = DOT_FUNCT7;
    const NAME: &'static str = "NTT64_I32_POINTWISE_DOT6";

    fn build_sequence(
        asm: InlineExpansionBuilder,
        operands: InlineOperands,
    ) -> Result<ExpandedInstructionSequence, ExpansionError> {
        DotBuilder::new(asm, operands, DOT_PRODUCTS, Output::Accumulate)?.build()
    }
}

impl InlineOp for PointwiseDot64x8 {
    type Advice = NoAdvice;
    const OPCODE: u32 = OPCODE;
    const FUNCT3: u32 = DOT8_FUNCT3;
    const FUNCT7: u32 = DOT_FUNCT7;
    const NAME: &'static str = "NTT64_I32_POINTWISE_DOT8";

    fn build_sequence(
        asm: InlineExpansionBuilder,
        operands: InlineOperands,
    ) -> Result<ExpandedInstructionSequence, ExpansionError> {
        DotBuilder::new(asm, operands, DOT8_PRODUCTS, Output::Overwrite)?.build()
    }
}

fn reduce(asm: &mut InlineExpansionBuilder, value: u8, p: u8, diff: u8, mask: u8) {
    asm.emit_r(Kind::SUB, diff, value, p);
    asm.emit_i(Kind::SRAI, mask, diff, 63);
    asm.emit_r(Kind::AND, mask, mask, p);
    asm.emit_r(Kind::ADD, diff, diff, mask);
    asm.emit_i(Kind::SRAI, mask, diff, 63);
    asm.emit_r(Kind::AND, mask, mask, p);
    asm.emit_r(Kind::ADDW, value, diff, mask);
}
