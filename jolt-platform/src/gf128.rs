//! Field arithmetic modulo `x^128 + x^7 + x^2 + x + 1` for guest computations.
//!
//! A guest may call the RV64 arithmetic functions only on a zkVM configuration
//! that implements these instructions. Each encoded register names the low word
//! of a nonzero even register pair. The instruction reads every operand before
//! writing the reduced result, allowing the destination to alias a source.
//!
//! | Function | Instruction | funct7 | funct3 | Opcode | `rd` | `rs1` | `rs2` | Instruction memory access |
//! | --- | --- | --- | --- | --- | --- | --- | --- | --- |
//! | `mul` | `FMUL128` | `0x60` | `0` | `0x0b` | `a0` | `a0` | `a2` | None |
//! | `square` | `FMUL128` | `0x60` | `0` | `0x0b` | `a0` | `a0` | `a0` | None |
//! | `mul_add`, `dot` | `FMACC128` | `0x60` | `1` | `0x0b` | `a0` | `a2` | `a4` | None |
//! | `horner` | `FHORNER128` | `0x60` | `2` | `0x0b` | `a0` | `a2` | `a4` | None |
//!
//! `FMACC128` and `FHORNER128` also read the accumulator in `rd`.
//! The `dot` wrapper reads its input slices with ordinary loads and issues one
//! `FMACC128` per element pair.

#[cfg(target_arch = "riscv64")]
use core::arch::asm;

/// A field element in two low-word-first `u64`s for use with RV64 register pairs.
/// Bit `i` is the coefficient of `x^i`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Gf128([u64; 2]);

impl Gf128 {
    /// Packs a polynomial's coefficient bits into the two field words.
    pub const fn from_raw(value: u128) -> Self {
        Self([value as u64, (value >> 64) as u64])
    }

    /// Returns the coefficient bits as a `u128` for storage or interchange.
    pub const fn to_raw(self) -> u128 {
        (self.0[0] as u128) | ((self.0[1] as u128) << 64)
    }
}

/// Computes a reduced field product with one `FMUL128` instruction.
#[cfg(target_arch = "riscv64")]
pub fn mul(left: Gf128, right: Gf128) -> Gf128 {
    let [mut low, mut high] = left.0;
    // SAFETY: a0/a1 and a2/a3 are nonzero even pairs. The instruction reads
    // both pairs before writing the declared a0/a1 output and accesses no memory.
    unsafe {
        asm!(
            ".insn r 0x0b, 0, 0x60, a0, a0, a2",
            inout("a0") low,
            inout("a1") high,
            in("a2") right.0[0],
            in("a3") right.0[1],
            options(pure, nomem, nostack),
        );
    }
    Gf128([low, high])
}

/// Squares a field element with one `FMUL128` instruction and one source pair.
#[cfg(target_arch = "riscv64")]
pub fn square(value: Gf128) -> Gf128 {
    let [mut low, mut high] = value.0;
    // SAFETY: a0/a1 is a nonzero even pair. The instruction reads both operands
    // before writing the same pair and accesses no memory.
    unsafe {
        asm!(
            ".insn r 0x0b, 0, 0x60, a0, a0, a0",
            inout("a0") low,
            inout("a1") high,
            options(pure, nomem, nostack),
        );
    }
    Gf128([low, high])
}

/// Accumulates `left * right` in one `FMACC128` instruction.
#[cfg(target_arch = "riscv64")]
pub fn mul_add(accumulator: Gf128, left: Gf128, right: Gf128) -> Gf128 {
    let [mut low, mut high] = accumulator.0;
    // SAFETY: a0/a1, a2/a3 and a4/a5 are distinct nonzero even pairs. The
    // instruction reads all three, writes only a0/a1 and accesses no memory.
    unsafe {
        asm!(
            ".insn r 0x0b, 1, 0x60, a0, a2, a4",
            inout("a0") low,
            inout("a1") high,
            in("a2") left.0[0],
            in("a3") left.0[1],
            in("a4") right.0[0],
            in("a5") right.0[1],
            options(pure, nomem, nostack),
        );
    }
    Gf128([low, high])
}

/// Accumulates field products over the shared prefix of two coefficient slices.
/// Uses `FMACC128` to reduce and add each product to the result in one step.
#[cfg(all(target_arch = "riscv64", target_endian = "little"))]
pub fn dot(left: &[u128], right: &[u128]) -> Gf128 {
    let len = left.len().min(right.len());
    let blocks = len / 4;
    let mut result = Gf128::from_raw(0);
    if blocks != 0 {
        let [low, high] = &mut result.0;
        // SAFETY: The slices cover at least 4 * blocks aligned u128s each.
        // Their memory may overlap because the loop only reads it. a0/a1 is
        // the accumulator, and a2/a3 and a4/a5 are clobbered as source pairs.
        // All three pairs are nonzero and even.
        unsafe {
            asm!(
                "2:",
                "ld a2,  0({left})",
                "ld a3,  8({left})",
                "ld a4,  0({right})",
                "ld a5,  8({right})",
                ".insn r 0x0b, 1, 0x60, a0, a2, a4",
                "ld a2, 16({left})",
                "ld a3, 24({left})",
                "ld a4, 16({right})",
                "ld a5, 24({right})",
                ".insn r 0x0b, 1, 0x60, a0, a2, a4",
                "ld a2, 32({left})",
                "ld a3, 40({left})",
                "ld a4, 32({right})",
                "ld a5, 40({right})",
                ".insn r 0x0b, 1, 0x60, a0, a2, a4",
                "ld a2, 48({left})",
                "ld a3, 56({left})",
                "ld a4, 48({right})",
                "ld a5, 56({right})",
                ".insn r 0x0b, 1, 0x60, a0, a2, a4",
                "addi {left}, {left}, 64",
                "addi {right}, {right}, 64",
                "addi {blocks}, {blocks}, -1",
                "bnez {blocks}, 2b",
                left = inout(reg) left.as_ptr() => _,
                right = inout(reg) right.as_ptr() => _,
                blocks = inout(reg) blocks => _,
                inout("a0") *low,
                inout("a1") *high,
                out("a2") _,
                out("a3") _,
                out("a4") _,
                out("a5") _,
                options(readonly, nostack),
            );
        }
    }
    let tail = blocks * 4;
    for (&a, &b) in left[tail..len].iter().zip(&right[tail..len]) {
        result = mul_add(result, Gf128::from_raw(a), Gf128::from_raw(b));
    }
    result
}

/// Evaluates one polynomial step `accumulator * factor + addend` with `FHORNER128`.
#[cfg(target_arch = "riscv64")]
pub fn horner(accumulator: Gf128, factor: Gf128, addend: Gf128) -> Gf128 {
    let [mut low, mut high] = accumulator.0;
    // SAFETY: a0/a1, a2/a3 and a4/a5 are distinct nonzero even pairs. The
    // instruction reads all three, writes only a0/a1 and accesses no memory.
    unsafe {
        asm!(
            ".insn r 0x0b, 2, 0x60, a0, a2, a4",
            inout("a0") low,
            inout("a1") high,
            in("a2") factor.0[0],
            in("a3") factor.0[1],
            in("a4") addend.0[0],
            in("a5") addend.0[1],
            options(pure, nomem, nostack),
        );
    }
    Gf128([low, high])
}
