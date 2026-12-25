//! 256-point negacyclic NTT in the CRYSTALS-Dilithium (FIPS 204) layout.

#[cfg(target_arch = "riscv64")]
use crate::{FUNCT7, OPCODE};

pub const NTT256_DEGREE: usize = 256;
#[cfg(any(feature = "host", target_arch = "riscv64"))]
pub const FORWARD_NTT256_FUNCT3: u32 = 1;
#[cfg(any(feature = "host", target_arch = "riscv64"))]
pub const INVERSE_NTT256_FUNCT3: u32 = 2;
#[cfg(feature = "host")]
pub(crate) const MODULUS_OFFSET: i64 = 4 * NTT256_DEGREE as i64;
#[cfg(feature = "host")]
pub(crate) const SCALE_OFFSET: i64 = MODULUS_OFFSET + 8;
/// The forward transform stores between its strided and blocked passes, and
/// the inverse transform between its blocked and strided passes.
#[cfg(any(feature = "host", not(target_arch = "riscv64")))]
pub(crate) const BLOCK: usize = 64;

/// Twiddles and modulus shared by [`forward_ntt256`] and [`inverse_ntt256`].
///
/// The inlines read this struct through one pointer, so its `repr(C)` field
/// offsets are part of the instruction contract: `zetas` at 0, `p`/`pinv` at
/// 1024 and the two scales at 1032, pinned by the `offset_of!` assertions
/// below.
#[repr(C, align(8))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ntt256Table {
    /// `zetas[k]` is `2^32 * zeta^brv8(k) mod p`; `zetas[0]` is unused.
    pub zetas: [i32; NTT256_DEGREE],
    pub p: i32,
    /// `p^-1 mod 2^32`.
    pub pinv: i32,
    /// `2^32 mod p`: the forward output is the plain NTT.
    pub forward_scale: i32,
    /// `2^64 / 256 mod p`: the inverse output is `2^32 * NTT^-1`, undoing the
    /// `2^-32` of a Montgomery pointwise product.
    pub inverse_scale: i32,
}

impl Ntt256Table {
    /// Table for an odd prime `p < 2^23` and a primitive 512th root of unity
    /// `zeta` mod `p`. ML-DSA uses `p = 8380417`, `zeta = 1753`.
    pub const fn new(p: u32, zeta: u32) -> Self {
        let modulus = p as u64;
        let r = (1u64 << 32) % modulus;
        let mut zetas = [0i32; NTT256_DEGREE];
        let mut k = 1;
        while k < NTT256_DEGREE {
            let exponent = (k as u8).reverse_bits() as u64;
            zetas[k] = (pow_mod(zeta as u64, exponent, modulus) * r % modulus) as i32;
            k += 1;
        }
        let mut pinv = p;
        let mut i = 0;
        while i < 5 {
            pinv = pinv.wrapping_mul(2u32.wrapping_sub(p.wrapping_mul(pinv)));
            i += 1;
        }
        let inverse_256 = pow_mod(NTT256_DEGREE as u64, modulus - 2, modulus);
        Self {
            zetas,
            p: p as i32,
            pinv: pinv as i32,
            forward_scale: r as i32,
            inverse_scale: (r * r % modulus * inverse_256 % modulus) as i32,
        }
    }
}

#[cfg(feature = "host")]
const _: () = {
    assert!(core::mem::offset_of!(Ntt256Table, p) == MODULUS_OFFSET as usize);
    assert!(core::mem::offset_of!(Ntt256Table, pinv) == MODULUS_OFFSET as usize + 4);
    assert!(core::mem::offset_of!(Ntt256Table, forward_scale) == SCALE_OFFSET as usize);
    assert!(core::mem::offset_of!(Ntt256Table, inverse_scale) == SCALE_OFFSET as usize + 4);
};

const fn pow_mod(mut base: u64, mut exponent: u64, modulus: u64) -> u64 {
    let mut result = 1;
    base %= modulus;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result * base % modulus;
        }
        base = base * base % modulus;
        exponent >>= 1;
    }
    result
}

/// In-place forward NTT: output `i` is the canonical residue of
/// `a(zeta^(2*brv8(i)+1))`, the FIPS 204 `NTT` order.
///
/// For that semantics inputs must lie in `(-p, p)` with `p < 2^23`; the eight
/// unreduced Cooley-Tukey layers then stay below `9p < 2^31`. Outside that
/// domain the result still follows the inline's wrapping 64-bit register
/// arithmetic, truncated to `i32` between passes; the inline adds no advice or
/// unchecked equation.
#[inline]
pub fn forward_ntt256(state: &mut [i32; NTT256_DEGREE], table: &Ntt256Table) {
    #[cfg(target_arch = "riscv64")]
    transform::<FORWARD_NTT256_FUNCT3>(state, table);
    #[cfg(not(target_arch = "riscv64"))]
    portable_forward(state, table);
}

/// In-place inverse of [`forward_ntt256`] scaled by `2^32`: output `i` is the
/// canonical residue of `2^32 * NTT^-1(a)[i]`.
///
/// For that semantics inputs must lie in `[0, p)` with `p < 2^23`; the eight
/// unreduced Gentleman-Sande layers then stay below `256p < 2^31`. Outside
/// that domain the result follows the same wrapping arithmetic as
/// [`forward_ntt256`].
#[inline]
pub fn inverse_ntt256(state: &mut [i32; NTT256_DEGREE], table: &Ntt256Table) {
    #[cfg(target_arch = "riscv64")]
    transform::<INVERSE_NTT256_FUNCT3>(state, table);
    #[cfg(not(target_arch = "riscv64"))]
    portable_inverse(state, table);
}

#[cfg(target_arch = "riscv64")]
#[inline]
fn transform<const FUNCT3: u32>(state: &mut [i32; NTT256_DEGREE], table: &Ntt256Table) {
    #[repr(align(8))]
    struct Aligned([i32; NTT256_DEGREE]);
    if (state.as_ptr() as usize).trailing_zeros() >= 3 {
        // SAFETY: the guard establishes state alignment; the table type is
        // 8-byte aligned.
        unsafe { transform_aligned::<FUNCT3>(state, table) };
    } else {
        let mut aligned = Aligned(*state);
        // SAFETY: the stack buffer has explicit doubleword alignment.
        unsafe { transform_aligned::<FUNCT3>(&mut aligned.0, table) };
        *state = aligned.0;
    }
}

#[cfg(target_arch = "riscv64")]
#[inline]
unsafe fn transform_aligned<const FUNCT3: u32>(
    state: &mut [i32; NTT256_DEGREE],
    table: &Ntt256Table,
) {
    // SAFETY: the caller supplies an aligned live state; the inline reads the
    // table and reads and writes only the state.
    unsafe {
        core::arch::asm!(
            ".insn r {opcode}, {funct3}, {funct7}, x0, {state}, {table}",
            opcode = const OPCODE,
            funct3 = const FUNCT3,
            funct7 = const FUNCT7,
            state = in(reg) state.as_mut_ptr(),
            table = in(reg) table as *const Ntt256Table,
            options(nostack),
        );
    }
}

/// Word-exact model of the inline: lanes are sign-extended 64-bit registers,
/// truncated to `i32` only where the inline stores between passes.
#[cfg(not(target_arch = "riscv64"))]
struct Lanes<'a> {
    table: &'a Ntt256Table,
    values: [i64; NTT256_DEGREE],
}

#[cfg(not(target_arch = "riscv64"))]
impl<'a> Lanes<'a> {
    fn new(state: &[i32; NTT256_DEGREE], table: &'a Ntt256Table) -> Self {
        Self {
            table,
            values: state.map(i64::from),
        }
    }

    fn mont(&self, a: i64, b: i32) -> i64 {
        let product = a.wrapping_mul(i64::from(b));
        let low = i64::from((product as i32).wrapping_mul(self.table.pinv));
        product.wrapping_sub(low.wrapping_mul(i64::from(self.table.p))) >> 32
    }

    fn truncate(&mut self) {
        for value in &mut self.values {
            *value = i64::from(*value as i32);
        }
    }

    fn forward_layer(&mut self, len: usize) {
        for start in (0..NTT256_DEGREE).step_by(2 * len) {
            let zeta = self.table.zetas[NTT256_DEGREE / (2 * len) + start / (2 * len)];
            for j in start..start + len {
                let t = self.mont(self.values[j + len], zeta);
                self.values[j + len] = self.values[j].wrapping_sub(t);
                self.values[j] = self.values[j].wrapping_add(t);
            }
        }
    }

    fn inverse_layer(&mut self, len: usize) {
        for start in (0..NTT256_DEGREE).step_by(2 * len) {
            let zeta = self.table.zetas[NTT256_DEGREE / len - 1 - start / (2 * len)];
            for j in start..start + len {
                let diff = self.values[j + len].wrapping_sub(self.values[j]);
                self.values[j] = self.values[j].wrapping_add(self.values[j + len]);
                self.values[j + len] = self.mont(diff, zeta);
            }
        }
    }

    fn finish(self, scale: i32, state: &mut [i32; NTT256_DEGREE]) {
        let p = i64::from(self.table.p);
        for (out, value) in state.iter_mut().zip(self.values) {
            let value = self.mont(value, scale);
            *out = value.wrapping_add((value >> 63) & p) as i32;
        }
    }
}

#[cfg(not(target_arch = "riscv64"))]
pub(crate) fn portable_forward(state: &mut [i32; NTT256_DEGREE], table: &Ntt256Table) {
    let mut lanes = Lanes::new(state, table);
    let mut len = NTT256_DEGREE / 2;
    while len != 0 {
        lanes.forward_layer(len);
        if len == BLOCK {
            lanes.truncate();
        }
        len /= 2;
    }
    lanes.finish(table.forward_scale, state);
}

#[cfg(not(target_arch = "riscv64"))]
pub(crate) fn portable_inverse(state: &mut [i32; NTT256_DEGREE], table: &Ntt256Table) {
    let mut lanes = Lanes::new(state, table);
    let mut len = 1;
    while len < NTT256_DEGREE {
        lanes.inverse_layer(len);
        if len == BLOCK / 2 {
            lanes.truncate();
        }
        len *= 2;
    }
    lanes.finish(table.inverse_scale, state);
}
