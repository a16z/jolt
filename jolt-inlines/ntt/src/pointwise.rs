//! Montgomery pointwise dot products over 64-coefficient rows.

#[cfg(target_arch = "riscv64")]
use crate::OPCODE;
use crate::{reduce, DEGREE};

pub const DOT_PRODUCTS: usize = 6;
pub const DOT8_PRODUCTS: usize = 8;
#[cfg(any(feature = "host", target_arch = "riscv64"))]
pub const DOT_FUNCT7: u32 = 9;
#[cfg(any(feature = "host", target_arch = "riscv64"))]
pub const DOT8_FUNCT3: u32 = 1;

/// Add six pointwise products to a 64-coefficient Montgomery accumulator.
///
/// With canonical inputs and an odd prime `0 < p < 2^30`, computes
/// `acc[i] += sum(lhs[j][i] * rhs[j][i]) / 2^32 (mod p)`, returning canonical
/// residues. `pinv` is `p^-1 mod 2^32`. A shorter dot can pad with zero arrays.
/// Other inputs follow explicit wrapping integer arithmetic. Unaligned arrays
/// use the portable path; the inline requires doubleword-aligned paired loads.
/// Unlike `forward_ntt64`, it does not copy to aligned buffers: copying thirteen
/// arrays would cost more than the portable loop.
#[inline]
pub fn pointwise_dot64(
    acc: &mut [i32; DEGREE],
    lhs: [&[i32; DEGREE]; DOT_PRODUCTS],
    rhs: [&[i32; DEGREE]; DOT_PRODUCTS],
    p: i32,
    pinv: i32,
) {
    #[cfg(target_arch = "riscv64")]
    if (acc.as_ptr() as usize).trailing_zeros() >= 3
        && lhs
            .iter()
            .chain(&rhs)
            .all(|row| (row.as_ptr() as usize).trailing_zeros() >= 3)
    {
        let mut params = [0u64; 2 * DOT_PRODUCTS + 1];
        for (slot, row) in params.iter_mut().zip(lhs.iter().chain(&rhs)) {
            *slot = row.as_ptr() as u64;
        }
        params[2 * DOT_PRODUCTS] = u64::from(p as u32) | (u64::from(pinv as u32) << 32);
        // SAFETY: every paired access is within a live, doubleword-aligned
        // array. The inline reads operands and writes only the accumulator.
        unsafe {
            core::arch::asm!(
                ".insn r {opcode}, 0, {funct7}, x0, {acc}, {params}",
                opcode = const OPCODE,
                funct7 = const DOT_FUNCT7,
                acc = in(reg) acc.as_mut_ptr(),
                params = in(reg) params.as_ptr(),
                options(nostack),
            );
        }
        return;
    }
    portable_dot(acc, lhs, rhs, p, pinv);
}

fn portable_dot(
    acc: &mut [i32; DEGREE],
    lhs: [&[i32; DEGREE]; DOT_PRODUCTS],
    rhs: [&[i32; DEGREE]; DOT_PRODUCTS],
    p: i32,
    pinv: i32,
) {
    for (lane, coefficient) in acc.iter_mut().enumerate() {
        let sum = lhs.iter().zip(rhs).fold(0i64, |sum, (a, b)| {
            sum.wrapping_add(i64::from(a[lane]) * i64::from(b[lane]))
        });
        let correction = (sum as i32).wrapping_mul(pinv);
        let batch = (sum.wrapping_sub(i64::from(correction) * i64::from(p)) >> 32) as i32;
        *coefficient = reduce(coefficient.wrapping_add(reduce(batch, p)), p);
    }
}

/// Overwrite a 64-coefficient row with eight pointwise Montgomery products.
///
/// With canonical inputs and an odd prime `0 < p < 2^28`, sets
/// `out[i] = sum(lhs[j][i] * rhs[j][i]) / 2^32 (mod p)` as a canonical
/// residue: the sum of eight products stays below `2^31 * p`, so one signed
/// Montgomery reduction lands in `(-p, p)`. `pinv` is `p^-1 mod 2^32`. A
/// shorter dot can pad with zero rows. Other inputs follow explicit wrapping
/// integer arithmetic. Unaligned rows use the portable path.
#[inline]
pub fn pointwise_dot64x8(
    out: &mut [i32; DEGREE],
    lhs: [&[i32; DEGREE]; DOT8_PRODUCTS],
    rhs: [&[i32; DEGREE]; DOT8_PRODUCTS],
    p: i32,
    pinv: i32,
) {
    #[cfg(target_arch = "riscv64")]
    if (out.as_ptr() as usize).trailing_zeros() >= 3
        && lhs
            .iter()
            .chain(&rhs)
            .all(|row| (row.as_ptr() as usize).trailing_zeros() >= 3)
    {
        let mut params = [0u64; 2 * DOT8_PRODUCTS + 1];
        for (slot, row) in params.iter_mut().zip(lhs.iter().chain(&rhs)) {
            *slot = row.as_ptr() as u64;
        }
        params[2 * DOT8_PRODUCTS] = u64::from(p as u32) | (u64::from(pinv as u32) << 32);
        // SAFETY: every paired access is within a live, doubleword-aligned
        // row. The inline reads the operands and writes only `out`.
        unsafe {
            core::arch::asm!(
                ".insn r {opcode}, {funct3}, {funct7}, x0, {out}, {params}",
                opcode = const OPCODE,
                funct3 = const DOT8_FUNCT3,
                funct7 = const DOT_FUNCT7,
                out = in(reg) out.as_mut_ptr(),
                params = in(reg) params.as_ptr(),
                options(nostack),
            );
        }
        return;
    }
    portable_dot8(out, lhs, rhs, p, pinv);
}

/// Word-exact model of the DOT8 inline: 64-bit register arithmetic, truncated
/// to `i32` only by the final `ADDW`.
pub(crate) fn portable_dot8(
    out: &mut [i32; DEGREE],
    lhs: [&[i32; DEGREE]; DOT8_PRODUCTS],
    rhs: [&[i32; DEGREE]; DOT8_PRODUCTS],
    p: i32,
    pinv: i32,
) {
    let p = i64::from(p);
    for (lane, coefficient) in out.iter_mut().enumerate() {
        let sum = lhs.iter().zip(rhs).fold(0i64, |sum, (a, b)| {
            sum.wrapping_add(i64::from(a[lane]) * i64::from(b[lane]))
        });
        let correction = i64::from((sum as i32).wrapping_mul(pinv));
        let reduced = sum.wrapping_sub(correction.wrapping_mul(p)) >> 32;
        *coefficient = reduced.wrapping_add((reduced >> 63) & p) as i32;
    }
}
