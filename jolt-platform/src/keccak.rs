//! RV64 Keccak instructions for sponge hashing and Merkle tree compression.
//!
//! A guest may call the RV64 functions only on a zkVM configuration that
//! implements these instructions. All four encode `rd`, `rs1` and `rs2` as
//! `x0` and take pointers from the implicit registers below. Buffers contain
//! little-endian `u64` words and require eight-byte alignment. State lanes use
//! `x + 5*y` order. Each instruction reads all input words before writing any output.
//!
//! | Function | funct7 | funct3 | Opcode | Implicit operand registers and memory access |
//! | --- | --- | --- | --- | --- |
//! | `keccakf` | `0x61` | `0` | `0x0b` | `a0`: read and write 25 state words |
//! | `keccakf_xor` | `0x61` | `1` | `0x0b` | `a0`: read and write 25 state words, `a1`: read 17 block words |
//! | `sha3_256_64` | `0x61` | `2` | `0x0b` | `a0` and `a1`: read four words each, `a2`: write four digest words |
//! | `keccak256_64` | `0x61` | `3` | `0x0b` | `a0` and `a1`: read four words each, `a2`: write four digest words |

#[cfg(target_arch = "riscv64")]
use core::arch::asm;

pub mod hash;

/// Permutes a Keccak state in place for callers that manage absorption separately.
#[cfg(target_arch = "riscv64")]
#[inline]
pub fn keccakf(state: &mut [u64; 25]) {
    // SAFETY: a0 points to 25 aligned words with exclusive access. The
    // instruction reads and writes this same array without changing registers.
    unsafe {
        asm!(".word 0xc200000b", in("a0") state.as_mut_ptr(), options(nostack));
    }
}

/// XORs a 136-byte rate block into the state and permutes the state in one call.
#[cfg(target_arch = "riscv64")]
#[inline]
pub fn keccakf_xor(state: &mut [u64; 25], message: &[u64; 17]) {
    // SAFETY: a0 points to 25 aligned state words and a1 to 17 aligned input
    // words. The mutable state borrow is exclusive and the instruction writes
    // only the state. Neither pointer register changes.
    unsafe {
        asm!(
            ".word 0xc200100b",
            in("a0") state.as_mut_ptr(),
            in("a1") message.as_ptr(),
            options(nostack),
        );
    }
}

/// Hashes `left || right` in one SHA3-256 instruction for a pair of 32-byte nodes.
#[cfg(target_arch = "riscv64")]
#[inline]
pub fn sha3_256_64(left: &[u64; 4], right: &[u64; 4], output: &mut [u64; 4]) {
    // SAFETY: a0, a1 and a2 each point to four aligned words. The read-only
    // inputs may overlap, and the exclusive output is disjoint from both.
    // The instruction writes only the output words and leaves registers intact.
    unsafe {
        asm!(
            ".word 0xc200200b",
            in("a0") left.as_ptr(),
            in("a1") right.as_ptr(),
            in("a2") output.as_mut_ptr(),
            options(nostack),
        );
    }
}

/// Hashes `left || right` in one Keccak-256 instruction for a pair of 32-byte nodes.
#[cfg(target_arch = "riscv64")]
#[inline]
pub fn keccak256_64(left: &[u64; 4], right: &[u64; 4], output: &mut [u64; 4]) {
    // SAFETY: a0, a1 and a2 each point to four aligned words. The read-only
    // inputs may overlap, and the exclusive output is disjoint from both.
    // The instruction writes only the output words and leaves registers intact.
    unsafe {
        asm!(
            ".word 0xc200300b",
            in("a0") left.as_ptr(),
            in("a1") right.as_ptr(),
            in("a2") output.as_mut_ptr(),
            options(nostack),
        );
    }
}
