//! Binary fields for Jolt matching Akita's binary-field commitment (LaBinius).
//!
//! Raw words and canonical bytes are polynomial coefficients; integer ring
//! maps retain only parity. Challenges require a full field-width squeeze for
//! uniform sampling, in particular 24 bytes for `F192`.
//!
//! `F8`, `F64`, `F128`, and `F192` implement the field spine. `From<F8>`
//! embeds into `F64` and `F128` by sending x to the smallest raw root of
//! x^8 + x^4 + x^3 + x + 1; the `F192` embedding lifts through `F64`.
//!
//! `F64`, `F128`, and `F192` defer reduction through `WithAccumulator`:
//! products accumulate by XOR in fixed-width polynomial state with no term
//! limit. `F192` folds the extension modulus before accumulating and reduces
//! its three base-field coefficients only when the accumulator is finalized.

mod accumulator;
mod embed;
mod f128;
mod f192;
mod f64;
mod f8;
mod scalar;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
))]
mod kernels;
#[cfg(any(
    test,
    not(any(
        all(target_arch = "aarch64", target_feature = "aes"),
        all(target_arch = "x86_64", target_feature = "pclmulqdq")
    ))
))]
mod portable;

#[cfg(all(target_arch = "aarch64", target_feature = "aes"))]
#[path = "arch/aarch64.rs"]
mod arch;
#[cfg(all(target_arch = "x86_64", target_feature = "pclmulqdq"))]
#[path = "arch/x86_64.rs"]
mod arch;

#[cfg(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
))]
use kernels as arithmetic;
#[cfg(not(any(
    all(target_arch = "aarch64", target_feature = "aes"),
    all(target_arch = "x86_64", target_feature = "pclmulqdq")
)))]
use portable as arithmetic;

pub use f128::F128;
pub use f192::F192;
pub use f64::F64;
pub use f8::F8;

use crate::{CanonicalEncoding, Field};

/// Inverts in `GF(2^n)` as `value^(2^n - 2)` by Itoh-Tsujii.
///
/// With `b_k = value^(2^k - 1)`, `b_(j + k) = b_j^(2^k) * b_k`. Walking the
/// bits of `n - 1` from the top builds `b_(n - 1)` in about `2 log2(n)`
/// multiplications and `n - 2` squarings; one more squaring gives `2^n - 2`.
fn inverse<F: Field + CanonicalEncoding>(value: F) -> Option<F> {
    if value.is_zero() {
        return None;
    }
    let target = F::MODULUS_BITS - 2;
    // `result` is `b_k`, starting from `b_1 = value`.
    let mut result = value;
    let mut k = 1;
    for bit in (0..target.ilog2()).rev() {
        let mut shifted = result;
        for _ in 0..k {
            shifted = shifted.square();
        }
        result = shifted * result;
        k *= 2;
        if (target >> bit) & 1 == 1 {
            result = result.square() * value;
            k += 1;
        }
    }
    debug_assert_eq!(k, target);
    Some(result.square())
}

#[cfg(test)]
mod tests;
