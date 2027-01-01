// Also compiled into `crates/jolt-cuda/tests/gpu/fields.rs`, where
// `super::field` is `edges.rs` alone: import nothing else from it, and
// nothing from jolt-metal.
use jolt_field::PseudoMersenne;

use super::field::modulus;

/// `⌊((k + 1) · 2^128 − 1) / d⌋`, the largest `m` with `m · d` below
/// `(k + 1) · 2^128`.
fn window(k: u128, d: u128) -> u128 {
    let (q, r) = (u128::MAX / d, u128::MAX % d);
    (k + 1) * q + ((k + 1) * r + k) / d
}

/// Pairs whose product reaches the rare fold-2 branches.
///
/// With `a = 2^127` and `b = 2m`, the product is `m · 2^128`, so the first
/// fold gives `C·m`. Taking `m = window(k, C)` puts `C·m` in
/// `[(k + 1) 2^128 − C, (k + 1) 2^128)`: for `k = 0` that is `[p, 2^128)`
/// (canonicalize), and for `k ≥ 1` it is `t2 = k` with
/// `t ≥ 2^128 − C·k` (overflow).
pub fn mul_windows<F: PseudoMersenne>() -> Vec<(u128, u128)> {
    let p = modulus::<F>();
    [0, 1, 2, 3]
        .into_iter()
        .map(|k| 2 * window(k, F::OFFSET))
        .filter(|&b| b < p)
        .flat_map(|b| [(1 << 127, b), (b, 1 << 127)])
        .collect()
}

/// Scalar products that reach the rare fold-2 branches of `mul_u64`:
/// `a = window(k, s)` puts `a · s` in `[(k + 1) 2^128 − s, (k + 1) 2^128)`,
/// which is inside the branch's window when `s ≤ C · max(k, 1)`.
pub fn mul_u64_windows<F: PseudoMersenne>() -> Vec<(u128, u64)> {
    let p = modulus::<F>();
    let c = u64::try_from(F::OFFSET).unwrap();
    [(0, 1), (0, 3), (0, c), (1, c), (2, 2 * c), (7, 5 * c)]
        .into_iter()
        .map(|(k, s)| (window(k, u128::from(s)), s))
        .filter(|&(a, _)| a < p)
        .collect()
}
