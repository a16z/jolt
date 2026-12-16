// Also compiled into `crates/jolt-cuda/tests/gpu/fields.rs`, so this file
// uses nothing from jolt-metal or its other test support.
use jolt_field::PseudoMersenne;

pub fn modulus<F: PseudoMersenne>() -> u128 {
    (u128::MAX >> (128 - F::MODULUS_BITS)) - F::OFFSET + 1
}

/// Canonical values at every boundary the arithmetic treats specially:
/// small values, `C` and its neighbours, word and limb boundaries, the
/// top of the field, and every value whose 32-bit words are each one of
/// `0`, `1`, `2^31`, `2^32 − 1`.
pub fn edges<F: PseudoMersenne>() -> Vec<u128> {
    let p = modulus::<F>();
    let c = F::OFFSET;
    let mut values = vec![
        0,
        1,
        2,
        3,
        c - 1,
        c,
        c + 1,
        (1 << 32) - 1,
        1 << 32,
        (1 << 63) - 1,
        1 << 63,
        (1 << 64) - 1,
        1 << 64,
        (1 << 96) - 1,
        1 << 96,
        (1 << 127) - 1,
        1 << 127,
        p / 2,
        p / 2 + 1,
        p - c,
        p - 2,
        p - 1,
    ];
    let words = [0u128, 1, 1 << 31, (1 << 32) - 1];
    for pattern in 0..256u32 {
        let value = (0..4).fold(0u128, |value, i| {
            value | words[((pattern >> (2 * i)) & 3) as usize] << (32 * i)
        });
        values.push(value);
    }
    values.retain(|&v| v < p);
    values.sort_unstable();
    values.dedup();
    values
}
