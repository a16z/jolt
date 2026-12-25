use super::F128;
use std::cell::Cell;

thread_local! {
    pub static CALLS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: This module supplies the sole definition of the ABI symbol in each test binary.
#[unsafe(no_mangle)]
extern "Rust" fn __jolt_f128_mul(a: u128, mut b: u128) -> u128 {
    CALLS.set(CALLS.get().wrapping_add(1));
    let mut a = F128::from_raw(a);
    let mut product = 0;
    while b != 0 {
        if b & 1 != 0 {
            product ^= a.to_raw();
        }
        a = a.mul_x();
        b >>= 1;
    }
    product
}
