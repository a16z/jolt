//! Field inputs shared by the conformance suites: the field types under test,
//! boundary values, and fixed-seed random elements.

use std::fmt::Debug;

use jolt_field::{CanonicalEncoding, PseudoMersenne};
use jolt_metal::MetalField;

use super::support::SplitMix64;

#[path = "edges.rs"]
mod edges;
pub use edges::{edges, modulus};

/// The field types under test, with the CPU operations the harness needs.
pub trait TestField: MetalField + PseudoMersenne + CanonicalEncoding + Debug {}
impl<F: MetalField + PseudoMersenne + CanonicalEncoding + Debug> TestField for F {}

pub fn element<F: TestField>(value: u128) -> F {
    F::from_u128_checked(value).unwrap()
}

pub fn random_elements<F: TestField>(words: &mut SplitMix64, len: usize) -> Vec<u128> {
    let p = modulus::<F>();
    let mask = u128::MAX >> (128 - F::MODULUS_BITS);
    let mut values = Vec::with_capacity(len);
    while values.len() < len {
        let v =
            (u128::from(words.next().unwrap()) | u128::from(words.next().unwrap()) << 64) & mask;
        if v < p {
            values.push(v);
        }
    }
    values
}
