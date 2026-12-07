#![no_main]

use jolt_algebra::bls12_381::{Fr, FrSignedProductAccumulator, FrSmallScalarAccumulator};

// BLS12-381 uses six-limb folding small-scalar buckets for any term width.
const BOUND_SMALL_SCALARS: bool = false;

#[path = "shared/signed_accumulator_diff.rs"]
mod target;
