#![no_main]

use jolt_algebra::bls12_381::{Fr, FrSignedProductAccumulator, FrSmallScalarAccumulator};

#[path = "shared/signed_accumulator_diff.rs"]
mod target;
