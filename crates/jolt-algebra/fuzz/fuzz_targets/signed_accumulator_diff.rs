#![no_main]

use jolt_algebra::{Fr, FrSignedProductAccumulator, FrSmallScalarAccumulator};

#[path = "shared/signed_accumulator_diff.rs"]
mod target;
