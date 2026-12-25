#![no_main]

use jolt_algebra::bls12_381::{Fr, WideAccumulator};

#[path = "shared/wide_accumulator_fmadd.rs"]
mod target;
