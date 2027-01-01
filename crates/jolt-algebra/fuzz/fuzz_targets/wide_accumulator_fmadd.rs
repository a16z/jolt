#![no_main]

use jolt_algebra::{Fr, WideAccumulator};

#[path = "shared/wide_accumulator_fmadd.rs"]
mod target;
