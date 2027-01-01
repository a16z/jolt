#![no_main]

use jolt_algebra::bls12_381::Fr;

const MODULUS_HEX: &[u8] = b"73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001";

#[path = "shared/from_bytes.rs"]
mod target;
