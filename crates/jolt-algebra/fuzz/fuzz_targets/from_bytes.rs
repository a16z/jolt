#![no_main]

use jolt_algebra::Fr;

const MODULUS_HEX: &[u8] = b"30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001";

#[path = "shared/from_bytes.rs"]
mod target;
