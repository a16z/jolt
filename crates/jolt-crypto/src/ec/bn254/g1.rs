use ark_bn254::{Fr as ArkFr, G1Affine, G1Projective};
use jolt_field::Fr;

use crate::ec::ark_wrapper::{ark_scalar_mul, impl_jolt_group_wrapper};

impl_jolt_group_wrapper!(
    Bn254G1,
    G1Projective,
    G1Affine,
    ArkFr,
    Fr,
    check_on_curve = false,
    ark_serialize = false,
    scalar_mul = ark_scalar_mul,
    "BN254 G1 group element (projective coordinates)."
);
