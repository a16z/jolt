#![no_main]

use std::sync::OnceLock;

use ark_bls12_381::{Fr, G1Projective, G2Projective};
use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup};
use ark_ff::{PrimeField, UniformRand};
use jolt_crypto::ec::bls12_381::glv::{g1::fixed_base_vector_msm_g1, glv_four_scalar_mul_online};
use libfuzzer_sys::fuzz_target;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;

fn bases() -> &'static (G1Projective, [G2Projective; 4]) {
    static BASES: OnceLock<(G1Projective, [G2Projective; 4])> = OnceLock::new();
    BASES.get_or_init(|| {
        let mut rng = ChaCha20Rng::seed_from_u64(381);
        (
            G1Projective::rand(&mut rng),
            [
                G2Projective::rand(&mut rng),
                G2Projective::rand(&mut rng),
                G2Projective::rand(&mut rng),
                G2Projective::ZERO,
            ],
        )
    })
}

fuzz_target!(|data: &[u8]| {
    const SCALAR_BYTES: usize = 32;
    const MAX_SCALARS: usize = 65;

    let scalars: Vec<_> = data
        .chunks_exact(SCALAR_BYTES)
        .take(MAX_SCALARS)
        .map(Fr::from_le_bytes_mod_order)
        .collect();
    let Some(&first) = scalars.first() else {
        return;
    };
    let (base, points) = bases();
    let affine = base.into_affine();
    let expected: Vec<_> = scalars
        .iter()
        .map(|scalar| affine.mul_bigint(scalar.into_bigint()))
        .collect();
    assert_eq!(fixed_base_vector_msm_g1(base, &scalars), expected);
    assert_eq!(
        glv_four_scalar_mul_online(first, points),
        points.map(|point| point * first)
    );
});
