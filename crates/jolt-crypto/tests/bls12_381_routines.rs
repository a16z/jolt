use ark_bls12_381::{Fr, G1Affine, G1Projective, G2Projective};
use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{Field, PrimeField, UniformRand};
use jolt_crypto::ec::bls12_381::{
    batch_addition::{
        batch_g1_additions, batch_g1_additions_multi, batch_g1_additions_multi_affine,
    },
    glv::{
        g1::fixed_base_vector_msm_g1, glv_four_scalar_mul_online, vector_add_scalar_mul_g1_online,
        vector_add_scalar_mul_g2_online, vector_scalar_mul_add_gamma_g1_online,
        vector_scalar_mul_add_gamma_g2_online,
    },
};
use jolt_crypto::Bls12381G1;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
#[cfg(feature = "parallel")]
use rayon::ThreadPoolBuilder;

fn scalars(rng: &mut ChaCha20Rng) -> Vec<Fr> {
    let mut power = Fr::ONE;
    let powers = (0..255).map(|_| {
        let scalar = power;
        let _ = power.double_in_place();
        scalar
    });
    [
        Fr::ZERO,
        Fr::ONE,
        -Fr::ONE,
        Fr::from(2_u64),
        Fr::from(3_u64),
        Fr::from(7_u64),
        Fr::from(17_u64),
    ]
    .into_iter()
    .chain(powers)
    .chain((0..32).map(|_| Fr::rand(rng)))
    .collect()
}

#[test]
fn g1_routines_match_arkworks() {
    let mut rng = ChaCha20Rng::seed_from_u64(381);
    let scalars = scalars(&mut rng);
    let bases = [
        G1Projective::rand(&mut rng),
        G1Projective::generator().double(),
        G1Projective::ZERO,
        G1Projective::generator().double(),
        G1Projective::generator().double(),
    ];
    let gamma = [
        G1Projective::ZERO,
        G1Projective::rand(&mut rng),
        G1Projective::rand(&mut rng),
        G1Projective::generator().double().into_affine().into(),
        -G1Projective::generator().double(),
    ];

    let affines = bases.map(CurveGroup::into_affine);
    for (base, affine) in bases.into_iter().zip(affines) {
        let products: Vec<_> = scalars
            .iter()
            .map(|scalar| affine.mul_bigint(scalar.into_bigint()))
            .collect();
        assert_eq!(fixed_base_vector_msm_g1(&base, &scalars), products);
        assert_eq!(
            fixed_base_vector_msm_g1(&base, &scalars[..5]),
            products[..5]
        );
        let repeated = Fr::from(17_u64);
        let product = affine.mul_bigint(repeated.into_bigint());
        assert_eq!(
            fixed_base_vector_msm_g1(&base, &[repeated; 64]),
            [product; 64]
        );
        for len in [63, 64, 65] {
            let scalars = &scalars[scalars.len() - len..];
            assert_eq!(
                fixed_base_vector_msm_g1(&base, scalars),
                products[products.len() - len..]
            );
        }
    }
    assert_eq!(
        fixed_base_vector_msm_g1(&bases[0], &[]),
        [] as [G1Projective; 0]
    );

    for scalar in scalars {
        let expected =
            std::array::from_fn(|i| affines[i].mul_bigint(scalar.into_bigint()) + gamma[i]);
        let mut result = gamma;
        vector_add_scalar_mul_g1_online(&mut result, &bases, scalar);
        assert_eq!(result, expected);
        let mut result = bases;
        vector_scalar_mul_add_gamma_g1_online(&mut result, scalar, &gamma);
        assert_eq!(result, expected);
    }
}

// 1,025 points on 16 threads span full Rayon chunks and a one-point final chunk.
#[test]
#[cfg_attr(
    feature = "parallel",
    expect(
        clippy::unwrap_used,
        reason = "the test builds a fixed-size thread pool"
    )
)]
fn g1_updates_cross_parallel_chunks() {
    let mut point = G1Projective::generator();
    let bases: Vec<_> = (0..1025)
        .map(|i| {
            point += G1Projective::generator();
            if i % 17 == 0 {
                G1Projective::ZERO
            } else {
                point
            }
        })
        .collect();
    let gamma: Vec<_> = bases.iter().rev().copied().collect();
    let affines = G1Projective::normalize_batch(&bases);
    let radix = Fr::from(0xd201_0000_0001_0000_u64);
    let long_chain = Fr::from(0x7777_7777_7777_7777_7777_7777_7777_7777_u128);
    let dense_single = Fr::from(0x5555_5555_5555_5555_5555_5555_5555_5555_u128);
    let scalars = [
        Fr::ONE,
        Fr::from(3_u64),
        Fr::from(7_u64),
        Fr::from(17_u64),
        long_chain,
        dense_single,
        radix.square() * Fr::from(7_u64),
        radix.square() * Fr::from(17_u64),
        radix.square() * dense_single,
        radix.square() + Fr::ONE,
        (radix.square() + Fr::ONE) * dense_single,
        radix.square() * Fr::from(3_u64) - Fr::ONE,
        -Fr::ONE,
    ];
    let check_updates = || {
        for scalar in scalars {
            let expected: Vec<_> = affines
                .iter()
                .zip(&gamma)
                .map(|(point, addend)| point.mul_bigint(scalar.into_bigint()) + addend)
                .collect();
            let mut result = gamma.clone();
            vector_add_scalar_mul_g1_online(&mut result, &bases, scalar);
            assert_eq!(result, expected);
            let mut result = bases.clone();
            vector_scalar_mul_add_gamma_g1_online(&mut result, scalar, &gamma);
            assert_eq!(result, expected);
        }
    };
    #[cfg(feature = "parallel")]
    ThreadPoolBuilder::new()
        .num_threads(16)
        .build()
        .unwrap()
        .install(check_updates);
    #[cfg(not(feature = "parallel"))]
    check_updates();
}

#[test]
fn g2_routines_match_arkworks() {
    let mut rng = ChaCha20Rng::seed_from_u64(382);
    let scalars = scalars(&mut rng);
    let bases = [
        G2Projective::rand(&mut rng),
        G2Projective::generator().double(),
        G2Projective::ZERO,
    ];
    let gamma = [
        G2Projective::ZERO,
        G2Projective::rand(&mut rng),
        G2Projective::rand(&mut rng),
    ];

    let radix = Fr::from(0xd201_0000_0001_0000_u64);
    let cubed = radix.square() * radix;
    let radix_cases = [
        radix,
        radix.square(),
        cubed,
        radix * Fr::from(17_u64),
        radix + Fr::ONE,
        radix.double() + Fr::ONE,
        radix + cubed,
    ];
    for scalar in scalars.into_iter().chain(radix_cases) {
        let products = bases.map(|base| base * scalar);
        assert_eq!(glv_four_scalar_mul_online(scalar, &bases), products);
        let expected = std::array::from_fn(|i| products[i] + gamma[i]);
        let mut result = gamma;
        vector_add_scalar_mul_g2_online(&mut result, &bases, scalar);
        assert_eq!(result, expected);
        let mut result = bases;
        vector_scalar_mul_add_gamma_g2_online(&mut result, scalar, &gamma);
        assert_eq!(result, expected);
    }
}

#[test]
fn affine_reductions_match_sequential_sums() {
    let mut rng = ChaCha20Rng::seed_from_u64(383);
    let p = G1Projective::rand(&mut rng);
    let q = G1Projective::rand(&mut rng);
    let mut bases = vec![p, -p, G1Projective::ZERO, q, -q];
    bases.extend((0..29).map(|_| G1Projective::rand(&mut rng)));
    let affines = G1Projective::normalize_batch(&bases);
    let sets = vec![
        vec![],
        vec![0],
        vec![0, 0],
        vec![0, 1],
        [0, 2, 3].into_iter().cycle().take(2051).collect(),
        vec![2, 3],
        vec![3, 2],
        vec![0, 1, 2, 3, 4],
        vec![0, 3, 0, 3],
        (5..34).collect(),
        [0, 1, 0, 0, 2, 3, 4, 3, 5]
            .into_iter()
            .cycle()
            .take(8195)
            .collect(),
    ];

    let wrapped: Vec<_> = bases.iter().copied().map(Bls12381G1::from).collect();
    let expected: Vec<G1Projective> = sets
        .iter()
        .map(|set| set.iter().map(|&i| bases[i]).sum())
        .collect();
    let expected_wrapped: Vec<Bls12381G1> =
        expected.iter().copied().map(Bls12381G1::from).collect();
    assert_eq!(batch_g1_additions_multi(&wrapped, &sets), expected_wrapped);
    let expected: Vec<G1Affine> = G1Projective::normalize_batch(&expected);
    assert_eq!(batch_g1_additions_multi_affine(&affines, &sets), expected);
    for (set, expected) in sets.iter().zip(expected) {
        assert_eq!(batch_g1_additions(&affines, set), expected);
    }
    assert_eq!(
        batch_g1_additions_multi_affine(&affines, &[]),
        [] as [G1Affine; 0]
    );
    assert_eq!(
        batch_g1_additions_multi(&wrapped, &[]),
        [] as [Bls12381G1; 0]
    );
}
