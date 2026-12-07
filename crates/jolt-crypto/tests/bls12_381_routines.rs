#![cfg_attr(
    feature = "parallel",
    expect(
        clippy::unwrap_used,
        reason = "the test builds a fixed-size thread pool"
    )
)]

use ark_bls12_381::{Fr, G1Affine, G1Projective, G2Projective};
use ark_ec::short_weierstrass::{Projective, SWCurveConfig};
use ark_ec::{AdditiveGroup, AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{Field, PrimeField, UniformRand};
use jolt_crypto::ec::bls12_381::{batch_addition::*, glv::*};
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
        -Fr::ONE,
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
    let random = G1Projective::rand(&mut rng);
    let doubled = G1Projective::generator().double();
    let fixed_bases = [random, doubled, G1Projective::ZERO];
    // The last two pairs reach the doubling and cancellation branches of the update addition.
    let bases = [random, doubled, G1Projective::ZERO, doubled, doubled];
    let gamma = [
        G1Projective::ZERO,
        G1Projective::rand(&mut rng),
        G1Projective::rand(&mut rng),
        doubled.into_affine().into(),
        -doubled,
    ];

    for base in fixed_bases {
        let affine = base.into_affine();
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
        fixed_base_vector_msm_g1(&random, &[]),
        [] as [G1Projective; 0]
    );

    let affines = bases.map(CurveGroup::into_affine);
    for scalar in scalars {
        let expected =
            std::array::from_fn(|i| affines[i].mul_bigint(scalar.into_bigint()) + gamma[i]);
        let mut result = gamma;
        assert_eq!(
            vector_add_scalar_mul_g1_online(&mut result, &bases, scalar),
            Ok(())
        );
        assert_eq!(result, expected);
        let mut result = bases;
        assert_eq!(
            vector_scalar_mul_add_gamma_g1_online(&mut result, scalar, &gamma),
            Ok(())
        );
        assert_eq!(result, expected);
    }
}

// 1,025 points on 16 threads span full Rayon chunks and a one-point final chunk.
#[test]
fn g1_updates_cross_parallel_chunks() {
    let len = if cfg!(feature = "parallel") { 1025 } else { 64 };
    let mut point = G1Projective::generator();
    let bases: Vec<_> = (0..len)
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
            assert_eq!(
                vector_add_scalar_mul_g1_online(&mut result, &bases, scalar),
                Ok(())
            );
            assert_eq!(result, expected);
            let mut result = bases.clone();
            assert_eq!(
                vector_scalar_mul_add_gamma_g1_online(&mut result, scalar, &gamma),
                Ok(())
            );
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
        assert_eq!(
            vector_add_scalar_mul_g2_online(&mut result, &bases, scalar),
            Ok(())
        );
        assert_eq!(result, expected);
        let mut result = bases;
        assert_eq!(
            vector_scalar_mul_add_gamma_g2_online(&mut result, scalar, &gamma),
            Ok(())
        );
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

    let expected: Vec<G1Projective> = sets
        .iter()
        .map(|set| set.iter().map(|&i| bases[i]).sum())
        .collect();
    let expected_affine: Vec<G1Affine> = G1Projective::normalize_batch(&expected);
    assert_eq!(batch_g1_additions_multi(&bases, &sets), Ok(expected));
    assert_eq!(
        batch_g1_additions_multi_affine(&affines, &sets),
        Ok(expected_affine.clone())
    );
    for (set, expected) in sets.iter().zip(expected_affine) {
        assert_eq!(batch_g1_additions(&affines, set), Ok(expected));
    }
    assert_eq!(batch_g1_additions_multi_affine(&affines, &[]), Ok(vec![]));
    assert_eq!(batch_g1_additions_multi(&bases, &[]), Ok(vec![]));
}

fn coordinates<P: SWCurveConfig>(points: &[Projective<P>]) -> Vec<[P::BaseField; 3]> {
    points.iter().map(|p| [p.x, p.y, p.z]).collect()
}

#[test]
fn vector_updates_reject_length_mismatch_without_writing() {
    let mut rng = ChaCha20Rng::seed_from_u64(384);
    let random = Fr::rand(&mut rng);
    // Unnormalized points make an in-place rewrite visible in the coordinates.
    let g1: Vec<_> = (0..4)
        .map(|_| G1Projective::rand(&mut rng).double())
        .collect();
    let g2: Vec<_> = (0..4)
        .map(|_| G2Projective::rand(&mut rng).double())
        .collect();
    for (addends, scalar) in [2, 4]
        .into_iter()
        .flat_map(|addends| [random, Fr::ONE, Fr::ZERO].map(|scalar| (addends, scalar)))
    {
        let mismatch = Err(Bls12381RoutineError::LengthMismatch {
            expected: 3,
            actual: addends,
        });

        let mut v = g1[..3].to_vec();
        assert_eq!(
            vector_add_scalar_mul_g1_online(&mut v, &g1[..addends], scalar),
            mismatch
        );
        assert_eq!(coordinates(&v), coordinates(&g1[..3]));
        assert_eq!(
            vector_scalar_mul_add_gamma_g1_online(&mut v, scalar, &g1[..addends]),
            mismatch
        );
        assert_eq!(coordinates(&v), coordinates(&g1[..3]));

        let mut v = g2[..3].to_vec();
        assert_eq!(
            vector_add_scalar_mul_g2_online(&mut v, &g2[..addends], scalar),
            mismatch
        );
        assert_eq!(coordinates(&v), coordinates(&g2[..3]));
        assert_eq!(
            vector_scalar_mul_add_gamma_g2_online(&mut v, scalar, &g2[..addends]),
            mismatch
        );
        assert_eq!(coordinates(&v), coordinates(&g2[..3]));
    }
}

#[test]
fn batch_additions_reject_out_of_bounds_indices() {
    let mut rng = ChaCha20Rng::seed_from_u64(385);
    let bases: Vec<_> = (0..3).map(|_| G1Projective::rand(&mut rng)).collect();
    let affines = G1Projective::normalize_batch(&bases);
    for len in [0, 3] {
        let out_of_bounds = |index| Bls12381RoutineError::IndexOutOfBounds {
            index,
            bases_len: len,
        };
        let (bases, affines) = (&bases[..len], &affines[..len]);
        assert_eq!(batch_g1_additions(affines, &[len]), Err(out_of_bounds(len)));
        assert_eq!(
            batch_g1_additions(affines, &[len + 1, len]),
            Err(out_of_bounds(len + 1))
        );
        let mut cases = vec![
            (vec![vec![len]], len),
            (vec![vec![], vec![len]], len),
            (vec![vec![len + 1], vec![len]], len + 1),
        ];
        if len > 0 {
            assert_eq!(
                batch_g1_additions(affines, &[0, len]),
                Err(out_of_bounds(len))
            );
            cases.push((vec![vec![0], vec![len]], len));
            cases.push((vec![vec![0], vec![len + 1, len]], len + 1));
        }
        for (sets, index) in &cases {
            let error = out_of_bounds(*index);
            assert_eq!(batch_g1_additions_multi(bases, sets), Err(error));
            assert_eq!(batch_g1_additions_multi_affine(affines, sets), Err(error));
        }
    }
}
