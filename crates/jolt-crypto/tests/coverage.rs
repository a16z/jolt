//! Targeted coverage tests for jolt-crypto.
//!
//! Covers gaps in GT, GLV/GLS (2D/4D), Dory vector ops, fixed-base MSM, and
//! HomomorphicCommitment for every enabled curve backend.

#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! curve_coverage_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $g2:ty, $gt:ty, $fr:ty, $glv:path) => {
        mod $mod_name {
            use super::*;
            use jolt_crypto::{HomomorphicCommitment, JoltGroup, PairingGroup};
            use jolt_field::{Field, Ring};
            use rand_chacha::ChaCha20Rng;
            use rand_core::SeedableRng;
            use $glv as glv;

            #[test]
            fn g2_sub_ref() {
                let g = <$curve>::g2_generator();
                let a = g.scalar_mul(&<$fr>::from_u64(7));
                let b = g.scalar_mul(&<$fr>::from_u64(3));
                let expected = a - b;
                assert_eq!(a - &b, expected);
            }

            #[test]
            fn g2_msm_empty() {
                let result = <$g2>::msm(&[], &([] as [$fr; 0]));
                assert!(result.is_identity());
            }

            fn gt_element() -> $gt {
                <$curve>::pairing(&<$curve>::g1_generator(), &<$curve>::g2_generator())
            }

            #[test]
            fn gt_identity_is_identity() {
                let id = <$gt as JoltGroup>::identity();
                assert!(id.is_identity());
                assert!(!gt_element().is_identity());
            }

            #[test]
            fn gt_mul_assign() {
                let e = gt_element();
                let mut acc = e;
                acc *= e;
                assert_eq!(acc, e + e);
            }

            #[test]
            fn gt_sub_assign() {
                let e = gt_element();
                let double = e + e;
                let mut x = double;
                x -= e;
                assert_eq!(x, e);
            }

            #[test]
            fn gt_add_ref() {
                let e = gt_element();
                let e2 = e.scalar_mul(&<$fr>::from_u64(2));
                let expected = e + e2;
                assert_eq!(e + &e2, expected);
            }

            #[test]
            fn gt_sub_ref() {
                let e = gt_element();
                let e2 = e.scalar_mul(&<$fr>::from_u64(2));
                let expected = e2 - e;
                assert_eq!(e2 - &e, expected);
            }

            #[test]
            fn gt_msm_empty() {
                let result = <$gt>::msm(&[], &([] as [$fr; 0]));
                assert!(result.is_identity());
            }

            #[test]
            fn glv_vector_add_scalar_mul_g1_matches_naive() {
                let mut rng = ChaCha20Rng::seed_from_u64(200);
                let n = 8;
                let generators: Vec<$g1> = (0..n).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let initial: Vec<$g1> = (0..n).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let scalar = <$fr>::random(&mut rng);

                let mut result = initial.clone();
                glv::vector_add_scalar_mul_g1(&mut result, &generators, scalar);

                for i in 0..n {
                    let expected = initial[i] + generators[i].scalar_mul(&scalar);
                    assert_eq!(result[i], expected, "mismatch at index {i}");
                }
            }

            #[test]
            fn glv_vector_scalar_mul_add_gamma_g1_matches_naive() {
                let mut rng = ChaCha20Rng::seed_from_u64(201);
                let n = 8;
                let gamma: Vec<$g1> = (0..n).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let initial: Vec<$g1> = (0..n).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let scalar = <$fr>::random(&mut rng);

                let mut result = initial.clone();
                glv::vector_scalar_mul_add_gamma_g1(&mut result, scalar, &gamma);

                for i in 0..n {
                    let expected = initial[i].scalar_mul(&scalar) + gamma[i];
                    assert_eq!(result[i], expected, "mismatch at index {i}");
                }
            }

            #[test]
            fn glv_four_scalar_mul_zero_scalar() {
                let g2 = <$curve>::g2_generator();
                let points = vec![g2, g2.double()];
                let zero = <$fr>::from_u64(0);

                let results = glv::glv_four_scalar_mul(zero, &points);
                for result in &results {
                    assert!(result.is_identity());
                }
            }

            #[test]
            fn glv_four_scalar_mul_empty() {
                let results = glv::glv_four_scalar_mul(<$fr>::from_u64(42), &[]);
                assert_eq!(results, []);
            }

            #[test]
            fn glv_fixed_base_vector_msm_g1_empty() {
                let base = <$curve>::g1_generator();
                let results = glv::fixed_base_vector_msm_g1(&base, &[]);
                assert_eq!(results, []);
            }

            #[test]
            fn glv_vector_add_scalar_mul_g2_random_scalar() {
                let mut rng = ChaCha20Rng::seed_from_u64(500);
                let g2 = <$curve>::g2_generator();
                let n = 4;
                let generators: Vec<$g2> = (0..n)
                    .map(|_| g2.scalar_mul(&<$fr>::random(&mut rng)))
                    .collect();
                let initial: Vec<$g2> = (0..n)
                    .map(|_| g2.scalar_mul(&<$fr>::random(&mut rng)))
                    .collect();
                let scalar = <$fr>::random(&mut rng);

                let mut result = initial.clone();
                glv::vector_add_scalar_mul_g2(&mut result, &generators, scalar);

                for i in 0..n {
                    let expected = initial[i] + generators[i].scalar_mul(&scalar);
                    assert_eq!(result[i], expected, "mismatch at index {i}");
                }
            }

            #[test]
            fn glv_vector_scalar_mul_add_gamma_g2_random_scalar() {
                let mut rng = ChaCha20Rng::seed_from_u64(501);
                let g2 = <$curve>::g2_generator();
                let n = 4;
                let gamma: Vec<$g2> = (0..n)
                    .map(|_| g2.scalar_mul(&<$fr>::random(&mut rng)))
                    .collect();
                let initial: Vec<$g2> = (0..n)
                    .map(|_| g2.scalar_mul(&<$fr>::random(&mut rng)))
                    .collect();
                let scalar = <$fr>::random(&mut rng);

                let mut result = initial.clone();
                glv::vector_scalar_mul_add_gamma_g2(&mut result, scalar, &gamma);

                for i in 0..n {
                    let expected = initial[i].scalar_mul(&scalar) + gamma[i];
                    assert_eq!(result[i], expected, "mismatch at index {i}");
                }
            }

            #[test]
            fn homomorphic_commitment_g1_linear_combine() {
                let mut rng = ChaCha20Rng::seed_from_u64(600);
                let c1 = <$curve>::random_g1(&mut rng);
                let c2 = <$curve>::random_g1(&mut rng);
                let scalar = <$fr>::random(&mut rng);

                let result = <$g1 as HomomorphicCommitment<$fr>>::linear_combine(&c1, &c2, &scalar);
                let expected = c1 + c2.scalar_mul(&scalar);
                assert_eq!(result, expected);
            }

            #[test]
            fn glv_four_scalar_mul_large_random_scalars() {
                let mut rng = ChaCha20Rng::seed_from_u64(700);
                let g2 = <$curve>::g2_generator();
                let points: Vec<$g2> = (0..3)
                    .map(|_| g2.scalar_mul(&<$fr>::random(&mut rng)))
                    .collect();

                for _ in 0..5 {
                    let scalar = <$fr>::random(&mut rng);
                    let results = glv::glv_four_scalar_mul(scalar, &points);
                    for (i, (result, point)) in results.iter().zip(points.iter()).enumerate() {
                        let expected = point.scalar_mul(&scalar);
                        assert_eq!(*result, expected, "large scalar mismatch at index {i}");
                    }
                }
            }

            #[test]
            fn glv_fixed_base_vector_msm_g1_large_random_scalars() {
                let mut rng = ChaCha20Rng::seed_from_u64(701);
                let base = <$curve>::random_g1(&mut rng);
                let scalars: Vec<$fr> = (0..16).map(|_| <$fr>::random(&mut rng)).collect();

                let results = glv::fixed_base_vector_msm_g1(&base, &scalars);
                for (i, (result, scalar)) in results.iter().zip(scalars.iter()).enumerate() {
                    let expected = base.scalar_mul(scalar);
                    assert_eq!(*result, expected, "large scalar MSM mismatch at index {i}");
                }
            }

            #[test]
            fn gt_scalar_mul_large_random() {
                let mut rng = ChaCha20Rng::seed_from_u64(801);
                let e = gt_element();
                let a = <$fr>::random(&mut rng);
                let b = <$fr>::random(&mut rng);

                let ab = a * b;
                let lhs = e.scalar_mul(&ab);
                let rhs = e.scalar_mul(&b).scalar_mul(&a);
                assert_eq!(lhs, rhs);
            }
        }
    };
}

#[cfg(feature = "bn254")]
use jolt_crypto::{Bn254, Bn254G1, Bn254G2, Bn254GT};
#[cfg(feature = "bn254")]
use jolt_field::Fr;
#[cfg(feature = "bn254")]
curve_coverage_tests!(
    bn254,
    Bn254,
    Bn254G1,
    Bn254G2,
    Bn254GT,
    Fr,
    jolt_crypto::ec::bn254::glv
);

#[cfg(feature = "bls12-381")]
use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT};
#[cfg(feature = "bls12-381")]
use jolt_field::Bls12381Fr;
#[cfg(feature = "bls12-381")]
curve_coverage_tests!(
    bls12_381,
    Bls12381,
    Bls12381G1,
    Bls12381G2,
    Bls12381GT,
    Bls12381Fr,
    jolt_crypto::ec::bls12_381::glv
);
