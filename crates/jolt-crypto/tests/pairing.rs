#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! curve_pairing_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $g2:ty, $gt:ty, $fr:ty) => {
        mod $mod_name {
            use super::*;
            use jolt_crypto::{JoltGroup, PairingGroup};
            use jolt_field::{Field, Ring};
            use rand_chacha::ChaCha20Rng;
            use rand_core::SeedableRng;

            #[test]
            fn pairing_bilinearity() {
                let mut rng = ChaCha20Rng::seed_from_u64(42);
                let a = <$fr>::random(&mut rng);
                let b = <$fr>::random(&mut rng);

                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();

                let ab = a * b;

                let lhs = <$curve>::pairing(&g1.scalar_mul(&a), &g2.scalar_mul(&b));
                let rhs1 = <$curve>::pairing(&g1.scalar_mul(&ab), &g2);
                let rhs2 = <$curve>::pairing(&g1, &g2.scalar_mul(&ab));
                let rhs3 = <$curve>::pairing(&g1, &g2).scalar_mul(&ab);

                assert_eq!(lhs, rhs1, "e(aG, bH) != e(abG, H)");
                assert_eq!(lhs, rhs2, "e(aG, bH) != e(G, abH)");
                assert_eq!(lhs, rhs3, "e(aG, bH) != e(G, H)^(ab)");
            }

            #[test]
            fn pairing_non_degeneracy() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);
                assert!(!e.is_identity(), "e(G1, G2) must not be identity in GT");
            }

            #[test]
            fn pairing_with_identity_gives_gt_identity() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();

                assert_eq!(
                    <$curve>::pairing(&g1, &<$g2>::identity()),
                    <$gt>::identity(),
                    "e(G, O) should be identity in GT"
                );
                assert_eq!(
                    <$curve>::pairing(&<$g1>::identity(), &g2),
                    <$gt>::identity(),
                    "e(O, H) should be identity in GT"
                );
            }

            #[test]
            fn multi_pairing_matches_sum_of_individual() {
                let mut rng = ChaCha20Rng::seed_from_u64(99);
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();

                let a = <$fr>::random(&mut rng);
                let b = <$fr>::random(&mut rng);
                let c = <$fr>::random(&mut rng);
                let d = <$fr>::random(&mut rng);

                let g1a = g1.scalar_mul(&a);
                let g1b = g1.scalar_mul(&b);
                let g2c = g2.scalar_mul(&c);
                let g2d = g2.scalar_mul(&d);
                assert_ne!(g2c, g2d);

                let multi = <$curve>::multi_pairing(&[g1a, g1b], &[g2c, g2d]);
                let sum = <$curve>::pairing(&g1a, &g2c) + <$curve>::pairing(&g1b, &g2d);

                assert_eq!(
                    multi, sum,
                    "multi_pairing should equal sum of individual pairings"
                );
            }

            #[test]
            fn generators_are_not_identity() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                assert!(!g1.is_identity());
                assert!(!g2.is_identity());
            }

            #[test]
            fn gt_add_identity() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);
                let id = <$gt>::identity();

                assert_eq!(e + id, e, "e + identity should be e");
                assert_eq!(id + e, e, "identity + e should be e");
            }

            #[test]
            fn gt_add_assign() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);

                let mut acc = <$gt>::identity();
                acc += e;
                assert_eq!(acc, e);
                acc += e;
                assert_eq!(acc, e + e);
            }

            #[test]
            fn gt_sub_is_inverse_of_add() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);

                assert_eq!(e - e, <$gt>::identity());
                assert_eq!((e + e) - e, e);
            }

            #[test]
            fn gt_neg_is_additive_inverse() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);

                assert_eq!(e + (-e), <$gt>::identity());
            }

            #[test]
            fn gt_double_equals_add_self() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);

                assert_eq!(e.double(), e + e);
            }

            #[test]
            fn gt_mul_convenience_matches_add() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);

                assert_eq!(e * e, e + e);
            }

            #[test]
            fn gt_scalar_mul_zero_is_identity() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);
                let zero = <$fr>::from_u64(0);

                assert!(e.scalar_mul(&zero).is_identity());
            }

            #[test]
            fn gt_scalar_mul_one_is_noop() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let e = <$curve>::pairing(&g1, &g2);
                let one = <$fr>::from_u64(1);

                assert_eq!(e.scalar_mul(&one), e);
            }

            #[test]
            fn gt_msm_matches_naive() {
                let mut rng = ChaCha20Rng::seed_from_u64(55);
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();

                let s1 = <$fr>::random(&mut rng);
                let s2 = <$fr>::random(&mut rng);

                let e1 = <$curve>::pairing(&g1.scalar_mul(&s1), &g2);
                let e2 = <$curve>::pairing(&g1.scalar_mul(&s2), &g2);

                let ms1 = <$fr>::random(&mut rng);
                let ms2 = <$fr>::random(&mut rng);

                let msm_result = <$gt>::msm(&[e1, e2], &[ms1, ms2]);
                let naive = e1.scalar_mul(&ms1) + e2.scalar_mul(&ms2);
                assert_eq!(msm_result, naive);
            }

            #[test]
            fn gt_default_is_identity() {
                assert_eq!(<$gt>::default(), <$gt>::identity());
            }

            #[test]
            #[should_panic(expected = "msm: bases/scalars length mismatch")]
            fn gt_msm_length_mismatch_panics() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let gt = <$curve>::pairing(&g1, &g2);
                let s = <$fr>::from_u64(3);
                let _ = <$gt>::msm(&[gt, gt], &[s]);
            }
        }
    };
}

#[cfg(feature = "bn254")]
use jolt_crypto::{Bn254, Bn254G1, Bn254G2, Bn254GT};
#[cfg(feature = "bn254")]
use jolt_field::Fr;
#[cfg(feature = "bn254")]
curve_pairing_tests!(bn254, Bn254, Bn254G1, Bn254G2, Bn254GT, Fr);

#[cfg(feature = "bls12-381")]
use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT};
#[cfg(feature = "bls12-381")]
use jolt_field::Bls12381Fr;
#[cfg(feature = "bls12-381")]
curve_pairing_tests!(bls12_381, Bls12381, Bls12381G1, Bls12381G2, Bls12381GT, Bls12381Fr);
