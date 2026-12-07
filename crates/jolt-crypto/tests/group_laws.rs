#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! curve_group_law_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $g2:ty, $fr:ty) => {
        mod $mod_name {
            use super::*;
            use jolt_crypto::JoltGroup;
            use jolt_field::{Field, Ring};
            use rand_chacha::ChaCha20Rng;
            use rand_core::{RngCore, SeedableRng};

            fn random_g1(rng: &mut ChaCha20Rng) -> $g1 {
                <$curve>::random_g1(rng)
            }

            // Cycles through every width class the backend MSM buckets scalars
            // by (0, 1, u8, u16, u32, u64, negated small, full width).
            fn mixed_width_scalars(rng: &mut ChaCha20Rng, len: usize) -> Vec<$fr> {
                (0..len)
                    .map(|i| match i % 9 {
                        0 => <$fr>::from_u64(0),
                        1 => <$fr>::from_u64(1),
                        2 => <$fr>::from_u64(rng.next_u64() & 0xff),
                        3 => <$fr>::from_u64(rng.next_u64() & 0xffff),
                        4 => <$fr>::from_u64(rng.next_u64() & 0xffff_ffff),
                        5 => <$fr>::from_u64(rng.next_u64()),
                        6 => -<$fr>::from_u64(rng.next_u64() & 0xff),
                        7 => -<$fr>::from_u64(rng.next_u64()),
                        _ => <$fr>::random(rng),
                    })
                    .collect()
            }

            #[test]
            fn g1_inverse() {
                let mut rng = ChaCha20Rng::seed_from_u64(1);
                let a = random_g1(&mut rng);
                assert_eq!(a + (-a), <$g1>::identity());
                assert!(<$g1>::identity().is_identity());
            }

            #[test]
            fn g1_double_equals_add_self() {
                let mut rng = ChaCha20Rng::seed_from_u64(3);
                let a = random_g1(&mut rng);
                assert_eq!(a.double(), a + a);
            }

            #[test]
            fn g1_msm_matches_naive_across_sizes() {
                let mut rng = ChaCha20Rng::seed_from_u64(70);
                // Covers empty, singleton, small, and above the parallel threshold (1024).
                for len in [0usize, 1, 2, 7, 32, 1025] {
                    let bases: Vec<$g1> = (0..len).map(|_| random_g1(&mut rng)).collect();
                    let scalars = mixed_width_scalars(&mut rng, len);
                    let msm_result = <$g1>::msm(&bases, &scalars);
                    let naive = bases
                        .iter()
                        .zip(&scalars)
                        .fold(<$g1>::identity(), |acc, (b, s)| acc + b.scalar_mul(s));
                    assert_eq!(msm_result, naive, "G1 MSM mismatch at len {len}");
                }
            }

            #[test]
            fn g2_msm_matches_naive_across_sizes() {
                let mut rng = ChaCha20Rng::seed_from_u64(71);
                let g = <$curve>::g2_generator();
                let mut acc_pt = g;
                let max_len = 1025;
                let all_bases: Vec<$g2> = (0..max_len)
                    .map(|_| {
                        let p = acc_pt;
                        acc_pt += g;
                        p
                    })
                    .collect();
                let all_scalars = mixed_width_scalars(&mut rng, max_len);
                for len in [0usize, 1, 2, 7, 32, 1025] {
                    let bases = &all_bases[..len];
                    let scalars = &all_scalars[..len];
                    let msm_result = <$g2>::msm(bases, scalars);
                    let naive = bases
                        .iter()
                        .zip(scalars)
                        .fold(<$g2>::identity(), |acc, (b, s)| acc + b.scalar_mul(s));
                    assert_eq!(msm_result, naive, "G2 MSM mismatch at len {len}");
                }
            }

            #[test]
            fn g1_sub_and_sub_assign() {
                let mut rng = ChaCha20Rng::seed_from_u64(8);
                let a = random_g1(&mut rng);
                let b = random_g1(&mut rng);

                let diff = a - b;
                assert_eq!(diff + b, a);

                let mut c = a;
                c -= b;
                assert_eq!(c, diff);
            }

            #[test]
            fn g1_add_assign() {
                let mut rng = ChaCha20Rng::seed_from_u64(9);
                let a = random_g1(&mut rng);
                let b = random_g1(&mut rng);

                let mut c = a;
                c += b;
                assert_eq!(c, a + b);
            }

            #[test]
            fn g1_add_ref() {
                let mut rng = ChaCha20Rng::seed_from_u64(12);
                let a = random_g1(&mut rng);
                let b = random_g1(&mut rng);
                let expected = a + b;
                assert_eq!(a + &b, expected);
            }

            #[test]
            fn g1_sub_ref() {
                let mut rng = ChaCha20Rng::seed_from_u64(13);
                let a = random_g1(&mut rng);
                let b = random_g1(&mut rng);
                let expected = a - b;
                assert_eq!(a - &b, expected);
            }

            #[test]
            fn g1_default_is_identity() {
                assert_eq!(<$g1>::default(), <$g1>::identity());
            }

            #[test]
            #[should_panic(expected = "msm: bases/scalars length mismatch")]
            fn g1_msm_length_mismatch_panics() {
                let mut rng = ChaCha20Rng::seed_from_u64(15);
                let g = random_g1(&mut rng);
                let s = <$fr>::random(&mut rng);
                let _ = <$g1>::msm(&[g, g], &[s]);
            }

            #[test]
            #[should_panic(expected = "msm: bases/scalars length mismatch")]
            fn g2_msm_length_mismatch_panics() {
                let mut rng = ChaCha20Rng::seed_from_u64(16);
                let g = <$curve>::g2_generator();
                let s = <$fr>::random(&mut rng);
                let _ = <$g2>::msm(&[g], &[s, s]);
            }

            #[test]
            fn g1_and_g2_scalar_mul_edge_scalars() {
                let g1 = <$curve>::g1_generator();
                let g2 = <$curve>::g2_generator();
                let zero = <$fr>::from_u64(0);
                let one = <$fr>::from_u64(1);
                let neg_one = -one;

                assert!(g1.scalar_mul(&zero).is_identity());
                assert!(g2.scalar_mul(&zero).is_identity());
                assert_eq!(g1.scalar_mul(&one), g1);
                assert_eq!(g2.scalar_mul(&one), g2);
                assert_eq!(g1.scalar_mul(&neg_one), -g1);
                assert_eq!(g2.scalar_mul(&neg_one), -g2);
            }
        }
    };
}

#[cfg(feature = "bn254")]
use jolt_crypto::{Bn254, Bn254G1, Bn254G2};
#[cfg(feature = "bn254")]
use jolt_field::Fr;
#[cfg(feature = "bn254")]
curve_group_law_tests!(bn254, Bn254, Bn254G1, Bn254G2, Fr);

#[cfg(feature = "bls12-381")]
use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2};
#[cfg(feature = "bls12-381")]
use jolt_field::Bls12381Fr;
#[cfg(feature = "bls12-381")]
curve_group_law_tests!(bls12_381, Bls12381, Bls12381G1, Bls12381G2, Bls12381Fr);

#[cfg(feature = "bls12-381")]
mod bls12_381_glv_differential {
    use ark_bls12_381::{Fr as ArkFr, G1Projective, G2Projective};
    use jolt_crypto::ec::bls12_381::glv;
    use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, JoltGroup};
    use jolt_field::{Bls12381Fr, Field, Ring};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    fn edge_and_random_scalars(rng: &mut ChaCha20Rng) -> Vec<Bls12381Fr> {
        let mut scalars = vec![
            Bls12381Fr::from_u64(0),
            Bls12381Fr::from_u64(1),
            -Bls12381Fr::from_u64(1),
        ];
        let mut power = Bls12381Fr::from_u64(1);
        for _ in 0..255 {
            scalars.push(power);
            power = power + power;
        }
        scalars.extend((0..32).map(|_| Bls12381Fr::random(rng)));
        scalars
    }

    #[test]
    fn scalar_mul_and_glv_wrappers_match_ark_mul() {
        let mut rng = ChaCha20Rng::seed_from_u64(3810);
        let scalars = edge_and_random_scalars(&mut rng);
        let g1 = Bls12381::random_g1(&mut rng);
        let g2 = Bls12381::g2_generator().scalar_mul(&Bls12381Fr::random(&mut rng));
        let g1_ark: G1Projective = g1.into_inner();
        let g2_ark: G2Projective = g2.into_inner();

        let fixed_g1 = glv::fixed_base_vector_msm_g1(&g1, &scalars);
        assert_eq!(fixed_g1.len(), scalars.len());

        for (idx, (scalar, fixed_res)) in scalars.iter().zip(&fixed_g1).enumerate() {
            let ark_s = ArkFr::from(*scalar);
            let expected_g1 = Bls12381G1::from(g1_ark * ark_s);
            let expected_g2 = Bls12381G2::from(g2_ark * ark_s);

            assert_eq!(
                g1.scalar_mul(scalar),
                expected_g1,
                "G1 scalar_mul mismatch at scalar index {idx}"
            );
            assert_eq!(
                *fixed_res, expected_g1,
                "G1 fixed_base_vector_msm_g1 mismatch at scalar index {idx}"
            );
            assert_eq!(
                g2.scalar_mul(scalar),
                expected_g2,
                "G2 scalar_mul mismatch at scalar index {idx}"
            );
            assert_eq!(
                glv::glv_four_scalar_mul(*scalar, &[g2]),
                vec![expected_g2],
                "G2 glv_four_scalar_mul mismatch at scalar index {idx}"
            );
        }
    }
}
