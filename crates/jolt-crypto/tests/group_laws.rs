#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! curve_group_law_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $g2:ty, $fr:ty) => {
        mod $mod_name {
            use super::*;
            use ark_ec::{AffineRepr, CurveGroup};
            use ark_ff::{One, Zero};
            use jolt_crypto::JoltGroup;
            use jolt_field::{CanonicalBytes, Field, Ring};
            use rand_chacha::ChaCha20Rng;
            use rand_core::{RngCore, SeedableRng};

            fn g1_affine_form(p: $g1) -> $g1 {
                <$g1>::from(p.into_inner().into_affine().into_group())
            }

            fn g2_affine_form(p: $g2) -> $g2 {
                <$g2>::from(p.into_inner().into_affine().into_group())
            }

            fn g2_bases(rng: &mut ChaCha20Rng, len: usize) -> Vec<$g2> {
                let g = <$curve>::g2_generator();
                let mut acc = g.scalar_mul(&<$fr>::random(rng));
                (0..len)
                    .map(|_| {
                        acc += g;
                        acc
                    })
                    .collect()
            }

            fn unit_signs(rng: &mut ChaCha20Rng, len: usize) -> Vec<i8> {
                (0..len).map(|_| (rng.next_u32() % 3) as i8 - 1).collect()
            }

            fn sign_scalars(signs: &[i8]) -> Vec<$fr> {
                let one = <$fr>::from_u64(1);
                signs
                    .iter()
                    .map(|&s| match s {
                        1 => one,
                        -1 => -one,
                        _ => <$fr>::from_u64(0),
                    })
                    .collect()
            }

            fn signed_sum<G: JoltGroup>(bases: &[G], signs: &[i8]) -> G {
                bases
                    .iter()
                    .zip(signs)
                    .fold(G::identity(), |acc, (&b, &s)| match s {
                        1 => acc + b,
                        -1 => acc - b,
                        _ => acc,
                    })
            }

            // Reference MSM independent of `scalar_mul`, Straus and arkworks:
            // MSB-first double-and-add over the canonical little-endian bytes
            // of each scalar or of its negation, whichever is shorter, using
            // only `identity`, `double`, `+` and `-`.
            fn integer_double_and_add_msm<G: JoltGroup>(bases: &[G], scalars: &[$fr]) -> G {
                let mut bytes = vec![0u8; <$fr>::NUM_BYTES];
                let mut neg_bytes = vec![0u8; <$fr>::NUM_BYTES];
                let byte_len =
                    |bytes: &[u8]| bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
                bases
                    .iter()
                    .zip(scalars)
                    .fold(G::identity(), |acc, (&base, scalar)| {
                        scalar.to_bytes_le(&mut bytes);
                        (-*scalar).to_bytes_le(&mut neg_bytes);
                        let negate = byte_len(&neg_bytes) < byte_len(&bytes);
                        let digits = if negate { &neg_bytes } else { &bytes };
                        let mut term = G::identity();
                        for byte in digits[..byte_len(digits)].iter().rev() {
                            for bit in (0..8).rev() {
                                term = term.double();
                                if (byte >> bit) & 1 == 1 {
                                    term += base;
                                }
                            }
                        }
                        if negate {
                            acc - term
                        } else {
                            acc + term
                        }
                    })
            }

            // Scalars ±m with m < 2^bits and m's top bit set in at least one
            // entry, a fifth of them zero, so every MSM width class is hit.
            fn signed_narrow_scalars(rng: &mut ChaCha20Rng, len: usize, bits: u32) -> Vec<$fr> {
                let mask = u64::MAX >> (64 - bits);
                (0..len)
                    .map(|i| {
                        let magnitude = match i % 5 {
                            0 => 0,
                            1 => mask,
                            _ => rng.next_u64() & mask,
                        };
                        let scalar = <$fr>::from_u64(magnitude);
                        if rng.next_u32() % 2 == 0 {
                            scalar
                        } else {
                            -scalar
                        }
                    })
                    .collect()
            }

            // One base vector in four forms: projective (Z ∉ {0, 1}),
            // projective with identities (Z == 0), affine (Z == 1), and
            // affine with identities.
            fn base_forms<G: JoltGroup>(
                projective: Vec<G>,
                affine_form: impl Fn(G) -> G,
            ) -> [(&'static str, Vec<G>); 4] {
                let len = projective.len();
                let affine: Vec<G> = projective.iter().copied().map(&affine_form).collect();
                let with_identities = |bases: &[G]| -> Vec<G> {
                    let mut bases = bases.to_vec();
                    for i in [0, len / 2, len - 1] {
                        bases[i] = G::identity();
                    }
                    bases
                };
                [
                    ("projective+identity", with_identities(&projective)),
                    ("projective", projective),
                    ("affine+identity", with_identities(&affine)),
                    ("affine", affine),
                ]
            }

            // Checks general, signed-narrow and {-1, 0, 1} scalars over
            // every base form.
            fn assert_msm_over_base_forms<G: JoltGroup<ScalarField = $fr>>(
                label: &str,
                projective: Vec<G>,
                affine_form: impl Fn(G) -> G,
                rng: &mut ChaCha20Rng,
            ) {
                let len = projective.len();
                let forms = base_forms(projective, affine_form);
                let general = mixed_width_scalars(rng, len);
                let narrow: Vec<(u32, Vec<$fr>)> = [2, 8, 16, 32, 64]
                    .into_iter()
                    .map(|bits| (bits, signed_narrow_scalars(rng, len, bits)))
                    .collect();
                let signs = unit_signs(rng, len);
                let units = sign_scalars(&signs);
                for (form, bases) in &forms {
                    assert_eq!(
                        G::msm(bases, &general),
                        integer_double_and_add_msm(bases, &general),
                        "{label} {form}: general-scalar MSM mismatch"
                    );
                    for (bits, scalars) in &narrow {
                        assert_eq!(
                            G::msm(bases, scalars),
                            integer_double_and_add_msm(bases, scalars),
                            "{label} {form}: {bits}-bit signed MSM mismatch"
                        );
                    }
                    assert_eq!(
                        G::msm(bases, &units),
                        signed_sum(bases, &signs),
                        "{label} {form}: unit-scalar MSM mismatch"
                    );
                }
            }

            #[test]
            fn msm_singleton_edge_and_generic_scalars() {
                let mut rng = ChaCha20Rng::seed_from_u64(72);
                let g1 = random_g1(&mut rng);
                let g2 = g2_bases(&mut rng, 1)[0];
                let one = <$fr>::from_u64(1);
                let five = <$fr>::from_u64(5);
                let r = <$fr>::random(&mut rng);

                assert!(<$g1>::msm(&[g1], &[<$fr>::from_u64(0)]).is_identity());
                assert!(<$g2>::msm(&[g2], &[<$fr>::from_u64(0)]).is_identity());
                assert_eq!(<$g1>::msm(&[g1], &[one]), g1);
                assert_eq!(<$g2>::msm(&[g2], &[one]), g2);
                assert_eq!(<$g1>::msm(&[g1], &[-one]), -g1);
                assert_eq!(<$g2>::msm(&[g2], &[-one]), -g2);
                assert!(<$g1>::msm(&[<$g1>::identity()], &[r]).is_identity());
                assert!(<$g2>::msm(&[<$g2>::identity()], &[r]).is_identity());
                assert_eq!(<$g1>::msm(&[g1], &[five]), g1 + g1 + g1 + g1 + g1);
                assert_eq!(<$g2>::msm(&[g2], &[five]), g2 + g2 + g2 + g2 + g2);
                assert_eq!(
                    <$g1>::msm(&[g1], &[r]),
                    integer_double_and_add_msm(&[g1], &[r])
                );
                assert_eq!(
                    <$g2>::msm(&[g2], &[r]),
                    integer_double_and_add_msm(&[g2], &[r])
                );
            }

            #[test]
            fn msm_matches_reference_over_base_forms() {
                let mut rng = ChaCha20Rng::seed_from_u64(73);
                // Below and above the small-batch (Straus) cutoffs: 32 terms for G1, 24 for G2.
                for len in [2usize, 7, 37, 64] {
                    let g1s: Vec<$g1> = (0..len)
                        .map(|_| random_g1(&mut rng) + random_g1(&mut rng))
                        .collect();
                    let g2s = g2_bases(&mut rng, len);
                    assert!(g1s
                        .iter()
                        .all(|p| !p.into_inner().z.is_one() && !p.into_inner().z.is_zero()));
                    assert!(g2s
                        .iter()
                        .all(|p| !p.into_inner().z.is_one() && !p.into_inner().z.is_zero()));
                    assert_msm_over_base_forms("G1", g1s, g1_affine_form, &mut rng);
                    assert_msm_over_base_forms("G2", g2s, g2_affine_form, &mut rng);
                }
            }

            #[test]
            fn unit_scalar_msm_matches_signed_sum_across_sizes() {
                let mut rng = ChaCha20Rng::seed_from_u64(74);
                // Small, medium, and above the parallel split threshold.
                let max_len = 2049;
                let g1s: Vec<$g1> = (0..max_len).map(|_| random_g1(&mut rng)).collect();
                let g1_affine: Vec<$g1> = g1s.iter().copied().map(g1_affine_form).collect();
                let g2s = g2_bases(&mut rng, max_len);
                let g2_affine: Vec<$g2> = g2s.iter().copied().map(g2_affine_form).collect();
                let signs = unit_signs(&mut rng, max_len);
                let scalars = sign_scalars(&signs);
                for len in [16usize, 1024, max_len] {
                    let (signs, scalars) = (&signs[..len], &scalars[..len]);
                    for (form, bases) in [("projective", &g1s), ("affine", &g1_affine)] {
                        assert_eq!(
                            <$g1>::msm(&bases[..len], scalars),
                            signed_sum(&bases[..len], signs),
                            "G1 {form} unit MSM mismatch at len {len}"
                        );
                    }
                    for (form, bases) in [("projective", &g2s), ("affine", &g2_affine)] {
                        assert_eq!(
                            <$g2>::msm(&bases[..len], scalars),
                            signed_sum(&bases[..len], signs),
                            "G2 {form} unit MSM mismatch at len {len}"
                        );
                    }
                }
            }

            #[test]
            fn signed_narrow_msm_matches_reference_above_parallel_threshold() {
                let mut rng = ChaCha20Rng::seed_from_u64(75);
                // A fifth of the scalars are zero, so 1400 terms leave over
                // 1024 nonzero ones, enough for the narrow MSM to use rayon.
                let len = 1400;
                let g1s = g1_bases(&mut rng, len);
                let g2s = g2_bases(&mut rng, len);
                // 8-bit magnitudes take `msm_u8`, 64-bit ones (above u32::MAX) `msm_u64`.
                for bits in [8, 64] {
                    let scalars = signed_narrow_scalars(&mut rng, len, bits);
                    assert_eq!(
                        <$g1>::msm(&g1s, &scalars),
                        integer_double_and_add_msm(&g1s, &scalars),
                        "G1 {bits}-bit signed MSM mismatch"
                    );
                    assert_eq!(
                        <$g2>::msm(&g2s, &scalars),
                        integer_double_and_add_msm(&g2s, &scalars),
                        "G2 {bits}-bit signed MSM mismatch"
                    );
                }
            }

            // 0, ±1, ±2, 2^k and 2^k - 1 at the top bits of both scalar
            // fields, then random full-width scalars. -1 is r - 1, the
            // canonical upper edge (its low 28 bits on BN254 and 32 bits on
            // BLS12-381 are zero); the canonical 2^k - 1 cases exercise carry
            // chains through lower signed windows (top digit holds final carry).
            fn edge_full_width_scalars(rng: &mut ChaCha20Rng, len: usize) -> Vec<$fr> {
                let one = <$fr>::from_u64(1);
                let mut power = one;
                let mut powers = Vec::new();
                for k in 1..=254 {
                    power = power + power;
                    if k >= 252 {
                        powers.extend([power, power - one]);
                    }
                }
                let mut scalars = vec![<$fr>::from_u64(0), one, -one, -(one + one), one + one];
                scalars.extend(powers);
                scalars.extend((scalars.len()..len).map(|_| <$fr>::random(rng)));
                scalars.truncate(len);
                scalars
            }

            #[test]
            fn full_width_msm_matches_reference_on_edge_scalars_below_parallel_cutoff() {
                let mut rng = ChaCha20Rng::seed_from_u64(76);
                for len in [33usize, 48, 63] {
                    let bases: Vec<$g1> = (0..len).map(|_| random_g1(&mut rng)).collect();
                    let scalars = edge_full_width_scalars(&mut rng, len);
                    assert_eq!(
                        <$g1>::msm(&bases, &scalars),
                        integer_double_and_add_msm(&bases, &scalars),
                        "G1 full-width MSM mismatch at len {len}"
                    );
                }
                for len in [17usize, 25, 31] {
                    let bases = g2_bases(&mut rng, len);
                    let scalars = edge_full_width_scalars(&mut rng, len);
                    assert_eq!(
                        <$g2>::msm(&bases, &scalars),
                        integer_double_and_add_msm(&bases, &scalars),
                        "G2 full-width MSM mismatch at len {len}"
                    );
                }
            }

            // Signed `bits`-bit scalars (bits == 1: -1, 0 and 1) with
            // `u64_count` 64-bit and `wide_count` full-width scalars among them.
            fn mixed_class_scalars(
                rng: &mut ChaCha20Rng,
                len: usize,
                bits: u32,
                u64_count: usize,
                wide_count: usize,
            ) -> Vec<$fr> {
                assert!(2 * (u64_count + wide_count) <= len);
                let mut scalars = if bits == 1 {
                    sign_scalars(&unit_signs(rng, len))
                } else {
                    signed_narrow_scalars(rng, len, bits)
                };
                for k in 0..u64_count {
                    let magnitude = <$fr>::from_u64(rng.next_u64() | 1 << 63);
                    scalars[len - 1 - 2 * k] = if k % 2 == 0 { magnitude } else { -magnitude };
                }
                for k in 0..wide_count {
                    scalars[2 * k] = <$fr>::random(rng);
                }
                scalars
            }

            // A few 64-bit or full-width scalars among unit or 8-bit ones,
            // with the full-width terms summed by one scalar multiplication,
            // by Straus, and (`straus_max_len + 1` of them) by the serial
            // bucket MSM.
            fn assert_mixed_class_msm<G: JoltGroup<ScalarField = $fr>>(
                label: &str,
                projective: Vec<G>,
                affine_form: impl Fn(G) -> G,
                straus_max_len: usize,
                rng: &mut ChaCha20Rng,
            ) {
                let len = projective.len();
                let mut cases = vec![
                    ("unit+one_u64", 1, 1, 0),
                    ("unit+one_wide", 1, 0, 1),
                    ("u8+u64+wide", 8, 1, 2),
                ];
                if 2 * (straus_max_len + 2) <= len {
                    cases.push(("u8+u64+many_wide", 8, 1, straus_max_len + 1));
                }
                let forms = base_forms(projective, affine_form);
                for (case, bits, u64_count, wide_count) in cases {
                    let scalars = mixed_class_scalars(rng, len, bits, u64_count, wide_count);
                    for (form, bases) in &forms {
                        assert_eq!(
                            G::msm(bases, &scalars),
                            integer_double_and_add_msm(bases, &scalars),
                            "{label} {form} len {len}: {case} MSM mismatch"
                        );
                    }
                }
            }

            fn g1_bases(rng: &mut ChaCha20Rng, len: usize) -> Vec<$g1> {
                let g = <$curve>::g1_generator();
                let mut acc = random_g1(rng);
                (0..len)
                    .map(|_| {
                        acc += g;
                        acc
                    })
                    .collect()
            }

            #[test]
            fn mixed_class_msm_matches_reference() {
                let mut rng = ChaCha20Rng::seed_from_u64(77);
                // Below the Straus cutoffs (32 terms for G1, 24 for G2),
                // between them and the parallel cutoffs (64 and 32 terms),
                // and above those (G1 also above the 2048-term unit cutoff).
                for len in [7usize, 40, 2100] {
                    assert_mixed_class_msm(
                        "G1",
                        g1_bases(&mut rng, len),
                        g1_affine_form,
                        32,
                        &mut rng,
                    );
                }
                for len in [7usize, 30, 300] {
                    assert_mixed_class_msm(
                        "G2",
                        g2_bases(&mut rng, len),
                        g2_affine_form,
                        24,
                        &mut rng,
                    );
                }
            }

            #[test]
            fn mixed_class_msm_with_parallel_wide_count_matches_reference() {
                let mut rng = ChaCha20Rng::seed_from_u64(78);
                // As many full-width scalars as the parallel cutoffs (64
                // terms for G1, 32 for G2) among unit and 64-bit ones.
                let g1s = g1_bases(&mut rng, 150);
                let scalars = mixed_class_scalars(&mut rng, g1s.len(), 1, 3, 64);
                assert_eq!(
                    <$g1>::msm(&g1s, &scalars),
                    integer_double_and_add_msm(&g1s, &scalars),
                    "G1 mixed MSM mismatch"
                );
                let g2s = g2_bases(&mut rng, 80);
                let scalars = mixed_class_scalars(&mut rng, g2s.len(), 8, 3, 32);
                assert_eq!(
                    <$g2>::msm(&g2s, &scalars),
                    integer_double_and_add_msm(&g2s, &scalars),
                    "G2 mixed MSM mismatch"
                );
            }

            fn random_g1(rng: &mut ChaCha20Rng) -> $g1 {
                <$curve>::random_g1(rng)
            }

            // Cycles through every width class the backend MSM buckets scalars
            // by (full width, 0, 1, u8, u16, u32, u64, negated small, negated
            // u64), starting at full width so a singleton gets a generic scalar.
            fn mixed_width_scalars(rng: &mut ChaCha20Rng, len: usize) -> Vec<$fr> {
                (0..len)
                    .map(|i| match (i + 8) % 9 {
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
            fn g1_msm_matches_reference_across_sizes() {
                let mut rng = ChaCha20Rng::seed_from_u64(70);
                // Covers empty, singleton, small, and above the parallel threshold (1024).
                for len in [0usize, 1, 2, 7, 32, 1025] {
                    let bases: Vec<$g1> = (0..len).map(|_| random_g1(&mut rng)).collect();
                    let scalars = mixed_width_scalars(&mut rng, len);
                    assert_eq!(
                        <$g1>::msm(&bases, &scalars),
                        integer_double_and_add_msm(&bases, &scalars),
                        "G1 MSM mismatch at len {len}"
                    );
                }
            }

            #[test]
            fn g2_msm_matches_reference_across_sizes() {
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
                    assert_eq!(
                        <$g2>::msm(bases, scalars),
                        integer_double_and_add_msm(bases, scalars),
                        "G2 MSM mismatch at len {len}"
                    );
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
