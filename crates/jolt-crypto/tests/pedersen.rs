#[cfg(any(feature = "bn254", feature = "bls12-381"))]
macro_rules! curve_pedersen_tests {
    ($mod_name:ident, $curve:ty, $g1:ty, $fr:ty, $vc:ty) => {
        mod $mod_name {
            use super::*;
            use jolt_crypto::{
                JoltGroup, PedersenSetup, VectorCommitment, VectorCommitmentOpening, VectorOpeningError,
            };
            use jolt_field::{Field, Ring};
            use jolt_poly::EqPolynomial;
            use rand_chacha::ChaCha20Rng;
            use rand_core::SeedableRng;

            fn deterministic_setup(count: usize) -> PedersenSetup<$g1> {
                let mut rng = ChaCha20Rng::seed_from_u64(0xdead);
                let message_generators: Vec<$g1> =
                    (0..count).map(|_| <$curve>::random_g1(&mut rng)).collect();
                let blinding_generator = <$curve>::random_g1(&mut rng);
                PedersenSetup::new(message_generators, blinding_generator)
            }

            fn mle_eval(
                flattened_rows: &[$fr],
                row_len: usize,
                row_point: &[$fr],
                entry_point: &[$fr],
            ) -> $fr {
                let row_weights = EqPolynomial::new(row_point.to_vec()).evaluations();
                let entry_weights = EqPolynomial::new(entry_point.to_vec()).evaluations();
                let mut result = <$fr>::from_u64(0);
                for (row_index, row_weight) in row_weights.iter().copied().enumerate() {
                    let row_offset = row_index * row_len;
                    for (entry_index, entry_weight) in entry_weights.iter().copied().enumerate() {
                        if let Some(value) = flattened_rows.get(row_offset + entry_index) {
                            result += row_weight * entry_weight * *value;
                        }
                    }
                }
                result
            }

            fn row_commitments(
                setup: &PedersenSetup<$g1>,
                flattened_rows: &[$fr],
                row_len: usize,
                row_blindings: &[$fr],
            ) -> Vec<$g1> {
                row_blindings
                    .iter()
                    .enumerate()
                    .map(|(row_index, blinding)| {
                        let row_offset = row_index * row_len;
                        let mut row = vec![<$fr>::from_u64(0); row_len];
                        for (entry_index, row_entry) in row.iter_mut().enumerate() {
                            if let Some(value) = flattened_rows.get(row_offset + entry_index) {
                                *row_entry = *value;
                            }
                        }
                        <$vc>::commit(setup, &row, blinding)
                    })
                    .collect()
            }

            #[test]
            fn wrong_blinding_rejected() {
                let setup = deterministic_setup(4);
                let mut rng = ChaCha20Rng::seed_from_u64(3);

                let values: Vec<$fr> = (0..4).map(|_| <$fr>::random(&mut rng)).collect();
                let blinding = <$fr>::random(&mut rng);

                let commitment = <$vc>::commit(&setup, &values, &blinding);

                let wrong_blinding = blinding + <$fr>::from_u64(1);
                assert!(!<$vc>::verify(
                    &setup,
                    &commitment,
                    &values,
                    &wrong_blinding
                ));
            }

            #[test]
            fn additive_homomorphism() {
                let setup = deterministic_setup(3);
                let mut rng = ChaCha20Rng::seed_from_u64(6);

                let v1: Vec<$fr> = (0..3).map(|_| <$fr>::random(&mut rng)).collect();
                let v2: Vec<$fr> = (0..3).map(|_| <$fr>::random(&mut rng)).collect();
                let r1 = <$fr>::random(&mut rng);
                let r2 = <$fr>::random(&mut rng);

                let c1 = <$vc>::commit(&setup, &v1, &r1);
                let c2 = <$vc>::commit(&setup, &v2, &r2);

                let v_sum: Vec<$fr> = v1.iter().zip(v2.iter()).map(|(a, b)| *a + *b).collect();
                let r_sum = r1 + r2;
                let c_sum = <$vc>::commit(&setup, &v_sum, &r_sum);

                assert_eq!(c1 + c2, c_sum, "Pedersen should be additively homomorphic");
            }

            #[test]
            fn zero_blinding_commit() {
                let setup = deterministic_setup(2);
                let mut rng = ChaCha20Rng::seed_from_u64(7);

                let values: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let zero = <$fr>::from_u64(0);

                let commitment = <$vc>::commit(&setup, &values, &zero);
                let expected = <$g1>::msm(&setup.message_generators[..2], &values);
                assert_eq!(commitment, expected);
            }

            #[test]
            #[should_panic(expected = "exceeds generator count")]
            fn commit_panics_on_exceeding_capacity() {
                let setup = deterministic_setup(2);
                let mut rng = ChaCha20Rng::seed_from_u64(9);

                let values: Vec<$fr> = (0..3).map(|_| <$fr>::random(&mut rng)).collect();
                let blinding = <$fr>::random(&mut rng);

                let _ = <$vc>::commit(&setup, &values, &blinding);
            }

            #[test]
            #[should_panic(expected = "at least one message generator")]
            fn setup_panics_on_empty_generators() {
                let _ = PedersenSetup::new(Vec::<$g1>::new(), <$g1>::identity());
            }

            #[test]
            fn partial_values_uses_prefix_generators() {
                let setup = deterministic_setup(8);
                let mut rng = ChaCha20Rng::seed_from_u64(8);

                let values: Vec<$fr> = (0..3).map(|_| <$fr>::random(&mut rng)).collect();
                let blinding = <$fr>::random(&mut rng);

                let commitment = <$vc>::commit(&setup, &values, &blinding);
                assert!(<$vc>::verify(
                    &setup,
                    &commitment,
                    &values,
                    &blinding
                ));
            }

            #[test]
            fn committed_rows_opening_accepts_zero_padded_flattened_rows() {
                let setup = deterministic_setup(4);
                let mut rng = ChaCha20Rng::seed_from_u64(11);

                let row_len = 4;
                let row_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let entry_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let flattened_rows: Vec<$fr> = (0..10).map(|_| <$fr>::random(&mut rng)).collect();
                let row_blindings: Vec<$fr> = (0..4).map(|_| <$fr>::random(&mut rng)).collect();
                let row_commitments =
                    row_commitments(&setup, &flattened_rows, row_len, &row_blindings);

                let (opening, opened_eval) = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    row_len,
                    &row_point,
                    &entry_point,
                )
                .unwrap();
                let verified_eval = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &row_point,
                    &entry_point,
                    &opening,
                )
                .unwrap();

                let expected = mle_eval(&flattened_rows, row_len, &row_point, &entry_point);
                assert_eq!(opened_eval, expected);
                assert_eq!(verified_eval, expected);
            }

            #[test]
            fn committed_rows_opening_handles_single_row_scalar_entry() {
                let setup = deterministic_setup(1);
                let value = <$fr>::from_u64(42);
                let blinding = <$fr>::from_u64(17);
                let flattened_rows = [value];
                let row_blindings = [blinding];
                let row_commitments = [<$vc>::commit(
                    &setup,
                    &flattened_rows,
                    &blinding,
                )];

                let (opening, opened_eval) = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    1,
                    &[],
                    &[],
                )
                .unwrap();
                let verified_eval = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &[],
                    &[],
                    &opening,
                )
                .unwrap();

                assert_eq!(opened_eval, value);
                assert_eq!(verified_eval, value);
            }

            #[test]
            fn committed_rows_opening_rejects_tampered_combined_vector() {
                let setup = deterministic_setup(4);
                let mut rng = ChaCha20Rng::seed_from_u64(12);

                let row_len = 4;
                let row_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let entry_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let flattened_rows: Vec<$fr> = (0..16).map(|_| <$fr>::random(&mut rng)).collect();
                let row_blindings: Vec<$fr> = (0..4).map(|_| <$fr>::random(&mut rng)).collect();
                let row_commitments =
                    row_commitments(&setup, &flattened_rows, row_len, &row_blindings);
                let (mut opening, _) = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    row_len,
                    &row_point,
                    &entry_point,
                )
                .unwrap();

                opening.combined_vector[0] += <$fr>::from_u64(1);
                let err = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &row_point,
                    &entry_point,
                    &opening,
                )
                .unwrap_err();
                assert!(matches!(err, VectorOpeningError::CommitmentMismatch));
            }

            #[test]
            fn committed_rows_opening_rejects_wrong_row_commitment() {
                let setup = deterministic_setup(4);
                let mut rng = ChaCha20Rng::seed_from_u64(14);

                let row_len = 4;
                let row_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let entry_point: Vec<$fr> = (0..2).map(|_| <$fr>::random(&mut rng)).collect();
                let flattened_rows: Vec<$fr> = (0..16).map(|_| <$fr>::random(&mut rng)).collect();
                let row_blindings: Vec<$fr> = (0..4).map(|_| <$fr>::random(&mut rng)).collect();
                let mut row_commitments =
                    row_commitments(&setup, &flattened_rows, row_len, &row_blindings);
                row_commitments[0] = row_commitments[1];
                let (opening, _) = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    row_len,
                    &row_point,
                    &entry_point,
                )
                .unwrap();

                let err = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &row_point,
                    &entry_point,
                    &opening,
                )
                .unwrap_err();
                assert!(matches!(err, VectorOpeningError::CommitmentMismatch));
            }

            #[test]
            fn committed_rows_opening_rejects_invalid_dimensions() {
                let row_point = [<$fr>::from_u64(2), <$fr>::from_u64(3)];
                let entry_point = [<$fr>::from_u64(5), <$fr>::from_u64(7)];
                let flattened_rows = vec![<$fr>::from_u64(1); 16];
                let row_blindings = vec![<$fr>::from_u64(9); 4];

                let err = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    0,
                    &row_point,
                    &entry_point,
                )
                .unwrap_err();
                assert!(matches!(err, VectorOpeningError::RowLenZero));

                let err = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    3,
                    &row_point,
                    &entry_point,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::RowLenNotPowerOfTwo { row_len: 3 }
                ));

                let err = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    4,
                    &row_point,
                    &entry_point[..1],
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::EntryPointLengthMismatch {
                        expected: 2,
                        got: 1
                    }
                ));

                let err = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings[..3],
                    4,
                    &row_point,
                    &entry_point,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::RowBlindingsLengthMismatch {
                        expected: 4,
                        got: 3
                    }
                ));

                let err = <$vc>::open_committed_rows(
                    &[<$fr>::from_u64(1); 17],
                    &row_blindings,
                    4,
                    &row_point,
                    &entry_point,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::FlattenedRowsTooLong { max: 16, got: 17 }
                ));

                let err = <$vc>::open_committed_rows(
                    &flattened_rows,
                    &row_blindings,
                    4,
                    &vec![<$fr>::from_u64(1); usize::BITS as usize],
                    &entry_point,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::PointTooLarge { point_len } if point_len == usize::BITS as usize
                ));
            }

            #[test]
            fn committed_rows_verifier_rejects_invalid_dimensions() {
                let setup = deterministic_setup(2);
                let row_point = [<$fr>::from_u64(2), <$fr>::from_u64(3)];
                let entry_point = [<$fr>::from_u64(5), <$fr>::from_u64(7)];
                let row_commitments = vec![<$g1>::identity(); 3];
                let opening = VectorCommitmentOpening {
                    combined_vector: vec![<$fr>::from_u64(1); 4],
                    combined_blinding: <$fr>::from_u64(9),
                };

                let err = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &row_point,
                    &entry_point,
                    &opening,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::RowCommitmentsLengthMismatch {
                        expected: 4,
                        got: 3
                    }
                ));

                let row_commitments = vec![<$g1>::identity(); 4];
                let err = <$vc>::verify_committed_rows(
                    &setup,
                    &row_commitments,
                    &row_point,
                    &entry_point,
                    &opening,
                )
                .unwrap_err();
                assert!(matches!(
                    err,
                    VectorOpeningError::CommitmentCapacityExceeded {
                        capacity: 2,
                        row_len: 4
                    }
                ));
            }
        }
    };
}

#[cfg(feature = "bls12-381")]
use jolt_crypto::TypedPedersen;

#[cfg(feature = "bn254")]
use jolt_crypto::{Bn254, Bn254G1, Pedersen};
#[cfg(feature = "bn254")]
use jolt_field::Fr;
#[cfg(feature = "bn254")]
curve_pedersen_tests!(bn254_legacy, Bn254, Bn254G1, Fr, Pedersen<Bn254G1>);

// `Pedersen<Bn254G1>` above runs the full suite; this covers the
// `TypedPedersen` instantiation over the same group.
#[cfg(feature = "bn254")]
#[expect(clippy::unwrap_used, reason = "tests may fail loudly")]
mod typed_bn254_smoke {
    use jolt_crypto::{Bn254, Bn254G1, JoltGroup, PedersenSetup, TypedPedersen, VectorCommitment};
    use jolt_field::{Field, Fr, Ring};
    use jolt_poly::EqPolynomial;
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    type Vc = TypedPedersen<Bn254G1, Fr>;

    #[test]
    fn commit_verify_and_row_opening() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x7e5);
        let gens: Vec<Bn254G1> = (0..2).map(|_| Bn254::random_g1(&mut rng)).collect();
        let h = Bn254::random_g1(&mut rng);
        let setup = PedersenSetup::new(gens.clone(), h);
        let row_len = 2;
        let rows: Vec<Fr> = (0..4).map(|_| Fr::random(&mut rng)).collect();
        let blindings: Vec<Fr> = (0..2).map(|_| Fr::random(&mut rng)).collect();

        let commitments: Vec<Bn254G1> = rows
            .chunks(row_len)
            .zip(&blindings)
            .map(|(row, blinding)| Vc::commit(&setup, row, blinding))
            .collect();
        assert_eq!(
            commitments[0],
            gens[0].scalar_mul(&rows[0])
                + gens[1].scalar_mul(&rows[1])
                + h.scalar_mul(&blindings[0])
        );
        assert!(Vc::verify(
            &setup,
            &commitments[1],
            &rows[2..],
            &blindings[1]
        ));
        assert!(!Vc::verify(
            &setup,
            &commitments[1],
            &rows[2..],
            &blindings[0]
        ));

        let row_point = [Fr::random(&mut rng)];
        let entry_point = [Fr::random(&mut rng)];
        let (opening, opened_eval) =
            Vc::open_committed_rows(&rows, &blindings, row_len, &row_point, &entry_point).unwrap();
        let verified_eval =
            Vc::verify_committed_rows(&setup, &commitments, &row_point, &entry_point, &opening)
                .unwrap();
        let row_weights = EqPolynomial::new(row_point.to_vec()).evaluations();
        let entry_weights = EqPolynomial::new(entry_point.to_vec()).evaluations();
        let expected = rows
            .chunks(row_len)
            .zip(&row_weights)
            .flat_map(|(row, rw)| {
                row.iter()
                    .zip(&entry_weights)
                    .map(move |(v, ew)| *rw * *ew * *v)
            })
            .fold(Fr::from_u64(0), |acc, term| acc + term);
        assert_eq!(opened_eval, expected);
        assert_eq!(verified_eval, expected);
    }
}

#[cfg(feature = "bls12-381")]
use jolt_crypto::{Bls12381, Bls12381G1};
#[cfg(feature = "bls12-381")]
use jolt_field::Bls12381Fr;
#[cfg(feature = "bls12-381")]
curve_pedersen_tests!(
    bls12_381,
    Bls12381,
    Bls12381G1,
    Bls12381Fr,
    TypedPedersen<Bls12381G1, Bls12381Fr>
);

#[cfg(feature = "bn254")]
mod legacy_pedersen {
    use jolt_crypto::{Bn254, Bn254G1, JoltGroup, Pedersen, PedersenSetup, VectorCommitment};
    use jolt_field::{Fr, Ring};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    // Generic callers written against `Pedersen<G>` with BN254 `Fr` scalars
    // must keep compiling for every `G: JoltGroup`.
    fn legacy_pedersen<G: JoltGroup>(setup: &PedersenSetup<G>, values: &[Fr], blinding: &Fr) -> G {
        Pedersen::<G>::commit(setup, values, blinding)
    }

    #[test]
    fn generic_fr_caller_commits() {
        let mut rng = ChaCha20Rng::seed_from_u64(0x1e9a);
        let gens: Vec<Bn254G1> = (0..3).map(|_| Bn254::random_g1(&mut rng)).collect();
        let h = Bn254::random_g1(&mut rng);
        let setup = PedersenSetup::new(gens.clone(), h);
        let values = [Fr::from_u64(3), Fr::from_u64(5), Fr::from_u64(7)];
        let blinding = Fr::from_u64(11);

        let expected = gens
            .iter()
            .zip(&values)
            .fold(h.scalar_mul(&blinding), |acc, (g, v)| acc + g.scalar_mul(v));
        assert_eq!(legacy_pedersen(&setup, &values, &blinding), expected);
    }
}

// `Pedersen<G>` fixes BN254 `Fr` scalars, which wrap at the wrong modulus in
// a BLS12-381 group, so every entry point must refuse those groups instead of
// committing or rejecting honest openings with `CommitmentMismatch`.
#[cfg(all(feature = "bn254", feature = "bls12-381"))]
mod legacy_pedersen_rejects_bls12_381 {
    use std::panic::{catch_unwind, UnwindSafe};

    use jolt_crypto::{
        Bls12381, Bls12381G1, Bls12381G2, Bls12381GT, JoltGroup, PairingGroup, Pedersen,
        PedersenSetup, VectorCommitment, VectorCommitmentOpening,
    };
    use jolt_field::{Fr, Ring};

    fn assert_rejects<R>(entry_point: &str, call: impl FnOnce() -> R + UnwindSafe) {
        let result = catch_unwind(call).map(drop);
        assert!(result.is_err(), "{entry_point} accepted a BLS12-381 group");
        let Err(payload) = result else { return };
        let message = payload
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| payload.downcast_ref::<&str>().copied())
            .unwrap_or_default();
        assert!(
            message.contains("use TypedPedersen"),
            "{entry_point} panicked with {message:?}"
        );
    }

    fn assert_every_entry_point_rejects<G: JoltGroup + std::panic::RefUnwindSafe>(
        setup: &PedersenSetup<G>,
    ) {
        let one = Fr::from_u64(1);
        let opening = VectorCommitmentOpening {
            combined_vector: vec![one],
            combined_blinding: one,
        };
        assert_rejects("capacity", || Pedersen::<G>::capacity(setup));
        assert_rejects("commit", || Pedersen::<G>::commit(setup, &[one], &one));
        assert_rejects("verify", || {
            Pedersen::<G>::verify(setup, &setup.blinding_generator, &[one], &one)
        });
        assert_rejects("open_committed_rows", || {
            Pedersen::<G>::open_committed_rows(&[one], &[one], 1, &[], &[])
        });
        assert_rejects("verify_committed_rows", || {
            Pedersen::<G>::verify_committed_rows(
                setup,
                &[setup.blinding_generator],
                &[],
                &[],
                &opening,
            )
        });
    }

    #[test]
    fn every_entry_point_panics_for_bls12_381_groups() {
        let g1 = Bls12381::g1_generator();
        let g2 = Bls12381::g2_generator();
        let gt = Bls12381::pairing(&g1, &g2);
        assert_every_entry_point_rejects::<Bls12381G1>(&PedersenSetup::new(vec![g1], g1));
        assert_every_entry_point_rejects::<Bls12381G2>(&PedersenSetup::new(vec![g2], g2));
        assert_every_entry_point_rejects::<Bls12381GT>(&PedersenSetup::new(vec![gt], gt));
    }
}
