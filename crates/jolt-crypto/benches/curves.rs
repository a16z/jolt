#[cfg(any(feature = "bn254", feature = "bls12-381"))]
#[expect(unused_results)]
mod suite {
    use std::hint::black_box;
    use std::time::Duration;

    use ark_ec::pairing::{Pairing, PairingOutput};
    use ark_ec::{AffineRepr, CurveGroup, VariableBaseMSM};
    use ark_ff::{CyclotomicMultSubgroup, PrimeField};
    use criterion::{BenchmarkId, Criterion};
    use jolt_crypto::{JoltGroup, PairingGroup, PedersenSetup, TypedPedersen, VectorCommitment};
    use jolt_field::{Field, Ring};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    type Terms<A> = (Vec<A>, Vec<u8>);

    /// Splits `(base, value)` terms into positive and negative `u8` magnitudes.
    fn split_by_sign<A: Copy>(bases: &[A], values: &[i64]) -> (Terms<A>, Terms<A>) {
        let (mut pos, mut neg): (Terms<A>, Terms<A>) = Default::default();
        for (&base, &v) in bases.iter().zip(values) {
            let side = if v < 0 { &mut neg } else { &mut pos };
            side.0.push(base);
            side.1.push(v.unsigned_abs() as u8);
        }
        (pos, neg)
    }

    macro_rules! bench_curve {
        (
            $fn_name:ident,
            $label:literal,
            $ark_label:literal,
            $curve:ty,
            $g1:ty,
            $g2:ty,
            $gt:ty,
            $jolt_fr:ty,
            $ark_pairing:ty,
            $ark_g1:ty,
            $ark_g2:ty,
            $ark_fq12:ty,
            $ark_fr:ty
        ) => {
            pub fn $fn_name(c: &mut Criterion) {
                let mut rng = ChaCha20Rng::seed_from_u64(381);

                let g1 = <$curve>::random_g1(&mut rng);
                let g2 = <$curve>::g2_generator().scalar_mul(&<$jolt_fr>::random(&mut rng));
                let gt = <$curve>::pairing(&g1, &g2);
                let s = <$jolt_fr>::random(&mut rng);

                let g1_ark: $ark_g1 = g1.into_inner();
                let g2_ark: $ark_g2 = g2.into_inner();
                let gt_ark: $ark_fq12 = gt.into();
                let s_ark: $ark_fr = s.into();
                let s_bigint = s_ark.into_bigint();

                {
                    let mut group = c.benchmark_group(concat!("curves/", $label));
                    group.bench_function("g1_scalar_mul", |b| {
                        b.iter(|| black_box(g1).scalar_mul(black_box(&s)));
                    });
                    group.bench_function("g2_scalar_mul", |b| {
                        b.iter(|| black_box(g2).scalar_mul(black_box(&s)));
                    });
                    group.bench_function("gt_scalar_mul", |b| {
                        b.iter(|| black_box(gt).scalar_mul(black_box(&s)));
                    });
                    group.finish();
                }

                {
                    let mut group = c.benchmark_group(concat!("curves/", $ark_label));
                    group.bench_function("g1_scalar_mul", |b| {
                        b.iter(|| black_box(g1_ark) * black_box(s_ark));
                    });
                    group.bench_function("g2_scalar_mul", |b| {
                        b.iter(|| black_box(g2_ark) * black_box(s_ark));
                    });
                    group.bench_function("gt_scalar_mul", |b| {
                        b.iter(|| black_box(gt_ark).cyclotomic_exp(black_box(s_bigint)));
                    });
                    group.finish();
                }

                {
                    let pairs = 1usize << 6;
                    let g1s: Vec<$g1> = (0..pairs).map(|_| <$curve>::random_g1(&mut rng)).collect();
                    let g2_gen = <$curve>::g2_generator();
                    let g2s: Vec<$g2> = (0..pairs)
                        .map(|i| g2_gen.scalar_mul(&<$jolt_fr>::from_u64(i as u64 + 1)))
                        .collect();

                    let g1_projs: Vec<$ark_g1> = g1s.iter().map(|p| p.into_inner()).collect();
                    let g2_projs: Vec<$ark_g2> = g2s.iter().map(|p| p.into_inner()).collect();
                    let g1_affs = <$ark_g1>::normalize_batch(&g1_projs);
                    let g2_affs = <$ark_g2>::normalize_batch(&g2_projs);

                    let mut group = c.benchmark_group(concat!("curves/", $label));
                    group.sample_size(20);
                    group.warm_up_time(Duration::from_millis(500));
                    group.measurement_time(Duration::from_secs(2));
                    group.bench_function("pairing", |b| {
                        b.iter(|| <$curve>::pairing(black_box(&g1), black_box(&g2)));
                    });
                    group.bench_function("multi_pairing_64", |b| {
                        b.iter(|| <$curve>::multi_pairing(black_box(&g1s), black_box(&g2s)));
                    });
                    group.finish();

                    let mut ark_group = c.benchmark_group(concat!("curves/", $ark_label));
                    ark_group.sample_size(20);
                    ark_group.warm_up_time(Duration::from_millis(500));
                    ark_group.measurement_time(Duration::from_secs(2));
                    ark_group.bench_function("pairing", |b| {
                        b.iter(|| <$ark_pairing>::pairing(black_box(g1_ark), black_box(g2_ark)));
                    });
                    ark_group.bench_function("multi_pairing_64", |b| {
                        b.iter(|| {
                            <$ark_pairing>::multi_pairing(black_box(&g1_affs), black_box(&g2_affs))
                        });
                    });
                    ark_group.finish();
                }

                let max_size = 1usize << 14;
                let g1_bases: Vec<$g1> = (0..max_size)
                    .map(|_| <$curve>::random_g1(&mut rng))
                    .collect();
                let blinding_gen = <$curve>::random_g1(&mut rng);
                let g2_step = <$curve>::g2_generator();
                let mut g2_cur = g2_step;
                let g2_bases: Vec<$g2> = (0..max_size)
                    .map(|_| {
                        let p = g2_cur;
                        g2_cur += g2_step;
                        p
                    })
                    .collect();
                let scalars: Vec<$jolt_fr> = (0..max_size)
                    .map(|_| <$jolt_fr>::random(&mut rng))
                    .collect();
                let blinding = <$jolt_fr>::random(&mut rng);

                let g1_ark_affs = <$ark_g1>::normalize_batch(
                    &g1_bases.iter().map(|p| p.into_inner()).collect::<Vec<_>>(),
                );
                let g2_ark_affs = <$ark_g2>::normalize_batch(
                    &g2_bases.iter().map(|p| p.into_inner()).collect::<Vec<_>>(),
                );
                let ark_scalars: Vec<$ark_fr> = scalars.iter().copied().map(Into::into).collect();
                let mut gt_cur = gt;
                let gt_bases: Vec<$gt> = (0..max_size)
                    .map(|_| {
                        let p = gt_cur;
                        gt_cur += gt;
                        p
                    })
                    .collect();
                let gt_ark_bases: Vec<PairingOutput<$ark_pairing>> = gt_bases
                    .iter()
                    .map(|p| PairingOutput((*p).into()))
                    .collect();
                let blinding_gen_ark: $ark_g1 = blinding_gen.into_inner();
                let blinding_ark: $ark_fr = blinding.into();

                for size in [1usize << 10, 1usize << 14] {
                    let setup = PedersenSetup::new(g1_bases[..size].to_vec(), blinding_gen);

                    let mut group = c.benchmark_group(concat!("curves/", $label));
                    group.sample_size(10);
                    group.warm_up_time(Duration::from_millis(500));
                    group.measurement_time(Duration::from_secs(2));
                    group.bench_with_input(BenchmarkId::new("g1_msm", size), &size, |b, &n| {
                        b.iter(|| <$g1>::msm(black_box(&g1_bases[..n]), black_box(&scalars[..n])));
                    });
                    group.bench_with_input(BenchmarkId::new("g2_msm", size), &size, |b, &n| {
                        b.iter(|| <$g2>::msm(black_box(&g2_bases[..n]), black_box(&scalars[..n])));
                    });
                    group.bench_with_input(BenchmarkId::new("gt_msm", size), &size, |b, &n| {
                        b.iter(|| <$gt>::msm(black_box(&gt_bases[..n]), black_box(&scalars[..n])));
                    });
                    group.bench_with_input(BenchmarkId::new("pedersen", size), &size, |b, &n| {
                        b.iter(|| {
                            TypedPedersen::<$g1, $jolt_fr>::commit(
                                black_box(&setup),
                                black_box(&scalars[..n]),
                                black_box(&blinding),
                            )
                        });
                    });
                    group.finish();

                    let mut ark_group = c.benchmark_group(concat!("curves/", $ark_label));
                    ark_group.sample_size(10);
                    ark_group.warm_up_time(Duration::from_millis(500));
                    ark_group.measurement_time(Duration::from_secs(2));
                    ark_group.bench_with_input(BenchmarkId::new("g1_msm", size), &size, |b, &n| {
                        b.iter(|| {
                            <$ark_g1>::msm_unchecked(
                                black_box(&g1_ark_affs[..n]),
                                black_box(&ark_scalars[..n]),
                            )
                        });
                    });
                    ark_group.bench_with_input(BenchmarkId::new("g2_msm", size), &size, |b, &n| {
                        b.iter(|| {
                            <$ark_g2>::msm_unchecked(
                                black_box(&g2_ark_affs[..n]),
                                black_box(&ark_scalars[..n]),
                            )
                        });
                    });
                    ark_group.bench_with_input(BenchmarkId::new("gt_msm", size), &size, |b, &n| {
                        b.iter(|| {
                            PairingOutput::<$ark_pairing>::msm_unchecked(
                                black_box(&gt_ark_bases[..n]),
                                black_box(&ark_scalars[..n]),
                            )
                        });
                    });
                    ark_group.bench_with_input(
                        BenchmarkId::new("pedersen", size),
                        &size,
                        |b, &n| {
                            b.iter(|| {
                                <$ark_g1>::msm_unchecked(
                                    black_box(&g1_ark_affs[..n]),
                                    black_box(&ark_scalars[..n]),
                                ) + black_box(blinding_gen_ark) * black_box(blinding_ark)
                            });
                        },
                    );
                    ark_group.finish();
                }

                // All-one scalars over affine bases (Z == 1), alone and with
                // one identity (Z == 0) among them.
                let n = 1usize << 10;
                let ones = vec![<$jolt_fr>::from_u64(1); n];
                let g1_affine: Vec<$g1> = g1_bases[..n]
                    .iter()
                    .map(|p| <$g1>::from(p.into_inner().into_affine().into_group()))
                    .collect();
                let g2_affine: Vec<$g2> = g2_bases[..n]
                    .iter()
                    .map(|p| <$g2>::from(p.into_inner().into_affine().into_group()))
                    .collect();
                let mut g1_with_identity = g1_affine.clone();
                g1_with_identity[n / 2] = <$g1>::identity();
                let mut g2_with_identity = g2_affine.clone();
                g2_with_identity[n / 2] = <$g2>::identity();

                let mut group = c.benchmark_group(concat!("curves/", $label));
                group.sample_size(20);
                group.warm_up_time(Duration::from_millis(500));
                group.measurement_time(Duration::from_secs(2));
                group.bench_function("unit_msm_g1_1", |b| {
                    b.iter(|| <$g1>::msm(black_box(&g1_affine[..1]), black_box(&ones[..1])));
                });
                group.bench_function("unit_msm_g2_1", |b| {
                    b.iter(|| <$g2>::msm(black_box(&g2_affine[..1]), black_box(&ones[..1])));
                });
                group.bench_function("unit_msm_g1_1024", |b| {
                    b.iter(|| <$g1>::msm(black_box(&g1_affine), black_box(&ones)));
                });
                group.bench_function("unit_msm_g1_1024_id", |b| {
                    b.iter(|| <$g1>::msm(black_box(&g1_with_identity), black_box(&ones)));
                });
                group.bench_function("unit_msm_g2_1024", |b| {
                    b.iter(|| <$g2>::msm(black_box(&g2_affine), black_box(&ones)));
                });
                group.bench_function("unit_msm_g2_1024_id", |b| {
                    b.iter(|| <$g2>::msm(black_box(&g2_with_identity), black_box(&ones)));
                });
                group.finish();

                // Small batches with signed narrow scalars (-2 and 0..14) and
                // with full-width scalars, at and across the Straus cutoffs
                // (32 terms for G1, 24 for G2), against arkworks' `msm_u8` and
                // `msm_bigint_serial`. With `ark-ec/parallel`,
                // `msm_bigint_serial` still sorts the scalars and runs its
                // full-width windows on rayon, so it is not a one-thread baseline.
                let narrow: Vec<i64> = (0..128)
                    .map(|i| if i % 16 >= 14 { -2 } else { i % 16 })
                    .collect();
                let narrow_scalars: Vec<$jolt_fr> = narrow
                    .iter()
                    .map(|&v| {
                        let magnitude = <$jolt_fr>::from_u64(v.unsigned_abs());
                        if v < 0 {
                            -magnitude
                        } else {
                            magnitude
                        }
                    })
                    .collect();
                let full_bigints: Vec<_> = ark_scalars.iter().map(|s| s.into_bigint()).collect();
                let sizes = [8usize, 16, 17, 32, 33, 64, 128];
                let mut group = c.benchmark_group(concat!("curves/", $label));
                group.sample_size(20);
                group.warm_up_time(Duration::from_millis(300));
                group.measurement_time(Duration::from_secs(1));
                for n in sizes {
                    group.bench_with_input(BenchmarkId::new("narrow_msm_g1", n), &n, |b, &n| {
                        b.iter(|| {
                            <$g1>::msm(black_box(&g1_bases[..n]), black_box(&narrow_scalars[..n]))
                        });
                    });
                    group.bench_with_input(BenchmarkId::new("narrow_msm_g2", n), &n, |b, &n| {
                        b.iter(|| {
                            <$g2>::msm(black_box(&g2_bases[..n]), black_box(&narrow_scalars[..n]))
                        });
                    });
                    group.bench_with_input(BenchmarkId::new("full_msm_g1", n), &n, |b, &n| {
                        b.iter(|| <$g1>::msm(black_box(&g1_bases[..n]), black_box(&scalars[..n])));
                    });
                    group.bench_with_input(BenchmarkId::new("full_msm_g2", n), &n, |b, &n| {
                        b.iter(|| <$g2>::msm(black_box(&g2_bases[..n]), black_box(&scalars[..n])));
                    });
                }
                group.finish();

                // One 64-bit scalar (`one_u64`) among the signed narrow
                // scalars above, or one full-width scalar (`one_wide`) among
                // alternating 1 and -1, at sizes around the Straus and
                // parallel cutoffs.
                let one = <$jolt_fr>::from_u64(1);
                let with_last = |n: usize, last: $jolt_fr, unit: bool| -> Vec<$jolt_fr> {
                    let mut terms: Vec<$jolt_fr> = (0..n)
                        .map(|i| match (unit, i % 2) {
                            (true, 0) => one,
                            (true, _) => -one,
                            (false, _) => narrow_scalars[i % narrow_scalars.len()],
                        })
                        .collect();
                    terms[n - 1] = last;
                    terms
                };
                let wide_last = scalars[0];
                let u64_last = <$jolt_fr>::from_u64(0xd1b5_4a32_d192_ed03);
                let mut group = c.benchmark_group(concat!("curves/", $label));
                group.sample_size(20);
                group.warm_up_time(Duration::from_millis(300));
                group.measurement_time(Duration::from_secs(1));
                for n in [32usize, 128, 512] {
                    let one_u64 = with_last(n, u64_last, false);
                    let one_wide = with_last(n, wide_last, true);
                    group.bench_with_input(BenchmarkId::new("mixed_g1_one_u64", n), &n, |b, &n| {
                        b.iter(|| <$g1>::msm(black_box(&g1_bases[..n]), black_box(&one_u64)));
                    });
                    group.bench_with_input(
                        BenchmarkId::new("mixed_g1_one_wide", n),
                        &n,
                        |b, &n| {
                            b.iter(|| <$g1>::msm(black_box(&g1_bases[..n]), black_box(&one_wide)));
                        },
                    );
                }
                for n in [24usize, 128, 255] {
                    let one_u64 = with_last(n, u64_last, false);
                    let one_wide = with_last(n, wide_last, true);
                    group.bench_with_input(BenchmarkId::new("mixed_g2_one_u64", n), &n, |b, &n| {
                        b.iter(|| <$g2>::msm(black_box(&g2_bases[..n]), black_box(&one_u64)));
                    });
                    group.bench_with_input(
                        BenchmarkId::new("mixed_g2_one_wide", n),
                        &n,
                        |b, &n| {
                            b.iter(|| <$g2>::msm(black_box(&g2_bases[..n]), black_box(&one_wide)));
                        },
                    );
                }
                group.finish();

                let mut ark_group = c.benchmark_group(concat!("curves/", $ark_label));
                ark_group.sample_size(20);
                ark_group.warm_up_time(Duration::from_millis(300));
                ark_group.measurement_time(Duration::from_secs(1));
                for n in sizes {
                    let (g1_pos, g1_neg) = split_by_sign(&g1_ark_affs[..n], &narrow[..n]);
                    let (g2_pos, g2_neg) = split_by_sign(&g2_ark_affs[..n], &narrow[..n]);
                    ark_group.bench_with_input(BenchmarkId::new("narrow_msm_g1", n), &n, |b, _| {
                        b.iter(|| {
                            <$ark_g1>::msm_u8(black_box(&g1_pos.0), black_box(&g1_pos.1), true)
                                - <$ark_g1>::msm_u8(
                                    black_box(&g1_neg.0),
                                    black_box(&g1_neg.1),
                                    true,
                                )
                        });
                    });
                    ark_group.bench_with_input(BenchmarkId::new("narrow_msm_g2", n), &n, |b, _| {
                        b.iter(|| {
                            <$ark_g2>::msm_u8(black_box(&g2_pos.0), black_box(&g2_pos.1), true)
                                - <$ark_g2>::msm_u8(
                                    black_box(&g2_neg.0),
                                    black_box(&g2_neg.1),
                                    true,
                                )
                        });
                    });
                    ark_group.bench_with_input(
                        BenchmarkId::new("msm_bigint_serial_g1", n),
                        &n,
                        |b, &n| {
                            b.iter(|| {
                                <$ark_g1>::msm_bigint_serial(
                                    black_box(&g1_ark_affs[..n]),
                                    black_box(&full_bigints[..n]),
                                )
                            });
                        },
                    );
                    ark_group.bench_with_input(
                        BenchmarkId::new("msm_bigint_serial_g2", n),
                        &n,
                        |b, &n| {
                            b.iter(|| {
                                <$ark_g2>::msm_bigint_serial(
                                    black_box(&g2_ark_affs[..n]),
                                    black_box(&full_bigints[..n]),
                                )
                            });
                        },
                    );
                }
                ark_group.finish();
            }
        };
    }

    #[cfg(feature = "bn254")]
    use ark_bn254::{
        Bn254 as ArkBn254, Fq12 as Bn254ArkFq12, Fr as Bn254ArkFr, G1Projective as Bn254ArkG1,
        G2Projective as Bn254ArkG2,
    };
    #[cfg(feature = "bn254")]
    use jolt_crypto::{Bn254, Bn254G1, Bn254G2, Bn254GT};
    #[cfg(feature = "bn254")]
    use jolt_field::Fr;
    #[cfg(feature = "bn254")]
    bench_curve!(
        bench_bn254,
        "bn254",
        "bn254_ark",
        Bn254,
        Bn254G1,
        Bn254G2,
        Bn254GT,
        Fr,
        ArkBn254,
        Bn254ArkG1,
        Bn254ArkG2,
        Bn254ArkFq12,
        Bn254ArkFr
    );

    #[cfg(feature = "bls12-381")]
    use ark_bls12_381::{
        Bls12_381 as ArkBls12381, Fq12 as BlsArkFq12, Fr as BlsArkFr, G1Projective as BlsArkG1,
        G2Projective as BlsArkG2,
    };
    #[cfg(feature = "bls12-381")]
    use jolt_crypto::{Bls12381, Bls12381G1, Bls12381G2, Bls12381GT};
    #[cfg(feature = "bls12-381")]
    use jolt_field::Bls12381Fr;
    #[cfg(feature = "bls12-381")]
    bench_curve!(
        bench_bls12_381,
        "bls12_381",
        "bls12_381_ark",
        Bls12381,
        Bls12381G1,
        Bls12381G2,
        Bls12381GT,
        Bls12381Fr,
        ArkBls12381,
        BlsArkG1,
        BlsArkG2,
        BlsArkFq12,
        BlsArkFr
    );

    pub fn run_all(c: &mut Criterion) {
        #[cfg(feature = "bn254")]
        bench_bn254(c);
        #[cfg(feature = "bls12-381")]
        bench_bls12_381(c);
    }
}

#[cfg(any(feature = "bn254", feature = "bls12-381"))]
criterion::criterion_group!(benches, suite::run_all);
#[cfg(any(feature = "bn254", feature = "bls12-381"))]
criterion::criterion_main!(benches);

#[cfg(not(any(feature = "bn254", feature = "bls12-381")))]
fn main() {}
