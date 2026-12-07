//! Run with `RAYON_NUM_THREADS=16 cargo bench -p jolt-crypto --features bls12-381 --bench curve_routines`.
use std::hint::black_box;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use ark_bls12_381 as bls;
use ark_bn254 as bn;
use ark_ec::{AdditiveGroup, CurveGroup};
use ark_std::UniformRand;
use jolt_crypto::ec::{bls12_381, bn254};
use jolt_crypto::Bn254G1;
use jolt_optimizations as production;
use rand_chacha::ChaCha20Rng;
use rand_core::SeedableRng;
use rayon::prelude::*;

const SAMPLES: NonZeroUsize = NonZeroUsize::MIN.saturating_add(6);
const FOCUSED_SAMPLES: NonZeroUsize = NonZeroUsize::MIN.saturating_add(20);
const RATIO_FLOOR: f64 = 0.90;

fn measure<A, R>(setup: impl Fn() -> A, run: impl Fn(A) -> R) -> impl FnMut() -> Duration {
    move || {
        let input = black_box(setup());
        let start = Instant::now();
        let result = black_box(run(input));
        let elapsed = start.elapsed();
        drop(result);
        elapsed
    }
}

fn measure_repeated<R>(repeats: usize, run: impl Fn() -> R) -> impl FnMut() -> Duration {
    move || {
        let start = Instant::now();
        for _ in 0..repeats {
            drop(black_box(run()));
        }
        start.elapsed()
    }
}

#[expect(
    clippy::print_stdout,
    reason = "the benchmark reports its configuration and column labels"
)]
fn main() {
    use bls12_381::batch_addition as candidate;
    use bls12_381::glv as candidate_glv;
    use bn254::batch_addition as bn_prod;
    use bn254::glv as vendored;

    fn sum_affine<G: CurveGroup>(points: &[G::Affine], indices: &[usize]) -> G {
        indices.iter().fold(G::ZERO, |mut sum, &i| {
            sum += points[i];
            sum
        })
    }
    fn sum_projective<G: CurveGroup>(points: &[G], indices: &[usize]) -> G {
        indices.iter().map(|&i| points[i]).sum()
    }

    // Custom wall-clock harness, not Criterion: skip when invoked by Criterion CI flags.
    if std::env::args().any(|arg| arg == "--list" || arg == "--save-baseline") {
        return;
    }
    println!(
        "Rayon threads: {}. Median of {SAMPLES} samples in milliseconds ({FOCUSED_SAMPLES} for sparse scalars, 0/1-point repeated single-set rows, and the largest single-set sum). `<` marks an unrounded ratio below {RATIO_FLOOR:.2}.",
        rayon::current_num_threads()
    );
    println!("Routine                           Size      BN opt   BN plain    BLS opt  BLS plain   BN x  BLS x  Ratio   BN other");
    /// `times` holds one sample per round of `compare`, so it is non-empty.
    fn median_ms(mut times: Vec<Duration>) -> f64 {
        let middle = times.len() / 2;
        times.select_nth_unstable(middle).1.as_secs_f64() * 1e3
    }
    /// `required` holds `[bn, bn_plain, bls, bls_plain]`; `optional` is the `BN other` column.
    fn compare<'a>(
        name: &str,
        size: usize,
        sample_count: NonZeroUsize,
        mut required: [&'a mut dyn FnMut() -> Duration; 4],
        optional: Option<&'a mut dyn FnMut() -> Duration>,
    ) {
        let mut required_times: [Vec<Duration>; 4] =
            std::array::from_fn(|_| Vec::with_capacity(sample_count.get()));
        let mut optional_times = optional
            .as_ref()
            .map(|_| Vec::with_capacity(sample_count.get()));
        let mut slots: Vec<_> = required
            .iter_mut()
            .zip(&mut required_times)
            .map(|(run, times)| (&mut **run, times))
            .chain(optional.zip(optional_times.as_mut()))
            .collect();
        for (run, _) in &mut slots {
            let _ = run();
        }
        // Rotate the order to distribute the effects of scheduling and thermal drift.
        let slot_count = slots.len();
        for round in 0..sample_count.get() {
            let (before, from) = slots.split_at_mut(round % slot_count);
            for (run, times) in from.iter_mut().chain(before) {
                times.push(run());
            }
        }
        let [bn, bn_plain, bls, bls_plain] = required_times.map(median_ms);
        let bn_speedup = bn_plain / bn;
        let bls_speedup = bls_plain / bls;
        let ratio = bls_speedup / bn_speedup;
        let below_floor = if ratio < RATIO_FLOOR { '<' } else { ' ' };
        let bn_other = optional_times
            .map(median_ms)
            .map_or(String::new(), |ms| format!("{ms:.3}"));
        println!(
            "{name:32} {size:5} {bn:10.3} {bn_plain:10.3} {bls:10.3} {bls_plain:10.3}          {bn_speedup:6.2} {bls_speedup:6.2} {ratio:6.3}{below_floor} {bn_other:>10}"
        );
    }

    macro_rules! update {
        ($name:expr, $size:expr, $samples:expr, $bn:expr, $bls:expr, $bn_scalar:expr, $bls_scalar:expr, $production:expr, $candidate:expr, $vendored:expr, $plain:expr) => {{
            let bn_addends = $bn;
            let bls_addends = $bls;
            let bn_inputs = || $bn.iter().rev().copied().collect::<Vec<_>>();
            let bls_inputs = || $bls.iter().rev().copied().collect::<Vec<_>>();
            compare(
                $name,
                $size,
                $samples,
                [
                    &mut measure(bn_inputs, |mut v| {
                        $production(&mut v, bn_addends, $bn_scalar);
                        v
                    }),
                    &mut measure(bn_inputs, |mut v| {
                        v.par_iter_mut()
                            .zip(bn_addends)
                            .for_each(|(v, &a)| *v = $plain(*v, a, $bn_scalar));
                        v
                    }),
                    &mut measure(bls_inputs, |mut v| {
                        assert_eq!($candidate(&mut v, bls_addends, $bls_scalar), Ok(()));
                        v
                    }),
                    &mut measure(bls_inputs, |mut v| {
                        v.par_iter_mut()
                            .zip(bls_addends)
                            .for_each(|(v, &a)| *v = $plain(*v, a, $bls_scalar));
                        v
                    }),
                ],
                Some(&mut measure(bn_inputs, |mut v| {
                    $vendored(&mut v, bn_addends, $bn_scalar);
                    v
                })),
            );
        }};
    }

    let g1_routines = |bn_g1: &[bn::G1Projective],
                       bls_g1: &[bls::G1Projective],
                       bn_scalars: &[bn::Fr],
                       bls_scalars: &[bls::Fr],
                       suffix: &str,
                       samples: NonZeroUsize| {
        let size = bn_g1.len();
        let bn_scalar = bn_scalars[0];
        let bls_scalar = bls_scalars[0];
        compare(
            &format!("fixed_base_vector_msm_g1{suffix}"),
            size,
            samples,
            [
                &mut measure(
                    || (),
                    |()| production::fixed_base_vector_msm_g1(&bn_g1[0], bn_scalars),
                ),
                &mut measure(
                    || (),
                    |()| {
                        bn_scalars
                            .par_iter()
                            .map(|&s| bn_g1[0] * s)
                            .collect::<Vec<_>>()
                    },
                ),
                &mut measure(
                    || (),
                    |()| candidate_glv::fixed_base_vector_msm_g1(&bls_g1[0], bls_scalars),
                ),
                &mut measure(
                    || (),
                    |()| {
                        bls_scalars
                            .par_iter()
                            .map(|&s| bls_g1[0] * s)
                            .collect::<Vec<_>>()
                    },
                ),
            ],
            Some(&mut measure(
                || (),
                |()| vendored::glv_two::fixed_base_vector_msm_g1(&bn_g1[0], bn_scalars),
            )),
        );

        update!(
            &format!("vector_add_scalar_mul_g1{suffix}"),
            size,
            samples,
            bn_g1,
            bls_g1,
            bn_scalar,
            bls_scalar,
            production::vector_add_scalar_mul_g1_online,
            candidate_glv::vector_add_scalar_mul_g1_online,
            vendored::dory_g1::vector_add_scalar_mul_g1_online,
            |v, a, s| v + a * s
        );
        update!(
            &format!("vector_scalar_mul_add_g1{suffix}"),
            size,
            samples,
            bn_g1,
            bls_g1,
            bn_scalar,
            bls_scalar,
            |v: &mut [bn::G1Projective], a: &[_], s| {
                production::vector_scalar_mul_add_gamma_g1_online(v, s, a);
            },
            |v: &mut [bls::G1Projective], a: &[_], s| {
                candidate_glv::vector_scalar_mul_add_gamma_g1_online(v, s, a)
            },
            |v: &mut [bn::G1Projective], a: &[_], s| {
                vendored::dory_g1::vector_scalar_mul_add_gamma_g1_online(v, s, a);
            },
            |v, a, s| v * s + a
        );
    };

    let g2_routines = |bn_g2: &[bn::G2Projective],
                       bls_g2: &[bls::G2Projective],
                       bn_scalar: bn::Fr,
                       bls_scalar: bls::Fr,
                       suffix: &str,
                       samples: NonZeroUsize| {
        let size = bn_g2.len();
        update!(
            &format!("vector_add_scalar_mul_g2{suffix}"),
            size,
            samples,
            bn_g2,
            bls_g2,
            bn_scalar,
            bls_scalar,
            production::vector_add_scalar_mul_g2_online,
            candidate_glv::vector_add_scalar_mul_g2_online,
            vendored::dory_g2::vector_add_scalar_mul_g2_online,
            |v, a, s| v + a * s
        );
        update!(
            &format!("vector_scalar_mul_add_g2{suffix}"),
            size,
            samples,
            bn_g2,
            bls_g2,
            bn_scalar,
            bls_scalar,
            |v: &mut [bn::G2Projective], a: &[_], s| {
                production::vector_scalar_mul_add_gamma_g2_online(v, s, a);
            },
            |v: &mut [bls::G2Projective], a: &[_], s| {
                candidate_glv::vector_scalar_mul_add_gamma_g2_online(v, s, a)
            },
            |v: &mut [bn::G2Projective], a: &[_], s| {
                vendored::dory_g2::vector_scalar_mul_add_gamma_g2_online(v, s, a);
            },
            |v, a, s| v * s + a
        );

        compare(
            &format!("glv_four_scalar_mul{suffix}"),
            size,
            samples,
            [
                &mut measure(
                    || (),
                    |()| production::glv_four_scalar_mul_online(bn_scalar, bn_g2),
                ),
                &mut measure(
                    || (),
                    |()| bn_g2.par_iter().map(|&p| p * bn_scalar).collect::<Vec<_>>(),
                ),
                &mut measure(
                    || (),
                    |()| candidate_glv::glv_four_scalar_mul_online(bls_scalar, bls_g2),
                ),
                &mut measure(
                    || (),
                    |()| {
                        bls_g2
                            .par_iter()
                            .map(|&p| p * bls_scalar)
                            .collect::<Vec<_>>()
                    },
                ),
            ],
            Some(&mut measure(
                || (),
                |()| vendored::glv_four::glv_four_scalar_mul_online(bn_scalar, bn_g2),
            )),
        );
    };

    let mut rng = ChaCha20Rng::seed_from_u64(381);
    for log_size in [10, 12, 14] {
        let size = 1 << log_size;
        let bn_scalars: Vec<_> = (0..size).map(|_| bn::Fr::rand(&mut rng)).collect();
        let bls_scalars: Vec<_> = (0..size).map(|_| bls::Fr::rand(&mut rng)).collect();
        let bn_g1: Vec<_> = (0..size)
            .map(|_| bn::G1Projective::rand(&mut rng).double())
            .collect();
        let bls_g1: Vec<_> = (0..size)
            .map(|_| bls::G1Projective::rand(&mut rng).double())
            .collect();
        let bn_g2: Vec<_> = (0..size)
            .map(|_| bn::G2Projective::rand(&mut rng).double())
            .collect();
        let bls_g2: Vec<_> = (0..size)
            .map(|_| bls::G2Projective::rand(&mut rng).double())
            .collect();

        g1_routines(&bn_g1, &bls_g1, &bn_scalars, &bls_scalars, "", SAMPLES);
        g2_routines(&bn_g2, &bls_g2, bn_scalars[0], bls_scalars[0], "", SAMPLES);
        for scalar in [1u64, 3, 7, 17] {
            let bn_scalar = bn::Fr::from(scalar);
            let bls_scalar = bls::Fr::from(scalar);
            let suffix = format!(" [{scalar}]");
            let bn_scalars = vec![bn_scalar; size];
            let bls_scalars = vec![bls_scalar; size];
            g1_routines(
                &bn_g1,
                &bls_g1,
                &bn_scalars,
                &bls_scalars,
                &suffix,
                FOCUSED_SAMPLES,
            );
            g2_routines(
                &bn_g2,
                &bls_g2,
                bn_scalar,
                bls_scalar,
                &suffix,
                FOCUSED_SAMPLES,
            );
        }

        let bn: Vec<_> = (0..size)
            .map(|_| bn::G1Projective::rand(&mut rng).double())
            .collect();
        let bls: Vec<_> = (0..size)
            .map(|_| bls::G1Projective::rand(&mut rng).double())
            .collect();
        let wrapped: Vec<_> = bn.iter().copied().map(Bn254G1::from).collect();
        let bn_affine = bn::G1Projective::normalize_batch(&bn);
        let bls_affine = bls::G1Projective::normalize_batch(&bls);
        let indices: Vec<_> = (0..size).collect();
        let sets: Vec<_> = indices.chunks(16).map(<[_]>::to_vec).collect();

        if size == 1 << 12 {
            const REPEATS: usize = 65_536;
            let name = format!("batch_g1_additions [{REPEATS}x]");
            for size in [0, 1] {
                let indices = &indices[..size];
                compare(
                    &name,
                    size,
                    FOCUSED_SAMPLES,
                    [
                        &mut measure_repeated(REPEATS, || {
                            production::batch_g1_additions(
                                black_box(&bn_affine),
                                black_box(indices),
                            )
                        }),
                        &mut measure_repeated(REPEATS, || {
                            sum_affine::<bn::G1Projective>(
                                black_box(&bn_affine),
                                black_box(indices),
                            )
                            .into_affine()
                        }),
                        &mut measure_repeated(REPEATS, || {
                            let sum = candidate::batch_g1_additions(
                                black_box(&bls_affine),
                                black_box(indices),
                            );
                            assert!(sum.is_ok());
                            sum
                        }),
                        &mut measure_repeated(REPEATS, || {
                            sum_affine::<bls::G1Projective>(
                                black_box(&bls_affine),
                                black_box(indices),
                            )
                            .into_affine()
                        }),
                    ],
                    None,
                );
            }
        }

        compare(
            "batch_g1_additions",
            size,
            if size == 1 << 14 {
                FOCUSED_SAMPLES
            } else {
                SAMPLES
            },
            [
                &mut measure(
                    || (),
                    |()| production::batch_g1_additions(&bn_affine, &indices),
                ),
                &mut measure(
                    || (),
                    |()| sum_affine::<bn::G1Projective>(&bn_affine, &indices).into_affine(),
                ),
                &mut measure(
                    || (),
                    |()| {
                        let sum = candidate::batch_g1_additions(&bls_affine, &indices);
                        assert!(sum.is_ok());
                        sum
                    },
                ),
                &mut measure(
                    || (),
                    |()| sum_affine::<bls::G1Projective>(&bls_affine, &indices).into_affine(),
                ),
            ],
            None,
        );
        compare(
            "batch_g1_additions_multi",
            size,
            SAMPLES,
            [
                &mut measure(
                    || (),
                    |()| bn_prod::batch_g1_additions_multi(&wrapped, &sets),
                ),
                &mut measure(
                    || (),
                    |()| {
                        sets.iter()
                            .map(|set| sum_projective(&bn, set))
                            .collect::<Vec<_>>()
                    },
                ),
                &mut measure(
                    || (),
                    |()| {
                        let sums = candidate::batch_g1_additions_multi(&bls, &sets);
                        assert!(sums.is_ok());
                        sums
                    },
                ),
                &mut measure(
                    || (),
                    |()| {
                        sets.iter()
                            .map(|set| sum_projective(&bls, set))
                            .collect::<Vec<_>>()
                    },
                ),
            ],
            None,
        );
        compare(
            "batch_g1_add_multi_affine",
            size,
            SAMPLES,
            [
                &mut measure(
                    || (),
                    |()| bn_prod::batch_g1_additions_multi_affine(&bn_affine, &sets),
                ),
                &mut measure(
                    || (),
                    |()| {
                        let sums: Vec<_> = sets
                            .iter()
                            .map(|set| sum_affine::<bn::G1Projective>(&bn_affine, set))
                            .collect();
                        bn::G1Projective::normalize_batch(&sums)
                    },
                ),
                &mut measure(
                    || (),
                    |()| {
                        let sums = candidate::batch_g1_additions_multi_affine(&bls_affine, &sets);
                        assert!(sums.is_ok());
                        sums
                    },
                ),
                &mut measure(
                    || (),
                    |()| {
                        let sums: Vec<_> = sets
                            .iter()
                            .map(|set| sum_affine::<bls::G1Projective>(&bls_affine, set))
                            .collect();
                        bls::G1Projective::normalize_batch(&sums)
                    },
                ),
            ],
            Some(&mut measure(
                || (),
                |()| production::batch_g1_additions_multi(&bn_affine, &sets),
            )),
        );
    }
}
