#![expect(
    unused_results,
    reason = "criterion's builder methods return values the benches discard"
)]
#![expect(
    clippy::unwrap_used,
    reason = "benchmarks and tests unwrap successful PCS operations"
)]

//! Dory benchmarks. BN254 groups keep their historical names; BLS12-381
//! groups (feature `bls12-381`) carry a `bls12_381_` prefix.
//!
//! `DORY_BENCH_LOG_SIZES` (comma-separated `log2` sizes, default `4,8,12`)
//! sets the polynomial sizes of the size-indexed groups.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

#[cfg(feature = "bls12-381")]
use jolt_crypto::Bls12381;
#[cfg(feature = "bn254")]
use jolt_crypto::Bn254;
use jolt_crypto::HomomorphicCommitment;
use jolt_dory::{DoryCommitmentOf, DoryCurve, DorySchemeOf};
use jolt_field::Field;
use jolt_openings::{
    AdditivelyHomomorphic, CommitmentScheme, StreamingCommitment, VerifierCommitmentScheme,
    VerifierZkOpeningScheme, ZkOpeningScheme,
};
use jolt_poly::{OneHotPolynomial, Polynomial};
use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};
use rand_chacha::ChaCha20Rng;
use rand_core::{RngCore, SeedableRng};

#[expect(clippy::expect_used, reason = "a malformed size list is a usage error")]
fn log_sizes() -> Vec<usize> {
    std::env::var("DORY_BENCH_LOG_SIZES").map_or_else(
        |_| vec![4, 8, 12],
        |sizes| {
            sizes
                .split(',')
                .map(|size| size.trim().parse().expect("DORY_BENCH_LOG_SIZES entry"))
                .collect()
        },
    )
}

fn bench_setup_prover<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}setup_prover"));
    for num_vars in log_sizes() {
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter(|| DorySchemeOf::<C>::setup_prover(nv));
            },
        );
    }
    group.finish();
}

fn bench_commit<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}commit"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        Polynomial::<C::ScalarField>::random(nv, &mut rng)
                    },
                    |poly| DorySchemeOf::<C>::commit(poly.evaluations(), &setup),
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_open<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}open"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        let poly = Polynomial::<C::ScalarField>::random(nv, &mut rng);
                        let point: Vec<C::ScalarField> = (0..nv)
                            .map(|_| <C::ScalarField as Field>::random(&mut rng))
                            .collect();
                        let eval = poly.evaluate(&point);
                        (poly, point, eval)
                    },
                    |(poly, point, eval)| {
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-open"), b"");
                        DorySchemeOf::<C>::open(&poly, &point, eval, &setup, None, &mut transcript)
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_verify<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}verify"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&setup);
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        let poly = Polynomial::<C::ScalarField>::random(nv, &mut rng);
                        let point: Vec<C::ScalarField> = (0..nv)
                            .map(|_| <C::ScalarField as Field>::random(&mut rng))
                            .collect();
                        let eval = poly.evaluate(&point);
                        let (commitment, _) =
                            DorySchemeOf::<C>::commit(poly.evaluations(), &setup).unwrap();
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-verify"), b"");
                        let proof = DorySchemeOf::<C>::open(
                            &poly,
                            &point,
                            eval,
                            &setup,
                            None,
                            &mut transcript,
                        )
                        .unwrap();
                        (commitment, point, eval, proof)
                    },
                    |(commitment, point, eval, proof)| {
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-verify"), b"");
                        DorySchemeOf::<C>::verify(
                            &commitment,
                            &point,
                            eval,
                            &proof,
                            &verifier_setup,
                            &mut transcript,
                        )
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_streaming_commit<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}streaming_commit"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let sigma = num_vars.div_ceil(2);
        let num_cols = 1usize << sigma;

        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        Polynomial::<C::ScalarField>::random(nv, &mut rng)
                    },
                    |poly| {
                        let mut partial = DorySchemeOf::<C>::begin(&setup);
                        for row in poly.evaluations().chunks(num_cols) {
                            DorySchemeOf::<C>::feed(&mut partial, row, &setup);
                        }
                        DorySchemeOf::<C>::finish(partial, &setup)
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_combine<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}combine"));
    for num_vars in [4, 8] {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let mut rng = ChaCha20Rng::seed_from_u64(0);
        let poly_a = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let poly_b = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let (commit_a, _) = DorySchemeOf::<C>::commit(poly_a.evaluations(), &setup).unwrap();
        let (commit_b, _) = DorySchemeOf::<C>::commit(poly_b.evaluations(), &setup).unwrap();
        let s_a = <C::ScalarField as Field>::random(&mut rng);
        let s_b = <C::ScalarField as Field>::random(&mut rng);

        group.bench_with_input(BenchmarkId::from_parameter(num_vars), &num_vars, |b, _| {
            b.iter(|| {
                DoryCommitmentOf::<C>::combine(&[commit_a.clone(), commit_b.clone()], &[s_a, s_b])
            });
        });
    }
    group.finish();
}

fn bench_combine_hints<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}combine_hints"));
    for &batch_size in &[2usize, 8, 32] {
        let num_vars = 12;
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let mut rng = ChaCha20Rng::seed_from_u64(0);

        let hints_and_scalars: Vec<_> = (0..batch_size)
            .map(|_| {
                let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
                let (_, hint) = DorySchemeOf::<C>::commit(poly.evaluations(), &setup).unwrap();
                (hint, <C::ScalarField as Field>::random(&mut rng))
            })
            .collect();
        let hints: Vec<_> = hints_and_scalars.iter().map(|(h, _)| h.clone()).collect();
        let scalars: Vec<C::ScalarField> = hints_and_scalars.iter().map(|(_, s)| *s).collect();

        group.bench_with_input(
            BenchmarkId::from_parameter(batch_size),
            &batch_size,
            |b, _| {
                b.iter_batched(
                    || hints.clone(),
                    |hs| DorySchemeOf::<C>::combine_hints(hs, &scalars),
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_open_zk<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}open_zk"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        let poly = Polynomial::<C::ScalarField>::random(nv, &mut rng);
                        let point: Vec<C::ScalarField> = (0..nv)
                            .map(|_| <C::ScalarField as Field>::random(&mut rng))
                            .collect();
                        let eval = poly.evaluate(&point);
                        let (_, hint) = <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(
                            poly.evaluations(),
                            &setup,
                        )
                        .unwrap();
                        (poly, point, eval, hint)
                    },
                    |(poly, point, eval, hint)| {
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-open-zk"), b"");
                        DorySchemeOf::<C>::open_zk(
                            &poly,
                            &point,
                            eval,
                            &setup,
                            hint,
                            &mut transcript,
                        )
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_verify_zk<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}verify_zk"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&setup);
        group.bench_with_input(
            BenchmarkId::from_parameter(num_vars),
            &num_vars,
            |b, &nv| {
                b.iter_batched(
                    || {
                        let mut rng = ChaCha20Rng::seed_from_u64(0);
                        let poly = Polynomial::<C::ScalarField>::random(nv, &mut rng);
                        let point: Vec<C::ScalarField> = (0..nv)
                            .map(|_| <C::ScalarField as Field>::random(&mut rng))
                            .collect();
                        let eval = poly.evaluate(&point);
                        let (commitment, hint) = <DorySchemeOf<C> as ZkOpeningScheme>::commit_zk(
                            poly.evaluations(),
                            &setup,
                        )
                        .unwrap();
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-verify-zk"), b"");
                        let (proof, _eval_com, _blind) = DorySchemeOf::<C>::open_zk(
                            &poly,
                            &point,
                            eval,
                            &setup,
                            hint,
                            &mut transcript,
                        )
                        .unwrap();
                        (commitment, point, proof)
                    },
                    |(commitment, point, proof)| {
                        let mut transcript =
                            prover_transcript::<Blake2b512>(&protocol_tag(b"bench-verify-zk"), b"");
                        DorySchemeOf::<C>::verify_zk(
                            &commitment,
                            &point,
                            &proof,
                            &verifier_setup,
                            &mut transcript,
                        )
                    },
                    criterion::BatchSize::SmallInput,
                );
            },
        );
    }
    group.finish();
}

fn bench_commit_one_hot<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    let mut group = c.benchmark_group(format!("{prefix}commit_one_hot"));
    for num_vars in log_sizes() {
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        // `OneHotPolynomial` indices are `u8`, so `k` stops at 256.
        let k = 1usize << (num_vars / 2).min(8);
        let num_rows = (1usize << num_vars) / k;
        group.bench_with_input(BenchmarkId::from_parameter(num_vars), &num_vars, |b, _| {
            b.iter_batched(
                || {
                    let mut rng = ChaCha20Rng::seed_from_u64(0);
                    let indices: Vec<Option<u8>> = (0..num_rows)
                        .map(|_| Some((rng.next_u32() as usize % k) as u8))
                        .collect();
                    OneHotPolynomial::new(k, indices)
                },
                |poly| DorySchemeOf::<C>::commit(&poly, &setup),
                criterion::BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

fn bench_curve<C: DoryCurve>(c: &mut Criterion, prefix: &str) {
    bench_setup_prover::<C>(c, prefix);
    bench_commit::<C>(c, prefix);
    bench_commit_one_hot::<C>(c, prefix);
    bench_open::<C>(c, prefix);
    bench_verify::<C>(c, prefix);
    bench_streaming_commit::<C>(c, prefix);
    bench_combine::<C>(c, prefix);
    bench_combine_hints::<C>(c, prefix);
    bench_open_zk::<C>(c, prefix);
    bench_verify_zk::<C>(c, prefix);
}

fn bench_all(c: &mut Criterion) {
    #[cfg(feature = "bn254")]
    bench_curve::<Bn254>(c, "");
    #[cfg(feature = "bls12-381")]
    bench_curve::<Bls12381>(c, "bls12_381_");
}

criterion_group!(benches, bench_all);
criterion_main!(benches);
