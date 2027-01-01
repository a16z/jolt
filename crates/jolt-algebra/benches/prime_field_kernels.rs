use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use jolt_algebra::signed::S256;
#[cfg(feature = "bls12-381")]
use jolt_algebra::Bls12381Fr;
use jolt_algebra::Fr;
use jolt_algebra::{Accumulator, Field, WithAccumulator};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const SAMPLES: usize = 256;
const PRODUCTS: usize = 1 << 16;

fn bench_field<F: Field + WithAccumulator>(c: &mut Criterion, name: &str) {
    let mut rng = ChaCha20Rng::seed_from_u64(0x4a4f_4c54);
    let operands: Vec<_> = (0..PRODUCTS)
        .map(|_| (F::random(&mut rng), F::random(&mut rng)))
        .collect();
    let scalars: Vec<_> = (0..PRODUCTS)
        .map(|_| (rng.gen::<i16>(), S256::new(rng.gen(), rng.gen())))
        .collect();
    let integers: Vec<_> = (0..SAMPLES)
        .map(|_| (rng.gen::<u64>() | (1 << 63), rng.gen::<u128>() | (1 << 127)))
        .collect();

    let mut group = c.benchmark_group(name);
    let _ = group.throughput(Throughput::Elements(SAMPLES as u64));
    let _ = group.bench_function("mul", |b| {
        b.iter(|| {
            for &(a, d) in black_box(&operands[..SAMPLES]) {
                let _ = black_box(a * d);
            }
        });
    });
    let _ = group.bench_function("square", |b| {
        b.iter(|| {
            for &(a, _) in black_box(&operands[..SAMPLES]) {
                let _ = black_box(a.square());
            }
        });
    });
    let _ = group.bench_function("inverse", |b| {
        b.iter(|| {
            for &(a, _) in black_box(&operands[..SAMPLES]) {
                let _ = black_box(a.inverse());
            }
        });
    });
    let _ = group.bench_function("mul_u64", |b| {
        b.iter(|| {
            for (&(a, _), &(n, _)) in black_box(&operands[..SAMPLES])
                .iter()
                .zip(black_box(&integers))
            {
                let _ = black_box(a.mul_u64(n));
            }
        });
    });
    let _ = group.bench_function("mul_u128", |b| {
        b.iter(|| {
            for (&(a, _), &(_, n)) in black_box(&operands[..SAMPLES])
                .iter()
                .zip(black_box(&integers))
            {
                let _ = black_box(a.mul_u128(n));
            }
        });
    });
    let _ = group.bench_function("from_u64_small", |b| {
        b.iter(|| {
            for &(n, _) in black_box(&integers) {
                let _ = black_box(F::from_u64(n & 1023));
            }
        });
    });
    let _ = group.bench_function("from_u64_large", |b| {
        b.iter(|| {
            for &(n, _) in black_box(&integers) {
                let _ = black_box(F::from_u64(n));
            }
        });
    });

    let _ = group.throughput(Throughput::Elements(PRODUCTS as u64));
    let _ = group.bench_function("wide_fmadd_reduce", |b| {
        b.iter(|| {
            let mut acc = F::Accumulator::default();
            for &(a, d) in black_box(&operands) {
                acc.fmadd(a, d);
            }
            let _ = black_box(acc.reduce());
        });
    });
    let _ = group.bench_function("small_scalar_fmadd_reduce", |b| {
        b.iter(|| {
            let mut acc = F::SmallScalarAccumulator::default();
            for (&(a, _), &(scalar, _)) in black_box(&operands).iter().zip(black_box(&scalars)) {
                acc.fmadd_i64(a, i64::from(scalar));
            }
            let _ = black_box(acc.reduce());
        });
    });
    let _ = group.bench_function("signed_product_fmadd_reduce", |b| {
        b.iter(|| {
            let mut acc = F::SignedProductAccumulator::default();
            for (&(a, _), (_, scalar)) in black_box(&operands).iter().zip(black_box(&scalars)) {
                acc.fmadd_s256(a, scalar);
            }
            let _ = black_box(acc.reduce());
        });
    });
    group.finish();
}

fn prime_fields(c: &mut Criterion) {
    bench_field::<Fr>(c, "bn254");
    #[cfg(feature = "bls12-381")]
    bench_field::<Bls12381Fr>(c, "bls12-381");
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(30)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = prime_fields
}
criterion_main!(benches);
