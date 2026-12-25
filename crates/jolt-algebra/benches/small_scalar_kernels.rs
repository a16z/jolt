use std::hint::black_box;
use std::time::Duration;

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
#[cfg(feature = "bls12-381")]
use jolt_algebra::Bls12381Fr;
use jolt_algebra::{Accumulator, Field, Fr, WithAccumulator};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;

const TERMS: usize = 1 << 16;
const BUCKET_TERMS: usize = 8;

#[inline(never)]
fn accumulate<F, T>(inputs: &[T], update: impl Fn(&mut F::SmallScalarAccumulator, &T)) -> F
where
    F: Field + WithAccumulator,
{
    let mut acc = F::SmallScalarAccumulator::default();
    for input in inputs {
        update(&mut acc, input);
    }
    acc.reduce()
}

fn bench_field<F: Field + WithAccumulator>(criterion: &mut Criterion, name: &str) {
    let mut field_rng = ChaCha20Rng::seed_from_u64(0x4a4f_4c54);
    let mut scalar_rng = ChaCha20Rng::seed_from_u64(0x5343_414c);
    let values: Vec<F> = (0..TERMS).map(|_| F::random(&mut field_rng)).collect();
    let u32s: Vec<_> = values
        .iter()
        .map(|&x| (x, scalar_rng.gen::<u32>()))
        .collect();
    let split: Vec<_> = values
        .iter()
        .map(|&x| (x, x.mul_pow_2(32), scalar_rng.gen::<u64>()))
        .collect();
    let positive: Vec<_> = values
        .iter()
        .map(|&x| (x, scalar_rng.gen_range(1i64..1 << 20)))
        .collect();
    let negative: Vec<_> = positive.iter().map(|&(x, scalar)| (x, -scalar)).collect();
    let signed: Vec<_> = positive
        .iter()
        .map(|&(x, scalar)| (x, if scalar_rng.gen() { scalar } else { -scalar }))
        .collect();
    let buckets: Vec<_> = positive
        .as_chunks::<BUCKET_TERMS>()
        .0
        .iter()
        .map(|terms| {
            let mut acc = F::SmallScalarAccumulator::default();
            for &(x, scalar) in terms {
                acc.fmadd_i64(x, scalar);
            }
            acc
        })
        .collect();

    let mut group = criterion.benchmark_group(name);
    let _ = group.throughput(Throughput::Elements(TERMS as u64));
    let _ = group.bench_function("fmadd_u32", |b| {
        b.iter(|| {
            black_box(accumulate::<F, _>(black_box(&u32s), |acc, &(x, scalar)| {
                acc.fmadd_u64(x, u64::from(scalar));
            }))
        });
    });
    let _ = group.bench_function("fmadd_u64_split", |b| {
        b.iter(|| {
            black_box(accumulate::<F, _>(
                black_box(&split),
                |acc, &(x, shifted, scalar)| {
                    acc.fmadd_u64(shifted, scalar >> 32);
                    acc.fmadd_u64(x, scalar & 0xffff_ffff);
                },
            ))
        });
    });
    for (label, inputs) in [
        ("fmadd_i64_positive", &positive),
        ("fmadd_i64_negative", &negative),
        ("fmadd_i64_mixed", &signed),
    ] {
        let _ = group.bench_function(label, |b| {
            b.iter(|| {
                black_box(accumulate::<F, _>(
                    black_box(inputs),
                    |acc, &(x, scalar)| acc.fmadd_i64(x, scalar),
                ))
            });
        });
    }
    let _ = group.bench_function("add", |b| {
        b.iter(|| black_box(accumulate::<F, _>(black_box(&values), |acc, &x| acc.add(x))));
    });
    let _ = group.bench_function("reduce_every_3", |b| {
        b.iter(|| {
            let mut sum = F::zero();
            for terms in black_box(&signed).chunks(3) {
                let mut acc = F::SmallScalarAccumulator::default();
                for &(x, scalar) in terms {
                    acc.fmadd_i64(x, scalar);
                }
                sum += acc.reduce();
            }
            black_box(sum)
        });
    });
    let _ = group.throughput(Throughput::Elements(buckets.len() as u64));
    let _ = group.bench_function("merge_8", |b| {
        b.iter(|| {
            black_box(accumulate::<F, _>(black_box(&buckets), |acc, &bucket| {
                acc.merge(bucket);
            }))
        });
    });
    group.finish();
}

fn fields(criterion: &mut Criterion) {
    bench_field::<Fr>(criterion, "bn254_small");
    #[cfg(feature = "bls12-381")]
    bench_field::<Bls12381Fr>(criterion, "bls12-381_small");
}

criterion_group! {
    name = benches;
    config = Criterion::default()
        .sample_size(40)
        .warm_up_time(Duration::from_secs(1))
        .measurement_time(Duration::from_secs(2));
    targets = fields
}
criterion_main!(benches);
