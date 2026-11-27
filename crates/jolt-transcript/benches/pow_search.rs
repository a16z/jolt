//! Times public grinding on Keccak, including snapshot preparation, nonce
//! trials, and replay of the winning nonce on the transcript.

#![expect(clippy::unwrap_used, unused_results, reason = "benchmark")]

use criterion::{criterion_group, criterion_main, BatchSize, BenchmarkId, Criterion, Throughput};
#[cfg(feature = "parallel")]
use jolt_transcript::ParallelProverTranscript;
#[cfg(not(feature = "parallel"))]
use jolt_transcript::ProverTranscript;
use jolt_transcript::{protocol_tag, prover_transcript, Keccak, Transcript};

fn bench_public_grind(c: &mut Criterion) {
    let mut group = c.benchmark_group("public_grind");
    let session = protocol_tag(b"jolt/bench/pow-search");
    let seeds = [0u64, 1, 2, 3];
    group.sample_size(10);
    group.throughput(Throughput::Elements(seeds.len() as u64));

    for bits in 1..=20 {
        group.bench_with_input(BenchmarkId::new("Keccak", bits), &bits, |bench, &bits| {
            bench.iter_batched(
                || {
                    seeds.map(|seed| {
                        let mut prover = prover_transcript::<Keccak>(&session, &[0x82u8; 32]);
                        prover.append_bytes(&seed.to_le_bytes());
                        prover
                    })
                },
                |provers| {
                    provers.map(|mut prover| {
                        #[cfg(not(feature = "parallel"))]
                        let nonce = prover.public_grind(bits);
                        #[cfg(feature = "parallel")]
                        let nonce = prover.public_grind_parallel(bits);
                        (prover, nonce.unwrap().unwrap())
                    })
                },
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, bench_public_grind);
criterion_main!(benches);
