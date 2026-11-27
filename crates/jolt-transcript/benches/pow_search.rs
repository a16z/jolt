//! Measures proof-of-work search from fixed public transcripts.
//! Run `cargo bench -p jolt-transcript --features prover-grinding,parallel --bench pow_search -- --threads 4`.
//! Use `--threads 1` for the sequential search. The rate uses the length of
//! the prefix through each match. Parallel workers may try additional nonces.

use jolt_transcript::{protocol_tag, prover_transcript, Keccak, ProverTranscript, Transcript};
use rayon::ThreadPoolBuilder;
use std::{
    error::Error,
    hint::black_box,
    io::{self, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn Error + Send + Sync>> {
    let mut threads = 4;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--bench" => (),
            "--threads" => threads = args.next().ok_or("missing thread count")?.parse()?,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    if threads == 0 {
        return Err("thread count must be positive".into());
    }

    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    let session = protocol_tag(b"jolt/bench/pow-search");
    pool.install(|| {
        let mut output = io::stdout().lock();
        for bits in 1..=20 {
            let repeats = if bits <= 8 { 128 } else { 1 };
            for sample in 0..3 {
                let provers = (0..repeats)
                    .flat_map(|_| 0u64..4)
                    .map(|seed| {
                        let mut prover = prover_transcript::<Keccak>(&session, &[0x82u8; 32]);
                        prover.append_bytes(&seed.to_le_bytes());
                        prover
                    })
                    .collect::<Vec<_>>();
                let mut nonces = Vec::with_capacity(provers.len());
                let start = Instant::now();
                for mut prover in provers {
                    let nonce = prover.public_grind(bits)?.ok_or("missing nonce")?;
                    nonces.push(black_box(nonce));
                }
                let elapsed_ns = start.elapsed().as_nanos();
                let prefix_attempts: u64 = nonces.iter().map(|&nonce| nonce + 1).sum();
                writeln!(
                    output,
                    "{{\"bits\":{bits},\"threads\":{threads},\"sample\":{sample},\"elapsed_ns\":{elapsed_ns},\"prefix_attempts\":{prefix_attempts},\"nonces\":{nonces:?}}}"
                )?;
            }
        }
        Ok(())
    })
}
