#![cfg(feature = "transcript-keccak")]
#![expect(clippy::unwrap_used, reason = "tests")]

use std::cell::Cell;

use jolt_transcript::{
    grind_bits_for_loss, protocol_tag, prover_transcript, session_id, verifier_transcript,
    BytesMsg, Encoding, FieldTranscript, Keccak, ProverTranscript, RuntimePrimeChallenge,
    UniformBytes, VerifierState, VerifierTranscript, RUNTIME_PRIME_WIDE_BYTES,
};
#[cfg(feature = "prover-grinding")]
use jolt_transcript::{PowSponge, SpongePow};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

const PERSONALIZATION: [u8; 32] = protocol_tag(b"jolt/test/personalized-keccak");

#[derive(Clone)]
struct ExternalSponge {
    duplex: Keccak,
    #[cfg(feature = "prover-grinding")]
    search: Search,
}

#[cfg(feature = "prover-grinding")]
#[derive(Clone, Copy)]
enum Search {
    Default,
    Return(u64),
}

impl DuplexSpongeInterface for ExternalSponge {
    type U = u8;

    fn absorb(&mut self, input: &[u8]) -> &mut Self {
        let _ = self.duplex.absorb(input);
        self
    }

    fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
        #[cfg(all(
            feature = "prover-grinding",
            feature = "parallel",
            target_has_atomic = "64"
        ))]
        workers::record_squeeze();
        let _ = self.duplex.squeeze(output);
        self
    }
}

impl DuplexSpongeInit for ExternalSponge {
    fn init(session_id: &[u8; 32]) -> Self {
        let mut sponge = Keccak::init(session_id);
        let _ = sponge.absorb(&PERSONALIZATION);
        Self {
            duplex: sponge,
            #[cfg(feature = "prover-grinding")]
            search: Search::Default,
        }
    }
}

// SAFETY: The fixed personalization extends Keccak's session prefix. Cloning,
// absorption, and squeezing preserve the underlying duplex behavior.
unsafe impl UniformBytes for ExternalSponge {}

// SAFETY: The underlying Keccak state and both cursors are cloned by value.
#[cfg(feature = "prover-grinding")]
unsafe impl PowSponge for ExternalSponge {
    fn search_pow_with(
        &self,
        pow: SpongePow,
        fallback: impl FnOnce(SpongePow, Self) -> Option<u64>,
    ) -> Option<u64> {
        match self.search {
            Search::Default => fallback(pow, self.prepare_pow()),
            // Deliberately inject a candidate to exercise live validation.
            Search::Return(nonce) => Some(nonce),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct Challenge(u32);

thread_local! {
    static MODULUS: Cell<u32> = const { Cell::new(257) };
}

impl RuntimePrimeChallenge for Challenge {
    fn modulus() -> u128 {
        u128::from(MODULUS.get())
    }

    fn from_le_bytes_wide(bytes: &[u8; RUNTIME_PRIME_WIDE_BYTES]) -> Self {
        let modulus = MODULUS.get();
        Self(
            bytes
                .iter()
                .rev()
                .fold(0, |acc, &byte| (acc * 256 + u32::from(byte)) % modulus),
        )
    }
}

#[test]
fn external_sponge_draws_matching_challenges() {
    MODULUS.set(257);
    let session = protocol_tag(b"jolt/external-sponge-test");
    let statement = [0x42u8; 32];
    let commitment = BytesMsg(b"commitment");

    let mut sponge = Keccak::init(session_id().as_bytes());
    let _ = sponge.absorb(&PERSONALIZATION);
    let _ = sponge.absorb(&session);
    let _ = sponge.absorb(BytesMsg(&statement).encode().as_ref());
    let _ = sponge.absorb(commitment.encode().as_ref());
    let expected = Challenge::from_le_bytes_wide(&sponge.squeeze_array());
    let tape = sponge.squeeze_array::<80>();
    let (first, second) = tape.split_first_chunk::<40>().unwrap();
    let second: &[u8; 40] = second.try_into().unwrap();
    let first = Challenge::from_le_bytes_wide(first);
    let second = Challenge::from_le_bytes_wide(second);
    assert_ne!(first, second);
    let expected_vector = [first, second];

    let mut prover = prover_transcript::<ExternalSponge>(&session, &statement);
    prover.send(&commitment);
    let challenge: Challenge = prover.challenge().unwrap();
    assert_eq!(challenge, expected);
    let challenges: Vec<Challenge> = prover.challenge_vector(2).unwrap();
    assert_eq!(challenges, expected_vector);

    let mut verifier =
        verifier_transcript::<ExternalSponge>(&session, &statement, prover.narg_string());
    let message: BytesMsg = verifier.prover_message().unwrap();
    assert_eq!(message.as_slice(), commitment.as_slice());
    let challenge: Challenge = verifier.challenge().unwrap();
    assert_eq!(challenge, expected);
    let challenges: Vec<Challenge> = verifier.challenge_vector(2).unwrap();
    assert_eq!(challenges, expected_vector);
    VerifierTranscript::check_eof(verifier).unwrap();
}

#[test]
fn verifier_prices_work_from_each_proofs_modulus() {
    let session = protocol_tag(b"jolt/runtime-prime-pricing-test");
    let loss = 65;
    let security_bits = 6;
    let target = u128::from(loss) << security_bits;

    for prime in [257u32, 263] {
        MODULUS.set(prime);
        let mut verifier =
            verifier_transcript::<ExternalSponge>(&session, &prime.to_le_bytes(), &[]);
        let challenge_set =
            <VerifierState<'_, ExternalSponge> as FieldTranscript<Challenge>>::challenge_set();
        let bits = grind_bits_for_loss(loss, challenge_set, security_bits).unwrap();

        assert!(u128::from(prime) << bits >= target, "prime={prime}");
        assert!(
            bits == 0 || u128::from(prime) << (bits - 1) < target,
            "prime={prime}"
        );
        let challenge: Challenge = verifier.challenge().unwrap();
        assert!(challenge.0 < prime);
        VerifierTranscript::check_eof(verifier).unwrap();
    }
}

// keep: (e) both public grind entry points validate a backend's nonce on the live sponge.
#[cfg(feature = "prover-grinding")]
#[test]
fn public_grind_checks_the_backend_nonce() {
    use jolt_transcript::Transcript;

    let session = protocol_tag(b"jolt/backend-public-nonce-test");
    let statement = [0x42u8; 32];
    let bits = 4;
    let mut stock = prover_transcript::<ExternalSponge>(&session, &statement);
    let least = stock.public_grind(bits).unwrap().unwrap();
    let next = stock.verifier_message::<[u8; 16]>();
    let last = SpongePow::new(bits).unwrap().last_nonce();
    let invalid = (0..=last)
        .find(|&nonce| {
            verifier_transcript::<ExternalSponge>(&session, &statement, &[])
                .check_public_grind(bits, Some(nonce))
                .is_err()
        })
        .unwrap();
    // Find a passing predicate outside the canonical range by evaluating
    // the same word absorb and squeeze without the range check.
    let out_of_range = (last + 1..=2 * last)
        .find(|&nonce| {
            let mut verifier = verifier_transcript::<ExternalSponge>(&session, &statement, &[]);
            verifier.append(&nonce);
            u64::from_le_bytes(verifier.verifier_message::<[u8; 8]>()).trailing_zeros() >= bits
        })
        .unwrap();

    for direct in [true, false] {
        for (candidate, expected) in [(least, Some(least)), (invalid, None), (out_of_range, None)] {
            let mut prover = prover_transcript::<ExternalSponge>(&session, &statement);
            prover.duplex_sponge_state.search = Search::Return(candidate);
            let result = if direct {
                prover.public_grind(bits)
            } else {
                FieldTranscript::<Challenge>::grind_public_nonce(&mut prover, bits)
            };
            if let Some(nonce) = expected {
                assert_eq!(result.unwrap(), Some(nonce));
                assert_eq!(prover.verifier_message::<[u8; 16]>(), next);
            } else {
                assert!(result.is_err());
            }
        }
    }
}

#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
#[test]
fn external_sponge_parallel_grind_matches_sequential() {
    use jolt_transcript::{ParallelProverTranscript, Transcript};
    use rayon::ThreadPoolBuilder;

    let sequential = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let parallel = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let session = protocol_tag(b"jolt/external-sponge-pow-test");
    let statement = [0x42u8; 32];

    for prefix in [&[][..], &[0x57; 8], &[0x81; 136]] {
        for bits in [4, 10, 13] {
            let grind = |parallel| {
                let mut prover = prover_transcript::<ExternalSponge>(&session, &statement);
                let _: [u8; 8] = prover.verifier_message();
                prover.append_bytes(prefix);
                if parallel {
                    prover.grind_parallel(bits).unwrap();
                } else {
                    prover.grind(bits).unwrap();
                }
                let narg = prover.narg_string().to_vec();
                let next: [u8; 16] = prover.verifier_message();
                (narg, next)
            };
            let (narg, next) = parallel.install(|| grind(true));
            assert_eq!(sequential.install(|| grind(false)), (narg.clone(), next));

            let mut verifier = verifier_transcript::<ExternalSponge>(&session, &statement, &narg);
            let _: [u8; 8] = verifier.verifier_message();
            verifier.append_bytes(prefix);
            VerifierTranscript::check_grind(&mut verifier, bits).unwrap();
            assert_eq!(verifier.verifier_message::<[u8; 16]>(), next);
            VerifierTranscript::check_eof(verifier).unwrap();

            let commitment = BytesMsg(b"commitment");
            let grind_public = |parallel| {
                let mut prover = prover_transcript::<ExternalSponge>(&session, &statement);
                let _: [u8; 8] = prover.verifier_message();
                prover.append_bytes(prefix);
                prover.send(&commitment);
                let narg_len = prover.narg_string().len();
                let nonce = if parallel {
                    FieldTranscript::<Challenge>::grind_public_nonce(&mut prover, bits).unwrap()
                } else {
                    prover.public_grind(bits).unwrap()
                };
                assert!(nonce.is_some());
                assert_eq!(prover.narg_string().len(), narg_len);
                let next: [u8; 16] = prover.verifier_message();
                (nonce, prover.narg_string().to_vec(), next)
            };
            let (nonce, narg, next) = parallel.install(|| grind_public(true));
            assert_eq!(
                sequential.install(|| grind_public(false)),
                (nonce, narg.clone(), next)
            );

            let mut verifier = verifier_transcript::<ExternalSponge>(&session, &statement, &narg);
            let _: [u8; 8] = verifier.verifier_message();
            verifier.append_bytes(prefix);
            assert_eq!(
                verifier.prover_message::<BytesMsg>().unwrap().as_slice(),
                commitment.as_slice()
            );
            verifier.check_public_grind(bits, nonce).unwrap();
            assert_eq!(verifier.verifier_message::<[u8; 16]>(), next);
            VerifierTranscript::check_eof(verifier).unwrap();
        }
    }
}

#[cfg(all(
    feature = "prover-grinding",
    feature = "parallel",
    target_has_atomic = "64"
))]
mod workers {
    use super::{protocol_tag, prover_transcript, Challenge, ExternalSponge, FieldTranscript};
    use rayon::ThreadPoolBuilder;
    use std::cell::OnceCell;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Duration;

    #[derive(Default)]
    struct SqueezeWorkers {
        seen: Mutex<u8>,
        changed: Condvar,
    }

    thread_local! {
        static WORKERS: OnceCell<Arc<SqueezeWorkers>> = const { OnceCell::new() };
    }

    pub(super) fn record_squeeze() {
        WORKERS.with(|workers| {
            let Some(workers) = workers.get() else {
                return;
            };
            let mut seen = workers.seen.lock().unwrap();
            let first = *seen == 0;
            *seen |= 1 << rayon::current_thread_index().unwrap();
            if first {
                // Require a second worker before the first trial can finish
                // and the caller can replay the winning nonce.
                let (seen, _) = workers
                    .changed
                    .wait_timeout_while(seen, Duration::from_secs(5), |seen| seen.count_ones() < 2)
                    .unwrap();
                let multiple_workers = seen.count_ones() > 1;
                drop(seen);
                assert!(
                    multiple_workers,
                    "no second worker entered the nonce search"
                );
            } else {
                workers.changed.notify_one();
            }
        });
    }

    #[test]
    fn field_grind_squeezes_on_multiple_workers() {
        let workers = Arc::new(SqueezeWorkers::default());
        let pool_workers = Arc::clone(&workers);
        let pool = ThreadPoolBuilder::new()
            .num_threads(4)
            .start_handler(move |_| {
                WORKERS.with(|workers| {
                    assert!(workers.set(Arc::clone(&pool_workers)).is_ok());
                });
            })
            .build()
            .unwrap();
        let session = protocol_tag(b"jolt/field-pow-workers");
        let mut prover = prover_transcript::<ExternalSponge>(&session, &[0x42u8; 32]);
        let nonce = pool
            .install(|| FieldTranscript::<Challenge>::grind_public_nonce(&mut prover, 13).unwrap());
        assert!(nonce.is_some());
        assert_ne!(*workers.seen.lock().unwrap(), 0, "no nonce trial observed");
    }
}

#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
#[test]
fn non_sync_sponge_can_send_and_grind() {
    use jolt_transcript::{ProverInit, ProverState, Transcript};
    use std::cell::RefCell;

    #[derive(Clone)]
    struct LocalSponge(RefCell<ExternalSponge>);

    impl DuplexSpongeInterface for LocalSponge {
        type U = u8;

        fn absorb(&mut self, input: &[u8]) -> &mut Self {
            let _ = self.0.get_mut().absorb(input);
            self
        }

        fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
            let _ = self.0.get_mut().squeeze(output);
            self
        }
    }

    impl DuplexSpongeInit for LocalSponge {
        fn init(session_id: &[u8; 32]) -> Self {
            Self(RefCell::new(ExternalSponge::init(session_id)))
        }
    }

    // SAFETY: Cloning the RefCell copies its inner Keccak state and cursors.
    unsafe impl PowSponge for LocalSponge {}

    let session = protocol_tag(b"jolt/local-sponge-pow-test");
    let statement = [0x42u8; 32];
    let message = BytesMsg(b"commitment");
    let bits = 10;
    let mut prover = ProverState::<LocalSponge>::init(&session, &statement);
    prover.send(&message);
    prover.grind(bits).unwrap();
    let nonce = prover.public_grind(bits).unwrap();

    let mut verifier =
        verifier_transcript::<LocalSponge>(&session, &statement, prover.narg_string());
    assert_eq!(
        verifier.prover_message::<BytesMsg>().unwrap().as_slice(),
        message.as_slice()
    );
    verifier.check_grind(bits).unwrap();
    verifier.check_public_grind(bits, nonce).unwrap();
    verifier.check_eof().unwrap();
}

#[test]
fn stock_keccak_draws_for_a_modulus_read_from_the_statement() {
    use num_bigint::BigUint;

    let session = protocol_tag(b"jolt/runtime-prime-draw");
    for statement in [257u32.to_le_bytes(), 263u32.to_le_bytes()] {
        let prime = u32::from_le_bytes(statement);
        MODULUS.set(prime);
        let mut raw = verifier_transcript::<Keccak>(&session, &statement, &[]);
        let tape: [u8; RUNTIME_PRIME_WIDE_BYTES] = raw.verifier_message();
        let expected = BigUint::from_bytes_le(&tape) % prime;

        let mut prover = prover_transcript::<Keccak>(&session, &statement);
        let mut verifier = verifier_transcript::<Keccak>(&session, &statement, &[]);
        let from_prover: Challenge = prover.challenge().unwrap();
        let from_verifier: Challenge = verifier.challenge().unwrap();
        assert_eq!(BigUint::from(from_prover.0), expected);
        assert_eq!(from_verifier, from_prover);
        verifier.check_eof().unwrap();
    }
}
