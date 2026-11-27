#![cfg(feature = "transcript-keccak")]
#![expect(clippy::unwrap_used, reason = "tests")]

use std::cell::Cell;

use jolt_transcript::{
    grind_bits_for_loss, protocol_tag, prover_transcript, session_id, verifier_transcript,
    BytesMsg, Encoding, FieldTranscript, Keccak, ProverTranscript, RuntimePrimeChallenge,
    UniformBytes, VerifierState, VerifierTranscript, RUNTIME_PRIME_WIDE_BYTES,
};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface};

const PERSONALIZATION: [u8; 32] = protocol_tag(b"jolt/test/personalized-keccak");

#[derive(Clone)]
struct ExternalSponge(Keccak);

impl DuplexSpongeInterface for ExternalSponge {
    type U = u8;

    fn absorb(&mut self, input: &[u8]) -> &mut Self {
        let _ = self.0.absorb(input);
        self
    }

    fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
        let _ = self.0.squeeze(output);
        self
    }
}

impl DuplexSpongeInit for ExternalSponge {
    fn init(session_id: &[u8; 32]) -> Self {
        let mut sponge = Keccak::init(session_id);
        let _ = sponge.absorb(&PERSONALIZATION);
        Self(sponge)
    }
}

// SAFETY: The fixed personalization extends Keccak's session prefix. Cloning,
// absorption, and squeezing preserve the underlying duplex behavior.
unsafe impl UniformBytes for ExternalSponge {}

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
        }
    }
}

#[cfg(all(feature = "prover-grinding", feature = "parallel"))]
#[test]
fn non_sync_sponge_can_send_and_grind() {
    use jolt_transcript::{ProverInit, ProverState};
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

    let session = protocol_tag(b"jolt/local-sponge-pow-test");
    let statement = [0x42u8; 32];
    let message = BytesMsg(b"commitment");
    let bits = 10;
    let mut prover = ProverState::<LocalSponge>::init(&session, &statement);
    prover.send(&message);
    prover.grind(bits).unwrap();

    let mut verifier =
        verifier_transcript::<LocalSponge>(&session, &statement, prover.narg_string());
    assert_eq!(
        verifier.prover_message::<BytesMsg>().unwrap().as_slice(),
        message.as_slice()
    );
    verifier.check_grind(bits).unwrap();
    verifier.check_eof().unwrap();
}
