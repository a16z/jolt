//! Proof of work on the transcript sponge, as a standalone step.

#![expect(clippy::unwrap_used, reason = "tests")]

use jolt_field::{CanonicalBytes, F8};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, Blake2b512, BytesMsg, PoseidonSponge,
    PowSponge, ProverTranscript, VerifierTranscript, MAX_POW_BITS,
};
use jolt_transcript::{sponge_checks, FieldTranscript};
use spongefish::{instantiations::Keccak, DuplexSpongeInit, DuplexSpongeInterface};

#[path = "support/pow.rs"]
mod support;

use support::{decode, leb128, passes, prover, send_nonce, verifier, word};

fn bytes(values: &[F8]) -> Vec<u8> {
    let mut out = vec![0u8; values.len()];
    for (value, byte) in values.iter().zip(out.as_chunks_mut::<1>().0) {
        value.to_bytes_le(byte);
    }
    out
}

/// Rebuilds the step by hand from the layout: the nonce as one prover
/// message (canonical LEB128 on the wire, a `u64` word absorbed), then eight
/// check bytes with the low `bits` bits zero. `F8` decodes raw bytes from a
/// squeeze padded to a word, so the challenge message drawn next is the first
/// `n` of the next `ceil(n / 8)` squeezed words. The nonce must be the least
/// one that passes.
fn manual_check(bits: u32, n: usize) {
    let mut jolt = prover();
    let start = jolt.narg_string().len();
    ProverTranscript::grind(&mut jolt, bits).unwrap();
    let nonce = jolt.narg_string()[start..].to_vec();
    let values = FieldTranscript::<F8>::challenge_vector(&mut jolt, n).unwrap();
    let tail: [u8; 8] = jolt.verifier_message();
    let value = decode(&nonce);
    assert_eq!(nonce, leb128(value), "bits {bits}");
    assert!(value < 1 << (bits + 7), "bits {bits}");

    let mut manual = prover();
    send_nonce(&mut manual, value);
    let check: [u8; 8] = manual.verifier_message();
    assert!(passes(bits, &check), "bits {bits}");
    let mut expected = vec![0u8; n.div_ceil(8) * 8];
    for byte in &mut expected {
        *byte = manual.verifier_message();
    }
    expected.truncate(n);
    assert_eq!(bytes(&values), expected, "bits {bits}, n {n}");
    assert_eq!(manual.verifier_message::<[u8; 8]>(), tail);
    assert_eq!(manual.narg_string(), jolt.narg_string());

    let base = prover();
    for smaller in 0..value {
        let mut probe = base.duplex_sponge_state.clone();
        let mut check = [0u8; 8];
        let _ = probe.absorb(&word(smaller)).squeeze(&mut check);
        assert!(
            !passes(bits, &check),
            "nonce {smaller} also passes at bits {bits}"
        );
    }

    let mut verifier = verifier(jolt.narg_string());
    VerifierTranscript::check_grind(&mut verifier, bits).unwrap();
    let read = FieldTranscript::<F8>::challenge_vector(&mut verifier, n).unwrap();
    assert_eq!(read, values);
    assert_eq!(verifier.verifier_message::<[u8; 8]>(), tail);
    verifier.check_eof().unwrap();
}

#[test]
fn layout_matches_the_manual_transcript() {
    for bits in [1, 7, 8, 9, 16] {
        for n in [0, 1, 5, 32, 200] {
            manual_check(bits, n);
        }
    }
}

#[test]
fn every_sponge_grinds_and_rejects_forgeries() {
    sponge_checks::<Keccak>();
    sponge_checks::<Blake2b512>();
    sponge_checks::<PoseidonSponge>();
}

#[test]
fn zero_bits_does_nothing() {
    let mut plain = prover();
    let mut pow = prover();
    ProverTranscript::grind(&mut pow, 0).unwrap();
    assert_eq!(pow.narg_string(), plain.narg_string());
    assert_eq!(
        pow.verifier_message::<[u8; 16]>(),
        plain.verifier_message::<[u8; 16]>()
    );

    let narg = prover().narg_string().to_vec();
    let mut plain = verifier(&narg);
    let mut pow = verifier(&narg);
    VerifierTranscript::check_grind(&mut pow, 0).unwrap();
    assert_eq!(
        pow.verifier_message::<[u8; 16]>(),
        plain.verifier_message::<[u8; 16]>()
    );
}

#[test]
fn verifier_message_oracle_matches_sending_then_squeezing_and_leaves_the_transcript() {
    let mut live = prover();
    let search = ProverTranscript::verifier_message_oracle(&live);
    let mut probed = [0u8; 200];
    search(b"candidate-012345", &mut probed);

    // One prover message of the candidate's bytes, absorbed in one call.
    let mut sent = prover();
    sent.send(b"candidate-012345");
    assert_eq!(sent.verifier_message::<[u8; 200]>(), probed);

    let mut untouched = prover();
    assert_eq!(live.narg_string(), untouched.narg_string());
    assert_eq!(
        live.verifier_message::<[u8; 16]>(),
        untouched.verifier_message::<[u8; 16]>()
    );
}

/// The prover sends the least accepted nonce in its canonical encoding, so a
/// smaller nonce, a non-canonical encoding and a truncated nonce all fail,
/// and each failure poisons the verifier.
#[test]
fn rejects_smaller_non_canonical_and_truncated_nonces() {
    let bits = 16;
    let start = prover().narg_string().len();
    let mut prover = prover();
    ProverTranscript::grind(&mut prover, bits).unwrap();
    let narg = prover.narg_string().to_vec();
    let (prefix, nonce) = narg.split_at(start);
    let value = decode(nonce);
    assert!(
        value > 1,
        "pick another session if the least nonce is small"
    );

    let forged = |encoding: &[u8]| [prefix, encoding].concat();
    let mut rejected = [0, value / 2, value - 1]
        .map(|smaller| forged(&leb128(smaller)))
        .to_vec();
    // The same nonce with a trailing zero byte.
    let mut padded = nonce.to_vec();
    *padded.last_mut().unwrap() |= 0x80;
    padded.push(0);
    rejected.push(forged(&padded));
    for cut in 1..=nonce.len() {
        rejected.push(narg[..narg.len() - cut].to_vec());
    }
    for forged in rejected {
        let mut verifier = verifier(&forged);
        assert!(VerifierTranscript::check_grind(&mut verifier, bits).is_err());
        assert!(verifier.check_eof().is_err());
    }
}

#[test]
fn rejects_unsupported_difficulties_before_touching_the_sponge() {
    for bits in [MAX_POW_BITS + 1, u32::MAX] {
        let mut prover = prover();
        let before = prover.narg_string().len();
        assert!(ProverTranscript::grind(&mut prover, bits).is_err());
        assert_eq!(prover.narg_string().len(), before);
        let mut untouched = self::prover();
        assert_eq!(
            prover.verifier_message::<[u8; 16]>(),
            untouched.verifier_message::<[u8; 16]>()
        );

        let narg = self::prover().narg_string().to_vec();
        let mut verifier = verifier(&narg);
        assert!(VerifierTranscript::check_grind(&mut verifier, bits).is_err());
        let mut fresh = self::verifier(&narg);
        assert_eq!(
            verifier.verifier_message::<[u8; 16]>(),
            fresh.verifier_message::<[u8; 16]>()
        );
        assert!(verifier.check_eof().is_err());
    }
}

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// Grinds at `bits` after a fixed prefix and checks the nonce's NARG bytes,
/// the public nonce and the 32 bytes squeezed next against pinned values,
/// for both the NARG and the public form of the step.
fn golden<H: DuplexSpongeInit<U = u8> + PowSponge>(bits: u32, narg_nonce: &str, next: &str) {
    use jolt_transcript::Transcript;

    let session = protocol_tag(b"jolt/pow/vectors/v1");
    let start = || {
        let mut prover = prover_transcript::<H>(&session, b"statement");
        prover.send(&BytesMsg(b"before".to_vec()));
        prover
    };
    let (narg_nonce, next) = (unhex(narg_nonce), unhex(next));

    let mut prover = start();
    let offset = prover.narg_string().len();
    ProverTranscript::grind(&mut prover, bits).unwrap();
    assert_eq!(prover.narg_string()[offset..], narg_nonce, "bits {bits}");
    assert_eq!(
        prover.verifier_message::<[u8; 32]>()[..],
        next,
        "bits {bits}"
    );
    let narg = prover.narg_string().to_vec();
    let mut verifier = verifier_transcript::<H>(&session, b"statement", &narg);
    let _ = verifier.prover_message::<BytesMsg>().unwrap();
    VerifierTranscript::check_grind(&mut verifier, bits).unwrap();
    assert_eq!(verifier.verifier_message::<[u8; 32]>()[..], next);
    verifier.check_eof().unwrap();

    let mut public = start();
    let nonce = ProverTranscript::public_grind(&mut public, bits).unwrap();
    assert_eq!(nonce, Some(decode(&narg_nonce)), "bits {bits}");
    assert_eq!(
        public.verifier_message::<[u8; 32]>()[..],
        next,
        "bits {bits}"
    );
    let mut checked = start();
    checked.check_public_grind(bits, nonce).unwrap();
    assert_eq!(checked.verifier_message::<[u8; 32]>()[..], next);
}

#[cfg_attr(
    feature = "keccak256-digests",
    ignore = "pinned for SHA3-256 digests; keccak256-digests changes the session identifier"
)]
/// Pinned proofs of work, recorded when the cap was 25 bits with a `u32`
/// nonce. Raising the cap to 57 bits with a `u64` nonce must leave every
/// proof at 25 bits or fewer byte-identical, so these must never change.
#[test]
fn proofs_below_the_old_cap_are_pinned() {
    golden::<Keccak>(
        1,
        "01",
        "6e4fe197c703d9eefacec5b04b3de131bb4bb7d0be04e3b823afe062ee757d79",
    );
    golden::<Keccak>(
        9,
        "9601",
        "d7eeaec7d6506aebe60594fdde2d17b9cd20e314efaf1b88290d9c1987095698",
    );
    golden::<Keccak>(
        16,
        "cf10",
        "7fc406f9a14c9d44b7f31b02949e1bcedaabd985ca19cde57fde896ca8d75300",
    );
    golden::<Keccak>(
        18,
        "cf10",
        "7fc406f9a14c9d44b7f31b02949e1bcedaabd985ca19cde57fde896ca8d75300",
    );
    golden::<Blake2b512>(
        8,
        "27",
        "245b8f4362b2f535fbe6d082d48411f9bac2f0b3c84714461249d61e2759f686",
    );
    golden::<Blake2b512>(
        12,
        "27",
        "245b8f4362b2f535fbe6d082d48411f9bac2f0b3c84714461249d61e2759f686",
    );
    golden::<PoseidonSponge>(
        6,
        "ba01",
        "9a34afc198d2655a0adebf24dd29cb2602ad809773612100b5b565c1dbfc4a10",
    );
    golden::<PoseidonSponge>(
        11,
        "b541",
        "775eef584f43c79fdd35fcaf2ff8f1e1fc8f074ce6b3cc137488fabf6f5808b8",
    );
}

/// A nonce of `2^32` or more, past the old `u32` range, is in range from 26
/// bits on and is absorbed as its full `u64` word: the verifier accepts it
/// exactly when the check bytes after that word pass. Out of range, at 25
/// bits, it is rejected whatever its check bytes.
#[test]
fn public_nonces_past_u32_are_absorbed_as_full_words() {
    use jolt_transcript::Transcript;

    let search = ProverTranscript::verifier_message_oracle(&prover());
    let check = |value: u64| {
        let mut check = [0u8; 8];
        search(&word(value), &mut check);
        check
    };
    // Nonces whose check passes at 1 bit and, separately, fails at 1 bit.
    let pass = (1u64 << 32..1 << 33)
        .find(|&value| passes(1, &check(value)))
        .unwrap();
    let fail = (1u64 << 32..1 << 33)
        .find(|&value| !passes(1, &check(value)))
        .unwrap();
    for bits in [26, MAX_POW_BITS] {
        for nonce in [pass, fail, u64::MAX >> (MAX_POW_BITS - bits)] {
            let mut verifier = prover();
            assert_eq!(
                verifier.check_public_grind(bits, Some(nonce)).is_ok(),
                passes(bits, &check(nonce)),
                "bits {bits}, nonce {nonce}"
            );
        }
        // The word's high half reaches the sponge.
        assert_ne!(check(pass), check(pass & u64::from(u32::MAX)));
    }
    let mut verifier = prover();
    assert!(verifier.check_public_grind(25, Some(1 << 32)).is_err());
    let mut verifier = prover();
    assert!(verifier.check_public_grind(26, Some(1 << 33)).is_err());
}

#[test]
fn custom_search_checks_the_native_sponge_and_resumes_after_a_match() {
    use jolt_transcript::{evaluate_candidate, search, search_suffix, SpongePow};

    let base = prover();
    let prepared = base.duplex_sponge_state.prepare_pow();
    let mut native = prover();
    let pow = SpongePow::new(5).unwrap();
    let candidates = |nonce| {
        let mut check = [0; 8];
        evaluate_candidate(&prepared, &word(nonce), &mut check);
        u64::from_le_bytes(check)
    };

    let least = native.public_grind(5).unwrap().unwrap();
    assert_eq!(search(pow, &candidates), Some(least));
    assert_eq!(pow.search_prepared(&prepared), Some(least));
    assert_eq!(prepared.search_pow(5), Some(least));
    let (second, count) = search_suffix(pow, &candidates, least + 1);
    let second = second.unwrap();
    assert!(second > least);
    assert_eq!(count, second - least);
    for nonce in least + 1..second {
        assert!(!passes(5, &candidates(nonce).to_le_bytes()));
    }
    assert!(passes(5, &candidates(second).to_le_bytes()));
    assert_eq!(
        search_suffix(pow, &candidates, pow.last_nonce() + 1),
        (None, 0)
    );
}

#[test]
fn custom_search_returns_the_least_match_from_batched_evaluation() {
    use jolt_transcript::{search, search_suffix, Candidates, SpongePow};

    struct Batch;

    impl Candidates for Batch {
        fn batch<const N: usize>(&self, start: u64, last: u64, bits: u32) -> (Option<u64>, u64) {
            assert!(N > 1);
            assert_eq!(bits, 10);
            let candidates: Vec<_> = (start..=last).take(N).collect();
            let passing = candidates
                .iter()
                .rev()
                .copied()
                .filter(|value| [9, 23, 57].contains(value))
                .min();
            (passing, N as u64)
        }
    }

    let pow = SpongePow::new(10).unwrap();
    assert_eq!(search(pow, &Batch), Some(9));
    let (nonce, count) = search_suffix(pow, &Batch, 10);
    assert_eq!(nonce, Some(23));
    assert!(count >= 14);
}

#[test]
fn public_submitted_check_accepts_a_later_nonce_and_rejects_invalid_submissions() {
    use jolt_transcript::Transcript;

    const BITS: u32 = 5;
    let base = prover();
    let mut grinder = prover();
    let least = grinder.public_grind(BITS).unwrap().unwrap();
    let oracle = base.verifier_message_oracle();
    let matches = |nonce| {
        let mut check = [0; 8];
        oracle(&word(nonce), &mut check);
        passes(BITS, &check)
    };
    let end = 1 << (BITS + 7);
    let later = (least + 1..end).find(|&nonce| matches(nonce)).unwrap();
    let bad = (0..end).find(|&nonce| !matches(nonce)).unwrap();
    let beyond = (end..2 * end).find(|&nonce| matches(nonce)).unwrap();
    let narg = base.narg_string();
    let mut accepted = verifier(narg);
    accepted
        .check_submitted_public_grind(BITS, Some(later))
        .unwrap();
    let mut expected = [0; 24];
    oracle(&word(later), &mut expected);
    assert_eq!(
        accepted.verifier_message::<[u8; 16]>(),
        *expected.last_chunk::<16>().unwrap()
    );
    accepted.check_eof().unwrap();

    for (bits, nonce) in [
        (BITS, None),
        (BITS, Some(bad)),
        (BITS, Some(beyond)),
        (0, Some(0)),
        (MAX_POW_BITS + 1, Some(0)),
        (u32::MAX, None),
    ] {
        let mut rejected = verifier(narg);
        assert!(rejected.check_submitted_public_grind(bits, nonce).is_err());
        assert!(rejected.check_eof().is_err());
    }

    let mut unchanged = verifier(narg);
    unchanged.check_submitted_public_grind(0, None).unwrap();
    assert_eq!(
        unchanged.verifier_message::<[u8; 16]>(),
        verifier(narg).verifier_message::<[u8; 16]>()
    );
    unchanged.check_eof().unwrap();
}

#[cfg(feature = "test-utils")]
#[test]
fn regrinding_cannot_be_used_as_a_checked_transcript() {
    use jolt_transcript::{CheckedTranscript, RegrindingTranscript};

    trait AmbiguousIfChecked<A> {
        fn marker() {}
    }
    impl<T> AmbiguousIfChecked<()> for T {}
    impl<T: CheckedTranscript> AmbiguousIfChecked<u8> for T {}

    <RegrindingTranscript<Keccak> as AmbiguousIfChecked<_>>::marker();
}

#[cfg(feature = "test-utils")]
#[test]
fn regrinding_can_replay_but_submitted_check_uses_the_proofs_nonce() {
    use jolt_transcript::{RegrindingTranscript, Transcript};

    let bits = 5;
    let mut native = prover();
    let oracle = native.verifier_message_oracle();
    let bad = (0u64..128)
        .find(|&nonce| {
            let mut check = [0; 8];
            oracle(&word(nonce), &mut check);
            !passes(bits, &check)
        })
        .unwrap();

    let mut regrinding = RegrindingTranscript::new(prover());
    assert!(regrinding
        .check_submitted_public_grind(bits, Some(bad))
        .is_err());

    let mut regrinding = RegrindingTranscript::new(prover());
    regrinding.check_public_grind(bits, Some(bad)).unwrap();
    let _ = native.public_grind(bits).unwrap();
    assert_eq!(
        regrinding.sponge().clone().squeeze_array::<16>(),
        native.verifier_message::<[u8; 16]>()
    );
}

#[test]
fn submitted_check_handles_arbitrary_difficulties_and_nonce_words() {
    use jolt_transcript::{SpongePow, Transcript};

    let base = prover();
    let oracle = base.verifier_message_oracle();
    let mut state = 0xc858_6d1c_c94d_3251u64;
    for _ in 0..256 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        for bits in [(state >> 32) as u32, state as u32 % 64] {
            let in_range = (1..=MAX_POW_BITS).contains(&bits);
            assert_eq!(SpongePow::new(bits).is_some(), in_range);
            for nonce in [None, Some(state), Some(state % 256)] {
                let expected = if in_range {
                    nonce.is_some_and(|nonce| {
                        let mut check = [0; 8];
                        oracle(&nonce.to_le_bytes(), &mut check);
                        u128::from(nonce) < (1u128 << (bits + 7)) && passes(bits, &check)
                    })
                } else {
                    bits == 0 && nonce.is_none()
                };
                let mut proof = verifier(base.narg_string());
                assert_eq!(
                    proof.check_submitted_public_grind(bits, nonce).is_ok(),
                    expected
                );
                assert_eq!(proof.check_eof().is_ok(), expected);
            }
        }
    }
}
