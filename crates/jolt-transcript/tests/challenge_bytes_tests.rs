//! `ChallengeBytes<N>`: raw-byte challenges drawn through `FieldTranscript`.

#![cfg(feature = "transcript-keccak")]
#![expect(clippy::unwrap_used, reason = "tests")]

use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, ChallengeBytes, ChallengeCodec,
    ChallengeSetSize, FieldTranscript, ProverTranscript, MAX_CHALLENGE_BYTES,
};
use spongefish::instantiations::Keccak;

const SESSION: [u8; 32] = protocol_tag(b"jolt/challenge-bytes/v1");
const INSTANCE: [u8; 32] = [0x5a; 32];

#[test]
fn squeezes_whole_words() {
    assert_eq!(ChallengeBytes::<24>::challenge_bytes(1), Some(24));
    assert_eq!(ChallengeBytes::<24>::challenge_bytes(3), Some(72));
    assert_eq!(ChallengeBytes::<3>::challenge_bytes(1), Some(8));
    assert_eq!(ChallengeBytes::<3>::challenge_bytes(3), Some(16));
    assert_eq!(ChallengeBytes::<0>::challenge_bytes(5), Some(0));
    assert_eq!(ChallengeBytes::<16>::challenge_bytes(usize::MAX), None);
}

#[test]
fn reports_two_to_the_eight_n_values() {
    assert_eq!(
        ChallengeBytes::<1>::CHALLENGE_SET_SIZE,
        ChallengeSetSize::power_of_two(8)
    );
    assert_eq!(
        ChallengeBytes::<24>::CHALLENGE_SET_SIZE,
        ChallengeSetSize::power_of_two(192)
    );
    assert_eq!(
        ChallengeBytes::<32>::CHALLENGE_SET_SIZE,
        ChallengeSetSize::power_of_two(256)
    );
    assert_eq!(
        ChallengeBytes::<40>::CHALLENGE_SET_SIZE,
        ChallengeSetSize::power_of_two(256)
    );
}

#[test]
fn decodes_the_squeezed_bytes_unchanged() {
    let tape: Vec<u8> = (0u8..16).collect();
    assert_eq!(
        ChallengeBytes::<3>::decode_challenge(&tape[..8]),
        Some(ChallengeBytes([0, 1, 2]))
    );
    assert_eq!(
        ChallengeBytes::<3>::decode_challenges(&tape, 3).unwrap(),
        vec![
            ChallengeBytes([0, 1, 2]),
            ChallengeBytes([3, 4, 5]),
            ChallengeBytes([6, 7, 8]),
        ]
    );
    // Wrong tape lengths are rejected rather than truncated or padded.
    assert!(ChallengeBytes::<3>::decode_challenge(&tape[..3]).is_none());
    assert!(ChallengeBytes::<3>::decode_challenges(&tape[..8], 3).is_none());
    assert_eq!(
        ChallengeBytes::<0>::decode_challenges(&[], 2).unwrap(),
        vec![ChallengeBytes([]), ChallengeBytes([])]
    );
}

#[test]
fn prover_and_verifier_draw_the_same_bytes() {
    let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    prover.send(&BytesMsg(b"before".to_vec()));
    let one = FieldTranscript::<ChallengeBytes<24>>::challenge(&mut prover).unwrap();
    let many = FieldTranscript::<ChallengeBytes<5>>::challenge_vector(&mut prover, 3).unwrap();
    prover.send(&BytesMsg(b"after".to_vec()));
    let tail: [u8; 32] = prover.verifier_message();

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, &INSTANCE, prover.narg_string());
    assert_eq!(verifier.prover_message::<BytesMsg>().unwrap().0, b"before");
    assert_eq!(
        FieldTranscript::<ChallengeBytes<24>>::challenge(&mut verifier).unwrap(),
        one
    );
    assert_eq!(
        FieldTranscript::<ChallengeBytes<5>>::challenge_vector(&mut verifier, 3).unwrap(),
        many
    );
    assert_eq!(verifier.prover_message::<BytesMsg>().unwrap().0, b"after");
    assert_eq!(verifier.verifier_message::<[u8; 32]>(), tail);
    verifier.check_eof().unwrap();
}

/// A challenge is the raw squeeze: drawing `ChallengeBytes<24>` leaves the
/// transcript exactly where squeezing 24 bytes would.
#[test]
fn a_challenge_is_the_raw_squeeze() {
    let mut drawn = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    let challenge = FieldTranscript::<ChallengeBytes<24>>::challenge(&mut drawn).unwrap();
    let mut squeezed = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    let raw: [u8; 24] = squeezed.verifier_message();
    assert_eq!(challenge.0, raw);
    assert_eq!(
        drawn.verifier_message::<[u8; 8]>(),
        squeezed.verifier_message::<[u8; 8]>()
    );
}

#[test]
fn oversized_messages_fail_before_the_sponge() {
    let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    let len = MAX_CHALLENGE_BYTES / 8 + 1;
    assert!(FieldTranscript::<ChallengeBytes<8>>::challenge_vector(&mut prover, len).is_err());
}

/// The prover's search oracle and the verifier see the same bytes, so a
/// condition the prover checks on oracle output holds for the drawn challenge.
#[cfg(feature = "prover-grinding")]
#[test]
fn the_search_oracle_sees_the_drawn_bytes() {
    let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    prover.send(&BytesMsg(b"before".to_vec()));
    let oracle = prover.verifier_message_oracle();
    let mut predicted = [0u8; 24];
    oracle(&[], &mut predicted);
    let drawn = FieldTranscript::<ChallengeBytes<24>>::challenge(&mut prover).unwrap();
    assert_eq!(drawn.0, predicted);
}
