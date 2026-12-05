//! Known-answer test for the default Keccak transcript and digest tag.

#![cfg(all(feature = "transcript-keccak", not(feature = "keccak256-digests")))]
#![expect(clippy::unwrap_used, reason = "known-answer test")]

use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, Keccak, ProverTranscript, Transcript,
};

const SESSION: [u8; 32] = protocol_tag(b"jolt/transcript/vector");
const STATEMENT: &[u8; 5] = b"claim";
const BITS: u32 = 8;

fn prefix(transcript: &mut impl Transcript) {
    transcript.append(&0x0123_4567_89ab_cdefu64);
    transcript.append_values(&[4u64, 19]);
    transcript.append_bytes(b"public input");
}

#[test]
fn default_keccak_bytes_and_public_nonce_match_the_vector() {
    let mut prover = prover_transcript::<Keccak>(&SESSION, STATEMENT);
    prefix(&mut prover);
    let scalar: [u8; 8] = prover.verifier_message();
    let vector: Vec<[u8; 8]> = prover.verifier_messages_vec(3);
    let oracle = prover.verifier_message_oracle();
    let nonce = prover.public_grind(BITS).unwrap().unwrap();
    let mut check = [0; 8];
    oracle(&nonce.to_le_bytes(), &mut check);
    let tail: [u8; 16] = prover.verifier_message();

    assert_eq!(scalar, [0x4e, 0xdd, 0xbd, 0x12, 0x43, 0xc9, 0xff, 0x72]);
    assert_eq!(
        vector,
        [
            [0x80, 0x8b, 0x78, 0xfa, 0xe5, 0x1c, 0xad, 0xb0],
            [0x4a, 0xb1, 0xa2, 0x42, 0x5f, 0xc3, 0x37, 0x4e],
            [0x72, 0xa7, 0x31, 0xdb, 0xa8, 0x2e, 0xda, 0x00],
        ]
    );
    assert_eq!(nonce, 0x3c);
    assert_eq!(check, [0x00, 0xd2, 0x4e, 0x77, 0x13, 0x61, 0xac, 0x7b]);
    assert_eq!(
        tail,
        [
            0x3e, 0xf0, 0xdb, 0x48, 0x5d, 0xc7, 0xb1, 0xee, 0x87, 0xb2, 0xcc, 0x17, 0x2e, 0x07,
            0x0d, 0x64,
        ]
    );

    let mut verifier = verifier_transcript::<Keccak>(&SESSION, STATEMENT, &[]);
    prefix(&mut verifier);
    assert_eq!(verifier.verifier_message::<[u8; 8]>(), scalar);
    assert_eq!(verifier.verifier_messages_vec::<[u8; 8]>(3), vector);
    verifier.check_public_grind(BITS, Some(nonce)).unwrap();
    assert_eq!(verifier.verifier_message::<[u8; 16]>(), tail);
    verifier.check_eof().unwrap();
}
