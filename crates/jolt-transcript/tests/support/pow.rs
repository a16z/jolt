use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, Keccak, ProverState,
    ProverTranscript,
};
use spongefish::{DuplexSpongeInterface, VerifierState};

const SESSION: [u8; 32] = protocol_tag(b"jolt/pow/v1");
const INSTANCE: [u8; 32] = [0x24; 32];

pub(super) fn prover() -> ProverState<Keccak> {
    let mut prover = prover_transcript::<Keccak>(&SESSION, &INSTANCE);
    prover.send(&BytesMsg(b"before".to_vec()));
    prover
}

pub(super) fn verifier(narg: &[u8]) -> VerifierState<'_, Keccak> {
    let mut verifier = verifier_transcript::<Keccak>(&SESSION, &INSTANCE, narg);
    assert_eq!(verifier.prover_message::<BytesMsg>().unwrap().0, b"before");
    verifier
}

/// The canonical LEB128 encoding of `value`.
pub(super) fn leb128(mut value: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let low = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(low);
            return out;
        }
        out.push(low | 0x80);
    }
}

/// Decodes a LEB128 encoding, without canonicality checks.
pub(super) fn decode(encoding: &[u8]) -> u64 {
    encoding
        .iter()
        .rev()
        .fold(0, |value, byte| (value << 7) | u64::from(byte & 0x7f))
}

/// The absorbed form of a nonce: one `u64` little-endian word.
pub(super) fn word(value: u64) -> [u8; 8] {
    value.to_le_bytes()
}

/// The low `bits` bits of the eight little-endian `check` bytes are zero.
pub(super) fn passes(bits: u32, check: &[u8]) -> bool {
    let word: [u8; 8] = check.try_into().unwrap();
    u64::from_le_bytes(word) & ((1u64 << bits) - 1) == 0
}

/// Sends `value` as the step does: one prover message, canonical LEB128 in
/// the NARG string and one `u64` word in the sponge.
pub(super) fn send_nonce<H: DuplexSpongeInterface<U = u8>>(
    prover: &mut ProverState<H>,
    value: u64,
) {
    prover.prover_message_with(
        &value,
        |&value| word(value),
        |&value, narg| narg.extend_from_slice(&leb128(value)),
    );
}
