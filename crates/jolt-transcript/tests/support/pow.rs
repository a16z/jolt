use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, Keccak, PowSponge, ProverState,
    ProverTranscript, VerifierTranscript,
};
use spongefish::{DuplexSpongeInit, DuplexSpongeInterface, VerifierState};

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

fn sponge_prover<H: DuplexSpongeInit<U = u8> + PowSponge>() -> ProverState<H> {
    let mut prover = prover_transcript::<H>(&SESSION, &INSTANCE);
    prover.send(&BytesMsg(b"before".to_vec()));
    prover
}

fn sponge_verifier<H: DuplexSpongeInit<U = u8>>(narg: &[u8]) -> VerifierState<'_, H> {
    let mut verifier = verifier_transcript::<H>(&SESSION, &INSTANCE, narg);
    assert_eq!(verifier.prover_message::<BytesMsg>().unwrap().0, b"before");
    verifier
}

/// Runs `check_grind` on `before ‖ nonce ‖ after` and returns the verifier's
/// result, the bytes it squeezes next and whether the rest still verifies.
pub(super) fn verify_nonce<H: DuplexSpongeInit<U = u8> + PowSponge>(
    prefix: &[u8],
    nonce: &[u8],
    bits: u32,
) -> (bool, [u8; 16], bool) {
    let mut after = sponge_prover::<H>();
    after.send(&BytesMsg(b"after".to_vec()));
    let suffix = &after.narg_string()[prefix.len()..];
    let narg = [prefix, nonce, suffix].concat();
    let mut verifier = sponge_verifier::<H>(&narg);
    let passed = VerifierTranscript::check_grind(&mut verifier, bits).is_ok();
    let next = verifier.verifier_message::<[u8; 16]>();
    let rest = verifier
        .prover_message::<BytesMsg>()
        .is_ok_and(|message| message.0 == b"after")
        && verifier.check_eof().is_ok();
    (passed, next, rest)
}

/// For each sponge, including Poseidon, which absorbs a length with every
/// call: the search replays the real send (one absorb of the nonce's word),
/// the honest nonce round-trips and is the least one, a larger passing nonce
/// in range is accepted (proof bytes are not unique), and a passing nonce out
/// of range is rejected and poisons.
pub(super) fn sponge_checks<H: DuplexSpongeInit<U = u8> + PowSponge>() {
    for bits in [1, 2, 9] {
        let base = sponge_prover::<H>();
        let prefix = base.narg_string().to_vec();
        let search = ProverTranscript::verifier_message_oracle(&base);
        let probe_passes = |value: u64| {
            let mut check = [0u8; 8];
            search(&word(value), &mut check);
            passes(bits, &check)
        };

        let mut prover = sponge_prover::<H>();
        ProverTranscript::grind(&mut prover, bits).unwrap();
        let nonce = prover.narg_string()[prefix.len()..].to_vec();
        let value = decode(&nonce);
        assert_eq!(nonce, leb128(value));
        let challenge = prover.verifier_message::<[u8; 16]>();

        let mut sent = sponge_prover::<H>();
        send_nonce(&mut sent, value);
        assert_eq!(sent.narg_string(), prover.narg_string());
        let mut probed = [0u8; 40];
        search(&word(value), &mut probed);
        assert_eq!(sent.verifier_message::<[u8; 40]>(), probed);

        assert_eq!(
            verify_nonce::<H>(&prefix, &nonce, bits),
            (true, challenge, true)
        );
        for smaller in 0..value {
            assert!(
                !probe_passes(smaller),
                "nonce {smaller} passes at bits {bits}"
            );
        }
        for smaller in [0, value / 2, value.saturating_sub(1)] {
            if smaller < value {
                assert!(!verify_nonce::<H>(&prefix, &leb128(smaller), bits).0);
            }
        }

        let range = 1u64 << (bits + 7);
        let larger = (value + 1..range)
            .find(|&value| probe_passes(value))
            .unwrap();
        let (passed, _, rest) = verify_nonce::<H>(&prefix, &leb128(larger), bits);
        assert!(passed && rest, "bits {bits}");

        let beyond = (range..range * 4)
            .find(|&value| probe_passes(value))
            .unwrap();
        let (passed, _, rest) = verify_nonce::<H>(&prefix, &leb128(beyond), bits);
        assert!(!passed && !rest, "bits {bits}");
    }
}
