#![expect(clippy::unwrap_used, reason = "conformance assertions")]

use crate::pow::{Leb128, PowSponge, SpongePow};
use crate::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, ProverState, ProverTranscript,
    VerifierTranscript,
};
use spongefish::{DuplexSpongeInit, VerifierState};

const SESSION: [u8; 32] = protocol_tag(b"jolt/pow/v1");
const INSTANCE: [u8; 32] = [0x24; 32];

fn sponge_prover<H: DuplexSpongeInit<U = u8> + PowSponge>() -> ProverState<H> {
    let mut prover = prover_transcript::<H>(&SESSION, &INSTANCE);
    prover.send(&BytesMsg(b"before".to_vec()));
    prover
}

fn sponge_verifier<H: DuplexSpongeInit<U = u8> + PowSponge>(narg: &[u8]) -> VerifierState<'_, H> {
    let mut verifier = verifier_transcript::<H>(&SESSION, &INSTANCE, narg);
    assert_eq!(verifier.prover_message::<BytesMsg>().unwrap().0, b"before");
    verifier
}

/// Runs `check_grind` on `before ‖ nonce ‖ after` and returns the verifier's
/// result, the bytes it squeezes next and whether the rest still verifies.
fn verify_nonce<H: DuplexSpongeInit<U = u8> + PowSponge>(
    prefix: &[u8],
    nonce: &[u8],
    bits: u32,
) -> (bool, [u8; 16], bool) {
    let mut after = sponge_prover::<H>();
    after.send(&BytesMsg(b"after".to_vec()));
    let suffix = after.narg_string().get(prefix.len()..).unwrap();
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

/// Checks the nonce encoding and verifier behavior of a byte sponge.
///
/// The honest nonce must be the least passing nonce and match the candidate
/// oracle. A larger passing nonce in range verifies. A passing nonce outside
/// the canonical range is rejected and poisons the verifier.
///
/// # Panics
///
/// Panics if the sponge fails any conformance assertion.
pub fn sponge_checks<H: DuplexSpongeInit<U = u8> + PowSponge>() {
    for bits in [1, 2, 9] {
        let pow = SpongePow::new(bits).unwrap();
        let base = sponge_prover::<H>();
        let prefix = base.narg_string().to_vec();
        let search = ProverTranscript::verifier_message_oracle(&base);
        let probe_passes = |value: u64| {
            let mut check = [0u8; 8];
            search(&value.to_le_bytes(), &mut check);
            u64::from_le_bytes(check) & ((1u64 << bits) - 1) == 0
        };

        let mut prover = sponge_prover::<H>();
        ProverTranscript::grind(&mut prover, bits).unwrap();
        let nonce = prover.narg_string().get(prefix.len()..).unwrap().to_vec();
        let mut nonce_bytes = nonce.iter().copied();
        let value = pow
            .read_nonce(|| nonce_bytes.next().ok_or("truncated nonce"))
            .unwrap()
            .unwrap();
        assert_eq!(nonce, Leb128::new(value).as_bytes());
        let challenge = prover.verifier_message::<[u8; 16]>();

        let mut sent = sponge_prover::<H>();
        sent.prover_message_with(
            &value,
            |&value| value.to_le_bytes(),
            |&value, narg| narg.extend_from_slice(Leb128::new(value).as_bytes()),
        );
        assert_eq!(sent.narg_string(), prover.narg_string());
        let mut probed = [0u8; 40];
        search(&value.to_le_bytes(), &mut probed);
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
                assert!(!verify_nonce::<H>(&prefix, Leb128::new(smaller).as_bytes(), bits).0);
            }
        }

        let range = 1u64 << (bits + 7);
        let larger = (value + 1..range)
            .find(|&value| probe_passes(value))
            .unwrap();
        let (passed, _, rest) = verify_nonce::<H>(&prefix, Leb128::new(larger).as_bytes(), bits);
        assert!(passed && rest, "bits {bits}");

        let beyond = (range..range * 4)
            .find(|&value| probe_passes(value))
            .unwrap();
        let (passed, _, rest) = verify_nonce::<H>(&prefix, Leb128::new(beyond).as_bytes(), bits);
        assert!(!passed && !rest, "bits {bits}");
    }
}
