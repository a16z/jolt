//! Differential tests of the guest's ML-DSA verifier against RustCrypto
//! `ml-dsa` on valid and mutated (key, message, signature) triples.

use jolt_sdk::postcard;
use ml_dsa::signature::{Keypair, SignatureEncoding, Signer};
use ml_dsa::{
    EncodedVerifyingKey, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Signature, SigningKey,
    VerifyingKey,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

struct Case {
    level: u8,
    pk: Vec<u8>,
    msg: Vec<u8>,
    sig: Vec<u8>,
    expected: bool,
}

fn iterations(variable: &str, default: usize) -> usize {
    std::env::var(variable)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// RustCrypto's ML-DSA.Verify with an empty context; malformed encodings
/// verify as false.
fn reference<P: MlDsaParams>(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool {
    let Ok(encoded) = EncodedVerifyingKey::<P>::try_from(pk) else {
        return false;
    };
    let Ok(sig) = Signature::<P>::try_from(sig) else {
        return false;
    };
    VerifyingKey::<P>::decode(&encoded).verify_with_context(msg, &[], &sig)
}

/// Valid triples plus mutations of every input region: `c_tilde`, `z`, hint,
/// public key and message bytes, lengths, and keys from another signer.
/// `hint_bytes` is `omega + k`, the trailing hint encoding.
fn cases<P: MlDsaParams>(
    level: u8,
    c_tilde_bytes: usize,
    hint_bytes: usize,
    per_key: usize,
) -> Vec<Case> {
    let mut rng = StdRng::seed_from_u64(u64::from(level));
    let mut cases = Vec::new();
    for key in 0..4u8 {
        let signing_key = SigningKey::<P>::from_seed(&[key ^ level; 32].into());
        let other_pk = SigningKey::<P>::from_seed(&[!key; 32].into())
            .verifying_key()
            .encode()
            .to_vec();
        let pk = signing_key.verifying_key().encode().to_vec();
        for _ in 0..per_key {
            let msg: Vec<u8> = (0..rng.gen_range(0..300)).map(|_| rng.gen()).collect();
            let sig = signing_key.sign(&msg).to_bytes().to_vec();
            let (mut pk, mut msg, mut sig) = (pk.clone(), msg, sig);
            match rng.gen_range(0..10) {
                0 => {}
                1 => sig[rng.gen_range(0..c_tilde_bytes)] ^= 1 << rng.gen_range(0..8),
                2 => {
                    let hint_start = sig.len() - hint_bytes;
                    sig[rng.gen_range(c_tilde_bytes..hint_start)] ^= 1 << rng.gen_range(0..8);
                }
                3 => {
                    let at = sig.len() - rng.gen_range(1..=hint_bytes);
                    sig[at] = rng.gen();
                }
                4 => {
                    let at = rng.gen_range(0..pk.len());
                    pk[at] ^= 1 << rng.gen_range(0..8);
                }
                5 if !msg.is_empty() => {
                    let at = rng.gen_range(0..msg.len());
                    msg[at] ^= 1 << rng.gen_range(0..8);
                }
                5 => msg.push(0),
                6 => pk = other_pk.clone(),
                7 => {
                    if rng.gen() {
                        sig.pop();
                    } else {
                        sig.push(0);
                    }
                }
                8 => {
                    if rng.gen() {
                        pk.pop();
                    } else {
                        pk.push(0);
                    }
                }
                _ => {
                    let at = rng.gen_range(0..sig.len());
                    sig[at] = rng.gen();
                }
            }
            let expected = reference::<P>(&pk, &msg, &sig);
            cases.push(Case {
                level,
                pk,
                msg,
                sig,
                expected,
            });
        }
    }
    cases
}

fn all_cases(per_key: usize) -> Vec<Case> {
    let mut all = cases::<MlDsa44>(44, 32, 80 + 4, per_key);
    all.extend(cases::<MlDsa65>(65, 48, 55 + 6, per_key));
    all.extend(cases::<MlDsa87>(87, 64, 75 + 8, per_key));
    let accepted = all.iter().filter(|case| case.expected).count();
    assert!(
        accepted > 0 && accepted < all.len(),
        "{accepted}/{}",
        all.len()
    );
    all
}

/// `bytes` copied to an address that is `offset` past an 8-byte boundary, as
/// the guest sees arguments borrowed from its input region.
fn misaligned(bytes: &[u8], offset: usize) -> (Vec<u8>, usize) {
    let mut buffer = vec![0; bytes.len() + 16];
    let start = (8 - buffer.as_ptr() as usize % 8) % 8 + offset;
    buffer[start..start + bytes.len()].copy_from_slice(bytes);
    (buffer, start)
}

#[test]
fn native_guest_matches_ml_dsa() {
    let cases = all_cases(iterations("MLDSA_FUZZ_ITERS", 40));
    for (index, case) in cases.iter().enumerate() {
        let (pk, pk_start) = misaligned(&case.pk, index % 8);
        let (sig, sig_start) = misaligned(&case.sig, (index / 8) % 8);
        let pk = &pk[pk_start..pk_start + case.pk.len()];
        let sig = &sig[sig_start..sig_start + case.sig.len()];
        for (name, verify) in [
            (
                "software",
                guest::mldsa_verify_software as fn(u8, &[u8], &[u8], &[u8]) -> bool,
            ),
            ("inlines", guest::mldsa_verify_inlines),
        ] {
            assert_eq!(
                verify(case.level, pk, &case.msg, sig),
                case.expected,
                "{name} ML-DSA-{} sig {}",
                case.level,
                hex::encode(&case.sig)
            );
        }
    }
}

/// Runs the RISC-V guests in the tracer, so the inline backend executes the
/// registered NTT256, pointwise-dot and Keccak expansions.
#[test]
#[ignore = "builds both guests with the jolt CLI (set JOLT_PATH to a current build); run with --run-ignored"]
fn traced_guest_matches_ml_dsa() {
    for case in all_cases(iterations("MLDSA_TRACE_ITERS", 3)) {
        for (name, output) in [
            (
                "software",
                guest::trace_mldsa_verify_software(case.level, &case.pk, &case.msg, &case.sig),
            ),
            (
                "inlines",
                guest::trace_mldsa_verify_inlines(case.level, &case.pk, &case.msg, &case.sig),
            ),
        ] {
            let device = output.expect("trace").device;
            assert!(!device.panic, "{name} ML-DSA-{} panicked", case.level);
            let accepted: bool = postcard::from_bytes(&device.outputs).expect("bool output");
            assert_eq!(
                accepted,
                case.expected,
                "{name} ML-DSA-{} sig {}",
                case.level,
                hex::encode(&case.sig)
            );
        }
    }
}
