//! Differential tests of the guest's ML-DSA verifier against RustCrypto
//! `ml-dsa` on valid and mutated (key, message, signature) triples, for the
//! pure (with context), internal and external-mu interfaces. HashML-DSA,
//! which RustCrypto lacks, is covered by the NIST ACVP vectors in `acvp.rs`.

use guest::Message;
use jolt_sdk::postcard;
use ml_dsa::common::array::Array;
use ml_dsa::signature::SignatureEncoding;
use ml_dsa::{
    EncodedVerifyingKey, ExpandedSigningKey, MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Signature,
    VerifyingKey,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Owned inputs for one [`Message`] interface.
enum Input {
    Pure { ctx: Vec<u8>, msg: Vec<u8> },
    Internal(Vec<u8>),
    ExternalMu(Vec<u8>),
}

impl Input {
    fn message(&self) -> Message<'_> {
        match self {
            Self::Pure { ctx, msg } => Message::Pure { ctx, msg },
            Self::Internal(m_prime) => Message::Internal(m_prime),
            Self::ExternalMu(mu) => Message::ExternalMu(mu),
        }
    }

    fn bytes_mut(&mut self) -> &mut Vec<u8> {
        match self {
            Self::Pure { msg, .. } => msg,
            Self::Internal(m_prime) => m_prime,
            Self::ExternalMu(mu) => mu,
        }
    }
}

struct Case {
    level: u8,
    pk: Vec<u8>,
    input: Input,
    sig: Vec<u8>,
    expected: bool,
}

fn iterations(variable: &str, default: usize) -> usize {
    std::env::var(variable)
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn random_bytes(rng: &mut StdRng, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.gen()).collect()
}

/// RustCrypto's verification for the interface; malformed encodings, an
/// over-long context and a mis-sized mu verify as false.
fn reference<P: MlDsaParams>(pk: &[u8], input: &Input, sig: &[u8]) -> bool {
    let Ok(encoded) = EncodedVerifyingKey::<P>::try_from(pk) else {
        return false;
    };
    let Ok(sig) = Signature::<P>::try_from(sig) else {
        return false;
    };
    let key = VerifyingKey::<P>::decode(&encoded);
    match input {
        Input::Pure { ctx, msg } => key.verify_with_context(msg, ctx, &sig),
        Input::Internal(m_prime) => key.verify_internal(m_prime, &sig),
        Input::ExternalMu(mu) => <[u8; 64]>::try_from(mu.as_slice())
            .is_ok_and(|mu| key.verify_mu(&Array::from(mu), &sig)),
    }
}

/// Signs a fresh input of a random interface, then mutates one region:
/// `c_tilde`, `z`, hint, public key, message bytes or length, context
/// (including a 256-byte one), mu length, or the key itself.
fn case<P: MlDsaParams>(
    rng: &mut StdRng,
    level: u8,
    key: &ExpandedSigningKey<P>,
    other_pk: &[u8],
    c_tilde_bytes: usize,
    hint_bytes: usize,
) -> Case {
    let mut pk = key.verifying_key().encode().to_vec();
    let (mut input, signature) = match rng.gen_range(0..3) {
        0 => {
            let ctx_len = [0, 1, 255, rng.gen_range(0..=255)][rng.gen_range(0..4)];
            let ctx = random_bytes(rng, ctx_len);
            let msg_len = rng.gen_range(0..300);
            let msg = random_bytes(rng, msg_len);
            let signature = key.sign_deterministic(&msg, &ctx).expect("context fits");
            (Input::Pure { ctx, msg }, signature)
        }
        1 => {
            let m_prime_len = rng.gen_range(0..300);
            let m_prime = random_bytes(rng, m_prime_len);
            let rnd = Array::from(rng.gen::<[u8; 32]>());
            let signature = key.sign_internal(&[&m_prime], &rnd);
            (Input::Internal(m_prime), signature)
        }
        _ => {
            let mu: [u8; 64] = core::array::from_fn(|_| rng.gen());
            let signature = key.sign_mu_deterministic(&Array::from(mu));
            (Input::ExternalMu(mu.to_vec()), signature)
        }
    };
    let mut sig = signature.to_bytes().to_vec();
    match rng.gen_range(0..11) {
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
        5 => {
            let bytes = input.bytes_mut();
            if bytes.is_empty() || rng.gen() {
                bytes.push(rng.gen());
            } else {
                let at = rng.gen_range(0..bytes.len());
                bytes[at] ^= 1 << rng.gen_range(0..8);
            }
        }
        6 => pk = other_pk.to_vec(),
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
        9 => match &mut input {
            Input::Pure { ctx, .. } if !ctx.is_empty() && rng.gen() => {
                let at = rng.gen_range(0..ctx.len());
                ctx[at] ^= 1 << rng.gen_range(0..8);
            }
            Input::Pure { ctx, msg } => {
                // A 256-byte context must be rejected, not wrapped to length
                // byte 0: sign the M' that wrapping would produce.
                ctx.resize(256, 0);
                let rnd = Array::from(rng.gen::<[u8; 32]>());
                sig = key
                    .sign_internal(&[&[0, 0], ctx, msg], &rnd)
                    .to_bytes()
                    .to_vec();
            }
            Input::Internal(m_prime) => m_prime.truncate(m_prime.len().saturating_sub(1)),
            Input::ExternalMu(mu) => mu.truncate(63),
        },
        _ => {
            let at = rng.gen_range(0..sig.len());
            sig[at] = rng.gen();
        }
    }
    let expected = reference::<P>(&pk, &input, &sig);
    Case {
        level,
        pk,
        input,
        sig,
        expected,
    }
}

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
        let signing_key = ExpandedSigningKey::<P>::from_seed(&[key ^ level; 32].into());
        let other_pk = ExpandedSigningKey::<P>::from_seed(&[!key; 32].into())
            .verifying_key()
            .encode()
            .to_vec();
        for _ in 0..per_key {
            cases.push(case(
                &mut rng,
                level,
                &signing_key,
                &other_pk,
                c_tilde_bytes,
                hint_bytes,
            ));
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
                guest::mldsa_verify_software as fn(u8, &[u8], Message<'_>, &[u8]) -> bool,
            ),
            ("inlines", guest::mldsa_verify_inlines),
        ] {
            assert_eq!(
                verify(case.level, pk, case.input.message(), sig),
                case.expected,
                "{name} ML-DSA-{} {:?} sig {}",
                case.level,
                case.input.message(),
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
        let message = case.input.message();
        for (name, output) in [
            (
                "software",
                guest::trace_mldsa_verify_software(case.level, &case.pk, message, &case.sig),
            ),
            (
                "inlines",
                guest::trace_mldsa_verify_inlines(case.level, &case.pk, message, &case.sig),
            ),
        ] {
            let device = output.expect("trace").device;
            assert!(!device.panic, "{name} ML-DSA-{} panicked", case.level);
            let accepted: bool = postcard::from_bytes(&device.outputs).expect("bool output");
            assert_eq!(
                accepted,
                case.expected,
                "{name} ML-DSA-{} {message:?} sig {}",
                case.level,
                hex::encode(&case.sig)
            );
        }
    }
}
