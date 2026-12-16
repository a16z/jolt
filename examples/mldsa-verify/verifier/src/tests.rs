use ml_dsa::signature::{Keypair, SignatureEncoding, Signer};
use ml_dsa::{MlDsa44, MlDsa65, MlDsa87, MlDsaParams, Signature as Reference, SigningKey};
use rand::{rngs::StdRng, Rng, SeedableRng};

use super::{
    decode_signature, expand_public_key, expanded_key_len, use_hint, verify_expanded_plain,
    verify_expanded_software, verify_plain, verify_software, Message, Params, Signature, Q,
};

/// `bytes` copied to an address that is `offset` past an 8-byte boundary, as
/// the guest sees arguments borrowed from its input region.
fn misaligned(bytes: &[u8], offset: usize) -> (Vec<u8>, usize) {
    let mut buffer = vec![0; bytes.len() + 16];
    let start = (8 - buffer.as_ptr() as usize % 8) % 8 + offset;
    buffer[start..start + bytes.len()].copy_from_slice(bytes);
    (buffer, start)
}

fn same(a: &Option<Signature<'_>>, b: &Option<Signature<'_>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => {
            a.c_tilde == b.c_tilde
                && a.hint_indices == b.hint_indices
                && a.hint_ends == b.hint_ends
                && a.z.iter().zip(&b.z).all(|(x, y)| x.0 == y.0)
        }
        _ => false,
    }
}

fn iterations(default: usize) -> usize {
    std::env::var("MLDSA_FUZZ_ITERS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

/// Overwrites field `index` of a little-endian stream of `bits`-wide fields.
fn write_field(bytes: &mut [u8], bits: usize, index: usize, value: u32) {
    for bit in 0..bits {
        let position = index * bits + bit;
        let mask = 1u8 << (position % 8);
        if (value >> bit) & 1 == 1 {
            bytes[position / 8] |= mask;
        } else {
            bytes[position / 8] &= !mask;
        }
    }
}

/// Writes a well-formed HintBitPack encoding (FIPS 204 Algorithm 20) with a
/// random number of hints, often exactly `omega` so that a row ends on the
/// last index slot, then sometimes breaks one Algorithm 21 condition.
fn regenerate_hint(rng: &mut StdRng, params: &Params, hint: &mut [u8]) {
    let (indices, ends) = hint.split_at_mut(params.omega);
    let total = [
        params.omega,
        params.omega - 1,
        rng.gen_range(0..=params.omega),
    ][rng.gen_range(0..3)];
    let mut cuts: Vec<usize> = (0..params.k - 1)
        .map(|_| rng.gen_range(0..=total))
        .collect();
    cuts.push(total);
    cuts.sort_unstable();
    indices.fill(0);
    let mut start = 0;
    for (row, &end) in cuts.iter().enumerate() {
        let mut positions: Vec<u8> = Vec::new();
        while positions.len() < end - start {
            let position = rng.gen();
            if !positions.contains(&position) {
                positions.push(position);
            }
        }
        positions.sort_unstable();
        indices[start..end].copy_from_slice(&positions);
        ends[row] = end as u8;
        start = end;
    }
    let last = params.k - 1;
    match rng.gen_range(0..6) {
        0 => ends[last] = ends[last].wrapping_add(1),
        1 if total > 0 => {
            let slot = rng.gen_range(0..total);
            indices.swap(slot, rng.gen_range(0..total));
        }
        2 if total < params.omega => {
            indices[rng.gen_range(total..params.omega)] = rng.gen_range(1..=255)
        }
        3 => {
            let row = rng.gen_range(1..params.k);
            ends[row] = ends[row - 1].wrapping_sub(1);
        }
        _ => {}
    }
}

/// Edits the `z` and hint encodings of `sig`, steering `z` toward the
/// `gamma1 - beta` bound and the hint toward each Algorithm 21 branch.
fn mutate(rng: &mut StdRng, params: &Params, sig: &mut [u8]) {
    let z_bits = params.z_bits() as usize;
    let z_start = params.c_tilde_bytes;
    let hint_start = z_start + params.l * 32 * z_bits;
    let gamma1 = 1i32 << params.gamma1_bits;
    let bound = gamma1 - params.beta;
    if rng.gen_bool(0.5) {
        regenerate_hint(rng, params, &mut sig[hint_start..]);
    }
    for _ in 0..rng.gen_range(0..=3) {
        match rng.gen_range(0..7) {
            0 => {
                let z = [bound - 1, bound, 1 - bound, -bound, gamma1, 1 - gamma1, 0]
                    [rng.gen_range(0..7)];
                let index = rng.gen_range(0..params.l * 256);
                write_field(
                    &mut sig[z_start..hint_start],
                    z_bits,
                    index,
                    (gamma1 - z) as u32,
                );
            }
            1 => {
                let index = rng.gen_range(0..params.l * 256);
                let field = rng.gen_range(0..1u32 << z_bits);
                write_field(&mut sig[z_start..hint_start], z_bits, index, field);
            }
            2 => {
                let slot = hint_start + rng.gen_range(0..params.omega);
                sig[slot] = rng.gen();
            }
            3 => {
                let slot = hint_start + params.omega + rng.gen_range(0..params.k);
                let omega = params.omega as u8;
                let delta = rng.gen_range(-2i16..=2);
                let nudged = (i16::from(sig[slot]) + delta).clamp(0, 255) as u8;
                sig[slot] = [nudged, omega - 1, omega, omega + 1, 255, 0][rng.gen_range(0..6)];
            }
            4 => {
                let row = rng.gen_range(1..params.k);
                let slot = hint_start + params.omega + row;
                sig[slot] = sig[slot - 1].wrapping_sub(rng.gen_range(0..=1));
            }
            5 => {
                let a = hint_start + rng.gen_range(0..params.omega);
                let b = hint_start + rng.gen_range(0..params.omega);
                sig.swap(a, b);
            }
            _ => {
                let slot = hint_start + rng.gen_range(0..params.omega + params.k);
                sig[slot] ^= 1 << rng.gen_range(0..8);
            }
        }
    }
}

fn assert_decode_agrees<P: MlDsaParams>(params: Params, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut outcomes = [0usize; 2];
    for key in 0..4u8 {
        let signing_key = SigningKey::<P>::from_seed(&[key; 32].into());
        let valid = signing_key.sign(&[key]).to_bytes().to_vec();
        assert!(decode_signature(&params, &valid).is_some());
        for _ in 0..iterations(500) {
            let mut sig = valid.clone();
            mutate(&mut rng, &params, &mut sig);
            let expected = Reference::<P>::try_from(sig.as_slice()).is_ok();
            let decoded = decode_signature(&params, &sig);
            assert_eq!(decoded.is_some(), expected, "sig {}", hex::encode(&sig));
            let (buffer, start) = misaligned(&sig, rng.gen_range(1..8));
            let shifted = decode_signature(&params, &buffer[start..start + sig.len()]);
            assert!(same(&decoded, &shifted), "sig {}", hex::encode(&sig));
            outcomes[usize::from(expected)] += 1;
        }
    }
    assert!(outcomes.iter().all(|&count| count > 0), "{outcomes:?}");
}

#[test]
fn decode_signature_agrees_with_ml_dsa_decode() {
    assert_decode_agrees::<MlDsa44>(Params::ML_DSA_44, 44);
    assert_decode_agrees::<MlDsa65>(Params::ML_DSA_65, 65);
    assert_decode_agrees::<MlDsa87>(Params::ML_DSA_87, 87);
}

/// FIPS 204 Algorithms 36 (Decompose) and 40 (UseHint) as written, with
/// `mod+-` and division in place of the reference multiply-shift.
fn fips_use_hint(r: i32, hint: bool, gamma2: i32) -> i32 {
    let alpha = 2 * gamma2;
    let r_plus = r.rem_euclid(Q);
    let mut r0 = r_plus.rem_euclid(alpha);
    if r0 > alpha / 2 {
        r0 -= alpha;
    }
    let (r1, r0) = if r_plus - r0 == Q - 1 {
        (0, r0 - 1)
    } else {
        ((r_plus - r0) / alpha, r0)
    };
    let m = (Q - 1) / alpha;
    match (hint, r0 > 0) {
        (true, true) => (r1 + 1).rem_euclid(m),
        (true, false) => (r1 - 1).rem_euclid(m),
        (false, _) => r1,
    }
}

#[test]
fn use_hint_matches_fips_algorithms_for_every_residue() {
    for gamma2 in [(Q - 1) / 88, (Q - 1) / 32] {
        for r in 0..Q {
            for hint in [false, true] {
                assert_eq!(
                    use_hint(r, hint, gamma2),
                    fips_use_hint(r, hint, gamma2),
                    "r {r} hint {hint} gamma2 {gamma2}"
                );
            }
        }
    }
}

/// A polynomial with coefficients drawn from `(-q, q)` when `signed`, else
/// canonical.
fn random_poly(rng: &mut StdRng, signed: bool) -> super::Poly {
    let mut poly = super::ZERO;
    for c in &mut poly.0 {
        *c = if signed {
            rng.gen_range(-Q + 1..Q)
        } else {
            rng.gen_range(0..Q)
        };
    }
    poly
}

#[test]
fn plain_shake_matches_rustcrypto() {
    use super::{PlainShake, SoftShake, Squeeze, Xof};
    fn check<const RATE: usize>(rng: &mut StdRng) {
        for len in [0, 1, 7, 8, 9, RATE - 1, RATE, RATE + 1, 3 * RATE + 5] {
            let data: Vec<u8> = (0..len).map(|_| rng.gen()).collect();
            let split = if len == 0 { 0 } else { rng.gen_range(0..=len) };
            let mut plain = PlainShake::<RATE>::default();
            plain.absorb(&data[..split]);
            plain.absorb(&data[split..]);
            let mut soft = SoftShake::<RATE>::default();
            soft.absorb(&data);
            let (mut plain, mut soft) = (plain.finish(), soft.finish());
            let lanes = plain.squeeze_lanes().to_vec();
            assert_eq!(lanes, soft.squeeze_lanes(), "lanes, rate {RATE}, len {len}");
            for out_len in [1, 13, RATE, 2 * RATE + 3] {
                let mut a = vec![0; out_len];
                let mut b = vec![0; out_len];
                plain.squeeze(&mut a);
                soft.squeeze(&mut b);
                assert_eq!(a, b, "bytes, rate {RATE}, len {len}");
            }
        }
    }
    let mut rng = StdRng::seed_from_u64(1);
    check::<168>(&mut rng);
    check::<136>(&mut rng);
}

#[test]
fn plain_arithmetic_matches_software() {
    use super::{Backend, Plain, Software};
    let mut rng = StdRng::seed_from_u64(2);
    for _ in 0..50 {
        let input = random_poly(&mut rng, true);
        let (mut plain, mut soft) = (input, input);
        Plain::ntt(&mut plain);
        Software::ntt(&mut soft);
        assert_eq!(plain.0, soft.0, "ntt");

        let input = random_poly(&mut rng, false);
        let (mut plain, mut soft) = (input, input);
        Plain::inv_ntt(&mut plain);
        Software::inv_ntt(&mut soft);
        assert_eq!(plain.0, soft.0, "inv_ntt");

        let products = rng.gen_range(1..=8);
        let lhs: Vec<_> = (0..products)
            .map(|_| random_poly(&mut rng, false))
            .collect();
        let rhs: Vec<_> = (0..products)
            .map(|_| random_poly(&mut rng, false))
            .collect();
        let lhs: Vec<&super::Poly> = lhs.iter().collect();
        let rhs: Vec<&super::Poly> = rhs.iter().collect();
        let (mut plain, mut soft) = (super::ZERO, super::ZERO);
        Plain::dot(&mut plain, &lhs, &rhs);
        Software::dot(&mut soft, &lhs, &rhs);
        assert_eq!(plain.0, soft.0, "dot");
    }
}

fn assert_expanded_agrees<P: MlDsaParams>(level: u8, params: Params, seed: u64) {
    let mut rng = StdRng::seed_from_u64(seed);
    let len = expanded_key_len(level).expect("known level");
    let mut outcomes = [0usize; 2];
    let mut previous: Option<Vec<u8>> = None;
    for key in 0..3u8 {
        let signing_key = SigningKey::<P>::from_seed(&[key; 32].into());
        let pk = signing_key.verifying_key().encode().to_vec();
        let mut expanded = vec![0; len];
        assert!(expand_public_key(level, &pk, &mut expanded));
        assert!(!expand_public_key(level, &pk[1..], &mut expanded.clone()));
        assert!(!expand_public_key(level, &pk, &mut expanded[1..].to_vec()));
        let msg = [key, 7, 9];
        let message = Message::Pure {
            ctx: &[],
            msg: &msg,
        };
        let valid = signing_key.sign(&msg).to_bytes().to_vec();
        assert!(verify_software(level, &pk, &message, &valid));
        for i in 0..iterations(60) {
            let mut sig = valid.clone();
            if i > 0 {
                mutate(&mut rng, &params, &mut sig);
            }
            let expected = verify_software(level, &pk, &message, &sig);
            let reference = Reference::<P>::try_from(sig.as_slice()).is_ok_and(|sig| {
                signing_key
                    .verifying_key()
                    .verify_with_context(&msg, &[], &sig)
            });
            assert_eq!(expected, reference, "sig {}", hex::encode(&sig));
            assert_eq!(verify_plain(level, &pk, &message, &sig), expected);
            let (buffer, start) = misaligned(&expanded, rng.gen_range(0..8));
            let shifted = &buffer[start..start + len];
            assert_eq!(
                verify_expanded_software(level, shifted, &message, &sig),
                expected
            );
            assert_eq!(
                verify_expanded_plain(level, shifted, &message, &sig),
                expected
            );
            outcomes[usize::from(expected)] += 1;
        }
        assert!(!verify_expanded_plain(
            level,
            &expanded[..len - 1],
            &message,
            &valid
        ));
        if let Some(other) = &previous {
            assert!(!verify_expanded_plain(level, other, &message, &valid));
        }
        previous = Some(expanded);
    }
    assert!(outcomes.iter().all(|&count| count > 0), "{outcomes:?}");
}

#[test]
fn expanded_key_verifies_like_the_encoded_key() {
    assert_eq!(expanded_key_len(44), Some(20_544));
    assert_expanded_agrees::<MlDsa44>(44, Params::ML_DSA_44, 440);
    assert_expanded_agrees::<MlDsa65>(65, Params::ML_DSA_65, 650);
    assert_expanded_agrees::<MlDsa87>(87, Params::ML_DSA_87, 870);
}
