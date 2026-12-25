use jolt_inlines_p256::{ecdsa_verify, P256Fr, P256Point, UnwrapOrSpoilProof, P256_ORDER};

/// Big-endian 32 bytes to little-endian `u64` limbs.
fn be_to_limbs(bytes: &[u8; 32]) -> [u64; 4] {
    let mut limbs = [0u64; 4];
    for (i, limb) in limbs.iter_mut().enumerate() {
        let off = (3 - i) * 8;
        let mut word = [0u8; 8];
        word.copy_from_slice(&bytes[off..off + 8]);
        *limb = u64::from_be_bytes(word);
    }
    limbs
}

/// Spoils the proof unless `(r, s)` is a valid ECDSA P-256 signature on
/// `digest` under the public key `(x, y)`.
pub(super) fn verify_ecdsa_p256(
    x: &[u8; 32],
    y: &[u8; 32],
    r: &[u8; 32],
    s: &[u8; 32],
    digest: &[u8; 32],
) {
    let mut z = be_to_limbs(digest);
    // A SHA-256 digest is less than twice the order. Only the digest may be reduced.
    let mut reduced = z;
    let mut borrow = false;
    for (limb, order) in reduced.iter_mut().zip(P256_ORDER) {
        (*limb, borrow) = limb.borrowing_sub(order, borrow);
    }
    if !borrow {
        z = reduced;
    }
    let z = P256Fr::from_u64_arr(&z).unwrap_or_spoil_proof();
    let r = P256Fr::from_u64_arr(&be_to_limbs(r)).unwrap_or_spoil_proof();
    let s = P256Fr::from_u64_arr(&be_to_limbs(s)).unwrap_or_spoil_proof();
    let (x, y) = (be_to_limbs(x), be_to_limbs(y));
    let q = P256Point::from_u64_arr(&[x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]])
        .unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();
}
