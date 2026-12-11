//! mDOC (ISO 18013-5) presentation check, after Longfellow's mdoc circuit.
//!
//! Ported from Sagar Dhawan's `longfellow-jolt` guest. The credential is
//! untrusted advice, so a zero-knowledge proof hides it; the issuer key, the
//! session transcript, the current time, and the disclosed attribute digests
//! are public inputs.
//!
//! The statement checks, in order:
//! 1. the issuer's ECDSA P-256 signature over the COSE_Sign1 structure that
//!    carries the Mobile Security Object (MSO);
//! 2. the device key read from the MSO's `deviceKeyInfo`;
//! 3. the device's ECDSA P-256 signature over the COSE_Sign1 structure that
//!    carries `DeviceAuthentication` for the session transcript;
//! 4. the validity window `validFrom <= now <= validUntil`;
//! 5. each disclosed attribute: its tagged `IssuerSignedItem` hashes to the
//!    public digest, and that digest appears in the MSO's `valueDigests`.
//!
//! Like the original, the MSO parser matches byte patterns rather than
//! decoding CBOR in full, so it fixes the layout of the test credential.

#![cfg_attr(feature = "guest", no_std)]

extern crate alloc;
use alloc::vec::Vec;

use jolt::UntrustedAdvice;
use jolt_inlines_p256::{ecdsa_verify, P256Fr, P256Point, UnwrapOrSpoilProof};

/// Result codes. Only `VALID` means the presentation verifies.
pub const VALID: u32 = 1;
pub const MALFORMED: u32 = 0;
pub const NO_DEVICE_KEY: u32 = 3;
pub const NOT_YET_VALID: u32 = 5;
pub const EXPIRED: u32 = 6;
pub const ATTRIBUTE_COUNT: u32 = 7;
pub const ATTRIBUTE_DIGEST: u32 = 8;
pub const ATTRIBUTE_NOT_SIGNED: u32 = 9;
pub const NO_VALIDITY: u32 = 10;

const DOC_TYPE: &[u8] = b"org.iso.18013.5.1.mDL";

/// `["Signature1", h'a10126', h'', bstr .size 2 ...]`: the COSE_Sign1
/// Sig_structure prefix for ES256 with an MSO of 256 to 65535 bytes.
const ISSUER_SIG_PREFIX: [u8; 18] = [
    0x84, 0x6A, 0x53, 0x69, 0x67, 0x6E, 0x61, 0x74, 0x75, 0x72, 0x65, 0x31, 0x43, 0xA1, 0x01, 0x26,
    0x40, 0x59,
];

fn sha256(data: &[u8]) -> [u8; 32] {
    jolt_inlines_sha2::Sha256::digest(data)
}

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
fn verify_ecdsa_p256(x: &[u8; 32], y: &[u8; 32], r: &[u8; 32], s: &[u8; 32], digest: &[u8; 32]) {
    let z = P256Fr::from_u64_arr(&be_to_limbs(digest)).unwrap_or_spoil_proof();
    let r = P256Fr::from_u64_arr(&be_to_limbs(r)).unwrap_or_spoil_proof();
    let s = P256Fr::from_u64_arr(&be_to_limbs(s)).unwrap_or_spoil_proof();
    let (x, y) = (be_to_limbs(x), be_to_limbs(y));
    let q = P256Point::from_u64_arr(&[x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3]])
        .unwrap_or_spoil_proof();
    ecdsa_verify(z, r, s, q).unwrap_or_spoil_proof();
}

fn find(buf: &[u8], pattern: &[u8], start: usize) -> Option<usize> {
    if pattern.is_empty() || buf.len() < pattern.len() || start > buf.len() - pattern.len() {
        return None;
    }
    (start..=buf.len() - pattern.len()).find(|&i| &buf[i..i + pattern.len()] == pattern)
}

/// The `tag(0) text(20)` date that follows `keyword` within 64 bytes.
fn tagged_date(mso: &[u8], keyword: &[u8]) -> Option<[u8; 20]> {
    let at = find(mso, keyword, 0)? + keyword.len();
    let end = core::cmp::min(at + 64, mso.len());
    let i = (at..end.saturating_sub(21)).find(|&i| mso[i] == 0xC0 && mso[i + 1] == 0x74)?;
    let mut date = [0u8; 20];
    date.copy_from_slice(&mso[i + 2..i + 22]);
    Some(date)
}

/// The 32-byte digests between `valueDigests` and `deviceKeyInfo`.
fn value_digests(mso: &[u8]) -> Vec<[u8; 32]> {
    let mut digests = Vec::new();
    let Some(start) = find(mso, b"valueDigests", 0) else {
        return digests;
    };
    let end = find(mso, b"deviceKeyInfo", start).unwrap_or(mso.len());
    let mut i = start + 12;
    while i + 34 <= end {
        if mso[i] == 0x58 && mso[i + 1] == 0x20 {
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&mso[i + 2..i + 34]);
            digests.push(digest);
            i += 34;
        } else {
            i += 1;
        }
    }
    digests
}

/// The COSE_Key coordinates `-2` (x) and `-3` (y) after `deviceKey`.
fn device_key(mso: &[u8]) -> Option<([u8; 32], [u8; 32])> {
    let start = find(mso, b"deviceKey", 0)? + 9;
    let x_at = find(mso, &[0x21, 0x58, 0x20], start)? + 3;
    let y_at = find(mso, &[0x22, 0x58, 0x20], x_at + 32)? + 3;
    if y_at + 32 > mso.len() {
        return None;
    }
    let (mut x, mut y) = ([0u8; 32], [0u8; 32]);
    x.copy_from_slice(&mso[x_at..x_at + 32]);
    y.copy_from_slice(&mso[y_at..y_at + 32]);
    Some((x, y))
}

/// CBOR byte-string header for `len < 65536`.
fn bstr_header(out: &mut Vec<u8>, len: usize) {
    if len < 24 {
        out.push(0x40 + len as u8);
    } else if len < 256 {
        out.extend_from_slice(&[0x58, len as u8]);
    } else {
        out.extend_from_slice(&[0x59, (len >> 8) as u8, len as u8]);
    }
}

/// The digest the device signs: the COSE_Sign1 Sig_structure over
/// `#6.24(bstr .cbor DeviceAuthentication)` with empty device name spaces.
pub fn device_auth_digest(transcript: &[u8]) -> [u8; 32] {
    let mut auth = Vec::with_capacity(transcript.len() + 48);
    auth.extend_from_slice(&[0x84, 0x74]);
    auth.extend_from_slice(b"DeviceAuthentication");
    auth.extend_from_slice(transcript);
    auth.push(0x75);
    auth.extend_from_slice(DOC_TYPE);
    auth.extend_from_slice(&[0xD8, 0x18, 0x41, 0xA0]);

    let mut tagged = Vec::with_capacity(auth.len() + 5);
    tagged.extend_from_slice(&[0xD8, 0x18]);
    bstr_header(&mut tagged, auth.len());
    tagged.extend_from_slice(&auth);

    let mut sig = Vec::with_capacity(tagged.len() + 20);
    sig.extend_from_slice(&[0x84, 0x6A]);
    sig.extend_from_slice(b"Signature1");
    sig.extend_from_slice(&[0x43, 0xA1, 0x01, 0x26, 0x40]);
    bstr_header(&mut sig, tagged.len());
    sig.extend_from_slice(&tagged);
    sha256(&sig)
}

/// The digest the issuer signs over an MSO of 256 to 65535 bytes.
pub fn issuer_digest(mso: &[u8]) -> [u8; 32] {
    let mut input = Vec::with_capacity(ISSUER_SIG_PREFIX.len() + 2 + mso.len());
    input.extend_from_slice(&ISSUER_SIG_PREFIX);
    input.extend_from_slice(&[(mso.len() >> 8) as u8, mso.len() as u8]);
    input.extend_from_slice(mso);
    sha256(&input)
}

struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.at.checked_add(len)?;
        let out = self.bytes.get(self.at..end)?;
        self.at = end;
        Some(out)
    }

    fn array<const N: usize>(&mut self) -> Option<[u8; N]> {
        let mut out = [0u8; N];
        out.copy_from_slice(self.take(N)?);
        Some(out)
    }

    fn u16(&mut self) -> Option<usize> {
        Some(u16::from_le_bytes(self.array()?) as usize)
    }

    fn u32(&mut self) -> Option<usize> {
        Some(u32::from_le_bytes(self.array()?) as usize)
    }
}

/// Verifies an mDOC presentation and returns [`VALID`] or a failure code.
/// A bad signature or an off-curve key spoils the proof instead.
///
/// Credential (untrusted advice, hidden):
/// `[4: mso_len][mso][32: issuer r][32: issuer s][32: device r][32: device s]`
/// `[2: n][n × ([4: len][tagged IssuerSignedItem])]`
///
/// Public input:
/// `[32: issuer x][32: issuer y][20: now][4: len][session transcript]`
/// `[2: n][n × 32: disclosed digest]`
///
/// Lengths are little-endian.
#[jolt::provable(
    max_input_size = 4096,
    max_untrusted_advice_size = 4096,
    stack_size = 65536,
    max_trace_length = 2097152
)]
fn verify_mdoc(credential: UntrustedAdvice<Vec<u8>>, public_input: Vec<u8>) -> u32 {
    let mut cred = Reader {
        bytes: &credential,
        at: 0,
    };
    let mut public = Reader {
        bytes: &public_input,
        at: 0,
    };
    let Some(parsed) = (|| {
        let mso_len = cred.u32()?;
        let mso = cred.take(mso_len)?;
        let issuer_sig: ([u8; 32], [u8; 32]) = (cred.array()?, cred.array()?);
        let device_sig: ([u8; 32], [u8; 32]) = (cred.array()?, cred.array()?);
        let items = (0..cred.u16()?)
            .map(|_| {
                let len = cred.u32()?;
                cred.take(len)
            })
            .collect::<Option<Vec<_>>>()?;
        let issuer_key: ([u8; 32], [u8; 32]) = (public.array()?, public.array()?);
        let now: [u8; 20] = public.array()?;
        let transcript_len = public.u32()?;
        let transcript = public.take(transcript_len)?;
        let disclosed = (0..public.u16()?)
            .map(|_| public.array::<32>())
            .collect::<Option<Vec<_>>>()?;
        Some((
            mso, issuer_sig, device_sig, items, issuer_key, now, transcript, disclosed,
        ))
    })() else {
        return MALFORMED;
    };
    let (mso, issuer_sig, device_sig, items, issuer_key, now, transcript, disclosed) = parsed;
    if !(256..65536).contains(&mso.len()) {
        return MALFORMED;
    }

    jolt::start_cycle_tracking("sha256_issuer");
    let digest = issuer_digest(mso);
    jolt::end_cycle_tracking("sha256_issuer");

    jolt::start_cycle_tracking("ecdsa_issuer");
    verify_ecdsa_p256(
        &issuer_key.0,
        &issuer_key.1,
        &issuer_sig.0,
        &issuer_sig.1,
        &digest,
    );
    jolt::end_cycle_tracking("ecdsa_issuer");

    jolt::start_cycle_tracking("device_key");
    let Some((device_x, device_y)) = device_key(mso) else {
        return NO_DEVICE_KEY;
    };
    jolt::end_cycle_tracking("device_key");

    jolt::start_cycle_tracking("sha256_device_auth");
    let digest = device_auth_digest(transcript);
    jolt::end_cycle_tracking("sha256_device_auth");

    jolt::start_cycle_tracking("ecdsa_device");
    verify_ecdsa_p256(&device_x, &device_y, &device_sig.0, &device_sig.1, &digest);
    jolt::end_cycle_tracking("ecdsa_device");

    jolt::start_cycle_tracking("validity");
    let (Some(from), Some(until)) = (
        tagged_date(mso, b"validFrom"),
        tagged_date(mso, b"validUntil"),
    ) else {
        return NO_VALIDITY;
    };
    // ISO 8601 `YYYY-MM-DDThh:mm:ssZ` strings compare lexicographically.
    if now < from {
        return NOT_YET_VALID;
    }
    if now > until {
        return EXPIRED;
    }
    jolt::end_cycle_tracking("validity");

    jolt::start_cycle_tracking("attributes");
    if items.len() != disclosed.len() {
        return ATTRIBUTE_COUNT;
    }
    let signed = value_digests(mso);
    for (item, expected) in items.iter().zip(&disclosed) {
        let digest = sha256(item);
        if digest != *expected {
            return ATTRIBUTE_DIGEST;
        }
        if !signed.contains(&digest) {
            return ATTRIBUTE_NOT_SIGNED;
        }
    }
    jolt::end_cycle_tracking("attributes");

    VALID
}
