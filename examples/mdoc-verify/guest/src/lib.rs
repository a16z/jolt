//! mDOC (ISO 18013-5) presentation check, after Longfellow's mdoc circuit.
//!
//! Ported from Sagar Dhawan's `longfellow-jolt` guest. The credential is
//! untrusted advice, so a zero-knowledge proof hides it; the issuer key, the
//! session transcript, the current time, and the disclosed attributes (name
//! space, identifier, and value) are public inputs.
//!
//! The statement checks, in order:
//! 1. the issuer's ECDSA P-256 signature over the COSE_Sign1 structure that
//!    carries the Mobile Security Object (MSO);
//! 2. the device key read from the MSO's `deviceKeyInfo`;
//! 3. the device's ECDSA P-256 signature over the COSE_Sign1 structure that
//!    carries `DeviceAuthentication` for the session transcript;
//! 4. the validity window `validFrom <= now <= validUntil`;
//! 5. each disclosed attribute: a hidden tagged `IssuerSignedItem` carries the
//!    public identifier and value, and it hashes to the digest that the MSO's
//!    `valueDigests` store under the item's `digestID` in the public name
//!    space. The item's `digestID`, salt, and digest stay hidden.
//!
//! Like the original, the MSO parser matches byte patterns rather than
//! decoding CBOR in full, so it fixes the layout of the test credential.
//!
//! [`verify_mdoc_mldsa`] and [`verify_mdoc_mldsa_plain`] check the same
//! statement with ML-DSA-44 issuer and device signatures, with and without
//! inlines. Their public input carries the issuer key in expanded form
//! (`mldsa_verifier::expand_public_key`), which the relying party computes
//! from the issuer key it trusts, so the guest does not sample the issuer's
//! matrix `A_hat`. The device key is hidden, so the guest expands it.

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
pub const ATTRIBUTE_MISMATCH: u32 = 8;
pub const ATTRIBUTE_NOT_SIGNED: u32 = 9;
pub const NO_VALIDITY: u32 = 10;

const DOC_TYPE: &[u8] = b"org.iso.18013.5.1.mDL";

/// Nesting bound for the CBOR value of a disclosed attribute.
const MAX_VALUE_DEPTH: u32 = 8;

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

/// The digest that the MSO's `valueDigests`, a map
/// `{ name space => { digestID => bstr .size 32 } }`, store under `digest_id`
/// in `namespace`.
fn signed_digest(mso: &[u8], namespace: &[u8], digest_id: u64) -> Option<[u8; 32]> {
    let key = b"\x6CvalueDigests";
    let mut map = Reader {
        bytes: mso,
        at: find(mso, key, 0)? + key.len(),
    };
    for _ in 0..map.expect(5)? {
        let name = map.string(3)?;
        for _ in 0..map.expect(5)? {
            let id = map.expect(0)?;
            let digest = map.string(2)?;
            if name == namespace && id == digest_id {
                return digest.try_into().ok();
            }
        }
    }
    None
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

    /// The major type and argument of a CBOR item head. Indefinite lengths
    /// are malformed.
    fn head(&mut self) -> Option<(u8, u64)> {
        let [first] = self.array()?;
        let argument = match first & 0x1F {
            short @ 0..=23 => u64::from(short),
            24 => u64::from(u8::from_be_bytes(self.array()?)),
            25 => u64::from(u16::from_be_bytes(self.array()?)),
            26 => u64::from(u32::from_be_bytes(self.array()?)),
            27 => u64::from_be_bytes(self.array()?),
            _ => return None,
        };
        Some((first >> 5, argument))
    }

    /// The argument of a CBOR head of major type `major`.
    fn expect(&mut self, major: u8) -> Option<u64> {
        let (found, argument) = self.head()?;
        (found == major).then_some(argument)
    }

    /// The content of a CBOR byte string (`major = 2`) or text string
    /// (`major = 3`).
    fn string(&mut self, major: u8) -> Option<&'a [u8]> {
        let len = self.expect(major)?;
        self.take(usize::try_from(len).ok()?)
    }

    /// Skips one CBOR item nested at most `depth` levels deep.
    fn skip(&mut self, depth: u32) -> Option<()> {
        let (major, argument) = self.head()?;
        let children = match major {
            2 | 3 => {
                let _ = self.take(usize::try_from(argument).ok()?)?;
                0
            }
            4 => argument,
            5 => argument.checked_mul(2)?,
            6 => 1,
            _ => 0,
        };
        for _ in 0..children {
            self.skip(depth.checked_sub(1)?)?;
        }
        Some(())
    }
}

/// A disclosed attribute: its name space, its identifier, and the CBOR
/// encoding of its value.
struct Attribute<'a> {
    namespace: &'a [u8],
    identifier: &'a [u8],
    value: &'a [u8],
}

impl<'a> Attribute<'a> {
    /// The disclosed attributes in the public-input layout
    /// `[2: n][n × ([2: len][name space][2: len][identifier][2: len][CBOR value])]`.
    fn read_list(public: &mut Reader<'a>) -> Option<Vec<Self>> {
        (0..public.u16()?)
            .map(|_| {
                let mut field = || {
                    let len = public.u16()?;
                    public.take(len)
                };
                Some(Attribute {
                    namespace: field()?,
                    identifier: field()?,
                    value: field()?,
                })
            })
            .collect()
    }

    /// The `digestID` of `item`, a tagged `IssuerSignedItem`
    /// `#6.24(bstr .cbor { digestID, random, elementIdentifier, elementValue })`,
    /// when the item carries this attribute's identifier and value. Fails with
    /// [`MALFORMED`] or [`ATTRIBUTE_MISMATCH`].
    fn digest_id(&self, item: &[u8]) -> Result<u64, u32> {
        let mut tagged = Reader { bytes: item, at: 0 };
        let parsed = (|| {
            if tagged.head()? != (6, 24) {
                return None;
            }
            let fields = tagged.string(2)?;
            let mut map = Reader {
                bytes: fields,
                at: 0,
            };
            if tagged.at != item.len() || map.head()? != (5, 4) {
                return None;
            }
            let (mut digest_id, mut random, mut identifier, mut value) = (None, None, None, None);
            for _ in 0..4 {
                match map.string(3)? {
                    b"digestID" => digest_id = Some(map.expect(0)?),
                    b"random" => random = Some(map.string(2)?),
                    b"elementIdentifier" => identifier = Some(map.string(3)?),
                    b"elementValue" => {
                        let start = map.at;
                        map.skip(MAX_VALUE_DEPTH)?;
                        value = fields.get(start..map.at);
                    }
                    _ => return None,
                }
            }
            // Four entries with four distinct keys: a repeated key leaves another absent.
            let _ = random?;
            (map.at == fields.len()).then_some((digest_id?, identifier?, value?))
        })();
        let (digest_id, identifier, value) = parsed.ok_or(MALFORMED)?;
        if identifier != self.identifier || value != self.value {
            return Err(ATTRIBUTE_MISMATCH);
        }
        Ok(digest_id)
    }
}

/// Checks that each hidden item carries its disclosed attribute and that the
/// MSO signs the item's digest, computed by `sha256`, under the item's
/// `digestID` in the attribute's name space. Returns [`VALID`] or a failure
/// code.
fn check_attributes(
    mso: &[u8],
    items: &[&[u8]],
    disclosed: &[Attribute],
    sha256: impl Fn(&[u8]) -> [u8; 32],
) -> u32 {
    if items.len() != disclosed.len() {
        return ATTRIBUTE_COUNT;
    }
    for (item, attribute) in items.iter().zip(disclosed) {
        let digest_id = match attribute.digest_id(item) {
            Ok(digest_id) => digest_id,
            Err(code) => return code,
        };
        if signed_digest(mso, attribute.namespace, digest_id) != Some(sha256(item)) {
            return ATTRIBUTE_NOT_SIGNED;
        }
    }
    VALID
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
/// `[2: n][n × ([2: len][name space][2: len][identifier][2: len][CBOR value])]`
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
        let disclosed = Attribute::read_list(&mut public)?;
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
    let result = check_attributes(mso, &items, &disclosed, sha256);
    jolt::end_cycle_tracking("attributes");
    result
}

// ML-DSA-44 variant. Both signatures are ML-DSA-44 (FIPS 204) with the empty
// context, as in a post-quantum mdoc. The COSE algorithm identifier of
// ML-DSA-44 is -48, and the device key is a COSE_Key of key type AKP (7).

/// Result code when the issuer's ML-DSA-44 signature does not verify.
pub const ISSUER_SIGNATURE: u32 = 11;
/// Result code when the device's ML-DSA-44 signature does not verify.
pub const DEVICE_SIGNATURE: u32 = 12;

/// FIPS 204 Table 2 sizes of an ML-DSA-44 public key and signature.
pub const MLDSA44_PUBLIC_KEY_BYTES: usize = 1312;
pub const MLDSA44_SIGNATURE_BYTES: usize = 2420;
/// Size of an expanded ML-DSA-44 key, `mldsa_verifier::expanded_key_len(44)`:
/// `tr`, the 4 × 4 matrix `A_hat` and the four rows of `NTT(-t1 * 2^d)`.
pub const MLDSA44_EXPANDED_KEY_BYTES: usize = 64 + 20 * 1024;

/// The protected header `{1: -48}` (alg ML-DSA-44) as a byte string.
const MLDSA44_PROTECTED: [u8; 5] = [0x44, 0xA1, 0x01, 0x38, 0x2F];

/// `deviceKey: {1: 7, 3: -48, -1: bstr .size 1312}`, the text key followed by
/// the head of an AKP COSE_Key for ML-DSA-44 up to its public key bytes.
const MLDSA44_DEVICE_KEY: [u8; 20] = [
    0x69, b'd', b'e', b'v', b'i', b'c', b'e', b'K', b'e', b'y', 0xA3, 0x01, 0x07, 0x03, 0x38, 0x2F,
    0x20, 0x59, 0x05, 0x20,
];

/// The ML-DSA-44 public key in the MSO's `deviceKeyInfo`, and the MSO bytes
/// after it.
fn mldsa44_device_key(mso: &[u8]) -> Option<(&[u8], &[u8])> {
    let at = find(mso, &MLDSA44_DEVICE_KEY, 0)? + MLDSA44_DEVICE_KEY.len();
    let key = mso.get(at..at + MLDSA44_PUBLIC_KEY_BYTES)?;
    Some((key, &mso[at + MLDSA44_PUBLIC_KEY_BYTES..]))
}

/// The COSE_Sign1 Sig_structure `["Signature1", h'a101382f', h'', payload]`
/// that an ML-DSA-44 signer signs, for a payload of 256 to 65535 bytes.
fn mldsa44_sig_structure(payload: &[u8]) -> Vec<u8> {
    let mut input = Vec::with_capacity(payload.len() + 20);
    input.extend_from_slice(&[0x84, 0x6A]);
    input.extend_from_slice(b"Signature1");
    input.extend_from_slice(&MLDSA44_PROTECTED);
    input.push(0x40);
    bstr_header(&mut input, payload.len());
    input.extend_from_slice(payload);
    input
}

/// The message the issuer signs: the Sig_structure over the MSO.
pub fn mldsa44_issuer_message(mso: &[u8]) -> Vec<u8> {
    mldsa44_sig_structure(mso)
}

/// The message the device signs: the Sig_structure over
/// `#6.24(bstr .cbor DeviceAuthentication)` with empty device name spaces.
pub fn mldsa44_device_message(transcript: &[u8]) -> Vec<u8> {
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
    mldsa44_sig_structure(&tagged)
}

/// A byte string that postcard decodes with one copy. Postcard encodes a
/// `Vec<u8>` and a byte string alike (a varint length, then the bytes), but
/// decodes a `Vec<u8>` one element at a time, at about 18 guest cycles per
/// byte, which the 20 KiB expanded issuer key would make the largest cost
/// outside the signatures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bytes(pub Vec<u8>);

impl core::ops::Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl serde::Serialize for Bytes {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(&self.0)
    }
}

impl<'de> serde::Deserialize<'de> for Bytes {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Visitor;

        impl serde::de::Visitor<'_> for Visitor {
            type Value = Bytes;

            fn expecting(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
                formatter.write_str("a byte string")
            }

            fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Bytes, E> {
                Ok(Bytes(bytes.to_vec()))
            }
        }

        deserializer.deserialize_bytes(Visitor)
    }
}

/// The hash and signature primitives, with or without inlines.
trait Primitives {
    fn sha256(data: &[u8]) -> [u8; 32];
    /// ML-DSA-44 verification with the empty context (FIPS 204 Algorithm 3).
    fn verify_mldsa44(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool;
    /// [`Primitives::verify_mldsa44`] against an expanded key.
    fn verify_mldsa44_expanded(expanded: &[u8], msg: &[u8], sig: &[u8]) -> bool;
}

/// SHA-256, SHAKE, NTT256 and DOT8 inlines.
struct Inlines;

impl Primitives for Inlines {
    fn sha256(data: &[u8]) -> [u8; 32] {
        sha256(data)
    }

    fn verify_mldsa44(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool {
        let message = mldsa_verifier::Message::Pure { ctx: &[], msg };
        mldsa_verifier::verify_inlines(44, pk, &message, sig)
    }

    fn verify_mldsa44_expanded(expanded: &[u8], msg: &[u8], sig: &[u8]) -> bool {
        let message = mldsa_verifier::Message::Pure { ctx: &[], msg };
        mldsa_verifier::verify_expanded_inlines(44, expanded, &message, sig)
    }
}

/// No inlines: RustCrypto SHA-256, and the ML-DSA verifier's plain backend
/// (SHAKE, the NTT and the dot product written for the guest).
struct Plain;

impl Primitives for Plain {
    fn sha256(data: &[u8]) -> [u8; 32] {
        use sha2::Digest;
        sha2::Sha256::digest(data).into()
    }

    fn verify_mldsa44(pk: &[u8], msg: &[u8], sig: &[u8]) -> bool {
        let message = mldsa_verifier::Message::Pure { ctx: &[], msg };
        mldsa_verifier::verify_plain(44, pk, &message, sig)
    }

    fn verify_mldsa44_expanded(expanded: &[u8], msg: &[u8], sig: &[u8]) -> bool {
        let message = mldsa_verifier::Message::Pure { ctx: &[], msg };
        mldsa_verifier::verify_expanded_plain(44, expanded, &message, sig)
    }
}

/// The checks of [`verify_mdoc`] with ML-DSA-44 signatures. A signature that
/// does not verify returns [`ISSUER_SIGNATURE`] or [`DEVICE_SIGNATURE`].
fn verify_mdoc_mldsa44<P: Primitives>(credential: &[u8], public_input: &[u8]) -> u32 {
    let mut cred = Reader {
        bytes: credential,
        at: 0,
    };
    let mut public = Reader {
        bytes: public_input,
        at: 0,
    };
    let Some(parsed) = (|| {
        let mso_len = cred.u32()?;
        let mso = cred.take(mso_len)?;
        let issuer_sig = cred.take(MLDSA44_SIGNATURE_BYTES)?;
        let device_sig = cred.take(MLDSA44_SIGNATURE_BYTES)?;
        let items = (0..cred.u16()?)
            .map(|_| {
                let len = cred.u32()?;
                cred.take(len)
            })
            .collect::<Option<Vec<_>>>()?;
        let issuer_key = public.take(MLDSA44_EXPANDED_KEY_BYTES)?;
        let now: [u8; 20] = public.array()?;
        let transcript_len = public.u32()?;
        let transcript = public.take(transcript_len)?;
        let disclosed = Attribute::read_list(&mut public)?;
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

    jolt::start_cycle_tracking("mldsa_issuer");
    let message = mldsa44_issuer_message(mso);
    let issuer_ok = P::verify_mldsa44_expanded(issuer_key, &message, issuer_sig);
    jolt::end_cycle_tracking("mldsa_issuer");
    if !issuer_ok {
        return ISSUER_SIGNATURE;
    }

    let Some((device_key, after_device_key)) = mldsa44_device_key(mso) else {
        return NO_DEVICE_KEY;
    };

    jolt::start_cycle_tracking("mldsa_device");
    let message = mldsa44_device_message(transcript);
    let device_ok = P::verify_mldsa44(device_key, &message, device_sig);
    jolt::end_cycle_tracking("mldsa_device");
    if !device_ok {
        return DEVICE_SIGNATURE;
    }

    // The guest searches for the validity dates only after the device key,
    // which is where the MSO CDDL in ISO 18013-5 places `validityInfo`, and
    // rejects an MSO that orders them the other way. The holder chooses the
    // device key, and the 32-byte `rho` of an ML-DSA key can hold any bytes,
    // including a forged `validFrom` date that a search from the start of the
    // MSO would find first. Skipping the key's 1,312 bytes also saves most of
    // the search's cycles.
    let (Some(from), Some(until)) = (
        tagged_date(after_device_key, b"validFrom"),
        tagged_date(after_device_key, b"validUntil"),
    ) else {
        return NO_VALIDITY;
    };
    if now < from {
        return NOT_YET_VALID;
    }
    if now > until {
        return EXPIRED;
    }

    jolt::start_cycle_tracking("attributes");
    let result = check_attributes(mso, &items, &disclosed, P::sha256);
    jolt::end_cycle_tracking("attributes");
    result
}

/// [`verify_mdoc`] with ML-DSA-44 issuer and device signatures, using the
/// SHA-256, SHAKE, NTT256 and DOT8 inlines.
///
/// Credential (untrusted advice, hidden):
/// `[4: mso_len][mso][2420: issuer signature][2420: device signature]`
/// `[2: n][n × ([4: len][tagged IssuerSignedItem])]`
///
/// Public input:
/// `[20544: expanded issuer key][20: now][4: len][session transcript]`
/// `[2: n][n × ([2: len][name space][2: len][identifier][2: len][CBOR value])]`,
/// where the relying party computes the expanded key from the issuer's public
/// key with `mldsa_verifier::expand_public_key(44, ..)`.
#[jolt::provable(
    max_input_size = 32768,
    max_untrusted_advice_size = 8192,
    stack_size = 131072,
    max_trace_length = 2097152
)]
fn verify_mdoc_mldsa(credential: UntrustedAdvice<Bytes>, public_input: Bytes) -> u32 {
    verify_mdoc_mldsa44::<Inlines>(&credential, &public_input)
}

/// [`verify_mdoc_mldsa`] with no inlines: RustCrypto SHA-256 and the ML-DSA
/// verifier's plain backend (`mldsa_verifier::verify_expanded_plain` for
/// the issuer, `mldsa_verifier::verify_plain` for the device).
#[jolt::provable(
    max_input_size = 32768,
    max_untrusted_advice_size = 8192,
    stack_size = 131072,
    max_trace_length = 4194304
)]
fn verify_mdoc_mldsa_plain(credential: UntrustedAdvice<Bytes>, public_input: Bytes) -> u32 {
    verify_mdoc_mldsa44::<Plain>(&credential, &public_input)
}
