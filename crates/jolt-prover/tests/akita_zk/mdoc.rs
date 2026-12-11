//! The mDOC presentation workload for `examples/mdoc-verify/guest`.
//!
//! The MSO, the `age_over_18` item, and the session transcript are the first
//! example in Longfellow's `mdoc_examples.h`. Longfellow does not publish the
//! issuer's or the device's signing key, so the fixture signs with fixed test
//! keys: it writes the test device key into the MSO's `deviceKeyInfo`, then
//! signs the MSO as the issuer and the session transcript as the device.

use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
use sha2::{Digest, Sha256};

use super::support::{self, GuestCase, PreparedGuest};

const MSO: &str = concat!(
    "a66776657273696f6e63312e306f646967657374416c676f726974686d675348412d32353667646f6354797065756f72",
    "672e69736f2e31383031332e352e312e6d444c6c76616c756544696765737473a1716f72672e69736f2e31383031332e",
    "352e31a50058200d9854db51486ff44907bc614ffaea93dae1a89ead40263f901ae6ce41264621015820adf6a333036a",
    "defc4890df38e0f737229085a9b0ba7c0719d392405d74462377025820a0a14a5aa1b336844d8f8d148ed44fd2ccc66f",
    "54d8782b70fb7713fb3c93f55603582097b0184edde399cb7dea2d7d279a456990d9f312467163787e1ba7660a5c086f",
    "045820af0b9fe7245ca9a59f64b1aa82cc2c1ab1386f77956493836297c8a84d2ae0b46d6465766963654b6579496e66",
    "6fa1696465766963654b6579a401022001215820c314a7abba07e40e64ae87db4ad9718013fd398e6e2317b304f57fc9",
    "accab9f5225820edb8b0230ccc98dd42cdff89a8d1e25ff8d1a7fa389e92dc8f01af985a79efcc6c76616c6964697479",
    "496e666fa3667369676e6564c074323032342d30312d32355432313a31323a35395a6976616c696446726f6dc0743230",
    "32342d30312d32355432313a31323a35395a6a76616c6964556e74696cc074323032352d30312d32355432313a31323a",
    "35395a",
);

/// `IssuerSignedItem` for `age_over_18 = true`, before its `#6.24` tag.
const AGE_OVER_18: &str = concat!(
    "a4686469676573744944006672616e646f6d50f11059eb6fbce62655dfbd6f83b8967071656c656d656e744964656e74",
    "69666965726b6167655f6f7665725f31386c656c656d656e7456616c7565f5",
);

const TRANSCRIPT: &str = concat!(
    "83f6f68471416e64726f696448616e646f766572763158202e1005b3a9c8f0df04db423001c8b53903fed071ba5024c3",
    "ba69740e62d4917e5819636f6d2e616e64726f69642e6d646c2e6170707265616465725820d8e73c7060e3e80d3defc2",
    "634eb04d08c656e26068d8a563f5b94585dae14fad",
);

const ISSUER_KEY: &str = "c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721";
const DEVICE_KEY: &str = "a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2";
const NOW: &[u8; 20] = b"2024-06-01T00:00:00Z";
const VALID: u32 = 1;

fn hex(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).expect("hex fixture"))
        .collect()
}

fn sha256(data: &[u8]) -> [u8; 32] {
    Sha256::digest(data).into()
}

fn key(text: &str) -> SigningKey {
    SigningKey::from_slice(&hex(text)).expect("P-256 test key")
}

/// The uncompressed public key `(x, y)`.
fn public(key: &SigningKey) -> ([u8; 32], [u8; 32]) {
    let point = key.verifying_key().to_sec1_point(false);
    let bytes = point.as_bytes();
    (
        bytes[1..33].try_into().expect("x coordinate"),
        bytes[33..65].try_into().expect("y coordinate"),
    )
}

/// `r || s` of the ECDSA signature on a SHA-256 digest.
fn sign(key: &SigningKey, digest: &[u8; 32]) -> Vec<u8> {
    let signature: Signature = key.sign_prehash(digest).expect("ECDSA signature");
    let (r, s) = signature.split_bytes();
    [r.as_slice(), s.as_slice()].concat()
}

fn bstr_header(out: &mut Vec<u8>, len: usize) {
    match len {
        0..=23 => out.push(0x40 + len as u8),
        24..=255 => out.extend_from_slice(&[0x58, len as u8]),
        _ => out.extend_from_slice(&[0x59, (len >> 8) as u8, len as u8]),
    }
}

fn issuer_digest(mso: &[u8]) -> [u8; 32] {
    let mut input = hex("846a5369676e61747572653143a1012640");
    input.push(0x59);
    input.extend_from_slice(&(mso.len() as u16).to_be_bytes());
    input.extend_from_slice(mso);
    sha256(&input)
}

fn device_auth_digest(transcript: &[u8]) -> [u8; 32] {
    let mut auth = vec![0x84, 0x74];
    auth.extend_from_slice(b"DeviceAuthentication");
    auth.extend_from_slice(transcript);
    auth.push(0x75);
    auth.extend_from_slice(b"org.iso.18013.5.1.mDL");
    auth.extend_from_slice(&[0xD8, 0x18, 0x41, 0xA0]);
    let mut tagged = vec![0xD8, 0x18];
    bstr_header(&mut tagged, auth.len());
    tagged.extend_from_slice(&auth);
    let mut input = vec![0x84, 0x6A];
    input.extend_from_slice(b"Signature1");
    input.extend_from_slice(&[0x43, 0xA1, 0x01, 0x26, 0x40]);
    bstr_header(&mut input, tagged.len());
    input.extend_from_slice(&tagged);
    sha256(&input)
}

/// Replaces the 32 bytes after the first `marker` that follows `deviceKey`.
fn patch(mso: &mut [u8], marker: [u8; 3], value: &[u8; 32]) {
    let start = mso
        .windows(9)
        .position(|w| w == b"deviceKey")
        .expect("deviceKey in MSO");
    let at = start
        + mso[start..]
            .windows(3)
            .position(|w| w == marker)
            .expect("COSE_Key coordinate in MSO")
        + 3;
    mso[at..at + 32].copy_from_slice(value);
}

/// The credential (untrusted advice) and public input of a valid
/// `age_over_18` presentation, in the guest's byte layouts.
pub fn presentation() -> (Vec<u8>, Vec<u8>) {
    let (issuer, device) = (key(ISSUER_KEY), key(DEVICE_KEY));
    let (device_x, device_y) = public(&device);
    let mut mso = hex(MSO);
    patch(&mut mso, [0x21, 0x58, 0x20], &device_x);
    patch(&mut mso, [0x22, 0x58, 0x20], &device_y);
    let transcript = hex(TRANSCRIPT);

    let mut item = vec![0xD8, 0x18];
    let untagged = hex(AGE_OVER_18);
    bstr_header(&mut item, untagged.len());
    item.extend_from_slice(&untagged);
    let disclosed = sha256(&item);
    assert!(
        mso.windows(32).any(|w| w == disclosed),
        "the item digest is digest 0 of the MSO"
    );

    let mut credential = (mso.len() as u32).to_le_bytes().to_vec();
    credential.extend_from_slice(&mso);
    credential.extend_from_slice(&sign(&issuer, &issuer_digest(&mso)));
    credential.extend_from_slice(&sign(&device, &device_auth_digest(&transcript)));
    credential.extend_from_slice(&1u16.to_le_bytes());
    credential.extend_from_slice(&(item.len() as u32).to_le_bytes());
    credential.extend_from_slice(&item);

    let (issuer_x, issuer_y) = public(&issuer);
    let mut public_input = [issuer_x, issuer_y].concat();
    public_input.extend_from_slice(NOW);
    public_input.extend_from_slice(&(transcript.len() as u32).to_le_bytes());
    public_input.extend_from_slice(&transcript);
    public_input.extend_from_slice(&1u16.to_le_bytes());
    public_input.extend_from_slice(&disclosed);
    (credential, public_input)
}

/// Builds and traces the valid presentation. `max_padded_trace_length`
/// matches the trace's own padded domain of `2^20` cycles.
pub fn mdoc() -> PreparedGuest {
    let (credential, public_input) = presentation();
    support::prepare(&GuestCase {
        func: Some("verify_mdoc"),
        stack_size: Some(1 << 16),
        max_untrusted_advice_size: Some(4096),
        inputs: postcard::to_stdvec(&public_input).expect("encode mdoc public input"),
        untrusted_advice: postcard::to_stdvec(&credential).expect("encode mdoc credential"),
        expected_output: Some(postcard::to_stdvec(&VALID).expect("encode mdoc output")),
        max_padded_trace_length: Some(1 << 20),
        ..GuestCase::new("mdoc-verify-guest")
    })
}
