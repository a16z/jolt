use jolt_transcript::DigestHasher;
use sha3::Digest;
#[cfg(feature = "keccak256-digests")]
use sha3::Keccak256 as SoftwareDigest;
#[cfg(not(feature = "keccak256-digests"))]
use sha3::Sha3_256 as SoftwareDigest;

const RATE_BYTES: usize = 136;

#[test]
fn digest_matches_software_at_every_length_and_split() {
    let source: [u8; 3 * RATE_BYTES + 2] = std::array::from_fn(|i| (37 * i + i / 7) as u8);
    let (_, input) = source.split_at(1);
    for len in 0..=input.len() {
        let (message, _) = input.split_at(len);
        let expected = SoftwareDigest::digest(message);
        assert_eq!(DigestHasher::digest(message), expected, "length {len}");

        for split in 0..=len {
            let (prefix, suffix) = message.split_at(split);
            let mut hasher = DigestHasher::new();
            hasher.update(prefix);
            hasher.update(suffix);
            assert_eq!(hasher.finalize(), expected, "length {len}, split {split}");
        }
    }
}

#[test]
fn digest_can_be_reused_after_reset() {
    let message = [0x3a; RATE_BYTES + 1];
    let mut hasher = DigestHasher::new_with_prefix(message);
    hasher.reset();

    hasher.update(message);
    assert_eq!(hasher.finalize_reset(), SoftwareDigest::digest(message));
    assert_eq!(hasher.finalize(), SoftwareDigest::digest([]));
}
