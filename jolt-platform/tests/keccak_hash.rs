use jolt_platform::keccak::hash::{self, Calls, Hasher};
use keccak::Keccak;
use sha3::{Digest, Keccak256, Sha3_256};

const RATE_BYTES: usize = 136;

#[derive(Default)]
struct SoftwareCalls(Keccak);

impl SoftwareCalls {
    fn hash_node(&mut self, left: &[u64; 4], right: &[u64; 4], suffix: u64) -> [u64; 4] {
        let mut block = [0; 17];
        block[..4].copy_from_slice(left);
        block[4..8].copy_from_slice(right);
        block[8] = suffix;
        block[16] = 1 << 63;

        let mut state = [0; 25];
        self.absorb_rate(&mut state, &block);
        let [a, b, c, d, ..] = state;
        [a, b, c, d]
    }
}

impl Calls for SoftwareCalls {
    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        for (lane, word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        self.0.with_f1600(|permute| permute(state));
    }

    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        self.hash_node(left, right, 0x06)
    }

    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        self.hash_node(left, right, 0x01)
    }
}

fn digest_bytes(words: [u64; 4]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        *chunk = word.to_le_bytes();
    }
    bytes
}

fn assert_matches_reference<D: Digest>(
    start: fn(SoftwareCalls) -> Hasher<SoftwareCalls>,
    one_shot: fn(&mut SoftwareCalls, &[u8]) -> [u64; 4],
    one_shot_words: fn(&mut SoftwareCalls, &[u64]) -> [u64; 4],
) {
    let input: [u8; 3 * RATE_BYTES + 1] = std::array::from_fn(|i| (37 * i + i / 7) as u8);
    let mut calls = SoftwareCalls::default();

    for len in 0..=input.len() {
        let message = &input[..len];
        let expected = D::digest(message);
        assert_eq!(
            digest_bytes(one_shot(&mut calls, message)).as_slice(),
            expected.as_slice(),
            "one-shot hash at length {len}"
        );

        let (words, remainder) = message.as_chunks::<8>();
        if remainder.is_empty() {
            let words: Vec<u64> = words.iter().copied().map(u64::from_le_bytes).collect();
            assert_eq!(
                digest_bytes(one_shot_words(&mut calls, &words)).as_slice(),
                expected.as_slice(),
                "word hash at length {len}"
            );
        }

        for split in 0..=len {
            let (first, second) = message.split_at(split);
            let mut hasher = start(SoftwareCalls::default());
            hasher.update(first);
            hasher.update(second);
            assert_eq!(
                digest_bytes(hasher.finalize()).as_slice(),
                expected.as_slice(),
                "streaming hash at length {len} split at {split}"
            );
        }
    }
}

#[derive(Default)]
struct CountingCalls {
    inner: SoftwareCalls,
    permutes: usize,
    absorbs: usize,
}

impl Calls for CountingCalls {
    fn permute(&mut self, state: &mut [u64; 25]) {
        self.permutes += 1;
        self.inner.0.with_f1600(|permute| permute(state));
    }

    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        self.absorbs += 1;
        self.inner.absorb_rate(state, block);
    }

    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        self.inner.sha3_node(left, right)
    }

    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        self.inner.keccak_node(left, right)
    }
}

#[repr(align(8))]
struct AlignedBuffer([u8; 3 * RATE_BYTES + 16]);

#[test]
fn sha3_256_matches_reference_at_every_length() {
    assert_matches_reference::<Sha3_256>(Hasher::sha3_256, hash::sha3_256, hash::sha3_256_words);
}

#[test]
fn keccak256_matches_reference_at_every_length() {
    assert_matches_reference::<Keccak256>(
        Hasher::keccak256,
        hash::keccak256,
        hash::keccak256_words,
    );
}

#[test]
fn matches_reference_at_every_alignment_offset() {
    let mut raw = AlignedBuffer([0; 3 * RATE_BYTES + 16]);
    for (i, byte) in raw.0.iter_mut().enumerate() {
        *byte = (37 * i + i / 7) as u8;
    }

    for offset in 0..8 {
        for len in 0..=(2 * RATE_BYTES + 9) {
            let message = &raw.0[offset..offset + len];
            let expected_keccak = Keccak256::digest(message);
            let expected_sha3 = Sha3_256::digest(message);

            let mut default_calls = SoftwareCalls::default();
            let mut counting_calls = CountingCalls::default();
            assert_eq!(
                digest_bytes(hash::keccak256(&mut default_calls, message)).as_slice(),
                expected_keccak.as_slice(),
                "default permute fallback keccak256 offset={offset} len={len}"
            );
            assert_eq!(
                digest_bytes(hash::keccak256(&mut counting_calls, message)).as_slice(),
                expected_keccak.as_slice(),
                "overridden permute keccak256 offset={offset} len={len}"
            );
            assert_eq!(
                digest_bytes(hash::sha3_256(&mut counting_calls, message)).as_slice(),
                expected_sha3.as_slice(),
                "overridden permute sha3_256 offset={offset} len={len}"
            );

            let mut stream = Hasher::keccak256(CountingCalls::default());
            let mid = len / 2;
            stream.update(&message[..mid]);
            stream.update(&message[mid..]);
            assert_eq!(
                digest_bytes(stream.finalize()).as_slice(),
                expected_keccak.as_slice(),
                "streaming offset={offset} len={len}"
            );
        }
    }
}

#[test]
fn counting_calls_uses_permute_and_aligned_absorb_rate() {
    let mut raw = AlignedBuffer([0x5a; 3 * RATE_BYTES + 16]);
    let mut single = CountingCalls::default();
    let _ = hash::keccak256(&mut single, &raw.0[..32]);
    assert_eq!((single.permutes, single.absorbs), (1, 0));

    let mut aligned_two_block = CountingCalls::default();
    let mut h = Hasher::keccak256(&mut aligned_two_block);
    h.update(&raw.0[..RATE_BYTES]);
    let _ = h.finalize();
    #[cfg(target_endian = "little")]
    assert_eq!(
        (aligned_two_block.absorbs, aligned_two_block.permutes),
        (1, 1)
    );
    #[cfg(not(target_endian = "little"))]
    assert_eq!(
        (aligned_two_block.absorbs, aligned_two_block.permutes),
        (0, 2)
    );

    raw.0[1] = 0x33;
    let mut unaligned_two_block = CountingCalls::default();
    let _ = hash::keccak256(&mut unaligned_two_block, &raw.0[1..1 + RATE_BYTES]);
    assert_eq!(
        (unaligned_two_block.absorbs, unaligned_two_block.permutes),
        (0, 2)
    );
}

#[test]
fn node_hashes_match_reference() {
    let message: [u8; 64] = std::array::from_fn(|i| (11 * i) as u8);
    let (left, right) = message.split_at(32);
    let left = std::array::from_fn(|i| u64::from_le_bytes(left.as_chunks::<8>().0[i]));
    let right = std::array::from_fn(|i| u64::from_le_bytes(right.as_chunks::<8>().0[i]));
    let mut calls = SoftwareCalls::default();

    assert_eq!(
        digest_bytes(hash::sha3_node(&mut calls, &left, &right)).as_slice(),
        Sha3_256::digest(message).as_slice()
    );
    assert_eq!(
        digest_bytes(hash::keccak_node(&mut calls, &left, &right)).as_slice(),
        Keccak256::digest(message).as_slice()
    );
}
