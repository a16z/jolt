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
