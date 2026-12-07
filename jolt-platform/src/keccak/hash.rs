//! SHA3-256 and Keccak-256 hashing with a caller-supplied Keccak backend.
//!
//! Guests can use `Intrinsics` on RV64 zkVM configurations that implement the
//! instructions. Hosts can implement [`Calls`] to use the same hashing API.

const RATE_WORDS: usize = 17;
const WORD_BYTES: usize = size_of::<u64>();
const RATE_BYTES: usize = RATE_WORDS * WORD_BYTES;

#[inline(always)]
fn zeroed_words<const N: usize>() -> [u64; N] {
    // A register fill avoids the RV64IMAC sysroot memset in an RV64I guest.
    [if cfg!(target_arch = "riscv64") {
        core::hint::black_box(0)
    } else {
        0
    }; N]
}

/// Provides the Keccak backend for streaming digests and Merkle node hashes.
/// Words represent little-endian lanes. Node calls hash `left || right`.
pub trait Calls {
    /// XORs one complete 136-byte rate block into a state and permutes it.
    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]);
    /// Computes a Merkle parent from two 32-byte nodes with SHA3-256.
    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4];
    /// Computes a Merkle parent from two 32-byte nodes with Keccak-256.
    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4];
}

/// Runs sponge blocks and Merkle node hashes through the RV64 instructions.
/// Use only on a zkVM configuration that implements those instructions.
#[cfg(target_arch = "riscv64")]
#[derive(Clone, Copy, Debug, Default)]
pub struct Intrinsics;
#[cfg(target_arch = "riscv64")]
impl Calls for Intrinsics {
    #[inline]
    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        super::keccakf_xor(state, block);
    }
    #[inline]
    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        let mut output = [0; 4];
        super::sha3_256_64(left, right, &mut output);
        output
    }
    #[inline]
    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        let mut output = [0; 4];
        super::keccak256_64(left, right, &mut output);
        output
    }
}

/// Computes a SHA3-256 Merkle parent through the backend's fixed-size hash call.
#[inline(always)]
pub fn sha3_node(calls: &mut impl Calls, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
    calls.sha3_node(left, right)
}

/// Computes a Keccak-256 Merkle parent through the backend's fixed-size hash call.
#[inline(always)]
pub fn keccak_node(calls: &mut impl Calls, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
    calls.keccak_node(left, right)
}

/// Computes a digest across multiple updates without buffering the whole input.
/// Full rate blocks are absorbed immediately, and finalization absorbs one
/// padded block even when the input ends on a rate boundary.
#[derive(Clone, Debug)]
pub struct Hasher<C: Calls> {
    calls: C,
    state: [u64; 25],
    tail: [u64; RATE_WORDS],
    used: usize,
    domain: u64,
}
impl<C: Calls> Hasher<C> {
    /// Starts a FIPS 202 SHA3-256 digest with domain suffix `0x06`.
    #[inline(always)]
    pub fn sha3_256(calls: C) -> Self {
        Self::new(calls, 0x06)
    }
    /// Starts a legacy Keccak-256 digest with domain suffix `0x01`.
    #[inline(always)]
    pub fn keccak256(calls: C) -> Self {
        Self::new(calls, 0x01)
    }
    #[inline(always)]
    fn new(calls: C, domain: u64) -> Self {
        Self {
            calls,
            state: zeroed_words(),
            tail: zeroed_words(),
            used: 0,
            domain,
        }
    }
    /// Appends a byte slice to the message regardless of alignment or chunk size.
    #[inline(always)]
    pub fn update(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            if self.used == 0 {
                if let Some((block, rest)) = bytes.split_first_chunk::<RATE_BYTES>() {
                    let mut words = zeroed_words();
                    for (lane, word) in words.iter_mut().zip(block.as_chunks::<WORD_BYTES>().0) {
                        *lane = u64::from_le_bytes(*word);
                    }
                    self.calls.absorb_rate(&mut self.state, &words);
                    bytes = rest;
                    continue;
                }
            }
            let count = bytes.len().min(RATE_BYTES - self.used);
            let (head, rest) = bytes.split_at(count);
            for (&byte, index) in head.iter().zip(self.used..) {
                // The count bounds this index. Avoid the sysroot bounds-panic path.
                if let Some(lane) = self.tail.get_mut(index / WORD_BYTES) {
                    *lane ^= u64::from(byte) << (8 * (index % WORD_BYTES));
                }
            }
            self.used += count;
            bytes = rest;
            if self.used == RATE_BYTES {
                self.calls.absorb_rate(&mut self.state, &self.tail);
                self.tail = zeroed_words();
                self.used = 0;
            }
        }
    }
    #[inline(always)]
    fn update_words(&mut self, mut words: &[u64]) {
        while let Some((block, rest)) = words.split_first_chunk::<RATE_WORDS>() {
            self.calls.absorb_rate(&mut self.state, block);
            words = rest;
        }
        for (lane, &word) in self.tail.iter_mut().zip(words) {
            *lane = word;
        }
        self.used = WORD_BYTES * words.len();
    }
    /// Finishes padding and returns the 256-bit digest as four little-endian words.
    #[inline(always)]
    pub fn finalize(mut self) -> [u64; 4] {
        if let Some(lane) = self.tail.get_mut(self.used / WORD_BYTES) {
            *lane ^= self.domain << (8 * (self.used % WORD_BYTES));
        }
        self.tail[RATE_WORDS - 1] ^= 1 << 63;
        self.calls.absorb_rate(&mut self.state, &self.tail);
        let [a, b, c, d, ..] = self.state;
        [a, b, c, d]
    }
}
impl<C: Calls + ?Sized> Calls for &mut C {
    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        (**self).absorb_rate(state, block);
    }
    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        (**self).sha3_node(left, right)
    }
    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        (**self).keccak_node(left, right)
    }
}

/// Computes SHA3-256 over little-endian words without packing bytes into blocks.
#[inline(always)]
pub fn sha3_256_words(calls: &mut impl Calls, words: &[u64]) -> [u64; 4] {
    let mut hasher = Hasher::sha3_256(calls);
    hasher.update_words(words);
    hasher.finalize()
}
/// Computes Keccak-256 over little-endian words without packing bytes into blocks.
#[inline(always)]
pub fn keccak256_words(calls: &mut impl Calls, words: &[u64]) -> [u64; 4] {
    let mut hasher = Hasher::keccak256(calls);
    hasher.update_words(words);
    hasher.finalize()
}
/// Computes a SHA3-256 digest in one call for any byte slice.
#[inline(always)]
pub fn sha3_256(calls: &mut impl Calls, bytes: &[u8]) -> [u64; 4] {
    let mut hasher = Hasher::sha3_256(calls);
    hasher.update(bytes);
    hasher.finalize()
}
/// Computes a Keccak-256 digest in one call for any byte slice.
#[inline(always)]
pub fn keccak256(calls: &mut impl Calls, bytes: &[u8]) -> [u64; 4] {
    let mut hasher = Hasher::keccak256(calls);
    hasher.update(bytes);
    hasher.finalize()
}
