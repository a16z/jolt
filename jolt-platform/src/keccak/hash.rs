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
    /// Permutes a Keccak state in place.
    fn permute(&mut self, state: &mut [u64; 25]) {
        self.absorb_rate(state, &[0; RATE_WORDS]);
    }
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
    fn permute(&mut self, state: &mut [u64; 25]) {
        super::keccakf(state);
    }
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

#[inline(always)]
fn pack_le_tail(bytes: &[u8]) -> u64 {
    let mut acc = 0u64;
    for (i, &byte) in bytes.iter().enumerate() {
        acc |= u64::from(byte) << (8 * i);
    }
    acc
}

#[inline(always)]
fn xor_words_from_bytes(dst: &mut [u64], bytes: &[u8]) {
    #[cfg(target_endian = "little")]
    if (bytes.as_ptr() as usize) & (WORD_BYTES - 1) == 0 {
        let n = dst.len().min(bytes.len() / WORD_BYTES);
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "alignment of `bytes.as_ptr()` to `u64` is checked immediately above"
        )]
        // SAFETY: `bytes.as_ptr()` is 8-byte aligned, `bytes.len() >= n * 8`,
        // target is little-endian, and every bit pattern is a valid `u64`.
        let words = unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<u64>(), n) };
        for (lane, &word) in dst[..n].iter_mut().zip(words) {
            *lane ^= word;
        }
        return;
    }
    for (lane, chunk) in dst.iter_mut().zip(bytes.as_chunks::<WORD_BYTES>().0) {
        *lane ^= u64::from_le_bytes(*chunk);
    }
}

#[inline(always)]
fn guest_word_copy_barrier(word: u64) -> u64 {
    // An opaque value keeps LLVM's loop-idiom pass from turning word loops into libc memcpy.
    if cfg!(target_arch = "riscv64") {
        core::hint::black_box(word)
    } else {
        word
    }
}

#[inline(always)]
fn store_words_from_bytes(dst: &mut [u64], bytes: &[u8]) {
    #[cfg(target_endian = "little")]
    if (bytes.as_ptr() as usize) & (WORD_BYTES - 1) == 0 {
        let n = dst.len().min(bytes.len() / WORD_BYTES);
        #[expect(
            clippy::cast_ptr_alignment,
            reason = "alignment of `bytes.as_ptr()` to `u64` is checked immediately above"
        )]
        // SAFETY: `bytes.as_ptr()` is 8-byte aligned, `bytes.len() >= n * 8`,
        // target is little-endian, and every bit pattern is a valid `u64`.
        let words = unsafe { core::slice::from_raw_parts(bytes.as_ptr().cast::<u64>(), n) };
        for (lane, &word) in dst[..n].iter_mut().zip(words) {
            *lane = guest_word_copy_barrier(word);
        }
        return;
    }
    for (lane, chunk) in dst.iter_mut().zip(bytes.as_chunks::<WORD_BYTES>().0) {
        *lane = guest_word_copy_barrier(u64::from_le_bytes(*chunk));
    }
}

#[inline(always)]
fn xor_partial_into_state(state: &mut [u64; 25], mut used: usize, mut rem: &[u8]) {
    let mis = used & (WORD_BYTES - 1);
    if mis != 0 {
        let prefix_len = rem.len().min(WORD_BYTES - mis);
        let (prefix, rest) = rem.split_at(prefix_len);
        if let Some(lane) = state.get_mut(used / WORD_BYTES) {
            *lane ^= pack_le_tail(prefix) << (8 * mis);
        }
        used += prefix_len;
        rem = rest;
    }
    let full_words = rem.len() / WORD_BYTES;
    if full_words != 0 {
        let word_idx = used / WORD_BYTES;
        let (word_bytes, rest) = rem.split_at(full_words * WORD_BYTES);
        if let Some(dst) = state.get_mut(word_idx..word_idx + full_words) {
            xor_words_from_bytes(dst, word_bytes);
        }
        used += full_words * WORD_BYTES;
        rem = rest;
    }
    if !rem.is_empty() {
        if let Some(lane) = state.get_mut(used / WORD_BYTES) {
            *lane ^= pack_le_tail(rem);
        }
    }
}

/// Computes a digest across multiple updates without buffering the whole input.
/// Full rate blocks are absorbed immediately, and finalization absorbs one
/// padded block even when the input ends on a rate boundary.
#[derive(Clone, Debug)]
pub struct Hasher<C: Calls> {
    calls: C,
    state: [u64; 25],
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
            used: 0,
            domain,
        }
    }
    /// Appends a byte slice to the message regardless of alignment or chunk size.
    #[inline(always)]
    pub fn update(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            if self.used == 0 {
                while let Some((block, rest)) = bytes.split_first_chunk::<RATE_BYTES>() {
                    #[cfg(target_endian = "little")]
                    if (block.as_ptr() as usize) & (WORD_BYTES - 1) == 0 {
                        #[expect(
                            clippy::cast_ptr_alignment,
                            reason = "alignment of `block.as_ptr()` to `u64` is checked immediately above"
                        )]
                        // SAFETY: `block` is 8-byte aligned, has length `17 * 8`, target is
                        // little-endian, and every bit pattern is a valid `u64`.
                        let words = unsafe { &*block.as_ptr().cast::<[u64; RATE_WORDS]>() };
                        self.calls.absorb_rate(&mut self.state, words);
                        bytes = rest;
                        continue;
                    }
                    xor_words_from_bytes(&mut self.state[..RATE_WORDS], block);
                    self.calls.permute(&mut self.state);
                    bytes = rest;
                }
                if bytes.is_empty() {
                    break;
                }
            }
            let count = bytes.len().min(RATE_BYTES - self.used);
            let (head, rest) = bytes.split_at(count);
            xor_partial_into_state(&mut self.state, self.used, head);
            self.used += count;
            bytes = rest;
            if self.used == RATE_BYTES {
                self.calls.permute(&mut self.state);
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
        for (lane, &word) in self.state[..RATE_WORDS].iter_mut().zip(words) {
            *lane ^= word;
        }
        self.used = WORD_BYTES * words.len();
    }
    #[inline(always)]
    fn finalize_in_place(&mut self) -> [u64; 4] {
        if let Some(lane) = self.state.get_mut(self.used / WORD_BYTES) {
            *lane ^= self.domain << (8 * (self.used % WORD_BYTES));
        }
        self.state[RATE_WORDS - 1] ^= 1 << 63;
        self.calls.permute(&mut self.state);
        let [a, b, c, d, ..] = self.state;
        [a, b, c, d]
    }
    /// Finishes padding and returns the 256-bit digest as four little-endian words.
    #[inline(always)]
    pub fn finalize(mut self) -> [u64; 4] {
        self.finalize_in_place()
    }
}
impl<C: Calls + ?Sized> Calls for &mut C {
    #[inline]
    fn permute(&mut self, state: &mut [u64; 25]) {
        (**self).permute(state);
    }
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

#[inline(always)]
fn one_shot_bytes(calls: &mut impl Calls, bytes: &[u8], domain: u64) -> [u64; 4] {
    if bytes.len() < RATE_BYTES {
        let mut state = zeroed_words::<25>();
        let full_words = bytes.len() / WORD_BYTES;
        let (word_bytes, rem) = bytes.split_at(full_words * WORD_BYTES);
        if let Some(dst) = state.get_mut(..full_words) {
            store_words_from_bytes(dst, word_bytes);
        }
        let tail_word = pack_le_tail(rem) | (domain << (8 * rem.len()));
        if let Some(lane) = state.get_mut(full_words) {
            *lane = tail_word;
        }
        state[RATE_WORDS - 1] ^= 1 << 63;
        calls.permute(&mut state);
        let [a, b, c, d, ..] = state;
        return [a, b, c, d];
    }
    let mut hasher = Hasher::new(calls, domain);
    hasher.update(bytes);
    hasher.finalize_in_place()
}

#[inline(always)]
fn one_shot_words(calls: &mut impl Calls, words: &[u64], domain: u64) -> [u64; 4] {
    if words.len() < RATE_WORDS {
        let mut state = zeroed_words::<25>();
        for (lane, &word) in state[..RATE_WORDS].iter_mut().zip(words) {
            *lane = guest_word_copy_barrier(word);
        }
        if let Some(lane) = state.get_mut(words.len()) {
            *lane = domain;
        }
        state[RATE_WORDS - 1] ^= 1 << 63;
        calls.permute(&mut state);
        let [a, b, c, d, ..] = state;
        return [a, b, c, d];
    }
    let mut hasher = Hasher::new(calls, domain);
    hasher.update_words(words);
    hasher.finalize_in_place()
}

/// Computes SHA3-256 over little-endian words without packing bytes into blocks.
#[inline(always)]
pub fn sha3_256_words(calls: &mut impl Calls, words: &[u64]) -> [u64; 4] {
    one_shot_words(calls, words, 0x06)
}
/// Computes Keccak-256 over little-endian words without packing bytes into blocks.
#[inline(always)]
pub fn keccak256_words(calls: &mut impl Calls, words: &[u64]) -> [u64; 4] {
    one_shot_words(calls, words, 0x01)
}
/// Computes a SHA3-256 digest in one call for any byte slice.
#[inline(always)]
pub fn sha3_256(calls: &mut impl Calls, bytes: &[u8]) -> [u64; 4] {
    one_shot_bytes(calls, bytes, 0x06)
}
/// Computes a Keccak-256 digest in one call for any byte slice.
#[inline(always)]
pub fn keccak256(calls: &mut impl Calls, bytes: &[u8]) -> [u64; 4] {
    one_shot_bytes(calls, bytes, 0x01)
}
