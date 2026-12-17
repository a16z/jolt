use core::fmt::{Debug, Formatter, Result as FmtResult};

use jolt_platform::keccak::hash::Hasher;
#[cfg(target_arch = "riscv64")]
use jolt_platform::keccak::hash::Intrinsics as Backend;
#[cfg(not(target_arch = "riscv64"))]
use jolt_platform::keccak::hash::{keccak256_words, sha3_256_words, Calls};
#[cfg(not(target_arch = "riscv64"))]
use keccak::Keccak;
use sha3::digest::{
    consts::U32, FixedOutput, FixedOutputReset, HashMarker, Output, OutputSizeUser, Reset, Update,
};

#[cfg(not(target_arch = "riscv64"))]
#[derive(Clone)]
struct Backend(Keccak);

#[cfg(not(target_arch = "riscv64"))]
impl Calls for Backend {
    fn permute(&mut self, state: &mut [u64; 25]) {
        self.0.with_f1600(|permute| permute(state));
    }

    fn absorb_rate(&mut self, state: &mut [u64; 25], block: &[u64; 17]) {
        for (lane, word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        self.0.with_f1600(|permute| permute(state));
    }

    fn sha3_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        sha3_256_words(self, [*left, *right].as_flattened())
    }

    fn keccak_node(&mut self, left: &[u64; 4], right: &[u64; 4]) -> [u64; 4] {
        keccak256_words(self, [*left, *right].as_flattened())
    }
}

/// The hasher for [`DIGEST_HASH`](crate::DIGEST_HASH) when `keccak-precompile` is enabled.
///
/// RV64 guests can hash statements and keys through the Keccak instructions on
/// zkVM configurations that implement them. Hosts use the same padding and
/// buffering with a software backend and produce the same digest bytes.
#[derive(Clone)]
pub struct DigestHasher(Hasher<Backend>);

impl Debug for DigestHasher {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("DigestHasher").finish_non_exhaustive()
    }
}

impl Default for DigestHasher {
    fn default() -> Self {
        #[cfg(target_arch = "riscv64")]
        let backend = Backend;
        #[cfg(not(target_arch = "riscv64"))]
        let backend = Backend(Keccak::new());

        #[cfg(feature = "keccak256-digests")]
        let hasher = Hasher::keccak256(backend);
        #[cfg(not(feature = "keccak256-digests"))]
        let hasher = Hasher::sha3_256(backend);
        Self(hasher)
    }
}

impl OutputSizeUser for DigestHasher {
    type OutputSize = U32;
}

impl HashMarker for DigestHasher {}

impl Update for DigestHasher {
    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
}

impl FixedOutput for DigestHasher {
    fn finalize_into(self, output: &mut Output<Self>) {
        for (bytes, lane) in output
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(self.0.finalize())
        {
            *bytes = lane.to_le_bytes();
        }
    }
}

impl Reset for DigestHasher {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl FixedOutputReset for DigestHasher {
    fn finalize_into_reset(&mut self, output: &mut Output<Self>) {
        core::mem::take(self).finalize_into(output);
    }
}
