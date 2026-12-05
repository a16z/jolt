use std::cell::Cell;

use spongefish::instantiations::KeccakF1600;
use spongefish::{DuplexSponge, DuplexSpongeInit, DuplexSpongeInterface, Permutation};

use super::LaneWork;
#[cfg(feature = "prover-grinding")]
use crate::PowSponge;
use crate::UniformBytes;

const WIDTH: usize = 200;
const RATE: usize = 136;

thread_local! {
    static PERMUTATIONS: Cell<u64> = const { Cell::new(0) };
}

#[derive(Clone, Default)]
struct CountingPermutation;

impl Permutation<WIDTH> for CountingPermutation {
    type U = u8;

    fn permute_mut(&self, state: &mut [u8; WIDTH]) {
        KeccakF1600.permute_mut(state);
        PERMUTATIONS.set(PERMUTATIONS.get() + 1);
    }
}

/// A Keccak duplex sponge for tests that need exact per-instance work counts.
/// It uses the stock Keccak permutation and duplex cursor transitions.
#[derive(Clone, Default)]
pub struct CountingKeccak {
    inner: DuplexSponge<CountingPermutation, WIDTH, RATE>,
    work: LaneWork,
}

impl CountingKeccak {
    /// Returns the work through the current operation, including initialization.
    /// A clone starts with the same counts and counts later work independently.
    pub const fn work_counts(&self) -> LaneWork {
        self.work
    }
}

impl DuplexSpongeInit for CountingKeccak {
    fn init(session_id: &[u8; 32]) -> Self {
        let inner = DuplexSponge::init(session_id);
        Self {
            inner,
            work: LaneWork {
                initializations: 1,
                absorb_calls: 1,
                absorbed_bytes: session_id.len() as u64,
                permutations: PERMUTATIONS.replace(0),
                ..LaneWork::default()
            },
        }
    }
}

impl DuplexSpongeInterface for CountingKeccak {
    type U = u8;

    fn absorb(&mut self, input: &[u8]) -> &mut Self {
        let _ = self.inner.absorb(input);
        self.work.absorb_calls += 1;
        self.work.empty_absorbs += u64::from(input.is_empty());
        self.work.absorbed_bytes += input.len() as u64;
        self.work.permutations += PERMUTATIONS.replace(0);
        self
    }

    fn squeeze(&mut self, output: &mut [u8]) -> &mut Self {
        let _ = self.inner.squeeze(output);
        self.work.squeeze_calls += 1;
        self.work.empty_squeezes += u64::from(output.is_empty());
        self.work.squeezed_bytes += output.len() as u64;
        self.work.permutations += PERMUTATIONS.replace(0);
        self
    }
}

#[expect(
    unsafe_code,
    reason = "counting leaves the stock Keccak bytes unchanged"
)]
// SAFETY: The counter observes calls to the same permutation the stock sponge uses.
unsafe impl UniformBytes for CountingKeccak {}

#[cfg(feature = "prover-grinding")]
#[expect(
    unsafe_code,
    reason = "clones have independent public state and work counts"
)]
// SAFETY: The state, cursors, and counts are cloned by value. Each sponge
// operation drains the temporary thread-local permutation count.
unsafe impl PowSponge for CountingKeccak {}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "tests")]

    use super::*;
    use crate::{record_digest_work, record_static_transcript, Keccak};

    #[test]
    fn counted_keccak_preserves_bytes_and_counts_permutations_at_rate_boundaries() {
        let mut counted = CountingKeccak::init(&[0x32; 32]);
        let mut native = Keccak::init(&[0x32; 32]);
        let _ = counted.absorb(&[0x19; 104]).absorb(&[]);
        let _ = native.absorb(&[0x19; 104]).absorb(&[]);
        assert_eq!(counted.work_counts().permutations, 0);
        let _ = counted.absorb(&[0x17]);
        let _ = native.absorb(&[0x17]);
        assert_eq!(
            counted.squeeze_array::<136>(),
            native.squeeze_array::<136>()
        );
        let _ = counted.squeeze(&mut []);
        let _ = native.squeeze(&mut []);
        let mut clone = counted.clone();
        assert_eq!(clone.squeeze_array::<1>(), native.squeeze_array::<1>());
        assert_eq!(clone.work_counts().permutations, 3);
        let ((), digest_work) = record_digest_work(|| {
            record_static_transcript(counted.work_counts());
        })
        .unwrap();
        assert_eq!(
            digest_work.public_static_transcripts,
            [LaneWork {
                initializations: 1,
                absorb_calls: 4,
                empty_absorbs: 1,
                absorbed_bytes: 137,
                squeeze_calls: 2,
                empty_squeezes: 1,
                squeezed_bytes: 136,
                permutations: 2,
            }]
        );
    }
}
