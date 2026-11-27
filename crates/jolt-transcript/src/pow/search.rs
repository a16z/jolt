//! Bounded least-nonce search over a prepared public sponge.

use super::{MaybeSync, SpongePow, CHECK_BYTES};
#[cfg(feature = "parallel")]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
#[cfg(feature = "parallel")]
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) trait Candidates: MaybeSync {
    fn check(&self, nonce: u64) -> [u8; CHECK_BYTES];
}

impl<F: Fn(u64) -> [u8; CHECK_BYTES] + MaybeSync> Candidates for F {
    fn check(&self, nonce: u64) -> [u8; CHECK_BYTES] {
        self(nonce)
    }
}

pub(super) fn search(pow: SpongePow, candidates: &impl Candidates) -> Option<u64> {
    search_suffix(pow, candidates, 0)
}

fn search_suffix(pow: SpongePow, candidates: &impl Candidates, first: u64) -> Option<u64> {
    let last = pow.last_nonce();
    if first > last {
        return None;
    }
    #[cfg(feature = "parallel")]
    if pow.bits >= 10 && rayon::current_num_threads() > 1 {
        return pooled(pow, candidates, first, last);
    }
    sequential(pow, candidates, first, last)
}

fn sequential(pow: SpongePow, candidates: &impl Candidates, first: u64, last: u64) -> Option<u64> {
    (first..=last).find(|&nonce| pow.accepts(&candidates.check(nonce)))
}

// Keep writes to the claim counter off the cache line used to prune claims.
#[cfg(feature = "parallel")]
#[repr(align(128))]
struct Counter(AtomicU64);

#[cfg(feature = "parallel")]
fn pooled(pow: SpongePow, candidates: &impl Candidates, first: u64, last: u64) -> Option<u64> {
    let claim_size = if pow.bits <= 12 { 16 } else { 256 };
    // The inclusive nonce range can span all of u64. Claim indices fit
    // because each full claim contains at least 16 nonces.
    let claim_count = (last - first) / claim_size + 1;
    let next = Counter(AtomicU64::new(0));
    let minimum = Counter(AtomicU64::new(last));

    (0..rayon::current_num_threads())
        .into_par_iter()
        .filter_map(|_| loop {
            let claim = next.0.fetch_add(1, Ordering::Relaxed);
            if claim >= claim_count {
                break None;
            }
            let start = first + claim * claim_size;
            let best = minimum.0.load(Ordering::Relaxed);
            if start > best {
                break None;
            }
            let end = start.saturating_add(claim_size - 1).min(best);
            if let Some(nonce) = sequential(pow, candidates, start, end) {
                let _previous = minimum.0.fetch_min(nonce, Ordering::Relaxed);
                break Some(nonce);
            }
        })
        // Lower claims finish even when a worker finds a higher match first.
        // Stale reads can only add work because the shared bound decreases.
        .min()
}

#[cfg(test)]
mod tests;
