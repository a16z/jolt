//! Bounded least-nonce search over a prepared public sponge.

use super::{SpongePow, CHECK_BYTES};
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use rayon::{ThreadPool, ThreadPoolBuildError, ThreadPoolBuilder};
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use std::sync::OnceLock;

pub(super) trait Candidates {
    fn check(&self, nonce: u64) -> [u8; CHECK_BYTES];
}

impl<F: Fn(u64) -> [u8; CHECK_BYTES]> Candidates for F {
    fn check(&self, nonce: u64) -> [u8; CHECK_BYTES] {
        self(nonce)
    }
}

pub(super) fn search(pow: SpongePow, candidates: &impl Candidates) -> Option<u64> {
    sequential(pow, candidates, 0, pow.last_nonce())
}

#[cfg(feature = "parallel")]
pub(super) fn search_parallel(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
) -> Option<u64> {
    #[cfg(target_has_atomic = "64")]
    {
        search_parallel_suffix(pow, candidates, 0)
    }
    #[cfg(not(target_has_atomic = "64"))]
    {
        search(pow, candidates)
    }
}

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
fn search_parallel_suffix(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
) -> Option<u64> {
    // Looking up the global pool can panic if Rayon cannot start workers.
    // Cache a fallible local pool, including failure, for callers outside Rayon.
    static POOL: OnceLock<Option<ThreadPool>> = OnceLock::new();
    search_parallel_with_pool(pow, candidates, first, &POOL, || {
        ThreadPoolBuilder::new().build()
    })
}

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
fn search_parallel_with_pool(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
    pool: &OnceLock<Option<ThreadPool>>,
    build_pool: impl FnOnce() -> Result<ThreadPool, ThreadPoolBuildError>,
) -> Option<u64> {
    let last = pow.last_nonce();
    if first > last {
        return None;
    }
    if pow.bits < 10 {
        return sequential(pow, candidates, first, last);
    }

    let search = |threads| {
        if threads > 1 {
            pooled(pow, candidates, first, last, threads)
        } else {
            sequential(pow, candidates, first, last)
        }
    };
    if rayon::current_thread_index().is_some() {
        return search(rayon::current_num_threads());
    }

    match pool.get_or_init(|| build_pool().ok()) {
        Some(pool) => pool.install(|| search(pool.current_num_threads())),
        None => sequential(pow, candidates, first, last),
    }
}

fn sequential(pow: SpongePow, candidates: &impl Candidates, first: u64, last: u64) -> Option<u64> {
    (first..=last).find(|&nonce| pow.accepts(&candidates.check(nonce)))
}

// Keep writes to the claim counter off the cache line used to prune claims.
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
#[repr(align(128))]
struct Counter(AtomicU64);

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
fn pooled(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
    last: u64,
    threads: usize,
) -> Option<u64> {
    let claim_size = if pow.bits <= 12 { 16 } else { 256 };
    // The inclusive nonce range can span all of u64. Claim indices fit
    // because each full claim contains at least 16 nonces.
    let claim_count = (last - first) / claim_size + 1;
    let next = Counter(AtomicU64::new(0));
    let minimum = Counter(AtomicU64::new(last));

    (0..threads)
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
