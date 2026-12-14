//! Bounded least-nonce search over a prepared public sponge.

use super::{accepts_word, SpongePow};
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use rayon::prelude::{IntoParallelIterator, ParallelIterator};
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use rayon::{ThreadPoolBuildError, ThreadPoolBuilder};
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use std::error::Error;
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use std::panic::AssertUnwindSafe;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use std::sync::OnceLock;

/// Evaluates nonce checks for a prover's search without access to its live transcript.
pub trait Candidates {
    /// Finds the least passing nonce among up to `N` consecutive nonces from
    /// `start` through `last`, inclusive. This lets a backend evaluate several
    /// checks at once. A nonce passes when its check word has at least `bits`
    /// trailing zeros. The count includes any evaluations used to pad the batch.
    /// An empty batch returns `(None, 0)`.
    fn batch<const N: usize>(&self, start: u64, last: u64, bits: u32) -> (Option<u64>, u64);
}

impl<F: Fn(u64) -> u64> Candidates for F {
    fn batch<const N: usize>(&self, start: u64, last: u64, bits: u32) -> (Option<u64>, u64) {
        let Some(offset) = (N as u64).checked_sub(1) else {
            return (None, 0);
        };
        let mut attempts = 0;
        for nonce in start..=start.saturating_add(offset).min(last) {
            attempts += 1;
            if accepts_word(self(nonce), bits) {
                return (Some(nonce), attempts);
            }
        }
        (None, attempts)
    }
}

/// Searches the canonical range for the least passing nonce using a custom
/// evaluator. Uses workers when enabled and available.
pub fn search(pow: SpongePow, candidates: &(impl Candidates + Sync)) -> Option<u64> {
    run::<false>(pow, candidates, 0).0
}

/// Searches from `first` through the last canonical nonce for the least
/// passing candidate. A prover can use this to resume after a previous match.
/// The returned count includes speculative worker evaluations and batch padding,
/// saturating at `u64::MAX`.
pub fn search_suffix(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
) -> (Option<u64>, u64) {
    run::<true>(pow, candidates, first)
}

pub(super) fn search_sequential(pow: SpongePow, candidates: &impl Candidates) -> Option<u64> {
    sequential::<false>(pow, candidates, 0, pow.last_nonce()).0
}

fn run<const COUNT: bool>(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
) -> (Option<u64>, u64) {
    #[cfg(all(feature = "parallel", target_has_atomic = "64"))]
    {
        search_parallel_suffix::<COUNT>(pow, candidates, first)
    }
    #[cfg(not(all(feature = "parallel", target_has_atomic = "64")))]
    {
        sequential::<COUNT>(pow, candidates, first, pow.last_nonce())
    }
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
fn init_global_pool_threads(
    build_global: impl FnOnce() -> Result<(), ThreadPoolBuildError>,
    current_num_threads: impl FnOnce() -> usize,
) -> Option<usize> {
    match build_global() {
        Ok(()) => Some(current_num_threads()),
        // `ThreadPoolBuildError::source()` is `Some(io::Error)` on worker
        // startup failure and `None` when the global pool was already initialized.
        Err(err) if Error::source(&err).is_some() => None,
        Err(_) => std::panic::catch_unwind(AssertUnwindSafe(current_num_threads)).ok(),
    }
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    any(test, target_family = "wasm")
))]
fn search_in_active_pool_or_serial<const COUNT: bool>(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
) -> (Option<u64>, u64) {
    let last = pow.last_nonce();
    if first > last {
        return (None, 0);
    }
    if pow.bits >= 10 && rayon::current_thread_index().is_some() {
        let threads = rayon::current_num_threads();
        if threads > 1 {
            return pooled::<COUNT>(pow, candidates, first, last, threads);
        }
    }
    sequential::<COUNT>(pow, candidates, first, last)
}

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
fn search_parallel_suffix<const COUNT: bool>(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
) -> (Option<u64>, u64) {
    #[cfg(target_family = "wasm")]
    {
        // On Wasm, `build_global()` fails thread creation inside Rayon's global
        // `Once` and leaves the global registry empty, breaking Rayon's own
        // single-thread fallback. Use an active pool if the caller installed
        // one; otherwise search serially without touching global pool init.
        search_in_active_pool_or_serial::<COUNT>(pow, candidates, first)
    }
    #[cfg(not(target_family = "wasm"))]
    {
        // Calling `rayon::current_num_threads()` directly outside Rayon can panic
        // if worker startup fails. Probe the global pool once through `build_global()`
        // so pre-configured pools (such as `--threads 1`) are respected without
        // spawning a private all-core pool, and cache startup failure for serial fallback.
        static GLOBAL_THREADS: OnceLock<Option<usize>> = OnceLock::new();
        search_parallel_with_pool::<COUNT>(pow, candidates, first, &GLOBAL_THREADS, || {
            init_global_pool_threads(
                || ThreadPoolBuilder::new().build_global(),
                rayon::current_num_threads,
            )
        })
    }
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
fn search_parallel_with_pool<const COUNT: bool>(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
    global_threads: &OnceLock<Option<usize>>,
    resolve_global_threads: impl FnOnce() -> Option<usize>,
) -> (Option<u64>, u64) {
    let last = pow.last_nonce();
    if first > last {
        return (None, 0);
    }
    if pow.bits < 10 {
        return sequential::<COUNT>(pow, candidates, first, last);
    }

    let search = |threads| {
        if threads > 1 {
            pooled::<COUNT>(pow, candidates, first, last, threads)
        } else {
            sequential::<COUNT>(pow, candidates, first, last)
        }
    };
    if rayon::current_thread_index().is_some() {
        return search(rayon::current_num_threads());
    }

    match *global_threads.get_or_init(resolve_global_threads) {
        Some(threads) => search(threads),
        None => sequential::<COUNT>(pow, candidates, first, last),
    }
}

fn sequential<const COUNT: bool>(
    pow: SpongePow,
    candidates: &impl Candidates,
    first: u64,
    last: u64,
) -> (Option<u64>, u64) {
    const BATCH: usize = 16;
    let mut attempts = 0u64;
    let mut start = first;
    while start <= last {
        let (nonce, count) = candidates.batch::<BATCH>(start, last, pow.bits);
        if COUNT {
            attempts = attempts.saturating_add(count);
        }
        if nonce.is_some() {
            return (nonce, attempts);
        }
        let Some(next) = start.checked_add(BATCH as u64) else {
            break;
        };
        start = next;
    }
    (None, attempts)
}

// Keep writes to the claim counter off the cache line used to prune claims.
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
#[repr(align(128))]
struct Counter(AtomicU64);

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
fn pooled<const COUNT: bool>(
    pow: SpongePow,
    candidates: &(impl Candidates + Sync),
    first: u64,
    last: u64,
    threads: usize,
) -> (Option<u64>, u64) {
    let claim_size = if pow.bits <= 12 { 16 } else { 256 };
    // The inclusive nonce range can span all of u64. Claim indices fit
    // because each full claim contains at least 16 nonces.
    let claim_count = (last - first) / claim_size + 1;
    let next = Counter(AtomicU64::new(0));
    let minimum = Counter(AtomicU64::new(last));

    (0..threads)
        .into_par_iter()
        .map(|_| {
            let mut attempts = 0u64;
            loop {
                let claim = next.0.fetch_add(1, Ordering::Relaxed);
                if claim >= claim_count {
                    break (None, attempts);
                }
                let start = first + claim * claim_size;
                let best = minimum.0.load(Ordering::Relaxed);
                if start > best {
                    break (None, attempts);
                }
                let end = start.saturating_add(claim_size - 1).min(best);
                let (nonce, count) = sequential::<COUNT>(pow, candidates, start, end);
                if COUNT {
                    attempts = attempts.saturating_add(count);
                }
                if let Some(nonce) = nonce {
                    let _previous = minimum.0.fetch_min(nonce, Ordering::Relaxed);
                    break (Some(nonce), attempts);
                }
            }
        })
        // Lower claims finish even when a worker finds a higher match first.
        // Stale reads can only add work because the shared bound decreases.
        .reduce(
            || (None, 0),
            |(a, a_count), (b, b_count)| {
                (a.into_iter().chain(b).min(), a_count.saturating_add(b_count))
            },
        )
}

#[cfg(test)]
mod tests;
