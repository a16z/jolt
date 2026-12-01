#![expect(clippy::unwrap_used, reason = "tests")]

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use super::search_parallel_suffix as search_suffix;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use super::search_parallel_with_pool;
#[cfg(not(all(feature = "parallel", target_has_atomic = "64")))]
use super::{sequential, Candidates};
use super::{SpongePow, CHECK_BYTES};
use crate::MAX_POW_BITS;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use rayon::ThreadPoolBuilder;
use std::ops::RangeInclusive;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use std::{cell::Cell, io, sync::OnceLock};

#[cfg(not(all(feature = "parallel", target_has_atomic = "64")))]
fn search_suffix(pow: SpongePow, candidates: &impl Candidates, first: u64) -> Option<u64> {
    sequential(pow, candidates, first, pow.last_nonce())
}

fn check_target(
    range: RangeInclusive<u64>,
    target: u64,
) -> impl Fn(u64) -> [u8; CHECK_BYTES] + Sync {
    move |nonce| {
        assert!(range.contains(&nonce), "out-of-range candidate {nonce}");
        if nonce == target {
            [0; CHECK_BYTES]
        } else {
            [1; CHECK_BYTES]
        }
    }
}

fn assert_canonical_bounds() {
    let pow = SpongePow::new(10).unwrap();
    let last = pow.last_nonce();
    let first = last - 40;
    let search = |first, target| search_suffix(pow, &check_target(first..=last, target), first);
    assert_eq!(search(first, last + 1), None);
    assert_eq!(search(first, last), Some(last));
    assert_eq!(search(last + 1, last + 1), None);

    let pow = SpongePow::new(MAX_POW_BITS).unwrap();
    let first = u64::MAX - 512;
    let range = first..=u64::MAX;
    assert_eq!(
        search_suffix(pow, &check_target(range.clone(), first - 1), first),
        None
    );
    assert_eq!(
        search_suffix(pow, &check_target(range, u64::MAX), first),
        Some(u64::MAX)
    );
}

#[test]
fn sequential_suffix_respects_canonical_bounds() {
    #[cfg(all(feature = "parallel", target_has_atomic = "64"))]
    ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(assert_canonical_bounds);
    #[cfg(not(all(feature = "parallel", target_has_atomic = "64")))]
    assert_canonical_bounds();
}

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
#[test]
fn parallel_suffix_respects_canonical_bounds() {
    ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(assert_canonical_bounds);
}

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
#[test]
fn failed_pool_startup_is_cached_and_searches_serially() {
    let pow = SpongePow::new(10).unwrap();
    let pool = OnceLock::new();
    let startups = Cell::new(0);
    let build_pool = || {
        startups.set(startups.get() + 1);
        ThreadPoolBuilder::new()
            .num_threads(4)
            .spawn_handler(|_| Err(io::Error::other("worker startup failed")))
            .build()
    };
    let candidates = |nonce| {
        assert_eq!(rayon::current_thread_index(), None);
        if [17, 35].contains(&nonce) {
            [0; CHECK_BYTES]
        } else {
            [1; CHECK_BYTES]
        }
    };

    assert_eq!(
        search_parallel_with_pool(pow, &candidates, 0, &pool, build_pool),
        Some(17)
    );
    assert_eq!(
        search_parallel_with_pool(pow, &candidates, 18, &pool, build_pool),
        Some(35)
    );
    assert_eq!(startups.get(), 1);
}
