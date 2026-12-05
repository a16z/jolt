#![expect(clippy::unwrap_used, reason = "tests")]

#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use super::search_parallel_with_pool;
use super::{search_suffix, SpongePow};
use crate::MAX_POW_BITS;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use rayon::ThreadPoolBuilder;
use std::ops::RangeInclusive;
#[cfg(all(feature = "parallel", target_has_atomic = "64"))]
use std::{cell::Cell, io, sync::OnceLock};

fn check_target(range: RangeInclusive<u64>, target: u64) -> impl Fn(u64) -> u64 + Sync {
    move |nonce| {
        assert!(range.contains(&nonce), "out-of-range candidate {nonce}");
        u64::from(nonce != target)
    }
}

fn assert_canonical_bounds() {
    let pow = SpongePow::new(10).unwrap();
    let last = pow.last_nonce();
    let first = last - 40;
    let search = |first, target| search_suffix(pow, &check_target(first..=last, target), first).0;
    assert_eq!(search(first, last + 1), None);
    assert_eq!(search(first, last), Some(last));
    assert_eq!(search(last + 1, last + 1), None);

    let pow = SpongePow::new(MAX_POW_BITS).unwrap();
    let first = u64::MAX - 512;
    let range = first..=u64::MAX;
    assert_eq!(
        search_suffix(pow, &check_target(range.clone(), first - 1), first).0,
        None
    );
    assert_eq!(
        search_suffix(pow, &check_target(range, u64::MAX), first).0,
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
        u64::from(![17, 35].contains(&nonce))
    };

    assert_eq!(
        search_parallel_with_pool::<true>(pow, &candidates, 0, &pool, build_pool),
        (Some(17), 18)
    );
    assert_eq!(
        search_parallel_with_pool::<true>(pow, &candidates, 18, &pool, build_pool),
        (Some(35), 18)
    );
    assert_eq!(startups.get(), 1);
}

#[test]
fn scalar_batch_bounds_hold_for_arbitrary_starts_ends_and_difficulties() {
    use super::Candidates;

    let all_zero = |_: u64| 0;
    let mut state = 0x94d0_49bb_1331_11ebu64;
    for _ in 0..512 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        let bits = (state >> 32) as u32 % 72;
        for (start, end) in [
            (state, state.rotate_left(19)),
            (u64::MAX - (state % 8), u64::MAX),
        ] {
            assert_eq!(all_zero.batch::<0>(start, end, bits), (None, 0));
            let expected = match (start <= end, bits <= u64::BITS) {
                (false, _) => (None, 0),
                (true, true) => (Some(start), 1),
                (true, false) => (None, (end - start).min(3) + 1),
            };
            assert_eq!(all_zero.batch::<4>(start, end, bits), expected);
        }
    }
}
