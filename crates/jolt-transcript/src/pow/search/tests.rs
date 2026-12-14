#![expect(clippy::unwrap_used, reason = "tests")]

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use super::{
    init_global_pool_threads, search_in_active_pool_or_serial, search_parallel_with_pool,
    search_sequential,
};
use super::{search_suffix, SpongePow};
use crate::MAX_POW_BITS;
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
use rayon::ThreadPoolBuilder;
use std::ops::RangeInclusive;
#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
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
    #[cfg(all(
        feature = "parallel",
        target_has_atomic = "64",
        not(target_family = "wasm")
    ))]
    ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap()
        .install(assert_canonical_bounds);
    #[cfg(not(all(
        feature = "parallel",
        target_has_atomic = "64",
        not(target_family = "wasm")
    )))]
    assert_canonical_bounds();
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
#[test]
fn parallel_suffix_respects_canonical_bounds() {
    ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap()
        .install(assert_canonical_bounds);
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
#[test]
fn failed_pool_startup_is_cached_and_searches_serially() {
    let pow = SpongePow::new(10).unwrap();
    let global_threads = OnceLock::new();
    let startups = Cell::new(0);
    let queried_threads = Cell::new(false);
    let resolve_threads = || {
        startups.set(startups.get() + 1);
        init_global_pool_threads(
            || {
                ThreadPoolBuilder::new()
                    .num_threads(4)
                    .spawn_handler(|_| Err(io::Error::other("worker startup failed")))
                    .build()
                    .map(|_| ())
            },
            || {
                queried_threads.set(true);
                4
            },
        )
    };
    let caller = std::thread::current().id();
    let candidates = |nonce| {
        assert_eq!(rayon::current_thread_index(), None);
        assert_eq!(std::thread::current().id(), caller);
        u64::from(![17, 35].contains(&nonce))
    };

    assert_eq!(
        search_parallel_with_pool::<true>(pow, &candidates, 0, &global_threads, resolve_threads),
        (Some(17), 18)
    );
    assert_eq!(
        search_parallel_with_pool::<true>(pow, &candidates, 18, &global_threads, resolve_threads),
        (Some(35), 18)
    );
    assert_eq!(startups.get(), 1);
    assert!(!queried_threads.get());
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
#[expect(clippy::panic, reason = "exercises catch_unwind fallback")]
#[test]
fn single_thread_global_pool_does_not_escalate_outside_rayon() {
    // Ensure a real `GlobalPoolAlreadyInitialized` error can be produced cleanly.
    drop(ThreadPoolBuilder::new().build_global());

    let caller = std::thread::current().id();
    for bits in [10, 13] {
        let pow = SpongePow::new(bits).unwrap();
        let global_threads = OnceLock::new();
        let probes = Cell::new(0);
        let resolve_threads = || {
            probes.set(probes.get() + 1);
            init_global_pool_threads(|| ThreadPoolBuilder::new().build_global(), || 1)
        };
        let candidates = |nonce| {
            assert_eq!(rayon::current_thread_index(), None);
            assert_eq!(std::thread::current().id(), caller);
            u64::from(![41, 300].contains(&nonce))
        };

        assert_eq!(
            search_parallel_with_pool::<true>(
                pow,
                &candidates,
                0,
                &global_threads,
                resolve_threads
            ),
            (Some(41), 42)
        );
        assert_eq!(
            search_parallel_with_pool::<true>(
                pow,
                &candidates,
                42,
                &global_threads,
                resolve_threads
            ),
            (Some(300), 259)
        );
        assert_eq!(probes.get(), 1);
    }

    // If an earlier `build_global()` failed and left Rayon's global registry empty,
    // `current_num_threads()` panics; `init_global_pool_threads` catches it and
    // falls back to serial search.
    assert_eq!(
        init_global_pool_threads(
            || ThreadPoolBuilder::new().build_global(),
            || panic!("uninitialized global pool"),
        ),
        None
    );
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
#[test]
fn single_thread_and_parallel_find_identical_least_nonce() {
    let single_pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let multi_pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();

    for bits in [10, 12, 13] {
        let pow = SpongePow::new(bits).unwrap();
        let last = pow.last_nonce();
        let cases: &[&[u64]] = &[&[0], &[15, 16, 17], &[255, 256, 257], &[300, 35, 1024]];
        for targets in cases {
            let candidates = |nonce| u64::from(!targets.contains(&nonce));
            let expected = search_sequential(pow, &candidates);
            assert_eq!(expected, targets.iter().copied().min());

            let outside_single = OnceLock::new();
            assert_eq!(
                search_parallel_with_pool::<false>(pow, &candidates, 0, &outside_single, || {
                    Some(1)
                })
                .0,
                expected
            );
            assert_eq!(
                single_pool.install(|| search_suffix(pow, &candidates, 0).0),
                expected
            );
            assert_eq!(
                multi_pool.install(|| search_suffix(pow, &candidates, 0).0),
                expected
            );
        }

        // Tail near `last_nonce`: no match vs match at `last_nonce`.
        let first = last - 300;
        let none = |_: u64| 1;
        let at_last = |nonce: u64| u64::from(nonce != last);
        let outside_single = OnceLock::new();
        assert_eq!(
            search_parallel_with_pool::<false>(pow, &none, first, &outside_single, || Some(1)).0,
            None
        );
        assert_eq!(
            multi_pool.install(|| search_suffix(pow, &none, first).0),
            None
        );
        assert_eq!(
            search_parallel_with_pool::<false>(pow, &at_last, first, &outside_single, || Some(1)).0,
            Some(last)
        );
        assert_eq!(
            multi_pool.install(|| search_suffix(pow, &at_last, first).0),
            Some(last)
        );
    }
}

#[cfg(all(
    feature = "parallel",
    target_has_atomic = "64",
    not(target_family = "wasm")
))]
#[test]
fn active_pool_or_serial_path_avoids_global_pool_outside_rayon() {
    let pow = SpongePow::new(10).unwrap();
    let caller = std::thread::current().id();
    let serial_candidates = |nonce| {
        assert_eq!(rayon::current_thread_index(), None);
        assert_eq!(std::thread::current().id(), caller);
        u64::from(nonce != 17)
    };
    assert_eq!(
        search_in_active_pool_or_serial::<true>(pow, &serial_candidates, 0),
        (Some(17), 18)
    );

    let multi_pool = ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let multi_candidates = |nonce| u64::from(![300, 17, 512].contains(&nonce));
    assert_eq!(
        multi_pool
            .install(|| search_in_active_pool_or_serial::<false>(pow, &multi_candidates, 0).0),
        Some(17)
    );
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
