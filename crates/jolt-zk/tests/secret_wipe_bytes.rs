#![cfg_attr(
    feature = "parallel",
    expect(
        clippy::unwrap_used,
        reason = "tests fail if the Rayon test pool cannot start"
    )
)]

use std::slice;

use jolt_zk::secret::wipe;

const MULTI_CHUNK_BYTES: usize = (1 << 16) + 17;

fn assert_wipe_zeroes_live_and_spare_allocation() {
    let mut bytes = vec![0xA5u8; MULTI_CHUNK_BYTES];
    let capacity = bytes.capacity();
    bytes.resize(capacity, 0xA5);
    bytes.truncate(11);

    wipe(&mut bytes);
    assert_eq!(bytes, [] as [u8; 0]);
    assert_eq!(bytes.capacity(), capacity);

    // SAFETY: `bytes.resize(capacity, 0xA5)` initialized every byte in
    // `0..capacity` before `truncate` and `wipe`, and `bytes` still uniquely
    // owns the allocation for the duration of this read.
    let wiped = unsafe { slice::from_raw_parts(bytes.as_ptr(), capacity) };
    assert!(wiped.iter().all(|&byte| byte == 0));
}

#[test]
fn wipe_zeroes_live_and_spare_bytes_outside_rayon() {
    assert_wipe_zeroes_live_and_spare_allocation();
}

#[cfg(feature = "parallel")]
#[test]
fn wipe_zeroes_live_and_spare_bytes_inside_rayon_worker() {
    use rayon::ThreadPoolBuilder;

    let pool = ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    pool.install(assert_wipe_zeroes_live_and_spare_allocation);
}
