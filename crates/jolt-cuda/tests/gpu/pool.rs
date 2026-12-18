//! The release-threshold policy of `Context::new`, which changes only a pool
//! the process left as the driver configures it. Each test changes device
//! 0's pools for its whole process, so these rely on nextest running every
//! test in a process of its own.

use jolt_cuda::{Context, ContextOptions, DeviceBuffer, Lane};

use super::support::{device, RawDriver};

const MIB: u64 = 1 << 20;

#[test]
fn context_sets_the_threshold_of_a_default_pool_left_at_zero() {
    let device = device();
    let driver = RawDriver::load();
    let pool = driver.default_pool();
    assert_eq!(driver.current_pool(), pool);

    driver.set_release_threshold(pool, 0);
    let _context = Context::new(&device, &ContextOptions::default()).unwrap();
    let three_quarters = device.descriptor().total_memory / 4 * 3;
    assert_eq!(driver.release_threshold(pool), three_quarters);

    driver.set_release_threshold(pool, 0);
    let options = ContextOptions {
        pool_release_threshold: Some(512 * MIB),
        ..ContextOptions::default()
    };
    let _context = Context::new(&device, &options).unwrap();
    assert_eq!(driver.release_threshold(pool), 512 * MIB);
}

#[test]
fn context_keeps_a_threshold_the_process_set() {
    let device = device();
    let driver = RawDriver::load();
    let pool = driver.default_pool();
    driver.set_release_threshold(pool, 64 * MIB);
    let options = ContextOptions {
        pool_release_threshold: Some(512 * MIB),
        ..ContextOptions::default()
    };
    let _context = Context::new(&device, &options).unwrap();
    assert_eq!(driver.release_threshold(pool), 64 * MIB);
}

/// A pool the process selected keeps its threshold, the default pool is not
/// touched, and the context allocates from the selected pool.
#[test]
fn context_leaves_a_selected_pool_alone_and_allocates_from_it() {
    let device = device();
    let driver = RawDriver::load();
    let default = driver.default_pool();
    driver.set_release_threshold(default, 0);
    let selected = driver.create_pool();
    driver.select_pool(selected);

    let context = Context::new(&device, &ContextOptions::default()).unwrap();
    assert_eq!(driver.current_pool(), selected);
    assert_eq!(driver.release_threshold(default), 0);
    assert_eq!(driver.release_threshold(selected), 0);

    let compute = context.stream(Lane::Compute);
    let mut buffer = DeviceBuffer::<u8>::alloc(compute, MIB as usize).unwrap();
    buffer.copy_in(compute, 0, &[1]).unwrap();
    assert!(driver.used_memory(selected) >= MIB);
    assert_eq!(driver.used_memory(default), 0);

    drop(buffer);
    drop(context);
    driver.select_pool(default);
    driver.destroy_pool(selected);
}

#[test]
fn released_allocations_are_reusable_across_proofs() {
    let context = Context::new(&device(), &ContextOptions::default()).unwrap();
    let stream = context.stream(Lane::Compute);
    let size = 64 * MIB;
    for _ in 0..2 {
        let buffer = DeviceBuffer::<u8>::alloc(stream, size as usize).unwrap();
        stream.synchronize().unwrap();
        let live = context.reusable_memory().unwrap();
        drop(buffer);
        stream.synchronize().unwrap();
        assert!(context.reusable_memory().unwrap() >= live + size);
    }
}
