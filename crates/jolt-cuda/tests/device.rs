#[cfg(feature = "gpu-tests")]
#[expect(clippy::unwrap_used, reason = "a device error fails the test")]
mod gpu {
    mod support;

    use std::sync::Barrier;
    use std::thread;

    use jolt_cuda::Context;

    use support::{device, RawDriver};

    #[test]
    fn device_zero_reports_a_descriptor() {
        let device = device();
        let descriptor = device.descriptor();
        assert_eq!(descriptor.ordinal, 0);
        assert_ne!(descriptor.name, "");
        assert!(descriptor.compute_capability.major > 0);
        assert!(descriptor.sm_count > 0);
        assert!(descriptor.total_memory > 0);
        assert!(descriptor.driver_version.major > 0);
    }

    /// `Context::new` leaves the thread's current context in place, both
    /// while the new context lives and after it is destroyed.
    #[test]
    fn creating_a_context_keeps_the_current_one() {
        let device = device();
        let driver = RawDriver::load();
        let outer = driver.push_new_context();
        assert_eq!(driver.current(), outer);
        let context = Context::new(&device).unwrap();
        assert_eq!(driver.current(), outer);
        drop(context);
        assert_eq!(driver.current(), outer);
        driver.destroy(outer);
    }

    /// Two threads hold contexts on device 0 at once, as two gang workers on
    /// one ordinal do.
    #[test]
    fn threads_open_their_own_contexts_on_one_device() {
        let device = device();
        let both_open = Barrier::new(2);
        thread::scope(|scope| {
            for _ in 0..2 {
                let _worker = scope.spawn(|| {
                    let context = Context::new(&device);
                    let _leader = both_open.wait();
                    let _context = context.unwrap();
                });
            }
        });
    }
}
