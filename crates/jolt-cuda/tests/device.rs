use std::io::Result;

pub mod abi;

#[test]
fn generated_headers_are_current() -> Result<()> {
    for (path, contents) in abi::headers() {
        let actual = std::fs::read_to_string(path)?;
        assert_eq!(
            actual, contents,
            "regenerate {path} with cargo run -p jolt-cuda --example generate_headers"
        );
    }
    Ok(())
}

#[cfg(feature = "gpu-tests")]
#[expect(clippy::unwrap_used, reason = "a device error fails the test")]
mod gpu {
    mod fields;
    mod launch;
    mod memory;
    mod pool;
    mod support;

    use jolt_cuda::{
        Context, ContextOptions, CudaError, DeviceBuffer, DeviceGang, GangService, Lane,
        ServiceFactory, WorkerId,
    };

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

    #[test]
    fn creating_a_context_keeps_the_current_one() {
        let device = device();
        let driver = RawDriver::load();
        let outer = driver.push_new_context();
        assert_eq!(driver.current(), outer);
        let context = Context::new(&device, &ContextOptions::default()).unwrap();
        assert_eq!(driver.current(), outer);
        drop(context);
        assert_eq!(driver.current(), outer);
        driver.destroy(outer);
    }

    struct Cell(DeviceBuffer<u32>);

    struct Cells;

    impl ServiceFactory for Cells {
        type Service = Cell;

        fn create(&self, worker: WorkerId, context: &Context) -> Result<Cell, CudaError> {
            let stream = context.stream(Lane::Transfer);
            let mut buffer = DeviceBuffer::alloc(stream, 1)?;
            buffer.copy_in(stream, 0, &[worker.index as u32])?;
            Ok(Cell(buffer))
        }
    }

    impl GangService for Cell {
        type Request = u32;
        type Reply = u32;

        fn handle(&mut self, context: &Context, value: u32) -> Result<u32, CudaError> {
            let stream = context.stream(Lane::Transfer);
            let mut previous = [0];
            self.0.copy_out(stream, 0, &mut previous)?;
            self.0.copy_in(stream, 0, &[value])?;
            Ok(previous[0])
        }
    }

    /// The workers make this process's first driver calls, concurrently.
    #[test]
    fn two_workers_keep_independent_buffers_on_one_device() {
        let mut gang = DeviceGang::new(&[0, 0], &ContextOptions::default()).unwrap();
        let cells = gang.install(Cells).unwrap();
        assert_eq!(gang.wave(&cells, vec![7, 5]).unwrap(), [0, 1]);
        assert_eq!(gang.wave(&cells, vec![9, 3]).unwrap(), [7, 5]);
    }
}
