use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::device::Device;
use crate::error::CudaError;
use crate::stream::{Lane, Stream};
use crate::sys::{RawContext, RawPool, RawStream};

/// A CUDA context on one device, owned by the thread that created it.
///
/// Each [`Context::new`] creates a new non-primary context, so threads that
/// open the same device each get their own. A `Context` is neither `Send` nor
/// `Sync`, so it stays on the thread that created it, and so do its buffers.
/// It is destroyed once it and every buffer, staging, fence and kernel set
/// made from it have dropped.
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<jolt_cuda::Context>();
/// ```
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<jolt_cuda::Context>();
/// ```
pub struct Context {
    inner: Rc<ContextInner>,
}

/// How a [`Context`] uses its device.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContextOptions {
    /// The release threshold, in bytes, to give the device's memory pool
    /// when the process has left it as the driver configures it; `None`
    /// gives three quarters of the device's memory. See [`Context::new`].
    pub pool_release_threshold: Option<u64>,
    /// Fill every new [`DeviceBuffer`](crate::DeviceBuffer) with `0xA5`
    /// bytes, so a kernel that reads memory it never wrote shows it.
    pub debug_poison: bool,
}

/// The state a context's buffers share with it.
pub(crate) struct ContextInner {
    compute: RawStream,
    transfer: RawStream,
    pub(crate) pool: RawPool,
    pub(crate) debug_poison: bool,
    transfers: Cell<TransferTally>,
    pub(crate) raw: Arc<RawContext>,
}

impl Context {
    /// Creates a context on `device` for the calling thread, with one stream
    /// per [`Lane`]. The thread's current context is the same afterwards as
    /// before.
    ///
    /// The context allocates from the memory pool its device has when it is
    /// created. If the process has left that pool as the driver configures
    /// it, the device's default pool with a release threshold of 0, which
    /// returns freed memory to the system at every synchronization, the
    /// context sets the threshold to `options.pool_release_threshold`. A pool
    /// the process selected, or whose threshold it set, is left as it is, and
    /// must outlive the context.
    pub fn new(device: &Device, options: &ContextOptions) -> Result<Self, CudaError> {
        let descriptor = device.descriptor();
        if !descriptor.memory_pools_supported {
            return Err(CudaError::NoMemoryPools {
                ordinal: descriptor.ordinal,
            });
        }
        let driver = device.driver;
        let raw = Arc::new(driver.create_context(device.handle, descriptor.ordinal)?);
        let pool = driver.device_pool(device.handle)?;
        if pool == driver.default_device_pool(device.handle)? && pool.release_threshold()? == 0 {
            let threshold = options
                .pool_release_threshold
                .unwrap_or((descriptor.total_memory / 4).saturating_mul(3));
            pool.set_release_threshold(threshold)?;
        }
        let (least, greatest) = raw.stream_priorities()?;
        let inner = ContextInner {
            compute: RawStream::new(&raw, greatest)?,
            transfer: RawStream::new(&raw, least)?,
            pool,
            debug_poison: options.debug_poison,
            transfers: Cell::default(),
            raw,
        };
        Ok(Self {
            inner: Rc::new(inner),
        })
    }

    pub fn stream(&self, lane: Lane) -> Stream<'_> {
        Stream::new(&self.inner, lane)
    }

    /// The host transfers this context's buffers have made.
    pub fn transfers(&self) -> TransferTally {
        self.inner.transfers.get()
    }

    /// Bytes currently free on the device. Admission is a snapshot, not a reservation.
    pub fn free_memory(&self) -> Result<u64, CudaError> {
        self.inner.raw.free_memory()
    }

    /// Unused bytes retained by this context's allocation pool. The driver
    /// excludes these from `free_memory`. Contexts sharing a pool see the same credit.
    pub fn reusable_memory(&self) -> Result<u64, CudaError> {
        self.inner.pool.reusable_memory()
    }

    /// Attribute transfers to the completed request before serving another proof.
    pub fn take_transfers(&self) -> TransferTally {
        self.inner.transfers.take()
    }

    pub(crate) fn inner(&self) -> &Rc<ContextInner> {
        &self.inner
    }
}

impl ContextInner {
    pub(crate) fn stream(&self, lane: Lane) -> &RawStream {
        match lane {
            Lane::Compute => &self.compute,
            Lane::Transfer => &self.transfer,
        }
    }

    /// Counts a transfer of `bytes` that started at `started` and has
    /// completed.
    pub(crate) fn count_transfer(&self, direction: Direction, bytes: usize, started: Instant) {
        let mut tally = self.transfers.get();
        let transfers = match direction {
            Direction::HostToDevice => &mut tally.host_to_device,
            Direction::DeviceToHost => &mut tally.device_to_host,
        };
        transfers.count = transfers.count.saturating_add(1);
        transfers.bytes = transfers.bytes.saturating_add(bytes as u64);
        transfers.wall = transfers.wall.saturating_add(started.elapsed());
        self.transfers.set(tally);
    }
}

pub(crate) enum Direction {
    HostToDevice,
    DeviceToHost,
}

/// The host transfers a context's buffers have made, by direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferTally {
    pub host_to_device: Transfers,
    pub device_to_host: Transfers,
}

/// Completed host transfers in one direction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Transfers {
    /// Calls that completed.
    pub count: u64,
    pub bytes: u64,
    /// Host time spent in those calls. Each returns once its copy has
    /// completed, so this includes waiting for work enqueued on the lane
    /// before the copy.
    pub wall: Duration,
}

impl TransferTally {
    /// Sum worker time (simultaneous transfers on two workers both count).
    pub fn merge(&mut self, other: Self) {
        for (total, part) in [
            (&mut self.host_to_device, other.host_to_device),
            (&mut self.device_to_host, other.device_to_host),
        ] {
            total.bytes = total.bytes.saturating_add(part.bytes);
            total.count = total.count.saturating_add(part.count);
            total.wall = total.wall.saturating_add(part.wall);
        }
    }
}
