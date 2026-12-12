//! Streams and events.

use std::ffi::{c_int, c_uint};
use std::ptr;
use std::sync::Arc;

use super::{Bound, CUevent, CUstream, Driver, RawContext};
use crate::error::CudaError;

/// `CU_STREAM_NON_BLOCKING`: the stream does not synchronize with the
/// legacy default stream.
const CU_STREAM_NON_BLOCKING: c_uint = 0x1;
/// `CU_EVENT_DISABLE_TIMING`: events only order work.
const CU_EVENT_DISABLE_TIMING: c_uint = 0x2;

/// A stream of a context, destroyed on drop. The driver releases a stream
/// that still has work queued once that work completes.
pub(crate) struct RawStream {
    pub(super) handle: CUstream,
    pub(super) context: Arc<RawContext>,
}

impl RawStream {
    /// A non-blocking stream with `priority`, a value in the range
    /// [`RawContext::stream_priorities`] reports.
    pub(crate) fn new(context: &Arc<RawContext>, priority: c_int) -> Result<Self, CudaError> {
        let _bound = context.bind()?;
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a live out-pointer, and the context is current.
        let status = unsafe {
            (context.driver.table.cuStreamCreateWithPriority)(
                &raw mut handle,
                CU_STREAM_NON_BLOCKING,
                priority,
            )
        };
        context.driver.check(status, "cuStreamCreateWithPriority")?;
        Ok(Self {
            handle,
            context: Arc::clone(context),
        })
    }

    pub(super) fn driver(&self) -> &'static Driver {
        self.context.driver
    }

    /// Binds the stream's context on this thread until the guard drops.
    pub(super) fn bind(&self) -> Result<BoundStream<'_>, CudaError> {
        Ok(BoundStream {
            stream: self,
            _bound: self.context.bind()?,
        })
    }

    /// An event that completes after every operation enqueued on the stream
    /// so far.
    pub(crate) fn record(&self) -> Result<RawEvent, CudaError> {
        let event = RawEvent::new(&self.context)?;
        self.bind()?.record(&event)?;
        Ok(event)
    }

    /// Makes every operation enqueued on the stream after this call wait for
    /// `event`, which may belong to any context.
    pub(crate) fn wait(&self, event: &RawEvent) -> Result<(), CudaError> {
        let _bound = self.context.bind()?;
        // SAFETY: both handles are live, and the stream's context is current.
        let status =
            unsafe { (self.driver().table.cuStreamWaitEvent)(self.handle, event.handle, 0) };
        self.driver().check(status, "cuStreamWaitEvent")
    }
}

impl Drop for RawStream {
    fn drop(&mut self) {
        let destroyed = self.context.bind().and_then(|_bound| {
            // SAFETY: `handle` came from `cuStreamCreateWithPriority` and is
            // destroyed only here.
            let status = unsafe { (self.driver().table.cuStreamDestroy_v2)(self.handle) };
            self.driver().check(status, "cuStreamDestroy_v2")
        });
        if let Err(error) = destroyed {
            tracing::error!(%error, "leaking a CUDA stream");
        }
    }
}

/// A stream whose context [`RawStream::bind`] made current on this thread,
/// until the guard drops. Work enqueued under a guard is waited for or
/// recorded under the same bind, so no second bind can fail in between.
pub(super) struct BoundStream<'a> {
    stream: &'a RawStream,
    _bound: Bound<'a>,
}

impl BoundStream<'_> {
    /// Blocks until every operation enqueued on the stream has completed, or
    /// returns the error that stopped it.
    pub(super) fn synchronize(&self) -> Result<(), CudaError> {
        let driver = self.stream.driver();
        // SAFETY: `handle` is a live stream of the current context.
        let status = unsafe { (driver.table.cuStreamSynchronize)(self.stream.handle) };
        driver.check(status, "cuStreamSynchronize")
    }

    /// Waits for the stream after an attempt to enqueue work on it, whose
    /// result is `enqueued`. If the wait fails, returns its error, since it
    /// says what state the stream is in, and logs a failed `enqueued`;
    /// otherwise returns `enqueued`.
    pub(super) fn synchronize_after(
        &self,
        enqueued: Result<(), CudaError>,
    ) -> Result<(), CudaError> {
        let waited = self.synchronize();
        if let (Err(error), Err(_)) = (&enqueued, &waited) {
            tracing::error!(%error, "enqueueing failed before a failed wait");
        }
        waited.and(enqueued)
    }

    /// Records `event`, an event of the stream's context, after every
    /// operation enqueued on the stream so far.
    pub(super) fn record(&self, event: &RawEvent) -> Result<(), CudaError> {
        let driver = self.stream.driver();
        // SAFETY: both handles are live and belong to the current context.
        let status = unsafe { (driver.table.cuEventRecord)(event.handle, self.stream.handle) };
        driver.check(status, "cuEventRecord")
    }
}

/// An event of one context, destroyed on drop. The driver releases an event
/// that has not completed once it completes.
pub(crate) struct RawEvent {
    handle: CUevent,
    context: Arc<RawContext>,
}

// SAFETY: events may be waited on and destroyed from any thread; every call
// binds the event's context first, and the `Arc` keeps that context alive.
unsafe impl Send for RawEvent {}
// SAFETY: as for `Send`; `&RawEvent` gives access only to driver calls.
unsafe impl Sync for RawEvent {}

impl RawEvent {
    pub(super) fn new(context: &Arc<RawContext>) -> Result<Self, CudaError> {
        let _bound = context.bind()?;
        let mut handle = ptr::null_mut();
        // SAFETY: `handle` is a live out-pointer, and the context is current.
        let status = unsafe {
            (context.driver.table.cuEventCreate)(&raw mut handle, CU_EVENT_DISABLE_TIMING)
        };
        context.driver.check(status, "cuEventCreate")?;
        Ok(Self {
            handle,
            context: Arc::clone(context),
        })
    }

    /// Blocks the calling thread until the event completes. An event never
    /// recorded is complete.
    pub(crate) fn synchronize(&self) -> Result<(), CudaError> {
        let _bound = self.context.bind()?;
        // SAFETY: `handle` is a live event of the current context.
        let status = unsafe { (self.context.driver.table.cuEventSynchronize)(self.handle) };
        self.context.driver.check(status, "cuEventSynchronize")
    }
}

impl Drop for RawEvent {
    fn drop(&mut self) {
        let destroyed = self.context.bind().and_then(|_bound| {
            // SAFETY: `handle` came from `cuEventCreate` and is destroyed only
            // here.
            let status = unsafe { (self.context.driver.table.cuEventDestroy_v2)(self.handle) };
            self.context.driver.check(status, "cuEventDestroy_v2")
        });
        if let Err(error) = destroyed {
            tracing::error!(%error, "leaking a CUDA event");
        }
    }
}
