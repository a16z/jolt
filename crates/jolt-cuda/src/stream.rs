use std::rc::Rc;

use crate::context::ContextInner;
use crate::error::CudaError;
use crate::sys::{RawEvent, RawStream};

/// The role of one of a [`Context`](crate::Context)'s streams.
///
/// A context creates one stream per lane when it is created. Work on one lane
/// runs in the order it was enqueued; work on different lanes runs in no
/// fixed order, except where a buffer handoff
/// ([`DeviceBuffer::hand_to`](crate::DeviceBuffer::hand_to)) orders it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Lane {
    /// The proof's critical path, at the device's greatest stream priority.
    Compute,
    /// Copies that overlap compute, at the device's least stream priority.
    Transfer,
}

/// One lane of one context, where copies and kernel launches are enqueued.
#[derive(Clone, Copy)]
pub struct Stream<'a> {
    pub(crate) context: &'a Rc<ContextInner>,
    lane: Lane,
}

impl<'a> Stream<'a> {
    pub(crate) fn new(context: &'a Rc<ContextInner>, lane: Lane) -> Self {
        Self { context, lane }
    }

    /// Waits for every operation already enqueued on this lane.
    pub fn synchronize(self) -> Result<(), CudaError> {
        self.raw().bind()?.synchronize()
    }

    pub fn lane(self) -> Lane {
        self.lane
    }

    /// A fence that completes after every operation enqueued on this lane so
    /// far.
    pub fn record(self) -> Result<Fence, CudaError> {
        Ok(Fence {
            event: self.raw().record()?,
        })
    }

    pub(crate) fn raw(self) -> &'a RawStream {
        self.context.stream(self.lane)
    }
}

/// A recorded point on one lane: a CUDA event.
///
/// A `Fence` is `Send` and `Sync`, so a thread other than the context's may
/// wait on it, and it keeps the context's driver state alive until it drops.
pub struct Fence {
    event: RawEvent,
}

impl Fence {
    /// Blocks the calling thread until every operation enqueued on the
    /// fence's lane before it has completed.
    pub fn wait(&self) -> Result<(), CudaError> {
        self.event.synchronize()
    }
}
