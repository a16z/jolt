//! Runtime over Metal: open a [`Device`], build a [`ShaderLibrary`] with every
//! pipeline created up front, move data through [`DeviceBuffer`]s, and run
//! [`Batch`]es of dispatches through an explicit unsafe shader boundary.

mod batch;
mod buffer;
mod device;
mod heap;
mod library;
mod sys;

pub use batch::{Batch, BatchTimings, Binding, DispatchTimestamps, Grid, TimestampSampling};
pub use buffer::DeviceBuffer;
pub use device::{Device, DeviceLimits};
pub use heap::BufferHeap;
pub use library::{host_name, LibrarySpec, MslType, Pipeline, ShaderLibrary};
