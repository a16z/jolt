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

#[cfg(target_os = "macos")]
mod audit;
/// Emit a boundary for the opt-in command-buffer audit; inert by default.
#[cfg(target_os = "macos")]
pub use audit::marker as batch_audit_marker;
#[cfg(not(target_os = "macos"))]
pub fn batch_audit_marker(_label: &str) {}
