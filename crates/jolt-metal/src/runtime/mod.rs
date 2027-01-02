//! Runtime over Metal: open a [`Device`], build a [`ShaderLibrary`] with every
//! pipeline created up front, move data through [`DeviceBuffer`]s, and run
//! [`Batch`]es of dispatches through an explicit unsafe shader boundary.

#[cfg(any(test, feature = "test-utils"))]
mod archive;
mod batch;
mod buffer;
mod device;
mod library;
mod sys;

#[cfg(any(test, feature = "test-utils"))]
pub use archive::{inspect_pipeline_binary_archive, PipelineArchiveInspection};
pub use batch::{Batch, Binding, Grid};
pub use buffer::{BorrowedReadOnlyBuffer, BufferResidency, DeviceBuffer, PinnedReadOnlyBuffer};
pub use device::{Device, DeviceLimits};
pub use library::{host_name, LibrarySpec, MslType, Pipeline, ShaderLibrary};
