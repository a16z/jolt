//! Return allocator-retained pages to the OS at memory lifetime boundaries.

pub use jolt_kernel_algorithms::mem::{drop_in_background_thread, purge_retained_memory};
