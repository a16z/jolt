//! Return allocator-retained pages to the OS at memory lifetime boundaries.

#[cfg(feature = "parallel")]
pub use jolt_kernel_algorithms::mem::drop_in_background_thread;
pub use jolt_kernel_algorithms::mem::purge_retained_memory;

/// Drops on the caller. Selected by this crate's `parallel` feature, not
/// `jolt-kernel-algorithms`', so a serial build of this crate stays
/// synchronous even when feature unification enables parallel execution in
/// the shared dependency.
#[cfg(not(feature = "parallel"))]
pub fn drop_in_background_thread<T: Send + 'static>(data: T) {
    drop(data);
}
