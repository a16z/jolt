//! Native CPU implementations of the Akita backend interfaces.

pub mod commitment;
mod increments;
mod witness;

#[cfg(all(feature = "metal", target_os = "macos"))]
pub(crate) use witness::attach_committed_trace_cycle_rows;

#[cfg(feature = "field-inline")]
mod field_inline;
