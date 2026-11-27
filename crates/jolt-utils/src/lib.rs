//! Dependency-light utilities shared across the Jolt workspace.
//!
//! This crate sits at the very bottom of the workspace dependency graph: it
//! must not depend on any other jolt crate, so every crate — jolt-field
//! included — can use it without cycles. Anything that needs a `Field` bound
//! belongs elsewhere.
//!
//! - [`alloc`]: zeroed allocation ([`unsafe_allocate_zero_vec`], [`try_allocate_zero_vec`])
//! - [`math`]: the `Math` trait (`pow2`, `log_2`) and power-of-two log helpers
//! - `thread` (feature `parallel`): index-parallel collection primitives,
//!   including `par_collect_windows` and `par_collect_arc`

pub mod alloc;
pub mod math;
#[cfg(feature = "parallel")]
pub mod thread;

pub use alloc::{try_allocate_zero_vec, unsafe_allocate_zero_vec};
pub use math::{checked_log2_power_of_two, log2_power_of_two, Math};
#[cfg(feature = "parallel")]
pub use thread::{
    par_collect_arc, par_collect_windows, par_collect_windows_with_room, par_concat,
    FirstErrorLatch,
};
