//! Lazily bound one-hot columns and their index sources.

pub(super) use jolt_kernel_algorithms::lazy_ra::{
    can_gather_packed, double_branches, GatherRow, LazyBind, PairedGather, PairedRow,
    DEFAULT_MAX_WIDTH,
};
pub use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaBranches, LazyRaDense, LazyRaError, LazyRaPrefix,
    LazyRaRows, RetainedMemoryPolicy,
};

#[cfg(test)]
mod paired;
