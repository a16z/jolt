//! Lazily bound one-hot columns and their index sources.

pub use jolt_kernel_algorithms::lazy_ra::{
    ChunkIndexSource, LazyFoldedRa, LazyRaBranches, LazyRaDense, LazyRaError, LazyRaPrefix,
    LazyRaRows, RetainedMemoryPolicy,
};
pub(super) use jolt_kernel_algorithms::lazy_ra::{
    can_gather_packed, double_branches, gather_pairs_by_index, gather_values_by_index, LazyBind,
    PairedBranchTables, PairedGather, DEFAULT_MAX_WIDTH,
};

#[cfg(test)]
mod paired;
