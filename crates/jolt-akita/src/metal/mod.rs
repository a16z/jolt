//! Metal implementations of the device hooks of Akita's prover, with the
//! buffer helpers that `trace_onehot::metal` shares.

pub(crate) mod capacity;
pub(crate) mod cyclic_quotient;
pub(crate) mod decompose_fold;
pub(crate) mod digit_range;
pub(crate) mod matvec;
pub(crate) mod packing_dense;
pub(crate) mod relation_prefix;
pub(crate) mod stage3;
