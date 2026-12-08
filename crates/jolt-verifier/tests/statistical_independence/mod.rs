// Legacy-generated ZK fixtures; only when field-inline is disabled (see
// soundness/tampering/mod.rs).
#[cfg(all(not(feature = "akita"), not(feature = "field-inline")))]
pub mod zk;
