//! Claim contracts and identifiers for defining sumcheck relations independently
//! of Jolt's concrete protocol definitions.
//!
//! Use [`claims`] to build and resolve typed claim values, [`expr`] to describe
//! relations symbolically, and [`ids`] to share identifiers across relation
//! definitions and verifiers.

#![forbid(unsafe_code)]
#![deny(
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes,
    clippy::indexing_slicing
)]

pub mod claims;
pub mod ids;

/// Symbolic expressions and sumcheck descriptions for defining relations.
pub mod expr {
    pub use jolt_claim_expr::{
        challenge, derived, opening, Expr, FactoredExpr, Source, SumcheckDomain, SymbolicSumcheck,
        Term,
    };
}

/// Derive support for assembling individual relations into sumcheck batches.
pub mod relations {
    /// Generates batch claim types and drivers from a struct of sumcheck relations.
    pub use jolt_verifier_derive::SumcheckBatch;
}

#[cfg(test)]
extern crate self as jolt_claims;
#[cfg(test)]
use ids as protocols;
