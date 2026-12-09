//! Shared claim and expression types for Jolt protocols.
//!
//! Exhaustive matches on [`ComposedOpeningId`](protocols::composed::ComposedOpeningId)
//! need an `External` arm. Proof encoding and the transcript are unchanged.

// In the jolt-verifier runtime closure: stricter panic and unsafe discipline
// than the workspace lints (specs/verifier-closure-lints.md).
#![forbid(unsafe_code)]
#![deny(
    clippy::get_unwrap,
    clippy::string_slice,
    clippy::fallible_impl_from,
    clippy::mem_forget,
    clippy::exit,
    clippy::panic_in_result_fn,
    clippy::let_underscore_must_use,
    clippy::host_endian_bytes
)]
// wildcard_enum_match_arm is omitted: claim resolvers and test evaluation maps
// are fail-closed by construction (unmatched ids return Err/None/zero, never a
// wrong success path), so the lint would be annotation churn with no catch.

// The per-relation claim structs in `protocols/jolt/relations/**` carry
// `#[derive(InputClaims/OutputClaims)]`, whose generated impls reference the
// claim-data traits and id types through absolute `::jolt_claims::*` paths. Inside
// this crate those paths only resolve via this self-alias.
extern crate self as jolt_claims;

pub mod lattice;
pub mod protocols;
pub mod r1cs;
#[cfg(test)]
mod symbolic_tests;
pub mod twist;

use jolt_claim_expr::formula_error;
pub use jolt_claim_expr::{
    challenge, constant, derived, impl_flat_output_expression, opening, referenced_openings, Expr,
    FactoredExpr, FactoredTerm, Source, SumcheckDomain, SymbolicSumcheck, Term,
};
#[doc(hidden)]
pub use jolt_protocol_traits::claims::__MapCellId;
pub use jolt_protocol_traits::claims::{
    ChallengeDrawError, InputClaims, MapCells, MissingOpeningValue, NoChallenges, NoInputs,
    NoOutputs, OutputClaims, SumcheckChallenges,
};
