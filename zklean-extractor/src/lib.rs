//! ZkLean Extractor Library
//!
//! Provides the MleAst symbolic field type for transpiling Jolt verifier
//! operations to external circuit representations.
//!
//! ## Module Structure
//!
//! - `mle_ast`: Core AST types (MleAst, Node, Atom, Edge) and JoltField implementation
//! - `scalar_ops`: Modular arithmetic for Fp128 scalar field elements
//! - `ast_bundle`: IR types for transpilation (`AstBundle` is serializable; `AstCommitment` is symbolic)

pub mod constants;
pub mod instruction;
pub mod lean_tests;
pub mod lookup_table_flags;
pub mod lookups;
pub mod modules;
pub mod r1cs;
pub mod sumchecks;
pub mod util;

pub mod ast_bundle;
pub mod mle_ast;
pub mod scalar_ops;

pub use ast_bundle::{Assertion, AstBundle, AstCommitment, WitnessType};
pub use mle_ast::{set_pending_point_elements, take_pending_point_elements};
pub use mle_ast::{DefaultMleAst, MleAst};
