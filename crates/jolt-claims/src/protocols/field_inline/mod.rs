//! The field-inline protocol family: its id families, geometry, and
//! relation instantiations.
//!
//! Ownership rule: this module owns the field-inline ids and instantiates the
//! shared Twist identities (`crate::twist`) with them; that module owns
//! the algebra. `protocols::jolt` is a completely separate protocol family —
//! the two protocol modules never import each other (field-inline ids never enter the
//! jolt namespace), and their algebra is combined in `protocols::composed`
//! (pinned by the `protocol_modules_are_import_disjoint` boundary test).

pub mod geometry;
pub mod lattice;
pub mod relations;

mod config;

pub use config::{FieldInlineConfig, FieldInlineRepresentation, FIELD_REGISTERS_LOG_K};
pub use geometry::dimensions::{
    FieldRegistersReadWriteDimensions, FieldRegistersReadWriteOpeningPoint,
    FieldRegistersTraceDimensions,
};
pub use jolt_protocol_traits::ids::field_inline::{
    FieldInlineChallengeId, FieldInlineCommittedPolynomial, FieldInlineDerivedId, FieldInlineExpr,
    FieldInlineOpeningId, FieldInlinePolynomialId, FieldInlineRelationId,
    FieldInlineVirtualPolynomial, FieldRegistersClaimReductionChallenge,
    FieldRegistersClaimReductionPublic, FieldRegistersIncClaimReductionChallenge,
    FieldRegistersIncClaimReductionPublic, FieldRegistersReadWriteChallenge,
    FieldRegistersReadWritePublic, FieldRegistersValEvaluationPublic,
};
