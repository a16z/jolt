//! Relation identifiers and shared diagnostic identifiers used by the verifier.

use jolt_claims::protocols::field_inline::FieldInlineRelationId;
use jolt_claims::protocols::jolt::JoltRelationId;

pub use jolt_protocol_traits::ids::composed::{VerifierChallengeId, VerifierDerivedId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerifierRelationId {
    Jolt(JoltRelationId),
    FieldInline(FieldInlineRelationId),
}

impl From<JoltRelationId> for VerifierRelationId {
    fn from(id: JoltRelationId) -> Self {
        Self::Jolt(id)
    }
}

impl From<FieldInlineRelationId> for VerifierRelationId {
    fn from(id: FieldInlineRelationId) -> Self {
        Self::FieldInline(id)
    }
}
