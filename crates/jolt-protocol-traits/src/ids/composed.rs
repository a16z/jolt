//! Identifiers for resolving openings and reporting diagnostics across relation families.

use super::field_inline::{FieldInlineChallengeId, FieldInlineDerivedId, FieldInlineOpeningId};
use super::jolt::{JoltChallengeId, JoltDerivedId, JoltOpeningId};

/// An id in a protocol family defined outside Jolt.
///
/// The family and the verifier composing it must uphold these soundness
/// requirements.
///
/// - Declare one constant `family` string in `ConcreteSumcheck::EXTERNAL_ID_FAMILY`.
///   Each external family in the same verifier must have a distinct string.
/// - The `From` conversions into `ComposedOpeningId`, `VerifierDerivedId`, and
///   `VerifierChallengeId` must each produce `External` with the declared family.
///   Each conversion must be injective within its id kind.
/// - Make `TryFrom<ComposedOpeningId>` the exact inverse of the opening id
///   conversion. Return the original composite in `Err` for any other variant,
///   other family, or index outside the conversion's image.
///   The verifier calls the external opening decoder only for `External` ids
///   with the member's declared family.
/// - Follow the alias contract of `ConcreteSumcheck::aliased_output_openings`
///   in `jolt-verifier`. The declaring relation must own each alias and reference
///   it in its output expression. Exactly one batch member may resolve the
///   canonical source id. That member must be distinct from the declaring
///   relation and must absorb the source. Both openings must bind the same
///   point slice. The composing verifier establishes these invariants when it
///   assembles the batch. First-match lookup does not check source uniqueness.
///
/// Jolt neither serializes composite ids nor absorbs them into the transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalId {
    /// The constant namespace of the external protocol family.
    pub family: &'static str,
    /// The identifier within the family and id kind.
    pub index: u64,
}

/// Identifies an opening in a batch that combines relations from multiple families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComposedOpeningId {
    Jolt(JoltOpeningId),
    FieldInline(FieldInlineOpeningId),
    /// An opening from a family that follows the [`ExternalId`] contract.
    External(ExternalId),
}

impl From<JoltOpeningId> for ComposedOpeningId {
    fn from(id: JoltOpeningId) -> Self {
        Self::Jolt(id)
    }
}

impl From<FieldInlineOpeningId> for ComposedOpeningId {
    fn from(id: FieldInlineOpeningId) -> Self {
        Self::FieldInline(id)
    }
}

/// Downcast from the composite [`ComposedOpeningId`] to one protocol family's
/// opening id: returns the original id on a family mismatch. The inverse
/// of the `From` embeddings above, letting family-typed resolvers (each batch
/// member's claim struct speaks its own id family) participate in one
/// composite-keyed lookup.
impl TryFrom<ComposedOpeningId> for JoltOpeningId {
    type Error = ComposedOpeningId;

    fn try_from(id: ComposedOpeningId) -> Result<Self, Self::Error> {
        match id {
            ComposedOpeningId::Jolt(id) => Ok(id),
            ComposedOpeningId::FieldInline(_) | ComposedOpeningId::External(_) => Err(id),
        }
    }
}

impl TryFrom<ComposedOpeningId> for FieldInlineOpeningId {
    type Error = ComposedOpeningId;

    fn try_from(id: ComposedOpeningId) -> Result<Self, Self::Error> {
        match id {
            ComposedOpeningId::FieldInline(id) => Ok(id),
            ComposedOpeningId::Jolt(_) | ComposedOpeningId::External(_) => Err(id),
        }
    }
}

/// Identifies a derived value in verifier diagnostics across relation families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerifierDerivedId {
    Jolt(JoltDerivedId),
    FieldInline(FieldInlineDerivedId),
    /// A derived value from a family that follows the [`ExternalId`] contract.
    External(ExternalId),
}

impl From<JoltDerivedId> for VerifierDerivedId {
    fn from(id: JoltDerivedId) -> Self {
        Self::Jolt(id)
    }
}

impl From<FieldInlineDerivedId> for VerifierDerivedId {
    fn from(id: FieldInlineDerivedId) -> Self {
        Self::FieldInline(id)
    }
}

/// Identifies a transcript challenge in verifier diagnostics across relation families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VerifierChallengeId {
    Jolt(JoltChallengeId),
    FieldInline(FieldInlineChallengeId),
    /// A challenge from a family that follows the [`ExternalId`] contract.
    External(ExternalId),
}

impl From<JoltChallengeId> for VerifierChallengeId {
    fn from(id: JoltChallengeId) -> Self {
        Self::Jolt(id)
    }
}

impl From<FieldInlineChallengeId> for VerifierChallengeId {
    fn from(id: FieldInlineChallengeId) -> Self {
        Self::FieldInline(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_opening_ids_reject_external_ids() {
        let external = ComposedOpeningId::External(ExternalId {
            family: "example",
            index: 0,
        });
        assert_eq!(JoltOpeningId::try_from(external), Err(external));
        assert_eq!(FieldInlineOpeningId::try_from(external), Err(external));
    }
}
