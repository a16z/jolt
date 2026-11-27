use crate::protocols::field_inline::FieldInlineOpeningId;
use crate::protocols::jolt::JoltOpeningId;

/// An id in a protocol family defined outside Jolt.
///
/// The family and the verifier composing it must uphold these soundness
/// requirements. The composite variants do not validate them at runtime.
///
/// - Use one constant `family` string, distinct from every other external family
///   in the same verifier.
/// - Make the `From` conversion into each composite enum injective within its id kind.
/// - Make `TryFrom<ComposedOpeningId>` the exact inverse of the opening id
///   conversion. Return the original composite in `Err` for any other variant,
///   other family, or index outside the conversion's image.
/// - Follow the alias contract of `ConcreteSumcheck::aliased_output_openings`
///   in `jolt-verifier`. The declaring relation must own each alias and reference
///   it in its output expression. Another batch member must absorb its canonical
///   source, and both openings must bind the same point slice.
///
/// The verifier's member resolvers trust these conversions and use the first
/// member that resolves an id. Violating the requirements can make alias
/// validation compare the wrong claims without an error. Jolt neither
/// serializes composite ids nor absorbs them into the transcript.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExternalId {
    /// The constant namespace of the external protocol family.
    pub family: &'static str,
    /// The identifier within the family and id kind.
    pub index: u64,
}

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
