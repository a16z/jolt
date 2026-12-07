//! The verifier-side masked group opening seam between a zero-knowledge
//! proof's masked stages and an external masked PCS backend (such as Akita).
//!
//! This module is ring-free and ungated so verifier crates can name the
//! opening seam without depending on any external PCS or prover crate.

use jolt_field::Field;
use jolt_transcript::{word_padding, Encoding, VerifierState};
use spongefish::DuplexSpongeInit;

use super::{
    AffineRow, CommittedPadsView, FinishedMaskedSession, OperandShapeDomain, PadLayout,
    ResidualRelation, ZkError,
};

/// What the verifier holds of the pad commitment: the compressed payload
/// sent at the pad commitment's transcript position.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadPayload<F> {
    pub payload: Vec<F>,
}

/// The element count as a `u64` word, then the elements' encodings,
/// zero-padded to the next word. The count delimits the message, so the
/// absorb does not rely on a length fixed elsewhere.
impl<F: Encoding> Encoding for PadPayload<F> {
    fn encode(&self) -> impl AsRef<[u8]> {
        let mut bytes = (self.payload.len() as u64).to_le_bytes().to_vec();
        for value in &self.payload {
            bytes.extend_from_slice(value.encode().as_ref());
        }
        bytes.resize(bytes.len() + word_padding(bytes.len()), 0);
        bytes
    }
}

/// One committed group's claims as a masked opening states them: the
/// commitment, the opening point (in the caller's order), and one affine form
/// over the pads per member, in the group's member order. The forms are rows
/// over pad slots, so a masked opening runs only after the pad commitment and
/// the masked messages underlying every slot its claims reference have been
/// absorbed into the transcript at their protocol positions (while the secret
/// pads remain private).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaskedGroupClaim<F, C> {
    pub commitment: C,
    pub point: Vec<F>,
    pub evaluations: Vec<AffineRow<F>>,
}

/// The committed coefficients of a precommitted dense group, which fix the
/// producer contract its one-shot fold digits are sized for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DenseSource {
    /// Coefficients of centered magnitude at most `u64::MAX` (advice words,
    /// committed programs, the signed RV64 increments `FusedInc`).
    Bounded,
    /// Arbitrary field elements (field-register increments).
    FullField,
}

/// One precommitted group a masked opening folds beside its final group:
/// a single dense polynomial in `num_vars` variables.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrecommittedShape {
    pub num_vars: usize,
    pub source: DenseSource,
}

/// The groups one masked opening opens, as the statement fixes them: the
/// precommitted groups in canonical order, then the final group of
/// `num_polys` polynomials in `num_vars` variables.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaskedOpeningShape {
    pub precommitted: Vec<PrecommittedShape>,
    pub num_vars: usize,
    pub num_polys: usize,
}

/// The verifier side of a masked group opening.
///
/// External masked PCS backends (such as Akita) run inside the proof's NARG
/// string, so every transcript argument is the concrete spongefish verifier
/// state of [`Self::Sponge`].
pub trait MaskedGroupOpening<F: Field> {
    type Sponge: DuplexSpongeInit<U = u8>;
    type Setup;
    type GroupCommitment;
    /// The public setup of one opening shape, derived from the verifier
    /// setup and the statement's group shape.
    type Shape;
    /// What the verifier holds after the masked levels: the checks they
    /// state and the residual claim at the cut.
    type Prefix;

    /// Derives the setup of the opening of `groups`. The verifier derives
    /// `groups` from the statement and checks the commitments' metadata
    /// against them first: a commitment header is prover-controlled.
    ///
    /// # Errors
    ///
    /// [`ZkError`] if the setup has no masked opening of that shape.
    fn shape(setup: &Self::Setup, groups: &MaskedOpeningShape) -> Result<Self::Shape, ZkError>;

    /// Reads the pad commitment of `layout`, at its transcript position
    /// before the first challenge.
    ///
    /// # Errors
    ///
    /// [`ZkError`] on a malformed commitment.
    fn receive_pads(
        shape: &Self::Shape,
        layout: PadLayout,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<CommittedPadsView<PadPayload<F>>, ZkError>;

    /// Replays the masked levels of the opening of `groups` on `pads`. The
    /// groups are in the shape's order: precommitted, then final.
    ///
    /// Both the pad commitment and the masked messages underlying the affine
    /// forms in `groups` must already have been absorbed into `transcript` at
    /// their protocol positions before calling `verify_masked`.
    ///
    /// # Errors
    ///
    /// [`ZkError`] if a masked level rejects.
    fn verify_masked<P>(
        shape: &Self::Shape,
        groups: Vec<MaskedGroupClaim<F, Self::GroupCommitment>>,
        pads: &mut CommittedPadsView<P>,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<Self::Prefix, ZkError>;

    /// The pad-layout replay of [`Self::verify_masked`], over a counting
    /// view: it counts the masked messages' pads while reading from a finite
    /// zero-filled `transcript` buffer, then creates an [`OperandShapeDomain`]
    /// starting at `view.used()`, allocates the masked levels' auxiliary slots
    /// and records their product operands, and returns the populated domain.
    ///
    /// Unlike [`Self::verify_masked`], this method skips proof-dependent checks
    /// and returns only [`OperandShapeDomain`] rather than [`Self::Prefix`], so
    /// generic callers cannot pass a counting replay to
    /// [`Self::append_prefix_rows`] or [`Self::verify_tail`] (and concrete
    /// backends must choose a distinct verified-prefix type rather than
    /// aliasing `Prefix = OperandShapeDomain`). Callers can read
    /// [`OperandShapeDomain::auxiliary_count`] before extending the domain with
    /// Jolt's trailing slots to record the split passed to
    /// [`Self::append_prefix_rows`]. It still runs the opening's public
    /// structural and affine checks, so malformed inputs or mismatched public
    /// coefficients are rejected rather than ignored.
    ///
    /// # Errors
    ///
    /// [`ZkError::TranscriptRejected`] when `transcript` runs out of zero
    /// bytes or when a public structural check rejects. A short read can leave
    /// `transcript` poisoned and `view` partly advanced, so callers retrying
    /// with a larger zero-filled buffer must construct a fresh transcript,
    /// restore `view` to the original pad offset, and cap the growth so
    /// deterministic rejections terminate. [`ZkError::InvalidRelation`] if a
    /// product's left factor ([`ProductPair::x`](super::ProductPair::x)) is not
    /// a single masked slot under [`OperandRule::MaskedSlot`](super::OperandRule::MaskedSlot),
    /// [`ZkError::PadsExhausted`] if auxiliary-slot allocation overflows
    /// `usize`, or any other [`ZkError`] if the replay cannot run the shape.
    fn count_masked(
        shape: &Self::Shape,
        groups: Vec<MaskedGroupClaim<F, Self::GroupCommitment>>,
        view: &mut CommittedPadsView<()>,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<OperandShapeDomain, ZkError>;

    /// Appends the masked levels' rows over `masked_auxiliary`, their leading
    /// subrange of the auxiliary block (in a mixed opening Jolt owns the
    /// suffix), and the cut row. `prefix` comes from [`Self::verify_masked`] on
    /// this proof's transcript.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `masked_auxiliary` extends past the
    /// layout's auxiliary range, [`ZkError::InvalidRelation`] if a row violates
    /// the relation's operand or slot invariants, or [`ZkError::PadsExhausted`]
    /// / [`ZkError::PadCountMismatch`] if `masked_auxiliary` does not match
    /// the prefix's exact auxiliary-slot count.
    fn append_prefix_rows(
        prefix: &Self::Prefix,
        masked_auxiliary: &[F],
        relation: &mut ResidualRelation<F>,
    ) -> Result<(), ZkError>;

    /// Verifies the Σ-protocol and the response proof of `relation` over the
    /// finished masked session's committed pads and the prefix's residual
    /// claim. `prefix` comes from [`Self::verify_masked`] on that same proof's
    /// transcript.
    ///
    /// Requiring [`FinishedMaskedSession`] guarantees that
    /// [`MaskedSession::finish`](super::MaskedSession::finish) verified pad
    /// and reader exhaustion on the supplied reader; the verifier must build
    /// and finish that session over **this proof's tape**
    /// ([`MaskedReader::new`](super::MaskedReader::new), not a counting
    /// [`MaskedReader::zeros`](super::MaskedReader::zeros) tape). The caller
    /// still assembles all prefix, cut, and Jolt rows in `relation`, and
    /// implementations must reject a layout mismatch between `relation.layout`
    /// and `session.pads().layout()` with [`ZkError::InvalidLayout`].
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `relation.layout` differs from
    /// `session.pads().layout()`, or another [`ZkError`] if either the
    /// Σ-protocol or the response proof rejects.
    fn verify_tail(
        shape: &Self::Shape,
        prefix: &Self::Prefix,
        relation: &ResidualRelation<F>,
        session: &FinishedMaskedSession<PadPayload<F>>,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<(), ZkError>;
}
