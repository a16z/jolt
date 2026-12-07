//! The pad schedule: the public layout, the prover's committed pads and the
//! verifier's view of their commitment.

use std::fmt::{Error as FmtError, Formatter};
use std::marker::PhantomData;
use std::ops::Range;

use jolt_field::{CanonicalEncoding, Field};
use jolt_sumcheck::PadSlots;
use jolt_transcript::{Encoding, PrivateChannel, ProverTranscript, Transcript, VerifierTranscript};
use serde::de::{
    DeserializeSeed, Deserializer, Error as DeError, MapAccess, SeqAccess, Unexpected, Visitor,
};
use serde::{Deserialize, Serialize};

use super::{MaskedProver, MaskedReader, MaskedVerifier, PadPayload, ZkError};
use crate::secret::SecretVec;

/// The position of one pad (one base-field coordinate) in the schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PadIndex(pub usize);

/// Public pad layout, derived from the protocol's public shape by one function
/// that prover and verifier both call. The base messages take the slots
/// before [`auxiliary`](Self::auxiliary); the masked intermediate products
/// take the auxiliary range, which ends the schedule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PadLayout {
    pub num_pads: usize,
    pub auxiliary: Range<usize>,
    /// The pads of product operands, in first-use order, from the shape
    /// routine (`OperandShapeDomain`). A back end under
    /// `OperandRule::MaskedSlot` commits them separately; BlindFold ignores
    /// them.
    pub operand_pads: Vec<PadIndex>,
}

impl PadLayout {
    /// `base` message slots followed by `auxiliary` product slots.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if the total overflows `usize`.
    pub fn new(base: usize, auxiliary: usize) -> Result<Self, ZkError> {
        let num_pads = base.checked_add(auxiliary).ok_or(ZkError::InvalidLayout {
            reason: "pad count overflows usize",
        })?;
        Ok(Self {
            num_pads,
            auxiliary: base..num_pads,
            operand_pads: Vec::new(),
        })
    }

    /// This layout with `operand_pads` as its product operands.
    #[must_use]
    pub(crate) fn with_operand_pads(self, operand_pads: Vec<PadIndex>) -> Self {
        Self {
            operand_pads,
            ..self
        }
    }
}

/// A cursor over the schedule: the next unused pad.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Cursor {
    layout: PadLayout,
    next: usize,
}

impl Cursor {
    fn take(&mut self, len: usize) -> Result<PadSlots, ZkError> {
        let end = self
            .next
            .checked_add(len)
            .filter(|&end| end <= self.layout.num_pads)
            .ok_or(ZkError::PadsExhausted {
                requested: len,
                remaining: self.layout.num_pads - self.next,
            })?;
        let slots = PadSlots {
            start: self.next,
            len,
        };
        self.next = end;
        Ok(slots)
    }

    fn finish(&self) -> Result<(), ZkError> {
        if self.next == self.layout.num_pads {
            Ok(())
        } else {
            Err(ZkError::PadCountMismatch {
                scheduled: self.layout.num_pads,
                used: self.next,
            })
        }
    }
}

/// Ceiling on [`MaskedMessages::values`] when decoded through plain
/// [`Deserialize`]. Untrusted verifiers with a public schedule should decode
/// through [`MaskedMessagesBounds`] or [`MaskedMessages::deserialize_bounded`]
/// instead.
pub const MAX_MASKED_VALUES: usize = 1 << 24;

/// Ceiling on [`MaskedMessages::nonces`] when decoded through plain
/// [`Deserialize`]. Untrusted verifiers with a public schedule should decode
/// through [`MaskedMessagesBounds`] or [`MaskedMessages::deserialize_bounded`]
/// instead.
pub const MAX_MASKED_NONCES: usize = 1 << 16;

/// Cap on the initial reservation honored from an untrusted `SeqAccess::size_hint`.
const INITIAL_RESERVE_CAP: usize = 1024;

const MASKED_MESSAGES_FIELDS: &[&str] = &["values", "nonces"];

/// Every masked message of a proof, in transcript order: the masked values
/// m̂ = m + p of each private field message, and the proof-of-work nonces of
/// the masked sumcheck rounds. Both roles absorb each message where the clear
/// protocol absorbs its value, so a masked proof carries this tape in place of
/// the clear proof's round polynomials and output claims.
///
/// Plain [`Deserialize`] enforces [`MAX_MASKED_VALUES`] and
/// [`MAX_MASKED_NONCES`]. Verifiers with a public pad and round schedule
/// should decode through [`MaskedMessagesBounds`] or
/// [`deserialize_bounded`](Self::deserialize_bounded) to bound allocation to
/// that schedule before collecting elements.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(bound(serialize = "F: Serialize"))]
pub struct MaskedMessages<F> {
    /// The masked values, message after message.
    pub values: Vec<F>,
    /// The nonces of the masked rounds whose challenges need proof of work.
    pub nonces: Vec<u64>,
}

/// Schedule-derived length limits for bounded deserialization of
/// [`MaskedMessages`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskedMessagesBounds {
    pub max_values: usize,
    pub max_nonces: usize,
}

impl MaskedMessagesBounds {
    /// A [`DeserializeSeed`] that decodes [`MaskedMessages<F>`] within these
    /// bounds.
    pub const fn seed<F>(self) -> MaskedMessagesSeed<F> {
        MaskedMessagesSeed {
            bounds: self,
            _field: PhantomData,
        }
    }

    /// Decodes a [`MaskedMessages<F>`] from `deserializer` within these bounds.
    ///
    /// # Errors
    ///
    /// Propagates deserializer errors, or returns a custom error if either
    /// sequence exceeds its bound or cannot be allocated.
    pub fn deserialize<'de, F, D>(self, deserializer: D) -> Result<MaskedMessages<F>, D::Error>
    where
        F: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        self.seed().deserialize(deserializer)
    }
}

/// [`DeserializeSeed`] adapter for [`MaskedMessages<F>`] carrying
/// [`MaskedMessagesBounds`].
pub struct MaskedMessagesSeed<F> {
    bounds: MaskedMessagesBounds,
    _field: PhantomData<fn() -> F>,
}

impl<F> Clone for MaskedMessagesSeed<F> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<F> Copy for MaskedMessagesSeed<F> {}

impl<F> MaskedMessages<F> {
    /// Decodes a [`MaskedMessages`] enforcing `max_values` and `max_nonces`
    /// while reading the sequences, before materializing elements past either
    /// limit.
    ///
    /// # Errors
    ///
    /// Propagates deserializer errors, or returns a custom error if either
    /// sequence exceeds its bound or cannot be allocated.
    pub fn deserialize_bounded<'de, D>(
        deserializer: D,
        max_values: usize,
        max_nonces: usize,
    ) -> Result<Self, D::Error>
    where
        F: Deserialize<'de>,
        D: Deserializer<'de>,
    {
        MaskedMessagesBounds {
            max_values,
            max_nonces,
        }
        .deserialize(deserializer)
    }
}

impl<'de, F: Deserialize<'de>> Deserialize<'de> for MaskedMessages<F> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::deserialize_bounded(deserializer, MAX_MASKED_VALUES, MAX_MASKED_NONCES)
    }
}

enum MaskedMessagesField {
    Values,
    Nonces,
}

impl<'de> Deserialize<'de> for MaskedMessagesField {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FieldVisitor;

        impl Visitor<'_> for FieldVisitor {
            type Value = MaskedMessagesField;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> Result<(), FmtError> {
                formatter.write_str("`values` or `nonces`")
            }

            fn visit_u64<E: DeError>(self, value: u64) -> Result<Self::Value, E> {
                match value {
                    0 => Ok(MaskedMessagesField::Values),
                    1 => Ok(MaskedMessagesField::Nonces),
                    _ => Err(DeError::invalid_value(
                        Unexpected::Unsigned(value),
                        &"field index 0 <= i < 2",
                    )),
                }
            }

            fn visit_str<E: DeError>(self, value: &str) -> Result<Self::Value, E> {
                match value {
                    "values" => Ok(MaskedMessagesField::Values),
                    "nonces" => Ok(MaskedMessagesField::Nonces),
                    _ => Err(DeError::unknown_field(value, MASKED_MESSAGES_FIELDS)),
                }
            }

            fn visit_bytes<E: DeError>(self, value: &[u8]) -> Result<Self::Value, E> {
                match value {
                    b"values" => Ok(MaskedMessagesField::Values),
                    b"nonces" => Ok(MaskedMessagesField::Nonces),
                    _ => {
                        let value = String::from_utf8_lossy(value);
                        Err(DeError::unknown_field(&value, MASKED_MESSAGES_FIELDS))
                    }
                }
            }
        }

        deserializer.deserialize_identifier(FieldVisitor)
    }
}

struct BoundedVecSeed<T> {
    max: usize,
    name: &'static str,
    _item: PhantomData<fn() -> T>,
}

impl<T> BoundedVecSeed<T> {
    const fn new(max: usize, name: &'static str) -> Self {
        Self {
            max,
            name,
            _item: PhantomData,
        }
    }
}

impl<'de, T: Deserialize<'de>> DeserializeSeed<'de> for BoundedVecSeed<T> {
    type Value = Vec<T>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct BoundedVecVisitor<T> {
            max: usize,
            name: &'static str,
            _item: PhantomData<fn() -> T>,
        }

        struct RejectExcess {
            name: &'static str,
            max: usize,
        }

        impl<'de> DeserializeSeed<'de> for RejectExcess {
            type Value = ();

            fn deserialize<D: Deserializer<'de>>(self, _deserializer: D) -> Result<(), D::Error> {
                Err(DeError::custom(format_args!(
                    "{} length exceeds maximum {}",
                    self.name, self.max
                )))
            }
        }

        impl<'de, T: Deserialize<'de>> Visitor<'de> for BoundedVecVisitor<T> {
            type Value = Vec<T>;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> Result<(), FmtError> {
                write!(
                    formatter,
                    "a sequence of at most {} {}",
                    self.max, self.name
                )
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut values = Vec::new();
                if let Some(hint) = seq.size_hint() {
                    if hint > self.max {
                        return Err(DeError::custom(format_args!(
                            "{} length {hint} exceeds maximum {}",
                            self.name, self.max
                        )));
                    }
                    let initial = hint.min(INITIAL_RESERVE_CAP);
                    values.try_reserve_exact(initial).map_err(|_| {
                        DeError::custom(format_args!("cannot allocate {}", self.name))
                    })?;
                }
                loop {
                    if values.len() == self.max {
                        let _: Option<()> = seq.next_element_seed(RejectExcess {
                            name: self.name,
                            max: self.max,
                        })?;
                        break;
                    }
                    let Some(value) = seq.next_element::<T>()? else {
                        break;
                    };
                    if values.len() == values.capacity() {
                        let remaining = self.max - values.len();
                        let grow = values.capacity().max(1).min(remaining);
                        values.try_reserve_exact(grow).map_err(|_| {
                            DeError::custom(format_args!("cannot allocate {}", self.name))
                        })?;
                    }
                    values.push(value);
                }
                Ok(values)
            }
        }

        deserializer.deserialize_seq(BoundedVecVisitor {
            max: self.max,
            name: self.name,
            _item: PhantomData,
        })
    }
}

impl<'de, F: Deserialize<'de>> DeserializeSeed<'de> for MaskedMessagesSeed<F> {
    type Value = MaskedMessages<F>;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<Self::Value, D::Error> {
        struct MaskedMessagesVisitor<F> {
            bounds: MaskedMessagesBounds,
            _field: PhantomData<fn() -> F>,
        }

        impl<'de, F: Deserialize<'de>> Visitor<'de> for MaskedMessagesVisitor<F> {
            type Value = MaskedMessages<F>;

            fn expecting(&self, formatter: &mut Formatter<'_>) -> Result<(), FmtError> {
                formatter.write_str("struct MaskedMessages")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let values = seq
                    .next_element_seed(BoundedVecSeed::<F>::new(self.bounds.max_values, "values"))?
                    .ok_or_else(|| DeError::invalid_length(0, &self))?;
                let nonces = seq
                    .next_element_seed(BoundedVecSeed::<u64>::new(
                        self.bounds.max_nonces,
                        "nonces",
                    ))?
                    .ok_or_else(|| DeError::invalid_length(1, &self))?;
                Ok(MaskedMessages { values, nonces })
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut values = None;
                let mut nonces = None;
                while let Some(key) = map.next_key::<MaskedMessagesField>()? {
                    match key {
                        MaskedMessagesField::Values => {
                            if values.is_some() {
                                return Err(DeError::duplicate_field("values"));
                            }
                            values = Some(map.next_value_seed(BoundedVecSeed::<F>::new(
                                self.bounds.max_values,
                                "values",
                            ))?);
                        }
                        MaskedMessagesField::Nonces => {
                            if nonces.is_some() {
                                return Err(DeError::duplicate_field("nonces"));
                            }
                            nonces = Some(map.next_value_seed(BoundedVecSeed::<u64>::new(
                                self.bounds.max_nonces,
                                "nonces",
                            ))?);
                        }
                    }
                }
                let values = values.ok_or_else(|| DeError::missing_field("values"))?;
                let nonces = nonces.ok_or_else(|| DeError::missing_field("nonces"))?;
                Ok(MaskedMessages { values, nonces })
            }
        }

        deserializer.deserialize_struct(
            "MaskedMessages",
            MASKED_MESSAGES_FIELDS,
            MaskedMessagesVisitor {
                bounds: self.bounds,
                _field: PhantomData,
            },
        )
    }
}

/// Pads committed before the first challenge, with the back end's opening
/// data `O`. A back end builds one with [`commit`](Self::commit) (which
/// absorbs a public commitment) or [`commit_payload`](Self::commit_payload)
/// (which sends a [`PadPayload`] as one prover message). Both absorb the
/// commitment once themselves, so masking cannot run before the commitment is
/// in the transcript. The pads are zeroed when it is dropped; `O` wipes its
/// own secrets.
pub struct CommittedPads<F, O> {
    pads: SecretVec<F>,
    cursor: Cursor,
    opening: O,
}

impl<F: Field, O> CommittedPads<F, O> {
    /// The pads of `layout` under `commitment`: absorbs `commitment`, the
    /// one absorb [`CommittedPadsView::receive`] mirrors, and returns the
    /// pads ready to mask. A back end's
    /// `ZkBackendProver::commit_pads` calls it before
    /// the first challenge.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `pads` does not fill `layout`; nothing
    /// is absorbed then.
    pub fn commit<C: Encoding + ?Sized, T: Transcript>(
        layout: PadLayout,
        pads: Vec<F>,
        opening: O,
        commitment: &C,
        transcript: &mut T,
    ) -> Result<Self, ZkError> {
        let pads = Self::new(layout, pads, opening)?;
        transcript.append(commitment);
        Ok(pads)
    }

    /// `pads` under `layout`, with nothing absorbed. The pads are wiped on
    /// every path, the length mismatch included.
    pub(crate) fn new(layout: PadLayout, pads: Vec<F>, opening: O) -> Result<Self, ZkError> {
        let pads = SecretVec::from(pads);
        if pads.len() != layout.num_pads {
            return Err(ZkError::InvalidLayout {
                reason: "pad vector length differs from the layout",
            });
        }
        Ok(Self::from_secret(layout, pads, opening))
    }

    fn from_secret(layout: PadLayout, pads: SecretVec<F>, opening: O) -> Self {
        Self {
            pads,
            cursor: Cursor { layout, next: 0 },
            opening,
        }
    }

    pub fn layout(&self) -> &PadLayout {
        &self.cursor.layout
    }

    pub fn pads(&self) -> &[F] {
        &self.pads
    }

    pub fn opening(&self) -> &O {
        &self.opening
    }

    /// `values` masked by the next `values.len()` pads, m̂ = m + p, and their
    /// slots. The caller sends the masked values in its own encoding.
    ///
    /// # Errors
    ///
    /// [`ZkError::PadsExhausted`] past the end of the schedule.
    pub fn mask(&mut self, values: &[F]) -> Result<(PadSlots, Vec<F>), ZkError> {
        let slots = self.cursor.take(values.len())?;
        let pads =
            self.pads
                .get(slots.start..slots.start + slots.len)
                .ok_or(ZkError::InvalidLayout {
                    reason: "pad slots outside the pad vector",
                })?;
        Ok((
            slots,
            values.iter().zip(pads).map(|(m, p)| *m + *p).collect(),
        ))
    }

    /// Masks `values`, absorbs the masked values where the clear protocol
    /// absorbs `values` (one [`PrivateChannel::append_private`] message),
    /// and appends them to the proof's masked tape.
    ///
    /// # Errors
    ///
    /// As [`mask`](Self::mask).
    pub fn send<T: PrivateChannel + ?Sized>(
        &mut self,
        values: &[F],
        tape: &mut MaskedMessages<F>,
        transcript: &mut T,
    ) -> Result<PadSlots, ZkError>
    where
        F: Encoding,
    {
        let (slots, masked) = self.mask(values)?;
        transcript.append_private(&masked);
        tape.values.extend_from_slice(&masked);
        Ok(slots)
    }

    /// The prover's masked channel over `transcript`, writing `tape`.
    pub fn channel<'a, T>(
        &'a mut self,
        tape: &'a mut MaskedMessages<F>,
        transcript: &'a mut T,
    ) -> MaskedProver<'a, F, O, T> {
        MaskedProver::new(self, tape, transcript)
    }

    /// The decoded value m̂ − p of a masked value at `pad`.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `pad` is outside the schedule.
    pub fn decode(&self, masked: F, pad: PadIndex) -> Result<F, ZkError> {
        self.pads
            .get(pad.0)
            .map(|p| masked - *p)
            .ok_or(ZkError::InvalidLayout {
                reason: "pad index outside the schedule",
            })
    }

    /// Checks that every scheduled pad was used.
    ///
    /// # Errors
    ///
    /// [`ZkError::PadCountMismatch`] otherwise.
    pub fn finish(&self) -> Result<(), ZkError> {
        self.cursor.finish()
    }
}

impl<F: Field + CanonicalEncoding, O> CommittedPads<F, O> {
    /// The pads of `layout`, committed by `commit` and sent as one prover
    /// message, the single absorb [`CommittedPadsView::receive_payload`]
    /// mirrors. `commit` sees the pads only, never the transcript.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `pads` does not fill `layout`, before
    /// `commit` runs, or the error `commit` returns. On every error the
    /// transcript is untouched and the pads are wiped.
    pub fn commit_payload<T: ProverTranscript + ?Sized>(
        layout: PadLayout,
        pads: Vec<F>,
        transcript: &mut T,
        commit: impl FnOnce(&[F]) -> Result<(PadPayload<F>, O), ZkError>,
    ) -> Result<(Self, PadPayload<F>), ZkError> {
        let pads = SecretVec::from(pads);
        if pads.len() != layout.num_pads {
            return Err(ZkError::InvalidLayout {
                reason: "pad vector length differs from the layout",
            });
        }
        let (payload, opening) = commit(&pads)?;
        transcript.send_values(&payload.payload);
        Ok((Self::from_secret(layout, pads, opening), payload))
    }
}

impl<F: Field> CommittedPads<F, ()> {
    /// `pads` under `layout` with no commitment, for tests of protocols
    /// written over the masked channel (Akita's masked levels). It hides
    /// nothing a verifier could check, and no back end opens it.
    ///
    /// # Errors
    ///
    /// [`ZkError::InvalidLayout`] if `pads` does not fill `layout`.
    #[cfg(feature = "test-support")]
    pub fn uncommitted(layout: PadLayout, pads: Vec<F>) -> Result<Self, ZkError> {
        Self::new(layout, pads, ())
    }
}

/// The verifier's view of the pad commitment `C`: the commitment and a
/// cursor, no opening data. A back end builds one with
/// [`receive`](Self::receive) (which absorbs a public commitment) or
/// [`receive_payload`](CommittedPadsView::receive_payload) (which reads a
/// [`PadPayload`] from the NARG string and absorbs it once). Both absorb the
/// commitment the view holds.
pub struct CommittedPadsView<C> {
    commitment: C,
    cursor: Cursor,
}

impl<C> CommittedPadsView<C> {
    /// The view of `commitment` under `layout`: absorbs `commitment` where
    /// [`CommittedPads::commit`] absorbed it. A back end's
    /// [`receive_pad_commitment`](super::ZkBackend::receive_pad_commitment)
    /// checks the commitment's shape against `layout`, then calls it.
    pub fn receive<T: Transcript>(layout: PadLayout, commitment: C, transcript: &mut T) -> Self
    where
        C: Encoding,
    {
        transcript.append(&commitment);
        Self::new(layout, commitment)
    }

    /// The view of `commitment` under `layout`, with nothing absorbed.
    pub(crate) fn new(layout: PadLayout, commitment: C) -> Self {
        Self {
            commitment,
            cursor: Cursor { layout, next: 0 },
        }
    }

    pub fn layout(&self) -> &PadLayout {
        &self.cursor.layout
    }

    pub fn commitment(&self) -> &C {
        &self.commitment
    }

    /// The slots of the next masked message of `len` base coordinates.
    ///
    /// # Errors
    ///
    /// [`ZkError::PadsExhausted`] past the end of the schedule.
    pub fn take(&mut self, len: usize) -> Result<PadSlots, ZkError> {
        self.cursor.take(len)
    }

    /// The slots of the next masked message of `len` values of an extension
    /// of degree `degree`.
    ///
    /// # Errors
    ///
    /// As [`take`](Self::take), and [`ZkError::InvalidLayout`] if the pad
    /// count overflows.
    pub fn take_ext(&mut self, len: usize, degree: usize) -> Result<PadSlots, ZkError> {
        let len = len.checked_mul(degree).ok_or(ZkError::InvalidLayout {
            reason: "extension pad count overflows usize",
        })?;
        self.cursor.take(len)
    }

    /// The verifier's masked channel over `transcript`, reading `tape`.
    pub fn channel<'a, 'm, F, T>(
        &'a mut self,
        tape: &'a mut MaskedReader<'m, F>,
        transcript: &'a mut T,
    ) -> MaskedVerifier<'a, 'm, F, C, T> {
        MaskedVerifier::new(self, tape, transcript)
    }

    /// Checks that every scheduled pad was used.
    ///
    /// # Errors
    ///
    /// [`ZkError::PadCountMismatch`] otherwise.
    pub fn finish(&self) -> Result<(), ZkError> {
        self.cursor.finish()
    }

    /// The number of pads the masked messages read so far took.
    pub fn used(&self) -> usize {
        self.cursor.next
    }
}

impl<F: Field + CanonicalEncoding> CommittedPadsView<PadPayload<F>> {
    /// The view of a pad payload of `len` elements read and absorbed once
    /// where [`CommittedPads::commit_payload`] sent it. `len` comes from the
    /// back end's shape.
    ///
    /// # Errors
    ///
    /// [`ZkError::TranscriptRejected`] on a truncated or non-canonical
    /// payload, or a poisoned transcript; the transcript is poisoned then.
    pub fn receive_payload<T: VerifierTranscript>(
        layout: PadLayout,
        len: usize,
        transcript: &mut T,
    ) -> Result<Self, ZkError> {
        let payload = transcript.receive_values(len)?;
        Ok(Self::new(layout, PadPayload { payload }))
    }
}

impl CommittedPadsView<()> {
    /// A view of an unbounded schedule with no commitment, for deriving a
    /// layout: running the masked verifier over it counts the pads its
    /// messages take ([`used`](Self::used)). It opens nothing, and no back end
    /// accepts it.
    pub fn counting() -> Self {
        Self::new(
            PadLayout {
                num_pads: usize::MAX,
                auxiliary: usize::MAX..usize::MAX,
                operand_pads: Vec::new(),
            },
            (),
        )
    }
}
