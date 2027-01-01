//! Verifier state a trusted host prepares for one schedule row.
//!
//! An ordinary [`AkitaVerifierSetup`] carries shapes and JSON catalogs and
//! re-derives the backend key from the setup seed on first use. A verifier
//! running as a zkVM guest cannot afford that: seed expansion, catalog
//! parsing, and the terminal matrix NTT would dominate its cycles. A
//! [`PreparedVerifier`] carries their results for the single row a proof
//! selected.
//!
//! The payloads are trusted setup data, not proof data. The backend key is
//! taken as seed-derived without re-deriving it, and an attached terminal NTT
//! cache's residues are used without a range pass. The catalog view repeats
//! the catalog's semantic audit and reproduces the complete catalog digest a
//! standalone session binds; an embedded opening binds only the selected row,
//! through Akita's instance descriptor. Callers must bind the payload bytes to
//! the verifier program identity, for example by embedding them in the guest
//! image.

use std::sync::Arc;

use akita_params::{OpeningScheduleSelection, ScheduleRowDigest};
use akita_serialization::{AkitaDeserialize, AkitaSerialize, Compress, TrustedBytes, Validate};
use akita_types::AkitaExpandedSetup;
use akita_verifier::{build_riscv64_terminal_ntt_cache, TrustedTerminalCache};
use jolt_openings::OpeningsError;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_bytes::Bytes;

use crate::byte_string;
use crate::one_hot_family::with_one_hot_family;
use crate::AkitaBatchProof;

use crate::adapters::{
    invalid_setup, AkitaBackendFlavor, AkitaBackendVerifierSetup, AkitaField, AkitaVerifierSetup,
    SCHEDULE_SELECTION_BYTES,
};

/// One payload's bytes.
///
/// A host owns the bytes it prepared. For transport it may detach them into an
/// out-of-line body ([`AkitaVerifierSetup::detach_prepared_payloads`]); a
/// guest then attaches that body in place for the program's lifetime
/// ([`AkitaVerifierSetup::attach_prepared_payloads`]), so multi-megabyte
/// payloads are never copied out of the setup record.
///
/// Serialized as an optional [`byte_string`], absent when detached.
///
/// The backend key and terminal cache are used unchecked, so they are taken
/// only from payloads this process prepared or a guest attached. Inline copies
/// decoded with a setup record are refused there: anyone who can edit a setup
/// file could otherwise substitute a key matrix that is not seed-derived. They
/// can still be detached for a guest whose image or statement binds the
/// bodies. Catalog payloads are audited on load, so any copy serves.
#[derive(Clone, Debug)]
pub enum PreparedBytes {
    Owned(Vec<u8>),
    Decoded(Vec<u8>),
    Detached,
    Attached(TrustedBytes),
}

/// Equal payloads compare equal whatever their provenance, so a setup equals
/// its own serde round trip (which decodes `Owned` payloads as `Decoded`).
impl PartialEq for PreparedBytes {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Detached, Self::Detached) => true,
            (Self::Detached, _) | (_, Self::Detached) => false,
            _ => self.bytes().ok() == other.bytes().ok(),
        }
    }
}

impl Eq for PreparedBytes {}

impl PreparedBytes {
    /// The payload bytes, or an error for a body that was never attached.
    pub(crate) fn bytes(&self) -> Result<&[u8], OpeningsError> {
        match self {
            Self::Owned(bytes) | Self::Decoded(bytes) => Ok(bytes),
            Self::Attached(bytes) => Ok(bytes.bytes()),
            Self::Detached => Err(invalid_setup(
                "prepared payload was detached and not attached",
            )),
        }
    }

    /// The bytes of a payload used without checks: refuses an inline copy
    /// decoded from a setup record.
    fn trusted_bytes(&self) -> Result<&[u8], OpeningsError> {
        match self {
            Self::Decoded(_) => Err(invalid_setup(
                "an unchecked prepared payload decoded from a setup record is not used; \
                 detach it and attach the body",
            )),
            Self::Owned(_) | Self::Detached | Self::Attached(_) => self.bytes(),
        }
    }

    /// Move the bytes into a detached body.
    ///
    /// A body is self-aligning: its first byte is a skew `s` in `1..=8` and the
    /// payload starts at offset `s`, chosen so that, with the body on an
    /// 8-byte address, payload offset `aligned_offset` is 8-byte aligned.
    pub(crate) fn detach(&mut self, aligned_offset: usize) -> Result<Vec<u8>, OpeningsError> {
        let skew = 8 - aligned_offset % 8;
        let payload = self.bytes()?;
        let mut body = Vec::with_capacity(skew + payload.len());
        body.push(u8::try_from(skew).map_err(invalid_setup)?);
        body.resize(skew, 0);
        body.extend_from_slice(payload);
        *self = Self::Detached;
        Ok(body)
    }

    pub(crate) fn attach(body: TrustedBytes) -> Result<Self, OpeningsError> {
        Self::payload(body).map(Self::Attached)
    }

    /// The payload of a body framed by [`Self::detach`].
    pub(crate) fn payload(body: TrustedBytes) -> Result<TrustedBytes, OpeningsError> {
        let skew = Self::payload_offset(body.bytes())?;
        body.skip(skew)
            .ok_or_else(|| invalid_setup("truncated prepared payload body"))
    }

    pub(crate) fn payload_offset(body: &[u8]) -> Result<usize, OpeningsError> {
        let skew = usize::from(
            *body
                .first()
                .ok_or_else(|| invalid_setup("empty prepared payload body"))?,
        );
        if !(1..=8).contains(&skew) {
            return Err(invalid_setup("malformed prepared payload body skew"));
        }
        Ok(skew)
    }
}

impl From<Vec<u8>> for PreparedBytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Owned(bytes)
    }
}

impl Serialize for PreparedBytes {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Owned(bytes) | Self::Decoded(bytes) => {
                Some(Bytes::new(bytes)).serialize(serializer)
            }
            Self::Attached(bytes) => Some(Bytes::new(bytes.bytes())).serialize(serializer),
            Self::Detached => None::<&Bytes>.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for PreparedBytes {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(byte_string::deserialize_option(deserializer)?.map_or(Self::Detached, Self::Decoded))
    }
}

/// Backend verifier state for the schedule row `row_digest` of one flavor.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PreparedVerifier {
    pub(crate) flavor: AkitaBackendFlavor,
    pub(crate) row_digest: [u8; SCHEDULE_SELECTION_BYTES],
    /// The backend verifier key (public matrix and prefix registry),
    /// serialized uncompressed.
    pub(crate) key: PreparedBytes,
    /// A catalog verifier view carrying only `row_digest`'s parameters.
    pub(crate) catalog: PreparedBytes,
    /// The scalar Q128 terminal matrix artifact for `row_digest`.
    pub(crate) terminal_ntt: PreparedBytes,
}

impl PreparedVerifier {
    pub(crate) fn selection(&self) -> OpeningScheduleSelection {
        OpeningScheduleSelection {
            row_digest: ScheduleRowDigest::from_bytes(self.row_digest),
        }
    }

    /// The backend key: viewed in place when attached, else decoded without
    /// re-deriving the matrix from the seed.
    pub(crate) fn backend_key(&self) -> Result<AkitaBackendVerifierSetup, OpeningsError> {
        match &self.key {
            PreparedBytes::Attached(bytes) => {
                AkitaBackendVerifierSetup::borrow_trusted(*bytes).map_err(invalid_setup)
            }
            key @ (PreparedBytes::Owned(_)
            | PreparedBytes::Decoded(_)
            | PreparedBytes::Detached) => AkitaBackendVerifierSetup::deserialize_with_mode(
                key.trusted_bytes()?,
                Compress::No,
                Validate::No,
                &(),
            )
            .map_err(invalid_setup),
        }
    }

    pub(crate) fn terminal_cache(&self) -> Result<TrustedTerminalCache<'_>, OpeningsError> {
        Ok(match &self.terminal_ntt {
            PreparedBytes::Attached(bytes) => TrustedTerminalCache::View(bytes.bytes()),
            artifact @ (PreparedBytes::Owned(_)
            | PreparedBytes::Decoded(_)
            | PreparedBytes::Detached) => TrustedTerminalCache::Decode(artifact.trusted_bytes()?),
        })
    }
}

impl AkitaVerifierSetup {
    /// Prepare the backend verifier for the schedule row a proof selected
    /// ([`crate::AkitaBatchProof::schedule_row_digest`]) and carry it in the
    /// setup: the expanded key, a catalog view of that row, and its terminal
    /// matrix NTT. The setup then verifies only proofs for that row of its
    /// flavor.
    ///
    /// # Errors
    ///
    /// Returns an error when no catalog of this setup contains the row, or
    /// building or encoding a payload fails.
    pub fn prepare_verifier(
        &mut self,
        row_digest: [u8; SCHEDULE_SELECTION_BYTES],
    ) -> Result<(), OpeningsError> {
        let selection = OpeningScheduleSelection {
            row_digest: ScheduleRowDigest::from_bytes(row_digest),
        };
        let mut found = None;
        for flavor in [AkitaBackendFlavor::Dense, AkitaBackendFlavor::OneHot] {
            let Some(catalog) = self.schedule_catalog(flavor)? else {
                continue;
            };
            if let Ok(row) = catalog.resolve_selection(selection) {
                let view = catalog
                    .to_verifier_view(&[selection])
                    .map_err(invalid_setup)?;
                found = Some((flavor, row.schedule().clone(), view));
                break;
            }
        }
        let (flavor, schedule, catalog) =
            found.ok_or_else(|| invalid_setup("no catalog of this setup contains the row"))?;
        let key = match flavor {
            AkitaBackendFlavor::Dense => self.dense_verifier()?.setup().clone(),
            AkitaBackendFlavor::OneHot => {
                with_one_hot_family!(verifier self.one_hot_verifier()?, |verifier| {
                    verifier.setup().clone()
                })
            }
        };
        let terminal_ntt = build_riscv64_terminal_ntt_cache(&key, &schedule, selection.row_digest)
            .map_err(invalid_setup)?;
        let mut key_bytes = Vec::with_capacity(key.serialized_size(Compress::No));
        key.serialize_with_mode(&mut key_bytes, Compress::No)
            .map_err(invalid_setup)?;
        self.prepared = Some(PreparedVerifier {
            flavor,
            row_digest,
            key: PreparedBytes::Owned(key_bytes),
            catalog: PreparedBytes::Owned(catalog),
            terminal_ntt: PreparedBytes::Owned(terminal_ntt),
        });
        self.backend_cache = Default::default();
        Ok(())
    }

    /// Move every payload out of the setup into out-of-line bodies, in the
    /// order [`Self::attach_prepared_payloads`] expects them back: the schedule
    /// artifacts, then the prepared key, catalog view, and terminal NTT cache.
    ///
    /// # Errors
    ///
    /// Returns an error when a payload is already detached or the key header
    /// cannot be parsed.
    pub fn detach_prepared_payloads(&mut self) -> Result<Vec<Vec<u8>>, OpeningsError> {
        // Check every payload before moving any, so an error leaves the setup
        // as it was.
        for slot in Arc::make_mut(&mut self.schedule_artifacts).slots() {
            let _ = slot.bytes()?;
        }
        // Aligning the key's coefficients lets the guest view them in place.
        let key_offset = match &self.prepared {
            Some(prepared) => {
                let _ = prepared.catalog.bytes()?;
                let _ = prepared.terminal_ntt.bytes()?;
                Some(
                    AkitaExpandedSetup::<AkitaField>::coefficient_offset(prepared.key.bytes()?)
                        .map_err(invalid_setup)?,
                )
            }
            None => None,
        };
        let mut bodies = Vec::new();
        for slot in Arc::make_mut(&mut self.schedule_artifacts).slots() {
            bodies.push(slot.detach(0)?);
        }
        if let (Some(prepared), Some(offset)) = (&mut self.prepared, key_offset) {
            bodies.push(prepared.key.detach(offset)?);
            bodies.push(prepared.catalog.detach(0)?);
            bodies.push(prepared.terminal_ntt.detach(0)?);
        }
        Ok(bodies)
    }

    /// Attach detached payload bodies in place for the program's lifetime.
    ///
    /// Each body is a [`TrustedBytes`] token: its creator vouched that it is
    /// a body [`Self::detach_prepared_payloads`] returned on a host that
    /// prepared this setup, since the backend key is viewed in place as
    /// canonical field words without a range check.
    ///
    /// # Errors
    ///
    /// Returns an error when the body count does not match the detached
    /// payloads or a body is malformed.
    pub fn attach_prepared_payloads(
        &mut self,
        bodies: &[TrustedBytes],
    ) -> Result<(), OpeningsError> {
        let mut bodies = bodies.iter();
        let slots = Arc::make_mut(&mut self.schedule_artifacts)
            .slots()
            .into_iter()
            .chain(self.prepared.iter_mut().flat_map(|prepared| {
                [
                    &mut prepared.key,
                    &mut prepared.catalog,
                    &mut prepared.terminal_ntt,
                ]
            }));
        for slot in slots.filter(|slot| matches!(slot, PreparedBytes::Detached)) {
            let body = bodies.next().ok_or_else(|| {
                invalid_setup("fewer prepared payload bodies than detached slots")
            })?;
            *slot = PreparedBytes::attach(*body)?;
        }
        if bodies.next().is_some() {
            return Err(invalid_setup(
                "more prepared payload bodies than detached slots",
            ));
        }
        self.backend_cache = Default::default();
        Ok(())
    }
}

impl AkitaVerifierSetup {
    /// Export the seed-derived key and selected row's terminal transform for
    /// embedding in a recursion guest. The key body must start on a 16-byte
    /// boundary; its leading skew aligns the in-place matrix coefficients.
    pub fn prepare_recursion_material(
        &self,
        proof: &AkitaBatchProof,
    ) -> Result<(Vec<u8>, Vec<u8>), OpeningsError> {
        let selection = proof.selection();
        let verifier = self.one_hot_verifier()?;
        let (key, terminal) = with_one_hot_family!(verifier verifier, |verifier| {
            let key = verifier.setup();
            let row = verifier.schedules().resolve_selection(selection).map_err(invalid_setup)?;
            let terminal = build_riscv64_terminal_ntt_cache(key, row.schedule(), selection.row_digest).map_err(invalid_setup)?;
            let mut bytes = Vec::with_capacity(key.serialized_size(Compress::No));
            key.serialize_with_mode(&mut bytes, Compress::No).map_err(invalid_setup)?;
            Ok::<_, OpeningsError>((bytes, terminal))
        })?;
        let offset =
            AkitaExpandedSetup::<AkitaField>::coefficient_offset(&key).map_err(invalid_setup)?;
        let skew = 16 - offset % 16;
        let mut body = vec![0; skew];
        *body
            .first_mut()
            .ok_or_else(|| invalid_setup("empty key padding"))? =
            u8::try_from(skew).map_err(invalid_setup)?;
        body.extend_from_slice(&key);
        Ok((body, terminal))
    }

    /// Install material exported by `prepare_recursion_material`, fixed by the
    /// verifier program identity. `TrustedBytes` vouches for canonical field
    /// words; the caller must additionally authenticate the seed derivation of
    /// both payloads. Ordinary proof input does not meet that requirement.
    pub fn install_recursion_material(
        &self,
        proof: &AkitaBatchProof,
        key: TrustedBytes,
        terminal: TrustedBytes,
    ) -> Result<(), OpeningsError> {
        let skew = usize::from(
            *key.bytes()
                .first()
                .ok_or_else(|| invalid_setup("missing key padding"))?,
        );
        if !(1..=16).contains(&skew) {
            return Err(invalid_setup("invalid key padding"));
        }
        let key = key
            .skip(skew)
            .ok_or_else(|| invalid_setup("truncated key padding"))?;
        let setup = AkitaBackendVerifierSetup::borrow_trusted(key).map_err(invalid_setup)?;
        let verifier = self
            .typed_one_hot_catalog()?
            .verifier_for_selection(
                setup,
                proof.selection(),
                TrustedTerminalCache::View(terminal.bytes()),
            )
            .map_err(invalid_setup)?;
        self.backend_cache.install_one_hot(verifier)
    }
}

#[cfg(test)]
mod wire_tests {
    #![expect(
        clippy::unwrap_used,
        clippy::indexing_slicing,
        reason = "wire fixtures assert decoding and exact byte boundaries"
    )]
    use super::*;
    use crate::adapters::{AkitaCommitment, AkitaVerifierScheduleArtifacts};
    use crate::AkitaChunkProfile;
    use bincode::error::DecodeError;
    use serde::de::DeserializeOwned;

    // Frozen transport fixture: small dimensions, digest [3; 32], K16,
    // OneHot catalog Some(b"abc"), no prepared verifier, no setup-prefix
    // commitments. Catalog validity is checked by the backend separately
    // from this wire-format contract.
    const FROZEN_SETUP_BYTES: &[u8] = &[
        2, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
        3, 3, 3, 3, 3, 16, 1, 1, 0, 1, 3, 97, 98, 99, 0, 0,
    ];

    #[test]
    fn current_setup_encoding_decodes_with_optional_payloads() {
        let config = bincode::config::standard();
        let (setup, consumed): (AkitaVerifierSetup, _) =
            bincode::serde::decode_from_slice(FROZEN_SETUP_BYTES, config).unwrap();
        let mut expected = AkitaVerifierSetup {
            max_num_vars: 2,
            max_num_polys_per_commitment_group: 1,
            max_total_batch_polys: 1,
            default_layout_digest: [3; 32],
            one_hot_k: 16,
            schedule_artifacts: AkitaVerifierScheduleArtifacts::OneHot {
                profile: AkitaChunkProfile::new(1, 0),
                one_hot: PreparedBytes::Decoded(b"abc".to_vec()),
            }
            .into(),
            prepared: None,
            setup_prefixes: None,
            backend_cache: Default::default(),
        };
        assert_eq!(consumed, FROZEN_SETUP_BYTES.len());
        assert_eq!(setup, expected);
        assert_eq!(
            bincode::serde::encode_to_vec(&setup, config).unwrap(),
            FROZEN_SETUP_BYTES
        );
        assert!(bincode::serde::decode_from_slice::<AkitaVerifierSetup, _>(
            &FROZEN_SETUP_BYTES[..FROZEN_SETUP_BYTES.len() - 1],
            config
        )
        .is_err());

        let mut prepared_bytes = FROZEN_SETUP_BYTES[..FROZEN_SETUP_BYTES.len() - 2].to_vec();
        prepared_bytes.extend_from_slice(&[1, 1]); // Some, OneHot
        prepared_bytes.extend_from_slice(&[4; 32]);
        prepared_bytes.extend_from_slice(&[0, 1, 1, 9, 0]); // None, Some([9]), None
        prepared_bytes.push(0);
        expected.prepared = Some(PreparedVerifier {
            flavor: AkitaBackendFlavor::OneHot,
            row_digest: [4; 32],
            key: PreparedBytes::Detached,
            catalog: PreparedBytes::Decoded(vec![9]),
            terminal_ntt: PreparedBytes::Detached,
        });
        let (setup, consumed): (AkitaVerifierSetup, _) =
            bincode::serde::decode_from_slice(&prepared_bytes, config).unwrap();
        assert_eq!(consumed, prepared_bytes.len());
        assert_eq!(setup, expected);
        assert_eq!(
            bincode::serde::encode_to_vec(&setup, config).unwrap(),
            prepared_bytes
        );
        assert!(setup.prepared.unwrap().catalog.trusted_bytes().is_err());
    }

    /// Regression: these inputs made the host decoder allocate the announced
    /// length, which aborted it at 2^46 bytes and panicked it at `u64::MAX`.
    #[test]
    fn payload_length_beyond_the_input_is_an_error() {
        fn rejects<T: DeserializeOwned>(fields_before_length: &[u8]) {
            let config = bincode::config::standard();
            for announced in [1u64 << 31, 1 << 46, u64::MAX] {
                let mut input = fields_before_length.to_vec();
                input.extend(bincode::serde::encode_to_vec(announced, config).unwrap());
                // Only the payload read reports the announced length as missing.
                assert!(matches!(
                    bincode::serde::decode_from_slice::<T, _>(&input, config),
                    Err(DecodeError::UnexpectedEnd { additional })
                        if u64::try_from(additional) == Ok(announced)
                ));
            }
        }
        // Flavor, layout digest and four zero counts.
        rejects::<AkitaCommitment>(&[0; 37]);
        rejects::<AkitaBatchProof>(&[0; SCHEDULE_SELECTION_BYTES]);
        // The `Some` tag.
        rejects::<PreparedBytes>(&[1]);
        // Valid AkitaVerifierSetup prefix with `setup_prefixes: Some(...)`.
        let mut setup_with_prefixes = FROZEN_SETUP_BYTES[..FROZEN_SETUP_BYTES.len() - 1].to_vec();
        setup_with_prefixes.push(1);
        rejects::<AkitaVerifierSetup>(&setup_with_prefixes);
    }
}
