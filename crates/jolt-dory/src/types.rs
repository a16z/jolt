use std::io::Cursor;

use ark_serialize::{CanonicalDeserialize, CanonicalSerialize, Compress, Validate};
use dory::primitives::arithmetic::PairingCurve;
use jolt_crypto::HomomorphicCommitment;
use jolt_transcript::Encoding;
use serde::ser::Error as _;
use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

use crate::curve::{ArkProof, DoryCurve};

/// Caps attacker-supplied round counts during proof deserialization, matching
/// `dory-pcs`'s `num_rounds < 64` bound. Jolt's balanced matrix runs
/// `sigma = ceil(log2(N) / 2)` rounds for an N-coefficient polynomial, so 63
/// rounds cover up to 2^126 evaluations (or 2^63 in a single row).
pub(crate) const MAX_SERIALIZED_PROOF_ROUNDS: usize = 63;

/// Dory commitment: a target-group element of `C`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
// The GT wrapper's `Deserialize` enforces the GT subgroup check (rejects zero
// and non-r-torsion elements).
#[serde(transparent, bound = "")]
pub struct DoryCommitmentOf<C: DoryCurve>(pub C::GT);

impl<C: DoryCurve> Encoding for DoryCommitmentOf<C> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0.encode()
    }
}

impl<C: DoryCurve> HomomorphicCommitment<C::ScalarField> for DoryCommitmentOf<C> {
    #[inline]
    fn add(c1: &Self, c2: &Self) -> Self {
        Self(<C::GT as HomomorphicCommitment<C::ScalarField>>::add(
            &c1.0, &c2.0,
        ))
    }

    #[inline]
    fn linear_combine(c1: &Self, c2: &Self, scalar: &C::ScalarField) -> Self {
        Self(HomomorphicCommitment::linear_combine(&c1.0, &c2.0, scalar))
    }

    /// Uses dory-pcs's windowed GT multi-exponentiation; `C::GT`'s `msm`
    /// exponentiates term by term.
    #[tracing::instrument(skip_all, name = "DoryCommitment::combine")]
    fn combine(commitments: &[Self], scalars: &[C::ScalarField]) -> Self {
        assert_eq!(
            commitments.len(),
            scalars.len(),
            "combine: commitments/scalars length mismatch"
        );
        let ark_commitments: Vec<C::ArkGT> =
            commitments.iter().map(|c| C::gt_to_ark(&c.0)).collect();
        let ark_scalars: Vec<C::ArkFr> = scalars.iter().map(C::fr_to_ark).collect();
        Self(C::ark_to_gt(&C::Engine::gt_msm(
            &ark_commitments,
            &ark_scalars,
        )))
    }
}

/// Dory opening proof over `C`.
#[derive(Clone, Debug, PartialEq)]
pub struct DoryProofOf<C: DoryCurve>(pub ArkProof<C>);

impl<C: DoryCurve> Eq for DoryProofOf<C> {}

impl<C: DoryCurve> Serialize for DoryProofOf<C> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let buf = C::serialize_proof(&self.0).map_err(S::Error::custom)?;
        serializer.serialize_bytes(&buf)
    }
}

impl<'de, C: DoryCurve> Deserialize<'de> for DoryProofOf<C> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let buf: Vec<u8> = Deserialize::deserialize(deserializer)?;
        if buf.len() > C::MAX_SERIALIZED_PROOF_BYTES {
            return Err(Error::custom(format!(
                "Dory proof ({} bytes) exceeds maximum ({})",
                buf.len(),
                C::MAX_SERIALIZED_PROOF_BYTES
            )));
        }
        validate_proof_round_count::<C>(&buf).map_err(Error::custom)?;
        let mut cursor = Cursor::new(&buf[..]);
        let proof = C::deserialize_proof(&mut cursor).map_err(Error::custom)?;
        // Canonical encoding: a valid parse must consume the entire buffer.
        if cursor.position() != buf.len() as u64 {
            return Err(Error::custom("Dory proof encoding has trailing bytes"));
        }
        Ok(Self(proof))
    }
}

/// Dory prover setup (SRS) over `C`.
#[derive(Clone)]
pub struct DoryProverSetupOf<C: DoryCurve>(pub C::ArkProverSetup);

impl<C: DoryCurve> Serialize for DoryProverSetupOf<C> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        canonical_serialize(&self.0, serializer)
    }
}

impl<'de, C: DoryCurve> Deserialize<'de> for DoryProverSetupOf<C> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let buf: Vec<u8> = Deserialize::deserialize(deserializer)?;
        let mut cursor = Cursor::new(&buf[..]);
        let setup =
            <C::ArkProverSetup as CanonicalDeserialize>::deserialize_compressed(&mut cursor)
                .map_err(Error::custom)?;
        if cursor.position() != buf.len() as u64 {
            return Err(Error::custom(
                "Dory prover setup encoding has trailing bytes",
            ));
        }
        Ok(Self(setup))
    }
}

/// Dory verifier setup over `C`.
#[derive(Clone)]
pub struct DoryVerifierSetupOf<C: DoryCurve>(pub C::ArkVerifierSetup);

impl<C: DoryCurve> Serialize for DoryVerifierSetupOf<C> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        canonical_serialize(&self.0, serializer)
    }
}

impl<'de, C: DoryCurve> Deserialize<'de> for DoryVerifierSetupOf<C> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let buf: Vec<u8> = Deserialize::deserialize(deserializer)?;
        validate_verifier_setup_structure::<C>(&buf).map_err(Error::custom)?;
        <C::ArkVerifierSetup as CanonicalDeserialize>::deserialize_compressed(&buf[..])
            .map_err(Error::custom)
            .map(Self)
    }
}

/// Row commitments and commitment blind, reusable as an opening hint.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct DoryHintOf<C: DoryCurve> {
    pub(crate) row_commitments: Vec<C::G1>,
    pub(crate) commit_blind: C::ScalarField,
}

impl<C: DoryCurve> DoryHintOf<C> {
    pub(crate) fn new(row_commitments: Vec<C::G1>, commit_blind: C::ScalarField) -> Self {
        Self {
            row_commitments,
            commit_blind,
        }
    }

    /// Per-row tier-1 commitments. These are deterministic in the witness;
    /// under ZK only the final tier-2 commitment carries the blind.
    pub fn row_commitments(&self) -> &[C::G1] {
        &self.row_commitments
    }
}

/// Intermediate state of a streaming commitment.
#[derive(Clone)]
pub struct DoryPartialCommitmentOf<C: DoryCurve> {
    pub row_commitments: Vec<C::G1>,
    /// Affine SRS bases cached lazily for the primitive-typed feed paths
    /// (`feed_u64`/`feed_i128`), which call arkworks `msm_u64`/`msm_i128`
    /// against affine bases. Grown on demand to the widest fed row.
    pub(crate) scalar_affine_bases: Option<Vec<C::G1Affine>>,
}

fn canonical_serialize<T: CanonicalSerialize, S: Serializer>(
    value: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let mut buf = Vec::new();
    value
        .serialize_compressed(&mut buf)
        .map_err(serde::ser::Error::custom)?;
    serializer.serialize_bytes(&buf)
}

/// Caps each GT vector in a serialized verifier setup. The delta/chi tables
/// hold `max_num_rounds + 1` entries, and `MAX_SERIALIZED_PROOF_ROUNDS`
/// bounds the rounds any supported proof can use.
const MAX_SETUP_GT_VECTOR_LEN: usize = MAX_SERIALIZED_PROOF_ROUNDS + 1;

/// Pre-validates a serialized `ArkworksVerifierSetup` before delegating to
/// the upstream parser, whose `Vec<T>` deserialization reads a u64 length
/// prefix and calls `Vec::with_capacity(len)` before reading any element —
/// an attacker-supplied length near `u64::MAX` would abort or OOM.
///
/// Wire layout (dory-pcs `derive(DorySerialize)` on `VerifierSetup`, fields
/// in declaration order): five u64-length-prefixed `Vec<GT>` (`delta_1l`,
/// `delta_1r`, `delta_2l`, `delta_2r`, `chi`), then fixed-size `g1_0`,
/// `g2_0`, `h1`, `h2`, `ht`, and `max_log_n` as u64. All group encodings are
/// fixed-width (`C::G1_BYTES`, `C::G2_BYTES`, `C::GT_BYTES`), so the whole
/// structure can be measured without allocating.
fn validate_verifier_setup_structure<C: DoryCurve>(buf: &[u8]) -> Result<(), String> {
    let (g1_size, g2_size, gt_size) = (C::G1_BYTES, C::G2_BYTES, C::GT_BYTES);

    let mut offset = 0usize;
    for field in ["delta_1l", "delta_1r", "delta_2l", "delta_2r", "chi"] {
        let len_bytes: [u8; 8] = buf
            .get(offset..offset + 8)
            .and_then(|b| b.try_into().ok())
            .ok_or_else(|| format!("truncated Dory verifier setup: missing {field} length"))?;
        let len = u64::from_le_bytes(len_bytes);
        if len > MAX_SETUP_GT_VECTOR_LEN as u64 {
            return Err(format!(
                "Dory verifier setup {field} length ({len}) exceeds maximum ({MAX_SETUP_GT_VECTOR_LEN})"
            ));
        }
        // len <= 64 and gt_size is a few hundred bytes: no overflow.
        offset += 8 + (len as usize) * gt_size;
    }

    let fixed_tail = 2 * g1_size + 2 * g2_size + gt_size + 8;
    let expected = offset.saturating_add(fixed_tail);
    if buf.len() != expected {
        return Err(format!(
            "Dory verifier setup length mismatch: expected {expected} bytes, got {}",
            buf.len()
        ));
    }
    Ok(())
}

/// Pre-validates the round count from the proof's wire bytes so an oversized
/// count fails with a named error before upstream `CanonicalDeserialize` runs.
///
/// The prefix elements are parsed with `Validate::No`: this scan only needs
/// their wire width to locate the round count, and the real parse that
/// follows re-reads them with full (expensive, for GT) subgroup validation.
fn validate_proof_round_count<C: DoryCurve>(buf: &[u8]) -> Result<(), String> {
    let mut cursor = Cursor::new(buf);
    let _: C::ArkGT =
        CanonicalDeserialize::deserialize_with_mode(&mut cursor, Compress::Yes, Validate::No)
            .map_err(|e| format!("invalid Dory proof VMV.c: {e}"))?;
    let _: C::ArkGT =
        CanonicalDeserialize::deserialize_with_mode(&mut cursor, Compress::Yes, Validate::No)
            .map_err(|e| format!("invalid Dory proof VMV.d2: {e}"))?;
    let _: C::ArkG1 =
        CanonicalDeserialize::deserialize_with_mode(&mut cursor, Compress::Yes, Validate::No)
            .map_err(|e| format!("invalid Dory proof VMV.e1: {e}"))?;
    let num_rounds: u32 = CanonicalDeserialize::deserialize_compressed(&mut cursor)
        .map_err(|e| format!("invalid Dory proof round count: {e}"))?;
    if num_rounds as usize > MAX_SERIALIZED_PROOF_ROUNDS {
        return Err(format!(
            "Dory proof round count ({num_rounds}) exceeds maximum ({MAX_SERIALIZED_PROOF_ROUNDS})"
        ));
    }
    Ok(())
}

#[cfg(test)]
#[expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "tests may panic on assertion failures"
)]
#[expect(clippy::indexing_slicing, reason = "tests index fixture data")]
mod tests {
    use super::*;
    use ark_ec::PrimeGroup;
    use dory::primitives::{Compress as DoryCompress, DorySerialize};
    use jolt_field::{Field, Ring};
    use jolt_openings::{CommitmentScheme, VerifierCommitmentScheme, ZkOpeningScheme};
    use jolt_poly::Polynomial;
    use jolt_transcript::{protocol_tag, prover_transcript, Blake2b512};
    use rand_chacha::ChaCha20Rng;
    use rand_core::SeedableRng;

    use crate::scheme::DorySchemeOf;

    fn random_point<C: DoryCurve>(num_vars: usize, rng: &mut ChaCha20Rng) -> Vec<C::ScalarField> {
        (0..num_vars)
            .map(|_| <C::ScalarField as Field>::random(rng))
            .collect()
    }

    fn proof_bytes<C: DoryCurve>(proof: &DoryProofOf<C>) -> Vec<u8> {
        C::serialize_proof(&proof.0).expect("serialize proof")
    }

    /// The width constants match arkworks' compressed encodings.
    fn encoding_widths_match_arkworks<C: DoryCurve>() {
        let fr = C::fr_to_ark(&C::ScalarField::from_u64(3));
        assert_eq!(
            DorySerialize::serialized_size(&fr, DoryCompress::Yes),
            C::FR_BYTES
        );
        let g1 = C::ark_g1_from_projective(C::G1Projective::generator());
        assert_eq!(CanonicalSerialize::compressed_size(&g1), C::G1_BYTES);
        let setup = DorySchemeOf::<C>::setup_prover(2);
        assert_eq!(
            CanonicalSerialize::compressed_size(&setup.0.g2_vec[0]),
            C::G2_BYTES
        );
        assert_eq!(
            CanonicalSerialize::compressed_size(&setup.0.ht),
            C::GT_BYTES
        );
    }

    fn dory_commitment_serde_round_trip<C: DoryCurve>() {
        let num_vars = 3;
        let mut rng = ChaCha20Rng::seed_from_u64(400);

        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let (commitment, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let serialized = serde_json::to_vec(&commitment).expect("serialize commitment");
        let deserialized: DoryCommitmentOf<C> =
            serde_json::from_slice(&serialized).expect("deserialize commitment");

        assert_eq!(commitment, deserialized);
    }

    fn dory_verifier_setup_serde_round_trip<C: DoryCurve>() {
        let num_vars = 2;
        let verifier_setup = DorySchemeOf::<C>::setup_verifier(num_vars);

        let serialized = serde_json::to_vec(&verifier_setup).expect("serialize verifier setup");
        let deserialized: DoryVerifierSetupOf<C> =
            serde_json::from_slice(&serialized).expect("deserialize verifier setup");

        let mut rng = ChaCha20Rng::seed_from_u64(401);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);

        let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let point = random_point::<C>(num_vars, &mut rng);
        let eval = poly.evaluate(&point);
        let (commitment, hint) =
            DorySchemeOf::<C>::commit(poly.evaluations(), &prover_setup).unwrap();

        let mut prove_transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"serde-vs"), b"");
        let proof = DorySchemeOf::<C>::open(
            &poly,
            &point,
            eval,
            &prover_setup,
            Some(hint),
            &mut prove_transcript,
        )
        .unwrap();

        let mut verify_transcript =
            prover_transcript::<Blake2b512>(&protocol_tag(b"serde-vs"), b"");
        let result = DorySchemeOf::<C>::verify(
            &commitment,
            &point,
            eval,
            &proof,
            &deserialized,
            &mut verify_transcript,
        );
        assert!(
            result.is_ok(),
            "deserialized verifier setup must verify correctly"
        );
    }

    fn assert_rejected_with<T: for<'de> Deserialize<'de>>(bytes: &[u8], needle: &str) {
        let encoded = serde_json::to_vec(&bytes).expect("encode crafted bytes");
        let err = serde_json::from_slice::<T>(&encoded)
            .err()
            .expect("malformed input must be rejected");
        assert!(err.to_string().contains(needle), "{err}");
    }

    fn dory_verifier_setup_rejects_huge_vector_length_prefix<C: DoryCurve>() {
        // A crafted length prefix must be rejected before the upstream parser
        // calls Vec::with_capacity(len) on it.
        assert_rejected_with::<DoryVerifierSetupOf<C>>(&u64::MAX.to_le_bytes(), "exceeds maximum");
    }

    fn dory_verifier_setup_rejects_truncated_buffer<C: DoryCurve>() {
        assert_rejected_with::<DoryVerifierSetupOf<C>>(&[0u8; 4], "truncated");
    }

    fn dory_verifier_setup_rejects_trailing_bytes<C: DoryCurve>() {
        let verifier_setup = DorySchemeOf::<C>::setup_verifier(2);
        let mut bytes = Vec::new();
        verifier_setup
            .0
            .serialize_compressed(&mut bytes)
            .expect("serialize verifier setup");
        bytes.push(0);
        assert_rejected_with::<DoryVerifierSetupOf<C>>(&bytes, "length mismatch");
    }

    struct Opening<C: DoryCurve> {
        setup: DoryProverSetupOf<C>,
        commitment: DoryCommitmentOf<C>,
        point: Vec<C::ScalarField>,
        eval: C::ScalarField,
        proof: DoryProofOf<C>,
    }

    /// Opens a random `num_vars`-variable polynomial without a hint.
    fn open_random<C: DoryCurve>(num_vars: usize, seed: u64, tag: &[u8]) -> Opening<C> {
        let mut rng = ChaCha20Rng::seed_from_u64(seed);
        let setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let point = random_point::<C>(num_vars, &mut rng);
        let eval = poly.evaluate(&point);
        let (commitment, _) = DorySchemeOf::<C>::commit(poly.evaluations(), &setup).unwrap();
        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(tag), b"");
        let proof =
            DorySchemeOf::<C>::open(&poly, &point, eval, &setup, None, &mut transcript).unwrap();
        Opening {
            setup,
            commitment,
            point,
            eval,
            proof,
        }
    }

    fn dory_proof_serde_round_trip<C: DoryCurve>() {
        let Opening {
            setup: prover_setup,
            commitment,
            point,
            eval,
            proof,
        } = open_random::<C>(2, 402, b"serde-bp");

        let serialized = serde_json::to_vec(&proof).expect("serialize proof");
        let deserialized: DoryProofOf<C> =
            serde_json::from_slice(&serialized).expect("deserialize proof");
        assert_eq!(proof, deserialized);

        let verifier_setup = DorySchemeOf::<C>::verifier_setup(&prover_setup);
        let mut verify_transcript =
            prover_transcript::<Blake2b512>(&protocol_tag(b"serde-bp"), b"");
        let result = DorySchemeOf::<C>::verify(
            &commitment,
            &point,
            eval,
            &deserialized,
            &verifier_setup,
            &mut verify_transcript,
        );
        assert!(result.is_ok(), "deserialized proof must verify correctly");
    }

    fn dory_proof_rejects_oversized_buffer<C: DoryCurve>() {
        let bytes = vec![0u8; C::MAX_SERIALIZED_PROOF_BYTES + 1];
        assert_rejected_with::<DoryProofOf<C>>(&bytes, "exceeds maximum");
    }

    fn dory_proof_rejects_trailing_bytes<C: DoryCurve>() {
        let proof = open_random::<C>(2, 404, b"serde-trailing").proof;
        let mut bytes = proof_bytes(&proof);
        bytes.push(0);
        assert_rejected_with::<DoryProofOf<C>>(&bytes, "trailing bytes");
    }

    fn dory_proof_rejects_oversized_round_count<C: DoryCurve>() {
        let proof = open_random::<C>(2, 403, b"serde-oversized").proof;
        let mut bytes = proof_bytes(&proof);

        let mut prefix = Vec::new();
        let vmv = &proof.0.vmv_message;
        CanonicalSerialize::serialize_compressed(&vmv.c, &mut prefix).unwrap();
        CanonicalSerialize::serialize_compressed(&vmv.d2, &mut prefix).unwrap();
        CanonicalSerialize::serialize_compressed(&vmv.e1, &mut prefix).unwrap();

        for count in [MAX_SERIALIZED_PROOF_ROUNDS as u32 + 1, u32::MAX] {
            let oversized_rounds = count.to_le_bytes();
            bytes[prefix.len()..prefix.len() + oversized_rounds.len()]
                .copy_from_slice(&oversized_rounds);

            assert_rejected_with::<DoryProofOf<C>>(&bytes, "exceeds maximum");
        }
    }

    /// A ZK proof carries every optional field, so padding its rounds gives
    /// the largest encoding a given round count allows.
    fn zk_proof_with_rounds<C: DoryCurve>(rounds: usize) -> DoryProofOf<C> {
        let num_vars = 2;
        let mut rng = ChaCha20Rng::seed_from_u64(405);
        let prover_setup = DorySchemeOf::<C>::setup_prover(num_vars);
        let poly = Polynomial::<C::ScalarField>::random(num_vars, &mut rng);
        let point = random_point::<C>(num_vars, &mut rng);
        let eval = poly.evaluate(&point);
        let (_, hint) = DorySchemeOf::<C>::commit_zk(poly.evaluations(), &prover_setup).unwrap();
        let mut transcript = prover_transcript::<Blake2b512>(&protocol_tag(b"serde-cap"), b"");
        let (mut proof, _, _) =
            DorySchemeOf::<C>::open_zk(&poly, &point, eval, &prover_setup, hint, &mut transcript)
                .unwrap();
        let first = proof.0.first_messages[0].clone();
        let second = proof.0.second_messages[0].clone();
        proof.0.first_messages.resize(rounds, first);
        proof.0.second_messages.resize(rounds, second);
        proof
    }

    /// The per-curve byte cap admits the largest encoding at the round cap,
    /// so only the round check limits how many rounds parse.
    fn proof_byte_cap_covers_round_cap<C: DoryCurve>() {
        let at_round_cap = proof_bytes(&zk_proof_with_rounds::<C>(MAX_SERIALIZED_PROOF_ROUNDS));
        assert!(at_round_cap.len() <= C::MAX_SERIALIZED_PROOF_BYTES);

        // dory-pcs's own parser rejects 64 or more rounds (2^64 columns are
        // not addressable), so 63 is the largest count that round-trips.
        let largest = zk_proof_with_rounds::<C>(63);
        let encoded = serde_json::to_vec(&largest).expect("serialize proof");
        let decoded: DoryProofOf<C> = serde_json::from_slice(&encoded).expect("deserialize proof");
        assert_eq!(decoded, largest);

        let over = proof_bytes(&zk_proof_with_rounds::<C>(MAX_SERIALIZED_PROOF_ROUNDS + 1));
        assert_rejected_with::<DoryProofOf<C>>(&over, "round count");
    }

    crate::per_curve_tests!(
        encoding_widths_match_arkworks,
        dory_commitment_serde_round_trip,
        dory_verifier_setup_serde_round_trip,
        dory_verifier_setup_rejects_huge_vector_length_prefix,
        dory_verifier_setup_rejects_truncated_buffer,
        dory_verifier_setup_rejects_trailing_bytes,
        dory_proof_serde_round_trip,
        dory_proof_rejects_oversized_buffer,
        dory_proof_rejects_trailing_bytes,
        dory_proof_rejects_oversized_round_count,
        proof_byte_cap_covers_round_cap,
    );
}
