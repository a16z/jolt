#![cfg(feature = "akita")]

use akita_types::setup_claims::{SetupBatchStatement, SetupQuery};
use common::jolt_device::JoltDevice;
use jolt_akita_verifier::deferred::{SetupClaimAccumulator, SetupClaimAdvice, SetupMode};
use jolt_akita_verifier::{
    AkitaError, AkitaField, AkitaVerificationContext, AkitaVerifierScheme, AkitaVerifierTranscript,
    TrustedBytes,
};
use jolt_crypto::NoVectorCommitment;
use jolt_verifier::verifier::verify_with_context;
use jolt_verifier::{JoltProof, JoltVerifierPreprocessing, VerifierPreprocessingWire};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::slice::Iter;

pub type Vc = NoVectorCommitment<AkitaField>;
pub type Proof = JoltProof<AkitaVerifierScheme, Vc>;
pub type Preprocessing = JoltVerifierPreprocessing<AkitaVerifierScheme, Vc>;

#[derive(Serialize, Deserialize)]
pub struct InnerProof {
    pub proof: Proof,
    pub io: JoltDevice,
}

#[derive(Serialize, Deserialize)]
pub struct ProofPair<P = Preprocessing> {
    pub preprocessing: P,
    pub inner: [InnerProof; 2],
    pub setup_field_len: usize,
    pub answers: Vec<AkitaField>,
}

pub type PreprocessingWire = VerifierPreprocessingWire<AkitaVerifierScheme, Vc>;

/// Install the image's authenticated key before converting the wire record.
/// Ordinary preprocessing deserialization would derive a matrix in the guest
/// and occupy the same backend cache slot.
pub fn load_embedded_verifier(
    wire: PreprocessingWire,
    proof: &Proof,
    key: TrustedBytes,
    terminal: TrustedBytes,
) -> Result<Preprocessing, String> {
    wire.pcs_setup
        .install_recursion_material(&proof.joint_opening_proof, key, terminal)
        .map_err(|error| error.to_string())?;
    Preprocessing::try_from(wire).map_err(|error| error.to_string())
}

impl ProofPair<PreprocessingWire> {
    pub fn with_embedded_verifier(
        self,
        key: TrustedBytes,
        terminal: TrustedBytes,
    ) -> Result<ProofPair, String> {
        let preprocessing =
            load_embedded_verifier(self.preprocessing, &self.inner[0].proof, key, terminal)?;
        Ok(ProofPair {
            preprocessing,
            inner: self.inner,
            setup_field_len: self.setup_field_len,
            answers: self.answers,
        })
    }
}

pub enum ReplayEvent {
    PrepareStart,
    PrepareEnd,
    InnerStart(usize),
    InnerEnd(usize),
}

impl ProofPair {
    pub fn replay(
        &self,
        mode: SetupMode,
        advice: &mut dyn SetupClaimAdvice<AkitaField>,
        mut observe: impl FnMut(ReplayEvent),
    ) -> Result<SetupBatchStatement<AkitaField>, String> {
        observe(ReplayEvent::PrepareStart);
        let polynomial = self
            .preprocessing
            .pcs_setup
            .setup_polynomial(self.setup_field_len)
            .map_err(|e| e.to_string())?;
        let accumulator = SetupClaimAccumulator::new(polynomial.clone());
        let accumulator = if mode == SetupMode::Defer {
            accumulator.with_advice(advice)
        } else {
            accumulator
        };
        let mut context = AkitaVerificationContext {
            mode,
            accumulator: Some(accumulator),
            ..Default::default()
        };
        observe(ReplayEvent::PrepareEnd);
        for (index, inner) in self.inner.iter().enumerate() {
            if inner.io.panic {
                return Err("inner guest panicked".into());
            }
            observe(ReplayEvent::InnerStart(index));
            context.cycle_marker = Some(if index == 0 {
                "inner0_akita"
            } else {
                "inner1_akita"
            });
            let verified = verify_with_context::<
                AkitaField,
                AkitaVerifierScheme,
                Vc,
                AkitaVerifierTranscript<'_>,
            >(
                &self.preprocessing,
                &inner.io,
                &inner.proof,
                None,
                &mut context,
            );
            observe(ReplayEvent::InnerEnd(index));
            verified.map_err(|e| e.to_string())?;
        }
        SetupBatchStatement::new(
            polynomial,
            2,
            context
                .accumulator
                .map_or_else(Vec::new, SetupClaimAccumulator::into_pending),
        )
        .map_err(|e| e.to_string())
    }
}

pub struct AnswerTape<'a>(pub Iter<'a, AkitaField>);

impl SetupClaimAdvice<AkitaField> for AnswerTape<'_> {
    fn answer(&mut self, _: &SetupQuery<AkitaField>) -> Result<AkitaField, AkitaError> {
        self.0
            .next()
            .copied()
            .ok_or_else(|| AkitaError::InvalidInput("setup advice exhausted".into()))
    }
}

pub fn decode_exact<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, String> {
    let (value, consumed) = bincode::serde::decode_from_slice(bytes, bincode::config::standard())
        .map_err(|e| e.to_string())?;
    if consumed != bytes.len() {
        return Err("trailing transport bytes".into());
    }
    Ok(value)
}
