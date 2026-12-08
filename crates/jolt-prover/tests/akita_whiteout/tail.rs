use common::jolt_device::JoltDevice;
use jolt_akita::{
    whiteout::AkitaWhiteoutProof, AkitaField, AkitaProverTranscript, AkitaVerifierTranscript,
};
use jolt_claims::protocols::jolt::{geometry::ram::val_check_advice_opening, JoltAdviceKind};
use jolt_field::{CanonicalBytes, One};
use jolt_prover::akita::{preprocessing::AkitaProverPreprocessing, whiteout::WhiteoutJoltProof};
use jolt_transcript::{BytesMsg, NargMessage, ProverInit, VerifierInit};
use jolt_verifier::{stages::zk::whiteout::WhiteoutContext, JOLT_SESSION};
use jolt_zk::masking::MaskedGroupOpening;

use super::{AkitaWhiteoutOpening, AkitaWhiteoutSetup};

pub(super) struct Frames {
    pub proof: AkitaWhiteoutProof,
    pub pad_len: usize,
    pub tail_offset: usize,
}

pub(super) fn decode(
    proof: &WhiteoutJoltProof,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaWhiteoutSetup,
    io: &JoltDevice,
) -> Frames {
    let context = WhiteoutContext::new(&preprocessing.verifier, &proof.statement, io, None)
        .expect("Whiteout context");
    let shape =
        AkitaWhiteoutOpening::shape(setup, &context.groups.shape()).expect("Whiteout shape");
    let schedule = context
        .pad_layout::<AkitaWhiteoutOpening>(&shape)
        .expect("pad layout");
    let mut transcript =
        AkitaVerifierTranscript::init(&JOLT_SESSION, &context.statement(), &proof.narg);
    context.absorb_commitments(&mut transcript);
    let pads = AkitaWhiteoutOpening::receive_pads(&shape, schedule.layout.clone(), &mut transcript)
        .expect("pad commitment");
    let pad_len = pads.commitment().payload.len() * AkitaField::NUM_BYTES;

    let mut transcript =
        AkitaVerifierTranscript::init(&JOLT_SESSION, &context.statement(), &proof.narg);
    let _ = context
        .residual_relation::<AkitaWhiteoutOpening>(
            &shape,
            &schedule,
            &proof.masked_messages,
            &proof.nonces,
            &mut transcript,
        )
        .expect("replay prefix");
    let _: [u8; 32] = transcript.verifier_message();
    let bytes: BytesMsg = transcript.prover_message().expect("tail frame");
    transcript.check_eof().expect("tail is the last frame");
    let (tail, used) =
        bincode::serde::decode_from_slice(bytes.as_slice(), bincode::config::standard())
            .expect("decode Whiteout tail");
    assert_eq!(used, bytes.as_slice().len());
    let mut tail_frame = Vec::new();
    bytes.write_narg(&mut tail_frame);
    assert!(proof.narg.ends_with(&tail_frame));
    Frames {
        proof: tail,
        pad_len,
        tail_offset: proof.narg.len() - tail_frame.len(),
    }
}

impl Frames {
    pub fn tampered(&self, original: &WhiteoutJoltProof) -> Vec<(&'static str, WhiteoutJoltProof)> {
        type Tamper = (&'static str, fn(&mut AkitaWhiteoutProof));
        let cases: [Tamper; 6] = [
            ("Sigma commitment", |proof| {
                proof.sigma.cm_t_d[0] += AkitaField::one();
            }),
            ("projection response", |proof| {
                proof.completion.packed_projection[0] ^= 1;
            }),
            ("projection norm", |proof| {
                *proof
                    .completion
                    .packed_projection
                    .last_mut()
                    .expect("packed norm") ^= 1;
            }),
            ("product sumcheck", |proof| {
                proof
                    .completion
                    .product_sumcheck
                    .as_mut()
                    .expect("Jolt product rows")
                    .0 += AkitaField::one();
            }),
            ("fused sumcheck", |proof| {
                proof.completion.fused_sumcheck.round_polys[0][0] += AkitaField::one();
            }),
            ("completion opening", |proof| {
                proof.completion.opening_proof.proof_bytes[0] ^= 1;
            }),
        ];
        cases
            .into_iter()
            .map(|(name, tamper)| {
                let mut tail = self.proof.clone();
                tamper(&mut tail);
                let mut changed = original.clone();
                changed.narg.truncate(self.tail_offset);
                let bytes = bincode::serde::encode_to_vec(&tail, bincode::config::standard())
                    .expect("encode tail");
                BytesMsg(bytes).write_narg(&mut changed.narg);
                (name, changed)
            })
            .collect()
    }
}

pub(super) fn staged_advice_slot(
    proof: &WhiteoutJoltProof,
    preprocessing: &AkitaProverPreprocessing,
    setup: &AkitaWhiteoutSetup,
    io: &JoltDevice,
) -> usize {
    let context = WhiteoutContext::new(&preprocessing.verifier, &proof.statement, io, None)
        .expect("Whiteout context");
    let shape =
        AkitaWhiteoutOpening::shape(setup, &context.groups.shape()).expect("Whiteout shape");
    let schedule = context
        .pad_layout::<AkitaWhiteoutOpening>(&shape)
        .expect("pad layout");
    let mut output = AkitaProverTranscript::init(&JOLT_SESSION, &context.statement());
    let (_, residual) = context
        .replay_stages::<AkitaWhiteoutOpening>(
            &shape,
            &schedule,
            &proof.masked_messages,
            &proof.nonces,
            &proof.narg,
            &mut output,
        )
        .expect("replay masked Jolt claims");
    let id = val_check_advice_opening(JoltAdviceKind::Untrusted).into();
    assert!(residual.is_staged(id));
    residual
        .opening(id)
        .expect("untrusted advice opening")
        .pad
        .0
}
