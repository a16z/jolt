#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and proof assertions"
)]

use std::{
    sync::{Arc, OnceLock},
    time::Instant,
};

use akita_params::zk::AkitaZkConfig;
use akita_transcript::TranscriptSponge;
use jolt_akita::{
    zk::{AkitaZkFinalGroup, AkitaZkOpening, AkitaZkProof, AkitaZkSetup, AkitaZkShape},
    AkitaCommitment, AkitaField as F, AkitaProverHint, AkitaVerifierTranscript, AKITA_ONE_HOT_K256,
};
use jolt_claims::protocols::jolt::{
    geometry::ra::JoltRaPolynomialLayout,
    lattice::{increments::FusedIncLayout, OneHotTraceShape, ONE_HOT_TRACE_LAYOUT},
};
use jolt_field::{One, Ring, Zero};
use jolt_poly::{MultilinearPoly, OneHotPolynomial, Polynomial};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, BytesMsg, NargMessage, ProverTranscript,
    Transcript, VerifierTranscript,
};
use jolt_zk::masking::{
    AffineRow, CommittedPadsView, DenseSource, FinishedMaskedSession, MaskedGroupClaim,
    MaskedGroupOpening, MaskedMessages, MaskedOpeningShape, MaskedReader, MaskedSession, PadIndex,
    PadLayout, PadPayload, PrecommittedShape, ResidualRelation, ZkError,
};
use rand_core::OsRng;

const DOMAIN: [u8; 32] = protocol_tag(b"jolt-akita-zk/group-fixture/v1");
const LOG_T: usize = 8;
type Opening = AkitaZkOpening;
type Group = MaskedGroupClaim<F, AkitaCommitment>;

struct Geometry {
    shape: Arc<AkitaZkShape>,
    groups: MaskedOpeningShape,
    digests: [[u8; 32]; 2],
}

fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let trace = ONE_HOT_TRACE_LAYOUT
            .plan(&OneHotTraceShape {
                ra_layout: JoltRaPolynomialLayout::new(16, 1, 1).unwrap(),
                log_t: LOG_T,
                log_k_chunk: AKITA_ONE_HOT_K256.ilog2() as usize,
            })
            .unwrap();
        let fused = FusedIncLayout::new(LOG_T);
        let groups = MaskedOpeningShape {
            precommitted: vec![PrecommittedShape {
                num_vars: fused.num_vars(),
                source: DenseSource::Bounded,
            }],
            num_vars: trace.num_vars(),
            num_polys: trace.ids().len(),
        };
        let setup = AkitaZkSetup::new_on_demand(
            AkitaZkFinalGroup::OneHotK256,
            AkitaZkConfig::new(2, 7, 256).unwrap(),
        )
        .unwrap();
        Geometry {
            shape: setup.prepare_shape(&groups).unwrap(),
            groups,
            digests: [fused.layout_digest(), trace.layout_digest()],
        }
    })
}

struct CommittedFixture {
    groups: Vec<Group>,
    hints: Vec<AkitaProverHint>,
    evaluations: Vec<F>,
}

impl Geometry {
    fn commit(&self, seed: u8) -> CommittedFixture {
        let fused_layout = FusedIncLayout::new(LOG_T);
        let active = 1usize << LOG_T;
        let fused = Polynomial::new(
            (0..1usize << fused_layout.num_vars())
                .map(|i| {
                    if i < active {
                        F::from_u64((i % 17) as u64) - F::from_u64(u64::from(seed))
                    } else {
                        F::zero()
                    }
                })
                .collect(),
        );
        let trace: Vec<_> = (0..self.groups.num_polys)
            .map(|column| {
                let indices = (0..active)
                    .map(|row| {
                        (row != 0 || column + 1 == self.groups.num_polys).then_some(
                            (row as u8)
                                .wrapping_mul(3)
                                .wrapping_add(seed)
                                .wrapping_add(column as u8),
                        )
                    })
                    .collect();
                OneHotPolynomial::new(AKITA_ONE_HOT_K256, indices)
            })
            .collect();
        let [fused_digest, trace_digest] = self.digests;
        let (cm_inc, hint_inc) = self
            .shape
            .commit_group(0, fused_digest, std::slice::from_ref(&fused))
            .unwrap();
        let (cm_trace, hint_trace) = self.shape.commit_group(1, trace_digest, &trace).unwrap();
        let trace_point = (0..self.groups.num_vars)
            .map(|i| F::from_u64((i + 2) as u64))
            .collect::<Vec<_>>();
        let (cycle_point, _) = trace_point.split_at(LOG_T);
        let inc_point = fused_layout.opening_point(cycle_point).unwrap();
        let evaluations = std::iter::once(fused.evaluate(&inc_point))
            .chain(trace.iter().map(|poly| poly.evaluate(&trace_point)))
            .collect();
        CommittedFixture {
            groups: vec![
                Group {
                    commitment: cm_inc,
                    point: inc_point,
                    evaluations: vec![],
                },
                Group {
                    commitment: cm_trace,
                    point: trace_point,
                    evaluations: vec![],
                },
            ],
            hints: vec![hint_inc, hint_trace],
            evaluations,
        }
    }
}

struct Proof {
    layout: PadLayout,
    groups: Vec<Group>,
    clear_evaluations: Vec<F>,
    masked_evaluations: Vec<F>,
    narg: Vec<u8>,
    tail: AkitaZkProof,
    evaluation_offset: usize,
    prefix_offset: usize,
    auxiliary_offset: usize,
    tail_offset: usize,
    prove_ms: f64,
}

fn set_claims(groups: &mut [Group], start: usize, masked: &[F]) {
    let mut rows = masked
        .iter()
        .enumerate()
        .map(|(i, &value)| AffineRow::masked(value, PadIndex(start + i)));
    for group in groups {
        group.evaluations = rows.by_ref().take(group.commitment.poly_count()).collect();
    }
    assert!(rows.next().is_none());
}

fn count_layout(shape: &Arc<AkitaZkShape>, groups: &[Group], claims: usize) -> PadLayout {
    let mut groups = groups.to_vec();
    let mut pads = CommittedPadsView::counting();
    let slots = pads.take(claims).unwrap();
    set_claims(&mut groups, slots.start, &vec![F::zero(); claims]);
    let mut transcript = verifier_transcript::<TranscriptSponge>(&DOMAIN, &0u64, &[]);
    Opening::count_masked(shape.verifier_shape(), groups, &mut pads, &mut transcript)
        .unwrap()
        .layout()
        .unwrap()
}

fn bind_groups<T: Transcript>(transcript: &mut T, groups: &[Group]) {
    for group in groups {
        transcript.append(&group.commitment);
    }
}

struct PrefixReplay<'a> {
    transcript: AkitaVerifierTranscript<'a>,
    prefix: <Opening as MaskedGroupOpening<F>>::Prefix,
    session: FinishedMaskedSession<PadPayload<F>>,
    relation: ResidualRelation<F>,
}

fn replay_prefix<'a>(
    shape: &Arc<AkitaZkShape>,
    layout: &PadLayout,
    groups: &[Group],
    narg: &'a [u8],
) -> Result<PrefixReplay<'a>, ZkError> {
    shape.prepare_tail_prover(layout)?;
    let mut transcript = verifier_transcript::<TranscriptSponge>(&DOMAIN, &0u64, narg);
    bind_groups(&mut transcript, groups);
    let mut pads = Opening::receive_pads(shape.verifier_shape(), layout.clone(), &mut transcript)?;
    let claims = groups
        .iter()
        .map(|group| group.commitment.poly_count())
        .sum();
    let slots = pads.take(claims)?;
    let masked = transcript.receive_values(claims)?;
    let mut groups = groups.to_vec();
    set_claims(&mut groups, slots.start, &masked);
    let prefix =
        Opening::verify_masked(shape.verifier_shape(), groups, &mut pads, &mut transcript)?;
    let aux_count = layout.auxiliary.len();
    let _slots = pads.take(aux_count)?;
    let masked_auxiliary = transcript.receive_values(aux_count)?;
    let messages = MaskedMessages::<F>::default();
    let session = MaskedSession {
        pads,
        tape: MaskedReader::new(&messages),
    }
    .finish()?;
    let mut relation = ResidualRelation::new(layout.clone(), 1);
    Opening::append_prefix_rows(&prefix, &masked_auxiliary, &mut relation)?;
    Ok(PrefixReplay {
        transcript,
        prefix,
        session,
        relation,
    })
}

fn prove(seed: u8) -> Proof {
    let shape = &geometry().shape;
    let CommittedFixture {
        mut groups,
        hints,
        evaluations,
    } = geometry().commit(seed);
    let layout = count_layout(shape, &groups, evaluations.len());
    let prove_start = Instant::now();
    let mut transcript = prover_transcript::<TranscriptSponge>(&DOMAIN, &0u64);
    bind_groups(&mut transcript, &groups);
    let mut rng = OsRng;
    let (mut pads, _) = shape
        .commit_pads(&layout, &mut transcript, &mut rng)
        .unwrap();
    let evaluation_offset = transcript.narg_string().len();
    let (slots, masked_evaluations) = pads.mask(&evaluations).unwrap();
    transcript.send_values(&masked_evaluations);
    let prefix_offset = transcript.narg_string().len();
    set_claims(&mut groups, slots.start, &masked_evaluations);
    let prover_prefix = shape
        .prove_masked(groups.clone(), hints, &mut pads, &mut transcript)
        .unwrap();
    let auxiliary_offset = transcript.narg_string().len();
    let (_, masked_auxiliary) = pads.mask(prover_prefix.auxiliary()).unwrap();
    transcript.send_values(&masked_auxiliary);
    let tail_offset = transcript.narg_string().len();
    let replay = replay_prefix(shape, &layout, &groups, transcript.narg_string()).unwrap();
    replay.transcript.check_eof().unwrap();
    let (tail, _) = shape
        .prove_tail(
            prover_prefix,
            &replay.relation,
            pads,
            &mut transcript,
            &mut rng,
        )
        .unwrap();
    Proof {
        layout,
        groups,
        clear_evaluations: evaluations,
        masked_evaluations,
        narg: transcript.into_narg_string(),
        tail,
        evaluation_offset,
        prefix_offset,
        auxiliary_offset,
        tail_offset,
        prove_ms: prove_start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn baseline() -> &'static Proof {
    static PROOF: OnceLock<Proof> = OnceLock::new();
    PROOF.get_or_init(|| prove(7))
}

fn verify(proof: &Proof, narg: &[u8]) -> Result<(), ZkError> {
    let shape = &geometry().shape;
    let PrefixReplay {
        mut transcript,
        prefix,
        session,
        relation,
    } = replay_prefix(shape, &proof.layout, &proof.groups, narg)?;
    Opening::verify_tail(
        shape.verifier_shape(),
        &prefix,
        &relation,
        &session,
        &mut transcript,
    )?;
    transcript.check_eof()?;
    Ok(())
}

#[test]
#[expect(
    clippy::print_stderr,
    reason = "reports fixture size and timings with --nocapture"
)]
fn jolt_group_roundtrip() {
    let proof = baseline();
    let start = Instant::now();
    verify(proof, &proof.narg).unwrap();
    eprintln!(
        "Whiteout Jolt fixture: {} bytes, {:.2} ms prove, {:.2} ms verify",
        proof.narg.len(),
        proof.prove_ms,
        start.elapsed().as_secs_f64() * 1000.0,
    );
}

#[test]
fn tail_rejects_a_different_config() {
    let proof = baseline();
    let geometry = geometry();
    let setup = AkitaZkSetup::new_on_demand(
        AkitaZkFinalGroup::OneHotK256,
        AkitaZkConfig::new(2, 8, 256).unwrap(),
    )
    .unwrap();
    let changed_shape = setup.prepare_shape(&geometry.groups).unwrap();
    changed_shape.prepare_tail_prover(&proof.layout).unwrap();
    let PrefixReplay {
        mut transcript,
        prefix,
        session,
        relation,
    } = replay_prefix(&geometry.shape, &proof.layout, &proof.groups, &proof.narg).unwrap();
    assert!(Opening::verify_tail(
        changed_shape.verifier_shape(),
        &prefix,
        &relation,
        &session,
        &mut transcript
    )
    .is_err());
}

fn tamper_tail(proof: &Proof, change: impl FnOnce(&mut AkitaZkProof)) -> Vec<u8> {
    let mut tail = proof.tail.clone();
    change(&mut tail);
    let mut narg = proof.narg.split_at(proof.tail_offset).0.to_vec();
    let bytes = bincode::serde::encode_to_vec(&tail, bincode::config::standard()).unwrap();
    BytesMsg(bytes).write_narg(&mut narg);
    narg
}

#[test]
fn tampered_openings_reject() {
    let proof = baseline();
    for (name, offset) in [
        ("run salt", 0),
        ("pad commitment", 32),
        ("masked evaluation", proof.evaluation_offset),
        ("masked auxiliary value", proof.auxiliary_offset),
    ] {
        let mut narg = proof.narg.clone();
        *narg.get_mut(offset).unwrap() ^= 1;
        assert!(verify(proof, &narg).is_err(), "accepted changed {name}");
    }
    for (name, narg) in [
        (
            "y_Pi",
            tamper_tail(proof, |tail| {
                *tail.completion.packed_projection.first_mut().unwrap() ^= 1;
            }),
        ),
        (
            "B_z",
            tamper_tail(proof, |tail| {
                *tail.completion.packed_projection.last_mut().unwrap() ^= 1;
            }),
        ),
        (
            "sumcheck",
            tamper_tail(proof, |tail| {
                let round = tail
                    .completion
                    .fused_sumcheck
                    .round_polys
                    .first_mut()
                    .unwrap();
                let [constant, _, _] = round;
                *constant += F::one();
            }),
        ),
        (
            "completion opening",
            tamper_tail(proof, |tail| {
                *tail
                    .completion
                    .opening_proof
                    .proof_bytes
                    .first_mut()
                    .unwrap() ^= 1;
            }),
        ),
    ] {
        assert!(verify(proof, &narg).is_err(), "accepted changed {name}");
    }

    let shape = &geometry().shape;
    let PrefixReplay {
        mut transcript,
        prefix,
        session,
        mut relation,
    } = replay_prefix(shape, &proof.layout, &proof.groups, &proof.narg).unwrap();
    relation.layout.num_pads += 1;
    assert!(matches!(
        Opening::verify_tail(
            shape.verifier_shape(),
            &prefix,
            &relation,
            &session,
            &mut transcript
        ),
        Err(ZkError::InvalidLayout { .. })
    ));
}

#[test]
fn distinct_witnesses_have_independent_masked_prefixes() {
    let first = baseline();
    let second = prove(19);
    verify(first, &first.narg).unwrap();
    verify(&second, &second.narg).unwrap();
    assert_eq!(first.layout, second.layout);
    assert_ne!(first.clear_evaluations, second.clear_evaluations);
    assert_ne!(first.masked_evaluations, second.masked_evaluations);
    let evaluation_pads = |proof: &Proof| {
        proof
            .masked_evaluations
            .iter()
            .zip(&proof.clear_evaluations)
            .map(|(&masked, &clear)| masked - clear)
            .collect::<Vec<_>>()
    };
    assert_ne!(evaluation_pads(first), evaluation_pads(&second));
    let first_prefix = first
        .narg
        .get(first.prefix_offset..first.auxiliary_offset)
        .unwrap();
    let second_prefix = second
        .narg
        .get(second.prefix_offset..second.auxiliary_offset)
        .unwrap();
    assert_ne!(first_prefix, second_prefix);
}
