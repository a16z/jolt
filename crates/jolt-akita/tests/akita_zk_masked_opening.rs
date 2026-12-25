#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and proof assertions"
)]

use std::{
    fs,
    path::Path,
    sync::{Arc, OnceLock},
};

use akita_error::AkitaError;
use akita_params::zk::AkitaZkConfig;
use akita_transcript::TranscriptSponge;
use akita_types::sample_akita_setup_seed;
use akita_zk::{zk_schedule_manifest::AkitaZkScheduleManifest, Q128Profile};
use jolt_akita::{
    zk::{
        generate_zk_schedules, AkitaZkFinalGroup, AkitaZkOpening, AkitaZkProof,
        AkitaZkScheduleArtifacts, AkitaZkSetup, AkitaZkShape, AkitaZkVerifierSetup,
        AkitaZkVerifierShape, CompletionMode, ZkScheduleCase, ZkScheduleGroup,
    },
    AkitaCommitment, AkitaField as F, AkitaProverHint, AkitaVerifierTranscript, AKITA_ONE_HOT_K256,
};
use jolt_akita_verifier::zk::{
    opening::MAX_TAIL_BYTES,
    zk_schedule_artifacts::{MANIFEST_FILE, PREFIXES_FILE},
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
    log_t: usize,
    groups: MaskedOpeningShape,
    digests: [[u8; 32]; 2],
}

fn geometry() -> &'static Geometry {
    static GEOMETRY: OnceLock<Geometry> = OnceLock::new();
    GEOMETRY.get_or_init(|| {
        let setup = AkitaZkSetup::new_on_demand(
            AkitaZkFinalGroup::OneHotK256,
            AkitaZkConfig::new(2, 7, 256).unwrap(),
            CompletionMode::Direct,
        )
        .unwrap();
        Geometry::new(LOG_T, &setup)
    })
}

struct CommittedFixture {
    groups: Vec<Group>,
    hints: Vec<AkitaProverHint>,
    evaluations: Vec<F>,
}

impl Geometry {
    fn new(log_t: usize, setup: &AkitaZkSetup) -> Self {
        let log_k_chunk = AKITA_ONE_HOT_K256.ilog2() as usize;
        let chunks = log_t.div_ceil(log_k_chunk);
        let trace = ONE_HOT_TRACE_LAYOUT
            .plan(&OneHotTraceShape {
                ra_layout: JoltRaPolynomialLayout::new(16, chunks, chunks).unwrap(),
                log_t,
                log_k_chunk,
            })
            .unwrap();
        let fused = FusedIncLayout::new(log_t);
        let groups = MaskedOpeningShape {
            precommitted: vec![PrecommittedShape {
                num_vars: fused.num_vars(),
                source: DenseSource::Bounded,
            }],
            num_vars: trace.num_vars(),
            num_polys: trace.ids().len(),
        };
        Self {
            log_t,
            shape: setup.prepare_shape(&groups).unwrap(),
            groups,
            digests: [fused.layout_digest(), trace.layout_digest()],
        }
    }

    fn public_layout(&self, shape: &Arc<AkitaZkVerifierShape>) -> PadLayout {
        let groups = self
            .digests
            .iter()
            .enumerate()
            .map(|(index, &digest)| {
                let commitment = shape.counting_commitment(index, digest).unwrap();
                Group {
                    point: vec![F::zero(); commitment.num_vars()],
                    commitment,
                    evaluations: vec![],
                }
            })
            .collect::<Vec<_>>();
        count_layout(
            shape,
            &groups,
            self.groups.num_polys + self.groups.precommitted.len(),
        )
    }

    fn schedule_case(&self, cut: u32) -> ZkScheduleCase {
        let layout = self.public_layout(self.shape.verifier_shape());
        ZkScheduleCase::from_layout(ZkScheduleGroup::OneHotK256, cut, &self.groups, &layout)
    }

    fn commit(&self, seed: u8) -> CommittedFixture {
        let fused_layout = FusedIncLayout::new(self.log_t);
        let active = 1usize << self.log_t;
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
        let (cycle_point, _) = trace_point.split_at(self.log_t);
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

fn count_layout(shape: &Arc<AkitaZkVerifierShape>, groups: &[Group], claims: usize) -> PadLayout {
    let mut groups = groups.to_vec();
    let mut pads = CommittedPadsView::counting();
    let slots = pads.take(claims).unwrap();
    set_claims(&mut groups, slots.start, &vec![F::zero(); claims]);
    let mut transcript = verifier_transcript::<TranscriptSponge>(&DOMAIN, &0u64, &[]);
    Opening::count_masked(shape, groups, &mut pads, &mut transcript)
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
    shape: &Arc<AkitaZkVerifierShape>,
    layout: &PadLayout,
    groups: &[Group],
    narg: &'a [u8],
) -> Result<PrefixReplay<'a>, ZkError> {
    let mut transcript = verifier_transcript::<TranscriptSponge>(&DOMAIN, &0u64, narg);
    bind_groups(&mut transcript, groups);
    let mut pads = Opening::receive_pads(shape, layout.clone(), &mut transcript)?;
    let claims = groups
        .iter()
        .map(|group| group.commitment.poly_count())
        .sum();
    let slots = pads.take(claims)?;
    let masked = transcript.receive_values(claims)?;
    let mut groups = groups.to_vec();
    set_claims(&mut groups, slots.start, &masked);
    let prefix = Opening::verify_masked(shape, groups, &mut pads, &mut transcript)?;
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

fn prove(geometry: &Geometry, seed: u8) -> Proof {
    let shape = &geometry.shape;
    let CommittedFixture {
        mut groups,
        hints,
        evaluations,
    } = geometry.commit(seed);
    let layout = count_layout(shape.verifier_shape(), &groups, evaluations.len());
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
    let replay = replay_prefix(
        shape.verifier_shape(),
        &layout,
        &groups,
        transcript.narg_string(),
    )
    .unwrap();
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
    }
}

fn baseline() -> &'static Proof {
    static PROOF: OnceLock<Proof> = OnceLock::new();
    PROOF.get_or_init(|| prove(geometry(), 7))
}

fn verify(proof: &Proof, narg: &[u8]) -> Result<(), ZkError> {
    verify_with(
        geometry().shape.verifier_shape(),
        &proof.layout,
        &proof.groups,
        narg,
    )
}

fn verify_with(
    shape: &Arc<AkitaZkVerifierShape>,
    layout: &PadLayout,
    groups: &[Group],
    narg: &[u8],
) -> Result<(), ZkError> {
    let PrefixReplay {
        mut transcript,
        prefix,
        session,
        relation,
    } = replay_prefix(shape, layout, groups, narg)?;
    Opening::verify_tail(shape, &prefix, &relation, &session, &mut transcript)?;
    transcript.check_eof()?;
    Ok(())
}

#[test]
fn jolt_group_roundtrip() {
    let proof = baseline();
    verify(proof, &proof.narg).unwrap();
}

#[test]
fn tail_rejects_a_different_config() {
    let proof = baseline();
    let geometry = geometry();
    for (digits, mode) in [(8, CompletionMode::Direct), (7, CompletionMode::Offload)] {
        let setup = AkitaZkSetup::new_on_demand(
            AkitaZkFinalGroup::OneHotK256,
            AkitaZkConfig::new(2, digits, 256).unwrap(),
            mode,
        )
        .unwrap();
        let changed_shape = setup.prepare_shape(&geometry.groups).unwrap();
        changed_shape.prepare_tail_prover(&proof.layout).unwrap();
        let PrefixReplay {
            mut transcript,
            prefix,
            session,
            relation,
        } = replay_prefix(
            geometry.shape.verifier_shape(),
            &proof.layout,
            &proof.groups,
            &proof.narg,
        )
        .unwrap();
        assert!(Opening::verify_tail(
            changed_shape.verifier_shape(),
            &prefix,
            &relation,
            &session,
            &mut transcript
        )
        .is_err());
    }
}

fn generate_fixture(directory: &Path) {
    let config = AkitaZkConfig::new(3, 7, 256).unwrap();
    let mut cases = vec![
        geometry().schedule_case(2),
        ZkScheduleCase::opening_only(
            ZkScheduleGroup::OneHotK16,
            2,
            &MaskedOpeningShape {
                num_vars: 16,
                num_polys: 39,
                precommitted: geometry().groups.precommitted.clone(),
            },
        ),
    ];
    for cut in [2, 3] {
        let setup = AkitaZkSetup::new_on_demand(
            AkitaZkFinalGroup::OneHotK256,
            AkitaZkConfig::new(cut, 7, 256).unwrap(),
            CompletionMode::Direct,
        )
        .unwrap();
        cases.push(Geometry::new(14, &setup).schedule_case(cut));
    }
    let inputs = serde_json::to_vec(&cases).unwrap();
    for mode in [CompletionMode::Direct, CompletionMode::Offload] {
        generate_zk_schedules(
            directory,
            config,
            serde_json::from_slice(&inputs).unwrap(),
            mode,
        )
        .unwrap();
    }
}

#[test]
fn file_backed_openings_bind_the_selected_cut_and_completion_mode() {
    let directory = std::env::temp_dir().join(format!("jolt-whiteout-{}", std::process::id()));
    fs::create_dir(&directory).unwrap();
    generate_fixture(&directory);
    let load = |cut, mode| {
        let config = AkitaZkConfig::new(cut, 7, 256).unwrap();
        Arc::new(AkitaZkScheduleArtifacts::from_directory(&directory, config, mode).unwrap())
    };
    let family = AkitaZkFinalGroup::OneHotK256;
    for (log_t, mode, other_mode) in [
        (LOG_T, CompletionMode::Offload, CompletionMode::Direct),
        (14, CompletionMode::Direct, CompletionMode::Offload),
    ] {
        let setup = AkitaZkSetup::from_zk_schedule_artifacts(family, load(2, mode));
        let prover = Geometry::new(log_t, &setup);
        let proof = prove(&prover, 7);
        for (cut, requested, accepts) in [
            (2, mode, true),
            (3, mode, log_t == LOG_T),
            (2, other_mode, false),
        ] {
            let verifier =
                AkitaZkVerifierSetup::from_zk_schedule_artifacts(family, load(cut, requested));
            assert!(Opening::shape(&verifier, &prover.groups).is_err());
            let shape = verifier.prepare_shape(&prover.groups).unwrap();
            assert!(matches!(
                verify_with(&shape, &proof.layout, &proof.groups, &proof.narg),
                Err(ZkError::InvalidLayout { .. })
            ));
            let layout = prover.public_layout(&shape);
            for _ in 0..2 {
                let shape = verifier.prepare_shape(&prover.groups).unwrap();
                shape.prepare_tail(&layout).unwrap();
                let result = verify_with(&shape, &layout, &proof.groups, &proof.narg);
                assert_eq!(
                    result.is_ok(),
                    accepts,
                    "log_t={log_t}, cut={cut}, mode={requested:?}: {result:?}"
                );
            }
        }
    }

    let mode = CompletionMode::Direct;
    let config = AkitaZkConfig::new(3, 7, 256).unwrap();
    let path = directory.join(MANIFEST_FILE);
    let mut manifest = AkitaZkScheduleManifest::from_artifact_bytes::<Q128Profile>(
        &fs::read(&path).unwrap(),
        &sample_akita_setup_seed(),
        mode.policy_binding(&fs::read(directory.join(PREFIXES_FILE)).unwrap()),
        config,
    )
    .unwrap();
    for entry in &mut manifest.tails {
        entry.tail_digest[0] ^= 1;
    }
    fs::write(path, manifest.to_artifact_bytes().unwrap()).unwrap();
    let verifier = AkitaZkVerifierSetup::from_zk_schedule_artifacts(family, load(2, mode));
    let shape = verifier.prepare_shape(&geometry().groups).unwrap();
    let layout = geometry().public_layout(&shape);
    assert!(matches!(
        shape.prepare_tail(&layout),
        Err(ZkError::Whiteout(error)) if matches!(
            error.downcast_ref::<AkitaError>(),
            Some(AkitaError::InvalidSetup(_))
        )
    ));
    fs::remove_dir_all(directory).unwrap();
}

fn tamper_tail(proof: &Proof, change: impl FnOnce(&mut AkitaZkProof)) -> Vec<u8> {
    let mut tail = proof.tail.clone();
    change(&mut tail);
    let bytes = bincode::serde::encode_to_vec(&tail, bincode::config::standard()).unwrap();
    frame_tail(proof, bytes)
}

fn frame_tail(proof: &Proof, bytes: Vec<u8>) -> Vec<u8> {
    let mut narg = proof.narg.split_at(proof.tail_offset).0.to_vec();
    BytesMsg(bytes).write_narg(&mut narg);
    narg
}

#[test]
fn tail_requires_exact_frame_and_proof_lengths() {
    let proof = baseline();
    let mut bytes =
        bincode::serde::encode_to_vec(&proof.tail, bincode::config::standard()).unwrap();
    let truncated = bytes.split_at(bytes.len() - 1).0.to_vec();
    assert!(matches!(
        verify(proof, &frame_tail(proof, truncated)),
        Err(ZkError::TranscriptRejected)
    ));
    bytes.push(0);
    assert!(matches!(
        verify(proof, &frame_tail(proof, bytes)),
        Err(ZkError::TranscriptRejected)
    ));

    let mut oversized = Vec::with_capacity(proof.tail_offset + 8 + MAX_TAIL_BYTES + 1);
    oversized.extend_from_slice(proof.narg.split_at(proof.tail_offset).0);
    oversized.extend_from_slice(&(MAX_TAIL_BYTES as u64 + 1).to_le_bytes());
    oversized.resize(oversized.len() + MAX_TAIL_BYTES + 1, 0);
    assert!(matches!(
        verify(proof, &oversized),
        Err(ZkError::TranscriptRejected)
    ));

    let mut narg = proof.narg.clone();
    narg.push(0);
    assert!(verify(proof, &narg).is_err());
    narg.truncate(proof.narg.len() - 1);
    assert!(verify(proof, &narg).is_err());
}

#[test]
fn tampered_openings_reject() {
    let proof = baseline();
    let shape = geometry().shape.verifier_shape();
    let mut changed = proof.groups.clone();
    changed[0].point[0] += F::one();
    assert!(verify_with(shape, &proof.layout, &changed, &proof.narg).is_err());
    let mut changed = proof.groups.clone();
    changed[0].commitment.num_vars += 1;
    assert!(matches!(
        shape.validate_groups(&changed),
        Err(ZkError::InvalidRelation { .. })
    ));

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

    let PrefixReplay {
        mut transcript,
        prefix,
        session,
        mut relation,
    } = replay_prefix(shape, &proof.layout, &proof.groups, &proof.narg).unwrap();
    relation.layout.num_pads += 1;
    assert!(matches!(
        Opening::verify_tail(shape, &prefix, &relation, &session, &mut transcript),
        Err(ZkError::InvalidLayout { .. })
    ));
}

#[test]
fn distinct_witnesses_have_independent_masked_prefixes() {
    let first = baseline();
    let second = prove(geometry(), 19);
    verify(first, &first.narg).unwrap();
    verify(&second, &second.narg).unwrap();
    assert_eq!(first.layout, second.layout);
    let mut changed = first.groups.clone();
    changed[0]
        .commitment
        .clone_from(&second.groups[0].commitment);
    let shape = geometry().shape.verifier_shape();
    assert!(verify_with(shape, &first.layout, &changed, &first.narg).is_err());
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
