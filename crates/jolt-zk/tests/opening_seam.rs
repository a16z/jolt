#![expect(
    clippy::unwrap_used,
    reason = "integration tests fail on unexpected errors"
)]

use jolt_field::{CanonicalBytes, Fr, Ring};
use jolt_transcript::{
    protocol_tag, prover_transcript, verifier_transcript, Blake2b512, BytesMsg, ClaimDomain,
    FieldTranscript, ProverTranscript, VerifierState, TAG_BYTES,
};
use jolt_zk::masking::opening::{
    MaskedGroupClaim, MaskedGroupOpening, MaskedOpeningShape, PadPayload,
};
use jolt_zk::masking::{
    CommittedPads, CommittedPadsView, FinishedMaskedSession, MaskedMessages, MaskedReader,
    MaskedSession, OperandShapeDomain, PadLayout, ResidualRelation, ZkError,
};

const PROTOCOL: [u8; TAG_BYTES] = protocol_tag(b"jolt-zk/opening-seam-tests");
const LABEL: &[u8] = b"opening-seam";
const WORD_LEN: usize = 32;

struct StubOpening;

struct VerifiedPrefix {
    expected_auxiliary: usize,
}

impl MaskedGroupOpening<Fr> for StubOpening {
    type Sponge = Blake2b512;
    type Setup = ();
    type GroupCommitment = ();
    type Shape = usize;
    type Prefix = VerifiedPrefix;

    fn shape(_setup: &Self::Setup, groups: &MaskedOpeningShape) -> Result<Self::Shape, ZkError> {
        Ok(groups.num_polys)
    }

    fn receive_pads(
        shape: &Self::Shape,
        layout: PadLayout,
        transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<CommittedPadsView<PadPayload<Fr>>, ZkError> {
        CommittedPadsView::receive_payload(layout, *shape, transcript)
    }

    fn verify_masked<P>(
        shape: &Self::Shape,
        _groups: Vec<MaskedGroupClaim<Fr, Self::GroupCommitment>>,
        _pads: &mut CommittedPadsView<P>,
        _transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<Self::Prefix, ZkError> {
        Ok(VerifiedPrefix {
            expected_auxiliary: *shape,
        })
    }

    fn count_masked(
        shape: &Self::Shape,
        _groups: Vec<MaskedGroupClaim<Fr, Self::GroupCommitment>>,
        view: &mut CommittedPadsView<()>,
        _transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<OperandShapeDomain, ZkError> {
        let mut domain = OperandShapeDomain::new(view.used());
        for _ in 0..*shape {
            let _ = <OperandShapeDomain as ClaimDomain<Fr>>::define_auxiliary(&mut domain, None)?;
        }
        Ok(domain)
    }

    fn append_prefix_rows(
        prefix: &Self::Prefix,
        masked_auxiliary: &[Fr],
        relation: &mut ResidualRelation<Fr>,
    ) -> Result<(), ZkError> {
        if masked_auxiliary.len() != prefix.expected_auxiliary {
            return Err(ZkError::PadCountMismatch {
                scheduled: prefix.expected_auxiliary,
                used: masked_auxiliary.len(),
            });
        }
        if masked_auxiliary.len() > relation.layout.auxiliary.len() {
            return Err(ZkError::InvalidLayout {
                reason: "masked auxiliary slice extends past layout auxiliary range",
            });
        }
        Ok(())
    }

    fn verify_tail(
        _shape: &Self::Shape,
        _prefix: &Self::Prefix,
        relation: &ResidualRelation<Fr>,
        session: &FinishedMaskedSession<PadPayload<Fr>>,
        _transcript: &mut VerifierState<'_, Self::Sponge>,
    ) -> Result<(), ZkError> {
        if &relation.layout != session.pads().layout() {
            return Err(ZkError::InvalidLayout {
                reason: "relation layout differs from finished session pads",
            });
        }
        Ok(())
    }
}

fn send_payload(transcript: &mut impl ProverTranscript, payload: &[Fr]) {
    for value in payload {
        let mut bytes = [0u8; WORD_LEN];
        value.to_bytes_le(&mut bytes);
        transcript.send(&bytes);
    }
}

#[test]
fn external_opening_transfers_and_binds_pad_payload_once() {
    let layout = PadLayout::new(3, 1).unwrap();
    let pads = vec![
        Fr::from_u64(11),
        Fr::from_u64(22),
        Fr::from_u64(33),
        Fr::from_u64(44),
    ];
    let payload = PadPayload {
        payload: vec![Fr::from_u64(7), Fr::from_u64(19)],
    };

    let mut prover = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    let (committed, sent) =
        CommittedPads::commit_payload(layout.clone(), pads.clone(), &mut prover, |secret_pads| {
            assert_eq!(secret_pads, pads.as_slice());
            Ok((payload.clone(), ()))
        })
        .unwrap();
    assert_eq!(committed.pads(), pads.as_slice());
    assert_eq!(sent, payload);
    let prover_challenge: Fr = prover.challenge().unwrap();

    let mut verifier =
        verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), prover.narg_string());
    let view =
        StubOpening::receive_pads(&payload.payload.len(), layout.clone(), &mut verifier).unwrap();
    assert_eq!(view.layout(), &layout);
    assert_eq!(view.commitment(), &payload);
    let verifier_challenge: Fr = verifier.challenge().unwrap();
    verifier.check_eof().unwrap();
    assert_eq!(prover_challenge, verifier_challenge);

    // Matches a single `send_values` and a single unprefixed element-wise send on Blake2b512.
    let mut reference_values = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    reference_values.send_values(&payload.payload);
    assert_eq!(prover.narg_string(), reference_values.narg_string());
    let reference_values_challenge: Fr = reference_values.challenge().unwrap();
    assert_eq!(verifier_challenge, reference_values_challenge);

    let mut reference_elements = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    send_payload(&mut reference_elements, &payload.payload);
    assert_eq!(prover.narg_string(), reference_elements.narg_string());
    let reference_elements_challenge: Fr = reference_elements.challenge().unwrap();
    assert_eq!(verifier_challenge, reference_elements_challenge);

    let mut counting_view = CommittedPadsView::counting();
    let _base_pad = counting_view.take(1).unwrap();
    let mut counting_transcript =
        verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), &[]);
    let mut counted_domain =
        StubOpening::count_masked(&2, Vec::new(), &mut counting_view, &mut counting_transcript)
            .unwrap();
    let akita_aux_count = counted_domain.auxiliary_count();
    assert_eq!(akita_aux_count, 2);
    let _jolt_aux_slot =
        <OperandShapeDomain as ClaimDomain<Fr>>::define_auxiliary(&mut counted_domain, None)
            .unwrap();
    assert_eq!(counted_domain.auxiliary_count(), 3);
    let combined_layout = counted_domain.layout().unwrap();
    assert_eq!(combined_layout, PadLayout::new(1, 3).unwrap());

    let aux_messages = MaskedMessages {
        values: vec![
            Fr::from_u64(9),
            Fr::from_u64(1),
            Fr::from_u64(2),
            Fr::from_u64(3),
        ],
        nonces: Vec::new(),
    };
    let mut verifier_tail =
        verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), prover.narg_string());
    let mut tail_view = StubOpening::receive_pads(
        &payload.payload.len(),
        combined_layout.clone(),
        &mut verifier_tail,
    )
    .unwrap();
    let prefix =
        StubOpening::verify_masked(&2, Vec::new(), &mut tail_view, &mut verifier_tail).unwrap();
    let mut session = MaskedSession::new(tail_view, MaskedReader::new(&aux_messages));
    let _base_msg = session
        .channel(&mut verifier_tail)
        .receive_private(1)
        .unwrap();
    let (all_aux, _aux_slots) = session
        .channel(&mut verifier_tail)
        .receive_private(combined_layout.auxiliary.len())
        .unwrap();
    let finished = session.finish().unwrap();
    let mut matching_relation = ResidualRelation::new(combined_layout, 0);
    StubOpening::append_prefix_rows(&prefix, &all_aux[..akita_aux_count], &mut matching_relation)
        .unwrap();
    StubOpening::verify_tail(
        &2,
        &prefix,
        &matching_relation,
        &finished,
        &mut verifier_tail,
    )
    .unwrap();
}

#[test]
fn pad_transfers_validate_length_leave_transcript_untouched_and_poison_on_bad_wire() {
    let layout = PadLayout::new(2, 0).unwrap();

    // Length mismatch skips `commit` and leaves the transcript untouched.
    let mut prover = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    let mut untouched = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    let mut commit_called = false;
    let mismatch: Result<(CommittedPads<Fr, ()>, PadPayload<Fr>), ZkError> =
        CommittedPads::commit_payload(layout.clone(), vec![Fr::from_u64(1)], &mut prover, |_| {
            commit_called = true;
            Ok((
                PadPayload {
                    payload: vec![Fr::from_u64(99)],
                },
                (),
            ))
        });
    assert!(matches!(mismatch, Err(ZkError::InvalidLayout { .. })));
    assert!(!commit_called);
    assert_eq!(prover.narg_string(), &[] as &[u8]);
    assert_eq!(
        FieldTranscript::<Fr>::challenge(&mut prover).unwrap(),
        FieldTranscript::<Fr>::challenge(&mut untouched).unwrap(),
    );

    // A failing `commit` callback propagates its error and leaves the transcript untouched.
    let mut prover = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    let mut untouched = prover_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL));
    let failed_commit: Result<(CommittedPads<Fr, ()>, PadPayload<Fr>), ZkError> =
        CommittedPads::commit_payload(
            layout.clone(),
            vec![Fr::from_u64(1), Fr::from_u64(2)],
            &mut prover,
            |_| Err(ZkError::FoldOverflow { level: 7 }),
        );
    assert!(matches!(
        failed_commit,
        Err(ZkError::FoldOverflow { level: 7 })
    ));
    assert_eq!(prover.narg_string(), &[] as &[u8]);
    assert_eq!(
        FieldTranscript::<Fr>::challenge(&mut prover).unwrap(),
        FieldTranscript::<Fr>::challenge(&mut untouched).unwrap(),
    );

    // Truncated payload rejects with TranscriptRejected and poisons the verifier transcript.
    let mut truncated = verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), &[0u8; 8]);
    let failed_receive = StubOpening::receive_pads(&1, layout.clone(), &mut truncated);
    assert!(matches!(failed_receive, Err(ZkError::TranscriptRejected)));
    assert!(matches!(
        CommittedPadsView::<PadPayload<Fr>>::receive_payload(layout.clone(), 0, &mut truncated),
        Err(ZkError::TranscriptRejected)
    ));
    assert!(truncated.check_eof().is_err());

    // Non-canonical field element rejects with TranscriptRejected and poisons the transcript.
    let mut non_canonical =
        verifier_transcript::<Blake2b512>(&PROTOCOL, &BytesMsg(LABEL), &[0xFFu8; WORD_LEN]);
    let failed_non_canonical = StubOpening::receive_pads(&1, layout.clone(), &mut non_canonical);
    assert!(matches!(
        failed_non_canonical,
        Err(ZkError::TranscriptRejected)
    ));
    assert!(matches!(
        CommittedPadsView::<PadPayload<Fr>>::receive_payload(layout, 0, &mut non_canonical),
        Err(ZkError::TranscriptRejected)
    ));
    assert!(non_canonical.check_eof().is_err());
}
