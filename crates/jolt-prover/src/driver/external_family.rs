#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "the fixture asserts successful test operations and rejects unexpected witness requests"
)]

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use thiserror::Error;
use tracing::span::{Attributes, Id, Record};
use tracing::{Event as TraceEvent, Metadata, Subscriber};

use super::StageProver;
use crate::ProverError;
use jolt_claims::protocols::jolt::{
    JoltChallengeId, JoltDerivedId, JoltExpr, JoltOpeningId, JoltRelationId, JoltVirtualPolynomial,
};
use jolt_claims::{constant, opening, InputClaims, NoChallenges, OutputClaims, SymbolicSumcheck};
use jolt_field::{Fr, JoltField, Ring};
use jolt_kernels::{
    BoxedSumcheckGroup, KernelContext, KernelError, PrepareKernel, ProofSession, ProverInputs,
    SumcheckGroup, SumcheckKernel, SumcheckKernelError,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{
    ClearSumcheckRecorder, FinishWork, GroupMemberInput, GroupedRounds, ProveRounds, RoundGroupKey,
    RoundGroupMember, RoundScheduler, RoundTarget, RoundWork, SequentialRounds, SumcheckError,
    SumcheckProof,
};
use jolt_transcript::{protocol_tag, prover_transcript, Keccak, ProverState};
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::VerifierError;
use jolt_witness::{JoltWitnessPlane, RowSource, WitnessError};

use jolt_claims::protocols::jolt::{JoltCommittedPolynomial, JoltPolynomialId};
use jolt_program::preprocess::JoltProgramPreprocessing;
use jolt_witness::{ChunkVisitor, JoltWitnessOracle, ProgramSource, Shape};

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
struct Empty<C> {
    #[opening(RamAddress, from = SpartanOuter)]
    unused: Option<C>,
}

// The two external relations use existing opening IDs to exercise the generated
// driver's public interface without extending the verifier's ID types.
macro_rules! relation {
    ($name:ident, $symbolic:ident, $outputs:ident, $id:ident, $poly:ident, $slot:literal) => {
        #[derive(
            Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, OutputClaims,
        )]
        #[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
        #[relation($id)]
        struct $outputs<C> {
            #[opening($poly)]
            value: C,
        }

        #[derive(Clone)]
        struct $symbolic;

        impl SymbolicSumcheck for $symbolic {
            type RelationId = JoltRelationId;
            type OpeningId = JoltOpeningId;
            type DerivedId = JoltDerivedId;
            type ChallengeId = JoltChallengeId;
            type Shape = ();
            type Challenges<F> = NoChallenges<F>;
            type Inputs<C> = Empty<C>;
            type Outputs<C> = $outputs<C>;

            fn new((): ()) -> Self {
                Self
            }

            fn id() -> JoltRelationId {
                JoltRelationId::$id
            }

            fn rounds(&self) -> usize {
                1
            }

            fn degree(&self) -> usize {
                1
            }

            fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
                let [at_zero, at_one] = TABLES[$slot];
                constant(F::from_u64(at_zero) + F::from_u64(at_one))
            }

            fn output_expression<F: Ring>(&self) -> JoltExpr<F> {
                opening(JoltOpeningId::virtual_polynomial(
                    JoltVirtualPolynomial::$poly,
                    Self::id(),
                ))
            }
        }

        #[derive(Clone)]
        struct $name<F>($symbolic, PhantomData<F>);

        impl<F: JoltField> ConcreteSumcheck<F> for $name<F> {
            type Symbolic = $symbolic;

            fn symbolic(&self) -> &$symbolic {
                &self.0
            }

            fn derive_opening_points(
                &self,
                point: &[F],
                _inputs: &Empty<Vec<F>>,
            ) -> Result<$outputs<Vec<F>>, VerifierError> {
                Ok($outputs {
                    value: point.to_vec(),
                })
            }
        }

        impl PrepareKernel<Fr, $name<Fr>> for Registry {
            fn prepare(
                &self,
                _session: &mut ProofSession,
                _witness: &dyn JoltWitnessPlane<Fr>,
                _inputs: ProverInputs<'_, Fr, $name<Fr>>,
            ) -> Result<Box<dyn SumcheckKernel<Fr, Relation = $name<Fr>>>, KernelError<Fr>> {
                self.events
                    .step(Event::Prepare($slot))
                    .map_err(SumcheckError::backend)?;
                Ok(Box::new(Member::<$name<Fr>> {
                    key: self.key.clone(),
                    group: ($slot == 0).then(|| Group::new(self.key.clone(), self.events.clone())),
                    slot: $slot,
                    value: None,
                    events: self.events.clone(),
                    relation: PhantomData,
                }))
            }
        }

        impl SumcheckKernel<Fr> for Member<$name<Fr>> {
            type Relation = $name<Fr>;

            fn output_claims(
                &mut self,
                _inputs: &Empty<Fr>,
            ) -> Result<$outputs<Fr>, SumcheckKernelError<Fr>> {
                self.events.step(Event::Extract($slot)).map_err(|_| {
                    SumcheckKernelError::InvariantViolation {
                        reason: EXTRACT_FAILURE,
                    }
                })?;
                Ok($outputs {
                    value: self
                        .value
                        .ok_or(SumcheckKernelError::NotFullyBound { remaining: 1 })?,
                })
            }

            fn take_round_group(
                &mut self,
                _session: &mut ProofSession,
            ) -> Result<Option<BoxedSumcheckGroup<Fr>>, KernelError<Fr>> {
                self.events
                    .step(Event::Take($slot))
                    .map_err(SumcheckError::backend)?;
                let group = self.group.take();
                if group.is_some() {
                    self.events
                        .step(Event::Transfer)
                        .map_err(SumcheckError::backend)?;
                }
                Ok(group.map(|group| Box::new(group) as BoxedSumcheckGroup<Fr>))
            }

            fn park_residue(self: Box<Self>, _session: &mut ProofSession) {
                self.events.record(Event::ParkMember($slot));
            }
        }
    };
}

relation!(Left, LeftSymbolic, LeftOutputs, RamRafEvaluation, RamRa, 0);
relation!(
    Right,
    RightSymbolic,
    RightOutputs,
    RegistersValEvaluation,
    RdWa,
    1
);

#[derive(SumcheckBatch)]
struct AffineSumchecks<F: JoltField> {
    left: Left<F>,
    right: Option<Right<F>>,
}

affine_sumchecks_members!(impl_stage_prover);

const TABLES: [[u64; 2]; 2] = [[1, 3], [2, 5]];

fn affine_value(slot: usize, point: Fr) -> Fr {
    let [at_zero, at_one] = TABLES[slot].map(Fr::from_u64);
    at_zero + (at_one - at_zero) * point
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Event {
    Prepare(usize),
    Take(usize),
    Transfer,
    Configure,
    GroupRound,
    Acknowledge(usize),
    GroupFinish,
    Finish(usize),
    Extract(usize),
    ParkGroup,
    ParkMember(usize),
    DropGroup,
    DropMember(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error("injected failure at {0:?}")]
struct Injected(Event);

const EXTRACT_FAILURE: &str = "injected claim extraction failure";

#[derive(Clone, Default)]
struct Events {
    log: Arc<Mutex<EventLog>>,
    fault: Option<Event>,
}

#[derive(Default)]
struct EventLog {
    recorded: Vec<(Event, Vec<&'static str>)>,
    span_names: Vec<&'static str>,
    active_spans: Vec<&'static str>,
}

impl Events {
    fn record(&self, event: Event) {
        let mut log = self.log.lock().unwrap();
        let spans = log.active_spans.clone();
        log.recorded.push((event, spans));
    }

    fn step(&self, event: Event) -> Result<(), Injected> {
        self.record(event);
        if self.fault == Some(event) {
            return Err(Injected(event));
        }
        Ok(())
    }
}

impl EventLog {
    fn position(&self, event: Event) -> usize {
        self.recorded.iter().position(|(e, _)| *e == event).unwrap()
    }

    fn count(&self, event: Event) -> usize {
        self.recorded.iter().filter(|(e, _)| *e == event).count()
    }

    fn assert_dropped(&self, prepared_members: usize) {
        assert_eq!(self.count(Event::DropGroup), 1);
        for slot in 0..TABLES.len() {
            assert_eq!(
                self.count(Event::DropMember(slot)),
                usize::from(slot < prepared_members),
            );
        }
    }

    fn assert_span(&self, label: &str, event: Event) {
        let enclosed: Vec<_> = self
            .recorded
            .iter()
            .filter(|(_, spans)| spans.contains(&label))
            .map(|(event, _)| *event)
            .collect();
        assert_eq!(enclosed, [event], "{label}");
    }
}

impl Subscriber for Events {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, attrs: &Attributes<'_>) -> Id {
        let mut log = self.log.lock().unwrap();
        log.span_names.push(attrs.metadata().name());
        Id::from_u64(log.span_names.len() as u64)
    }

    fn record(&self, _span: &Id, _values: &Record<'_>) {}

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, _event: &TraceEvent<'_>) {}

    fn enter(&self, span: &Id) {
        let mut log = self.log.lock().unwrap();
        let name = log.span_names[span.into_u64() as usize - 1];
        log.active_spans.push(name);
    }

    fn exit(&self, _span: &Id) {
        let _ = self.log.lock().unwrap().active_spans.pop();
    }
}

#[derive(Default)]
struct Registry {
    key: RoundGroupKey,
    events: Events,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Group {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    key: RoundGroupKey,
    weights: Vec<(usize, Fr)>,
    final_point: Option<Fr>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    events: Events,
}

impl Group {
    fn new(key: RoundGroupKey, events: Events) -> Self {
        Self {
            key,
            weights: Vec::new(),
            final_point: None,
            events,
        }
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        self.events.record(Event::DropGroup);
    }
}

impl GroupedRounds<Fr> for Group {
    fn key(&self) -> &RoundGroupKey {
        &self.key
    }

    fn configure(&mut self, members: &[GroupMemberInput<Fr>]) -> Result<(), SumcheckError<Fr>> {
        self.events
            .step(Event::Configure)
            .map_err(SumcheckError::backend)?;
        self.weights.extend(
            members
                .iter()
                .map(|member| (member.slot, member.coefficient)),
        );
        Ok(())
    }

    fn prove_round(
        &mut self,
        bind: Option<Fr>,
        round: usize,
        _previous_claim: Fr,
    ) -> Result<UnivariatePoly<Fr>, SumcheckError<Fr>> {
        assert_eq!((bind, round), (None, 0));
        self.events
            .step(Event::GroupRound)
            .map_err(SumcheckError::backend)?;
        let [at_zero, at_one] = [0, 1].map(|point| {
            self.weights
                .iter()
                .map(|&(slot, weight)| weight * Fr::from_u64(TABLES[slot][point]))
                .sum::<Fr>()
        });
        Ok(UnivariatePoly::new(vec![at_zero, at_one - at_zero]))
    }

    fn finish_rounds(&mut self, bind: Fr) -> Result<(), SumcheckError<Fr>> {
        self.events
            .step(Event::GroupFinish)
            .map_err(SumcheckError::backend)?;
        self.final_point = Some(bind);
        Ok(())
    }

    fn final_native_claim(&self, slot: usize) -> Result<Fr, SumcheckError<Fr>> {
        Ok(affine_value(slot, self.final_point.unwrap()))
    }
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct GroupResidue(Vec<Fr>);

impl SumcheckGroup<Fr> for Group {
    fn park_residue(self: Box<Self>, session: &mut ProofSession) {
        self.events.record(Event::ParkGroup);
        session.park(GroupResidue(
            self.weights
                .iter()
                .map(|&(slot, _)| self.final_native_claim(slot).unwrap())
                .collect(),
        ));
    }
}

#[cfg_attr(
    feature = "allocative",
    derive(allocative::Allocative),
    allocative(bound = "")
)]
struct Member<R> {
    #[cfg_attr(feature = "allocative", allocative(skip))]
    key: RoundGroupKey,
    group: Option<Group>,
    slot: usize,
    value: Option<Fr>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    events: Events,
    relation: PhantomData<fn() -> R>,
}

impl<R> Drop for Member<R> {
    fn drop(&mut self) {
        self.events.record(Event::DropMember(self.slot));
    }
}

impl<R> ProveRounds<Fr> for Member<R> {
    fn num_rounds(&self) -> usize {
        1
    }

    fn round_group(&self) -> Option<RoundGroupMember> {
        Some(RoundGroupMember {
            key: self.key.clone(),
            slot: self.slot,
        })
    }

    fn prove_round(
        &mut self,
        _bind: Option<Fr>,
        _round: usize,
        _previous_claim: Fr,
    ) -> Result<UnivariatePoly<Fr>, SumcheckError<Fr>> {
        Err(SumcheckError::UnsupportedGroupAcknowledgement)
    }

    fn finish_rounds(&mut self, _bind: Fr) -> Result<(), SumcheckError<Fr>> {
        Err(SumcheckError::UnsupportedGroupAcknowledgement)
    }

    fn accept_group_round(
        &mut self,
        bind: Option<Fr>,
        round: usize,
    ) -> Result<(), SumcheckError<Fr>> {
        assert_eq!((bind, round), (None, 0));
        self.events.record(Event::Acknowledge(self.slot));
        Ok(())
    }

    fn accept_group_finish(&mut self, bind: Fr) -> Result<(), SumcheckError<Fr>> {
        self.events.record(Event::Finish(self.slot));
        self.value = Some(affine_value(self.slot, bind));
        Ok(())
    }
}

struct NoWitness;

const UNAVAILABLE: WitnessError = WitnessError::UnavailableView {
    label: "external affine fixture",
};

impl JoltWitnessOracle<Fr> for NoWitness {
    fn shape(&self, _id: JoltPolynomialId) -> Result<Shape, WitnessError> {
        Err(UNAVAILABLE)
    }

    fn oracle_table(&self, _id: JoltPolynomialId) -> Result<Vec<Fr>, WitnessError> {
        Err(UNAVAILABLE)
    }

    fn committed_order(&self) -> Result<Vec<JoltCommittedPolynomial>, WitnessError> {
        Err(UNAVAILABLE)
    }
}

impl RowSource for NoWitness {
    fn visit_chunks(
        &self,
        _range: Range<usize>,
        _chunk_size: usize,
        _visitor: &mut ChunkVisitor<'_>,
    ) -> Result<(), WitnessError> {
        Err(UNAVAILABLE)
    }
}

impl ProgramSource for NoWitness {
    fn program_preprocessing(&self) -> &JoltProgramPreprocessing {
        panic!("affine fixture has no program")
    }
}

fn transcript() -> ProverState<Keccak> {
    prover_transcript::<Keccak>(&protocol_tag(b"external-grouped-stage"), b"")
}

fn stage() -> AffineSumchecks<Fr> {
    AffineSumchecks {
        left: Left(LeftSymbolic, PhantomData),
        right: Some(Right(RightSymbolic, PhantomData)),
    }
}

#[test]
fn grouped_stage_verifies_and_parks_the_owner_before_members() {
    let stage = stage();
    let mut prover = transcript();
    let inputs = AffineInputClaims {
        left: Empty::default(),
        right: Some(Empty::default()),
    };
    let points = stage.empty_input_points();
    let challenges = stage.draw_challenges(&mut prover).unwrap();
    let registry = Registry::default();
    let mut context = KernelContext::new(&registry, NoWitness, ProofSession::default());
    let proved = tracing::subscriber::with_default(registry.events.clone(), || {
        stage.prove(
            &mut context,
            &mut SequentialRounds,
            &inputs,
            &points,
            &challenges,
            ClearSumcheckRecorder::new(),
            &mut prover,
        )
    })
    .unwrap();

    let mut verifier = transcript();
    let challenges = stage.draw_challenges(&mut verifier).unwrap();
    let proof = SumcheckProof::<Fr, Fr>::from(proved.recorded.proof);
    let verified_points = stage
        .verify_clear(
            &inputs,
            &points,
            &challenges,
            &proved.output_claims,
            &proof,
            &mut verifier,
            0,
        )
        .unwrap();
    stage.append_output_claims(&mut verifier, &proved.output_claims);

    assert_eq!(verified_points.left.value, proved.output_points.left.value);
    assert_eq!(verified_points.right, proved.output_points.right);
    let point = verified_points.left.value[0];
    let expected = TABLES
        .iter()
        .map(|&[at_zero, at_one]| {
            let at_zero = Fr::from_u64(at_zero);
            let at_one = Fr::from_u64(at_one);
            at_zero * (Fr::from_u64(1) - point) + at_one * point
        })
        .collect::<Vec<_>>();
    assert_eq!(proved.output_claims.left.value, expected[0]);
    assert_eq!(proved.output_claims.right.unwrap().value, expected[1]);
    assert_eq!(
        context.session().state::<GroupResidue>(),
        Some(&GroupResidue(expected))
    );
    assert_eq!(
        prover.verifier_message::<[u8; 32]>(),
        verifier.verifier_message::<[u8; 32]>()
    );

    let events = registry.events.log.lock().unwrap();
    let boundaries: &[&[Event]] = &[
        &[Event::Prepare(0), Event::Prepare(1)],
        &[Event::Take(0), Event::Transfer, Event::Take(1)],
        &[Event::Configure],
        &[Event::GroupRound],
        &[Event::Acknowledge(0), Event::Acknowledge(1)],
        &[Event::GroupFinish],
        &[Event::Finish(0), Event::Finish(1)],
        &[Event::Extract(0), Event::Extract(1)],
        &[Event::ParkGroup],
        &[Event::ParkMember(0), Event::ParkMember(1)],
    ];
    for pair in boundaries.windows(2) {
        for &before in pair[0] {
            for &after in pair[1] {
                assert!(
                    events.position(before) < events.position(after),
                    "{before:?} before {after:?}"
                );
            }
        }
    }
    events.assert_dropped(2);
    for (label, event) in [
        ("Affine::group_round", Event::GroupRound),
        ("Left::prove_round", Event::Acknowledge(0)),
        ("Right::prove_round", Event::Acknowledge(1)),
        ("Affine::group_finish", Event::GroupFinish),
        ("Left::finish_rounds", Event::Finish(0)),
        ("Right::finish_rounds", Event::Finish(1)),
    ] {
        events.assert_span(label, event);
    }
}

#[test]
fn grouped_stage_failures_drop_owned_groups_and_members_without_parking() {
    let stage = stage();
    let points = stage.empty_input_points();
    let inputs = AffineInputClaims {
        left: Empty::default(),
        right: Some(Empty::default()),
    };
    for (fault, preceding, prepared_members) in [
        (Event::Prepare(1), Event::Prepare(0), 1),
        (Event::Take(0), Event::Prepare(1), 2),
        (Event::Transfer, Event::Take(0), 2),
        (Event::Take(1), Event::Transfer, 2),
        (Event::Configure, Event::Take(1), 2),
        (Event::GroupRound, Event::Configure, 2),
        (Event::GroupFinish, Event::GroupRound, 2),
        (Event::Extract(1), Event::Extract(0), 2),
    ] {
        let mut prover = transcript();
        let challenges = stage.draw_challenges(&mut prover).unwrap();
        let registry = Registry {
            events: Events {
                fault: Some(fault),
                ..Events::default()
            },
            ..Registry::default()
        };
        let mut context = KernelContext::new(&registry, NoWitness, ProofSession::default());
        let result = stage.prove(
            &mut context,
            &mut SequentialRounds,
            &inputs,
            &points,
            &challenges,
            ClearSumcheckRecorder::new(),
            &mut prover,
        );

        match (fault, result.err().unwrap()) {
            (
                Event::Prepare(_) | Event::Take(_) | Event::Transfer,
                ProverError::Kernel(KernelError::Sumcheck(SumcheckError::Backend { source })),
            )
            | (
                Event::Configure | Event::GroupRound | Event::GroupFinish,
                ProverError::Sumcheck(SumcheckError::Backend { source }),
            ) => assert_eq!(source.downcast_ref::<Injected>(), Some(&Injected(fault))),
            (
                Event::Extract(1),
                ProverError::Kernel(KernelError::SumcheckKernel(
                    SumcheckKernelError::InvariantViolation { reason },
                )),
            ) => assert_eq!(reason, EXTRACT_FAILURE),
            (_, error) => panic!("{fault:?} returned {error:?}"),
        }
        assert!(context.session().state::<Group>().is_none(), "{fault:?}");
        assert!(
            context.session().state::<GroupResidue>().is_none(),
            "{fault:?}"
        );
        let events = registry.events.log.lock().unwrap();
        let failed = events.position(fault);
        assert!(events.position(preceding) < failed, "{fault:?}");
        assert_eq!(events.count(Event::ParkGroup), 0, "{fault:?}");
        assert!(
            events.recorded[failed + 1..]
                .iter()
                .all(|(event, _)| { matches!(event, Event::DropGroup | Event::DropMember(_)) }),
            "{fault:?}"
        );
        for slot in 0..TABLES.len() {
            assert_eq!(events.count(Event::ParkMember(slot)), 0, "{fault:?}");
        }
        events.assert_dropped(prepared_members);
    }
}

struct OmitFinish;

impl RoundScheduler<Fr> for OmitFinish {
    fn batch_prove_round(
        &mut self,
        work: &mut [RoundWork<'_, Fr>],
    ) -> Result<(), SumcheckError<Fr>> {
        SequentialRounds.batch_prove_round(work)
    }

    fn batch_finish_rounds(
        &mut self,
        _work: &mut [FinishWork<'_, Fr>],
    ) -> Result<(), SumcheckError<Fr>> {
        Ok(())
    }
}

#[test]
fn grouped_stage_drops_an_unfinished_owner_before_extraction() {
    let stage = stage();
    let mut prover = transcript();
    let inputs = AffineInputClaims {
        left: Empty::default(),
        right: Some(Empty::default()),
    };
    let challenges = stage.draw_challenges(&mut prover).unwrap();
    let registry = Registry::default();
    let mut context = KernelContext::new(&registry, NoWitness, ProofSession::default());
    let result = stage.prove(
        &mut context,
        &mut OmitFinish,
        &inputs,
        &stage.empty_input_points(),
        &challenges,
        ClearSumcheckRecorder::new(),
        &mut prover,
    );
    assert!(matches!(
        result,
        Err(ProverError::Sumcheck(
            SumcheckError::MissingFinishCompletion {
                target: RoundTarget::Group(0)
            }
        ))
    ));
    assert!(context.session().state::<Group>().is_none());
    assert!(context.session().state::<GroupResidue>().is_none());
    let events = registry.events.log.lock().unwrap();
    assert!(events.position(Event::Transfer) < events.position(Event::GroupRound));
    assert_eq!(events.count(Event::GroupFinish), 0);
    assert_eq!(events.count(Event::ParkGroup), 0);
    for slot in 0..TABLES.len() {
        assert_eq!(events.count(Event::Finish(slot)), 0);
        assert_eq!(events.count(Event::Extract(slot)), 0);
        assert_eq!(events.count(Event::ParkMember(slot)), 0);
    }
    events.assert_dropped(2);
}
