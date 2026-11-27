#![expect(
    clippy::unwrap_used,
    clippy::panic,
    reason = "the fixture asserts successful test operations and rejects unexpected witness requests"
)]

use std::marker::PhantomData;
use std::ops::Range;
use std::sync::{Arc, Mutex};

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
                session: &mut ProofSession,
                _witness: &dyn JoltWitnessPlane<Fr>,
                _inputs: ProverInputs<'_, Fr, $name<Fr>>,
            ) -> Result<Box<dyn SumcheckKernel<Fr, Relation = $name<Fr>>>, KernelError<Fr>> {
                self.events.record(Event::Prepare($slot));
                let owner = session.state_or_insert_with(|| Group::new(self.events.clone()));
                Ok(Box::new(Member::<$name<Fr>> {
                    key: owner.key.clone(),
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
                self.events.record(Event::Extract($slot));
                Ok($outputs {
                    value: self
                        .value
                        .ok_or(SumcheckKernelError::NotFullyBound { remaining: 1 })?,
                })
            }

            fn take_round_group(
                &mut self,
                session: &mut ProofSession,
            ) -> Result<Option<BoxedSumcheckGroup<Fr>>, KernelError<Fr>> {
                self.events.record(Event::Take($slot));
                Ok(session
                    .take::<Group>()
                    .map(|group| Box::new(group) as BoxedSumcheckGroup<Fr>))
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
    Configure,
    GroupRound,
    Acknowledge(usize),
    GroupFinish,
    Finish(usize),
    Extract(usize),
    ParkGroup,
    ParkMember(usize),
    DropGroup,
}

#[derive(Clone, Default)]
struct Events(Arc<Mutex<Vec<Event>>>);

impl Events {
    fn record(&self, event: Event) {
        self.0.lock().unwrap().push(event);
    }
}

struct Registry {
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
    fn new(events: Events) -> Self {
        Self {
            key: RoundGroupKey::default(),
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
        self.events.record(Event::Configure);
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
        self.events.record(Event::GroupRound);
        let [at_zero, at_one] = [0, 1].map(|point| {
            self.weights
                .iter()
                .map(|&(slot, weight)| weight * Fr::from_u64(TABLES[slot][point]))
                .sum::<Fr>()
        });
        Ok(UnivariatePoly::new(vec![at_zero, at_one - at_zero]))
    }

    fn finish_rounds(&mut self, bind: Fr) -> Result<(), SumcheckError<Fr>> {
        self.events.record(Event::GroupFinish);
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
    slot: usize,
    value: Option<Fr>,
    #[cfg_attr(feature = "allocative", allocative(skip))]
    events: Events,
    relation: PhantomData<fn() -> R>,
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
    let registry = Registry {
        events: Events::default(),
    };
    let mut context = KernelContext::new(&registry, NoWitness, ProofSession::default());
    let proved = stage
        .prove(
            &mut context,
            &mut SequentialRounds,
            &inputs,
            &points,
            &challenges,
            ClearSumcheckRecorder::new(),
            &mut prover,
        )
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

    assert_eq!(
        *registry.events.0.lock().unwrap(),
        [
            Event::Prepare(0),
            Event::Prepare(1),
            Event::Take(0),
            Event::Take(1),
            Event::Configure,
            Event::GroupRound,
            Event::Acknowledge(0),
            Event::Acknowledge(1),
            Event::GroupFinish,
            Event::Finish(0),
            Event::Finish(1),
            Event::Extract(0),
            Event::Extract(1),
            Event::ParkGroup,
            Event::DropGroup,
            Event::ParkMember(0),
            Event::ParkMember(1),
        ]
    );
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
    let registry = Registry {
        events: Events::default(),
    };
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
    assert_eq!(
        *registry.events.0.lock().unwrap(),
        [
            Event::Prepare(0),
            Event::Prepare(1),
            Event::Take(0),
            Event::Take(1),
            Event::Configure,
            Event::GroupRound,
            Event::Acknowledge(0),
            Event::Acknowledge(1),
            Event::DropGroup,
        ]
    );
}
