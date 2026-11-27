//! A downstream stage supplies its own witness and proof state while using
//! Jolt's existing relation, opening, derived, and challenge IDs.

#![expect(
    clippy::unwrap_used,
    reason = "fixture construction and proof verification must succeed"
)]

use std::marker::PhantomData;

use jolt_claims::protocols::jolt::{
    JoltChallengeId, JoltDerivedId, JoltExpr, JoltOpeningId, JoltRelationId, JoltVirtualPolynomial,
};
use jolt_claims::{constant, opening, InputClaims, NoChallenges, OutputClaims, SymbolicSumcheck};
use jolt_field::{Fr, JoltField, Ring};
use jolt_kernels::{
    ApplyState, ExternalState, KernelContext, KernelError, KernelSlots, PrepareKernelWithPlane,
    ProverInputs, SumcheckKernel, SumcheckKernelError, WitnessPlane,
};
use jolt_poly::UnivariatePoly;
use jolt_prover::{impl_stage_prover, StageProver as _};
use jolt_sumcheck::{
    ClearSumcheckRecorder, ProveRounds, SequentialRounds, SumcheckError, SumcheckProof,
};
use jolt_transcript::{protocol_tag, prover_transcript, Keccak};
use jolt_verifier::stages::relations::{ConcreteSumcheck, SumcheckBatch};
use jolt_verifier::VerifierError;

#[cfg(feature = "allocative")]
#[test]
fn heap_snapshot_accepts_a_borrowed_session_guard() {
    use std::sync::Mutex;

    use jolt_prover::{driver::mid_stage_flamegraph, ProofSession};

    let session = Mutex::new(ProofSession::default());
    let guard = session.lock().unwrap();
    mid_stage_flamegraph("prepared", &guard, |_| {});
}

#[derive(Clone, Debug, Default, PartialEq, Eq, InputClaims)]
struct Inputs<C> {
    #[opening(RamAddress, from = SpartanOuter)]
    unused: Option<C>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize, OutputClaims)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
#[relation(RamRafEvaluation)]
struct Outputs<C> {
    #[opening(RamRa)]
    value: C,
}

#[derive(Clone)]
struct Affine;

impl SymbolicSumcheck for Affine {
    type RelationId = JoltRelationId;
    type OpeningId = JoltOpeningId;
    type DerivedId = JoltDerivedId;
    type ChallengeId = JoltChallengeId;
    type Shape = ();
    type Challenges<F> = NoChallenges<F>;
    type Inputs<C> = Inputs<C>;
    type Outputs<C> = Outputs<C>;

    fn new((): ()) -> Self {
        Self
    }

    fn id() -> JoltRelationId {
        JoltRelationId::RamRafEvaluation
    }

    fn rounds(&self) -> usize {
        1
    }

    fn degree(&self) -> usize {
        1
    }

    fn input_expression<F: Ring>(&self) -> JoltExpr<F> {
        constant(F::from_u64(10))
    }

    fn output_expression<F: Ring>(&self) -> JoltExpr<F> {
        opening(JoltOpeningId::virtual_polynomial(
            JoltVirtualPolynomial::RamRa,
            Self::id(),
        ))
    }
}

#[derive(Clone)]
struct S<F>(Affine, PhantomData<F>);

impl<F: JoltField> ConcreteSumcheck<F> for S<F> {
    type Symbolic = Affine;

    fn symbolic(&self) -> &Affine {
        &self.0
    }

    fn derive_opening_points(
        &self,
        point: &[F],
        _inputs: &Inputs<Vec<F>>,
    ) -> Result<Outputs<Vec<F>>, VerifierError> {
        Ok(Outputs {
            value: point.to_vec(),
        })
    }
}

#[derive(SumcheckBatch)]
struct AffineSumchecks<F: JoltField> {
    affine: S<F>,
}

affine_sumchecks_members!(impl_stage_prover);

struct AffinePlane;

impl WitnessPlane<Fr> for AffinePlane {
    type Witness<'w> = &'w [Fr; 2];
    type Ref<'w> = &'w [Fr; 2];

    fn view<'w, 'a: 'w>(witness: &'w Self::Witness<'a>) -> Self::Ref<'w> {
        witness
    }
}

#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct State {
    offset: Fr,
    prepared: bool,
    opening: Option<Fr>,
}

impl ExternalState for State {}

struct SetOffset(Fr);

impl ApplyState<SetOffset> for State {
    type Output = Fr;

    fn apply_state(&mut self, request: SetOffset) -> Fr {
        let previous = self.offset;
        self.offset = request.0;
        previous
    }
}

struct PrepareAffine;

impl PrepareKernelWithPlane<Fr, S<Fr>, AffinePlane, State> for PrepareAffine {
    fn prepare_with_plane(
        &self,
        state: &mut State,
        witness: &[Fr; 2],
        _inputs: ProverInputs<'_, Fr, S<Fr>>,
    ) -> Result<Box<dyn SumcheckKernel<Fr, State, Relation = S<Fr>>>, KernelError<Fr>> {
        state.prepared = true;
        let [low, high] = *witness;
        let low = low + state.offset;
        let high = high - state.offset;
        Ok(Box::new(AffineKernel {
            low,
            slope: high - low,
            value: None,
        }))
    }
}

#[derive(KernelSlots)]
struct Registry {
    affine: Box<dyn PrepareKernelWithPlane<Fr, S<Fr>, AffinePlane, State>>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct AffineKernel {
    low: Fr,
    slope: Fr,
    value: Option<Fr>,
}

impl ProveRounds<Fr> for AffineKernel {
    fn num_rounds(&self) -> usize {
        1
    }

    fn prove_round(
        &mut self,
        _bind: Option<Fr>,
        _round: usize,
        _previous_claim: Fr,
    ) -> Result<UnivariatePoly<Fr>, SumcheckError<Fr>> {
        Ok(UnivariatePoly::new(vec![self.low, self.slope]))
    }

    fn finish_rounds(&mut self, bind: Fr) -> Result<(), SumcheckError<Fr>> {
        self.value = Some(self.low + bind * self.slope);
        Ok(())
    }
}

impl SumcheckKernel<Fr, State> for AffineKernel {
    type Relation = S<Fr>;

    fn output_claims(
        &mut self,
        _inputs: &Inputs<Fr>,
    ) -> Result<Outputs<Fr>, SumcheckKernelError<Fr>> {
        Ok(Outputs {
            value: self
                .value
                .ok_or(SumcheckKernelError::NotFullyBound { remaining: 1 })?,
        })
    }

    fn park_residue(self: Box<Self>, state: &mut State) {
        state.opening = self.value;
    }
}

#[test]
fn stage_uses_custom_witness_and_state_with_jolt_ids() {
    let witness = [Fr::from_u64(3), Fr::from_u64(7)];
    let registry = Registry {
        affine: Box::new(PrepareAffine),
    };
    let mut context = KernelContext::<Fr, _, AffinePlane, State>::with_plane(
        &registry,
        Box::new(&witness),
        State::default(),
    );
    let batch = AffineSumchecks {
        affine: S(Affine, PhantomData),
    };
    let inputs = AffineInputClaims {
        affine: Inputs { unused: None },
    };
    let input_points = batch.empty_input_points();
    let label = protocol_tag(b"external affine stage");
    let mut transcript = prover_transcript::<Keccak>(&label, b"");
    let mut verifier = prover_transcript::<Keccak>(&label, b"");
    let mut prove_and_verify =
        |context: &mut KernelContext<'_, Fr, Registry, AffinePlane, State>, low, slope| {
            let challenges = batch.draw_challenges(&mut transcript).unwrap();
            let proved = batch
                .prove_with_context(
                    context,
                    &mut SequentialRounds,
                    &inputs,
                    &input_points,
                    &challenges,
                    ClearSumcheckRecorder::<Fr>::new(),
                    &mut transcript,
                )
                .unwrap();

            let verifier_challenges = batch.draw_challenges(&mut verifier).unwrap();
            let points = batch
                .verify_clear(
                    &inputs,
                    &input_points,
                    &verifier_challenges,
                    &proved.output_claims,
                    &SumcheckProof::<Fr, Fr>::from(proved.recorded.proof),
                    &mut verifier,
                    0,
                )
                .unwrap();
            batch.append_output_claims(&mut verifier, &proved.output_claims);
            assert_eq!(
                transcript.verifier_message::<[u8; 32]>(),
                verifier.verifier_message::<[u8; 32]>()
            );
            assert_eq!(proved.output_points, points);
            let expected = Fr::from_u64(low) + points.affine.value[0] * Fr::from_u64(slope);
            assert_eq!(proved.output_claims.affine.value, expected);
            assert!(context.session().prepared);
            assert_eq!(context.session().opening, Some(expected));
        };

    prove_and_verify(&mut context, 3, 4);
    assert_eq!(
        context.apply_state(SetOffset(Fr::from_u64(1))),
        Fr::from_u64(0)
    );
    prove_and_verify(&mut context, 4, 2);
}
