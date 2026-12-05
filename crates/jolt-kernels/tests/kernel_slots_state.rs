#![expect(clippy::unwrap_used)]

use jolt_claims::protocols::jolt::geometry::dimensions::TraceDimensions;
use jolt_field::{Fr, Ring};
use jolt_kernels::{
    JoltPlane, KernelContext, KernelError, KernelSlots, PrepareKernel, PrepareKernelWithPlane,
    ProofSession, ProverInputs, SumcheckKernel, SumcheckKernelError, WitnessPlane,
};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};
use jolt_verifier::stages::relations::{SumcheckInputClaims, SumcheckOutputClaims};
use jolt_verifier::stages::stage6b::inc_claim_reduction::{
    IncClaimReduction, IncClaimReductionChallenges, IncClaimReductionInputClaims,
};
use jolt_witness::JoltWitnessPlane;

type Relation = IncClaimReduction<Fr>;
type Prepared<S> = Box<dyn SumcheckKernel<Fr, S, Relation = Relation>>;

struct ScalarPlane;

impl WitnessPlane<Fr> for ScalarPlane {
    type Witness<'w> = u64;
    type Ref<'w> = u64;

    fn view<'w, 'a: 'w>(witness: &'w u64) -> u64 {
        *witness
    }
}

#[derive(Default)]
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct Events(Vec<u64>);

trait Record {
    fn record(&mut self, value: u64);
}

impl Record for ProofSession {
    fn record(&mut self, value: u64) {
        self.state_or_insert_with(Events::default).record(value);
    }
}

impl Record for Events {
    fn record(&mut self, value: u64) {
        self.0.push(value);
    }
}

struct RecordingSlot;

impl PrepareKernel<Fr, Relation> for RecordingSlot {
    fn prepare(
        &self,
        state: &mut ProofSession,
        _witness: &dyn JoltWitnessPlane<Fr>,
        _inputs: ProverInputs<'_, Fr, Relation>,
    ) -> Result<Prepared<ProofSession>, KernelError<Fr>> {
        state.record(1);
        Ok(Box::new(RecordingKernel))
    }
}

impl<S: Record> PrepareKernelWithPlane<Fr, Relation, ScalarPlane, S> for RecordingSlot {
    fn prepare_with_plane(
        &self,
        state: &mut S,
        witness: u64,
        _inputs: ProverInputs<'_, Fr, Relation>,
    ) -> Result<Prepared<S>, KernelError<Fr>> {
        state.record(witness);
        Ok(Box::new(RecordingKernel))
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct RecordingKernel;

impl ProveRounds<Fr> for RecordingKernel {
    fn num_rounds(&self) -> usize {
        0
    }

    fn prove_round(
        &mut self,
        _bind: Option<Fr>,
        _round: usize,
        _previous_claim: Fr,
    ) -> Result<UnivariatePoly<Fr>, SumcheckError<Fr>> {
        Err(SumcheckError::WrongNumberOfRounds {
            expected: 0,
            got: 1,
        })
    }

    fn finish_rounds(&mut self, _bind: Fr) -> Result<(), SumcheckError<Fr>> {
        Ok(())
    }
}

impl<S: Record> SumcheckKernel<Fr, S> for RecordingKernel {
    type Relation = Relation;

    fn output_claims(
        &mut self,
        _inputs: &SumcheckInputClaims<Fr, Relation>,
    ) -> Result<SumcheckOutputClaims<Fr, Relation>, SumcheckKernelError<Fr>> {
        Err(SumcheckKernelError::InvariantViolation {
            reason: "the recording kernel supplies no claims",
        })
    }

    fn park_residue(self: Box<Self>, state: &mut S) {
        state.record(2);
    }
}

#[derive(KernelSlots)]
struct DefaultRegistry {
    slot: Box<dyn PrepareKernel<Fr, Relation>>,
}

#[derive(KernelSlots)]
struct PlaneRegistry {
    slot: Box<dyn PrepareKernelWithPlane<Fr, Relation, ScalarPlane>>,
}

#[derive(KernelSlots)]
struct StateRegistry {
    slot: Box<dyn PrepareKernelWithPlane<Fr, Relation, ScalarPlane, Events>>,
}

fn prepare_and_park<B, P, S>(context: &mut KernelContext<'_, Fr, B, P, S>)
where
    P: WitnessPlane<Fr>,
    B: PrepareKernelWithPlane<Fr, Relation, P, S>,
    S: 'static,
{
    let [ram_read_write, ram_value, registers_read_write, registers_value] =
        std::array::from_fn(|_| vec![Fr::from_u64(3); 2]);
    let relation = Relation::new(
        TraceDimensions::new(2),
        ram_read_write,
        ram_value,
        registers_read_write,
        registers_value,
    );
    let kernel = context
        .prepare(ProverInputs {
            relation: &relation,
            claims: &IncClaimReductionInputClaims::default(),
            points: &IncClaimReductionInputClaims::default(),
            challenges: &IncClaimReductionChallenges {
                gamma: Fr::from_u64(5),
            },
        })
        .unwrap();
    context.park_residue(kernel);
}

#[test]
fn default_slot_resolves_with_jolts_plane_and_session() {
    fn accepts_default<T: PrepareKernelWithPlane<Fr, Relation, JoltPlane>>() {}
    accepts_default::<DefaultRegistry>();
}

#[test]
fn custom_plane_slot_prepares_and_parks_into_the_session() {
    let registry = PlaneRegistry {
        slot: Box::new(RecordingSlot),
    };
    let mut context = KernelContext::with_plane(&registry, Box::new(7), ProofSession::default());
    prepare_and_park(&mut context);
    assert_eq!(context.session().state::<Events>().unwrap().0, [7, 2]);
}

#[test]
fn custom_state_slot_prepares_and_parks_into_that_state() {
    let registry = StateRegistry {
        slot: Box::new(RecordingSlot),
    };
    let mut context = KernelContext::with_plane(&registry, Box::new(11), Events::default());
    prepare_and_park(&mut context);
    assert_eq!(context.session().0, [11, 2]);
}
