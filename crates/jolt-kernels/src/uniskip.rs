//! The uni-skip front slot: the pre-phase round of a uni-skip stage (stage 1
//! Spartan outer, stage 2 product virtualization), generic over the remainder
//! relation the front feeds.
//!
//! The uni-skip first round is a pre-phase, not a batch member: the stage
//! front asks the slot to [`prepare`](UniskipKernel::prepare), sends the
//! [`first_round_poly`](UniskipKernel::first_round_poly), and moves on. No
//! instance object crosses the seam — the state the uni-skip round produces
//! lives in the [`ProofSession`] under a key private to the implementing
//! backend, and the same backend's `PrepareKernel<F, R>` remainder slot
//! reclaims it once the uni-skip challenge is drawn.

use jolt_verifier::stages::relations::OpeningIdOf;

use jolt_claims::protocols::jolt::JoltChallengeId;
use jolt_claims::{InputClaims, OutputClaims, SumcheckChallenges};
use jolt_field::JoltField;
use jolt_poly::UnivariatePoly;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, ConcreteSumcheckChallenges, SumcheckInputClaims, SumcheckOutputClaims,
};
use jolt_verifier::stages::stage2::product_uniskip::ProductUniskip;
use jolt_witness::JoltWitnessPlane;

use crate::{KernelError, ProofSession};

/// What a product uni-skip front may reuse at its base nodes: the selected
/// stage-1 product-lane openings and the claimed panic bit lane 3's input claim
/// reads (`SpartanProductVirtualizationPublic::ClaimedPanic`).
pub struct ProductUniskipUpstream<F: JoltField> {
    pub openings: SumcheckInputClaims<F, ProductUniskip<F>>,
    pub claimed_panic: bool,
}

/// The uni-skip front slot of a stage. `R` is never named by the methods —
/// it types the slot to the remainder relation the parked state becomes.
/// `I` carries the upstream values needed for interpolation: `()` for outer,
/// and [`ProductUniskipUpstream`] for product virtualization.
pub trait UniskipKernel<F, R, I = ()>
where
    F: JoltField,
    R: ConcreteSumcheck<F>,
    SumcheckInputClaims<F, R>: InputClaims<F, OpeningIdOf<F, R>>,
    SumcheckOutputClaims<F, R>: OutputClaims<F, OpeningIdOf<F, R>>,
    ConcreteSumcheckChallenges<F, R>: SumcheckChallenges<F, JoltChallengeId>,
{
    /// The serving kernel after admission, for the front's prepare span.
    fn implementation(&self, _session: &ProofSession) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Compute the uni-skip first-round state and park it in the session
    /// under a backend-private key.
    fn prepare(
        &self,
        session: &mut ProofSession,
        log_t: usize,
        tau: &[F],
        witness: &dyn JoltWitnessPlane<F>,
    ) -> Result<(), KernelError<F>>;

    /// The uni-skip first-round polynomial. `late_tau` carries the challenges
    /// drawn after [`prepare`](Self::prepare) (outer: empty; product:
    /// `&[tau_high]`). `inputs` supplies upstream claims that a backend can
    /// reuse as base-domain evaluations without recomputing them from the witness.
    fn first_round_poly(
        &self,
        session: &mut ProofSession,
        late_tau: &[F],
        inputs: &I,
    ) -> Result<UnivariatePoly<F>, KernelError<F>>;
}
